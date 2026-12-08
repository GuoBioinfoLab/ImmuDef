# -*- coding: utf-8 -*-
"""The whole computation for one count table:
counts -> ssGSEA -> 2,814 immune features on the 0-1 scale -> 619-dimensional Defense Immune Score
      -> latent coordinates -> Defense Immune Score in the latent space (DImmuScore) -> immune status."""
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from .counts import align_to_reference, read_counts
from .defense_score import DIMMU, SCORE_619, classify_scores, defense_immune_score, latent_defense_score, scaler_from_dict
from .models import Ensemble, latent_coordinates, load_vae, resolve_device
from .scoring import apply_feature_scale, load_call_ranges, load_feature_scale, load_gene_columns, ssgsea_scores
from .ssgsea import GeneSets, SymbolMap

SCORES = "immudef_scores.csv"                    # the final table: one row per sample
SSGSEA = "ssgsea_scores.csv"                     # ssGSEA of all 5,219 gene sets
FEATURES = "ssgsea_features_scaled.csv"          # the 2,814 immune features on the 0-1 scale (the input of the VAE)
RAW_ES = "ssgsea_raw_es.csv"                     # only with output.raw_es
OUTPUTS = (SCORES, SSGSEA, FEATURES)


def check_output(cfg):
    """Stop when the output folder already contains results and overwriting is not allowed (nothing is overwritten)."""
    out = cfg["output"]["dir"]
    existing = [os.path.join(out, n) for n in OUTPUTS if os.path.exists(os.path.join(out, n))]
    if existing and not cfg["output"]["overwrite"]:
        raise FileExistsError("the output folder already contains results; nothing is overwritten. "
                              "Choose another --outdir or add --overwrite: " + str(existing))
    return out


def load_calibration(path):
    """calibration.json: the 619 features, the median of the healthy controls, the range of the latent coordinates,
    the healthy reference point and the thresholds of the 4 immune status classes."""
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def run(cfg, log=print):
    """Score every sample of the count table and write the results. Returns the final table."""
    t0 = time.time()
    if not cfg.get("input"):
        raise ValueError("no count table given (config 'input' or --input)")
    calib = load_calibration(cfg["_calibration"])
    features = [str(f) for f in calib["features"]]
    latent_cfg = cfg["latent"]
    if latent_cfg["mode"] != calib.get("latent_mode"):
        log(f"note: latent.mode is {latent_cfg['mode']} but the calibration was made for {calib.get('latent_mode')}; "
            "the reference point and the thresholds may not fit")
    out = check_output(cfg)
    ref = cfg["reference"]

    # ---- 1. counts, in the gene order of the training count table
    counts, warnings = read_counts(cfg["input"], cfg["orientation"], cfg["allow_non_integer"])
    counts, dropped = align_to_reference(counts, load_gene_columns(ref["gene_columns"]))
    log(f"input: {len(counts)} sample(s), {len(counts.genes)} genes"
        + (f" ({dropped} column(s) that are not genes of the training table were dropped)" if dropped else ""))

    # ---- 2. ssGSEA of the C7 gene sets, divided by the divisor
    gene_sets = GeneSets(ref["gene_sets"])
    symbol_maps = {v: SymbolMap(p) for v, p in ref["orgdb_tables"].items()}
    calls = load_call_ranges(ref["call_ranges"])
    div = cfg["divisor"]
    ssgsea, raw_es, info = ssgsea_scores(counts, gene_sets, symbol_maps, calls, div.get("strategy"), div.get("call"),
                                          div.get("value"), cfg.get("orgdb"), cfg["alpha"])
    if "warning" in info:
        warnings.append(info["warning"])
    source = f"the call {info['call']}" if info["call"] else ("this batch" if info["strategy"] == "auto" else "divisor.value")
    log(f"ssGSEA: {len(gene_sets)} gene sets ({info['n_gene_set_entries']:,} entries); divisor {info['divisor']:.6f} from {source} "
        f"({info['deviation_pct']:+.1f}% against the nearest call {info['nearest_call']}); "
        f"org.Hs.eg.db {info['orgdb']} ({info['n_genes']:,} genes mapped); {time.time() - t0:.1f}s")

    # ---- 3. the 2,814 immune features on the 0-1 scale, then the Defense Immune Score of the 619 features
    scaled = apply_feature_scale(ssgsea, load_feature_scale(ref["feature_scale"]))
    missing = [f for f in features if f not in scaled.columns]
    if missing:
        raise KeyError(f"the 619 immune features are not among the scaled features, e.g. {missing[:3]}")
    x619 = scaled[features]
    if x619.isna().to_numpy().any():
        raise ValueError("the scaled immune features contain missing values")
    result = pd.DataFrame(index=pd.Index(counts.samples, name="Run"))
    result[SCORE_619] = defense_immune_score(x619, pd.Series(calib["control_median"])[features], features)
    result["Features_outside_0_1"] = ((scaled < 0) | (scaled > 1)).sum(axis=1).to_numpy()   # a quality check: 0 for the training samples
    low, high = calib.get("score_619_range") or (None, None)
    if low is not None:
        far = ((result[SCORE_619] < low) | (result[SCORE_619] > high)).to_numpy()
        if far.any():
            warnings.append(f"{int(far.sum())} sample(s) have a {SCORE_619} outside the range of the training samples "
                            f"({low:.3f} to {high:.3f}): check the divisor (--divisor-call) and the input; the immune status "
                            "of these samples is not reliable")

    # ---- 4. latent coordinates of the Beta-VAE
    device = resolve_device(cfg["device"])
    model = load_vae(cfg["models"]["vae"], device)
    xy = latent_coordinates(model, torch.tensor(x619.to_numpy(dtype=np.float32)).to(device), latent_cfg["mode"], latent_cfg["seed"])
    result["x"] = xy[:, 0]
    result["y"] = xy[:, 1]

    # ---- 5. scaled coordinates, DImmuScore and immune status
    scaled_xy = scaler_from_dict(calib["scaler"]).transform(result[["x", "y"]].to_numpy())
    scaled_xy = pd.DataFrame(scaled_xy, columns=["x", "y"], index=result.index)
    result["x_scaled"] = scaled_xy["x"].to_numpy()
    result["y_scaled"] = scaled_xy["y"].to_numpy()
    point = calib["healthy_reference_scaled"]
    result[DIMMU] = latent_defense_score(scaled_xy, [point["x"], point["y"]])
    if not result[DIMMU].between(-1, 3).all():
        raise ValueError("the DImmuScore is outside [-1, 3], something went wrong")   # 1 +/- a cosine distance
    result["Immune_Status"] = classify_scores(result[DIMMU].to_numpy(), calib["thresholds_train"], calib.get("classes"))

    # ---- 6. optional: the 9 classes predicted by the three classifiers
    if cfg["ensemble"]:
        ensemble = Ensemble(cfg["classifiers"])
        result = pd.concat([result, ensemble.predict(x619), ensemble.mean_prob(x619)], axis=1)

    # ---- 7. write (the folder is created only when everything was computed)
    os.makedirs(out, exist_ok=True)
    result.to_csv(os.path.join(out, SCORES))
    ssgsea.to_csv(os.path.join(out, SSGSEA))
    scaled.to_csv(os.path.join(out, FEATURES))
    if cfg["output"]["raw_es"]:
        raw_es.to_csv(os.path.join(out, RAW_ES))
    lines = [f"input: {cfg['input']} ({len(counts)} sample(s), {len(counts.genes)} genes)",
             f"ssGSEA: {len(gene_sets)} gene sets, divisor {info['divisor']!r} from {source} "
             f"({info['deviation_pct']:+.1f}% against the nearest call {info['nearest_call']}), org.Hs.eg.db {info['orgdb']}",
             f"latent coordinates: {latent_cfg['mode']} (seed {latent_cfg['seed']}) on {device}; calibration {cfg['_calibration']}",
             f"reference point (scaled): {point}; thresholds (train): {calib['thresholds_train']}",
             f"immune status: {result['Immune_Status'].value_counts().to_dict()}",
             f"results written to {out} ({time.time() - t0:.1f}s)",
             "note: the scores depend on the ssGSEA divisor. It has to be the divisor of the historical call of the "
             "disease group the sample belongs to; with another divisor the results are not comparable with the "
             "training data (README.md)."]
    lines += [f"warning: {w}" for w in warnings]
    if latent_cfg["mode"] == "sample":
        lines.append("note: the latent coordinates are a random draw fixed by the seed, so the DImmuScore and the immune "
                     "status of a sample vary a little with the batch it is scored in; --latent mu is deterministic.")
    with open(os.path.join(out, "summary.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    log("\n".join(lines[3:]))
    return result
