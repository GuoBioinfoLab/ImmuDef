# -*- coding: utf-8 -*-
"""From counts to ssGSEA scores, and on to the 0-1 scale of the 2,814 immune features."""
import numpy as np
import pandas as pd

from .ssgsea import Universe, ssgsea_es

# org.Hs.eg.db version of the 2023 gsva() calls (HBV and the Candidaemia pit samples were mapped with 3.18.0)
DEFAULT_ORGDB = "3.16.0"
# Below this number of samples the (max - min) of a batch is clearly smaller than the historical divisors
SMALL_BATCH = 50


def load_call_ranges(path):
    """reference/gsva_call_ranges.csv -> table indexed by call: group, n_samples, org.Hs.eg.db, n_genes, range(max-min)."""
    return pd.read_csv(path).set_index("call")


def load_gene_columns(path):
    """reference/gene_columns.txt -> the 60,286 gene columns of the training count table, in order."""
    with open(path, encoding="utf-8") as fh:
        return np.array([line.strip() for line in fh if line.strip()], dtype=object)


def ssgsea_scores(counts, gene_sets, symbol_maps, calls, strategy="call", call=None, value=None, orgdb=None, alpha=0.25):
    """ssGSEA of every sample -> (scores, raw_es, info).

    scores: samples x gene sets, the raw ES divided by the divisor; raw_es: the unnormalised ES.
    strategy:
        "call"  the divisor of a historical gsva() call (reference/gsva_call_ranges.csv) and its org.Hs.eg.db
                version; `call` names the call. This is the only choice that puts a sample on the scale of the
                training data, so it has to be the call of the disease group the sample belongs to.
        "value" the number `value`; the ID mapping version is then orgdb (default 3.16.0).
        "auto"  the (max - min) of this batch, as gsva() does for a cohort. The scores are only comparable with
                the training data for cohorts of about 100 samples or more: a smaller batch has a smaller range.

    GSVA divides the ES of all samples and all gene sets of one gsva() call by a single (max - min). The
    historical calls were made per disease group (Control, HIV, TB, Virus, Bacterial, Candidaemia, COVID in two
    batches, Sepsis in two batches, the Candidaemia pit samples and HBV separately); their divisors lie between
    29,819 and 34,222. info also names the closest historical call and the distance to its divisor.
    """
    row = None
    if strategy == "call":
        if not call:
            raise ValueError("strategy 'call' needs a call")
        if call not in calls.index:
            raise ValueError(f"unknown call: {call}; available: {sorted(calls.index)}")
        row = calls.loc[call]
        value, version = float(row["range(max-min)"]), str(row["org.Hs.eg.db"])
        if orgdb is not None and orgdb != version:
            raise ValueError(f"orgdb {orgdb} differs from the version of the call {call} ({version})")
    elif strategy == "value":
        if value is None:
            raise ValueError("strategy 'value' needs a value")
        version = orgdb or DEFAULT_ORGDB
    elif strategy == "auto":
        if len(counts) < 2:
            raise ValueError("strategy 'auto' needs at least two samples: the (max - min) of a single sample is far "
                             "below the historical divisors, use a call or a value instead")
        version = orgdb or DEFAULT_ORGDB
    else:
        raise ValueError(f"unknown divisor strategy: {strategy}")
    if version not in symbol_maps:
        raise KeyError(f"no SYMBOL -> ENTREZID table for org.Hs.eg.db {version}; available: {sorted(symbol_maps)}")
    u = Universe(counts.genes, symbol_maps[version], gene_sets)
    raw = ssgsea_es(counts.X[:, u.keep], u.S, alpha)
    if strategy == "auto":
        value = float(raw.max() - raw.min())
    nearest = (calls["range(max-min)"] / float(value)).pipe(np.log).abs().idxmin()
    info = {"divisor": float(value), "strategy": strategy, "call": None if row is None else call, "orgdb": version,
            "n_genes": u.n_genes, "n_gene_set_entries": int(u.S.sum()),
            "nearest_call": str(nearest), "deviation_pct": 100.0 * (float(value) / float(calls.loc[nearest, "range(max-min)"]) - 1.0)}
    if row is not None and int(row["n_genes"]) != u.n_genes:
        info["warning"] = (f"{u.n_genes} genes were mapped to Entrez IDs while the call {call} had {int(row['n_genes'])}: "
                           "the gene list of the input differs from the training data")
    if strategy == "auto" and len(counts) < SMALL_BATCH:
        info["warning"] = (f"the divisor is the (max - min) of these {len(counts)} samples; batches of this size have a range "
                           f"clearly below the historical divisors ({info['deviation_pct']:+.1f}% against the call {nearest}), "
                           "so the scores are not comparable with the training data")
    index, columns = counts.samples, gene_sets.names
    return pd.DataFrame(raw / float(value), index=index, columns=columns), pd.DataFrame(raw, index=index, columns=columns), info


def load_feature_scale(path):
    """reference/feature_scale.csv (feature, lo, hi) -> table indexed by feature."""
    return pd.read_csv(path).set_index("feature")


def apply_feature_scale(frame, scale):
    """samples x gene sets (normalised ssGSEA) -> the 2,814 selected features on the 0-1 scale of the training data.

    A new sample belongs to no group, so the 4-sigma clipping and the KNN imputation of the training data
    cannot be repeated. (x - lo) / (hi - lo), with the smallest and the largest value of each feature in the
    training data before its min-max scaling, puts the sample on the same scale. The ranges (hi - lo) are narrow,
    so the result depends strongly on the divisor of the ssGSEA normalisation.
    """
    missing = [f for f in scale.index if f not in frame.columns]
    if missing:
        raise KeyError(f"the ssGSEA result lacks {len(missing)} feature(s), e.g. {missing[:3]}")
    x = frame[scale.index]
    return (x - scale["lo"]) / (scale["hi"] - scale["lo"])
