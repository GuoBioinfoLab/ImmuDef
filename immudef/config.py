# -*- coding: utf-8 -*-
"""Reading the YAML configuration, filling in the defaults and resolving the paths (relative to the repository root)."""
import copy
import os

import yaml

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(PACKAGE_DIR)               # the repository root: relative paths refer to it

DEFAULTS = {
    "input": None,                                       # the count table (.csv, .tsv, .txt); usually given with --input
    "orientation": "auto",                               # sample_x_gene | gene_x_sample | auto
    "allow_non_integer": False,                          # score counts that are not integers (with a warning)
    "alpha": 0.25,                                       # tau of ssGSEA, the GSVA default
    # Divisor (max - min) of the ssGSEA normalisation. The scores depend strongly on it: it has to be the divisor
    # of the historical gsva() call of the disease group the sample belongs to (see README.md).
    #   call: a historical call of reference/gsva_call_ranges.csv | value: a number | auto: the range of this batch
    "divisor": {"strategy": "call", "call": "Control", "value": None},
    "orgdb": None,                                       # org.Hs.eg.db version to use with divisor.value (3.16.0 or 3.18.0)
    "reference": {
        "gene_sets": "reference/C7_msigdbr_7.5.1_entrez_repeated.gmt",
        "orgdb_tables": {"3.16.0": "reference/org.Hs.eg.db_3.16.0_symbol_entrez_all_pairs.tsv",
                         "3.18.0": "reference/org.Hs.eg.db_3.18.0_symbol_entrez_all_pairs.tsv"},
        "gene_columns": "reference/gene_columns.txt",    # the 60,286 gene columns of the training count table
        "call_ranges": "reference/gsva_call_ranges.csv",  # the divisor of every historical gsva() call
        "feature_scale": "reference/feature_scale.csv",  # the 2,814 immune features and their range
        "calibration": "reference/calibration.json",     # reference point and thresholds for latent.mode = sample
        "calibration_mu": "reference/calibration_mu.json",   # the same for latent.mode = mu
    },
    # The models are not part of the pipeline; the VAE is in Data/, the classifiers are only needed with --ensemble
    "models": {
        "vae": "Data/anneal_betaFalse_anneal_steps20000enc512_128_32_lr0.0001_bs16_beta0.1.pth",
        "classifiers": {"svm": "models/svm_model.pkl", "log_reg": "models/log_reg_model.pkl",
                        "xgb": "models/xgb_model.pkl", "label_encoder": "models/label_encoder.pkl"},
    },
    # Latent coordinates: sample = as in the notebooks (a random draw fixed by the seed); mu = the mean
    "latent": {"mode": "sample", "seed": 42},
    "device": "auto",                                    # auto | cuda | cpu
    "ensemble": False,                                   # also predict the 9 classes with the three classifiers
    # The output folder must be empty of results unless overwrite is set: nothing is overwritten
    "output": {"dir": "results", "raw_es": False, "overwrite": False},
}


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def _abs(p):
    return os.path.normpath(p if os.path.isabs(p) else os.path.join(PROJECT_ROOT, p))


def _is_path(v):
    return isinstance(v, str) and v != ""


def load_config(path=None):
    """Read the YAML file (the defaults when no file is given), fill in the defaults and make the paths absolute."""
    over = {}
    if path:
        with open(path, encoding="utf-8") as fh:
            over = yaml.safe_load(fh) or {}
    cfg = _merge(DEFAULTS, over)
    if _is_path(cfg.get("input")):
        cfg["input"] = _abs(cfg["input"])
    ref = cfg["reference"]
    for k in ("gene_sets", "gene_columns", "call_ranges", "feature_scale", "calibration", "calibration_mu"):
        ref[k] = _abs(ref[k])
    ref["orgdb_tables"] = {v: _abs(p) for v, p in ref["orgdb_tables"].items()}
    cfg["models"]["vae"] = _abs(cfg["models"]["vae"])
    cfg["classifiers"] = {k: _abs(p) for k, p in cfg["models"]["classifiers"].items()}
    if not _is_path(cfg["output"].get("dir")):
        raise ValueError("output.dir is not set")
    cfg["output"]["dir"] = _abs(cfg["output"]["dir"])
    cfg["_calibration"] = ref["calibration"]          # the command line switches to calibration_mu for latent.mode = mu
    cfg["_config_path"] = os.path.abspath(path) if path else "(defaults)"
    return cfg
