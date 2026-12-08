# -*- coding: utf-8 -*-
"""Command line: python run_immudef_score.py --input <count table> [options]."""
import argparse
import os
import sys

from .config import load_config
from .pipeline import run


def build_parser():
    ap = argparse.ArgumentParser(
        prog="run_immudef_score.py",
        description="Defense Immune Score (DImmuScore) and immune status from the RNA-seq counts of one or more samples. "
                    "See README.md.")
    ap.add_argument("--input", help="count table: rows = samples (first column = sample name) or rows = genes (first column = "
                                    "gene symbol); .csv, .tsv or .txt; overrides 'input' of the config")
    ap.add_argument("--outdir", help="output folder (a relative path refers to the current folder); overrides output.dir")
    ap.add_argument("--config", help="YAML configuration file (by default the built-in defaults)")
    ap.add_argument("--orientation", choices=["auto", "sample_x_gene", "gene_x_sample"],
                    help="layout of the count table (default auto: decided by the first column name)")
    ap.add_argument("--divisor-call", help="use the ssGSEA divisor of this historical gsva() call (default Control); it has "
                                           "to be the call of the disease group of the sample (reference/gsva_call_ranges.csv)")
    ap.add_argument("--divisor-value", type=float, help="use this ssGSEA divisor (max - min) instead of a call")
    ap.add_argument("--divisor-auto", action="store_true", help="use the (max - min) of this batch as the divisor, as gsva() does "
                                                               "for a cohort; only comparable for cohorts of about 100 samples or more")
    ap.add_argument("--orgdb", help="org.Hs.eg.db version for the ID mapping with --divisor-value (3.16.0 or 3.18.0)")
    ap.add_argument("--latent", choices=["sample", "mu"], help="latent coordinates: sample = as in the notebooks (default), "
                                                               "mu = the mean of the VAE, deterministic")
    ap.add_argument("--seed", type=int, help="seed of the random draw of the latent coordinates (default 42)")
    ap.add_argument("--device", help="auto / cuda / cpu")
    ap.add_argument("--calibration", help="calibration file (default: reference/calibration.json, or calibration_mu.json with --latent mu)")
    ap.add_argument("--ensemble", action="store_true", help="also predict the 9 classes with the three classifiers")
    ap.add_argument("--classifiers-dir", help="folder with svm_model.pkl, log_reg_model.pkl, xgb_model.pkl and label_encoder.pkl")
    ap.add_argument("--allow-non-integer", action="store_true", help="score counts that are not integers (with a warning)")
    ap.add_argument("--raw-es", action="store_true", help="also write the unnormalised enrichment scores")
    ap.add_argument("--overwrite", action="store_true", help="allow overwriting results in the output folder")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    try:
        cfg = load_config(args.config)
    except (OSError, ValueError) as e:
        print(f"\n[stopped] {e}", file=sys.stderr)
        return 1
    if args.input:
        cfg["input"] = os.path.abspath(args.input)
    if args.outdir:
        cfg["output"]["dir"] = os.path.abspath(args.outdir)
    if args.orientation:
        cfg["orientation"] = args.orientation
    if args.divisor_value is not None:
        cfg["divisor"].update(strategy="value", value=args.divisor_value)
    elif args.divisor_call:
        cfg["divisor"].update(strategy="call", call=args.divisor_call)
    if args.divisor_auto:
        cfg["divisor"].update(strategy="auto")
    if args.orgdb:
        cfg["orgdb"] = args.orgdb
    if args.latent:
        cfg["latent"]["mode"] = args.latent
    if args.seed is not None:
        cfg["latent"]["seed"] = args.seed
    if args.device:
        cfg["device"] = args.device
    if args.classifiers_dir:
        cfg["classifiers"] = {k: os.path.join(os.path.abspath(args.classifiers_dir), os.path.basename(p))
                              for k, p in cfg["classifiers"].items()}
    if args.allow_non_integer:
        cfg["allow_non_integer"] = True
    if args.ensemble:
        cfg["ensemble"] = True
    if args.raw_es:
        cfg["output"]["raw_es"] = True
    if args.overwrite:
        cfg["output"]["overwrite"] = True
    if args.calibration:
        cfg["_calibration"] = os.path.abspath(args.calibration)
    elif cfg["latent"]["mode"] == "mu" and os.path.exists(cfg["reference"]["calibration_mu"]):
        cfg["_calibration"] = cfg["reference"]["calibration_mu"]
    else:
        cfg["_calibration"] = cfg["reference"]["calibration"]
    if not cfg["input"]:
        print("\n[stopped] no count table given: use --input", file=sys.stderr)
        return 1
    print(f"config: {cfg['_config_path']}\noutput folder: {cfg['output']['dir']}\n")
    try:
        run(cfg)
    except (FileExistsError, KeyError, ValueError, OSError) as e:
        print(f"\n[stopped] {e}", file=sys.stderr)
        return 1
    return 0
