# -*- coding: utf-8 -*-
"""Reading count tables: sample x gene or gene x sample -> a sample x gene matrix."""
import os

import numpy as np
import pandas as pd

GROUP_COL = "Disease Group"
# Column names that mark the first column as genes (e.g. the Geneid column of featureCounts, the input of Data/Rscript_ssGSEA.R)
GENE_COLUMN_NAMES = ("gene", "genes", "geneid", "gene_id", "gene_symbol", "gene symbol", "symbol", "symbols")
TAB_EXTENSIONS = (".tsv", ".txt", ".tab")


class CountTable:
    """Raw counts of one or more samples: samples, genes, X (int64, samples x genes)."""

    def __init__(self, samples, genes, X):
        self.samples = [str(s) for s in samples]
        self.genes = np.asarray(genes, dtype=object)
        self.X = X

    def __len__(self):
        return len(self.samples)


def detect_orientation(df):
    """Two columns only, or a first column called gene / Geneid / ... -> gene_x_sample; otherwise sample_x_gene."""
    if len(df.columns) == 2 or str(df.columns[0]).strip().lower() in GENE_COLUMN_NAMES:
        return "gene_x_sample"
    return "sample_x_gene"


def read_counts(path, orientation="auto", allow_non_integer=False):
    """Read a count table -> (CountTable, list of warnings).

    orientation:
        "sample_x_gene"  rows = samples; the first column is the sample name, the other columns are gene symbols
                         (a "Disease Group" column is ignored)
        "gene_x_sample"  rows = genes; the first column is the gene symbol, the other columns are samples
                         (the input format of Data/Rscript_ssGSEA.R; a single sample is a two-column table)
        "auto"           decided by the first column name (see detect_orientation)
    .csv files are comma separated, .tsv / .txt / .tab files are tab separated. Values must be non-negative
    integers; integer-valued floats (e.g. 12.0) are accepted. Any other number raises an error unless
    allow_non_integer is set (then a warning is returned instead).
    """
    sep = "\t" if os.path.splitext(str(path))[1].lower() in TAB_EXTENSIONS else ","
    try:
        df = pd.read_csv(path, sep=sep)
    except pd.errors.ParserError:
        df = pd.read_csv(path, sep=sep, index_col=0)
    if not isinstance(df.index, pd.RangeIndex):
        # the header has one field less than the rows: the first column has no name (R uses it as the row names)
        df = df.reset_index()
        if orientation == "auto":
            orientation = "gene_x_sample"
    if df.shape[1] < 2:
        raise ValueError(f"{path}: at least two columns are needed (a sample name and genes, or a gene name and samples)")
    if orientation == "auto":
        orientation = detect_orientation(df)
    if orientation not in ("sample_x_gene", "gene_x_sample"):
        raise ValueError(f"unknown orientation: {orientation}")
    first = df.columns[0]
    rest = df.drop(columns=[first])
    if orientation == "sample_x_gene" and GROUP_COL in rest.columns:
        rest = rest.drop(columns=[GROUP_COL])
    non_numeric = rest.select_dtypes(exclude="number")
    if not non_numeric.empty:
        raise ValueError(f"{path}: non-numeric column(s) such as {non_numeric.columns[:3].tolist()}; a count table can only "
                         "contain sample names, gene symbols, an optional Disease Group column and counts")
    values = rest.to_numpy(dtype=np.float64)
    if np.isnan(values).any():
        raise ValueError(f"{path}: the count table contains missing values")
    if (values < 0).any():
        raise ValueError(f"{path}: the count table contains negative values")
    warnings = []
    fractional = np.abs(values - np.rint(values)) > 1e-6
    if fractional.any():
        message = (f"{int(fractional.sum())} value(s) are not integers; the model was trained on raw counts, "
                   "make sure the input is not normalised expression")
        if not allow_non_integer:
            raise ValueError(f"{path}: {message} (use --allow-non-integer to score anyway)")
        warnings.append(message)
    X = np.rint(values).astype(np.int64)
    if orientation == "gene_x_sample":
        samples, genes, X = rest.columns.to_numpy(), df[first].astype(str).to_numpy(), X.T
    else:
        samples, genes = df[first].astype(str).to_numpy(), rest.columns.to_numpy()
    for kind, names in (("sample", samples), ("gene", genes)):
        dup = pd.Series(names)[pd.Series(names).duplicated()].unique().tolist()
        if dup:
            raise ValueError(f"{path}: duplicated {kind} name(s) such as {dup[:3]}")
    return CountTable(samples, genes, X), warnings


def align_to_reference(counts, reference_genes):
    """Reorder the gene columns into the order of the training count table (reference/gene_columns.txt).

    The gene order matters because ssGSEA keeps the row order of tied ranks. Every reference gene has to be
    present; extra columns are dropped. Returns (CountTable, number of dropped columns).
    """
    ref = np.asarray(reference_genes, dtype=object)
    if np.array_equal(counts.genes, ref):
        return counts, 0
    have = set(counts.genes)
    missing = [g for g in ref if g not in have]
    if missing:
        raise ValueError(f"{len(missing)} of the {len(ref)} genes of the training count table are missing, "
                         f"e.g. {missing[:3]}; the input has to be raw counts of the same annotation "
                         "(the list is reference/gene_columns.txt)")
    dropped = len(counts.genes) - len(ref)
    idx = {g: i for i, g in enumerate(counts.genes)}
    counts.X = counts.X[:, [idx[g] for g in ref]]
    counts.genes = ref
    return counts, dropped
