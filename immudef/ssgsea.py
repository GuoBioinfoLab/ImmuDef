# -*- coding: utf-8 -*-
"""The ssGSEA core (same as gsva(method = "ssgsea") of GSVA 1.46.0 / 1.50.5 / 2.3.1), the C7 gene sets and the ID mapping."""
import numpy as np
import scipy.sparse as sp
from scipy.stats import rankdata


def membership_matrix(names, sets, row_of, n_genes):
    """Sparse gene set x gene matrix: S[i, j] = number of times gene j occurs in gene set i.

    This is .mapGeneSetsToFeatures of GSVA: every entry of a gene set is matched to the first row of the
    expression matrix with the same name; entries without a match are dropped and repeated entries are all
    kept (the gene sets of msigdbr 7.5.1 contain repeated entries and GSVA counts every one of them).

    names: gene set names; sets: {name: array of Entrez IDs with repeated entries expanded}; row_of: {Entrez: row}.
    """
    rows, cols, vals = [], [], []
    for i, nm in enumerate(names):
        count = {}
        for e in sets[nm]:
            j = row_of.get(str(e))
            if j is not None:
                count[j] = count.get(j, 0) + 1
        rows.extend([i] * len(count))
        cols.extend(count)
        vals.extend(count.values())
    return sp.csr_matrix((np.array(vals, dtype=np.float64), (rows, cols)), shape=(len(names), n_genes))


def ssgsea_es(X, S, alpha=0.25):
    """Core of GSVA::gsva(method = "ssgsea"); returns the unnormalised ES (samples x gene sets).

    For every sample (a row of X, genes in columns):
        r    <- colRanks(x, ties.method = "average") then as(integer)     # average rank of ties, truncated
        w    <- r ** alpha                                                  # alpha = tau = 0.25
        pos  <- position of the genes after sorting by r, decreasing (stable: ties keep the row order)
        u    <- n - pos + 1
        ES   <- sum(w[g] * u[g]) / sum(w[g]) - (n (n + 1) / 2 - sum(u[g])) / (n - k)     # g over the entries, k = entries
    S: the sparse matrix returned by membership_matrix. The ES of a sample only depends on its own counts;
    the divisor it is divided by afterwards is a separate choice (see scoring.ssgsea_scores). A gene set without
    any gene in the matrix gives NaN (it does not occur with the reference tables of the repository).
    """
    n = X.shape[1]
    total = n * (n + 1) / 2.0
    k = np.asarray(S.sum(axis=1)).ravel()
    es = np.empty((X.shape[0], S.shape[0]))
    with np.errstate(divide="ignore", invalid="ignore"):        # k = 0: 0 / 0
        for j in range(X.shape[0]):
            r = rankdata(X[j], method="average").astype(np.int64)
            order = np.argsort(-r, kind="stable")
            pos = np.empty(n, dtype=np.int64)
            pos[order] = np.arange(1, n + 1)
            u = (n - pos + 1).astype(np.float64)
            w = r.astype(np.float64) ** alpha
            es[j] = (S @ (w * u)) / (S @ w) - (total - S @ u) / (n - k)
    return es


class GeneSets:
    """The C7 gene sets: split(human_entrez_gene, gs_name) of msigdbr 7.5.1, repeated entries expanded.

    path: a GMT file (one line per gene set: name, description, Entrez IDs, repeats written out).
    """

    def __init__(self, path):
        self.names, self.members = [], {}
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                entrez = [p.strip() for p in parts[2:] if p.strip()]
                self.names.append(parts[0])
                self.members[parts[0]] = np.array(entrez, dtype=object)

    def __len__(self):
        return len(self.names)

    @property
    def n_entries(self):
        return int(sum(len(v) for v in self.members.values()))


class SymbolMap:
    """SYMBOL -> ENTREZID of org.Hs.eg.db, the first Entrez ID of each symbol in the order of the package.

    This is clusterProfiler::bitr(gene, "SYMBOL", "ENTREZID") followed by dplyr::distinct(SYMBOL, .keep_all = TRUE).
    path: a table with the columns symbol, entrez, order.
    """

    def __init__(self, path):
        self.first = {}
        with open(path, encoding="utf-8") as fh:
            fh.readline()
            for line in fh:
                symbol, entrez = line.rstrip("\n").split("\t")[:2]
                self.first.setdefault(symbol, entrez)

    def index(self, genes):
        """Gene columns of the count table -> (mask of the columns kept, their Entrez IDs, {Entrez: row})."""
        genes = np.asarray(genes, dtype=object)
        keep = np.array([g in self.first for g in genes], dtype=bool)
        entrez = np.array([self.first[g] for g in genes[keep]], dtype=object)
        row_of = {}
        for i, e in enumerate(entrez):
            row_of.setdefault(str(e), i)                 # two symbols mapped to the same Entrez ID: the first one
        return keep, entrez, row_of


class Universe:
    """The expression matrix under one org.Hs.eg.db version: the columns kept, their Entrez IDs and the gene set matrix."""

    def __init__(self, genes, symbol_map, gene_sets):
        self.keep, self.entrez, row_of = symbol_map.index(genes)
        self.n_genes = len(self.entrez)
        self.S = membership_matrix(gene_sets.names, gene_sets.members, row_of, self.n_genes)
