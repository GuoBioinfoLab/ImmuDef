# -*- coding: utf-8 -*-
"""Tests of the scoring pipeline: python -m pytest tests -p no:cacheprovider -q"""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import rankdata

from immudef.config import load_config
from immudef.counts import CountTable, align_to_reference, detect_orientation, read_counts
from immudef.defense_score import (DIMMU, IMMUNE_CLASSES, SCORE_619, classify_scores, defense_immune_score,
                                   latent_defense_score, scaler_from_dict)
from immudef.pipeline import load_calibration, run
from immudef.scoring import apply_feature_scale, load_gene_columns, ssgsea_scores
from immudef.ssgsea import GeneSets, SymbolMap, Universe, membership_matrix, ssgsea_es


def brute_es(x, sets_idx):
    """The ES by its definition, step by step: ties keep the row order and every repeated entry counts."""
    n = len(x)
    r = rankdata(x, method="average").astype(np.int64)
    order = sorted(range(n), key=lambda i: (-r[i], i))
    pos = {g: p + 1 for p, g in enumerate(order)}
    w = r.astype(float) ** 0.25
    out = []
    for idx in sets_idx:
        idx = [int(g) for g in idx]
        k = len(idx)
        a = sum(w[g] * (n - pos[g] + 1) for g in idx) / sum(w[g] for g in idx)
        b = (n * (n + 1) / 2 - sum(n - pos[g] + 1 for g in idx)) / (n - k)
        out.append(a - b)
    return np.array(out)


def small_problem(seed=0, n_genes=300, n_sets=12, n_samples=4):
    """Random counts and gene sets with repeated entries (Entrez IDs are the numbers 0..n_genes-1 as strings)."""
    rng, rng2 = np.random.default_rng(seed), np.random.default_rng(seed + 100)
    X = rng.poisson(3.0, size=(n_samples, n_genes))
    entrez = np.array([str(i) for i in range(n_genes)], dtype=object)
    row_of = {e: i for i, e in enumerate(entrez)}
    names, members = [f"SET{i}" for i in range(n_sets)], {}
    for nm in names:
        idx = rng2.choice(n_genes, size=int(rng2.integers(5, 40)), replace=True)       # with replacement: repeated entries
        members[nm] = np.array([str(i) for i in idx], dtype=object)
    S = membership_matrix(names, members, row_of, n_genes)
    return X, names, members, S


# ---------------------------------------------------------------- ssGSEA
def test_es_matches_definition_with_ties_and_duplicates():
    X, names, members, S = small_problem()
    E = ssgsea_es(X, S)
    for j in range(X.shape[0]):
        assert np.allclose(E[j], brute_es(X[j], [members[nm] for nm in names]), rtol=0, atol=1e-12)
    assert (S.data > 1).any(), "the test data should contain repeated entries"


def test_gene_sets_gmt_keeps_repeats_and_order(tmp_path):
    gmt = tmp_path / "sets.gmt"
    gmt.write_text("SET_B\tdescription\t1\t2\t2\t\nSET_A\t\t3\n", encoding="utf-8")
    gs = GeneSets(str(gmt))
    assert gs.names == ["SET_B", "SET_A"]                     # the order of the file
    assert gs.members["SET_B"].tolist() == ["1", "2", "2"] and gs.members["SET_A"].tolist() == ["3"]
    assert len(gs) == 2 and gs.n_entries == 4


def test_symbol_map_keeps_the_first_entrez(tmp_path):
    table = tmp_path / "map.tsv"
    table.write_text("symbol\tentrez\torder\nA\t1\t0\nA\t2\t1\nB\t3\t0\n", encoding="utf-8")
    sm = SymbolMap(str(table))
    assert sm.first == {"A": "1", "B": "3"}
    keep, entrez, row_of = sm.index(np.array(["A", "B", "C", "A"], dtype=object))
    assert keep.tolist() == [True, True, False, True] and entrez.tolist() == ["1", "3", "1"] and row_of == {"1": 0, "3": 1}


def test_reference_tables():
    """The C7 gene sets and the ID mappings of the repository: msigdbr 7.5.1 and the gene numbers of the historical calls."""
    cfg = load_config()
    gs = GeneSets(cfg["reference"]["gene_sets"])
    genes = load_gene_columns(cfg["reference"]["gene_columns"])
    assert len(gs) == 5219 and len(set(gs.names)) == 5219 and gs.n_entries == 1118964
    assert len(genes) == 60286 and len(set(genes)) == 60286
    sizes = {}
    for version, n in (("3.16.0", 39298), ("3.18.0", 39136)):
        u = Universe(genes, SymbolMap(cfg["reference"]["orgdb_tables"][version]), gs)
        assert u.n_genes == n and (np.asarray(u.S.sum(axis=1)).ravel() > 0).all()     # every set has matched entries
        sizes[version] = int(u.S.sum())
    assert sizes == {"3.16.0": 1112523, "3.18.0": 1110115}


def test_es_with_the_real_gene_sets_matches_the_definition():
    """4,000 genes of the training table with random counts: the ES of every gene set with a member equals the definition."""
    cfg = load_config()
    gs = GeneSets(cfg["reference"]["gene_sets"])
    sm = SymbolMap(cfg["reference"]["orgdb_tables"]["3.16.0"])
    genes = np.array([g for g in load_gene_columns(cfg["reference"]["gene_columns"]) if g in sm.first][:4000], dtype=object)
    x = np.random.default_rng(7).poisson(4.0, size=len(genes))
    u = Universe(genes, sm, gs)
    es = ssgsea_es(x[None, :], u.S)[0]
    k = np.asarray(u.S.sum(axis=1)).ravel()
    assert (k < len(genes)).all()
    row_of = {}                                     # an entry matches the first gene with that Entrez ID
    for i, e in enumerate(u.entrez.tolist()):
        row_of.setdefault(e, i)
    used = [i for i in range(len(gs)) if k[i] > 0]
    expected = brute_es(x, [[row_of[e] for e in gs.members[gs.names[i]] if e in row_of] for i in used])
    assert es[used] == pytest.approx(expected, rel=1e-12, abs=1e-9)      # abs: the ES of big sets is in the 1000s


def test_ssgsea_scores_divisor(tmp_path):
    X, names, members, S = small_problem()
    gmt = tmp_path / "sets.gmt"
    gmt.write_text("".join(nm + "\tdescription\t" + "\t".join(members[nm]) + "\n" for nm in names), encoding="utf-8")
    gs = GeneSets(str(gmt))
    table = tmp_path / "map.tsv"
    table.write_text("symbol\tentrez\torder\n" + "".join(f"G{i}\t{i}\t0\n" for i in range(300)), encoding="utf-8")
    sm = SymbolMap(str(table))
    counts = CountTable(["s1", "s2"], np.array([f"G{i}" for i in range(300)], dtype=object), X[:2])
    calls = pd.DataFrame({"range(max-min)": [100.0, 200.0], "org.Hs.eg.db": ["a", "b"], "n_genes": [300, 299]}, index=["X", "Y"])
    maps = {"a": sm, "b": sm, "3.16.0": sm}
    raw_true, entries = ssgsea_es(X[:2], S), int(S.sum())
    # a historical call: its divisor and its ID mapping version
    scores, raw, info = ssgsea_scores(counts, gs, maps, calls, call="X")
    assert info == {"divisor": 100.0, "strategy": "call", "call": "X", "orgdb": "a", "n_genes": 300,
                    "n_gene_set_entries": entries, "nearest_call": "X", "deviation_pct": 0.0}
    assert scores.index.tolist() == ["s1", "s2"] and scores.columns.tolist() == names
    assert np.allclose(scores.to_numpy() * 100.0, raw_true) and np.allclose(raw.to_numpy(), raw_true)
    info_y = ssgsea_scores(counts, gs, maps, calls, call="Y")[2]                    # the gene number differs: a warning
    assert info_y["orgdb"] == "b" and info_y["divisor"] == 200.0 and "warning" in info_y
    # a number: the default mapping version; the nearest call and the distance to it are reported
    value = ssgsea_scores(counts, gs, maps, calls, strategy="value", value=150.0)
    assert value[2] == {"divisor": 150.0, "strategy": "value", "call": None, "orgdb": "3.16.0", "n_genes": 300,
                        "n_gene_set_entries": entries, "nearest_call": "Y", "deviation_pct": -25.0}
    assert np.allclose(value[0].to_numpy() * 1.5, scores.to_numpy())
    # the range of the batch, as gsva() does for a cohort: a single sample is refused, a small batch gets a warning
    auto = ssgsea_scores(counts, gs, maps, calls, strategy="auto")
    span = float(raw_true.max() - raw_true.min())
    assert auto[2]["divisor"] == span and auto[2]["call"] is None and "not comparable" in auto[2]["warning"]
    assert np.allclose(auto[0].to_numpy() * span, raw_true)
    with pytest.raises(ValueError, match="at least two samples"):
        ssgsea_scores(CountTable(["s1"], counts.genes, X[:1]), gs, maps, calls, strategy="auto")
    with pytest.raises(ValueError, match="unknown call"):
        ssgsea_scores(counts, gs, maps, calls, call="nope")
    with pytest.raises(ValueError):
        ssgsea_scores(counts, gs, maps, calls)                                       # neither a call nor a divisor
    with pytest.raises(ValueError):
        ssgsea_scores(counts, gs, maps, calls, call="X", orgdb="b")                  # another version than the call
    with pytest.raises(ValueError):
        ssgsea_scores(counts, gs, maps, calls, strategy="nonsense")


def test_feature_scale():
    scale = pd.DataFrame({"lo": [0.0, 10.0], "hi": [5.0, 20.0]}, index=["f1", "f2"])
    frame = pd.DataFrame({"f2": [15.0, 10.0], "f1": [2.5, 0.0], "other": [1.0, 1.0]})
    out = apply_feature_scale(frame, scale)
    assert out.columns.tolist() == ["f1", "f2"] and np.array_equal(out.to_numpy(), [[0.5, 0.5], [0.0, 0.0]])
    with pytest.raises(KeyError):
        apply_feature_scale(frame.drop(columns="f2"), scale)


# ---------------------------------------------------------------- count tables
def test_read_counts_orientations(tmp_path):
    genes = ["DDX11L1", "WASH7P", "MIR6859-1"]
    sxg = tmp_path / "samples.csv"
    table = pd.DataFrame({"Run": ["s1", "s2"], "Disease Group": ["A", "B"], genes[0]: [1, 2.0], genes[1]: [0, 3], genes[2]: [7, 0]})
    table.to_csv(sxg, index=False)                                               # sample x gene, integer-valued floats
    counts, warnings = read_counts(str(sxg))
    assert counts.samples == ["s1", "s2"] and counts.genes.tolist() == genes
    assert counts.X.tolist() == [[1, 0, 7], [2, 3, 0]] and counts.X.dtype == np.int64 and warnings == []
    gxs = tmp_path / "genes.csv"
    pd.DataFrame({"Geneid": genes, "s1": [1, 0, 7]}).to_csv(gxs, index=False)   # gene x sample (featureCounts style)
    assert detect_orientation(pd.read_csv(gxs)) == "gene_x_sample"
    counts, _ = read_counts(str(gxs))
    assert counts.samples == ["s1"] and counts.genes.tolist() == genes and counts.X.tolist() == [[1, 0, 7]]
    tab = tmp_path / "genes.tsv"
    pd.DataFrame({"gene": genes, "s1": [1, 0, 7], "s2": [2, 3, 0]}).to_csv(tab, sep="\t", index=False)
    counts, _ = read_counts(str(tab))
    assert counts.samples == ["s1", "s2"] and counts.X.tolist() == [[1, 0, 7], [2, 3, 0]]
    two = tmp_path / "two_columns.csv"
    pd.DataFrame({"anything": genes, "s1": [1, 0, 7]}).to_csv(two, index=False)
    assert detect_orientation(pd.read_csv(two)) == "gene_x_sample"               # two columns only
    headless = tmp_path / "headless.csv"
    headless.write_text("s1\nDDX11L1,1\nWASH7P,0\nMIR6859-1,7\n", encoding="utf-8")   # first column without a name
    counts, _ = read_counts(str(headless))
    assert counts.samples == ["s1"] and counts.X.tolist() == [[1, 0, 7]]
    assert read_counts(str(sxg), "sample_x_gene")[0].X.tolist() == [[1, 0, 7], [2, 3, 0]]


def test_read_counts_rejects_bad_values(tmp_path):
    path = tmp_path / "bad.csv"
    for value, message in ((1.5, "not integers"), (-1, "negative"), (np.nan, "missing"), ("x", "non-numeric")):
        pd.DataFrame({"Run": ["s1"], "A": [value], "B": [2]}).to_csv(path, index=False)
        with pytest.raises(ValueError, match=message):
            read_counts(str(path))
    pd.DataFrame({"Run": ["s1"], "A": [1.5], "B": [2]}).to_csv(path, index=False)
    counts, warnings = read_counts(str(path), allow_non_integer=True)
    assert warnings and "not integers" in warnings[0] and counts.X.tolist() == [[2, 2]]
    pd.DataFrame({"Run": ["s1", "s1"], "A": [1, 2], "B": [3, 4]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="duplicated sample"):
        read_counts(str(path))
    pd.DataFrame({"Run": ["s1"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="at least two columns"):
        read_counts(str(path))


def test_duplicated_gene_names_are_rejected(tmp_path):
    path = tmp_path / "dup.csv"
    path.write_text("Geneid,s1\nA,1\nA,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicated gene"):
        read_counts(str(path))


def test_align_to_reference():
    ref = np.array(["A", "B", "C"], dtype=object)
    counts = CountTable(["s1"], ["B", "A", "extra", "C"], np.array([[2, 1, 9, 3]]))
    aligned, dropped = align_to_reference(counts, ref)
    assert aligned.genes.tolist() == ["A", "B", "C"] and aligned.X.tolist() == [[1, 2, 3]] and dropped == 1
    assert align_to_reference(aligned, ref)[1] == 0
    with pytest.raises(ValueError, match="1 of the 3 genes"):
        align_to_reference(CountTable(["s1"], ["A", "B"], np.array([[1, 2]])), ref)


# ---------------------------------------------------------------- scores
def loop_619(df, reference, features):
    array = reference[features].to_numpy()
    out = []
    for _, row in df.iterrows():
        v = row[features].to_numpy(dtype=np.float64)
        out.append(1 + np.sum(np.abs(array - v)) / np.sum(np.abs(array)) if np.sum(np.abs(v)) >= np.sum(np.abs(array))
                   else 1 - np.sum(np.abs(array - v)) / np.sum(np.abs(array)))
    return np.array(out)


def loop_latent(xy, ref, eps=1e-8):
    ref = np.asarray(ref, dtype=np.float64)
    out = []
    for _, row in xy.iterrows():
        dist = 1.0 - np.dot(ref, row.values) / ((np.linalg.norm(ref) * np.linalg.norm(row.values)) + eps)
        out.append(1.0 + dist if row["y"] >= ref[1] else 1.0 - dist)
    return np.array(out)


def test_defense_immune_score_matches_definition():
    feats = [f"f{i}" for i in range(12)]
    df = pd.DataFrame(np.random.default_rng(0).uniform(0, 1, size=(40, 12)), columns=feats)
    ref = df.iloc[:10].median()
    assert np.array_equal(defense_immune_score(df, ref, feats), loop_619(df, ref, feats))
    assert defense_immune_score(df, ref[feats].to_numpy(), feats).min() > 0
    assert defense_immune_score(df, ref, feats).max() < 2


def test_dimmu_score_matches_loop_in_both_dtypes():
    ref = np.array([0.6879, 0.6148])
    for dtype in (np.float32, np.float64):
        xy = pd.DataFrame(np.random.default_rng(1).uniform(0, 1, size=(500, 2)).astype(dtype), columns=["x", "y"])
        xy.loc[3, "y"] = dtype(ref[1])                     # exactly at the height of the reference point
        assert np.array_equal(latent_defense_score(xy, ref), loop_latent(xy, ref))
        s = latent_defense_score(xy, ref)
        assert s.min() >= -1 and s.max() <= 3 and (s[xy["y"].to_numpy() >= ref[1]] >= 1).all()
    scaler = scaler_from_dict({"min": [-3.5, -3.2], "max": [3.4, 3.2]})
    assert scaler.transform(np.zeros((1, 2), dtype=np.float32)).dtype == np.float32
    assert scaler.data_min_.tolist() == pytest.approx([-3.5, -3.2]) and scaler.data_max_.tolist() == pytest.approx([3.4, 3.2])


def test_classify_scores_boundaries():
    t = [0.9, 1.0, 1.1]
    s = np.array([0.5, 0.9, 0.95, 1.0, 1.1, 2.0])
    assert classify_scores(s, t).tolist() == ["Immunodeficiency", "Immunocompromised", "Immunocompromised",
                                               "Immunocompetent", "Immunoactive", "Immunoactive"]
    assert classify_scores([1.05], [1.1, 0.9, 1.0]).tolist() == ["Immunocompetent"]     # the thresholds are sorted
    with pytest.raises(ValueError):
        classify_scores(s, [0.9, 1.0])
    with pytest.raises(ValueError):
        classify_scores(s, t, classes=["a", "b", "c", "d"])


def test_calibration_files():
    cfg = load_config()
    sample, mu = load_calibration(cfg["reference"]["calibration"]), load_calibration(cfg["reference"]["calibration_mu"])
    assert sample["latent_mode"] == "sample" and mu["latent_mode"] == "mu"
    for calib in (sample, mu):
        assert len(calib["features"]) == 619 and len(set(calib["features"])) == 619
        assert calib["classes"] == IMMUNE_CLASSES and len(calib["thresholds_train"]) == 3
        assert len(calib["control_median"]) == 619 and set(calib["scaler"]) == {"min", "max"}
        assert len(calib["score_619_range"]) == 2 and calib["score_619_range"][0] < 1 < calib["score_619_range"][1]
    assert sample["healthy_reference_scaled"] != mu["healthy_reference_scaled"]


# ---------------------------------------------------------------- the whole pipeline
def synthetic_counts(path, seed=3, n=1):
    """Random counts over all 60,286 genes of the training count table."""
    genes = load_gene_columns(load_config()["reference"]["gene_columns"])
    x = np.random.default_rng(seed).poisson(6.0, size=(n, len(genes)))
    pd.DataFrame(x, columns=genes).assign(Run=[f"synthetic{i}" for i in range(n)]).set_index("Run").to_csv(path)
    return str(path)


def test_end_to_end_synthetic_sample(tmp_path):
    cfg = load_config()
    cfg.update(input=synthetic_counts(tmp_path / "counts.csv"), device="cpu")
    cfg["output"]["dir"] = str(tmp_path / "out")
    result = run(cfg, log=lambda *_: None)
    assert result.index.tolist() == ["synthetic0"]
    assert list(result.columns) == [SCORE_619, "Features_outside_0_1", "x", "y", "x_scaled", "y_scaled", DIMMU, "Immune_Status"]
    assert -1 <= result[DIMMU].iloc[0] <= 3 and result["Immune_Status"].iloc[0] in IMMUNE_CLASSES
    # the Defense Immune Score is 1 +/- the distance to the healthy controls, computed again from the written features
    calib = load_calibration(cfg["_calibration"])
    features = pd.read_csv(tmp_path / "out" / "ssgsea_features_scaled.csv", index_col=0)[calib["features"]]
    assert result[SCORE_619].iloc[0] == pytest.approx(defense_immune_score(features, pd.Series(calib["control_median"]), calib["features"])[0])
    for name, shape in (("immudef_scores.csv", (1, 8)), ("ssgsea_scores.csv", (1, 5219)), ("ssgsea_features_scaled.csv", (1, 2814))):
        assert pd.read_csv(tmp_path / "out" / name, index_col=0).shape == shape
    assert (tmp_path / "out" / "summary.txt").exists()
    # random counts are far from the training data: the 619-dim score lies outside the range of the training samples
    assert result["Features_outside_0_1"].iloc[0] > 0 and "outside the range of the training samples" in (tmp_path / "out" / "summary.txt").read_text(
        encoding="utf-8")
    with pytest.raises(FileExistsError):
        run(cfg, log=lambda *_: None)                              # nothing is overwritten
    cfg["output"]["overwrite"] = True
    cfg["latent"]["mode"] = "mu"
    cfg["_calibration"] = cfg["reference"]["calibration_mu"]
    again = run(cfg, log=lambda *_: None)
    assert abs(again[SCORE_619].iloc[0] - result[SCORE_619].iloc[0]) < 1e-12      # the same sample, the same counts
    assert not (tmp_path / "out" / "ssgsea_raw_es.csv").exists()
    # two samples scored as one batch: the divisor is the range of the batch, and a small batch gets a warning
    cfg["input"] = synthetic_counts(tmp_path / "two.csv", n=2)
    cfg["output"]["dir"] = str(tmp_path / "batch")
    cfg["divisor"]["strategy"] = "auto"
    both = run(cfg, log=lambda *_: None)
    assert both.index.tolist() == ["synthetic0", "synthetic1"]
    summary = (tmp_path / "batch" / "summary.txt").read_text(encoding="utf-8")
    assert "not comparable" in summary and "from this batch" in summary
