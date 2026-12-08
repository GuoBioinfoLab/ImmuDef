# -*- coding: utf-8 -*-
"""The two Defense Immune Scores and the 4 immune status classes (same formulas as the analysis notebooks)."""
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# The 4 immune status classes, by increasing score
IMMUNE_CLASSES = ["Immunodeficiency", "Immunocompromised", "Immunocompetent", "Immunoactive"]
SCORE_619 = "Defense_Immune_Score_619"        # score of the 619-dimensional immune feature vector
DIMMU = "DImmuScore"                           # Defense Immune Score in the latent space


def defense_immune_score(df, reference, features):
    """Defense Immune Score of the 619 immune features (manhattan_distance of the notebooks).

    reference: the median of the healthy controls for every feature (an array or a Series ordered like features).
    For every sample:
        d = sum|reference - sample| / sum|reference|
        the score is 1 + d when sum|sample| >= sum|reference|, otherwise 1 - d.
    """
    V = df[features].to_numpy(dtype=np.float64)
    ref = np.asarray(reference[features].to_numpy(dtype=np.float64) if hasattr(reference, "to_numpy") else reference,
                     dtype=np.float64)
    d = np.abs(V - ref).sum(axis=1) / np.abs(ref).sum()
    return np.where(np.abs(V).sum(axis=1) >= np.abs(ref).sum(), 1.0 + d, 1.0 - d)


def scaler_from_dict(d):
    """Rebuild the MinMaxScaler of the latent coordinates from its parameters {"min": [x, y], "max": [x, y]}.

    The coordinates of real samples are float32; refitting on float32 gives exactly the same scale_ and min_.
    """
    scaler = MinMaxScaler()
    scaler.fit(np.array([d["min"], d["max"]], dtype=np.float32))
    return scaler


def latent_defense_score(xy_scaled, reference, eps=1e-8):
    """Defense Immune Score in the latent space, i.e. the DImmuScore (directional_distance_score, cosine distance).

    xy_scaled: the scaled coordinates (columns x, y); the dtype is kept (float32 for real samples), which
    reproduces the row-by-row computation of the notebooks exactly. reference: the scaled reference point.
        cosine distance dist = 1 - cos(sample, reference);
        the score is 1 + dist when y of the sample is not below y of the reference point, otherwise 1 - dist,
        so it lies in [-1, 3].
    """
    vec = xy_scaled[["x", "y"]].to_numpy()
    ref = np.asarray(reference, dtype=np.float64)
    cos = vec @ ref / ((np.linalg.norm(ref) * np.linalg.norm(vec, axis=1)) + eps)
    return np.where(xy_scaled["y"].to_numpy() >= ref[1], 1.0 + (1.0 - cos), 1.0 - (1.0 - cos))


def classify_scores(scores, thresholds, classes=None):
    """Assign the immune status by three increasing thresholds (classify_by_thresholds of the notebooks)."""
    classes = classes or IMMUNE_CLASSES
    if list(classes) != IMMUNE_CLASSES:
        raise ValueError(f"classes must be {IMMUNE_CLASSES}")
    t = sorted(float(v) for v in thresholds)
    if len(t) != len(classes) - 1:
        raise ValueError("one threshold less than classes is needed")
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.full(scores.shape, classes[-1], dtype=object)
    labels[scores < t[0]] = classes[0]
    for k in range(1, len(classes) - 1):
        labels[(scores >= t[k - 1]) & (scores < t[k])] = classes[k]
    return labels
