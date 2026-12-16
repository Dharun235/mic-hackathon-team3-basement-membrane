"""Cluster membrane stretches and flag outliers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES = ["waviness", "n_bulges", "n_branch_points"]


def cluster_stretches(
    df: pd.DataFrame,
    seed: int = 42,
) -> tuple[pd.DataFrame, Any, Any, int, dict[int, float]]:
    """Standardise, PCA, k-means, and isolation-forest on *df*.

    Returns
    -------
    df : DataFrame
        Input with added columns: ``pc1``, ``pc2``, ``cluster``, ``outlier``.
    pca : PCA
        Fitted PCA object.
    scaler : StandardScaler
        Fitted scaler.
    best_k : int
        Number of clusters with highest silhouette score.
    scores : dict
        ``{k: silhouette_score}`` for each k tried.
    """
    X = df[FEATURES].values.astype(float)
    scaler = StandardScaler()
    X_std = scaler.fit_transform(X)

    pca = PCA(n_components=2, random_state=seed)
    pcs = pca.fit_transform(X_std)
    df = df.copy()
    df["pc1"] = pcs[:, 0]
    df["pc2"] = pcs[:, 1]

    scores: dict[int, float] = {}
    best_k, best_score = 3, -1.0
    for k in (3, 4, 5):
        km = KMeans(n_clusters=k, random_state=seed, n_init=10)
        labels = km.fit_predict(X_std)
        s = float(silhouette_score(X_std, labels))
        scores[k] = s
        if s > best_score:
            best_k, best_score = k, s

    km_best = KMeans(n_clusters=best_k, random_state=seed, n_init=10)
    df["cluster"] = km_best.fit_predict(X_std)

    iso = IsolationForest(contamination=0.05, random_state=seed)
    df["outlier"] = iso.fit_predict(X_std) == -1

    return df, pca, scaler, best_k, scores
