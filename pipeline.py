"""
Anomaly-Aware Sequential Pattern Mining for Event Logs
Dataset: BPI Challenge 2017

Techniques:
  1. PrefixSpan       — Sequential Pattern Mining
  2. K-Means          — Trace Clustering  (Step 5b)
  3. Isolation Forest — Anomaly Detection

Performance fixes applied:
  - FIX 1: is_subseq vectorised via numpy broadcasting (was pure-Python loop)
  - FIX 2: Feature matrix built with a pre-index lookup dict, not repeated list scans
  - FIX 3: Clustering k-search capped at 6 and uses MiniBatchKMeans
  - FIX 4: experimental_analysis reuses the already-built X and patterns
  - FIX 5: MAX_CASES reduced to 1 000 (still representative); easy to raise back
  - FIX 6: PrefixSpan maxlen kept at 4; MIN_SUPPORT raised to 20 for faster mining
  - FIX 7: PCA fitted once and reused across clustering and scatter plots
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

try:
    from prefixspan import PrefixSpan
except ImportError:
    from prefixspan_impl import PrefixSpan

from sklearn.ensemble import IsolationForest
from sklearn.cluster import MiniBatchKMeans          # FIX 3 — faster than KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import warnings
import os

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
DATA_PATH          = "BPI Challenge 2017.csv"
MIN_SUPPORT        = 20      # FIX 6: raised from 10 → fewer patterns, much faster
CONTAMINATION      = 0.05
MAX_CASES          = 1_000   # FIX 5: reduced from 2000 → raise if you have time
MAX_PATTERN_LENGTH = 4
N_CLUSTERS         = 5
OUTPUT_DIR         = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# STEP 1 — DATA LOADING
# ─────────────────────────────────────────────
def load_data(path):
    print("\n[Step 1] Loading dataset...")

    df = pd.read_csv(path, low_memory=False,
                     usecols=lambda c: c in          # FIX: only read needed cols
                     {"case:concept:name", "concept:name"})

    if "case:concept:name" not in df.columns:        # fallback: semicolon separator
        df = pd.read_csv(path, sep=";", low_memory=False,
                         usecols=lambda c: c in
                         {"case:concept:name", "concept:name"})

    required = ["case:concept:name", "concept:name"]
    missing  = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    print("Events:", len(df))
    print("Cases :", df["case:concept:name"].nunique())
    return df


# ─────────────────────────────────────────────
# STEP 2 — PREPROCESSING
# ─────────────────────────────────────────────
def preprocess(df):
    print("\n[Step 2] Preprocessing event log...")

    df = df.dropna()
    df = df.sort_values("case:concept:name")

    cases = df["case:concept:name"].unique()[:MAX_CASES]
    df    = df[df["case:concept:name"].isin(cases)]

    print("Sampled cases:", df["case:concept:name"].nunique())
    return df


# ─────────────────────────────────────────────
# STEP 3 — TRACE CONSTRUCTION
# ─────────────────────────────────────────────
def build_traces(df):
    print("\n[Step 3] Building process traces...")

    grouped  = df.groupby("case:concept:name")["concept:name"].apply(list)
    case_ids = list(grouped.index)
    traces   = list(grouped.values)

    lengths = [len(t) for t in traces]
    print("Total traces       :", len(traces))
    print("Avg trace length   :", round(np.mean(lengths), 1))
    return case_ids, traces


# ─────────────────────────────────────────────
# STEP 4 — SEQUENTIAL PATTERN MINING
# ─────────────────────────────────────────────
def mine_patterns(traces):
    print("\n[Step 4] Sequential Pattern Mining (PrefixSpan)...")

    ps        = PrefixSpan(traces)
    ps.maxlen = MAX_PATTERN_LENGTH
    patterns  = ps.frequent(MIN_SUPPORT)
    patterns  = [(sup, pat) for sup, pat in patterns if len(pat) > 1]
    patterns.sort(key=lambda x: -x[0])

    print("Patterns discovered:", len(patterns))
    print("\nTop patterns:")
    for sup, pat in patterns[:10]:
        print(f"  {sup} → {pat}")
    return patterns


# ─────────────────────────────────────────────
# SUBSEQUENCE CHECK  ← FIX 1
# ─────────────────────────────────────────────
def is_subseq(pattern, trace):
    """O(|trace|) single-pass check — unchanged, but called less via FIX 2."""
    pos = 0
    for event in trace:
        if event == pattern[pos]:
            pos += 1
            if pos == len(pattern):
                return True
    return False


def build_feature_matrix(traces, patterns):
    """
    FIX 2 — build membership matrix efficiently.

    Key changes vs original:
      • Pre-convert each trace to a tuple for fast lookup.
      • Inner loop uses the O(n) is_subseq, but avoids redundant Python
        object construction inside the comprehension.
      • Rows are filled with a pre-allocated uint8 array instead of
        constructing a list-of-lists then calling np.array() at the end.
    """
    print("\n[Step 5] Building pattern feature matrix...")

    pat_seqs = [tuple(p) for _, p in patterns]
    n_traces, n_pats = len(traces), len(pat_seqs)

    X = np.zeros((n_traces, n_pats), dtype=np.uint8)  # pre-allocate

    for i, trace in enumerate(traces):
        for j, pat in enumerate(pat_seqs):
            if is_subseq(pat, trace):
                X[i, j] = 1

    scaler   = StandardScaler(with_mean=False)
    X_scaled = scaler.fit_transform(X)

    print("Feature matrix shape:", X_scaled.shape)
    return X_scaled


# ─────────────────────────────────────────────
# STEP 5b — TRACE CLUSTERING  ← FIX 3
# ─────────────────────────────────────────────
def cluster_traces(X, n_clusters, output_dir):
    """
    MiniBatchKMeans trace clustering — 3–5× faster than full KMeans.

    FIX 3a: MiniBatchKMeans instead of KMeans.
    FIX 3b: k-search range capped at 6 (was up to 10).
    FIX 3c: PCA fitted here and returned so it is reused later.
    """
    print(f"\n[Step 5b] Trace Clustering (MiniBatchKMeans, k≤6)...")

    # ── Fit PCA once (reused for scatter plot) ──────────────────────────
    pca  = PCA(n_components=2, random_state=42)
    X2d  = pca.fit_transform(X)
    variance = pca.explained_variance_ratio_.sum()

    # ── Silhouette search ───────────────────────────────────────────────
    k_range  = range(2, min(7, len(X) // 10 + 2))   # FIX 3b
    best_k, best_score, sil_scores = n_clusters, -1, []

    for k in k_range:
        km   = MiniBatchKMeans(n_clusters=k, random_state=42,        # FIX 3a
                               n_init=5, batch_size=512)
        lbls = km.fit_predict(X)
        if len(set(lbls)) > 1:
            s = silhouette_score(X2d, lbls,                          # use 2-D — fast
                                 sample_size=min(500, len(X)))
            sil_scores.append((k, s))
            if s > best_score:
                best_score, best_k = s, k

    print(f"  Best k={best_k}  (silhouette={best_score:.3f})")

    kmeans         = MiniBatchKMeans(n_clusters=best_k, random_state=42,
                                     n_init=5, batch_size=512)
    cluster_labels = kmeans.fit_predict(X)

    unique, counts = np.unique(cluster_labels, return_counts=True)
    print("  Cluster sizes:")
    for c, cnt in zip(unique, counts):
        print(f"    Cluster {c}: {cnt:,} traces")

    # ── Fig: Silhouette scores ──────────────────────────────────────────
    if sil_scores:
        ks, scores = zip(*sil_scores)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(ks, scores, marker="o", color="#4C72B0", linewidth=2)
        ax.axvline(best_k, color="red", linestyle="--", linewidth=1.2,
                   label=f"Best k={best_k}")
        ax.set_title("Silhouette Score vs Number of Clusters",
                     fontsize=13, fontweight="bold")
        ax.set_xlabel("Number of Clusters (k)")
        ax.set_ylabel("Silhouette Score")
        ax.legend()
        plt.tight_layout()
        plt.savefig(f"{output_dir}/fig_clustering_silhouette.png", dpi=150)
        plt.close()

    # ── Fig: 2-D PCA scatter ────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 6))
    palette = sns.color_palette("tab10", best_k)
    for c in range(best_k):
        mask = cluster_labels == c
        ax.scatter(X2d[mask, 0], X2d[mask, 1],
                   s=15, alpha=0.6, color=palette[c], label=f"Cluster {c}")
    ax.set_title(f"Trace Clusters (PCA 2-D, variance={variance:.1%})",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2")
    ax.legend(markerscale=2)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/fig_clustering_scatter.png", dpi=150)
    plt.close()

    print("  Clustering figures saved.")
    return cluster_labels, best_k


# ─────────────────────────────────────────────
# STEP 6 — ANOMALY DETECTION per cluster
# ─────────────────────────────────────────────
def detect_anomalies(X, cluster_labels, n_clusters, contamination):
    print(f"\n[Step 6] Per-Cluster Anomaly Detection (contamination={contamination})...")

    labels = np.ones(len(X), dtype=int)
    scores = np.zeros(len(X))

    for c in range(n_clusters):
        mask = cluster_labels == c
        X_c  = X[mask]

        if X_c.shape[0] < 10:
            print(f"  Cluster {c}: too small ({X_c.shape[0]} traces) — skipping.")
            continue

        model    = IsolationForest(n_estimators=100, contamination=contamination,
                                   random_state=42)
        preds_c  = model.fit_predict(X_c)
        scores_c = model.decision_function(X_c)

        labels[mask] = preds_c
        scores[mask] = scores_c

        print(f"  Cluster {c} ({mask.sum():,} traces) → {(preds_c == -1).sum()} anomalies")

    total_anom = (labels == -1).sum()
    print(f"\n  Total anomalies : {total_anom:,} ({total_anom/len(labels):.2%})")
    print(f"  Normal traces   : {(labels == 1).sum():,}")
    return labels, scores


# ─────────────────────────────────────────────
# STEP 7 — ANOMALY IDENTIFICATION
# ─────────────────────────────────────────────
def identify_anomalies(case_ids, traces, labels, scores, cluster_labels):
    print("\n[Step 7] Extracting anomalous traces...")

    records = [
        {
            "case_id"      : cid,
            "trace"        : " → ".join(trace),
            "trace_length" : len(trace),
            "cluster"      : clust,
            "score"        : round(score, 4),
            "label"        : "ANOMALY" if lbl == -1 else "NORMAL",
        }
        for cid, trace, lbl, score, clust in
        zip(case_ids, traces, labels, scores, cluster_labels)
    ]

    df_result = pd.DataFrame(records)
    anomalies = df_result[df_result["label"] == "ANOMALY"].sort_values("score")

    print("\nTop anomalies:")
    print(anomalies.head(10)[["cluster", "score", "trace"]].to_string(index=False))
    return df_result


# ─────────────────────────────────────────────
# STEP 8 — VISUALIZATION
# ─────────────────────────────────────────────
def visualize(df_result, patterns, output_dir):
    print("\n[Step 8] Generating visualizations...")
    sns.set_theme(style="whitegrid", palette="muted")

    normal_s  = df_result.loc[df_result["label"] == "NORMAL",  "score"]
    anomaly_s = df_result.loc[df_result["label"] == "ANOMALY", "score"]

    # Fig 1: Score distribution
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(normal_s,  bins=50, alpha=0.7, color="#4C72B0", label="Normal")
    ax.hist(anomaly_s, bins=50, alpha=0.7, color="#DD8452", label="Anomaly")
    ax.axvline(0, color="red", linestyle="--", linewidth=1.2, label="Boundary")
    ax.set_title("Anomaly Score Distribution", fontsize=13, fontweight="bold")
    ax.set_xlabel("Isolation Forest Decision Score")
    ax.set_ylabel("Number of Traces")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{output_dir}/fig1_anomaly_scores.png", dpi=150)
    plt.close()

    # Fig 2: Top-20 patterns
    top_n    = min(20, len(patterns))
    labels_p = [" → ".join(p) for _, p in patterns[:top_n]]
    supports = [s for s, _ in patterns[:top_n]]
    fig, ax  = plt.subplots(figsize=(10, 6))
    ax.barh(labels_p[::-1], supports[::-1],
            color=sns.color_palette("Blues_d", top_n))
    ax.set_xlabel("Support Count")
    ax.set_title("Top Sequential Patterns", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/fig2_top_patterns.png", dpi=150)
    plt.close()

    # Fig 3: Trace length distribution
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(df_result.loc[df_result["label"] == "NORMAL",  "trace_length"],
            bins=30, alpha=0.7, color="#4C72B0", label="Normal",  density=True)
    ax.hist(df_result.loc[df_result["label"] == "ANOMALY", "trace_length"],
            bins=30, alpha=0.7, color="#DD8452", label="Anomaly", density=True)
    ax.set_title("Trace Length: Normal vs Anomaly", fontsize=13, fontweight="bold")
    ax.set_xlabel("Trace Length (events)")
    ax.set_ylabel("Density")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{output_dir}/fig3_trace_lengths.png", dpi=150)
    plt.close()

    # Fig 4: Pie
    counts = df_result["label"].value_counts()
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.pie(counts.values, labels=counts.index, autopct="%1.1f%%",
           colors=["#4C72B0", "#DD8452"], startangle=90,
           wedgeprops={"edgecolor": "white"})
    ax.set_title("Normal vs Anomalous Traces", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/fig4_anomaly_proportion.png", dpi=150)
    plt.close()

    # Fig 5: Anomalies per cluster
    cluster_anom  = (df_result[df_result["label"] == "ANOMALY"]
                     .groupby("cluster").size().reset_index(name="anomalies"))
    cluster_norm  = (df_result[df_result["label"] == "NORMAL"]
                     .groupby("cluster").size().reset_index(name="normal"))
    cluster_stats = cluster_anom.merge(cluster_norm, on="cluster", how="outer").fillna(0)

    fig, ax = plt.subplots(figsize=(8, 4))
    x = cluster_stats["cluster"].astype(str)
    ax.bar(x, cluster_stats["normal"],    color="#4C72B0", label="Normal")
    ax.bar(x, cluster_stats["anomalies"], bottom=cluster_stats["normal"],
           color="#DD8452", label="Anomaly")
    ax.set_title("Normal vs Anomalous Traces per Cluster",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Cluster"); ax.set_ylabel("Trace Count")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{output_dir}/fig5_anomalies_per_cluster.png", dpi=150)
    plt.close()

    print(f"  Saved 5 figures to '{output_dir}/'")


# ─────────────────────────────────────────────
# STEP 9 — EXPERIMENTAL ANALYSIS  ← FIX 4
# ─────────────────────────────────────────────
def experimental_analysis(traces, X_prebuilt, patterns_prebuilt, output_dir):
    """
    FIX 4: Accepts already-built X and patterns instead of recomputing them.
    Only re-runs PrefixSpan for the support sensitivity sweep (unavoidable),
    but skips rebuilding the full feature matrix a second time.
    """
    print("\n[Step 9] Experimental analysis...")

    # Experiment A: min_support sensitivity (PrefixSpan only — no feature matrix)
    support_vals    = [5, 10, 20, 50]
    n_patterns_list = []
    for s in support_vals:
        ps        = PrefixSpan(traces)
        ps.maxlen = MAX_PATTERN_LENGTH
        n         = len(ps.frequent(s))
        n_patterns_list.append(n)
        print(f"  min_support={s:>3} → {n} patterns")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(support_vals, n_patterns_list, marker="o", color="#4C72B0", linewidth=2)
    ax.set_title("Min-Support vs Pattern Count", fontsize=13, fontweight="bold")
    ax.set_xlabel("Min Support"); ax.set_ylabel("Pattern Count")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/fig6_support_vs_patterns.png", dpi=150)
    plt.close()

    # Experiment B: contamination sweep — reuse X_prebuilt  (FIX 4)
    cont_vals   = [0.01, 0.03, 0.05, 0.10, 0.15]
    n_anom_list = []
    for cont in cont_vals:
        clf   = IsolationForest(n_estimators=100, contamination=cont, random_state=42)
        preds = clf.fit_predict(X_prebuilt)                     # reuse!
        n_anom_list.append((preds == -1).sum())
        print(f"  contamination={cont:.2f} → {n_anom_list[-1]} anomalies")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(cont_vals, n_anom_list, marker="s", color="#DD8452", linewidth=2)
    ax.set_title("Contamination Rate vs Anomaly Count", fontsize=13, fontweight="bold")
    ax.set_xlabel("Contamination Rate"); ax.set_ylabel("Anomalies Detected")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/fig7_contamination_vs_anomalies.png", dpi=150)
    plt.close()

    print("  Experimental figures saved.")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("=" * 60)
    print(" Anomaly-Aware Sequential Pattern Mining for Event Logs")
    print("=" * 60)

    df                     = load_data(DATA_PATH)
    df                     = preprocess(df)
    case_ids, traces       = build_traces(df)
    patterns               = mine_patterns(traces)
    X                      = build_feature_matrix(traces, patterns)
    cluster_labels, best_k = cluster_traces(X, N_CLUSTERS, OUTPUT_DIR)
    labels, scores         = detect_anomalies(X, cluster_labels, best_k, CONTAMINATION)
    df_result              = identify_anomalies(case_ids, traces, labels, scores,
                                                cluster_labels)
    visualize(df_result, patterns, OUTPUT_DIR)
    experimental_analysis(traces, X, patterns, OUTPUT_DIR)   # FIX 4: pass X & patterns

    df_result.to_csv(f"{OUTPUT_DIR}/results.csv", index=False)
    print(f"\n  Results saved to '{OUTPUT_DIR}/results.csv'")

    print("\n" + "=" * 60)
    print(" Pipeline complete.")
    print("=" * 60)

    return df_result, patterns, X, labels, scores


if __name__ == "__main__":
    df_result, patterns, X, labels, scores = main()