
import pandas as pd
import numpy as np
import json
import os
import time
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score,
)

# Constants 

ML_FEATURES_DEFAULT = [
    "trip_distance", "fare_amount", "tip_amount", "total_amount",
    "passenger_count", "trip_duration_min", "speed_mph",
    "fare_per_mile", "pickup_hour", "pickup_dow",
]

RULE_DEFINITIONS = [
    ("neg_fare",         "fare_amount",     lambda x: x < 0),
    ("neg_distance",     "trip_distance",   lambda x: x < 0),
    ("zero_distance",    "trip_distance",   lambda x: x == 0),
    ("neg_passengers",   "passenger_count", lambda x: x < 0),
    ("zero_passengers",  "passenger_count", lambda x: x == 0),
    ("neg_tip",          "tip_amount",      lambda x: x < 0),
    ("neg_total",        "total_amount",    lambda x: x < 0),
    ("extreme_fare",     "fare_amount",     lambda x: x > 500),
    ("extreme_distance", "trip_distance",   lambda x: x > 200),
    ("extreme_passengers","passenger_count",lambda x: x > 6),
]

YELLOW_RENAME = {
    "tpep_pickup_datetime":  "pickup_datetime",
    "tpep_dropoff_datetime": "dropoff_datetime",
}
GREEN_RENAME = {
    "lpep_pickup_datetime":  "pickup_datetime",
    "lpep_dropoff_datetime": "dropoff_datetime",
}

MODEL_PATH    = "isolation_forest_model.pkl"
SCALER_PATH   = "feature_scaler.pkl"
METADATA_PATH = "model_metadata.json"


# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_taxi_data(yellow_path: str, green_path: str) -> pd.DataFrame:
    """
    Load and merge Yellow and Green taxi parquet files.
    Normalises datetime column names and adds a `taxi_type` column.
    Returns a combined DataFrame with a common set of columns.
    """
    yellow = pd.read_parquet(yellow_path)
    yellow["taxi_type"] = "yellow"
    yellow.rename(columns=YELLOW_RENAME, inplace=True)

    green = pd.read_parquet(green_path)
    green["taxi_type"] = "green"
    green.rename(columns=GREEN_RENAME, inplace=True)

    common = [
        "pickup_datetime", "dropoff_datetime", "passenger_count",
        "trip_distance", "fare_amount", "tip_amount", "total_amount",
        "payment_type", "PULocationID", "DOLocationID", "taxi_type",
    ]
    shared = list(set(common) & set(yellow.columns) & set(green.columns))
    df = pd.concat([yellow[shared], green[shared]], ignore_index=True)
    return df


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename datetime columns for either taxi type in a single DataFrame."""
    df = df.copy()
    for old, new in {**YELLOW_RENAME, **GREEN_RENAME}.items():
        if old in df.columns:
            df.rename(columns={old: new}, inplace=True)
    return df


# ══════════════════════════════════════════════════════════════════════════════
# RULE-BASED VALIDATION
# ══════════════════════════════════════════════════════════════════════════════

class RuleBasedValidator:
    """
    Validates records against pre-defined quality constraints.

    After calling `.validate(df)`, inspect:
        df['rule_flag']       — True if any rule was violated
        df['rule_violations'] — list of violated rule names per row
        .results_             — dict of {rule_name: violation_count}
    """

    def __init__(self, rules: list = None):
        self.rules    = rules or RULE_DEFINITIONS
        self.results_ = {}

    def validate(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["rule_violations"] = [[] for _ in range(len(df))]
        df["rule_flag"]        = False

        for rule_name, col, condition in self.rules:
            if col not in df.columns:
                continue
            null_mask = df[col].isnull()
            cond_mask = df[col].apply(
                lambda v: condition(v) if pd.notnull(v) else False
            )
            bad = null_mask | cond_mask
            df.loc[bad, "rule_violations"] = df.loc[bad, "rule_violations"].apply(
                lambda lst: lst + [rule_name]
            )
            df.loc[bad, "rule_flag"] = True
            self.results_[rule_name] = int(bad.sum())

        # Temporal ordering check
        if "pickup_datetime" in df.columns and "dropoff_datetime" in df.columns:
            pu = pd.to_datetime(df["pickup_datetime"], errors="coerce")
            do = pd.to_datetime(df["dropoff_datetime"], errors="coerce")
            bad_time = pu >= do
            df.loc[bad_time, "rule_violations"] = df.loc[bad_time, "rule_violations"].apply(
                lambda lst: lst + ["invalid_time_order"]
            )
            df.loc[bad_time, "rule_flag"] = True
            self.results_["invalid_time_order"] = int(bad_time.sum())

        return df

    def summary(self) -> pd.DataFrame:
        return (
            pd.DataFrame.from_dict(self.results_, orient="index", columns=["violation_count"])
            .sort_values("violation_count", ascending=False)
        )


# ══════════════════════════════════════════════════════════════════════════════
# FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds derived columns used by the Isolation Forest model:
        trip_duration_min, pickup_hour, pickup_dow, speed_mph, fare_per_mile
    """
    df = df.copy()
    if "pickup_datetime" in df.columns and "dropoff_datetime" in df.columns:
        pu = pd.to_datetime(df["pickup_datetime"],  errors="coerce")
        do = pd.to_datetime(df["dropoff_datetime"], errors="coerce")
        df["trip_duration_min"] = (do - pu).dt.total_seconds() / 60
        df["pickup_hour"]       = pu.dt.hour
        df["pickup_dow"]        = pu.dt.dayofweek

    if "trip_distance" in df.columns and "trip_duration_min" in df.columns:
        hours = (df["trip_duration_min"] / 60).replace(0, np.nan)
        df["speed_mph"] = df["trip_distance"] / hours

    if "fare_amount" in df.columns and "trip_distance" in df.columns:
        df["fare_per_mile"] = df["fare_amount"] / df["trip_distance"].replace(0, np.nan)

    return df


def build_feature_matrix(df: pd.DataFrame, ml_features: list = None) -> tuple:
    """
    Returns (X, used_features) where X is an imputed, Inf-free DataFrame
    ready to pass into a scaler/model.
    """
    ml_features = ml_features or ML_FEATURES_DEFAULT
    df_feat     = engineer_features(df)
    available   = [c for c in ml_features if c in df_feat.columns]
    X = df_feat[available].copy()
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    for col in X.columns:
        X[col].fillna(X[col].median(), inplace=True)
    return X, available


# ══════════════════════════════════════════════════════════════════════════════
# MODEL TRAINING & INFERENCE
# ══════════════════════════════════════════════════════════════════════════════

def train_isolation_forest(
    X_scaled: np.ndarray,
    contamination: float = 0.05,
    n_estimators: int    = 200,
    random_state: int    = 42,
) -> IsolationForest:
    """Train and return a fitted IsolationForest model."""
    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_scaled)
    return model


def run_full_pipeline(
    df: pd.DataFrame,
    model: IsolationForest,
    scaler: StandardScaler,
    ml_features: list    = None,
    contamination: float = 0.05,
) -> tuple:
    """
    Run the complete hybrid pipeline on `df`.

    Returns
    -------
    result_df : pd.DataFrame
        Input dataframe enriched with columns:
        rule_flag, rule_violations, ml_flag, anomaly_score,
        quarantine, quality_label
    stats : dict
        Summary counts and performance metrics.
    """
    ml_features = ml_features or ML_FEATURES_DEFAULT
    t0 = time.time()

    # Layer 1 — rule validation
    validator = RuleBasedValidator()
    df = validator.validate(df)

    # Layer 2 — ML anomaly detection
    ml_flag      = pd.Series(False, index=df.index)
    anomaly_scores = pd.Series(0.0, index=df.index)

    if model is not None and scaler is not None:
        try:
            X, _ = build_feature_matrix(df, ml_features)
            X_scaled = scaler.transform(X)
            preds  = model.predict(X_scaled)
            scores = model.score_samples(X_scaled)
            ml_flag        = pd.Series(preds == -1, index=df.index)
            anomaly_scores = pd.Series(scores,      index=df.index)
        except Exception as e:
            print(f"[utils] ML inference skipped: {e}")

    df["ml_flag"]       = ml_flag
    df["anomaly_score"] = anomaly_scores

    # Hybrid decision
    df["quarantine"]    = df["rule_flag"] | df["ml_flag"]
    df["quality_label"] = np.where(df["quarantine"], "QUARANTINED", "CLEAN")

    elapsed_ms = (time.time() - t0) * 1000
    n          = len(df)

    stats = {
        "total":        n,
        "clean":        int((~df["quarantine"]).sum()),
        "quarantine":   int(df["quarantine"].sum()),
        "rule_only":    int((df["rule_flag"] & ~df["ml_flag"]).sum()),
        "ml_only":      int((~df["rule_flag"] & df["ml_flag"]).sum()),
        "both":         int((df["rule_flag"] & df["ml_flag"]).sum()),
        "latency_ms":   round(elapsed_ms, 2),
        "throughput":   round(n / (elapsed_ms / 1000)) if elapsed_ms > 0 else 0,
        "rule_counts":  validator.results_,
    }
    return df, stats


# ══════════════════════════════════════════════════════════════════════════════
# EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def inject_synthetic_anomalies(
    df: pd.DataFrame,
    anomaly_ratio: float = 0.05,
    seed: int = 42,
) -> tuple:
    """
    Inject labelled anomalies into a clean DataFrame for supervised evaluation.
    Returns (modified_df, y_true) where y_true is 1 for anomalies, 0 for normal.
    """
    rng   = np.random.default_rng(seed)
    df    = df.copy()
    n_inj = int(len(df) * anomaly_ratio)
    idx   = rng.choice(df.index, size=n_inj, replace=False)
    n3    = n_inj // 3

    if "fare_amount" in df.columns:
        df.loc[idx[:n3], "fare_amount"]     = rng.uniform(800, 2000, n3)
    if "trip_distance" in df.columns:
        df.loc[idx[n3:2*n3], "trip_distance"] = rng.uniform(300, 700, n3)
    if "passenger_count" in df.columns:
        df.loc[idx[2*n3:], "passenger_count"] = rng.choice([-5, 0, 50, 99], len(idx[2*n3:]))

    y_true = np.zeros(len(df), dtype=int)
    y_true[df.index.get_indexer(idx)] = 1
    return df, y_true


def evaluate_pipeline(y_true: np.ndarray, y_pred: np.ndarray,
                      anomaly_scores: np.ndarray = None) -> dict:
    """
    Compute precision, recall, F1, ROC-AUC and return as a dict.
    Also prints a full classification report.
    """
    metrics = {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall":    recall_score(y_true, y_pred, zero_division=0),
        "f1":        f1_score(y_true, y_pred, zero_division=0),
        "roc_auc":   None,
    }
    if anomaly_scores is not None:
        try:
            metrics["roc_auc"] = roc_auc_score(y_true, anomaly_scores * -1)
        except Exception:
            pass

    print(classification_report(y_true, y_pred, target_names=["Normal", "Anomaly"]))
    return metrics


# ══════════════════════════════════════════════════════════════════════════════
# BENCHMARKING
# ══════════════════════════════════════════════════════════════════════════════

def benchmark_pipeline(
    df: pd.DataFrame,
    model: IsolationForest,
    scaler: StandardScaler,
    ml_features: list,
    batch_sizes: list = None,
) -> pd.DataFrame:
    """
    Measure latency and throughput for both Rule-Only and Hybrid pipelines
    across a range of batch sizes. Returns a summary DataFrame.
    """
    batch_sizes = batch_sizes or [1_000, 5_000, 10_000, 25_000, 50_000]
    results = []

    for bs in batch_sizes:
        sample = df.sample(min(bs, len(df)), random_state=42).reset_index(drop=True)

        # Rule-only
        t0 = time.time()
        RuleBasedValidator().validate(sample)
        rule_t = time.time() - t0

        # Hybrid
        t0 = time.time()
        run_full_pipeline(sample, model, scaler, ml_features)
        hybrid_t = time.time() - t0

        results.append({
            "batch_size":          bs,
            "rule_latency_ms":     round(rule_t   * 1000, 2),
            "hybrid_latency_ms":   round(hybrid_t * 1000, 2),
            "rule_throughput":     round(bs / rule_t)   if rule_t   > 0 else 0,
            "hybrid_throughput":   round(bs / hybrid_t) if hybrid_t > 0 else 0,
        })

    return pd.DataFrame(results)


# ══════════════════════════════════════════════════════════════════════════════
# PERSISTENCE
# ══════════════════════════════════════════════════════════════════════════════

def save_artifacts(
    model: IsolationForest,
    scaler: StandardScaler,
    metadata: dict,
    model_path: str    = MODEL_PATH,
    scaler_path: str   = SCALER_PATH,
    metadata_path: str = METADATA_PATH,
) -> None:
    """Persist model, scaler, and metadata JSON to disk."""
    joblib.dump(model,  model_path)
    joblib.dump(scaler, scaler_path)
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved: {model_path}, {scaler_path}, {metadata_path}")


def load_artifacts(
    model_path: str    = MODEL_PATH,
    scaler_path: str   = SCALER_PATH,
    metadata_path: str = METADATA_PATH,
) -> tuple:
    """
    Load model, scaler, and metadata from disk.
    Returns (model, scaler, metadata_dict).
    Missing files return None / empty dict gracefully.
    """
    model  = joblib.load(model_path)  if os.path.exists(model_path)  else None
    scaler = joblib.load(scaler_path) if os.path.exists(scaler_path) else None
    meta   = {}
    if os.path.exists(metadata_path):
        with open(metadata_path) as f:
            meta = json.load(f)
    return model, scaler, meta


# ══════════════════════════════════════════════════════════════════════════════
# PLOTTING HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def plot_rule_violations(rule_counts: dict, ax=None, save_path: str = None):
    df_v = (
        pd.DataFrame.from_dict(rule_counts, orient="index", columns=["count"])
        .sort_values("count", ascending=True)
    )
    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 4))
    df_v["count"].plot(kind="barh", ax=ax, color="steelblue", edgecolor="none")
    ax.set_title("Rule Violations per Constraint", fontweight="bold")
    ax.set_xlabel("Violation Count")
    if save_path:
        plt.tight_layout()
        plt.savefig(save_path, dpi=120)
    return ax


def plot_anomaly_scores(df_result: pd.DataFrame, ax=None, save_path: str = None):
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(df_result.loc[~df_result["ml_flag"], "anomaly_score"],
            bins=50, alpha=0.7, label="Normal",  color="#2ecc71", edgecolor="none")
    ax.hist(df_result.loc[df_result["ml_flag"],  "anomaly_score"],
            bins=50, alpha=0.7, label="Anomaly", color="#e74c3c", edgecolor="none")
    ax.set_title("Isolation Forest Anomaly Scores", fontweight="bold")
    ax.set_xlabel("Score (lower = more anomalous)")
    ax.set_ylabel("Count")
    ax.legend()
    if save_path:
        plt.tight_layout()
        plt.savefig(save_path, dpi=120)
    return ax


def plot_quality_pie(stats: dict, ax=None, save_path: str = None):
    labels = ["Clean", "Rule Only", "ML Only", "Both Layers"]
    sizes  = [stats["clean"], stats["rule_only"], stats["ml_only"], stats["both"]]
    colors = ["#2ecc71", "#3498db", "#e67e22", "#e74c3c"]
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 4))
    ax.pie(sizes, labels=labels, colors=colors, autopct="%1.1f%%", startangle=140)
    ax.set_title("Record Quality Breakdown", fontweight="bold")
    if save_path:
        plt.tight_layout()
        plt.savefig(save_path, dpi=120)
    return ax


def plot_benchmark(bench_df: pd.DataFrame, ax_lat=None, ax_thr=None, save_path: str = None):
    if ax_lat is None or ax_thr is None:
        fig, (ax_lat, ax_thr) = plt.subplots(1, 2, figsize=(12, 4))
    for ax, y1, y2, title, ylabel in [
        (ax_lat, "rule_latency_ms",  "hybrid_latency_ms",  "Latency (ms)",       "ms"),
        (ax_thr, "rule_throughput",  "hybrid_throughput",  "Throughput (rec/s)", "Records/sec"),
    ]:
        ax.plot(bench_df["batch_size"], bench_df[y1], marker="o", label="Rule-Only", linewidth=2)
        ax.plot(bench_df["batch_size"], bench_df[y2], marker="s", label="Hybrid",    linewidth=2)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Batch Size")
        ax.set_ylabel(ylabel)
        ax.legend()
    if save_path:
        plt.tight_layout()
        plt.savefig(save_path, dpi=120)
    return ax_lat, ax_thr
