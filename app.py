import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import time
import json
import os
import joblib
import io
import tempfile

st.set_page_config(
    page_title="Data Quality Management System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem; border-radius: 12px; margin-bottom: 1.5rem; color: white;
    }
    .metric-card {
        background: #f8f9fa; border-radius: 10px;
        padding: 1rem; border-left: 4px solid #0f3460;
        margin-bottom: 0.5rem;
    }
    .status-clean    { color: #27ae60; font-weight: bold; }
    .status-flagged  { color: #e74c3c; font-weight: bold; }
    .status-warning  { color: #f39c12; font-weight: bold; }
    .section-header  { border-bottom: 2px solid #0f3460; padding-bottom: 0.3rem; margin-bottom: 1rem; }
    [data-testid="stSidebar"] { background: #1a1a2e; color: white; }
</style>
""", unsafe_allow_html=True)

ML_FEATURES_DEFAULT = [
    'trip_distance', 'fare_amount', 'tip_amount', 'total_amount',
    'passenger_count', 'trip_duration_min', 'speed_mph',
    'fare_per_mile', 'pickup_hour', 'pickup_dow'
]

RULE_DEFS = [
    ("neg_fare",        "fare_amount",    lambda x: x < 0),
    ("neg_distance",    "trip_distance",  lambda x: x < 0),
    ("zero_distance",   "trip_distance",  lambda x: x == 0),
    ("neg_passengers",  "passenger_count",lambda x: x < 0),
    ("zero_passengers", "passenger_count",lambda x: x == 0),
    ("neg_tip",         "tip_amount",     lambda x: x < 0),
    ("neg_total",       "total_amount",   lambda x: x < 0),
    ("extreme_fare",    "fare_amount",    lambda x: x > 500),
    ("extreme_dist",    "trip_distance",  lambda x: x > 200),
    ("extreme_pass",    "passenger_count",lambda x: x > 6),
]


def apply_rule_validation(df: pd.DataFrame):
    df = df.copy()
    df['rule_violations'] = [[] for _ in range(len(df))]
    df['rule_flag']        = False
    rule_counts = {}

    for rule_name, col, condition in RULE_DEFS:
        if col not in df.columns:
            continue
        null_mask = df[col].isnull()
        cond_mask = df[col].apply(lambda v: condition(v) if pd.notnull(v) else False)
        bad = null_mask | cond_mask
        df.loc[bad, 'rule_violations'] = df.loc[bad, 'rule_violations'].apply(
            lambda lst: lst + [rule_name]
        )
        df.loc[bad, 'rule_flag'] = True
        rule_counts[rule_name] = int(bad.sum())

    if 'pickup_datetime' in df.columns and 'dropoff_datetime' in df.columns:
        bad_time = pd.to_datetime(df['pickup_datetime'], errors='coerce') >= \
                   pd.to_datetime(df['dropoff_datetime'], errors='coerce')
        df.loc[bad_time, 'rule_violations'] = df.loc[bad_time, 'rule_violations'].apply(
            lambda lst: lst + ['invalid_time_order']
        )
        df.loc[bad_time, 'rule_flag'] = True
        rule_counts['invalid_time_order'] = int(bad_time.sum())

    return df, rule_counts


def compute_features(df: pd.DataFrame, ml_features: list) -> pd.DataFrame:
    df = df.copy()
    if 'pickup_datetime' in df.columns and 'dropoff_datetime' in df.columns:
        df['pickup_datetime']  = pd.to_datetime(df['pickup_datetime'],  errors='coerce')
        df['dropoff_datetime'] = pd.to_datetime(df['dropoff_datetime'], errors='coerce')
        df['trip_duration_min'] = (
            df['dropoff_datetime'] - df['pickup_datetime']
        ).dt.total_seconds() / 60
        df['pickup_hour'] = df['pickup_datetime'].dt.hour
        df['pickup_dow']  = df['pickup_datetime'].dt.dayofweek

    if 'trip_distance' in df.columns and 'trip_duration_min' in df.columns:
        df['speed_mph'] = df['trip_distance'] / (
            df['trip_duration_min'] / 60
        ).replace(0, np.nan)

    if 'fare_amount' in df.columns and 'trip_distance' in df.columns:
        df['fare_per_mile'] = df['fare_amount'] / df['trip_distance'].replace(0, np.nan)

    available = [c for c in ml_features if c in df.columns]
    X = df[available].copy()
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    for col in X.columns:
        X[col].fillna(X[col].median(), inplace=True)
    return X, available


@st.cache_resource
def load_model_artifacts():
    model, scaler, meta = None, None, {}
    if os.path.exists('isolation_forest_model.pkl'):
        model  = joblib.load('isolation_forest_model.pkl')
    if os.path.exists('feature_scaler.pkl'):
        scaler = joblib.load('feature_scaler.pkl')
    if os.path.exists('model_metadata.json'):
        with open('model_metadata.json') as f:
            meta = json.load(f)
    return model, scaler, meta


def run_full_pipeline(df: pd.DataFrame, model, scaler, ml_features, contamination):
    t0 = time.time()

    # Rule-based validation
    df, rule_counts = apply_rule_validation(df)

    # ML features
    X, used_features = compute_features(df, ml_features)

    # If no model, fall back to rule-only
    ml_flag = pd.Series(False, index=df.index)
    anomaly_scores = pd.Series(0.0, index=df.index)
    if model is not None and scaler is not None and len(used_features) > 0:
        try:
            X_scaled = scaler.transform(X)
            preds = model.predict(X_scaled)
            scores = model.score_samples(X_scaled)
            ml_flag = pd.Series(preds == -1, index=df.index)
            anomaly_scores = pd.Series(scores, index=df.index)
        except Exception:
            pass

    df['ml_flag']       = ml_flag
    df['anomaly_score'] = anomaly_scores
    df['quarantine']    = df['rule_flag'] | df['ml_flag']
    df['quality_label'] = np.where(df['quarantine'], 'QUARANTINED', 'CLEAN')

    latency_ms = (time.time() - t0) * 1000

    stats = {
        'total':       len(df),
        'clean':       int((~df['quarantine']).sum()),
        'quarantine':  int(df['quarantine'].sum()),
        'rule_only':   int((df['rule_flag'] & ~df['ml_flag']).sum()),
        'ml_only':     int((~df['rule_flag'] & df['ml_flag']).sum()),
        'both':        int((df['rule_flag'] & df['ml_flag']).sum()),
        'latency_ms':  round(latency_ms, 2),
        'throughput':  round(len(df) / (latency_ms / 1000)) if latency_ms > 0 else 0,
        'rule_counts': rule_counts,
    }
    return df, stats

with st.sidebar:
    page = st.radio(
        "Navigation",
        ["Dashboard", "Run Pipeline", "Browse Results",
         "Model Info"],
        label_visibility="collapsed"
    )
    st.divider()
    st.markdown("**Model Configuration**")
    contamination = st.slider("Contamination Rate", 0.01, 0.20, 0.05, 0.01,
                               help="Expected proportion of anomalies")
    show_advanced = st.checkbox("Show advanced options", False)

model, scaler, meta = load_model_artifacts()
model_loaded = model is not None and scaler is not None

if page == "Dashboard":
    st.markdown("""
    <div class="main-header">
        <h1>Automated Data Quality Management System</h1>
    </div>
    """, unsafe_allow_html=True)

    if meta:
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Total Records",       f"{meta.get('total_records', 0):,}")
        col2.metric("Clean Records",       f"{meta.get('clean_records', 0):,}",
                    delta=f"{meta.get('clean_records',0)/meta.get('total_records',1)*100:.1f}%")
        col3.metric("Quarantined",         f"{meta.get('quarantine_records', 0):,}",
                    delta=f"-{meta.get('quarantine_records',0)/meta.get('total_records',1)*100:.1f}%",
                    delta_color="inverse")
        col4.metric("Precision",           f"{meta.get('precision', 0):.4f}")
        col5.metric("F1-Score",            f"{meta.get('f1', 0):.4f}")
    else:
        st.info("Run the Jupyter notebook to generate model artifacts.")

    st.divider()

    if meta:
        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown("#### Quality Breakdown")
            total = meta.get('total_records', 1)
            clean = meta.get('clean_records', 0)
            quar  = meta.get('quarantine_records', 0)

            fig, ax = plt.subplots(figsize=(5, 4))
            ax.pie([clean, quar],
                   labels=['Clean', 'Quarantined'],
                   colors=['#2ecc71', '#e74c3c'],
                   autopct='%1.1f%%', startangle=140)
            ax.set_title('Record Quality Distribution', fontweight='bold')
            st.pyplot(fig)
            plt.close()

        with col_b:
            st.markdown("#### Evaluation Metrics")
            fig, ax = plt.subplots(figsize=(5, 4))
            metrics = {
                'Precision': meta.get('precision', 0),
                'Recall':    meta.get('recall', 0),
                'F1-Score':  meta.get('f1', 0),
            }
            if meta.get('roc_auc'):
                metrics['ROC-AUC'] = meta['roc_auc']

            bars = ax.bar(list(metrics.keys()), list(metrics.values()),
                          color=['#3498db', '#e67e22', '#2ecc71', '#9b59b6'][:len(metrics)],
                          edgecolor='none')
            for bar, val in zip(bars, metrics.values()):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{val:.3f}', ha='center', va='bottom', fontweight='bold')
            ax.set_ylim(0, 1.15)
            ax.set_title('Detection Metrics', fontweight='bold')
            st.pyplot(fig)
            plt.close()

        # Rule violation summary
        if meta.get('rule_violation_summary'):
            st.markdown("#### Rule Violation Summary")
            rv = pd.DataFrame.from_dict(
                meta['rule_violation_summary'], orient='index',
                columns=['Violations']
            ).sort_values('Violations', ascending=False)
            fig, ax = plt.subplots(figsize=(10, 4))
            rv['Violations'].plot(kind='barh', ax=ax, color='steelblue', edgecolor='none')
            ax.set_title('Rule Violations by Constraint', fontweight='bold')
            ax.set_xlabel('Count')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        # Benchmark
        if meta.get('benchmark'):
            st.markdown("#### Performance Benchmark")
            bench_df = pd.DataFrame(meta['benchmark'])
            col1, col2 = st.columns(2)
            with col1:
                fig, ax = plt.subplots(figsize=(5, 3))
                ax.plot(bench_df['batch_size'], bench_df['rule_latency_ms'],
                        marker='o', label='Rule-Only', linewidth=2)
                ax.plot(bench_df['batch_size'], bench_df['hybrid_latency_ms'],
                        marker='s', label='Hybrid', linewidth=2)
                ax.set_title('Latency (ms) vs Batch Size')
                ax.set_xlabel('Batch Size')
                ax.legend()
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
            with col2:
                fig, ax = plt.subplots(figsize=(5, 3))
                ax.plot(bench_df['batch_size'], bench_df['rule_throughput'],
                        marker='o', label='Rule-Only', linewidth=2)
                ax.plot(bench_df['batch_size'], bench_df['hybrid_throughput'],
                        marker='s', label='Hybrid', linewidth=2)
                ax.set_title('Throughput (records/sec)')
                ax.set_xlabel('Batch Size')
                ax.legend()
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

    if not meta:
        st.warning("No model_metadata.json found. Run the notebook first.")

elif page == "Run Pipeline":
    st.header("Run Data Quality Pipeline")
    st.markdown(
        "Upload your taxi parquet file(s) to run the full hybrid validation pipeline in real time."
    )

    tab1, tab2 = st.tabs(["Upload & Process", " Manual Record Entry"])

    with tab1:
        uploaded_files = st.file_uploader(
            "Upload Yellow or Green Taxi Parquet files",
            type=['parquet', 'csv'],
            accept_multiple_files=True
        )

        if uploaded_files:
            dfs = []
            for uf in uploaded_files:
                try:
                    if uf.name.endswith('.parquet'):
                        tmp = pd.read_parquet(uf)
                    else:
                        tmp = pd.read_csv(uf)

                    # Normalise datetime column names
                    for old, new in [
                        ('tpep_pickup_datetime', 'pickup_datetime'),
                        ('tpep_dropoff_datetime', 'dropoff_datetime'),
                        ('lpep_pickup_datetime', 'pickup_datetime'),
                        ('lpep_dropoff_datetime', 'dropoff_datetime'),
                    ]:
                        if old in tmp.columns:
                            tmp.rename(columns={old: new}, inplace=True)
                    dfs.append(tmp)
                    st.success(f"Loaded `{uf.name}` — {len(tmp):,} records")
                except Exception as e:
                    st.error(f"Error loading `{uf.name}`: {e}")

            if dfs:
                df_input = pd.concat(dfs, ignore_index=True)

                if show_advanced:
                    sample_size = st.number_input(
                        "Sample size (0 = all)", 0, len(df_input), 0
                    )
                    if sample_size > 0:
                        df_input = df_input.sample(sample_size, random_state=42).reset_index(drop=True)

                ml_features = meta.get('ml_features', ML_FEATURES_DEFAULT) if meta else ML_FEATURES_DEFAULT

                if st.button("▶ Run Pipeline", type="primary"):
                    with st.spinner("Running hybrid data quality pipeline..."):
                        result_df, stats = run_full_pipeline(
                            df_input, model, scaler, ml_features, contamination
                        )

                    st.success("Pipeline complete!")
                    st.divider()

                    # Metrics
                    c1, c2, c3, c4, c5 = st.columns(5)
                    c1.metric("Total",       f"{stats['total']:,}")
                    c2.metric("Clean",     f"{stats['clean']:,}")
                    c3.metric("Quarantined", f"{stats['quarantine']:,}")
                    c4.metric("Latency",   f"{stats['latency_ms']:.0f} ms")
                    c5.metric("Throughput", f"{stats['throughput']:,} rec/s")

                    col_l, col_r = st.columns(2)
                    with col_l:
                        st.markdown("**Quality Breakdown**")
                        fig, ax = plt.subplots(figsize=(4, 3))
                        ax.pie(
                            [stats['clean'], stats['rule_only'],
                             stats['ml_only'], stats['both']],
                            labels=['Clean', 'Rule Only', 'ML Only', 'Both'],
                            colors=['#2ecc71', '#3498db', '#e67e22', '#e74c3c'],
                            autopct='%1.1f%%'
                        )
                        st.pyplot(fig)
                        plt.close()

                    with col_r:
                        if 'anomaly_score' in result_df.columns:
                            st.markdown("**Anomaly Score Distribution**")
                            fig, ax = plt.subplots(figsize=(4, 3))
                            ax.hist(result_df.loc[~result_df['ml_flag'], 'anomaly_score'],
                                    bins=40, alpha=0.7, label='Normal',
                                    color='#2ecc71', edgecolor='none')
                            ax.hist(result_df.loc[result_df['ml_flag'], 'anomaly_score'],
                                    bins=40, alpha=0.7, label='Anomaly',
                                    color='#e74c3c', edgecolor='none')
                            ax.set_xlabel('Score')
                            ax.legend()
                            plt.tight_layout()
                            st.pyplot(fig)
                            plt.close()

                    # Rule violation summary
                    if stats['rule_counts']:
                        st.markdown("**Rule Violations**")
                        rv_df = pd.DataFrame.from_dict(
                            stats['rule_counts'], orient='index', columns=['Count']
                        ).sort_values('Count', ascending=False)
                        st.dataframe(rv_df, use_container_width=True)

                    # Preview tables
                    st.subheader("Quarantined Records (preview)")
                    quar_preview = result_df[result_df['quarantine']].head(100)
                    st.dataframe(quar_preview, use_container_width=True)

                    # Download
                    st.markdown("**Download Results**")
                    col_d1, col_d2 = st.columns(2)
                    with col_d1:
                        clean_csv = result_df[~result_df['quarantine']].to_csv(index=False).encode()
                        st.download_button("⬇ Clean Records (CSV)", clean_csv,
                                           "clean_records.csv", "text/csv")
                    with col_d2:
                        quar_csv = result_df[result_df['quarantine']].to_csv(index=False).encode()
                        st.download_button("⬇ Quarantined Records (CSV)", quar_csv,
                                           "quarantined_records.csv", "text/csv")

        else:
            st.info("Upload one or more `.parquet` or `.csv` files to begin.")

    with tab2:
        st.markdown("Enter a single trip record manually to test the pipeline.")
        with st.form("manual_entry"):
            c1, c2, c3 = st.columns(3)
            fare_amount    = c1.number_input("Fare Amount ($)", -50.0, 2000.0, 12.5)
            trip_distance  = c2.number_input("Trip Distance (miles)", -10.0, 500.0, 2.5)
            passenger_count= c3.number_input("Passenger Count", -5, 20, 1)

            c4, c5, c6 = st.columns(3)
            tip_amount     = c4.number_input("Tip Amount ($)", -50.0, 500.0, 2.0)
            total_amount   = c5.number_input("Total Amount ($)", -50.0, 2000.0, 16.0)
            payment_type   = c6.selectbox("Payment Type", [1, 2, 3, 4, 5])

            submitted = st.form_submit_button("🔍 Validate Record", type="primary")

        if submitted:
            single = pd.DataFrame([{
                'fare_amount':     fare_amount,
                'trip_distance':   trip_distance,
                'passenger_count': passenger_count,
                'tip_amount':      tip_amount,
                'total_amount':    total_amount,
                'payment_type':    payment_type,
            }])
            ml_features = meta.get('ml_features', ML_FEATURES_DEFAULT) if meta else ML_FEATURES_DEFAULT
            result, stats = run_full_pipeline(single, model, scaler, ml_features, contamination)
            row = result.iloc[0]

            if row['quarantine']:
                violations = row.get('rule_violations', [])
                st.error(f"QUARANTINED — Violations: {', '.join(violations) if violations else 'ML anomaly'}")
            else:
                st.success("CLEAN — Record passed all quality checks.")

            st.markdown("**Record details:**")
            st.dataframe(result[['fare_amount', 'trip_distance', 'passenger_count',
                                  'tip_amount', 'total_amount',
                                  'rule_flag', 'ml_flag', 'quarantine', 'quality_label']],
                         use_container_width=True)


elif page == "Browse Results":
    st.header("Browse Processed Results")

    for fname, label, color in [
        ('clean_taxi_data.parquet',      'Clean Data',       'green'),
        ('quarantine_taxi_data.parquet', 'Quarantined Data', 'red'),
    ]:
        if os.path.exists(fname):
            df_browse = pd.read_parquet(fname)
            st.subheader(label)
            st.info(f"{len(df_browse):,} records")

            # Column filter
            cols = st.multiselect(
                f"Columns to show ({label})",
                df_browse.columns.tolist(),
                default=df_browse.columns[:8].tolist(),
                key=fname
            )
            if cols:
                st.dataframe(df_browse[cols].head(500), use_container_width=True)

            csv = df_browse.to_csv(index=False).encode()
            st.download_button(f"⬇ Download {label}", csv,
                                fname.replace('.parquet', '.csv'))
            st.divider()
        else:
            st.warning(f"`{fname}` not found. Run the notebook first.")


elif page == "Model Info":
    st.header("Model Information")

    if model_loaded:
        st.success("Model artifacts loaded successfully.")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Isolation Forest Parameters**")
            st.json({
                "n_estimators":    model.n_estimators,
                "contamination":   model.contamination,
                "max_features":    model.max_features,
                "bootstrap":       model.bootstrap,
            })
        with col2:
            st.markdown("**Scaler Parameters**")
            st.json({
                "type": "StandardScaler",
                "n_features": int(scaler.n_features_in_) if hasattr(scaler, 'n_features_in_') else "N/A",
            })
    else:
        st.warning("Model artifacts not found. Run the notebook to generate them.")

    if meta:
        st.divider()
        st.markdown("**Training Metadata**")
        display_meta = {k: v for k, v in meta.items()
                        if k not in ('rule_violation_summary', 'benchmark', 'ml_features')}
        st.json(display_meta)

        st.markdown("**ML Features Used**")
        st.write(meta.get('ml_features', ML_FEATURES_DEFAULT))

    st.divider()
    st.markdown("**Rule-Based Validation Rules**")
    rules_data = [
        {"Rule": r[0], "Column": r[1], "Condition": str(r[2].__code__.co_consts)}
        for r in RULE_DEFS
    ]
    st.dataframe(pd.DataFrame(rules_data), use_container_width=True)
