import argparse
import json
import logging
import os
import sys
import time

import numpy as np
import pandas as pd

try:                                      # handling the error of PySpark
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F
    from pyspark.sql.types import (
        StructType, StructField,
        StringType, DoubleType, LongType, IntegerType,
        TimestampType, BooleanType, ArrayType,
    )
    from pyspark.sql.functions import (
        col, from_json, to_timestamp, when, lit,
        pandas_udf, udf,
    )
    from pyspark.sql.types import DoubleType as SparkDouble
    SPARK_AVAILABLE = True
except ImportError:
    SPARK_AVAILABLE = False
    print("[WARN] PySpark not installed.  Run:  pip install pyspark")

try:                                         # handling the error of joblib (used for loading ML model)
    import joblib
    JOBLIB_AVAILABLE = True
except ImportError:
    JOBLIB_AVAILABLE = False
    print("[WARN] joblib not installed.  Run:  pip install joblib")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("spark_stream")              # logger for this module

DEFAULT_BROKER   = "localhost:9092"                  # Kafka broker address
DEFAULT_TOPIC    = "taxi-trips"                      # Kafka topic to consume
DEFAULT_OUT_DIR  = "./streaming_output"              # Root output directory for clean/quarantine/metrics
DEFAULT_INTERVAL = 30                                # Micro-batch trigger interval in seconds
DEFAULT_CHKPT    = "./checkpoints"                   # Root directory for Spark checkpoints
MODEL_PATH       = "isolation_forest_model.pkl"      # Pre-trained Isolation Forest model path
SCALER_PATH      = "feature_scaler.pkl"              # Pre-fitted scaler path
METADATA_PATH    = "model_metadata.json"             # Metadata path (for ML feature list)

ML_FEATURES = [                                      # Features used by the Isolation Forest model 
    "trip_distance", "fare_amount", "tip_amount", "total_amount",
    "passenger_count", "trip_duration_min", "speed_mph",
    "fare_per_mile", "pickup_hour", "pickup_dow",
]


TAXI_SCHEMA = StructType([                           # Schema for incoming taxi trip JSON data
    StructField("taxi_type",              StringType(),  True),
    StructField("pickup_datetime",        StringType(),  True),
    StructField("dropoff_datetime",       StringType(),  True),
    StructField("VendorID",               LongType(),    True),
    StructField("passenger_count",        DoubleType(),  True),
    StructField("trip_distance",          DoubleType(),  True),
    StructField("RatecodeID",             DoubleType(),  True),
    StructField("store_and_fwd_flag",     StringType(),  True),
    StructField("PULocationID",           LongType(),    True),
    StructField("DOLocationID",           LongType(),    True),
    StructField("payment_type",           LongType(),    True),
    StructField("fare_amount",            DoubleType(),  True),
    StructField("extra",                  DoubleType(),  True),
    StructField("mta_tax",                DoubleType(),  True),
    StructField("tip_amount",             DoubleType(),  True),
    StructField("tolls_amount",           DoubleType(),  True),
    StructField("improvement_surcharge",  DoubleType(),  True),
    StructField("total_amount",           DoubleType(),  True),
    StructField("congestion_surcharge",   DoubleType(),  True),
    StructField("Airport_fee",            DoubleType(),  True),
    StructField("cbd_congestion_fee",     DoubleType(),  True),
])


def create_spark_session(app_name="TaxiDQM"):        # Function to Create and configure SparkSession for streaming 
    if not SPARK_AVAILABLE:
        raise RuntimeError("PySpark not available.")
    return (
        SparkSession.builder
        .appName(app_name)
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.streaming.stopGracefullyOnShutdown", "true")
        .config("spark.sql.streaming.forceDeleteTempCheckpointLocation", "true")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .getOrCreate()
    )



def add_engineered_features(df):                  # Function to add engineered features to the DataFrame
    df = df.withColumn(
        "pickup_ts",
        to_timestamp(col("pickup_datetime"))
    ).withColumn(
        "dropoff_ts",
        to_timestamp(col("dropoff_datetime"))
    )

    df = df.withColumn(
        "trip_duration_min",
        (col("dropoff_ts").cast("long") - col("pickup_ts").cast("long")) / 60.0
    ).withColumn(
        "pickup_hour",
        F.hour(col("pickup_ts")).cast(DoubleType())
    ).withColumn(
        "pickup_dow",
        F.dayofweek(col("pickup_ts")).cast(DoubleType())
    )

    df = df.withColumn(
        "speed_mph",
        when(
            col("trip_duration_min") > 0,
            col("trip_distance") / (col("trip_duration_min") / 60.0)
        ).otherwise(lit(None).cast(DoubleType()))
    ).withColumn(
        "fare_per_mile",
        when(
            col("trip_distance") > 0,
            col("fare_amount") / col("trip_distance")
        ).otherwise(lit(None).cast(DoubleType()))
    )

    # Clip extreme speed
    df = df.withColumn(
        "speed_mph",
        when(col("speed_mph") > 150, lit(150.0)).otherwise(col("speed_mph"))
    )

    return df


RULE_EXPRESSIONS = {                               # Rule-based validation expressions for flagging anomalies
    "neg_fare":          col("fare_amount")     < 0,
    "neg_distance":      col("trip_distance")   < 0,
    "zero_distance":     col("trip_distance")  == 0,
    "neg_passengers":    col("passenger_count") < 0,
    "zero_passengers":   col("passenger_count")== 0,
    "neg_tip":           col("tip_amount")      < 0,
    "neg_total":         col("total_amount")    < 0,
    "extreme_fare":      col("fare_amount")     > 500,
    "extreme_distance":  col("trip_distance")   > 200,
    "extreme_passengers":col("passenger_count") > 6,
    "invalid_time_order":col("pickup_ts")      >= col("dropoff_ts"),
    "negative_duration": col("trip_duration_min") < 0,
    "null_fare":         col("fare_amount").isNull(),
    "null_distance":     col("trip_distance").isNull(),
    "null_passengers":   col("passenger_count").isNull(),
}


def apply_rule_validation(df):                    # Function to apply rule-based validation and flag records that violate any of the defined rules
    violation_expr = lit("")

    for rule_name, condition in RULE_EXPRESSIONS.items():
        df = df.withColumn(f"_rule_{rule_name}", condition.cast(BooleanType()))
        violation_expr = when(
            col(f"_rule_{rule_name}"),
            F.concat(violation_expr, lit(rule_name + "|"))
        ).otherwise(violation_expr)

    df = df.withColumn("rule_violations", violation_expr)
    df = df.withColumn(
        "rule_flag",
        F.length(col("rule_violations")) > 0
    )

    # Drop intermediate boolean columns
    rule_cols = [f"_rule_{r}" for r in RULE_EXPRESSIONS]
    df = df.drop(*rule_cols)
    return df

def build_isolation_forest_udf(model_path, scaler_path, ml_features):       # Function to build a Pandas UDF for scoring records using a pre-trained Isolation Forest model
    _model  = None
    _scaler = None

    @pandas_udf(DoubleType())                     
    def score_udf(*feature_series) -> pd.Series:
        nonlocal _model, _scaler

        # Lazy load on first call within each executor
        if _model is None and os.path.exists(model_path):
            _model  = joblib.load(model_path)
            _scaler = joblib.load(scaler_path)

        # Assemble feature matrix
        X = pd.concat(list(feature_series), axis=1)
        X.columns = ml_features[:len(feature_series)]
        X = X.astype(float)
        X.replace([np.inf, -np.inf], np.nan, inplace=True)
        X.fillna(X.median(), inplace=True)

        if _model is None or _scaler is None:
            # No model available — return neutral score
            return pd.Series(np.zeros(len(X)))

        X_scaled = _scaler.transform(X)
        scores   = _model.score_samples(X_scaled)   # lower = more anomalous
        return pd.Series(scores)

    return score_udf


def apply_ml_scoring(df, score_udf, ml_features, threshold=-0.2):     # Function to apply the ML scoring UDF and flag records that are predicted as anomalies based on the specified threshold
    available = [c for c in ml_features if c in df.columns]

    if available:
        df = df.withColumn(
            "anomaly_score",
            score_udf(*[col(c) for c in available])
        )
    else:
        df = df.withColumn("anomaly_score", lit(0.0))

    df = df.withColumn(
        "ml_flag",
        col("anomaly_score") < threshold
    )
    return df


def apply_hybrid_decision(df):              # Function to combine rule-based flags and ML flags into a final quarantine decision and assign a quality label to each record
    df = df.withColumn(
        "quarantine",
        col("rule_flag") | col("ml_flag")
    ).withColumn(
        "quality_label",
        when(col("quarantine"), lit("QUARANTINED")).otherwise(lit("CLEAN"))
    ).withColumn(
        "processed_at",
        F.current_timestamp()
    )
    return df


def start_kafka_stream(spark, broker, topic):        # Function to start a Spark Structured Streaming DataFrame that reads from the specified Kafka topic and deserializes the incoming JSON data according to the defined schema
    raw = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", broker)
        .option("subscribe", topic)
        .option("startingOffsets", "latest")
        .option("failOnDataLoss", "false")
        .option("maxOffsetsPerTrigger", 50_000)
        .load()
    )
    # Deserialise value bytes -> JSON struct
    parsed = (
        raw
        .select(
            from_json(col("value").cast("string"), TAXI_SCHEMA).alias("data"),
            col("timestamp").alias("kafka_timestamp"),
            col("partition"),
            col("offset"),
        )
        .select("data.*", "kafka_timestamp", "partition", "offset")
    )
    return parsed

def write_sink(stream_df, path, checkpoint, output_mode="append", trigger_secs=30):                # Function to write the processed streaming DataFrame to Parquet files in the specified output directory, with checkpointing for fault tolerance and a trigger interval for micro-batch processing
    return (
        stream_df.writeStream
        .format("parquet")
        .option("path", path)
        .option("checkpointLocation", checkpoint)
        .outputMode(output_mode)
        .trigger(processingTime=f"{trigger_secs} seconds")
        .start()
    )


def write_console_sink(stream_df, trigger_secs=30):              # Alternative sink function to write streaming output to console for debugging purposes
    return (
        stream_df.writeStream
        .format("console")
        .option("truncate", False)
        .option("numRows", 10)
        .outputMode("append")
        .trigger(processingTime=f"{trigger_secs} seconds")
        .start()
    )


def make_metrics_writer(metrics_path):                         # Factory function to create a foreachBatch writer that computes and appends batch-level metrics to a JSONL file for monitoring the quality of the streaming data over time
    
    os.makedirs(metrics_path, exist_ok=True)
    metrics_file = os.path.join(metrics_path, "batch_metrics.jsonl")

    def write_metrics(batch_df, batch_id):              # Inner function that computes metrics for each micro-batch and appends them to the metrics file, including total records, clean vs quarantined counts, and percentages
        try:
            total      = batch_df.count()
            if total == 0:
                return
            clean      = batch_df.filter(~col("quarantine")).count()
            quarantined= total - clean
            rule_only  = batch_df.filter( col("rule_flag") & ~col("ml_flag")).count()
            ml_only    = batch_df.filter(~col("rule_flag") &  col("ml_flag")).count()
            both       = batch_df.filter( col("rule_flag") &  col("ml_flag")).count()

            metric = {
                "batch_id":    batch_id,
                "timestamp":   time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "total":       total,
                "clean":       clean,
                "quarantined": quarantined,
                "rule_only":   rule_only,
                "ml_only":     ml_only,
                "both":        both,
                "clean_pct":   round(clean / total * 100, 2),
                "quar_pct":    round(quarantined / total * 100, 2),
            }
            with open(metrics_file, "a") as f:
                f.write(json.dumps(metric) + "\n")

            log.info(
                f"[Batch {batch_id}] total={total:,} clean={clean:,} "
                f"quarantined={quarantined:,} ({metric['quar_pct']}%)"
            )
        except Exception as e:
            log.warning(f"Metrics write error (batch {batch_id}): {e}")

    return write_metrics

def run_streaming_pipeline(args):             # Main function to run the Spark Structured Streaming DQM pipeline, which sets up the streaming queries for processing incoming taxi trip data, applying feature engineering, rule-based validation, ML scoring, and writing clean/quarantined outputs and batch metrics to the specified directories
    if not SPARK_AVAILABLE:
        raise RuntimeError("PySpark is not installed. Run: pip install pyspark")

    log.info("Starting Spark Structured Streaming DQM pipeline")
    log.info(f"  Broker  : {args.broker}")
    log.info(f"  Topic   : {args.topic}")
    log.info(f"  Out dir : {args.out_dir}")
    log.info(f"  Interval: {args.interval}s")

    spark = create_spark_session()
    spark.sparkContext.setLogLevel("WARN")

    # Load metadata for ML feature list
    ml_features = ML_FEATURES
    if os.path.exists(METADATA_PATH):
        with open(METADATA_PATH) as f:
            meta = json.load(f)
        ml_features = meta.get("ml_features", ML_FEATURES)
        log.info(f"ML features from metadata: {ml_features}")

    # Build scoring UDF (lazy model load per executor)
    score_udf = build_isolation_forest_udf(MODEL_PATH, SCALER_PATH, ml_features)

    raw_stream = start_kafka_stream(spark, args.broker, args.topic)

    enriched = add_engineered_features(raw_stream)

    validated = apply_rule_validation(enriched)

    scored = apply_ml_scoring(validated, score_udf, ml_features, threshold=args.threshold)

    final = apply_hybrid_decision(scored)

    clean_path      = os.path.join(args.out_dir, "clean")
    quarantine_path = os.path.join(args.out_dir, "quarantine")
    metrics_path    = os.path.join(args.out_dir, "metrics")
    chkpt_clean     = os.path.join(args.checkpoint_dir, "clean")
    chkpt_quar      = os.path.join(args.checkpoint_dir, "quarantine")
    chkpt_metrics   = os.path.join(args.checkpoint_dir, "metrics")

    clean_df     = final.filter(~col("quarantine"))
    quarantine_df= final.filter( col("quarantine"))

    q_clean = write_sink(clean_df,      clean_path,      chkpt_clean,     trigger_secs=args.interval)
    q_quar  = write_sink(quarantine_df, quarantine_path, chkpt_quar,      trigger_secs=args.interval)

    q_metrics = (
        final.writeStream
        .foreachBatch(make_metrics_writer(metrics_path))
        .option("checkpointLocation", chkpt_metrics)
        .trigger(processingTime=f"{args.interval} seconds")
        .start()
    )

    log.info("All streaming queries started. Awaiting termination (Ctrl+C to stop).")
    log.info(f"  Clean data      -> {clean_path}")
    log.info(f"  Quarantine data -> {quarantine_path}")
    log.info(f"  Batch metrics   -> {metrics_path}/batch_metrics.jsonl")

    try:
        spark.streams.awaitAnyTermination()
    except KeyboardInterrupt:
        log.info("Shutdown signal received.")
    finally:
        for q in [q_clean, q_quar, q_metrics]:
            try:
                q.stop()
            except Exception:
                pass
        spark.stop()
        log.info("Spark session stopped.")


def demo_without_spark(parquet_path, n=200):  # Function to run a demo of the data processing logic using pandas on a small batch from a parquet file, useful for testing when Spark/Kafka are not available
    """
    Process a small batch from the parquet file using pandas only.
    Useful for testing logic when Spark / Kafka are not available.
    """
    log.info("Running pandas demo (Spark not available)")
    df = pd.read_parquet(parquet_path).head(n)

    # Normalise
    for old, new in [("tpep_pickup_datetime","pickup_datetime"),
                     ("tpep_dropoff_datetime","dropoff_datetime"),
                     ("lpep_pickup_datetime","pickup_datetime"),
                     ("lpep_dropoff_datetime","dropoff_datetime")]:
        if old in df.columns:
            df.rename(columns={old: new}, inplace=True)

    # Feature engineering
    if "pickup_datetime" in df.columns and "dropoff_datetime" in df.columns:
        pu = pd.to_datetime(df["pickup_datetime"], errors="coerce")
        do = pd.to_datetime(df["dropoff_datetime"], errors="coerce")
        df["trip_duration_min"] = (do - pu).dt.total_seconds() / 60
        df["pickup_hour"]       = pu.dt.hour
        df["pickup_dow"]        = pu.dt.dayofweek
    if "trip_distance" in df.columns and "trip_duration_min" in df.columns:
        df["speed_mph"] = df["trip_distance"] / (df["trip_duration_min"] / 60).replace(0, np.nan)
    if "fare_amount" in df.columns and "trip_distance" in df.columns:
        df["fare_per_mile"] = df["fare_amount"] / df["trip_distance"].replace(0, np.nan)

    # Simple rule flags
    rules = {
        "neg_fare":         df.get("fare_amount",    pd.Series(dtype=float)) < 0,
        "zero_distance":    df.get("trip_distance",  pd.Series(dtype=float)) == 0,
        "extreme_fare":     df.get("fare_amount",    pd.Series(dtype=float)) > 500,
        "extreme_distance": df.get("trip_distance",  pd.Series(dtype=float)) > 200,
        "neg_passengers":   df.get("passenger_count",pd.Series(dtype=float)) < 0,
        "zero_passengers":  df.get("passenger_count",pd.Series(dtype=float)) == 0,
    }
    df["rule_flag"] = pd.concat(list(rules.values()), axis=1).any(axis=1)

    # ML scoring
    ml_flag = pd.Series(False, index=df.index)
    if JOBLIB_AVAILABLE and os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        model  = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        feats  = [c for c in ML_FEATURES if c in df.columns]
        X = df[feats].copy().replace([np.inf, -np.inf], np.nan)
        for c in X.columns:
            X[c].fillna(X[c].median(), inplace=True)
        X_s = scaler.transform(X)
        ml_flag = pd.Series(model.predict(X_s) == -1, index=df.index)

    df["ml_flag"]      = ml_flag
    df["quarantine"]   = df["rule_flag"] | df["ml_flag"]
    df["quality_label"]= np.where(df["quarantine"], "QUARANTINED", "CLEAN")

    total = len(df)
    clean = (~df["quarantine"]).sum()
    quar  = df["quarantine"].sum()
    print(f"\n[Demo] Processed {total} records")
    print(f"  Clean       : {clean} ({clean/total*100:.1f}%)")
    print(f"  Quarantined : {quar}  ({quar/total*100:.1f}%)")
    print(f"\nSample quarantined records:")
    print(df[df["quarantine"]].head(5).to_string())
    return df


def parse_args():         # Function to parse command-line arguments for configuring the streaming pipeline, including Kafka broker/topic, output directories, trigger interval, ML threshold, and demo mode options
    p = argparse.ArgumentParser(
        description="PySpark Structured Streaming data quality pipeline for NYC TLC taxi data."
    )
    p.add_argument("--broker",         default=DEFAULT_BROKER,
                   help="Kafka bootstrap server (host:port)")
    p.add_argument("--topic",          default=DEFAULT_TOPIC,
                   help="Kafka input topic")
    p.add_argument("--out-dir",        default=DEFAULT_OUT_DIR,
                   help="Root output directory for clean/quarantine/metrics")
    p.add_argument("--checkpoint-dir", default=DEFAULT_CHKPT,
                   help="Spark checkpoint root directory")
    p.add_argument("--interval",       type=int, default=DEFAULT_INTERVAL,
                   help="Micro-batch trigger interval in seconds")
    p.add_argument("--threshold",      type=float, default=-0.2,
                   help="Isolation Forest score threshold (lower = stricter)")
    p.add_argument("--demo",           action="store_true",
                   help="Run pandas demo without Spark/Kafka")
    p.add_argument("--demo-file",      default="yellow_tripdata_2026-02.parquet",
                   help="Parquet file to use for --demo mode")
    p.add_argument("--demo-rows",      type=int, default=200,
                   help="Number of rows to process in demo mode")
    return p.parse_args()


def main():    # Main entry point of the script, which parses arguments and either runs the Spark streaming pipeline or a pandas demo based on the provided options0
    args = parse_args()

    if args.demo:
        demo_without_spark(args.demo_file, args.demo_rows)
    else:
        run_streaming_pipeline(args)

if __name__ == "__main__":
    main()
