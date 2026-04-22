import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime

import pandas as pd

try:
    from kafka import KafkaProducer
    from kafka.errors import KafkaError, NoBrokersAvailable
    KAFKA_AVAILABLE = True
except ImportError:
    KAFKA_AVAILABLE = False
    print("[WARN] kafka-python not installed.  Run:  pip install kafka-python")
    print("       Running in DRY-RUN mode (records printed to stdout).\n")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("kafka_producer")

DEFAULT_TOPIC  = "taxi-trips"
DEFAULT_BROKER = "localhost:9092"
DEFAULT_RATE   = 200
DEFAULT_BATCH  = 100


def load_parquet(path, taxi_type):
    log.info(f"Loading {taxi_type} data from {path}")
    df = pd.read_parquet(path)
    df["taxi_type"] = taxi_type
    rename_map = {
        "tpep_pickup_datetime":  "pickup_datetime",
        "tpep_dropoff_datetime": "dropoff_datetime",
        "lpep_pickup_datetime":  "pickup_datetime",
        "lpep_dropoff_datetime": "dropoff_datetime",
    }
    df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns}, inplace=True)
    log.info(f"  Loaded {len(df):,} rows | columns: {list(df.columns)}")
    return df


def merge_datasets(yellow_path=None, green_path=None):
    frames = []
    if yellow_path and os.path.exists(yellow_path):
        frames.append(load_parquet(yellow_path, "yellow"))
    elif yellow_path:
        log.warning(f"Yellow file not found: {yellow_path}")

    if green_path and os.path.exists(green_path):
        frames.append(load_parquet(green_path, "green"))
    elif green_path:
        log.warning(f"Green file not found: {green_path}")

    if not frames:
        raise FileNotFoundError("No valid parquet files provided.")

    df = pd.concat(frames, ignore_index=True)

    keep = [
        "taxi_type", "pickup_datetime", "dropoff_datetime",
        "VendorID", "passenger_count", "trip_distance",
        "RatecodeID", "store_and_fwd_flag",
        "PULocationID", "DOLocationID", "payment_type",
        "fare_amount", "extra", "mta_tax", "tip_amount",
        "tolls_amount", "improvement_surcharge", "total_amount",
        "congestion_surcharge", "Airport_fee", "cbd_congestion_fee",
    ]
    existing = [c for c in keep if c in df.columns]
    df = df[existing].copy()
    log.info(f"Combined dataset: {len(df):,} rows | {len(existing)} columns")
    return df



def serialize_row(row):
    """Convert row dict to UTF-8 JSON bytes. Handles datetime, NaN, numpy scalars."""
    clean = {}
    for k, v in row.items():
        try:
            is_na = pd.isna(v)
        except (TypeError, ValueError):
            is_na = False
        if is_na:
            clean[k] = None
        elif isinstance(v, (pd.Timestamp, datetime)):
            clean[k] = v.isoformat()
        elif hasattr(v, "item"):
            clean[k] = v.item()
        else:
            clean[k] = v
    return json.dumps(clean, default=str).encode("utf-8")


def make_key(row):
    """Partition by pickup location so same-zone records stay ordered."""
    return str(row.get("PULocationID", "0")).encode("utf-8")


def build_producer(broker):
    if not KAFKA_AVAILABLE:
        return None
    try:
        producer = KafkaProducer(
            bootstrap_servers=[broker],
            acks="all",
            retries=5,
            linger_ms=10,
            batch_size=65536,
            compression_type="gzip",
            value_serializer=lambda v: v,
            key_serializer=lambda k: k,
        )
        log.info(f"Connected to Kafka broker: {broker}")
        return producer
    except NoBrokersAvailable:
        log.error(f"No Kafka broker at {broker}. Running in DRY-RUN mode.")
        return None


def on_send_error(exc):
    log.error(f"Kafka send error: {exc}")



def stream_records(df, producer, topic, rate, batch_size, dry_run=False):
    """
    Stream all rows in df to the Kafka topic at ~rate rec/s.
    Records are sent in chunks of batch_size to amortise overhead.
    """
    total    = len(df)
    sent     = 0
    errors   = 0
    interval = batch_size / rate
    t_start  = time.time()

    log.info(
        f"Streaming {total:,} records -> topic='{topic}' "
        f"at ~{rate} rec/s (batch_size={batch_size})"
    )

    for chunk_start in range(0, total, batch_size):
        chunk   = df.iloc[chunk_start: chunk_start + batch_size]
        t_batch = time.time()

        for _, row in chunk.iterrows():
            record  = row.to_dict()
            payload = serialize_row(record)
            key     = make_key(record)

            if dry_run or producer is None:
                if sent < 5:
                    print(
                        f"[DRY-RUN] topic={topic}  key={key.decode()}"
                        f"\n          {payload.decode()[:160]}...\n"
                    )
            else:
                producer.send(topic, key=key, value=payload).add_errback(on_send_error)
            sent += 1

        if producer is not None:
            try:
                producer.flush()
            except KafkaError as e:
                log.warning(f"Flush error: {e}")
                errors += 1

        elapsed = time.time() - t_batch
        sleep   = max(0.0, interval - elapsed)
        if sleep > 0:
            time.sleep(sleep)

        batches_done = (chunk_start // batch_size) + 1
        if batches_done % 10 == 0 or sent >= total:
            tp = sent / (time.time() - t_start)
            log.info(
                f"  Sent {sent:,}/{total:,} ({sent/total*100:.1f}%) | "
                f"{tp:.0f} rec/s | errors={errors}"
            )

    total_time = time.time() - t_start
    log.info(
        f"Done — {sent:,} records in {total_time:.1f}s "
        f"({sent/total_time:.0f} rec/s avg) | errors={errors}"
    )


def parse_args():
    p = argparse.ArgumentParser(description="Stream NYC TLC taxi data to Apache Kafka.")
    p.add_argument("--yellow",  default="yellow_tripdata_2026-02.parquet")
    p.add_argument("--green",   default=None)
    p.add_argument("--topic",   default=DEFAULT_TOPIC)
    p.add_argument("--broker",  default=DEFAULT_BROKER)
    p.add_argument("--rate",    type=int, default=DEFAULT_RATE,
                   help="Target records/second")
    p.add_argument("--batch",   type=int, default=DEFAULT_BATCH,
                   help="Records per flush batch")
    p.add_argument("--sample",  type=int, default=0,
                   help="Limit to N rows (0 = all)")
    p.add_argument("--dry-run", action="store_true",
                   help="Print to stdout instead of sending to Kafka")
    p.add_argument("--loop",    action="store_true",
                   help="Loop dataset continuously (unbounded stream simulation)")
    p.add_argument("--seed",    type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()

    df = merge_datasets(args.yellow, args.green)

    if args.sample > 0:
        df = df.sample(min(args.sample, len(df)), random_state=args.seed).reset_index(drop=True)
        log.info(f"Sampled {len(df):,} rows")

    # Shuffle to simulate non-deterministic arrival order
    df = df.sample(frac=1, random_state=args.seed).reset_index(drop=True)

    producer = build_producer(args.broker) if not args.dry_run else None
    dry_run  = args.dry_run or (producer is None)

    try:
        if args.loop:
            i = 0
            while True:
                i += 1
                log.info(f"--- Loop iteration {i} ---")
                stream_records(df, producer, args.topic, args.rate, args.batch, dry_run)
        else:
            stream_records(df, producer, args.topic, args.rate, args.batch, dry_run)
    except KeyboardInterrupt:
        log.info("Interrupted by user.")
    finally:
        if producer is not None:
            producer.flush()
            producer.close()
            log.info("Kafka producer closed.")


if __name__ == "__main__":
    main()
