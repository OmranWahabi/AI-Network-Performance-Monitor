from pathlib import Path
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

# Constants required by the user
SEED = 42
N_ROWS = 2000
ANOMALY_RATE = 0.05  # ~5%

# Output path relative to project root
OUTPUT_PATH = Path(__file__).resolve().parents[1] / "data" / "network_metrics.csv"


def generate_normal_metrics(rng, n_rows):
    """Generate normal metric base arrays.

    Returns dict with per-interval rates as floats and other base arrays.
    """
    # Latency: normal distribution (ms)
    latency_ms = rng.normal(loc=20.0, scale=5.0, size=n_rows).clip(min=0.5)

    # Packet loss percent: skewed low values
    packet_loss_pct = (rng.beta(a=0.8, b=60, size=n_rows) * 1.5 * 100.0).clip(min=0.0, max=100.0)

    # Per-interval increments (integers) for packets and bytes
    packets_sent_inc = rng.poisson(lam=50, size=n_rows).astype(int)
    packets_recv_inc = rng.poisson(lam=52, size=n_rows).astype(int)

    # bytes per packet multiplier to obtain bytes increments
    pkt_bytes_sent = rng.integers(low=500, high=1500, size=n_rows)
    pkt_bytes_recv = rng.integers(low=500, high=1500, size=n_rows)
    bytes_sent_inc = (packets_sent_inc * pkt_bytes_sent).astype(int)
    bytes_recv_inc = (packets_recv_inc * pkt_bytes_recv).astype(int)

    # Throughput (Mbps) as float derived from bytes per interval (assume 1s interval)
    throughput_tx_mbps = (bytes_sent_inc.astype(float) * 8.0) / 1_000_000
    throughput_rx_mbps = (bytes_recv_inc.astype(float) * 8.0) / 1_000_000

    # Rare errors/drops
    errors_in = (rng.binomial(1, 0.001, size=n_rows) * rng.integers(0, 3, size=n_rows)).astype(int)
    errors_out = (rng.binomial(1, 0.001, size=n_rows) * rng.integers(0, 3, size=n_rows)).astype(int)
    drop_in = (rng.binomial(1, 0.0005, size=n_rows) * rng.integers(0, 2, size=n_rows)).astype(int)
    drop_out = (rng.binomial(1, 0.0005, size=n_rows) * rng.integers(0, 2, size=n_rows)).astype(int)

    # Convert per-interval increments to rates as floats (rates may become non-integer when anomalies injected)
    packets_sent_rate = packets_sent_inc.astype(float)
    packets_recv_rate = packets_recv_inc.astype(float)
    bytes_sent_rate = bytes_sent_inc.astype(float)
    bytes_recv_rate = bytes_recv_inc.astype(float)

    return {
        "latency_ms": latency_ms,
        "packet_loss_pct": packet_loss_pct,
        "packets_sent_rate": packets_sent_rate,
        "packets_recv_rate": packets_recv_rate,
        "bytes_sent_rate": bytes_sent_rate,
        "bytes_recv_rate": bytes_recv_rate,
        "throughput_tx_mbps": throughput_tx_mbps,
        "throughput_rx_mbps": throughput_rx_mbps,
        "errors_in": errors_in,
        "errors_out": errors_out,
        "drop_in": drop_in,
        "drop_out": drop_out,
    }


def inject_anomalies(df, rng, n_anom):
    """Inject anomalies into the dataframe in-place and mark `is_anomaly`.

    Supports 6 types of anomalies:
      0: latency spike
      1: packet loss
      2: throughput degradation
      3: congestion (latency up, loss up, throughput down)
      4: traffic burst (high rates)
      5: combined anomaly
    """
    n = len(df)
    if n_anom <= 0:
        return []

    anomaly_idx = rng.choice(n, size=n_anom, replace=False)

    for i in anomaly_idx:
        a_type = int(rng.integers(0, 6))
        if a_type == 0:
            # Latency spike (ms)
            df.at[i, "latency_ms"] = float(rng.uniform(150.0, 800.0))
        elif a_type == 1:
            # Packet loss
            df.at[i, "packet_loss_pct"] = float(rng.uniform(5.0, 40.0))
            # slightly increase latency too
            df.at[i, "latency_ms"] = max(float(df.at[i, "latency_ms"]), float(rng.uniform(50.0, 300.0)))
        elif a_type == 2:
            # Throughput degradation (Mbps)
            tx = float(rng.uniform(0.01, 0.5))
            rx = float(rng.uniform(0.01, 0.5))
            df.at[i, "throughput_tx_mbps"] = tx
            df.at[i, "throughput_rx_mbps"] = rx
            # adjust bytes rates accordingly
            df.at[i, "bytes_sent_rate"] = float((tx * 1_000_000) / 8.0)
            df.at[i, "bytes_recv_rate"] = float((rx * 1_000_000) / 8.0)
            # adjust packet rates proportionally (approx)
            df.at[i, "packets_sent_rate"] = float(max(1.0, df.at[i, "packets_sent_rate"] * rng.uniform(0.2, 0.6)))
            df.at[i, "packets_recv_rate"] = float(max(1.0, df.at[i, "packets_recv_rate"] * rng.uniform(0.2, 0.6)))
        elif a_type == 3:
            # Congestion: latency and packet loss increased, throughput down
            df.at[i, "latency_ms"] = float(rng.uniform(80.0, 400.0))
            df.at[i, "packet_loss_pct"] = float(rng.uniform(1.0, 20.0))
            tx = float(rng.uniform(0.01, 1.0))
            rx = float(rng.uniform(0.01, 1.0))
            df.at[i, "throughput_tx_mbps"] = tx
            df.at[i, "throughput_rx_mbps"] = rx
            df.at[i, "bytes_sent_rate"] = float((tx * 1_000_000) / 8.0)
            df.at[i, "bytes_recv_rate"] = float((rx * 1_000_000) / 8.0)
        elif a_type == 4:
            # Traffic burst: spike in per-second rates
            df.at[i, "packets_sent_rate"] = float(rng.uniform(500.0, 2000.0))
            df.at[i, "packets_recv_rate"] = float(rng.uniform(500.0, 2000.0))
            df.at[i, "bytes_sent_rate"] = float(rng.uniform(200_000.0, 2_000_000.0))
            df.at[i, "bytes_recv_rate"] = float(rng.uniform(200_000.0, 2_000_000.0))
            df.at[i, "throughput_tx_mbps"] = float((df.at[i, "bytes_sent_rate"] * 8.0) / 1_000_000)
            df.at[i, "throughput_rx_mbps"] = float((df.at[i, "bytes_recv_rate"] * 8.0) / 1_000_000)
        else:
            # Combined anomaly: multiple degradations
            df.at[i, "latency_ms"] = float(rng.uniform(120.0, 600.0))
            df.at[i, "packet_loss_pct"] = float(rng.uniform(2.0, 30.0))
            tx = float(rng.uniform(0.01, 2.0))
            rx = float(rng.uniform(0.01, 2.0))
            df.at[i, "throughput_tx_mbps"] = tx
            df.at[i, "throughput_rx_mbps"] = rx
            df.at[i, "bytes_sent_rate"] = float((tx * 1_000_000) / 8.0)
            df.at[i, "bytes_recv_rate"] = float((rx * 1_000_000) / 8.0)

        # mark as anomaly
        df.at[i, "is_anomaly"] = 1

    return list(anomaly_idx)


def build_dataset(seed=SEED, n_rows=N_ROWS, anomaly_rate=ANOMALY_RATE):
    """Build the synthetic dataset with consistent cumulative counters and per-interval rates.

    Steps:
    - generate base per-interval rates (floats)
    - construct a DataFrame
    - inject anomalies modifying rates and throughputs (floats)
    - convert rates to integer increments for cumulative counters (round)
    - compute cumulative counters
    - return DataFrame with required columns
    """
    rng = np.random.default_rng(seed)

    # timestamps at 1-second intervals
    end_time = datetime.now().replace(microsecond=0)
    start_time = end_time - timedelta(seconds=n_rows - 1)
    timestamps = pd.date_range(start=start_time, periods=n_rows, freq="s")

    metrics = generate_normal_metrics(rng, n_rows)

    df = pd.DataFrame({
        "timestamp": timestamps,
        "latency_ms": metrics["latency_ms"].astype(float),
        "packet_loss_pct": metrics["packet_loss_pct"].astype(float),
        # rates are floats
        "packets_sent_rate": metrics["packets_sent_rate"].astype(float),
        "packets_recv_rate": metrics["packets_recv_rate"].astype(float),
        "bytes_sent_rate": metrics["bytes_sent_rate"].astype(float),
        "bytes_recv_rate": metrics["bytes_recv_rate"].astype(float),
        "throughput_tx_mbps": metrics["throughput_tx_mbps"].astype(float),
        "throughput_rx_mbps": metrics["throughput_rx_mbps"].astype(float),
        "errors_in": metrics["errors_in"].astype(int),
        "errors_out": metrics["errors_out"].astype(int),
        "drop_in": metrics["drop_in"].astype(int),
        "drop_out": metrics["drop_out"].astype(int),
    })

    # is_anomaly default 0
    df["is_anomaly"] = 0

    # inject anomalies into rates and other fields
    n_anom = max(1, int(round(n_rows * anomaly_rate)))
    inject_anomalies(df, rng, n_anom)

    # After anomalies, compute integer increments for cumulative counters by rounding rates
    pkt_sent_inc = np.round(df["packets_sent_rate"].fillna(0.0).to_numpy()).astype(int)
    pkt_recv_inc = np.round(df["packets_recv_rate"].fillna(0.0).to_numpy()).astype(int)
    bytes_sent_inc = np.round(df["bytes_sent_rate"].fillna(0.0).to_numpy()).astype(int)
    bytes_recv_inc = np.round(df["bytes_recv_rate"].fillna(0.0).to_numpy()).astype(int)

    # cumulative counters
    packets_sent = np.cumsum(pkt_sent_inc)
    packets_recv = np.cumsum(pkt_recv_inc)
    bytes_sent = np.cumsum(bytes_sent_inc)
    bytes_recv = np.cumsum(bytes_recv_inc)

    df["packets_sent"] = packets_sent.astype(int)
    df["packets_recv"] = packets_recv.astype(int)
    df["bytes_sent"] = bytes_sent.astype(int)
    df["bytes_recv"] = bytes_recv.astype(int)

    # Throughput fields should be consistent with bytes_rate
    df["throughput_tx_mbps"] = (df["bytes_sent_rate"].astype(float) * 8.0) / 1_000_000
    df["throughput_rx_mbps"] = (df["bytes_recv_rate"].astype(float) * 8.0) / 1_000_000

    # Ensure column ordering and types
    cols = [
        "timestamp",
        "latency_ms",
        "packet_loss_pct",
        "packets_sent",
        "packets_recv",
        "bytes_sent",
        "bytes_recv",
        "packets_sent_rate",
        "packets_recv_rate",
        "bytes_sent_rate",
        "bytes_recv_rate",
        "throughput_tx_mbps",
        "throughput_rx_mbps",
        "errors_in",
        "errors_out",
        "drop_in",
        "drop_out",
        "is_anomaly",
    ]

    return df[cols]


def save_dataset(df, path=OUTPUT_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved dataset to: {path.resolve()}")


def main():
    df = build_dataset()
    total = len(df)
    n_anom = int(df["is_anomaly"].sum())
    save_dataset(df)
    pct = (n_anom / total) * 100.0 if total > 0 else 0.0
    print(f"Rows generated: {total}")
    print(f"Synthetic anomalies injected: {n_anom} ({pct:.2f}%)")
    print("Columns:", ", ".join(df.columns.tolist()))


if __name__ == "__main__":
    main()
