"""Small core-method demo for the QoE-aware GRU streaming paper.

Uses a generated bandwidth trace unless bandwidth_trace.csv is supplied.
This demonstrates the paper's prediction + nABR idea; it is not the full
Nginx/ExoPlayer/Mahimahi testbed.
"""

from __future__ import annotations

import csv
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn


SEED = 7
WINDOW = 8
CHUNK_SECONDS = 4.0
# Approximate bitrate ladder, in Kbps, with quality indices 0..7.
BITRATES_KBPS = [300, 500, 800, 1200, 1800, 2500, 3500, 5000]
ROOT = Path(__file__).resolve().parent


def load_or_make_trace() -> np.ndarray:
    csv_path = ROOT / "bandwidth_trace.csv"
    if csv_path.exists():
        values: list[float] = []
        with csv_path.open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or "bandwidth_mbps" not in reader.fieldnames:
                raise ValueError("bandwidth_trace.csv must have a bandwidth_mbps column")
            for row in reader:
                try:
                    v = float(row["bandwidth_mbps"])
                except (TypeError, ValueError):
                    continue
                if math.isfinite(v) and v > 0:
                    values.append(v)
        if len(values) < 30:
            raise ValueError("Need at least 30 positive bandwidth_mbps values in the CSV")
        print(f"Using supplied trace: {csv_path.name} ({len(values)} measurements)")
        return np.asarray(values, dtype=np.float32)

    # Repeatable demo-only trace with gradual changes and occasional sharp drops.
    rng = np.random.default_rng(SEED)
    n = 1400
    base = np.empty(n, dtype=np.float32)
    level = 2.8
    for i in range(n):
        if i % 140 == 0:
            level = float(rng.choice([0.8, 1.4, 2.5, 4.0, 6.0]))
        level = 0.94 * level + 0.06 * float(rng.choice([0.8, 1.4, 2.5, 4.0, 6.0]))
        noise = float(rng.normal(0, max(0.12, level * 0.12)))
        drop = 0.25 if rng.random() < 0.035 else 1.0
        base[i] = max(0.15, (level + noise) * drop)
    print("Using generated demo trace (not the paper's original dataset).")
    return base


def make_features(trace_mbps: np.ndarray) -> np.ndarray:
    """Build the paper's three inputs: transferred data, elapsed time, bitrate.

    Each measurement represents a 1-second transfer. Bandwidth is converted to
    Mbps; transferred data is therefore Mbps * seconds = megabits.
    """
    elapsed = np.ones_like(trace_mbps, dtype=np.float32)
    transferred_mb = trace_mbps * elapsed
    return np.column_stack((transferred_mb, elapsed, trace_mbps)).astype(np.float32)


class PaperStyleGRU(nn.Module):
    """BiGRU -> GRU -> fully connected bandwidth prediction model."""

    def __init__(self, hidden: int = 32):
        super().__init__()
        self.bigru = nn.GRU(input_size=3, hidden_size=hidden, batch_first=True,
                            bidirectional=True)
        self.gru = nn.GRU(input_size=hidden * 2, hidden_size=hidden, batch_first=True)
        self.output = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, _ = self.bigru(x)
        y, _ = self.gru(y)
        return self.output(y[:, -1, :]).squeeze(-1)


def make_windows(features: np.ndarray, target: np.ndarray):
    xs, ys = [], []
    for i in range(WINDOW, len(features)):
        xs.append(features[i - WINDOW:i])
        ys.append(target[i])
    return (torch.tensor(np.asarray(xs), dtype=torch.float32),
            torch.tensor(np.asarray(ys), dtype=torch.float32))


def train_and_predict(trace: np.ndarray):
    features = make_features(trace)
    x, y = make_windows(features, trace)
    n = len(x)
    train_end = int(n * 0.50)
    val_end = int(n * 0.75)
    model = PaperStyleGRU()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.MSELoss()
    torch.manual_seed(SEED)

    # Small CPU-friendly training loop for a same-day classroom demonstration.
    for epoch in range(16):
        model.train()
        order = torch.randperm(train_end)
        for batch_start in range(0, train_end, 64):
            idx = order[batch_start:batch_start + 64]
            optimizer.zero_grad()
            loss = loss_fn(model(x[idx]), y[idx])
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        pred = torch.clamp(model(x[val_end:]), min=0.05).numpy()
    actual = y[val_end:].numpy()
    mae = float(np.mean(np.abs(pred - actual)))
    mse = float(np.mean((pred - actual) ** 2))
    return model, x, trace, val_end + WINDOW, pred, actual, mae, mse


def choose_quality(pred_mbps: float, current_buffer: float, previous_buffer: float,
                   previous_bitrate: float) -> int:
    """Paper nABR rule (Eq. 6), with bandwidth converted to Kbps."""
    capacity = max(pred_mbps * 1000.0, 50.0)
    mu, lam = 4.3, 1.0
    if current_buffer > previous_buffer:
        mu /= 2.0
        lam *= 2.0
    else:
        mu *= 2.0
        lam /= 2.0

    best_score = -float("inf")
    best_level = 0
    for i, rate in enumerate(BITRATES_KBPS):
        if rate <= capacity:
            # Same terms as the paper: bitrate reward, rebuffer penalty,
            # and quality-switch penalty.
            score = rate - mu * (rate / capacity * CHUNK_SECONDS - current_buffer) \
                    - lam * abs(rate - previous_bitrate)
            if score > best_score:
                best_score, best_level = score, i
    return best_level


def simulate(trace: np.ndarray, first_index: int, predictions: np.ndarray):
    buffer_s = 8.0
    previous_buffer = buffer_s
    previous_bitrate = float(BITRATES_KBPS[0])
    rows = []
    rebuffer = 0.0
    qualities = []

    for j, predicted_mbps in enumerate(predictions):
        idx = min(first_index + j, len(trace) - 1)
        actual_mbps = float(trace[idx])
        level = choose_quality(float(predicted_mbps), buffer_s, previous_buffer,
                               previous_bitrate)
        bitrate = BITRATES_KBPS[level]
        download_s = bitrate * CHUNK_SECONDS / max(actual_mbps * 1000.0, 50.0)
        stall_s = max(0.0, download_s - buffer_s)
        rebuffer += stall_s
        buffer_s = max(0.0, buffer_s - download_s) + CHUNK_SECONDS
        rows.append({
            "chunk": j + 1,
            "actual_bandwidth_mbps": round(actual_mbps, 4),
            "predicted_bandwidth_mbps": round(float(predicted_mbps), 4),
            "quality_level_0_to_7": level,
            "selected_bitrate_kbps": bitrate,
            "buffer_seconds_after_chunk": round(buffer_s, 3),
            "rebuffer_seconds": round(stall_s, 3),
        })
        qualities.append(level)
        previous_buffer, previous_bitrate = buffer_s, float(bitrate)

    out_path = ROOT / "streaming_results.csv"
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return out_path, rows, rebuffer, float(np.mean(qualities))


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    trace = load_or_make_trace()
    _, _, trace, first_index, pred, actual, mae, mse = train_and_predict(trace)
    out_path, rows, rebuffer, avg_quality = simulate(trace, first_index, pred)
    print("\nDEMO RESULTS (simulation, not a live video website)")
    print(f"Bandwidth prediction MAE: {mae:.3f} Mbps")
    print(f"Bandwidth prediction MSE: {mse:.3f} (Mbps)^2")
    print(f"Average selected quality level: {avg_quality:.2f} / 7")
    print(f"Estimated total rebuffering: {rebuffer:.2f} seconds")
    print(f"Chunks simulated: {len(rows)}")
    print(f"Detailed results saved to: {out_path}")


if __name__ == "__main__":
    main()
