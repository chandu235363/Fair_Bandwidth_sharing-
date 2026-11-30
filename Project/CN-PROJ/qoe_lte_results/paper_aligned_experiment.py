"""Scenario and baseline evaluation around the existing demo GRU/nABR.

The demo's GRU class, training loop, and nABR score function are imported
unchanged. This runner adds the paper's three mean-rate scenarios, real log features,
and SP/LSTM predictor comparisons. See alignment_checklist.md for limits.
"""
from __future__ import annotations

import csv
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
DEMO_DIR = ROOT.parent
sys.path.insert(0, str(DEMO_DIR))
import qoe_demo as demo  # noqa: E402

SCENARIOS_KBPS = (1000, 1500, 3000)
WINDOW = demo.WINDOW
EPOCHS = 16
CHUNK_SECONDS = demo.CHUNK_SECONDS
# The paper says a smaller quality index means better video quality. Keep the
# demo's rate values, but map level 0 to the highest rate and level 7 to lowest.
# The project does not contain Table 2's exact rate/resolution ladder.
DEMO_RATES_DESC_KBPS = sorted(demo.BITRATES_KBPS, reverse=True)
demo.BITRATES_KBPS = DEMO_RATES_DESC_KBPS


def read_log(path: Path):
    rates, elapsed, transferred_mb = [], [], []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        fields = line.split()
        if len(fields) < 6:
            continue
        try:
            byte_count, elapsed_ms = float(fields[4]), float(fields[5])
        except ValueError:
            continue
        if byte_count <= 0 or elapsed_ms <= 0:
            continue
        seconds = elapsed_ms / 1000.0
        data_mb = byte_count * 8.0 / 1_000_000.0
        rates.append(data_mb / seconds)
        elapsed.append(seconds)
        transferred_mb.append(data_mb)
    if len(rates) < 30:
        raise ValueError(f"Only {len(rates)} valid LTE samples in {path.name}")
    return (np.asarray(rates, dtype=np.float32),
            np.asarray(elapsed, dtype=np.float32),
            np.asarray(transferred_mb, dtype=np.float32))


class LSTMBaseline(nn.Module):
    """A comparison model with the demo's dimensions and loop, using LSTMs."""
    def __init__(self, hidden=32):
        super().__init__()
        self.bilstm = nn.LSTM(input_size=3, hidden_size=hidden, batch_first=True,
                              bidirectional=True)
        self.lstm = nn.LSTM(input_size=hidden * 2, hidden_size=hidden,
                            batch_first=True)
        self.output = nn.Linear(hidden, 1)

    def forward(self, x):
        y, _ = self.bilstm(x)
        y, _ = self.lstm(y)
        return self.output(y[:, -1, :]).squeeze(-1)


def train_lstm(features, trace):
    x, y = demo.make_windows(features, trace)
    n = len(x)
    train_end, val_end = int(n * .50), int(n * .75)
    model = LSTMBaseline()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    loss_fn = nn.MSELoss()
    torch.manual_seed(demo.SEED)
    for _ in range(EPOCHS):
        model.train()
        order = torch.randperm(train_end)
        for start in range(0, train_end, 64):
            idx = order[start:start + 64]
            optimizer.zero_grad()
            loss = loss_fn(model(x[idx]), y[idx])
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        pred = torch.clamp(model(x[val_end:]), min=.05).numpy()
    return val_end + WINDOW, pred, y[val_end:].numpy()


def sliding_percentile(trace, first_index, count):
    # Reference predictor: 85th percentile of the preceding WINDOW samples.
    out = []
    for j in range(count):
        end = first_index + j
        start = max(0, end - WINDOW)
        out.append(float(np.percentile(trace[start:end], 85)))
    return np.maximum(np.asarray(out, dtype=np.float32), .05)


def simulate_nabr(trace, first_index, predictions):
    buffer_s = 8.0
    previous_buffer = buffer_s
    previous_bitrate = float(demo.BITRATES_KBPS[0])
    rows = []
    total_rebuffer = 0.0
    # One predicted measurement selects each 4-second chunk. Actual throughput
    # is averaged over the same four one-second trace intervals.
    stride = max(1, int(round(CHUNK_SECONDS)))
    for j in range(0, len(predictions), stride):
        pred = float(predictions[j])
        idx = first_index + j
        segment = trace[idx:min(idx + stride, len(trace))]
        actual = float(np.mean(segment)) if len(segment) else float(trace[-1])
        level = demo.choose_quality(pred, buffer_s, previous_buffer, previous_bitrate)
        bitrate = float(demo.BITRATES_KBPS[level])
        download_s = bitrate * CHUNK_SECONDS / max(actual * 1000.0, 50.0)
        stall = max(0.0, download_s - buffer_s)
        total_rebuffer += stall
        buffer_s = max(0.0, buffer_s - download_s) + CHUNK_SECONDS
        rows.append({
            "chunk": len(rows) + 1,
            "trace_sample_index": idx,
            "actual_bandwidth_mbps": actual,
            "predicted_bandwidth_mbps": pred,
            "quality_level_0_best_to_7_lowest": level,
            "selected_bitrate_kbps": int(bitrate),
            "buffer_seconds_after_chunk": buffer_s,
            "rebuffer_seconds": stall,
        })
        previous_buffer, previous_bitrate = buffer_s, bitrate
    qualities = [int(r["quality_level_0_best_to_7_lowest"]) for r in rows]
    bitrates = [float(r["selected_bitrate_kbps"]) for r in rows]
    switches = sum(a != b for a, b in zip(qualities, qualities[1:]))
    rate_switch = sum(abs(a - b) for a, b in zip(bitrates, bitrates[1:]))
    # Paper utility Eq. (5): Q(R)=R, mu=3000, lambda=1.
    utility = sum(bitrates) - 3000.0 * total_rebuffer - rate_switch
    return rows, total_rebuffer, switches, utility


def main():
    out_dir = ROOT / "paper_aligned_results"
    out_dir.mkdir(exist_ok=True)
    raw_mbps, elapsed_s, _ = read_log(ROOT / "report_car_0001.log")
    aggregate = []
    all_details = []
    print(f"Using supplied LTE trace: report_car_0001.log ({len(raw_mbps)} valid measurements)")
    print("Scenario formation: scale each real trace to the stated mean service rate.")
    print("Quality ladder: demo rate values in paper index direction (level 0 best); exact paper ladder absent.")

    for cap_kbps in SCENARIOS_KBPS:
        # Retain the measured LTE fluctuation shape while matching the paper's
        # three mean-rate scenarios. This is a transparent approximation, not
        # Mahimahi replay or a hard throughput ceiling.
        trace = (raw_mbps * (cap_kbps / 1000.0) / float(np.mean(raw_mbps))).astype(np.float32)
        # Model sees the paper's three measured features. Transferred data is
        # consistent with this scenario-scaled throughput and measured time.
        features = np.column_stack((trace * elapsed_s, elapsed_s, trace)).astype(np.float32)
        demo.make_features = lambda _trace, f=features: f
        random.seed(demo.SEED)
        np.random.seed(demo.SEED)
        torch.manual_seed(demo.SEED)
        torch.set_num_threads(1)
        _, _, _, first_index, gru_pred, gru_actual, _, _ = demo.train_and_predict(trace)
        _, lstm_pred, lstm_actual = train_lstm(features, trace)
        sp_pred = sliding_percentile(trace, first_index, len(gru_actual))
        predictors = {
            "GRU+nABR": gru_pred,
            "SP+nABR (85th percentile)": sp_pred,
            "LSTM+nABR (matched demo setup)": lstm_pred,
        }
        for name, pred in predictors.items():
            mae = float(np.mean(np.abs(pred - gru_actual)))
            mse = float(np.mean((pred - gru_actual) ** 2))
            rows, rebuffer, switches, utility = simulate_nabr(trace, first_index, pred)
            for row in rows:
                row["scenario_mean_kbps"] = cap_kbps
                row["method"] = name
                all_details.append(row)
            aggregate.append({
                "scenario_mean_kbps": cap_kbps,
                "method": name,
                "trace_mean_mbps_after_scenario_scaling": float(np.mean(trace)),
                "prediction_MAE_mbps": mae,
                "prediction_MSE_mbps_squared": mse,
                "chunks_simulated": len(rows),
                "mean_quality_index_0_best_7_lowest": float(np.mean([r["quality_level_0_best_to_7_lowest"] for r in rows])),
                "mean_selected_bitrate_kbps": float(np.mean([r["selected_bitrate_kbps"] for r in rows])),
                "quality_changes": switches,
                "mean_buffer_seconds": float(np.mean([r["buffer_seconds_after_chunk"] for r in rows])),
                "total_rebuffer_seconds": rebuffer,
                "utility_eq5_sum": utility,
            })
        print(f"{cap_kbps} Kbps mean-rate trace: mean={np.mean(trace)*1000:.1f} Kbps; GRU MAE={aggregate[-3]['prediction_MAE_mbps']*1000:.1f} Kbps; GRU MSE={aggregate[-3]['prediction_MSE_mbps_squared']*1e6:.1f} Kbps^2")

    def write_csv(path, rows):
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    write_csv(out_dir / "baseline_scenario_metrics.csv", aggregate)
    write_csv(out_dir / "chunk_results.csv", all_details)

    with (ROOT / "alignment_checklist.md").open("w", encoding="utf-8") as f:
        f.write("""# Paper-alignment checklist\n\nReference: Huu et al., IEEE Access 2024, DOI 10.1109/ACCESS.2024.3382155.\n\n| Paper element | Current experiment | Status / difference |\n|---|---|---|\n| GRU architecture: BiGRU -> GRU -> FC; 3 input features | Existing GRU class and training loop retained; raw log's transferred Mb, elapsed seconds, and Mbps are passed in | Architecture and feature types aligned; training split/epochs are demo choices, not shown to match paper settings |\n| nABR score and adaptive weights | Existing `choose_quality` function used unchanged | Preserved; the demo uses 4 s chunks, starts with 8 s of buffer, and has no maximum buffer cap; paper settings are unverified |\n| Quality index direction | Index 0 assigned highest bitrate and index 7 lowest | Follows paper text that smaller index represents better quality |\n| Exact bitrate/resolution ladder | Kept the demo's approximate bitrate values, reversed to match index direction | Exact Table 2 bitrate/resolution values are not included in this project; so this is not an exact ladder reproduction |\n| Network scenarios | Same real LTE log proportionally scaled to means of 1,000 / 1,500 / 3,000 Kbps | Approximation of the paper's service-rate scenarios; not Mahimahi or 25 independently sampled traces |\n| Prediction metrics / predictors | MAE and MSE for GRU, 85th-percentile sliding-window SP, and a matched-setup LSTM reference | Baseline implementations are educational approximations; paper's full SP/LSTM configuration and 25-trace mean/SD protocol are unavailable here |\n| nABR baseline comparisons | GRU+nABR vs SP+nABR and LSTM+nABR | Matches the paper's Table 6 comparison family in spirit; does not reproduce Tables 4-5 or standalone eABR/cABR/BBA comparisons in Table 7 |\n| Playback environment | Trace-driven numerical simulation | No Nginx, ExoPlayer, Mahimahi, encoded video sequences, or client playback measurements |\n\nThe scaled trace keeps the real trace's relative ups and downs while matching each requested mean rate. The inherited simulator starts with 8 s of buffer and has no maximum-buffer limit, which can make zero rebuffering overly optimistic. This is not a reproduction of the paper's network-emulation setup. No results are adjusted to match the paper.\n""")

    # Compact report with absolute per-scenario results.
    lines = ["# Paper-aligned LTE trace experiment", "",
             "Real input: official Belgium `report_car_0001.log` (457 valid measurements). The measured trace was scaled proportionally so its mean equals each listed scenario rate; its fluctuation shape is retained. Algorithms were not altered.", "",
             "The run uses the paper's 1,000/1,500/3,000 Kbps scenarios and reports MAE/MSE plus nABR QoE components. Predictor baselines are approximations; exact reproduction limits are in `../alignment_checklist.md`.", "",
             "| Mean rate (Kbps) | Method | MAE (Mbps) | MSE (Mbps^2) | Mean quality index (0 best) | Mean bitrate (Kbps) | Switches | Mean buffer (s) | Rebuffer (s) | Utility Eq. 5 |", "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in aggregate:
        lines.append(f"| {r['scenario_mean_kbps']} | {r['method']} | {r['prediction_MAE_mbps']:.4f} | {r['prediction_MSE_mbps_squared']:.6f} | {r['mean_quality_index_0_best_7_lowest']:.3f} | {r['mean_selected_bitrate_kbps']:.1f} | {r['quality_changes']} | {r['mean_buffer_seconds']:.3f} | {r['total_rebuffer_seconds']:.3f} | {r['utility_eq5_sum']:.1f} |")
    lines += ["", "Smaller quality index means a higher-quality representation per the paper's description. Utility is calculated using the paper's Eq. (5), Q(R)=R, mu=3000, lambda=1; it is a simulated score, not a measured user rating.", ""]
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    with (out_dir / "summary.md").open("a", encoding="utf-8") as f:
        f.write("\nZero rebuffering may be overly optimistic: the inherited simulator starts with 8 seconds of buffer and has no maximum-buffer cap.\n")
    print(f"Saved scenario and baseline tables to {out_dir}")


if __name__ == "__main__":
    main()
