"""Closer-to-paper GRU+nABR experiment using Table 2 rates.

This is a trace-driven approximation, not an exact recreation of the
Nginx/ExoPlayer/Mahimahi testbed. It uses the same GRU and nABR functions as
paper_aligned_experiment.py and the bitrate/resolution rates printed in Table 2.
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

import numpy as np
import torch  # pyright: ignore[reportMissingImports]

import paper_aligned_experiment as base
import qoe_demo as demo

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "paper_rates_reproduction"
SCENARIOS_KBPS = (1000, 1500, 3000)
# Table 2 rates, converted from bits/s to Kbps. Quality index 0 is highest.
RATES_OTHER_KBPS = [2962, 2056, 1427, 991, 688, 477, 331, 230]
RATES_3D_KBPS = [3370.4, 2270.4, 1170.4, 1170.4, 1170.4, 1170.4, 1170.4, 1170.4]
VIDEO_PROFILES = {
    "music": RATES_OTHER_KBPS,
    "news": RATES_OTHER_KBPS,
    "action": RATES_OTHER_KBPS,
    "2D_animation": RATES_OTHER_KBPS,
    "3D_animation": RATES_3D_KBPS,
}


def main():
    OUT.mkdir(exist_ok=True)
    log = ROOT / "report_car_0001.log"
    raw_mbps, elapsed_s, _ = base.read_log(log)
    details, metrics = [], []
    print(f"Using real LTE log: {log.name} ({len(raw_mbps)} measurements)")
    print("Using Table 2 bitrate profiles; each scenario is scaled to the paper's mean rate.")

    for scenario_kbps in SCENARIOS_KBPS:
        trace = (raw_mbps * (scenario_kbps / 1000.0) / float(np.mean(raw_mbps))).astype(np.float32)
        features = np.column_stack((trace * elapsed_s, elapsed_s, trace)).astype(np.float32)
        demo.make_features = lambda *_, f=features: f
        random.seed(demo.SEED)
        np.random.seed(demo.SEED)
        torch.manual_seed(demo.SEED)
        torch.set_num_threads(1)
        _, _, _, first, gru_pred, actual, _, _ = demo.train_and_predict(trace)
        _, lstm_pred, _lstm_actual = base.train_lstm(features, trace)
        sp_pred = base.sliding_percentile(trace, first, len(actual))
        methods = {
            "GRU+nABR": gru_pred,
            "SP+nABR (reference implementation)": sp_pred,
            "LSTM+nABR (reference implementation)": lstm_pred,
        }

        for profile, rates in VIDEO_PROFILES.items():
            demo.BITRATES_KBPS = rates
            for method, prediction in methods.items():
                rows, rebuffer, switches, utility = base.simulate_nabr(trace, first, prediction)
                for row in rows:
                    details.append({"scenario_mean_kbps": scenario_kbps,
                                    "video_profile": profile, "method": method, **row})
                metrics.append({
                    "scenario_mean_kbps": scenario_kbps,
                    "video_profile": profile,
                    "method": method,
                    "prediction_MAE_mbps": float(np.mean(np.abs(prediction - actual))),
                    "prediction_MSE_mbps_squared": float(np.mean((prediction - actual) ** 2)),
                    "chunks_simulated": len(rows),
                    "mean_quality_index_0_best_7_lowest": float(np.mean([r["quality_level_0_best_to_7_lowest"] for r in rows])),
                    "mean_bitrate_kbps": float(np.mean([r["selected_bitrate_kbps"] for r in rows])),
                    "quality_changes": switches,
                    "mean_buffer_seconds": float(np.mean([r["buffer_seconds_after_chunk"] for r in rows])),
                    "rebuffer_seconds": rebuffer,
                    "utility_eq5_sum": utility,
                })

    def write_csv(path: Path, rows):
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(OUT / "metrics.csv", metrics)
    write_csv(OUT / "chunk_results.csv", details)

    published = {
        1000: (0.20, 0.09, 6.1, 4, 21405.82),
        1500: (0.44, 0.42, 4.2, 16, 43717.58),
        3000: (0.49, 0.45, 2.23, 7, 39873.45),
    }
    lines = [
        "# Closer-to-paper GRU+nABR run", "",
        f"Input: real Belgium LTE trace `{log.name}` ({len(raw_mbps)} measurements).",
        "Table 2 bitrates are used for four 'other video' profiles and the 3D animation profile.",
        "The LTE trace is proportionally scaled to each scenario mean; this is not Mahimahi replay.",
        "The same GRU and nABR code is used; source paper does not fully specify training settings.", "",
        "## GRU prediction vs paper Table 3", "",
        "| Mean rate (Kbps) | Run MAE (Mbps) | Paper MAE (Mbps) | Run MSE (Mbps^2) | Paper MSE (Mbps^2) |",
        "|---:|---:|---:|---:|---:|",
    ]
    for s in SCENARIOS_KBPS:
        row = next(r for r in metrics if r["scenario_mean_kbps"] == s and r["video_profile"] == "music" and r["method"] == "GRU+nABR")
        pmae, pmse, _, _, _ = published[s]
        lines.append(f"| {s} | {row['prediction_MAE_mbps']:.4f} | {pmae:.2f} | {row['prediction_MSE_mbps_squared']:.5f} | {pmse:.2f} |")
    lines += ["", "## GRU+nABR streaming metrics", "",
              "Published Table 6 QoE uses the authors' complete test setup. Our numbers below are one trace-driven simulation and must not be claimed as reproduced paper results.",
              "| Rate | Video profile | Avg quality index | Switches | Buffer (s) | Rebuffer (s) | Eq. 5 utility sum |", "|---:|---|---:|---:|---:|---:|---:|"]
    for r in metrics:
        if r["method"] == "GRU+nABR":
            lines.append(f"| {r['scenario_mean_kbps']} | {r['video_profile']} | {r['mean_quality_index_0_best_7_lowest']:.2f} | {r['quality_changes']} | {r['mean_buffer_seconds']:.2f} | {r['rebuffer_seconds']:.2f} | {r['utility_eq5_sum']:.1f} |")
    lines += ["", "## Why values still differ", "",
              "The paper averages 25 bandwidth samples across five actual 2-5 minute videos and uses Nginx, ExoPlayer, and Mahimahi. This run has one trace, no encoded video playback, a 4-second chunk assumption, an 8-second initial buffer, and an uncapped buffer. The paper does not publish the full training configuration or executable source code in the PDF. Exact numerical reproduction therefore cannot be guaranteed from the available materials.",
              ""]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved closer-to-paper run in: {OUT}")


if __name__ == "__main__":
    main()
