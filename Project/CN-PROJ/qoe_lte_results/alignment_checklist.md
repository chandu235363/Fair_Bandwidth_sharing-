# Paper-alignment checklist

Reference: Huu et al., IEEE Access 2024, DOI 10.1109/ACCESS.2024.3382155.

| Paper element | Current experiment | Status / difference |
|---|---|---|
| GRU architecture: BiGRU -> GRU -> FC; 3 input features | Existing GRU class and training loop retained; raw log's transferred Mb, elapsed seconds, and Mbps are passed in | Architecture and feature types aligned; training split/epochs are demo choices, not shown to match paper settings |
| nABR score and adaptive weights | Existing `choose_quality` function used unchanged | Preserved; the demo uses 4 s chunks, starts with 8 s of buffer, and has no maximum buffer cap; paper settings are unverified |
| Quality index direction | Index 0 assigned highest bitrate and index 7 lowest | Follows paper text that smaller index represents better quality |
| Exact bitrate/resolution ladder | Kept the demo's approximate bitrate values, reversed to match index direction | Exact Table 2 bitrate/resolution values are not included in this project; so this is not an exact ladder reproduction |
| Network scenarios | Same real LTE log proportionally scaled to means of 1,000 / 1,500 / 3,000 Kbps | Approximation of the paper's service-rate scenarios; not Mahimahi or 25 independently sampled traces |
| Prediction metrics / predictors | MAE and MSE for GRU, 85th-percentile sliding-window SP, and a matched-setup LSTM reference | Baseline implementations are educational approximations; paper's full SP/LSTM configuration and 25-trace mean/SD protocol are unavailable here |
| nABR baseline comparisons | GRU+nABR vs SP+nABR and LSTM+nABR | Matches the paper's Table 6 comparison family in spirit; does not reproduce Tables 4-5 or standalone eABR/cABR/BBA comparisons in Table 7 |
| Playback environment | Trace-driven numerical simulation | No Nginx, ExoPlayer, Mahimahi, encoded video sequences, or client playback measurements |

The scaled trace keeps the real trace's relative ups and downs while matching each requested mean rate. The inherited simulator starts with 8 s of buffer and has no maximum-buffer limit, which can make zero rebuffering overly optimistic. This is not a reproduction of the paper's network-emulation setup. No results are adjusted to match the paper.
