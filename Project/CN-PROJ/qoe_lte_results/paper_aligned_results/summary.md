# Paper-aligned LTE trace experiment

Real input: official Belgium `report_car_0001.log` (457 valid measurements). The measured trace was scaled proportionally so its mean equals each listed scenario rate; its fluctuation shape is retained. Algorithms were not altered.

The run uses the paper's 1,000/1,500/3,000 Kbps scenarios and reports MAE/MSE plus nABR QoE components. Predictor baselines are approximations; exact reproduction limits are in `../alignment_checklist.md`.

| Mean rate (Kbps) | Method | MAE (Mbps) | MSE (Mbps^2) | Mean quality index (0 best) | Mean bitrate (Kbps) | Switches | Mean buffer (s) | Rebuffer (s) | Utility Eq. 5 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 | GRU+nABR | 0.4349 | 0.269098 | 4.310 | 1075.9 | 3 | 29.324 | 0.000 | 30000.0 |
| 1000 | SP+nABR (85th percentile) | 0.2936 | 0.176265 | 3.517 | 1510.3 | 5 | 15.643 | 0.000 | 41000.0 |
| 1000 | LSTM+nABR (matched demo setup) | 0.4812 | 0.322806 | 4.345 | 1062.1 | 5 | 29.739 | 0.000 | 28800.0 |
| 1500 | GRU+nABR | 0.7654 | 0.834217 | 3.345 | 1593.1 | 5 | 29.739 | 0.000 | 43200.0 |
| 1500 | SP+nABR (85th percentile) | 0.4404 | 0.396596 | 2.207 | 2427.6 | 9 | 12.372 | 0.000 | 63000.0 |
| 1500 | LSTM+nABR (matched demo setup) | 0.7859 | 0.877013 | 3.345 | 1593.1 | 5 | 29.739 | 0.000 | 43200.0 |
| 3000 | GRU+nABR | 2.2351 | 6.690593 | 2.000 | 2500.0 | 0 | 35.520 | 0.000 | 72500.0 |
| 3000 | SP+nABR (85th percentile) | 0.8808 | 1.586383 | 0.414 | 4431.0 | 5 | 16.494 | 0.000 | 121500.0 |
| 3000 | LSTM+nABR (matched demo setup) | 2.2194 | 6.595725 | 2.000 | 2500.0 | 0 | 35.520 | 0.000 | 72500.0 |

Smaller quality index means a higher-quality representation per the paper's description. Utility is calculated using the paper's Eq. (5), Q(R)=R, mu=3000, lambda=1; it is a simulated score, not a measured user rating.

Zero rebuffering may be overly optimistic: the inherited simulator starts with 8 seconds of buffer and has no maximum-buffer cap.
