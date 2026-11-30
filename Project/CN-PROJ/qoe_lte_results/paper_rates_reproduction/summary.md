# Closer-to-paper GRU+nABR run

Input: real Belgium LTE trace `report_car_0001.log` (457 measurements).
Table 2 bitrates are used for four 'other video' profiles and the 3D animation profile.
The LTE trace is proportionally scaled to each scenario mean; this is not Mahimahi replay.
The same GRU and nABR code is used; source paper does not fully specify training settings.

## GRU prediction vs paper Table 3

| Mean rate (Kbps) | Run MAE (Mbps) | Paper MAE (Mbps) | Run MSE (Mbps^2) | Paper MSE (Mbps^2) |
|---:|---:|---:|---:|---:|
| 1000 | 0.4349 | 0.20 | 0.26910 | 0.09 |
| 1500 | 0.7654 | 0.44 | 0.83422 | 0.42 |
| 3000 | 2.2351 | 0.49 | 6.69059 | 0.45 |

## GRU+nABR streaming metrics

Published Table 6 QoE uses the authors' complete test setup. Our numbers below are one trace-driven simulation and must not be claimed as reproduced paper results.
| Rate | Video profile | Avg quality index | Switches | Buffer (s) | Rebuffer (s) | Eq. 5 utility sum |
|---:|---|---:|---:|---:|---:|---:|
| 1000 | music | 2.72 | 5 | 27.77 | 0.00 | 30579.0 |
| 1000 | news | 2.72 | 5 | 27.77 | 0.00 | 30579.0 |
| 1000 | action | 2.72 | 5 | 27.77 | 0.00 | 30579.0 |
| 1000 | 2D_animation | 2.72 | 5 | 27.77 | 0.00 | 30579.0 |
| 1000 | 3D_animation | 1.45 | 3 | 14.90 | 34.94 | -59889.5 |
| 1500 | music | 1.93 | 9 | 31.66 | 0.00 | 37559.0 |
| 1500 | news | 1.93 | 9 | 31.66 | 0.00 | 37559.0 |
| 1500 | action | 1.93 | 9 | 31.66 | 0.00 | 37559.0 |
| 1500 | 2D_animation | 1.93 | 9 | 31.66 | 0.00 | 37559.0 |
| 1500 | 3D_animation | 2.00 | 0 | 37.59 | 0.00 | 33930.0 |
| 3000 | music | 0.55 | 6 | 37.37 | 0.00 | 65966.0 |
| 3000 | news | 0.55 | 6 | 37.37 | 0.00 | 65966.0 |
| 3000 | action | 0.55 | 6 | 37.37 | 0.00 | 65966.0 |
| 3000 | 2D_animation | 0.55 | 6 | 37.37 | 0.00 | 65966.0 |
| 3000 | 3D_animation | 1.00 | 0 | 38.50 | 0.00 | 65830.0 |

## Why values still differ

The paper averages 25 bandwidth samples across five actual 2-5 minute videos and uses Nginx, ExoPlayer, and Mahimahi. This run has one trace, no encoded video playback, a 4-second chunk assumption, an 8-second initial buffer, and an uncapped buffer. The paper does not publish the full training configuration or executable source code in the PDF. Exact numerical reproduction therefore cannot be guaranteed from the available materials.
