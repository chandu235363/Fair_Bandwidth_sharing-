# QoE streaming simulation results

**Trace source:** official Belgium 4G/LTE car trace `report_car_0001.log`, converted to `bandwidth_trace.csv` (457 valid measurements). The demo printed: “Using supplied trace: bandwidth_trace.csv (457 measurements)”. This is a simulation using a real trace, not an exact reproduction of the paper or its full testbed.

## Results

| Measure | Result | Plain meaning |
|---|---:|---|
| Bandwidth prediction MAE | 58.355 Mbps | Average absolute prediction error; lower is better. |
| Bandwidth prediction MSE | 3703.206 (Mbps)^2 | Mean squared prediction error; large misses count more. |
| Average selected quality | 6.00 / 7 | Mean of the selected quality indices across 113 chunks. |
| Quality changes | 0 | Number of times the selected quality level changed between neighboring chunks. |
| Total rebuffering | 0.00 seconds | Total simulated playback stall time. |
| Chunks simulated | 113 | Number of video chunks represented. |

## Graphs

- `bandwidth_actual_vs_predicted.svg`: measured LTE bandwidth and the GRU predictions by chunk.
- `quality_by_chunk.svg`: nABR-selected quality level for each chunk.
- `buffer_and_rebuffering.svg`: playback buffer after each chunk; red bars indicate per-chunk stalls.

The poor prediction error is reported as produced by the unchanged demo. The selected quality and rebuffering are simulation estimates, not measurements from live playback.
