# Model cards

Data: IO-VNBD Synchronised V+S. Train trips: M, S2, S3a, Vfa02, Vta1a, Vta2, Vta16, Vta30, Vtb5, Vw2, Vw4, Vw14c, Vw16a, Vw11, Vtb2. Validation: S3c, Vta29. Held-out test: S1, Y1, Vfa01, Vtb1, Vw14b, S3b, Vta17.

## AI outage speed tracker (`speedtracker.json`)

GRU cell (64 units, ~18k parameters) stepping once per second on 18 IMU block features. Anchored to the last GNSS speed, outputs speed and its uncertainty while GNSS is lost. Pure-numpy and pure-Dart runtimes; no GPU needed.

| Outage | Distance error (median) AI tracker | Hold last GNSS speed | Speed RMSE m/s |
|---|---|---|---|
| 10s | 10.8 % | 11.7 % | 2.60 |
| 30s | 11.9 % | 19.7 % | 3.29 |
| 60s | 12.8 % | 23.9 % | 3.49 |
| 120s | 12.5 % | 27.4 % | 3.80 |

## IDRNet window model (`idrnet.json` / `idrnet.onnx`)

Conv1d x2 + GRU(48), 10 s window at 10 Hz, multi-task: speed + log-variance, stationary, road shock (pothole/bump), phone handling. Used for ZUPT/ZARU and to gate updates. Trained with random 3-D rotation augmentation so it works in any phone orientation.

```json
{
  "params": 18517,
  "train": {
    "n": 126057,
    "rmse_ms": 4.039628028869629,
    "mae_ms": 2.951188325881958,
    "r2": 0.7931575179100037,
    "mean_speed_ms": 14.350126266479492,
    "distance_bias_pct": 1.5502640008926392,
    "coverage_1sigma": 0.7415692900830577,
    "stationary_acc": 0.9800883727202774,
    "shock_rate_pred": 0.1328684642661653,
    "shock_rate_label": 0.01904693990945816
  },
  "val": {
    "n": 6054,
    "rmse_ms": 5.708178997039795,
    "mae_ms": 4.110307216644287,
    "r2": 0.427608847618103,
    "mean_speed_ms": 11.468582153320312,
    "distance_bias_pct": -6.688201904296875,
    "coverage_1sigma": 0.6192599933927981,
    "stationary_acc": 0.9656425503799141,
    "shock_rate_pred": 0.14321110009910804,
    "shock_rate_label": 0.019160885363817215
  },
  "test": {
    "n": 18680,
    "rmse_ms": 3.964942455291748,
    "mae_ms": 2.9366698265075684,
    "r2": 0.6700603365898132,
    "mean_speed_ms": 10.620882034301758,
    "distance_bias_pct": 12.397793769836426,
    "coverage_1sigma": 0.7375802997858673,
    "stationary_acc": 0.9721092077087794,
    "shock_rate_pred": 0.09785867237687366,
    "shock_rate_label": 0.02339400351047516
  },
  "splits": {
    "description": "Fixed trip split. Only long trips (>4 km) whose phone and VBOX streams align (speed residual < 2 m/s) are used. Test trips are never seen in training or tuning. Short scenario clips are excluded from training to avoid overlap with test drives.",
    "train": [
      "M",
      
```

## Limits

- Absolute speed from a phone IMU alone is weakly observable: the window model's speed is not accurate on its own (see metrics). The tracker is accurate because it is anchored to the last GNSS speed.
- Phone GNSS in IO-VNBD is logged about every 10 s, which limits calibration speed.
