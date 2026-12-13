# IO-VNBD dataset notes

Facts below were checked directly against the raw CSVs of the *Synchronised V and S* set
(zip SHA256 `624003b0bfb3d221114eb262dd02f21f7dba74fb25d8045b4b8ac684956d2855`, 203.6 MB, 72 trips).
Fetch it with `scripts/fetch_iovnbd.sh`.

| Finding | Evidence | Consequence |
| --- | --- | --- |
| Phone `GPS SPEED (Kmh)` is really **m/s** | x3.6 matches VBOX velocity to ~0.2 m/s mean error after alignment | The old pipeline divided by 3.6 again; every speed label was 13x too small and dead reckoning covered 4 km of an 18.5 km drive |
| Phone GNSS refreshes about every **10 s** | lat/lon/speed repeat on ~99 rows out of 100 | Fuse each fix once (`gnss_new_fix`); the old EKF fused each fix ~100 times |
| V file has a **VBOX** GNSS at 10 Hz (7-decimal lat/lon, Doppler speed) | headers + precision | Used as ground truth for position, heading and speed |
| V file has a vehicle IMU (yaw rate, longitudinal and lateral acceleration) and wheel speeds | headers | Second, non-phone IMU used to prove the engine is sensor-agnostic; wheel/VBOX speed is the training label only |
| S and V rows are offset by a per-trip lag (up to ~2 min on Y1) | phone-vs-VBOX speed matching | `estimate_lag` aligns each trip; residual is stored per trip |
| `S-S3b` and others contain backwards clock jumps | negative time steps | Trips are split into segments; rows are never re-sorted |
| `S-S4` does not align (residual 4.3 m/s); `Vw1`, `Vw15` are stationary | survey | Excluded from training and benchmarks |

The fixed train / validation / test split is in `idr_engine/eval/splits.json`.
