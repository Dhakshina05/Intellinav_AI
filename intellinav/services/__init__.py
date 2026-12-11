"""
Service layer package for IntelliNav AI.

Phase 1 defines only the package structure. Upcoming phases will add:
- dataset_loader.py (Phase 2: IO-VNBD inspection & user upload validation)
- imu_preprocessor.py (Phase 3: filtering, denoising, orientation alignment)
- speed_model.py (Phase 4: Scikit-learn ML speed estimation & Joblib persistence)
- dead_reckoning.py (Phase 5: inertial dead reckoning trajectory estimation)
- sensor_fusion.py (Phase 6: GNSS/INS Extended Kalman Filter fusion)
- map_matching.py (Phase 7: OpenStreetMap / Leaflet map matching)
- evaluator.py (Phase 8: ground-truth error metrics & outage evaluation)
"""
