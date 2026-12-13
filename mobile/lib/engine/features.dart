// Causal IMU feature stream. Mirrors idr_engine/ml/features.py exactly.
import 'dart:math' as math;

const int nCh = 8;
const double accScale = 2.0;
const double gyroScale = 0.3;

double iirAlpha(double fc, double dt) {
  final tau = 1.0 / (2.0 * math.pi * fc);
  return dt / (tau + dt);
}

double _fin(double v) => v.isFinite ? v : 0.0;

class FeatureStream {
  FeatureStream([this.dt = 0.1])
      : aAcc = iirAlpha(0.3, dt),
        aGyr = iirAlpha(0.02, dt);
  final double dt, aAcc, aGyr;
  List<double>? lpAcc, lpGyr;

  List<double> push(List<double> acc, List<double> gyro) {
    final a = acc.map(_fin).toList(), g = gyro.map(_fin).toList();
    lpAcc ??= List.of(a);
    lpGyr ??= List.of(g);
    final out = List<double>.filled(nCh, 0);
    double na = 0, ng = 0;
    for (var i = 0; i < 3; i++) {
      lpAcc![i] = lpAcc![i] + aAcc * (a[i] - lpAcc![i]);
      lpGyr![i] = lpGyr![i] + aGyr * (g[i] - lpGyr![i]);
      out[i] = (a[i] - lpAcc![i]) / accScale;
      out[3 + i] = (g[i] - lpGyr![i]) / gyroScale;
      na += out[i] * out[i];
      ng += out[3 + i] * out[3 + i];
    }
    out[6] = math.sqrt(na);
    out[7] = math.sqrt(ng);
    return out;
  }
}
