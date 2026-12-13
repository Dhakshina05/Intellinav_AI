// Online GNSS-aided phone-to-vehicle calibration. Mirrors GnssAidedCalibrator in idr_engine/align.py.
import 'dart:math' as math;
import 'geo.dart';

class GnssAidedCalibrator {
  GnssAidedCalibrator({this.lam = 0.999, this.minIntervals = 12, this.minSpeed = 3.0, this.maxIntervalS = 15.0});
  final double lam, minSpeed, maxIntervalS;
  final int minIntervals;
  List<double> theta = [0, 0, 0, 0];
  List<List<double>> P = _eye(4, 10.0);
  int count = 0, latCount = 0;
  List<double> _intGyro = [0, 0, 0];
  List<double>? _lastFix; // t, course, speed
  final List<List<double>> _gg = List.generate(3, (_) => [0.0, 0.0, 0.0]);
  List<double> u = [0, 0, 0];
  List<List<double>> pu = _eye(3, 1.0);
  double residEma = double.infinity;
  final double maxResid = rad(9.0);

  static List<List<double>> _eye(int n, double s) => List.generate(n, (i) => List.generate(n, (j) => i == j ? s : 0.0));

  GnssAidedCalibrator clone() {
    final c = GnssAidedCalibrator(lam: lam, minIntervals: minIntervals, minSpeed: minSpeed, maxIntervalS: maxIntervalS)
      ..theta = List.of(theta)
      ..P = P.map((r) => List.of(r)).toList()
      ..count = count
      ..latCount = latCount
      .._intGyro = List.of(_intGyro)
      .._lastFix = _lastFix == null ? null : List.of(_lastFix!)
      ..u = List.of(u)
      ..pu = pu.map((r) => List.of(r)).toList()
      ..residEma = residEma;
    for (var i = 0; i < 3; i++) {
      c._gg[i] = List.of(_gg[i]);
    }
    return c;
  }

  bool get ready => count >= minIntervals && residEma < maxResid;

  double yawRate(List<double> g) =>
      count >= 3 ? theta[0] * g[0] + theta[1] * g[1] + theta[2] * g[2] - theta[3] : double.nan;

  void pushImu(List<double> gyro, double dt) {
    final g = gyro.map((v) => v.isFinite ? v : 0.0).toList();
    for (var i = 0; i < 3; i++) {
      _intGyro[i] += g[i] * dt;
      for (var j = 0; j < 3; j++) {
        _gg[i][j] += g[i] * g[j];
      }
    }
  }

  void pushFix(double t, double course, double speed) {
    if (_lastFix != null) {
      final t0 = _lastFix![0], c0 = _lastFix![1], s0 = _lastFix![2];
      final span = t - t0;
      if (span > 0.5 && span <= maxIntervalS && s0 >= minSpeed && speed >= minSpeed && course.isFinite && c0.isFinite) {
        final y = math.atan2(math.sin(course - c0), math.cos(course - c0));
        final x = [..._intGyro, -span];
        if (count == 0) _initFromPca(x, y);
        final predErr = (y - _dot(x, theta)).abs();
        if (count >= 3) residEma = residEma.isFinite ? 0.9 * residEma + 0.1 * predErr : predErr;
        _rls(x, y);
        count++;
      }
    }
    _lastFix = [t, course, speed];
    _intGyro = [0, 0, 0];
  }

  static double _dot(List<double> a, List<double> b) {
    var s = 0.0;
    for (var i = 0; i < a.length; i++) {
      s += a[i] * b[i];
    }
    return s;
  }

  void _initFromPca(List<double> x, double y) {
    // dominant eigenvector of the gyro scatter matrix (power iteration)
    var v = [1.0, 0.7, 0.4];
    for (var it = 0; it < 200; it++) {
      final w = List.generate(3, (i) => _gg[i][0] * v[0] + _gg[i][1] * v[1] + _gg[i][2] * v[2] + 1e-9 * v[i]);
      final n = math.sqrt(_dot(w, w));
      if (n == 0) break;
      v = w.map((e) => e / n).toList();
    }
    final sign = (v[0] * x[0] + v[1] * x[1] + v[2] * x[2]) * y >= 0 ? 1.0 : -1.0;
    for (var i = 0; i < 3; i++) {
      theta[i] = sign * v[i];
    }
    P = _eye(4, 10.0);
  }

  void _rls(List<double> x, double y) {
    final px = List.generate(4, (i) => _dot(P[i], x));
    final den = lam + _dot(x, px);
    final k = px.map((e) => e / den).toList();
    final err = y - _dot(x, theta);
    for (var i = 0; i < 4; i++) {
      theta[i] += k[i] * err;
    }
    P = List.generate(4, (i) => List.generate(4, (j) => (P[i][j] - k[i] * px[j]) / lam));
  }

  void pushLateral(List<double> accHp, double v, double omega) {
    if (!omega.isFinite || v < minSpeed || omega.abs() < 0.05) return;
    final y = v * omega;
    final x = accHp.map((e) => e.isFinite ? e : 0.0).toList();
    final px = List.generate(3, (i) => _dot(pu[i], x));
    final den = 0.999 + _dot(x, px);
    final k = px.map((e) => e / den).toList();
    final err = y - _dot(x, u);
    for (var i = 0; i < 3; i++) {
      u[i] += k[i] * err;
    }
    pu = List.generate(3, (i) => List.generate(3, (j) => (pu[i][j] - k[i] * px[j]) / 0.999));
    latCount++;
  }

  double lateralAcc(List<double> accHp) => latCount > 200 ? _dot(u, accHp.map((e) => e.isFinite ? e : 0.0).toList()) : double.nan;
}
