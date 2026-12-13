// ignore_for_file: non_constant_identifier_names
// Planar GNSS+INS EKF. Mirrors idr_engine/fusion/ekf.py (same equations, same order).
import 'dart:math' as math;
import 'geo.dart';

const int nS = 6;
const int iE = 0, iN = 1, iPsi = 2, iV = 3, iBg = 4, iBa = 5;
const double chi2_1 = 10.83, chi2_2 = 13.82;

class EkfParams {
  double gyroNoise = 0.03, accelNoise = 0.35, gyroBiasRw = 2.0e-4, accelBiasRw = 5.0e-3, posNoise = 0.05;
  double gnssPosMinStd = 2.5, gnssSpeedStd = 0.4, gnssCourseStdDeg = 3.0;
  double zuptStd = 0.03, zaruStd = 0.003, nhcStd = 0.6;
  bool gate = true;
  double maxGyroBias = 0.05;
  int maxConsecutiveRejects = 2;
  double initHeadingStdDeg = 20.0, initSpeedStd = 2.0, initGyroBiasStd = 0.01, initAccelBiasStd = 0.2;
}

List<List<double>> eye([double s = 1.0]) => List.generate(nS, (i) => List.generate(nS, (j) => i == j ? s : 0.0));

class Ekf {
  Ekf([EkfParams? p]) : params = p ?? EkfParams();
  final EkfParams params;
  List<double> x = List.filled(nS, 0.0);
  List<List<double>> P = eye();
  bool initialised = false;
  int rejected = 0, resets = 0;
  final Map<String, int> consecutiveRejects = {};

  Ekf clone() {
    final c = Ekf(params)
      ..x = List.of(x)
      ..P = P.map((r) => List.of(r)).toList()
      ..initialised = initialised
      ..rejected = rejected
      ..resets = resets;
    c.consecutiveRejects.addAll(consecutiveRejects);
    return c;
  }

  void initialise(double e, double n, double heading, double speed, {double posStd = 5.0, double gyroBias = 0.0}) {
    final p = params;
    x = [e, n, heading, math.max(0.0, speed), gyroBias, 0.0];
    final d = [posStd * posStd, posStd * posStd, math.pow(rad(p.initHeadingStdDeg), 2).toDouble(),
      p.initSpeedStd * p.initSpeedStd, p.initGyroBiasStd * p.initGyroBiasStd, p.initAccelBiasStd * p.initAccelBiasStd];
    P = List.generate(nS, (i) => List.generate(nS, (j) => i == j ? d[i] : 0.0));
    initialised = true;
  }

  void freezeGyroBias() {
    x[iBg] = 0.0;
    for (var k = 0; k < nS; k++) {
      P[iBg][k] = 0.0;
      P[k][iBg] = 0.0;
    }
    P[iBg][iBg] = 1e-8;
  }

  void predict(double omega, double aFwd, double dt, {double qScale = 1.0, double headingQScale = 1.0}) {
    if (dt <= 0) return;
    final p = params;
    final E = x[0], N = x[1], psi = x[2], v = x[3], bg = x[4], ba = x[5];
    final w = omega - bg, a = aFwd - ba;
    final psiMid = psi + 0.5 * w * dt;
    final c = math.cos(psiMid), s = math.sin(psiMid);
    x = [E + v * c * dt, N + v * s * dt, wrapPi(psi + w * dt), math.max(0.0, v + a * dt), bg, ba];
    final F = eye();
    F[iE][iPsi] = -v * s * dt;
    F[iE][iV] = c * dt;
    F[iE][iBg] = 0.5 * v * s * dt * dt;
    F[iN][iPsi] = v * c * dt;
    F[iN][iV] = s * dt;
    F[iN][iBg] = -0.5 * v * c * dt * dt;
    F[iPsi][iBg] = -dt;
    F[iV][iBa] = -dt;
    final q = [p.posNoise * p.posNoise * dt, p.posNoise * p.posNoise * dt, p.gyroNoise * p.gyroNoise * dt * headingQScale,
      p.accelNoise * p.accelNoise * dt * qScale, p.gyroBiasRw * p.gyroBiasRw * dt, p.accelBiasRw * p.accelBiasRw * dt];
    // P = F P F^T + Q
    final FP = List.generate(nS, (i) => List.generate(nS, (j) {
          var t = 0.0;
          for (var k = 0; k < nS; k++) {
            t += F[i][k] * P[k][j];
          }
          return t;
        }));
    final out = List.generate(nS, (i) => List.generate(nS, (j) {
          var t = 0.0;
          for (var k = 0; k < nS; k++) {
            t += FP[i][k] * F[j][k];
          }
          return t + (i == j ? q[i] : 0.0);
        }));
    _symm(out);
    P = out;
  }

  void _symm(List<List<double>> M) {
    for (var i = 0; i < nS; i++) {
      for (var j = i + 1; j < nS; j++) {
        final a = 0.5 * (M[i][j] + M[j][i]);
        M[i][j] = a;
        M[j][i] = a;
      }
    }
  }

  /// Generic update for 1 or 2 measurement rows. H: m x 6, R: m x m.
  bool update(List<double> y, List<List<double>> H, List<List<double>> R, double chi2,
      {String key = '', List<int>? only}) {
    final m = y.length;
    List<List<double>> PHt() => List.generate(nS, (i) => List.generate(m, (r) {
          var t = 0.0;
          for (var k = 0; k < nS; k++) {
            t += P[i][k] * H[r][k];
          }
          return t;
        }));
    List<List<double>> sMat(List<List<double>> pht) => List.generate(m, (a) => List.generate(m, (b) {
          var t = R[a][b];
          for (var k = 0; k < nS; k++) {
            t += H[a][k] * pht[k][b];
          }
          return t;
        }));
    List<List<double>>? inv(List<List<double>> S) {
      if (m == 1) return S[0][0] == 0 ? null : [[1 / S[0][0]]];
      final det = S[0][0] * S[1][1] - S[0][1] * S[1][0];
      if (det == 0) return null;
      return [[S[1][1] / det, -S[0][1] / det], [-S[1][0] / det, S[0][0] / det]];
    }

    var pht = PHt();
    var Si = inv(sMat(pht));
    if (Si == null) return false;
    if (params.gate && chi2 > 0) {
      var d2 = 0.0;
      for (var a = 0; a < m; a++) {
        for (var b = 0; b < m; b++) {
          d2 += y[a] * Si[a][b] * y[b];
        }
      }
      final nRej = consecutiveRejects[key] ?? 0;
      if (d2 > chi2 && (key.isEmpty || nRej < params.maxConsecutiveRejects)) {
        rejected++;
        consecutiveRejects[key] = nRej + 1;
        return false;
      }
      if (d2 > chi2) {
        // diverged: re-open covariance along the measured states (P += H^T diag(y^2) H)
        for (var i = 0; i < nS; i++) {
          for (var j = 0; j < nS; j++) {
            var t = 0.0;
            for (var r = 0; r < m; r++) {
              t += H[r][i] * y[r] * y[r] * H[r][j];
            }
            P[i][j] += t;
          }
        }
        resets++;
        pht = PHt();
        Si = inv(sMat(pht))!;
      }
    }
    if (key.isNotEmpty) consecutiveRejects[key] = 0;
    final K = List.generate(nS, (i) => List.generate(m, (b) {
          var t = 0.0;
          for (var a = 0; a < m; a++) {
            t += pht[i][a] * Si![a][b];
          }
          return (only == null || only.contains(i)) ? t : 0.0;
        }));
    for (var i = 0; i < nS; i++) {
      for (var a = 0; a < m; a++) {
        x[i] += K[i][a] * y[a];
      }
    }
    x[iPsi] = wrapPi(x[iPsi]);
    x[iV] = math.max(0.0, x[iV]);
    x[iBg] = x[iBg].clamp(-params.maxGyroBias, params.maxGyroBias);
    // Joseph form: P = (I-KH) P (I-KH)^T + K R K^T
    final IKH = List.generate(nS, (i) => List.generate(nS, (j) {
          var t = i == j ? 1.0 : 0.0;
          for (var a = 0; a < m; a++) {
            t -= K[i][a] * H[a][j];
          }
          return t;
        }));
    final A = List.generate(nS, (i) => List.generate(nS, (j) {
          var t = 0.0;
          for (var k = 0; k < nS; k++) {
            t += IKH[i][k] * P[k][j];
          }
          return t;
        }));
    final out = List.generate(nS, (i) => List.generate(nS, (j) {
          var t = 0.0;
          for (var k = 0; k < nS; k++) {
            t += A[i][k] * IKH[j][k];
          }
          for (var a = 0; a < m; a++) {
            for (var b = 0; b < m; b++) {
              t += K[i][a] * R[a][b] * K[j][b];
            }
          }
          return t;
        }));
    _symm(out);
    P = out;
    return true;
  }

  List<double> _row(int idx, [double v = 1.0]) => List.generate(nS, (k) => k == idx ? v : 0.0);

  bool updatePosition(double e, double n, double std, {bool gate = true}) {
    std = math.max(std, params.gnssPosMinStd);
    return update([e - x[iE], n - x[iN]], [_row(iE), _row(iN)], [[std * std, 0], [0, std * std]],
        gate ? chi2_2 : 0.0, key: 'gnss_pos');
  }

  bool updateSpeed(double speed, double std, {bool gate = true, String key = ''}) =>
      update([speed - x[iV]], [_row(iV)], [[std * std]], gate ? chi2_1 : 0.0, key: key);

  bool updateHeading(double heading, double std, {bool gate = true, String key = ''}) =>
      update([wrapPi(heading - x[iPsi])], [_row(iPsi)], [[std * std]], gate ? chi2_1 : 0.0, key: key);

  bool updateGnssCourse(double courseEnu, double speed) {
    if (speed < 3.0) return false;
    final std = rad(params.gnssCourseStdDeg) * 10.0 / math.max(speed, 3.0);
    return updateHeading(courseEnu, std, key: 'gnss_course');
  }

  bool updateZupt() => updateSpeed(0.0, params.zuptStd, gate: false);

  bool updateZaru(double omega) =>
      update([omega - x[iBg]], [_row(iBg)], [[params.zaruStd * params.zaruStd]], 0.0);

  bool updateNhc(double aLat, double omega) {
    final v = x[iV], bg = x[iBg], w = omega - bg;
    if (w.abs() < 0.03) return false;
    final H = List.filled(nS, 0.0);
    H[iV] = w;
    H[iBg] = -v;
    return update([aLat - v * w], [H], [[params.nhcStd * params.nhcStd]], chi2_1);
  }

  double get posStd => math.sqrt(math.max(0.0, 0.5 * (P[iE][iE] + P[iN][iN])));
}
