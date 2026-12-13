// Dependency-free runtimes for IDRNet and the AI outage speed tracker.
// Mirror NumpyIDRNet / NumpySpeedTracker (python) line by line; weights are
// the JSON files exported by training (assets/models/*.json).
import 'dart:math' as math;

typedef Mat = List<List<double>>;

Mat _mat(dynamic v) => (v as List).map((r) => (r as List).map((x) => (x as num).toDouble()).toList()).toList();
List<double> _vec(dynamic v) => (v as List).map((x) => (x as num).toDouble()).toList();
double _sig(double z) => 1.0 / (1.0 + math.exp(-z));
double _softplus(double y) => math.log(1 + math.exp(-y.abs())) + math.max(y, 0.0);
double _tanh(double x) {
  final e = math.exp(2 * x.clamp(-20.0, 20.0));
  return (e - 1) / (e + 1);
}

List<double> _mv(Mat W, List<double> x, List<double> b) {
  final out = List<double>.from(b);
  for (var i = 0; i < W.length; i++) {
    final row = W[i];
    var s = 0.0;
    for (var j = 0; j < x.length; j++) {
      s += row[j] * x[j];
    }
    out[i] += s;
  }
  return out;
}

/// One GRU step (PyTorch gate order r, z, n).
List<double> gruStep(Mat wi, Mat wh, List<double> bi, List<double> bh, List<double> x, List<double> h) {
  final hn = h.length;
  final gi = _mv(wi, x, bi), gh = _mv(wh, h, bh);
  final out = List<double>.filled(hn, 0);
  for (var k = 0; k < hn; k++) {
    final r = _sig(gi[k] + gh[k]);
    final z = _sig(gi[hn + k] + gh[hn + k]);
    final n = _tanh(gi[2 * hn + k] + r * gh[2 * hn + k]);
    out[k] = (1 - z) * n + z * h[k];
  }
  return out;
}

class IdrNet {
  IdrNet(Map<String, dynamic> w)
      : c1w = (w['conv1.weight'] as List).map(_mat).toList(),
        c1b = _vec(w['conv1.bias']),
        c2w = (w['conv2.weight'] as List).map(_mat).toList(),
        c2b = _vec(w['conv2.bias']),
        wi = _mat(w['gru.weight_ih_l0']),
        wh = _mat(w['gru.weight_hh_l0']),
        bi = _vec(w['gru.bias_ih_l0']),
        bh = _vec(w['gru.bias_hh_l0']),
        hw = _mat(w['head.weight']),
        hb = _vec(w['head.bias']);
  final List<Mat> c1w, c2w; // [Cout][Cin][K]
  final List<double> c1b, c2b, bi, bh, hb;
  final Mat wi, wh, hw;

  static List<List<double>> _conv(List<List<double>> x, List<Mat> W, List<double> b, int dil) {
    final cout = W.length, cin = W[0].length, k = W[0][0].length;
    final T = x.length - dil * (k - 1);
    return List.generate(T, (t) {
      return List.generate(cout, (o) {
        var s = b[o];
        for (var kk = 0; kk < k; kk++) {
          final row = x[t + dil * kk];
          for (var c = 0; c < cin; c++) {
            s += W[o][c][kk] * row[c];
          }
        }
        return s > 0 ? s : 0.0;
      });
    });
  }

  /// x: WINDOW x 8 features -> [speed, logVar, logitStat, logitShock, logitHandling]
  List<double> call(List<List<double>> x) {
    var h = _conv(x, c1w, c1b, 1);
    h = _conv(h, c2w, c2b, 2);
    var s = List<double>.filled(wh[0].length, 0);
    for (final row in h) {
      s = gruStep(wi, wh, bi, bh, row, s);
    }
    final y = _mv(hw, s, hb);
    return [_softplus(y[0]) * 10.0, y[1].clamp(-6.0, 6.0), y[2], y[3], y[4]];
  }
}

const int block = 10;
const double speedScale = 10.0, timeScale = 60.0;

/// Per-second block features (mean, population std of 8 channels, peaks of |acc|,|gyro|).
List<double> blockFromWindow(List<List<double>> window) {
  final rows = window.sublist(window.length - block);
  final mean = List<double>.filled(8, 0), sd = List<double>.filled(8, 0);
  for (var c = 0; c < 8; c++) {
    var m = 0.0;
    for (final r in rows) {
      m += r[c];
    }
    m /= block;
    var v = 0.0;
    for (final r in rows) {
      v += (r[c] - m) * (r[c] - m);
    }
    mean[c] = m;
    sd[c] = math.sqrt(v / block);
  }
  final p6 = rows.map((r) => r[6]).reduce(math.max), p7 = rows.map((r) => r[7]).reduce(math.max);
  return [...mean, ...sd, p6, p7];
}

class SpeedTracker {
  SpeedTracker(Map<String, dynamic> w)
      : initW = _mat(w['init.weight']).map((r) => r[0]).toList(),
        initB = _vec(w['init.bias']),
        wi = _mat(w['gru.weight_ih']),
        wh = _mat(w['gru.weight_hh']),
        bi = _vec(w['gru.bias_ih']),
        bh = _vec(w['gru.bias_hh']),
        hw = _mat(w['head.weight']),
        hb = _vec(w['head.bias']);
  final List<double> initW, initB, bi, bh, hb;
  final Mat wi, wh, hw;
  List<double>? h;
  double anchor = double.nan, tSince = 0;

  void reset(double anchorSpeed) {
    anchor = anchorSpeed;
    tSince = 0;
    h = List.generate(initW.length, (i) => _tanh(initW[i] * (anchor / speedScale) + initB[i]));
  }

  /// Returns [speed, logVar] (NaN until anchored).
  List<double> step(List<double> blk, [double dt = 1.0]) {
    if (h == null) return [double.nan, double.nan];
    tSince += dt;
    final x = [...blk, anchor / speedScale, tSince / timeScale];
    h = gruStep(wi, wh, bi, bh, x, h!);
    final y = _mv(hw, h!, hb);
    final a = y[0] + anchor / speedScale;
    return [_softplus(a) * speedScale, y[1].clamp(-6.0, 6.0)];
  }
}
