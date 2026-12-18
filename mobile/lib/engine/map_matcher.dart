// ignore_for_file: non_constant_identifier_names
// Online map constraint inside the filter. Mirrors idr_engine/mapmatch/online.py.
import 'dart:math' as math;
import 'ekf.dart';
import 'geo.dart';
import 'road_graph.dart';

class OnlineMapMatcher {
  OnlineMapMatcher(this.graph,
      {this.everyS = 1.0, this.searchM = 60.0, this.crossStd = 4.0, double headingStdDeg = 6.0,
      this.jumpPenalty = 6.0, this.junctionClearance = 15.0})
      : headingStd = rad(headingStdDeg);
  RoadGraph graph;
  final double everyS, searchM, crossStd, headingStd, jumpPenalty, junctionClearance;
  int? current;
  double _lastT = -1e9;
  int matched = 0;

  OnlineMapMatcher clone() => OnlineMapMatcher(graph, everyS: everyS, searchM: searchM, crossStd: crossStd,
      headingStdDeg: deg(headingStd), jumpPenalty: jumpPenalty, junctionClearance: junctionClearance)
    ..current = current
    .._lastT = _lastT
    ..matched = matched;

  void reset() => current = null;

  void constrain(Ekf ekf, double t) {
    if (t - _lastT < everyS) return;
    _lastT = t;
    final x = ekf.x[0], y = ekf.x[1], psi = ekf.x[2], v = ekf.x[3];
    if (v < 1.0) return;
    final radius = math.min(searchM, 15.0 + 3.0 * ekf.posStd);
    final ids = graph.candidates(x, y, radius);
    if (ids.isEmpty) {
      current = null;
      return;
    }
    final g = graph;
    final pr = ids.map((i) => g.project(i, x, y)).toList();
    final sigma = math.max(crossStd, ekf.posStd);
    final near = current == null ? <int>{} : ({...g.connected(current!), current!});
    final dpsi = <double>[], cost = <double>[];
    for (var c = 0; c < ids.length; c++) {
      final i = ids[c];
      var dp = wrapPi(psi - g.bearing[i]).abs();
      if (!g.oneway[i]) dp = math.min(dp, math.pi - dp);
      dpsi.add(dp);
      var k = math.pow(pr[c][0] / sigma, 2) + math.pow(dp / rad(20.0), 2);
      if (current != null && !near.contains(i)) k += jumpPenalty;
      cost.add(k.toDouble());
    }
    final order = List.generate(ids.length, (c) => c)..sort((a, b) => cost[a].compareTo(cost[b]));
    final k = order[0];
    if (dpsi[k] > rad(45.0)) return;
    var ambiguous = false;
    for (final j in order.skip(1).take(3)) {
      if (cost[j] - cost[k] > 3.0) break;
      var bd = wrapPi(g.bearing[ids[j]] - g.bearing[ids[k]]).abs();
      bd = math.min(bd, math.pi - bd);
      if (bd > rad(15.0) || pr[j][0] > pr[k][0] + 2.0 * crossStd) {
        ambiguous = true;
        break;
      }
    }
    final e = ids[k];
    current = e;
    matched++;
    final nx = -g.dy[e], ny = g.dx[e];
    final resid = (pr[k][2] - x) * nx + (pr[k][3] - y) * ny;
    if (ambiguous) return;
    final H = List.filled(nS, 0.0);
    H[0] = nx;
    H[1] = ny;
    ekf.update([resid], [H], [[crossStd * crossStd]], chi2_1 * 4, only: const [0, 1, 2]);
    final s = pr[k][1];
    if (junctionClearance < s && s < g.len[e] - junctionClearance) {
      var road = g.bearing[e];
      if (!g.oneway[e] && wrapPi(psi - road).abs() > math.pi / 2) road += math.pi;
      final Hh = List.filled(nS, 0.0);
      Hh[2] = 1.0;
      ekf.update([wrapPi(road - psi)], [Hh], [[headingStd * headingStd]], chi2_1, only: const [0, 1, 2, 4]);
    }
  }
}
