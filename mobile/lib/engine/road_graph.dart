// Offline road graph (same gzip-JSON file the Python engine uses). Mirrors mapmatch/graph.py.
import 'dart:convert';
import 'dart:io' show gzip;
import 'dart:math' as math;
import 'geo.dart';

class RoadGraph {
  RoadGraph(this.origin, this.nodesLL, this.edges, {this.cell = 100.0}) {
    xy = nodesLL.map((p) => latLonToEnu(p[0], p[1], origin[0], origin[1])).toList();
    final m = edges.length;
    ax = List.filled(m, 0); ay = List.filled(m, 0); dx = List.filled(m, 0); dy = List.filled(m, 0);
    len = List.filled(m, 0); bearing = List.filled(m, 0); oneway = List.filled(m, false);
    for (var i = 0; i < m; i++) {
      final a = xy[edges[i][0]], b = xy[edges[i][1]];
      final l = math.max(math.sqrt(math.pow(b[0] - a[0], 2) + math.pow(b[1] - a[1], 2)), 1e-6);
      ax[i] = a[0]; ay[i] = a[1]; len[i] = l;
      dx[i] = (b[0] - a[0]) / l; dy[i] = (b[1] - a[1]) / l;
      bearing[i] = math.atan2(dy[i], dx[i]);
      oneway[i] = edges[i][2] != 0;
      adj.putIfAbsent(edges[i][0], () => []).add(i);
      adj.putIfAbsent(edges[i][1], () => []).add(i);
      final x0 = (math.min(a[0], b[0]) / cell).floor(), x1 = (math.max(a[0], b[0]) / cell).floor();
      final y0 = (math.min(a[1], b[1]) / cell).floor(), y1 = (math.max(a[1], b[1]) / cell).floor();
      for (var gx = x0; gx <= x1; gx++) {
        for (var gy = y0; gy <= y1; gy++) {
          grid.putIfAbsent(_key(gx, gy), () => []).add(i);
        }
      }
    }
  }

  factory RoadGraph.fromJson(Map<String, dynamic> d) => RoadGraph(
        (d['origin'] as List).map((e) => (e as num).toDouble()).toList(),
        (d['nodes'] as List).map((p) => [(p[0] as num).toDouble(), (p[1] as num).toDouble()]).toList(),
        (d['edges'] as List).map((e) => (e as List).map((v) => (v as num).toInt()).toList()).toList(),
      );

  factory RoadGraph.fromGzipBytes(List<int> bytes) =>
      RoadGraph.fromJson(jsonDecode(utf8.decode(gzip.decode(bytes))) as Map<String, dynamic>);

  RoadGraph reorigin(List<double> o) => RoadGraph(o, nodesLL, edges, cell: cell);

  /// [south, west, north, east] of the nodes.
  late final List<double> bbox = () {
    var s = 90.0, w = 180.0, n = -90.0, e = -180.0;
    for (final p in nodesLL) {
      s = math.min(s, p[0]); n = math.max(n, p[0]);
      w = math.min(w, p[1]); e = math.max(e, p[1]);
    }
    return [s, w, n, e];
  }();

  bool contains(double lat, double lon) => lat >= bbox[0] && lat <= bbox[2] && lon >= bbox[1] && lon <= bbox[3];

  /// Road polylines for drawing: consecutive edges of the same OSM way are chained,
  /// so a city draws ~10x fewer polylines than it has edges.
  List<List<List<double>>> wayPolylines() {
    final out = <List<List<double>>>[];
    List<List<double>>? cur;
    int? curWay, curEnd;
    for (final e in edges) {
      if (cur != null && e[3] == curWay && e[0] == curEnd) {
        cur.add(nodesLL[e[1]]);
      } else {
        cur = [nodesLL[e[0]], nodesLL[e[1]]];
        out.add(cur);
      }
      curWay = e[3];
      curEnd = e[1];
    }
    return out;
  }

  final List<double> origin;
  final List<List<double>> nodesLL;
  final List<List<int>> edges;
  final double cell;
  late List<List<double>> xy;
  late List<double> ax, ay, dx, dy, len, bearing;
  late List<bool> oneway;
  final Map<int, List<int>> adj = {};
  final Map<int, List<int>> grid = {};

  static int _key(int gx, int gy) => (gx + 100000) * 200003 + (gy + 100000);

  /// [distance, s along edge, px, py]
  List<double> project(int i, double x, double y) {
    final s = ((x - ax[i]) * dx[i] + (y - ay[i]) * dy[i]).clamp(0.0, len[i]);
    final px = ax[i] + dx[i] * s, py = ay[i] + dy[i] * s;
    return [math.sqrt((x - px) * (x - px) + (y - py) * (y - py)), s, px, py];
  }

  List<int> candidates(double x, double y, double radius) {
    final ids = <int>{};
    for (var gx = ((x - radius) / cell).floor(); gx <= ((x + radius) / cell).floor(); gx++) {
      for (var gy = ((y - radius) / cell).floor(); gy <= ((y + radius) / cell).floor(); gy++) {
        ids.addAll(grid[_key(gx, gy)] ?? const []);
      }
    }
    return ids.where((i) => project(i, x, y)[0] <= radius).toList()..sort();
  }

  Set<int> connected(int e) => {...?adj[edges[e][0]], ...?adj[edges[e][1]]};
}
