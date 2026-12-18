// Golden-vector parity: the Dart engine must reproduce the Python engine.
import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;

import 'package:flutter_test/flutter_test.dart';
import 'package:intellinav/data/trip_csv.dart';
import 'package:intellinav/engine/engine.dart';
import 'package:intellinav/engine/features.dart';
import 'package:intellinav/engine/geo.dart';
import 'package:intellinav/engine/map_matcher.dart';
import 'package:intellinav/engine/nets.dart';
import 'package:intellinav/engine/road_graph.dart';

Map<String, dynamic> _json(String p) => jsonDecode(File(p).readAsStringSync()) as Map<String, dynamic>;
List<double> _d(dynamic l) => (l as List).map((e) => (e as num).toDouble()).toList();

void main() {
  final g = _json('test/golden/engine_golden.json');
  final net = IdrNet(_json('assets/models/idrnet.json')['weights']);
  SpeedTracker tracker() => SpeedTracker(_json('assets/models/speedtracker.json')['weights']);

  test('feature stream matches python', () {
    final fs = FeatureStream();
    final acc = (g['features']['acc'] as List).map(_d).toList();
    final gyr = (g['features']['gyro'] as List).map(_d).toList();
    final ref = (g['features']['out'] as List).map(_d).toList();
    for (var i = 0; i < acc.length; i++) {
      final f = fs.push(acc[i], gyr[i]);
      for (var c = 0; c < nCh; c++) {
        expect(f[c], closeTo(ref[i][c], 1e-5));
      }
    }
  });

  test('IDRNet and speed tracker match python', () {
    final feats = (g['features']['out'] as List).map(_d).toList();
    final y = net.call(feats);
    final ref = _d(g['idrnet_out']);
    for (var i = 0; i < 5; i++) {
      expect(y[i], closeTo(ref[i], 1e-5));
    }
    final tr = tracker()..reset(12.0);
    final tref = (g['tracker_out'] as List).map(_d).toList();
    for (var b = 0; b < 5; b++) {
      final rows = feats.sublist(b * 10, b * 10 + 10);
      final mean = List.generate(8, (c) => rows.map((r) => r[c]).reduce((a, b) => a + b) / 10);
      final sd = List.generate(8, (c) => math.sqrt(rows.map((r) => math.pow(r[c] - mean[c], 2)).reduce((a, b) => a + b) / 10));
      final o = tr.step([...mean, ...sd, 1.0, 0.5]);
      expect(o[0], closeTo(tref[b][0], 1e-5));
      expect(o[1], closeTo(tref[b][1], 1e-5));
    }
  });

  test('full engine on a real IO-VNBD trip (with 60 s GNSS outage + map) matches python', () {
    final rows = parseTripCsvGz(File('assets/trips/${g['trip']}.csv.gz').readAsBytesSync());
    final graph = RoadGraph.fromGzipBytes(File('assets/maps/${g['trip']}.json.gz').readAsBytesSync());
    final cfg = EngineConfig()..mapMatcher = OnlineMapMatcher(graph);
    final eng = IdrEngine(model: net, tracker: tracker(), config: cfg);
    final out = _d(g['outage']);
    final states = (g['states'] as List);
    var si = 0;
    var maxPos = 0.0, maxHead = 0.0, maxSpd = 0.0;
    for (var k = 0; k < (g['n'] as int); k++) {
      final r = rows[k];
      eng.pushImu(r.t, r.acc, r.gyro);
      if (r.newFix && !(r.t >= out[0] && r.t < out[1])) {
        eng.pushGnss(r.t, r.lat, r.lon, speed: r.speed, courseDeg: r.course, accuracyM: r.accuracy, satellites: r.sats);
      }
      if (si < states.length && states[si][0] == k) {
        final s = eng.state().m;
        final ref = states[si];
        maxPos = math.max(maxPos, math.sqrt(math.pow(s['east'] - ref[1], 2) + math.pow(s['north'] - ref[2], 2)));
        maxHead = math.max(maxHead, wrapPi(s['heading'] - (ref[3] as num).toDouble()).abs());
        maxSpd = math.max(maxSpd, (s['speed'] - ref[4]).abs());
        expect(s['mode'], ref[6], reason: 'mode at sample $k');
        si++;
      }
    }
    // ignore: avoid_print
    print('parity over ${states.length} states: max pos diff ${maxPos.toStringAsExponential(2)} m, '
        'heading ${maxHead.toStringAsExponential(2)} rad, speed ${maxSpd.toStringAsExponential(2)} m/s');
    expect(si, states.length);
    expect(maxPos, lessThan(1e-3));
    expect(maxHead, lessThan(1e-5));
    expect(maxSpd, lessThan(1e-5));
  });
}
