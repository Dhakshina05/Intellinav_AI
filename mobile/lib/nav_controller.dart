// Drives the engine from either a replayed IO-VNBD trip or the phone's live sensors.
import 'dart:async';
import 'dart:convert';
import 'dart:math' as math;

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart' show rootBundle;
import 'package:geolocator/geolocator.dart';
import 'package:sensors_plus/sensors_plus.dart';

import 'data/trip_csv.dart';
import 'engine/engine.dart';
import 'engine/geo.dart';
import 'engine/map_matcher.dart';
import 'engine/nets.dart';
import 'engine/road_graph.dart';

enum Source { replay, live }

class NavController extends ChangeNotifier {
  IdrNet? _net;
  Map<String, dynamic>? _trackerW;
  RoadGraph? graph;
  List<TripRow> trip = [];
  String tripName = 'Vta17';

  Source source = Source.replay;
  late IdrEngine engine;
  EngineState? state;
  bool running = false;
  bool tunnel = false; // GNSS blocked (simulated tunnel / blackout)
  double replaySpeed = 5.0;
  int _row = 0;
  double simT = 0;
  Timer? _timer;
  final Stopwatch _wall = Stopwatch();
  double _lastWall = 0;

  // live
  StreamSubscription? _accSub, _gyrSub, _gpsSub;
  List<double> _lastAcc = [0, 0, 9.81];
  int liveImuCount = 0;

  // trails for drawing
  final List<List<double>> truthTrail = [], engineTrail = [], gnssFixes = [];
  final List<List<double>> tunnelTrail = [];
  double? errorM; // distance to ground truth (replay only)
  double tunnelDist = 0, tunnelStartErr = 0;
  double? lastTunnelDriftPct;
  double stepMicros = 0;

  bool get loaded => _net != null;

  Future<void> load() async {
    Map<String, dynamic> j(String s) => jsonDecode(s) as Map<String, dynamic>;
    _net = IdrNet(j(await rootBundle.loadString('assets/models/idrnet.json'))['weights']);
    _trackerW = j(await rootBundle.loadString('assets/models/speedtracker.json'))['weights'];
    final g = await rootBundle.load('assets/maps/$tripName.json.gz');
    graph = RoadGraph.fromGzipBytes(g.buffer.asUint8List());
    final t = await rootBundle.load('assets/trips/$tripName.csv.gz');
    trip = parseTripCsvGz(t.buffer.asUint8List());
    reset();
  }

  void reset() {
    stop();
    final cfg = EngineConfig()..mapMatcher = graph == null ? null : OnlineMapMatcher(graph!);
    engine = IdrEngine(model: _net, tracker: _trackerW == null ? null : SpeedTracker(_trackerW!), config: cfg);
    _row = 0;
    simT = 0;
    state = null;
    errorM = null;
    tunnel = false;
    lastTunnelDriftPct = null;
    for (final l in [truthTrail, engineTrail, gnssFixes, tunnelTrail]) {
      l.clear();
    }
    notifyListeners();
  }

  void setSource(Source s) {
    if (s == source) return;
    source = s;
    reset();
  }

  void toggleTunnel() {
    tunnel = !tunnel;
    if (tunnel) {
      tunnelTrail.clear();
      tunnelDist = 0;
      tunnelStartErr = errorM ?? 0;
    } else if (source == Source.replay && tunnelDist > 20 && errorM != null) {
      lastTunnelDriftPct = 100 * errorM! / tunnelDist;
    }
    notifyListeners();
  }

  // ------------------------------------------------------------- replay
  void start() {
    if (running) return;
    running = true;
    if (source == Source.live) {
      _startLive();
    } else {
      _wall
        ..reset()
        ..start();
      _lastWall = 0;
      _timer = Timer.periodic(const Duration(milliseconds: 16), (_) => _replayFrame());
    }
    notifyListeners();
  }

  void stop() {
    running = false;
    _timer?.cancel();
    _timer = null;
    _accSub?.cancel();
    _gyrSub?.cancel();
    _gpsSub?.cancel();
    _accSub = _gyrSub = _gpsSub = null;
    notifyListeners();
  }

  void _replayFrame() {
    final now = _wall.elapsedMicroseconds / 1e6;
    simT += (now - _lastWall) * replaySpeed;
    _lastWall = now;
    final sw = Stopwatch()..start();
    var n = 0;
    while (_row < trip.length && trip[_row].t <= simT) {
      final r = trip[_row];
      final prevGt = _row > 0 ? trip[_row - 1] : r;
      engine.pushImu(r.t, r.acc, r.gyro);
      if (r.newFix && !tunnel) {
        engine.pushGnss(r.t, r.lat, r.lon, speed: r.speed, courseDeg: r.course, accuracyM: r.accuracy, satellites: r.sats);
        gnssFixes.add([r.lat, r.lon]);
      }
      if (_row % 5 == 0) truthTrail.add([r.gtLat, r.gtLon]);
      if (tunnel && r.gtSpeed.isFinite) tunnelDist += r.gtSpeed * (r.t - prevGt.t);
      _row++;
      n++;
    }
    if (n > 0) stepMicros = sw.elapsedMicroseconds / n;
    if (_row >= trip.length) stop();
    if (n > 0 && engine.ekf.initialised) {
      state = engine.state();
      final r = trip[_row - 1];
      engineTrail.add([state!.lat, state!.lon]);
      if (tunnel) tunnelTrail.add([state!.lat, state!.lon]);
      if (engine.origin != null) {
        final a = latLonToEnu(state!.m['lat'], state!.m['lon'], engine.origin![0], engine.origin![1]);
        final b = latLonToEnu(r.gtLat, r.gtLon, engine.origin![0], engine.origin![1]);
        errorM = math.sqrt(math.pow(a[0] - b[0], 2) + math.pow(a[1] - b[1], 2));
      }
    }
    notifyListeners();
  }

  double get progress => trip.isEmpty ? 0 : _row / trip.length;

  // --------------------------------------------------------------- live
  Future<void> _startLive() async {
    var perm = await Geolocator.checkPermission();
    if (perm == LocationPermission.denied) perm = await Geolocator.requestPermission();
    _wall
      ..reset()
      ..start();
    double now() => _wall.elapsedMicroseconds / 1e6;
    _accSub = accelerometerEventStream(samplingPeriod: SensorInterval.gameInterval)
        .listen((e) => _lastAcc = [e.x, e.y, e.z]);
    _gyrSub = gyroscopeEventStream(samplingPeriod: SensorInterval.gameInterval).listen((e) {
      engine.pushImu(now(), _lastAcc, [e.x, e.y, e.z]);
      liveImuCount++;
      if (engine.ekf.initialised && liveImuCount % 5 == 0) {
        state = engine.state();
        engineTrail.add([state!.lat, state!.lon]);
        if (tunnel) tunnelTrail.add([state!.lat, state!.lon]);
        notifyListeners();
      }
    });
    if (perm == LocationPermission.always || perm == LocationPermission.whileInUse) {
      _gpsSub = Geolocator.getPositionStream(
              locationSettings: const LocationSettings(accuracy: LocationAccuracy.bestForNavigation, distanceFilter: 0))
          .listen((p) {
        if (tunnel) return;
        engine.pushGnss(now(), p.latitude, p.longitude,
            speed: p.speed >= 0 ? p.speed : null,
            courseDeg: p.heading >= 0 && p.speed > 1 ? p.heading : null,
            accuracyM: p.accuracy);
        gnssFixes.add([p.latitude, p.longitude]);
      });
    }
  }

  @override
  void dispose() {
    stop();
    super.dispose();
  }
}
