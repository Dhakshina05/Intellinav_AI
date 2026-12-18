import 'dart:math' as math;
import 'package:flutter/scheduler.dart';
import 'package:flutter_map/flutter_map.dart';
import 'package:latlong2/latlong.dart';
import 'package:material_ui/material_ui.dart';

import 'nav_controller.dart';

void main() => runApp(const IntelliNavApp());

class IntelliNavApp extends StatelessWidget {
  const IntelliNavApp({super.key});

  @override
  Widget build(BuildContext context) => MaterialApp(
        title: 'IntelliNav AI',
        debugShowCheckedModeBanner: false,
        theme: ThemeData(colorSchemeSeed: const Color(0xFF257DE0), useMaterial3: true),
        darkTheme: ThemeData(colorSchemeSeed: const Color(0xFF257DE0), brightness: Brightness.dark, useMaterial3: true),
        home: const NavScreen(),
      );
}

const _truthColor = Color(0xFF9C9C9C);
const _gnssColor = Color(0xFF257DE0);
const _engineColor = Color(0xFFF47230);

class NavScreen extends StatefulWidget {
  const NavScreen({super.key});
  @override
  State<NavScreen> createState() => _NavScreenState();
}

class _NavScreenState extends State<NavScreen> with SingleTickerProviderStateMixin {
  final c = NavController();
  final map = MapController();
  late final Ticker _ticker;
  LatLng? _shown; // smoothed marker position (60 fps)
  double _shownCourse = 0;
  bool _follow = true, _tiles = false, _mapReady = false;
  List<Polyline> _roads = [];
  int _roadsVersion = -1;

  @override
  void initState() {
    super.initState();
    c.load().then((_) => setState(_refreshRoads));
    _ticker = createTicker(_onFrame)..start();
  }

  void _refreshRoads() {
    _roadsVersion = c.mapVersion;
    final g = c.graph;
    _roads = g == null
        ? []
        : [
            for (final line in g.wayPolylines())
              Polyline(points: [for (final p in line) LatLng(p[0], p[1])], color: const Color(0x55808080), strokeWidth: 3)
          ];
  }

  // Glide the icon toward the latest engine state every frame (no jumps).
  void _onFrame(Duration _) {
    if (c.mapVersion != _roadsVersion) setState(_refreshRoads);
    final s = c.state;
    if (s == null || !s.lat.isFinite) return;
    final target = LatLng(s.lat, s.lon);
    _shown = _shown == null
        ? target
        : LatLng(_shown!.latitude + 0.25 * (target.latitude - _shown!.latitude),
            _shown!.longitude + 0.25 * (target.longitude - _shown!.longitude));
    var d = s.courseDeg - _shownCourse;
    d = (d + 540) % 360 - 180;
    _shownCourse = (_shownCourse + 0.25 * d) % 360;
    if (_follow && _mapReady) map.move(_shown!, map.camera.zoom);
    setState(() {});
  }

  @override
  void dispose() {
    _ticker.dispose();
    c.dispose();
    super.dispose();
  }

  List<LatLng> _ll(List<List<double>> l) => [for (final p in l) LatLng(p[0], p[1])];

  @override
  Widget build(BuildContext context) {
    final s = c.state;
    final cs = Theme.of(context).colorScheme;
    return Scaffold(
      appBar: AppBar(
        title: const Text('IntelliNav AI'),
        actions: [
          SegmentedButton<Source>(
            segments: const [
              ButtonSegment(value: Source.replay, label: Text('Replay'), icon: Icon(Icons.history)),
              ButtonSegment(value: Source.live, label: Text('Live'), icon: Icon(Icons.sensors)),
            ],
            selected: {c.source},
            onSelectionChanged: (v) => setState(() => c.setSource(v.first)),
          ),
          IconButton(
              tooltip: 'Calibration & AI status',
              icon: const Icon(Icons.tune),
              onPressed: () => showModalBottomSheet(context: context, builder: (_) => _StatusSheet(c: c))),
        ],
      ),
      body: !c.loaded
          ? const Center(child: CircularProgressIndicator())
          : Stack(children: [
              FlutterMap(
                mapController: map,
                options: MapOptions(
                  initialCenter: c.trip.isNotEmpty ? LatLng(c.trip.first.gtLat, c.trip.first.gtLon) : const LatLng(52.4, -1.5),
                  initialZoom: 16.5,
                  onMapReady: () => _mapReady = true,
                  onPositionChanged: (_, hasGesture) {
                    if (hasGesture) setState(() => _follow = false);
                  },
                ),
                children: [
                  if (_tiles)
                    TileLayer(urlTemplate: 'https://tile.openstreetmap.org/{z}/{x}/{y}.png', userAgentPackageName: 'ai.intellinav.intellinav'),
                  PolylineLayer(polylines: _roads), // offline road graph = offline basemap
                  PolylineLayer(polylines: [
                    if (c.source == Source.replay) Polyline(points: _ll(c.truthTrail), color: _truthColor, strokeWidth: 6),
                    Polyline(points: _ll(c.engineTrail), color: _engineColor, strokeWidth: 2.5),
                    Polyline(points: _ll(c.tunnelTrail), color: _engineColor, strokeWidth: 6),
                  ]),
                  CircleLayer(circles: [
                    for (final p in c.gnssFixes.length > 300 ? c.gnssFixes.sublist(c.gnssFixes.length - 300) : c.gnssFixes)
                      CircleMarker(point: LatLng(p[0], p[1]), radius: 4, color: _gnssColor, borderColor: Colors.white, borderStrokeWidth: 1),
                    if (_shown != null && s != null)
                      CircleMarker(
                          point: _shown!,
                          radius: s.posStd.clamp(2.0, 500.0),
                          useRadiusInMeter: true,
                          color: _engineColor.withValues(alpha: 0.15),
                          borderColor: _engineColor.withValues(alpha: 0.6),
                          borderStrokeWidth: 1),
                  ]),
                  if (_shown != null)
                    MarkerLayer(markers: [
                      Marker(
                          point: _shown!,
                          width: 40,
                          height: 40,
                          child: Transform.rotate(
                              angle: _shownCourse * 3.14159265 / 180,
                              child: const Icon(Icons.navigation, color: _engineColor, size: 36, shadows: [Shadow(blurRadius: 4)]))),
                    ]),
                ],
              ),
              Positioned(top: 12, left: 12, right: 12, child: _ModeBanner(c: c)),
              Positioned(
                right: 12,
                bottom: 150,
                child: Column(children: [
                  FloatingActionButton.small(
                      heroTag: 'follow',
                      tooltip: 'Follow vehicle',
                      onPressed: () => setState(() => _follow = true),
                      child: Icon(_follow ? Icons.my_location : Icons.location_searching)),
                  const SizedBox(height: 8),
                  FloatingActionButton.small(
                      heroTag: 'tiles',
                      tooltip: 'Online map tiles',
                      onPressed: () => setState(() => _tiles = !_tiles),
                      child: Icon(_tiles ? Icons.layers : Icons.layers_clear)),
                ]),
              ),
              Positioned(left: 0, right: 0, bottom: 0, child: _ControlBar(c: c, cs: cs)),
            ]),
    );
  }
}

class _ModeBanner extends StatelessWidget {
  const _ModeBanner({required this.c});
  final NavController c;

  @override
  Widget build(BuildContext context) {
    final s = c.state;
    final mode = s?.mode ?? 'WAITING FOR GNSS';
    final (color, icon, text) = switch (mode) {
      'GNSS_AIDED' => (const Color(0xFF008A17), Icons.satellite_alt, 'GNSS + AI fusion'),
      'DEAD_RECKONING' => (const Color(0xFFF2A600), Icons.explore, 'GNSS lost: AI dead reckoning'),
      'RECOVERY' => (const Color(0xFF257DE0), Icons.sync, 'GNSS back: blending'),
      _ => (Colors.grey, Icons.hourglass_empty, 'Waiting for first GNSS fix'),
    };
    return Material(
      elevation: 3,
      borderRadius: BorderRadius.circular(14),
      color: Theme.of(context).colorScheme.surface,
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
        child: Row(children: [
          Icon(icon, color: color),
          const SizedBox(width: 10),
          Expanded(
              child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
            Text(text, style: const TextStyle(fontWeight: FontWeight.w600)),
            Text(
                s == null
                    ? (c.source == Source.replay ? 'Press play to replay trip ${c.tripName}' : (c.mapLoading ? 'Loading offline city maps…' : 'Press play to start live sensors'))
                    : '±${s.posStd.toStringAsFixed(1)} m  ·  ${s.calibrated ? 'calibrated' : 'calibrating…'}'
                        '${c.errorM != null ? '  ·  error vs truth ${c.errorM!.toStringAsFixed(1)} m' : ''}'
                        '${c.source == Source.live ? '  ·  ${c.mapName == null ? 'no offline map here' : 'map: ${c.mapName!.replaceFirst('city_', '')}'}' : ''}',
                style: Theme.of(context).textTheme.bodySmall),
          ])),
          if (s != null)
            Column(crossAxisAlignment: CrossAxisAlignment.end, children: [
              Text('${(s.speed * 3.6).toStringAsFixed(0)} km/h', style: Theme.of(context).textTheme.titleMedium),
              Text('${s.courseDeg.toStringAsFixed(0)}°', style: Theme.of(context).textTheme.bodySmall),
            ]),
        ]),
      ),
    );
  }
}

class _ControlBar extends StatelessWidget {
  const _ControlBar({required this.c, required this.cs});
  final NavController c;
  final ColorScheme cs;

  @override
  Widget build(BuildContext context) {
    return Material(
      elevation: 8,
      color: cs.surface,
      child: SafeArea(
        top: false,
        child: Padding(
          padding: const EdgeInsets.fromLTRB(12, 8, 12, 8),
          child: Column(mainAxisSize: MainAxisSize.min, children: [
            if (c.source == Source.replay) LinearProgressIndicator(value: c.progress),
            const SizedBox(height: 8),
            Row(children: [
              IconButton.filled(
                  tooltip: c.running ? 'Pause' : 'Play',
                  onPressed: () => c.running ? c.stop() : c.start(),
                  icon: Icon(c.running ? Icons.pause : Icons.play_arrow)),
              const SizedBox(width: 8),
              IconButton(tooltip: 'Restart', onPressed: c.reset, icon: const Icon(Icons.replay)),
              if (c.source == Source.replay)
                DropdownButton<double>(
                  value: c.replaySpeed,
                  underline: const SizedBox(),
                  items: const [1.0, 5.0, 20.0].map((v) => DropdownMenuItem(value: v, child: Text('${v.toInt()}×'))).toList(),
                  onChanged: (v) => c.replaySpeed = v ?? 5.0,
                ),
              const Spacer(),
              FilledButton.tonalIcon(
                style: c.tunnel ? FilledButton.styleFrom(backgroundColor: const Color(0xFFF2A600), foregroundColor: Colors.black) : null,
                onPressed: c.state == null ? null : c.toggleTunnel,
                icon: Icon(c.tunnel ? Icons.wb_sunny : Icons.tonality),
                label: Text(c.tunnel ? 'Exit tunnel' : 'Simulate tunnel'),
              ),
            ]),
            if (c.tunnel || c.lastTunnelDriftPct != null)
              Padding(
                padding: const EdgeInsets.only(top: 4),
                child: Text(
                    c.tunnel
                        ? 'GNSS blocked · ${c.tunnelDist.toStringAsFixed(0)} m driven on IMU + AI + offline map'
                        : 'Last tunnel: drift ${c.lastTunnelDriftPct!.toStringAsFixed(1)} % of distance',
                    style: Theme.of(context).textTheme.bodySmall),
              ),
          ]),
        ),
      ),
    );
  }
}

class _StatusSheet extends StatelessWidget {
  const _StatusSheet({required this.c});
  final NavController c;

  @override
  Widget build(BuildContext context) {
    final e = c.engine;
    final cal = e.calib;
    final ml = e.ml;
    String f(double? v, [int d = 2]) => v == null || !v.isFinite ? '—' : v.toStringAsFixed(d);
    final rows = <(String, String)>[
      ('Phone→vehicle calibration', cal.ready ? 'ready' : 'learning (${cal.count}/${cal.minIntervals} turns)'),
      ('Yaw axis (phone frame)', '[${cal.theta.take(3).map((v) => f(v)).join(', ')}]'),
      ('Calibration residual', '${f(cal.residEma * 180 / 3.14159, 1)}°'),
      ('Gyro bias (EKF)', '${f(e.ekf.x[4] * 180 / 3.14159, 3)} °/s'),
      ('AI tracker speed', '${f(e.trackOut[0] * 3.6, 1)} km/h  (±${f(e.trackOut[1].isFinite ? 3.6 * math.exp(e.trackOut[1] / 2) : null, 1)})'),
      ('P(stationary) / P(pothole) / P(handling)', '${f(ml['p_stationary'])} / ${f(ml['p_shock'])} / ${f(ml['p_handling'])}'),
      ('GNSS fix interval (learnt)', '${f(e.deficit.fixInterval, 1)} s'),
      ('Rejected GNSS / filter resets', '${e.ekf.rejected} / ${e.ekf.resets}'),
      ('Map matches', '${e.cfg.mapMatcher?.matched ?? 0}'),
      ('Engine cost', '${f(c.stepMicros, 0)} µs per IMU sample'),
    ];
    return Padding(
      padding: const EdgeInsets.all(20),
      child: Column(mainAxisSize: MainAxisSize.min, crossAxisAlignment: CrossAxisAlignment.start, children: [
        Text('Calibration & AI status', style: Theme.of(context).textTheme.titleLarge),
        const SizedBox(height: 12),
        for (final (k, v) in rows)
          Padding(
            padding: const EdgeInsets.symmetric(vertical: 4),
            child: Row(children: [Expanded(child: Text(k)), Text(v, style: const TextStyle(fontFeatures: [FontFeature.tabularFigures()]))]),
          ),
      ]),
    );
  }
}
