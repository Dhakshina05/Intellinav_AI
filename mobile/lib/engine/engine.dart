// Streaming Intelligent Dead Reckoning engine for the phone.
// Mirrors idr_engine/engine.py (IDREngine) step for step; parity is checked by
// golden-vector tests (test/engine_parity_test.dart).
import 'dart:math' as math;
import 'calibrator.dart';
import 'deficit.dart';
import 'ekf.dart';
import 'features.dart';
import 'geo.dart';
import 'map_matcher.dart';
import 'nets.dart';

const int window = 100;

class EngineConfig {
  double featureDt = 0.1;
  int inferEvery = 5;
  double speedVarScale = 1.0, speedStdFloor = 0.3, stationaryThreshold = 0.9, shockThreshold = 0.5;
  bool useMlSpeed = true, useZupt = true, useNhc = false, useMlVariance = true, useTracker = true;
  double trackerVarScale = 1.0;
  OnlineMapMatcher? mapMatcher;
  EkfParams ekf = EkfParams();
  DeficitParams deficit = DeficitParams();
}

class EngineState {
  EngineState(this.m);
  final Map<String, dynamic> m;
  double get lat => m['display_lat'] ?? double.nan;
  double get lon => m['display_lon'] ?? double.nan;
  double get speed => m['speed'];
  double get courseDeg => m['course_deg'];
  double get posStd => m['pos_std'];
  String get mode => m['mode'];
  bool get calibrated => m['calibrated'];
}

class IdrEngine {
  IdrEngine({this.model, this.tracker, EngineConfig? config}) : cfg = config ?? EngineConfig() {
    ekf = Ekf(cfg.ekf);
    deficit = GnssDeficitHandler(cfg.deficit);
    features = FeatureStream(cfg.featureDt);
  }
  final EngineConfig cfg;
  IdrNet? model;
  SpeedTracker? tracker;
  late Ekf ekf;
  late GnssDeficitHandler deficit;
  final GnssAidedCalibrator calib = GnssAidedCalibrator();
  late FeatureStream features;
  final List<List<double>> buf = [];
  List<double>? origin;
  double? t;
  int nFeat = 0;
  Map<String, double> ml = {'speed': double.nan, 'std': double.nan, 'p_stationary': 0, 'p_shock': 0, 'p_handling': 0};
  List<double> trackOut = [double.nan, double.nan];
  List<double>? _accLp;
  List<double> _displayOff = [0, 0];
  double lastOmega = 0;
  final List<double> _accSum = [0, 0, 0], _gyrSum = [0, 0, 0];
  int _nSum = 0;
  double? _nextTick;

  static double _f(double v) => v.isFinite ? v : 0.0;
  static double _sig(double z) => 1 / (1 + math.exp(-z));

  void pushImu(double tNow, List<double> accIn, List<double> gyroIn) {
    final acc = accIn.map(_f).toList(), gyro = gyroIn.map(_f).toList();
    final dt = t == null ? 0.0 : math.max(0.0, tNow - t!);
    t = tNow;
    calib.pushImu(gyro, dt);
    var omega = calib.yawRate(gyro);
    final calibrated = omega.isFinite;
    if (!calibrated) omega = 0.0;
    lastOmega = omega;
    if (ekf.initialised) {
      final trusted = calib.ready;
      if (!trusted) ekf.freezeGyroBias();
      ekf.predict(omega, 0.0, dt, qScale: 1.0, headingQScale: trusted ? 1.0 : (calibrated ? 9.0 : 100.0));
    }
    for (var i = 0; i < 3; i++) {
      _accSum[i] = _nSum == 0 ? acc[i] : _accSum[i] + acc[i];
      _gyrSum[i] = _nSum == 0 ? gyro[i] : _gyrSum[i] + gyro[i];
    }
    _nSum++;
    if (_nextTick != null && tNow < _nextTick! - 0.5 * cfg.featureDt) {
      if (ekf.initialised) _displayOff = deficit.displayOffset(dt);
      return;
    }
    final accT = _accSum.map((v) => v / _nSum).toList(), gyrT = _gyrSum.map((v) => v / _nSum).toList();
    _nSum = 0;
    final nt = (_nextTick ?? tNow) + cfg.featureDt;
    _nextTick = nt > tNow ? nt : tNow + cfg.featureDt;
    _tick(tNow, accT, gyrT, omega, calibrated, dt);
  }

  void _tick(double tNow, List<double> acc, List<double> gyro, double omega, bool calibrated, double dt) {
    buf.add(features.push(acc, gyro));
    if (buf.length > window) buf.removeAt(0);
    nFeat++;
    if (model != null && buf.length == window && nFeat % cfg.inferEvery == 0) {
      final y = model!.call(buf);
      ml = {
        'speed': y[0],
        'std': math.sqrt(math.exp(y[1]) * cfg.speedVarScale),
        'p_stationary': _sig(y[2]),
        'p_shock': _sig(y[3]),
        'p_handling': _sig(y[4]),
      };
    }
    _accLp ??= List.of(acc);
    final accHp = List<double>.filled(3, 0);
    for (var i = 0; i < 3; i++) {
      _accLp![i] += 0.06 * (acc[i] - _accLp![i]);
      accHp[i] = acc[i] - _accLp![i];
    }
    if (!ekf.initialised) return;
    final mode = deficit.step(tNow);

    final trackerStep = tracker != null && cfg.useTracker && buf.length >= block && nFeat % block == 0;
    if (trackerStep) trackOut = tracker!.step(blockFromWindow(buf));

    final stationary = ml['p_stationary']! > cfg.stationaryThreshold &&
        (!trackOut[0].isFinite || trackOut[0] < 1.0) &&
        ekf.x[iV] < 2.0;
    if (cfg.useZupt && stationary && model != null) {
      ekf.updateZupt();
      if (calibrated && (omega - ekf.x[iBg]).abs() < 0.05) ekf.updateZaru(omega);
    } else if (trackerStep && trackOut[0].isFinite && deficit.lastGoodFixT != null &&
        tNow - deficit.lastGoodFixT! > 1.5) {
      final std = math.sqrt(math.exp(trackOut[1]) * cfg.trackerVarScale);
      ekf.updateSpeed(trackOut[0], math.max(cfg.speedStdFloor, std));
    } else if (cfg.useMlSpeed && !(tracker != null && cfg.useTracker) && ml['speed']!.isFinite &&
        nFeat % cfg.inferEvery == 0) {
      if (ml['p_shock']! < cfg.shockThreshold) {
        final std = cfg.useMlVariance ? ml['std']! : 1.5;
        ekf.updateSpeed(ml['speed']!, math.max(cfg.speedStdFloor, std));
      }
    }
    if (cfg.useNhc && calibrated) {
      if (mode == NavMode.gnssAided) calib.pushLateral(accHp, ekf.x[iV], omega);
      final aLat = calib.lateralAcc(accHp);
      if (aLat.isFinite && nFeat % 2 == 0) ekf.updateNhc(aLat, omega);
    }
    final mm = cfg.mapMatcher;
    if (mm != null) {
      if (mode == NavMode.gnssAided) {
        mm.reset();
      } else {
        mm.constrain(ekf, tNow);
      }
    }
    _displayOff = deficit.displayOffset(dt);
  }

  bool pushGnss(double tNow, double lat, double lon,
      {double? speed, double? courseDeg, double? accuracyM, double? satellites}) {
    if (!lat.isFinite || !lon.isFinite) return false;
    if (origin == null) {
      origin = [lat, lon];
      final mm = cfg.mapMatcher;
      if (mm != null && (mm.graph.origin[0] != lat || mm.graph.origin[1] != lon)) mm.graph = mm.graph.reorigin(origin!);
    }
    final en = latLonToEnu(lat, lon, origin![0], origin![1]);
    final course = (courseDeg != null && courseDeg.isFinite) ? compassDegToEnuRad(courseDeg) : double.nan;
    final spd = (speed != null && speed.isFinite) ? speed : double.nan;
    final quality = deficit.fixQualityOk(accuracyM, satellites);
    if (!ekf.initialised) {
      if (quality) {
        ekf.initialise(en[0], en[1], course.isFinite ? course : 0.0, spd.isFinite ? spd : 0.0,
            posStd: math.max(3.0, accuracyM ?? 5.0));
        deficit.onFix(tNow, true);
        calib.pushFix(tNow, course, spd);
        if (tracker != null && spd.isFinite) tracker!.reset(spd);
      }
      return quality;
    }
    final prevMode = deficit.mode;
    final before = [ekf.x[0], ekf.x[1]];
    final accStd = (accuracyM != null && accuracyM.isFinite) ? accuracyM : 8.0;
    final gate = prevMode == NavMode.gnssAided && calib.ready;
    final accepted = quality && ekf.updatePosition(en[0], en[1], accStd, gate: gate);
    if (quality) calib.pushFix(tNow, course, spd);
    if (accepted) {
      if (tracker != null && spd.isFinite) tracker!.reset(spd);
      if (spd.isFinite) {
        ekf.updateSpeed(spd, cfg.ekf.gnssSpeedStd, gate: prevMode == NavMode.gnssAided, key: 'gnss_speed');
      }
      if (course.isFinite && spd.isFinite) ekf.updateGnssCourse(course, spd);
    }
    deficit.onFix(tNow, accepted);
    final je = ekf.x[0] - before[0], jn = ekf.x[1] - before[1];
    if (accepted && (prevMode != NavMode.gnssAided || math.sqrt(je * je + jn * jn) > 5.0)) deficit.startBlend(je, jn);
    return accepted;
  }

  EngineState state() {
    final m = <String, dynamic>{
      'east': ekf.x[iE], 'north': ekf.x[iN], 'heading': ekf.x[iPsi], 'speed': ekf.x[iV],
      'gyro_bias': ekf.x[iBg], 'pos_std': ekf.posStd, 'mode': deficit.mode.label, 'calibrated': calib.ready,
      'course_deg': enuRadToCompassDeg(ekf.x[iPsi]), 'ml': Map.of(ml),
    };
    if (origin != null) {
      final ll = enuToLatLon(ekf.x[iE], ekf.x[iN], origin![0], origin![1]);
      final dl = enuToLatLon(ekf.x[iE] + _displayOff[0], ekf.x[iN] + _displayOff[1], origin![0], origin![1]);
      m.addAll({'lat': ll[0], 'lon': ll[1], 'display_lat': dl[0], 'display_lon': dl[1]});
    }
    return EngineState(m);
  }
}
