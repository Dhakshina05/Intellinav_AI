// GNSS deficit state machine. Mirrors idr_engine/fusion/deficit.py.
import 'dart:math' as math;

enum NavMode { gnssAided, deadReckoning, recovery }

extension NavModeName on NavMode {
  String get label => const ['GNSS_AIDED', 'DEAD_RECKONING', 'RECOVERY'][index];
}

class DeficitParams {
  double expectedFixInterval = 1.0, staleFactor = 1.5, maxAccuracyM = 25.0;
  int minSatellites = 4, goodFixesToRecover = 2;
  double blendSec = 1.0;
}

class GnssDeficitHandler {
  GnssDeficitHandler([DeficitParams? p]) : params = p ?? DeficitParams();
  final DeficitParams params;
  NavMode mode = NavMode.gnssAided;
  double? lastGoodFixT, fixInterval;
  int goodStreak = 0, transitions = 0;
  double blendLeft = 0, blendE = 0, blendN = 0;

  GnssDeficitHandler clone() => GnssDeficitHandler(params)
    ..mode = mode
    ..lastGoodFixT = lastGoodFixT
    ..fixInterval = fixInterval
    ..goodStreak = goodStreak
    ..transitions = transitions
    ..blendLeft = blendLeft
    ..blendE = blendE
    ..blendN = blendN;

  bool fixQualityOk(double? acc, double? sats) {
    if (acc != null && !acc.isNaN && acc > params.maxAccuracyM) return false;
    if (sats != null && !sats.isNaN && sats < params.minSatellites) return false;
    return true;
  }

  void onFix(double t, bool accepted) {
    if (accepted) {
      if (lastGoodFixT != null) {
        final gap = t - lastGoodFixT!;
        if (gap > 0.05 && gap < 30.0) fixInterval = fixInterval == null ? gap : 0.9 * fixInterval! + 0.1 * gap;
      }
      lastGoodFixT = t;
      goodStreak++;
    } else {
      goodStreak = 0;
    }
  }

  NavMode step(double t) {
    final interval = math.max(params.expectedFixInterval, fixInterval ?? 0.0);
    final stale = lastGoodFixT == null || (t - lastGoodFixT!) > params.staleFactor * interval;
    final prev = mode;
    if (mode == NavMode.gnssAided && stale) {
      mode = NavMode.deadReckoning;
      goodStreak = 0;
    } else if (mode == NavMode.deadReckoning && !stale && goodStreak >= params.goodFixesToRecover) {
      mode = NavMode.recovery;
      blendLeft = params.blendSec;
    } else if (mode == NavMode.recovery) {
      if (stale) {
        mode = NavMode.deadReckoning;
      } else if (blendLeft <= 0) {
        mode = NavMode.gnssAided;
      }
    }
    if (mode != prev) transitions++;
    return mode;
  }

  void startBlend(double je, double jn) {
    blendE += -je;
    blendN += -jn;
    blendLeft = params.blendSec;
  }

  List<double> displayOffset(double dt) {
    if (blendLeft <= 0) {
      blendE = blendN = 0;
      return [0, 0];
    }
    final frac = math.min(1.0, dt / blendLeft);
    blendE *= (1 - frac);
    blendN *= (1 - frac);
    blendLeft -= dt;
    return [blendE, blendN];
  }
}
