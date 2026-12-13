// Replay trips (IO-VNBD, standardised by scripts/export_mobile_assets.py).
import 'dart:convert';
import 'dart:io' show gzip;

class TripRow {
  TripRow(this.v);
  final List<double> v;
  double get t => v[0];
  List<double> get acc => [v[1], v[2], v[3]];
  List<double> get gyro => [v[4], v[5], v[6]];
  bool get newFix => v[7] == 1;
  double get lat => v[8];
  double get lon => v[9];
  double get speed => v[10];
  double get course => v[11];
  double get accuracy => v[12];
  double get sats => v[13];
  double get gtLat => v[14];
  double get gtLon => v[15];
  double get gtSpeed => v[16];
}

List<TripRow> parseTripCsvGz(List<int> bytes) {
  final lines = const LineSplitter().convert(utf8.decode(gzip.decode(bytes)));
  return lines.skip(1).where((l) => l.isNotEmpty).map((l) => TripRow(l.split(',').map((s) => s.isEmpty ? double.nan : double.parse(s)).toList())).toList();
}
