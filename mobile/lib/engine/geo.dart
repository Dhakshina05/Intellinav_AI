// Local tangent-plane helpers. Mirrors idr_engine/geo.py.
import 'dart:math' as math;

const double earthRadiusM = 6371000.0;

double rad(double d) => d * math.pi / 180.0;
double deg(double r) => r * 180.0 / math.pi;

/// Python-style modulo (result has the sign of the divisor).
double pmod(double a, double b) => a - b * (a / b).floorToDouble();

double wrapPi(double a) => pmod(a + math.pi, 2 * math.pi) - math.pi;

List<double> latLonToEnu(double lat, double lon, double lat0, double lon0) => [
      rad(lon - lon0) * earthRadiusM * math.cos(rad(lat0)),
      rad(lat - lat0) * earthRadiusM,
    ];

List<double> enuToLatLon(double e, double n, double lat0, double lon0) => [
      lat0 + deg(n / earthRadiusM),
      lon0 + deg(e / (earthRadiusM * math.max(1e-9, math.cos(rad(lat0))))),
    ];

double compassDegToEnuRad(double c) => wrapPi(rad(90.0 - c));
double enuRadToCompassDeg(double h) => pmod(90.0 - deg(h), 360.0);
