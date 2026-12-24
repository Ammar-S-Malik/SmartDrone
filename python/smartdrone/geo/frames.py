"""Conversion between latitude/longitude and local east-north metres.

All navigation maths is done in metres on a flat plane that touches the Earth at a chosen
origin. A degree of longitude is shorter than a degree of latitude everywhere except the
equator, so distances must never be computed directly on raw degrees.

The projection is "azimuthal equidistant": distance and bearing from the origin are exact,
and over the few kilometres of one flight the distortion elsewhere is negligible.
"""

from pyproj import CRS, Transformer


class LocalFrame:
    """East-north metres around an origin given in WGS84 degrees."""

    def __init__(self, lat0: float, lon0: float) -> None:
        local = CRS.from_proj4(f"+proj=aeqd +lat_0={lat0} +lon_0={lon0} +datum=WGS84 +units=m")
        # always_xy fixes the axis order to (lon, lat) and (east, north).
        self._forward = Transformer.from_crs("EPSG:4326", local, always_xy=True)
        self._inverse = Transformer.from_crs(local, "EPSG:4326", always_xy=True)

    def to_en(self, lat, lon):
        """Return (east, north) in metres. Accepts scalars or arrays."""
        return self._forward.transform(lon, lat)

    def to_latlon(self, east, north):
        """Return (lat, lon) in degrees. Accepts scalars or arrays."""
        lon, lat = self._inverse.transform(east, north)
        return lat, lon
