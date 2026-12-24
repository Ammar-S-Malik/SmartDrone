"""Reading square, north-up, metric crops from a georeferenced satellite map.

The maps are stored in latitude/longitude, so one pixel covers less ground east-west than
north-south. Every crop is resampled so that both directions use the same metres per pixel,
which is what the (square-pixel) drone camera sees.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window

from smartdrone.data import held_out
from smartdrone.geo.frames import LocalFrame


@dataclass(frozen=True)
class Mosaic:
    """The whole map as one coarse RGB image, north up."""

    image: np.ndarray
    bounds: tuple[float, float, float, float]  # (west, south, east, north) in degrees

    def latlon(self, x, y):
        """Position of an image point. (0, 0) is the outer corner of the top-left pixel."""
        west, south, east, north = self.bounds
        height, width = self.image.shape[:2]
        return north - (north - south) * y / height, west + (east - west) * x / width


class SatelliteMap:
    """A north-up GeoTIFF in WGS84. Only the requested window is read from disk."""

    def __init__(self, path: str | Path) -> None:
        held_out.check(Path(path).parent.name)
        self._ds = rasterio.open(path)
        if self._ds.crs is None or self._ds.crs.to_epsg() != 4326:
            raise ValueError(f"expected a WGS84 latitude/longitude GeoTIFF, got {self._ds.crs}")
        if self._ds.transform.b or self._ds.transform.d:
            raise ValueError("rotated or sheared maps are not supported")

    def __enter__(self) -> "SatelliteMap":
        return self

    def __exit__(self, *exc) -> None:
        self._ds.close()

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """(west, south, east, north) edges of the map in degrees."""
        return tuple(self._ds.bounds)

    def pixel(self, lat, lon):
        """(column, row) of a position. (0, 0) is the outer corner of the top-left pixel."""
        return ~self._ds.transform @ (lon, lat)

    def crop(self, lat: float, lon: float, size_m: float, m_per_px: float) -> np.ndarray:
        """RGB crop of size_m x size_m metres centred on (lat, lon), north up.

        Ground outside the map is black.
        """
        out_px = round(size_m / m_per_px)
        local = LocalFrame(lat, lon)
        half = out_px * m_per_px / 2
        north_lat, _ = local.to_latlon(0.0, half)
        south_lat, _ = local.to_latlon(0.0, -half)
        _, west_lon = local.to_latlon(-half, 0.0)
        _, east_lon = local.to_latlon(half, 0.0)
        left, top = self.pixel(north_lat, west_lon)
        right, bottom = self.pixel(south_lat, east_lon)

        col0, row0 = int(np.floor(left)), int(np.floor(top))
        window = Window(col0, row0, int(np.ceil(right)) - col0, int(np.ceil(bottom)) - row0)
        source = np.moveaxis(
            self._ds.read([1, 2, 3], window=window, boundless=True, fill_value=0), 0, -1
        )
        # Shrink by averaging first; sampling a much finer image directly would alias.
        width, height = right - left, bottom - top
        fx = min(1.0, out_px / width)
        fy = min(1.0, out_px / height)
        source = cv2.resize(source, None, fx=fx, fy=fy, interpolation=cv2.INTER_AREA)
        fx = source.shape[1] / window.width
        fy = source.shape[0] / window.height
        # Affine map from output pixel to source pixel (the -0.5 terms put both images'
        # pixel centres in the same convention).
        sx, sy = width * fx / out_px, height * fy / out_px
        matrix = np.array(
            [
                [sx, 0.0, (left - col0) * fx + 0.5 * sx - 0.5],
                [0.0, sy, (top - row0) * fy + 0.5 * sy - 0.5],
            ]
        )
        return cv2.warpAffine(
            source, matrix, (out_px, out_px), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        )

    def mosaic(self, m_per_px: float) -> Mosaic:
        """The whole map resampled to about m_per_px in both directions.

        One scale is used for the full height of the map. Degrees of longitude shrink towards
        the pole, so this suits maps a few kilometres tall: over 7 km the error is 0.04%.
        """
        west, south, east, north = self.bounds
        mid_lat, mid_lon = (south + north) / 2, (west + east) / 2
        local = LocalFrame(mid_lat, mid_lon)
        width_m = local.to_en(mid_lat, east)[0] - local.to_en(mid_lat, west)[0]
        height_m = local.to_en(north, mid_lon)[1] - local.to_en(south, mid_lon)[1]
        shape = (3, round(height_m / m_per_px), round(width_m / m_per_px))
        image = self._ds.read([1, 2, 3], out_shape=shape, resampling=Resampling.average)
        return Mosaic(np.ascontiguousarray(np.moveaxis(image, 0, -1)), self.bounds)
