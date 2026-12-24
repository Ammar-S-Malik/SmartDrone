import numpy as np
import rasterio
from rasterio.transform import from_origin
from smartdrone.geo.frames import LocalFrame
from smartdrone.geo.maps import SatelliteMap
from smartdrone.vision.northup import north_up

LAT0, LON0 = 32.3, 119.85


def _write_map(path, markers):
    """A small black map with coloured squares at (east, north, rgb) offsets from the middle."""
    px = 3e-6  # degrees per pixel: about 0.28 m east-west but 0.33 m north-south
    size = 1200
    data = np.zeros((3, size, size), np.uint8)
    frame = LocalFrame(LAT0, LON0)
    left, top = LON0 - px * size / 2, LAT0 + px * size / 2
    for east, north, rgb in markers:
        lat, lon = frame.to_latlon(east, north)
        col, row = int((lon - left) / px), int((top - lat) / px)
        data[:, row - 6 : row + 6, col - 6 : col + 6] = np.array(rgb)[:, None, None]
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=size,
        height=size,
        count=3,
        dtype="uint8",
        crs="EPSG:4326",
        transform=from_origin(left, top, px, px),
    ) as ds:
        ds.write(data)


def _centre_of(channel):
    rows, cols = np.nonzero(channel > 128)
    return cols.mean(), rows.mean()


def test_crop_is_north_up_and_square_in_metres(tmp_path):
    path = tmp_path / "map.tif"
    _write_map(path, [(60, 0, (255, 0, 0)), (0, 60, (0, 255, 0))])
    with SatelliteMap(path) as sat:
        crop = sat.crop(LAT0, LON0, size_m=200, m_per_px=0.5)
    assert crop.shape == (400, 400, 3)
    # 60 m is 120 px: the red marker is due east of the centre, the green one due north.
    np.testing.assert_allclose(_centre_of(crop[..., 0]), (320, 200), atol=1.5)
    np.testing.assert_allclose(_centre_of(crop[..., 1]), (200, 80), atol=1.5)


def test_mosaic_pixels_know_their_position(tmp_path):
    path = tmp_path / "map.tif"
    _write_map(path, [(60, -90, (255, 0, 0))])
    with SatelliteMap(path) as sat:
        mosaic = sat.mosaic(m_per_px=1.0)
    # The map is 1200 pixels of 3e-6 degrees: about 339 m wide and 399 m tall.
    assert mosaic.image.shape == (399, 339, 3)
    x, y = _centre_of(mosaic.image[..., 0])
    east, north = LocalFrame(LAT0, LON0).to_en(*mosaic.latlon(x + 0.5, y + 0.5))
    np.testing.assert_allclose((east, north), (60, -90), atol=1.0)


def test_heading_east_turns_top_of_frame_to_the_right():
    image = np.zeros((201, 301), np.uint8)
    image[5:25, 140:161] = 255  # a mark at the top of the frame, i.e. ahead of the aircraft
    out, mask = north_up(image, heading_deg=90, image_gsd=1.0, out_gsd=1.0, out_px=401)
    x, y = _centre_of(out)
    assert x > 270 and abs(y - 200) < 2
    assert mask.max() == 255 and mask[0, 0] == 0
