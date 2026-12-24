import tomllib
from pathlib import Path

import pytest
from smartdrone.data import aerialvl, vpair
from smartdrone.data.uav_visloc import load_truth

CONFIG = Path(__file__).parents[1] / "configs" / "external_test.toml"
POSES = """name,stamp,lat,lon,alt,roll,pitch,yaw
queries/00001.png,1000000000,50.71,7.05,420,0.0,0.01,1.5707963
queries/00002.png,3000000000,50.72,7.04,421,0.1,0.02,-1.5707963
"""
HEADINGS = {"filename": "name", "time": "stamp"}
HEADINGS |= {name: name for name in ("lat", "lon", "roll", "pitch", "yaw")}


def test_aerialvl_hides_the_position_in_file_names(tmp_path):
    raw = tmp_path / "2023-03-16-18-04-01"
    raw.mkdir()
    # Milliseconds, written out of order. The second image was taken 2.5 s after the first.
    for name in ("@1678989843500@120.46@36.59@.png", "@1678989841000@120.45@36.58@.png"):
        (raw / name).write_text(name)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="height"):
        aerialvl.prepare(raw, out)
    aerialvl.prepare(raw, out, height_m=250, camera_is_level=True)

    text = (out / "frames.csv").read_text()
    for position in ("lat", "lon", "36.5", "120.4", "@"):
        assert position not in text
    assert load_truth(out)["lat"].tolist() == [36.58, 36.59]
    (out / "truth.csv").unlink()
    frames = aerialvl.load(out)
    assert [frame.t for frame in frames] == [0.0, 2.5]
    assert [frame.image_path.name for frame in frames] == ["000000.png", "000001.png"]
    assert "36.58" in frames[0].image_path.read_text()  # still the right picture


def test_vpair_loads_only_once_its_facts_are_given(tmp_path):
    (tmp_path / "poses_query.txt").write_text(POSES)
    out = tmp_path / "out"
    unfilled = tomllib.loads(CONFIG.read_text())["vpair"]["confirmed"]
    with pytest.raises(ValueError, match="columns.*angle_unit.*height_agl_m"):
        vpair.prepare(tmp_path, out, vpair.Confirmed(**unfilled))

    facts = vpair.Confirmed(HEADINGS, 1e9, "rad", 0.0)
    vpair.prepare(tmp_path, out, facts, height_agl_m=[350, 351])
    text = (out / "frames.csv").read_text()
    assert "lat" not in text and "50.7" not in text and "420" not in text
    assert load_truth(out)["lon"].tolist() == [7.05, 7.04]
    (out / "truth.csv").unlink()
    first, second = vpair.load(out, tmp_path)
    assert second.t == 2.0 and second.height_m == 351
    assert first.phi1_deg == pytest.approx(90) and second.phi1_deg == pytest.approx(270)
    assert second.omega_deg == pytest.approx(5.73, abs=0.01)

    swapped = vpair.Confirmed(HEADINGS | {"lat": "lon", "lon": "lat"}, 1e9, "rad", 0.0)
    with pytest.raises(ValueError, match="near Bonn"):
        vpair.prepare(tmp_path, out, swapped, height_agl_m=350)
