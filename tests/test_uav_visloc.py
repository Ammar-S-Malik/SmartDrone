from dataclasses import fields

from smartdrone.data.uav_visloc import Frame, load_frames, load_truth, prepare

CSV = """num,filename,date,lat,lon,height,Omega,Kappa,Phi1,Phi2
1,03_0001.JPG,2018-10-23T08:32:25,32.3,119.89,466.5,0.7,-0.7,-39.2,-52.5
2,03_0002.JPG,2018-10-23T08:32:32,32.4,119.88,466.4,0.8,-0.2,-39.0,-52.3
"""


def _prepared(tmp_path):
    (tmp_path / "03.csv").write_text(CSV)
    prepare(tmp_path / "03.csv", tmp_path / "out")
    return tmp_path / "out"


def test_frames_load_without_the_truth_file(tmp_path):
    out = _prepared(tmp_path)
    (out / "truth.csv").unlink()
    frames = load_frames(out, tmp_path / "drone")
    assert [f.t for f in frames] == [0.0, 7.0]
    assert frames[1].image_path.name == "03_0002.JPG"


def test_sensor_data_holds_no_position(tmp_path):
    out = _prepared(tmp_path)
    header = (out / "frames.csv").read_text().splitlines()[0].split(",")
    assert not {"lat", "lon"} & set(header)
    assert not {"lat", "lon"} & {f.name for f in fields(Frame)}
    assert list(load_truth(out)["lat"]) == [32.3, 32.4]
