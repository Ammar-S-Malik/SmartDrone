"""The live loop of scripts/run_navigation.py on an invented flight, with scripted networks."""

import invented_flight as invented
import numpy as np
import pandas as pd
import pytest
from invented_flight import FIRST_LEG, MOUNT_M
from smartdrone.fusion.calibration import first_leg
from smartdrone.geo.frames import LocalFrame
from smartdrone.integrity.monitor import MonitorSettings, State

LIMIT_M = 200.0
ORIGIN = LocalFrame(32.0, 119.0)
nav = invented.load_navigation()


def _fly(count, change=lambda front: None):
    """(path with the error and the kinds of places tried, camera mounting, front)."""
    front, frames = invented.Front(count, ORIGIN), invented.frames(count)
    change(front)
    gps = first_leg(frame.phi1_deg for frame in frames)
    path, details, mounting = nav.navigate(
        "invented",
        frames,
        front,
        ORIGIN,
        area_m2=8000.0**2,
        settings=MonitorSettings(alert_limit_m=LIMIT_M, growth="terms_root"),
        gps_en=list(invented.true_path(count)[:gps]),
    )
    path["error"], path["pl_m"] = invented.errors(path, ORIGIN), path.pl_m.fillna(np.inf)
    kinds = details[["fix_from", "near", "distant", "wide"]]
    return path.join(kinds), mounting, front


def test_gps_on_the_first_leg_only_measures_the_camera_mounting():
    path, mounting, front = _fly(30)
    assert mounting.fixes == FIRST_LEG  # and not one frame after GPS was lost
    assert (mounting.ahead_m, mounting.right_m) == pytest.approx((MOUNT_M, 0), abs=0.01)
    # With GPS the position still comes from the map, camera offset included. Then it goes.
    assert path.error[:FIRST_LEG].between(12, 16).all()
    assert path.error[FIRST_LEG + 1 :].max() < 5
    assert path.state[FIRST_LEG:].eq(State.NOMINAL).all()
    # Near the estimate only, with a look elsewhere on every fifth frame.
    assert front.retrieved == [0, 1, 2, 7, 12, 17, 22, 27]


def test_a_lost_aircraft_searches_the_whole_map_and_comes_back():
    def blind_for_a_while(front):  # no motion and no match, as over open water
        front.blind, front.found_at[20:27] = set(range(20, 27)), np.nan

    path, _, _ = _fly(50, blind_for_a_while)
    # At a known steady speed the doubt grows frame by frame, not all at once.
    assert path.state[20] == State.NOMINAL and path.state[26] == State.LOST
    lost = path.index[path.state == State.LOST]
    after = path.loc[lost + 1]  # the state decides where the next frame is searched for
    assert (after.wide > 0).all() and (after.near == 0).all()
    assert path.fix_from[27] == "wide" and path.state.iloc[-1] == State.NOMINAL


@pytest.mark.parametrize("off_m", [250.0, 600.0])
def test_twenty_agreeing_wrong_fixes_raise_the_alarm(off_m):
    def alias(front):
        front.found_at[20:40] += [0, off_m]

    path, _, _ = _fly(40, alias)
    assert path.state[FIRST_LEG:20].eq(State.NOMINAL).all()  # the alarm is not always on
    fooled = path[path.error > LIMIT_M]
    assert len(fooled) >= 15  # the filter does believe them
    assert fooled.state.eq(State.LOST).all() and (fooled.pl_m > fooled.error).all()


def _blackout(front):
    front.found_at[20:35], front.blind = np.nan, {27}


def test_the_level_never_shrinks_without_fixes():
    path, _, _ = _fly(36, _blackout)
    assert path.fix_from[20:35].eq("").all() and path.fix_from[35] != ""
    assert (np.diff(path.pl_m[19:35]) >= 0).all()
    # The frame whose odometry failed too costs far more than the ones before it.
    assert path.pl_m[27] - path.pl_m[26] > 5 * (path.pl_m[26] - path.pl_m[25])


def test_the_same_flight_gives_the_same_path():
    first, _, _ = _fly(24, _blackout)
    np.random.seed(1)  # the loop has its own generator, so this must change nothing
    pd.testing.assert_frame_equal(first, _fly(24, _blackout)[0], check_exact=True)
