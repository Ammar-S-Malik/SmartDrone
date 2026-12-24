import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from smartdrone.integrity.calibration import gain_interval
from smartdrone.integrity.false_fix import FalseFixModel, train

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from train_false_fix import picks  # noqa: E402


def _made_up(count=40_000):
    """Fixes whose log odds of being false are 0.5 - 1.2 a + 0.3 b, or +0.8 where b is missing."""
    rng = np.random.default_rng(0)
    a, b = rng.normal(3, 1.5, count), rng.normal(-10, 4, count)
    lost = rng.random(count) < 0.2
    log_odds = 0.5 - 1.2 * a + np.where(lost, 0.8, 0.3 * b)
    is_false = rng.random(count) < 1 / (1 + np.exp(-log_odds))
    return {"a": a, "b": np.where(lost, np.nan, b)}, is_false


def test_recovers_known_coefficients():
    features, is_false = _made_up()
    model = train(features, is_false)
    np.testing.assert_allclose(model.weights / model.scales, [-1.2, 0.3], atol=0.06)
    # Written out by hand from the formula above, once with b and once without it.
    expected = 1 / (1 + np.exp([-(0.5 - 1.2 - 0.3), -(0.5 - 1.2 + 0.8)]))
    found = model.probability({"a": np.array([1.0, 1.0]), "b": np.array([-1.0, np.nan])})
    np.testing.assert_allclose(found, expected, atol=0.06)


def test_survives_a_save_and_load(tmp_path):
    features, is_false = _made_up(2000)
    model = train(features, is_false, trained_on="made up").with_base_rate(0.05)
    model.save(tmp_path / "model.json")
    loaded = FalseFixModel.load(tmp_path / "model.json")
    np.testing.assert_array_equal(loaded.probability(features), model.probability(features))
    assert (loaded.trained_on, loaded.base_rate) == ("made up", 0.05)
    # a was never missing in training, so the model refuses to guess what that means.
    with pytest.raises(ValueError, match="'a' is missing"):
        loaded.probability({"b": 1.0})


def test_every_fit_is_picked_once_with_the_rivals_left_on_the_list():
    here = {"image_lat": 30.0, "image_lon": 116.0}
    beside = {"image_lat": 30.0003, "image_lon": 116.0}  # 33 m away: the same place
    far = {"image_lat": 30.02, "image_lon": 116.0}
    tried = pd.DataFrame(
        [
            {"rank": 1, "accepted": False, "inliers": 12, "scale": 1.4, **far},
            {"rank": 2, "accepted": True, "inliers": 80, "scale": 1.0, **here},
            {"rank": 3, "accepted": True, "inliers": 50, "scale": 1.0, **beside},
            {"rank": 4, "accepted": False, "inliers": 0, "scale": np.nan},  # matched nothing
        ]
    ).assign(frame=0)
    found = picks(tried)
    assert list(found["rank"]) == [2, 3, 1]
    assert list(found.order) == [1, 2, 3]
    # The fit beside the winner supports it, so its rival is the far one. That one only has a
    # place with no fit left to compete with.
    assert list(found.rival_inliers) == [12, 12, 0]


def test_a_better_model_is_told_from_an_equal_one():
    legs = np.repeat(np.arange(8), 50)
    happened = np.tile([True] + [False] * 9, 40)
    guess = np.full(len(legs), 0.1)
    assert gain_interval(guess, guess, happened, legs) == (0, 0)
    low, high = gain_interval(np.where(happened, 0.9, 0.02), guess, happened, legs)
    # Worked out by hand: every leg has one false fix in ten.
    expected = -0.1 * np.log(0.1 / 0.9) - 0.9 * np.log(0.9 / 0.98)
    np.testing.assert_allclose([low, high], expected)
