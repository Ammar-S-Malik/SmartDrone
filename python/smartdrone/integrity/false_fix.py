"""The probability that a map fix is false, from how its match looks.

Logistic regression: each feature adds or removes a fixed amount of evidence, and the total is
turned into a probability,

    log(p / (1 - p)) = intercept + sum of weight * (feature - mean) / scale

It is used before anything more powerful because every weight can be read and questioned, it
needs few examples, and it can be ported to another language in a few lines.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

# Never certain. A probability of exactly 0 would let one fix overrule everything else. And a
# few hundred right fixes in a row, neighbours sharing the same ground, cannot show that fewer
# than about one in a hundred is false. The particle filter keeps to the same limits.
LIMITS = (0.01, 0.99)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(x, -700, 700)))


def _log_odds(p: float) -> float:
    return float(np.log(p / (1 - p)))


@dataclass(frozen=True)
class FalseFixModel:
    names: tuple[str, ...]
    means: np.ndarray
    scales: np.ndarray
    weights: np.ndarray  # per standard deviation, so their sizes can be compared
    missing_weights: np.ndarray  # evidence from a feature being missing; nan if never seen
    intercept: float
    base_rate: float  # share of false fixes the probabilities assume
    trained_on: str = ""

    def probability(self, features: Mapping[str, np.ndarray]) -> np.ndarray:
        """Chance that each fix is false. features maps names to scalars or equal arrays.

        A missing feature (nan, or not given) adds the evidence that its absence carried in
        training. If it was never missing in training, that is unknown and an error is raised:
        a silent guess here would become false confidence in the filter.
        """
        shape = np.broadcast_shapes(*(np.shape(features.get(n, np.nan)) for n in self.names))
        total = np.full(shape, self.intercept)
        for i, name in enumerate(self.names):
            value = np.broadcast_to(np.asarray(features.get(name, np.nan), float), shape)
            missing = ~np.isfinite(value)
            if missing.any() and np.isnan(self.missing_weights[i]):
                raise ValueError(f"feature {name!r} is missing, which training never saw")
            known = self.weights[i] * (value - self.means[i]) / self.scales[i]
            total = total + np.where(missing, self.missing_weights[i], known)
        return np.clip(_sigmoid(total), *LIMITS)

    def with_base_rate(self, base_rate: float) -> "FalseFixModel":
        """The same model for a stream of fixes with another share of false ones.

        Training sets are given many false fixes on purpose. By Bayes' rule the features keep
        their evidence and only the starting odds change, so only the intercept moves. This
        assumes that false fixes look the same in both places.
        """
        shift = _log_odds(base_rate) - _log_odds(self.base_rate)
        return replace(self, intercept=self.intercept + shift, base_rate=base_rate)

    def save(self, path: str | Path) -> None:
        """Plain JSON, so that other languages can read it."""
        rows = zip(
            self.names, self.means, self.scales, self.weights, self.missing_weights, strict=True
        )
        content = {
            "kind": "false_fix_logistic",
            "trained_on": self.trained_on,
            "base_rate": self.base_rate,
            "limits": LIMITS,
            "intercept": self.intercept,
            "features": [
                {
                    "name": name,
                    "mean": float(mean),
                    "scale": float(scale),
                    "weight": float(weight),
                    "missing_weight": None if np.isnan(missing) else float(missing),
                }
                for name, mean, scale, weight, missing in rows
            ],
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(content, indent=2, allow_nan=False)
        Path(path).write_text(text + "\n", encoding="utf-8", newline="\n")

    @classmethod
    def load(cls, path: str | Path) -> "FalseFixModel":
        content = json.loads(Path(path).read_text(encoding="utf-8"))
        if content.get("kind") != "false_fix_logistic" or tuple(content["limits"]) != LIMITS:
            raise ValueError(f"{path} is not a false-fix model this code can use")
        rows = content["features"]
        missing = [row["missing_weight"] for row in rows]
        return cls(
            names=tuple(row["name"] for row in rows),
            means=np.array([row["mean"] for row in rows]),
            scales=np.array([row["scale"] for row in rows]),
            weights=np.array([row["weight"] for row in rows]),
            missing_weights=np.array([np.nan if m is None else m for m in missing]),
            intercept=content["intercept"],
            base_rate=content["base_rate"],
            trained_on=content["trained_on"],
        )


def _fit_logistic(x: np.ndarray, y: np.ndarray, ridge: float) -> np.ndarray:
    """Weights minimising the log loss plus ridge / 2 * weight^2, by Newton's method.

    The last column of x is the intercept and is not penalised. Without the penalty, classes
    that separate perfectly would push the weights, and the confidence, to infinity.
    """
    penalty = np.full(x.shape[1], ridge)
    penalty[-1] = 0

    def loss(w):
        z = x @ w
        return np.logaddexp(0, z).sum() - y @ z + penalty @ w**2 / 2

    w = np.zeros(x.shape[1])
    w[-1] = _log_odds(y.mean())
    for _ in range(100):
        p = _sigmoid(x @ w)
        gradient = x.T @ (p - y) + penalty * w
        curvature = (x.T * (p * (1 - p))) @ x + np.diag(penalty + 1e-9)
        step = np.linalg.solve(curvature, gradient)
        size = 1.0
        while loss(w - size * step) > loss(w) and size > 1e-6:
            size /= 2  # a full step can overshoot when the classes nearly separate
        w = w - size * step
        if np.abs(size * step).max() < 1e-8:
            break
    return w


def train(
    features: Mapping[str, np.ndarray],
    is_false: np.ndarray,
    ridge: float = 1.0,
    trained_on: str = "",
) -> FalseFixModel:
    """Fit a model. features maps each name to one value per fix; nan where not measured."""
    names = tuple(features)
    y = np.asarray(is_false, float)
    if not 0 < y.mean() < 1:
        raise ValueError("training needs both true and false fixes")
    columns, means, scales, gaps = [], [], [], []
    for name in names:
        value = np.asarray(features[name], float)
        known = np.isfinite(value)
        if not known.any():
            raise ValueError(f"feature {name!r} was never measured; leave it out")
        mean, scale = value[known].mean(), value[known].std()
        scale = scale if scale > 1e-12 else 1.0
        # Missing values sit at the mean, where they say nothing. What their absence says is
        # learned separately, by a column that is 1 where the value is missing.
        columns.append(np.where(known, (value - mean) / scale, 0.0))
        means.append(mean)
        scales.append(scale)
        gaps.append(~known)
    seen = [i for i, gap in enumerate(gaps) if gap.any()]
    x = np.column_stack([*columns, *(gaps[i].astype(float) for i in seen), np.ones(len(y))])
    w = _fit_logistic(x, y, ridge)
    missing_weights = np.full(len(names), np.nan)
    missing_weights[seen] = w[len(names) : -1]
    return FalseFixModel(
        names=names,
        means=np.array(means),
        scales=np.array(scales),
        weights=w[: len(names)],
        missing_weights=missing_weights,
        intercept=float(w[-1]),
        base_rate=float(y.mean()),
        trained_on=trained_on,
    )
