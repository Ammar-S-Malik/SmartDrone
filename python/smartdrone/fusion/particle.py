"""A particle filter that can hold several places in mind and expects some fixes to be false.

Each particle is one guess of (east, north, heading bias, scale error), with a weight. Biases
belong in the state because they repeat: a compass 3 degrees off bends every step the same way,
and a filter that knows this can learn the bias from fixes and keep correcting for it.

With offset_sigma_m set, each particle also carries a guess of the error that neighbouring fixes
share (see settings.py). Particles then agree on position plus offset, and stay spread out over
which part of it is which, because fixes alone cannot tell the two apart.

Heading bias is positive clockwise: true heading = recorded heading + bias. A fix's
rotation_deg is the clockwise turn the matcher still needed after the frame had been turned by
the recorded heading, so it measures the bias directly, with the same sign and no ground truth.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from smartdrone.data.records import MotionReader, Record, first_fix, matrix, usable_fix
from smartdrone.fusion.settings import MotionSettings

E_LIMITS = (0.01, 0.99)  # never certain, so no single fix can rule everything else in or out


@dataclass(frozen=True)
class ParticleSettings(MotionSettings):
    count: int = 4000
    rotation_limit_deg: float = 20.0  # verify.py accepts no fit turned further than this
    # Chance per fix that the filter has been wrong all along and is really somewhere else.
    lost: float = 1e-4
    inject_share: float = 0.03  # share of particles used to represent that chance


def default_false_probability(record: Record) -> float:
    """A constant 5%, until a model is trained on fix quality in Phase 3.

    It is a placeholder, not a measurement: high enough that one fix cannot overrule a
    confident filter, low enough that agreeing fixes still count.
    """
    return 0.05


def normal(x, mean, sigma):
    return np.exp(-0.5 * ((x - mean) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cumulative, cumulative[-1] / 2)])


class ParticleFilter:
    """Call step() once per frame, in order.

    area_m2 is the area that was searched for fixes; a false one could be anywhere in it.
    """

    def __init__(
        self,
        area_m2: float,
        false_probability: Callable[[Record], float] = default_false_probability,
        seed: int = 0,
        settings: ParticleSettings = ParticleSettings(),
    ) -> None:
        self._area_m2, self._false_probability = area_m2, false_probability
        self._settings, self._rng = settings, np.random.default_rng(seed)
        self._motion = MotionReader(settings.missing_sigma_mps)
        self._state: tuple[np.ndarray, ...] | None = None  # x, bias, scale, weights, offset
        self._distances, self._held = np.array([np.inf]), np.array([1.0])  # see radius()

    def radius(self, share: float) -> float:
        """The radius around the last position that holds this share of the weight."""
        reached = np.searchsorted(self._held, share)
        return float(self._distances[min(reached, len(self._distances) - 1)])

    def _new_offsets(self, count: int) -> np.ndarray:
        sigma = self._settings.offset_sigma_m
        # No random numbers are drawn while this is off, so results stay as they were.
        return self._rng.normal(0, sigma, (count, 2)) if sigma else np.zeros((count, 2))

    def step(self, record: Record) -> tuple[np.ndarray, float]:
        """(position, radius holding 99% of the weight). nan and inf before the first fix."""
        s, rng = self._settings, self._rng
        heading_sigma = np.radians(s.heading_sigma_deg)
        rotation_sigma = np.radians(s.rotation_sigma_deg)
        step, cov, turning = self._motion.step(record)

        fix = usable_fix(record)
        if self._state is None:
            if fix is None:
                return np.full(2, np.nan), np.inf
            x = rng.multivariate_normal([fix.e, fix.n], matrix(fix.cov), s.count)
            offset = self._new_offsets(s.count)
            x = x - offset
            if "rotation_deg" in fix.quality:
                bias = rng.normal(np.radians(fix.quality["rotation_deg"]), rotation_sigma, s.count)
            else:
                bias = rng.normal(0, heading_sigma, s.count)
            scale = rng.normal(1, s.scale_sigma, s.count)
            weights = np.full(s.count, 1 / s.count)
        else:
            x, bias, scale, weights, offset = self._state
            # Predict: each particle turns the step clockwise by its own heading bias and
            # stretches it by its own scale, so particles fan out as distance grows.
            bias = bias + rng.normal(0, np.radians(s.heading_walk_deg), s.count)
            if turning:  # what was learned on the last leg no longer holds
                bias = bias + rng.normal(0, heading_sigma, s.count)
            scale = scale + rng.normal(0, s.scale_walk, s.count)
            (de, dn), cos, sin = step, np.cos(bias), np.sin(bias)
            turned = np.c_[cos * de + sin * dn, cos * dn - sin * de]
            noise = cov + np.eye(2) * s.step_sigma_m**2
            x = x + scale[:, None] * turned + rng.multivariate_normal([0, 0], noise, s.count)
            kept = s.offset_kept(step)
            offset = kept * offset + np.sqrt(1 - kept**2) * self._new_offsets(s.count)
            if fix is not None:
                e = float(np.clip(self._false_probability(record), *E_LIMITS))
                z, spread = np.array([fix.e, fix.n]), matrix(fix.cov)
                # Update: the fix is either right, and Gaussian around the particle, or false,
                # and equally likely anywhere searched. The second term is a floor: far from
                # the fix all particles are scaled alike, so a false fix changes nothing.
                gap = x + offset - z
                squared = np.einsum("ij,ij->i", gap @ np.linalg.inv(spread), gap)
                gaussian = np.exp(-squared / 2) / (2 * np.pi * np.sqrt(np.linalg.det(spread)))
                right, false, elsewhere = gaussian, 1 / self._area_m2, 1 / self._area_m2
                # A right fix also has a rotation near the particle's bias. A false one could
                # have any rotation that verify.py accepts.
                rotation = fix.quality.get("rotation_deg")
                if rotation is not None:
                    rotation = np.radians(rotation)
                    right = right * normal(rotation, bias, rotation_sigma)
                    false /= 2 * np.radians(s.rotation_limit_deg)
                    elsewhere *= normal(rotation, 0, np.hypot(heading_sigma, rotation_sigma))
                weights = weights * ((1 - e) * right + e * false)
                evidence = weights.sum()
                weights /= evidence

                # Inject: Bayes' rule for "the filter was lost, and this fix is right". Being
                # lost means equally likely anywhere, so the fix then has density 1 / area.
                # The share is tiny when the filter explains the fix, and still small when it
                # does not; only further agreeing fixes make it grow. Injected particles must
                # not be weighted by this same fix again, or one false fix would win outright.
                share = s.lost * (1 - e) * elsewhere
                share /= (1 - s.lost) * evidence + share + s.lost * e * false
                chosen = rng.choice(s.count, int(s.inject_share * s.count), replace=False)
                weights[chosen] = 0
                weights *= (1 - share) / weights.sum()
                weights[chosen] = share / len(chosen)
                offset[chosen] = self._new_offsets(len(chosen))
                x[chosen] = rng.multivariate_normal(z, spread, len(chosen)) - offset[chosen]
                if rotation is not None:
                    bias[chosen] = rng.normal(rotation, rotation_sigma, len(chosen))

        # The median, not the mean: with weight in two places the mean lies in neither.
        centre = np.array([weighted_median(x[:, axis], weights) for axis in (0, 1)])
        distance = np.linalg.norm(x - centre, axis=1)
        order = np.argsort(distance)
        self._distances, self._held = distance[order], np.cumsum(weights[order])

        # Resample once fewer than half the particles carry real weight: copy the heavy ones,
        # drop the light ones. One random offset for all picks adds the least extra noise.
        if 1 / (weights @ weights) < s.count / 2:
            ticks = (np.arange(s.count) + rng.random()) / s.count
            picked = np.searchsorted(np.cumsum(weights), ticks).clip(0, s.count - 1)
            x, bias, scale, offset = x[picked], bias[picked], scale[picked], offset[picked]
            weights = np.full(s.count, 1 / s.count)
        self._state = x, bias, scale, weights, offset
        return centre, self.radius(0.99)


def run_particles(
    records: list[Record],
    area_m2: float,
    false_probability: Callable[[Record], float] = default_false_probability,
    seed: int = 0,
    settings: ParticleSettings = ParticleSettings(),
) -> tuple[np.ndarray, np.ndarray]:
    """(positions, radii holding 99% of the weight) per record. nan and inf before a fix."""
    first_fix(records)  # raises if there is none
    particles = ParticleFilter(area_m2, false_probability, seed, settings)
    steps = [particles.step(record) for record in records]
    return np.array([position for position, _ in steps]), np.array([radius for _, radius in steps])
