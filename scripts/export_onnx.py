"""Phase 5: save the networks as ONNX files and check that they still give the same answers.

ONNX is a file format for networks that does not need PyTorch, so a Rust program can run them.
An export can go wrong quietly: the file runs, and its answers are a little different. So every
network is run here on the same real pictures as the PyTorch original, before Rust uses it.

    dinov2.onnx    map or frame tiles -> what they show, for retrieval
    xfeat.onnx     one picture -> 4096 points and a description of each
    lighterglue.onnx  the points of two pictures -> which belong together

The crops are chosen with ground truth, like in match_true_location.py, because this measures
the export and not the navigation. onnx, onnxscript and onnxruntime are not part of the project;
uv puts them in a temporary environment:

    uv run --no-sync --with onnx --with onnxscript --with onnxruntime \
        python scripts/export_onnx.py data/raw/uav_visloc_sample 03
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime
import pandas as pd
import rasterio
import torch
from kornia import feature as KF
from kornia.feature.dedode.transformer.dinov2 import vit_base
from kornia.geometry.subpix import nms2d
from smartdrone.data import flight_config
from smartdrone.data.uav_visloc import load_frames, load_truth
from smartdrone.geo.frames import LocalFrame
from smartdrone.geo.maps import SatelliteMap
from smartdrone.vision import dinov2, matchers
from smartdrone.vision.fix import SIZE_PX, fit_frame, prepare_frame
from torch.nn import functional as F

OUT = Path("outputs/onnx")
JITTER_M = 40.0  # the crop is moved off the true position, as in match_true_location.py
OPSET = 18


class Describe(torch.nn.Module):
    """DINOv2 with everything dinov2.load() does around it: tiles in, grid cells out."""

    def __init__(self) -> None:
        super().__init__()
        model = vit_base(img_size=518, patch_size=14, init_values=1.0, block_chunks=0)
        weights = torch.hub.load_state_dict_from_url(dinov2.WEIGHTS, map_location="cpu")
        model.load_state_dict(weights)
        # The network was trained on larger pictures and stretches its table of positions to fit
        # ours. The result is always the same for one size, so it is worked out here, once.
        side = dinov2.TILE_PX
        tokens = torch.zeros(1, (side // 14) ** 2 + 1, model.embed_dim)
        model.pos_embed = torch.nn.Parameter(model.interpolate_pos_encoding(tokens, side, side))
        self.model = model.eval()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[:, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[:, None, None])

    def forward(self, tiles):
        """(n, 224, 224, 3) RGB bytes -> (n, 16, 768)."""
        batch = (tiles.permute(0, 3, 1, 2).float() / 255 - self.mean) / self.std
        patches = self.model.forward_features(batch)["x_norm_patchtokens"]
        side = dinov2.TILE_PX // 14
        patches = patches.transpose(1, 2).unflatten(2, (side, side))
        # 16 x 16 patches into 4 x 4 cells is a plain average over 4 x 4 blocks.
        cells = F.avg_pool2d(patches, side // dinov2.GRID)
        return cells.flatten(2).transpose(1, 2)


class Extract(torch.nn.Module):
    """XFeat.detectAndCompute with outputs of a fixed size.

    The original first lists the points above a threshold and then sorts that list, whose length
    differs per picture. Here every pixel gets a score, -1 where there is no point, and the best
    4096 pixels are taken. Same points, but no array changes size. Unused rows have score -1.
    """

    def __init__(self) -> None:
        super().__init__()
        self.xfeat = KF.XFeat.from_pretrained(top_k=matchers.MAX_KEYPOINTS)
        rows, columns = torch.meshgrid(torch.arange(SIZE_PX), torch.arange(SIZE_PX), indexing="ij")
        self.register_buffer("pixels", torch.stack([columns, rows], -1).reshape(1, -1, 2).float())

    def forward(self, gray):
        """(960, 960) bytes -> points (4096, 2) as x, y; scores (4096,); descriptions (4096, 64)."""
        xfeat, size = self.xfeat, SIZE_PX
        features, logits, reliability = xfeat.net(gray[None, None].float() / 255)
        heat = xfeat._get_kpts_heatmap(logits)
        is_point = nms2d(heat, (5, 5), mask_only=True) & (heat > xfeat.detection_threshold)
        scores = heat.flatten() * xfeat._bilinear(reliability, self.pixels, size, size).flatten()
        scores = torch.where(is_point.flatten(), scores, -1.0)
        scores, best = torch.topk(scores, xfeat.top_k)
        points = self.pixels[0, best]
        described = xfeat.interpolator(F.normalize(features, dim=1), points[None], size, size)
        return points, scores, F.normalize(described[0], dim=-1)


class Match(torch.nn.Module):
    """LighterGlue without point pruning.

    Pruning drops hopeless points between the layers to save time. On the GPU, matchers.py does
    that while an image has more than 1536 points. It makes the arrays change size inside the
    network, so it is left out here. The check below shows what that costs.
    """

    def __init__(self) -> None:
        super().__init__()
        self.glue = KF.LightGlue("xfeat", width_confidence=-1).eval()
        self.register_buffer("size", torch.tensor([[SIZE_PX, SIZE_PX]]))

    def forward(self, points0, descriptions0, points1, descriptions1):
        """Points (m, 2) and (n, 2) with descriptions -> for each of the m its partner, or -1."""
        found = self.glue(
            {
                "image0": self._image(points0, descriptions0),
                "image1": self._image(points1, descriptions1),
            }
        )
        return found["matches0"][0], found["matching_scores0"][0]

    def _image(self, points, descriptions):
        return {
            "keypoints": points[None],
            "descriptors": descriptions[None],
            "image_size": self.size,
        }


def export() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    count = torch.export.Dim("tiles", min=1, max=512)
    m, n = (torch.export.Dim(name, min=2, max=matchers.MAX_KEYPOINTS) for name in ("m", "n"))
    points = torch.rand(300, 2) * SIZE_PX
    described = F.normalize(torch.rand(300, 64), dim=-1)
    jobs = {
        "dinov2": (
            Describe,
            (torch.zeros(2, dinov2.TILE_PX, dinov2.TILE_PX, 3, dtype=torch.uint8),),
            ["tiles"],
            ["cells"],
            {"tiles": {0: count}},
        ),
        "xfeat": (
            Extract,
            (torch.zeros(SIZE_PX, SIZE_PX, dtype=torch.uint8),),
            ["gray"],
            ["points", "scores", "descriptions"],
            None,
        ),
        "lighterglue": (
            Match,
            (points, described, points[:200], described[:200]),
            ["points0", "descriptions0", "points1", "descriptions1"],
            ["partner", "confidence"],
            {
                "points0": {0: m},
                "descriptions0": {0: m},
                "points1": {0: n},
                "descriptions1": {0: n},
            },
        ),
    }
    for name, (network, example, inputs, outputs, sizes) in jobs.items():
        torch.onnx.export(
            network().eval(),
            example,
            OUT / f"{name}.onnx",
            input_names=inputs,
            output_names=outputs,
            dynamic_shapes=sizes,
            opset_version=OPSET,
            dynamo=True,
            external_data=False,  # one file per network
        )
        print(f"{name}.onnx: {(OUT / f'{name}.onnx').stat().st_size / 1e6:.1f} MB", flush=True)


class OnnxMatcher:
    """xfeat.onnx and lighterglue.onnx behind the same call as matchers.load("xfeat")."""

    def __init__(self) -> None:
        self.extract = session("xfeat")
        self.glue = session("lighterglue")

    def points(self, gray):
        points, scores, described = self.extract.run(None, {"gray": gray})
        used = scores > 0
        return points[used], described[used]

    def __call__(self, image0, image1):
        (points0, described0), (points1, described1) = self.points(image0), self.points(image1)
        partner, _ = self.glue.run(
            None,
            {
                "points0": points0,
                "descriptions0": described0,
                "points1": points1,
                "descriptions1": described1,
            },
        )
        paired = partner >= 0
        return points0[paired], points1[partner[paired]]


def session(name: str) -> onnxruntime.InferenceSession:
    return onnxruntime.InferenceSession(OUT / f"{name}.onnx", providers=["CPUExecutionProvider"])


def torch_matcher(device: str, prune: bool):
    """matchers.load("xfeat"), and also as it would be without pruning."""
    if prune:
        return matchers.load("xfeat", device)
    model = KF.XFeat.from_pretrained(top_k=matchers.MAX_KEYPOINTS).to(device)
    glue = KF.LightGlue("xfeat", width_confidence=-1).eval().to(device)

    def extract(gray):
        out = model.detectAndCompute(matchers._tensor(gray, device))[0]
        return out["keypoints"], out["descriptors"]

    return matchers._sparse(extract, glue, device)


def same_pairs(ours, theirs) -> float:
    """Pairs of points found by both, as a share of those found by either."""
    ours, theirs = ({tuple(row) for row in np.hstack(pair).tolist()} for pair in (ours, theirs))
    return len(ours & theirs) / max(len(ours | theirs), 1)


def check(dataset: Path, flight: str, count: int) -> pd.DataFrame:
    """One row per picture and per PyTorch version that the ONNX file is compared with."""
    flight_dir, prepared = dataset / flight, Path("data/processed") / flight
    config = flight_config.load(flight)
    gsd = config.crop_m / SIZE_PX
    frames = config.above_ground(load_frames(prepared, flight_dir / "drone"))
    frames = frames[:: len(frames) // count][:count]
    truth = load_truth(prepared)

    describe, matcher = session("dinov2"), OnnxMatcher()
    describe_torch = {"cpu": dinov2.load("cpu"), "gpu": dinov2.load("cuda")}
    # "gpu" is what the Python pipeline runs; "cpu" shows the effect of the export alone.
    match_torch = {
        "cpu, no pruning": torch_matcher("cpu", prune=False),
        "gpu, as used": torch_matcher("cuda", prune=True),
    }
    points_torch = KF.XFeat.from_pretrained(top_k=matchers.MAX_KEYPOINTS)

    rows = []
    with (
        rasterio.Env(GDAL_CACHEMAX=128),
        SatelliteMap(flight_dir / f"satellite{flight}.tif") as sat,
    ):
        for frame in frames:
            scale = config.gsd(frame)
            warped, inside = prepare_frame(frame, scale, config.crop_m)
            jitter = np.random.default_rng(frame.index).uniform(-JITTER_M, JITTER_M, 2)
            place = LocalFrame(*truth.loc[frame.index, ["lat", "lon"]]).to_latlon(*jitter)
            crop = sat.crop(*place, config.crop_m, gsd)
            crop = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
            tile = dinov2.frame_tile(frame, scale, config.tile_m)
            map_tile = sat.crop(*place, config.tile_m, config.tile_m / dinov2.TILE_PX)

            start = time.perf_counter()
            cells = describe.run(None, {"tiles": np.stack([tile, map_tile])})[0]
            millis = 1000 * (time.perf_counter() - start) / 2
            for name, embed in describe_torch.items():
                rows.append(compare_cells(frame.index, name, cells, embed([tile, map_tile])))
                rows[-1]["onnx_cpu_ms"] = millis

            rows.append(compare_points(frame.index, matcher, points_torch, warped))

            start = time.perf_counter()
            pairs = matcher(warped, crop)
            millis = 1000 * (time.perf_counter() - start)
            fit, found = fit_frame(lambda *_, pairs=pairs: pairs, warped, inside, crop)
            for name, match in match_torch.items():
                theirs = match(warped, crop)
                other, _ = fit_frame(lambda *_, pairs=theirs: pairs, warped, inside, crop)
                gap = np.nan
                if fit.accepted and other.accepted:
                    gap = float(np.hypot(*np.subtract(fit.centre, other.centre)) * gsd)
                rows.append(
                    {
                        "frame": frame.index,
                        "network": "xfeat + lighterglue",
                        "compared_with": f"torch {name}",
                        "same_share": same_pairs(pairs, theirs),
                        "onnx_inliers": fit.inliers,
                        "torch_inliers": other.inliers,
                        "same_decision": fit.accepted == other.accepted,
                        "position_gap_m": gap,
                        "onnx_cpu_ms": millis,
                    }
                )
            print(f"frame {frame.index}: {found} matches, {fit.reason}", flush=True)
    return pd.DataFrame(rows)


def compare_cells(frame: int, name: str, ours: np.ndarray, theirs: np.ndarray) -> dict:
    cosine = (ours * theirs).sum(2) / np.linalg.norm(ours, axis=2) / np.linalg.norm(theirs, axis=2)
    return {
        "frame": frame,
        "network": "dinov2",
        "compared_with": f"torch {name}",
        "largest_difference": float(np.abs(ours - theirs).max()),
        "largest_value": float(np.abs(theirs).max()),
        "lowest_cosine": float(cosine.min()),
    }


def compare_points(frame: int, matcher: OnnxMatcher, model, gray: np.ndarray) -> dict:
    """Share of points found by both, and the largest difference in how those are described."""
    points, described = matcher.points(gray)
    out = model.detectAndCompute(matchers._tensor(gray, "cpu"))[0]
    row_of = {tuple(point): row for row, point in enumerate(out["keypoints"].tolist())}
    both = [(i, row_of[tuple(p)]) for i, p in enumerate(points.tolist()) if tuple(p) in row_of]
    ours, theirs = np.array(both).T
    theirs = out["descriptors"].numpy()[theirs]
    return {
        "frame": frame,
        "network": "xfeat",
        "compared_with": "torch cpu",
        "same_share": len(both) / (len(points) + len(row_of) - len(both)),
        "largest_difference": float(np.abs(described[ours] - theirs).max()),
        "largest_value": float(np.abs(theirs).max()),
        "lowest_cosine": float((described[ours] * theirs).sum(1).min()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("flight")
    parser.add_argument("--count", type=int, default=10, help="pairs to compare")
    parser.add_argument("--check-only", action="store_true", help="use the files already there")
    args = parser.parse_args()
    if not args.check_only:
        export()
    table = check(args.dataset, args.flight, args.count)
    out = Path("results/phase5_onnx_check.csv")
    table.to_csv(out, index=False, float_format="%.6g")
    worst = table.groupby(["network", "compared_with"], sort=False).agg(
        same_share=("same_share", "min"),
        largest_difference=("largest_difference", "max"),
        lowest_cosine=("lowest_cosine", "min"),
        position_gap_m=("position_gap_m", "max"),
        median_gap_m=("position_gap_m", "median"),
        same_decision=("same_decision", "min"),
        onnx_cpu_ms=("onnx_cpu_ms", "median"),
    )
    print("the worst of all pairs (median for the time and median_gap_m):")
    print(worst.T.to_string())
    print(f"every pair in {out}")


if __name__ == "__main__":
    main()
