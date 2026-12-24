"""Preparing images so that the same ground looks alike in different seasons.

A satellite map can be months or years older than the flight. A field that was dark green when
the map was made may be pale yellow under the drone, and retrieval then looks for a pale field.
What stays the same is the layout: field edges, roads, ditches and houses. Each function here
keeps the layout and gives up some of the appearance. The same one must be applied to the frame
and to every map tile, or the two would differ more than before.

All take and return an RGB uint8 image of the same size, because that is what DINOv2 expects.
Also here is a way to merge the candidates of two such searches.
"""

import cv2
import numpy as np


def colour(image: np.ndarray) -> np.ndarray:
    """No change: what retrieval does today."""
    return image


def grayscale(image: np.ndarray) -> np.ndarray:
    """Drops hue and keeps brightness: green and yellow fields of equal brightness match."""
    return cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)


def equalised(image: np.ndarray) -> np.ndarray:
    """Grayscale with the contrast evened out separately in each part of the image.

    Stretching a whole image at once cannot help when one field got darker and its neighbour
    lighter. Doing it in 4 x 4 blocks, about 50 m each on a 210 m tile and so near the size of
    a field, takes out most of each block's own brightness. The clip limit stops noise on plain
    ground from being blown up into texture.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def edges(image: np.ndarray) -> np.ndarray:
    """How sharply brightness changes at each pixel, whichever way it changes.

    A dark field beside a light road may have become a light field beside a darker road. The
    direction of the change flips but the edge stays, so only its strength is kept.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    # Smooth first, so that crop rows and noise do not count as edges.
    gray = cv2.GaussianBlur(gray, (0, 0), 1.5).astype(np.float32)
    strength = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    # Judge each edge against its surroundings, so faint field edges survive beside bright
    # roofs. The constant is one grey level per pixel in Sobel's units: weaker is noise.
    around = cv2.GaussianBlur(strength, (0, 0), 14)
    shown = np.clip(80 * strength / (around + 8), 0, 255).astype(np.uint8)
    return cv2.cvtColor(shown, cv2.COLOR_GRAY2RGB)


PREPARATIONS = {"colour": colour, "grayscale": grayscale, "equalised": equalised, "edges": edges}

# How fast a vote fades with rank. See combine_rankings.
RANK_OFFSET = 5


def combine_rankings(
    first: np.ndarray,
    second: np.ndarray,
    positions: np.ndarray,
    count: int,
    min_separation_m: float,
) -> np.ndarray:
    """The best `count` places per frame from two searches, best first; -1 where none is left.

    first and second are (frames, candidates) tile numbers from TileIndex.search, with -1 for
    no candidate. Ask for more candidates than `count`, so that a place ranked low by both can
    still move up. positions is (tiles, 2) in metres.

    Ranks are combined and similarities are not, because similarities from two preparations
    are on different scales: edge images all look rather alike, so 0.6 may be a poor match
    there and an excellent one in colour. Adding them would let one search drown out the
    other. A rank means the same in both.

    Each search gives a place 1 / (RANK_OFFSET + rank) votes. Two candidates closer than
    min_separation_m are the same place, so their votes add up and the better-ranked tile
    stands for it. The usual offset of 60 suits lists of a thousand. In lists of about twenty
    it would put every place on both lists above either search's first choice, and with this many
    candidates two wrong ones often land close together by chance. With 5, a place needs to be
    about sixth or better in both to beat a place that only one search ranks first.
    """
    found = np.full((len(first), count), -1)
    for row, lists in enumerate(zip(first, second, strict=True)):
        votes: dict[int, float] = {}
        for tiles in lists:
            seen = list(votes)  # places the other search already named
            for rank, tile in enumerate(tiles, start=1):
                if tile < 0:
                    break
                vote = 1 / (RANK_OFFSET + rank)
                gaps = [np.linalg.norm(positions[tile] - positions[other]) for other in seen]
                if gaps and min(gaps) < min_separation_m:
                    match = seen.pop(int(np.argmin(gaps)))
                    total = votes.pop(match) + vote
                    better = tile if vote > total - vote else match
                    votes[better] = total
                else:
                    votes[int(tile)] = votes.get(int(tile), 0.0) + vote
        chosen: list[int] = []
        for tile in sorted(votes, key=votes.get, reverse=True):
            near = [np.linalg.norm(positions[tile] - positions[kept]) for kept in chosen]
            if not near or min(near) >= min_separation_m:
                chosen.append(int(tile))
            if len(chosen) == count:
                break
        found[row, : len(chosen)] = chosen
    return found
