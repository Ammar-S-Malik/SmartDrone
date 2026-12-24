# SmartDrone

A drone with no GPS can track its motion with a downward camera and correct the drift by
matching what it sees to a satellite map. That matching is usually accurate and sometimes
badly wrong with high confidence. This project builds an **integrity monitor** for it: at
every frame it reports a radius the true position should be inside, and it aims to raise an
alarm before the position becomes dangerously wrong.

**Status:** early setup. There are no results yet.

## Setup

Needs [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run pytest
uv run ruff check .
```

## Licence

Apache-2.0. See [LICENSE](LICENSE). Datasets and map imagery are not included and keep their
own terms.
