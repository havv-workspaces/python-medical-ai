check:
    uv run pytest

export:
    cd training && uv run python -m cxr.export && uv run python -m cxr.golden
