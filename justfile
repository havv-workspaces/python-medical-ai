check:
    uv run pytest

export:
    cd training && uv run python -m cxr.export && uv run python -m cxr.golden

# just corpus build --files <corpus/chest> --topics <topics.json>
corpus *args:
    cd ingest && uv run python -m corpus {{args}}
