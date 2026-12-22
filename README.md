# medical-ai (Python)

Model export and evaluation for medical-ai. For research and learning only; not a medical device.

```
uv sync
uv run pytest
cd training
uv run python -m cxr.export                  # out/cxr-densenet121.onnx and .json
uv run python -m cxr.golden [image ...]      # out/golden/
```

Model sources and licences: `MODELS.md`. Code: MIT.
