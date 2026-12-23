# medical-ai (Python)

Model export, chatbot corpus and evaluation for medical-ai. For research and learning only; not a medical device.

```
uv sync
uv run pytest
cd training
uv run python -m cxr.export                  # out/cxr-densenet121.onnx and .json
uv run python -m cxr.golden [image ...]      # out/golden/
```

Model sources and licences: `MODELS.md`. Code: MIT.

## Sample CTs

The two CTs the web app serves. Put the source cases in one folder:

- `totalseg/s1100/ct.nii.gz`: case s1100 of `Totalsegmentator_dataset_small_v201.zip`,
  https://doi.org/10.5281/zenodo.10047263 (CC BY 4.0);
- `lidc-0001-ct/dcm/`: the 133 slice CT series of LIDC-IDRI-0001 from The Cancer Imaging Archive (CC BY 3.0).

```
uv run python samples/make.py <that folder> out/samples
```

The web app pins the three files by hash (`samples.lock`); another zlib build may compress differently.

## Chatbot corpus

Sources, page ranges and the right to use each document: `ingest/documents.yaml`. The files themselves stay outside the
repository. From `ingest`:

```
uv run python -m corpus build --files <source folder> --topics <topics.json>   # out/corpus.jsonl and review files
uv run python -m corpus approve <document id> ...                              # only after reading its passages
uv run python -m corpus load --version v1 --files <source folder> --topics <topics.json>
```

`load` needs the evaluation Worker of `rust/apps/medical-ai` (`just eval-worker`). It writes files under
`out/load/<version>/` and changes nothing by itself; then, from the rust repository:

```
wrangler d1 execute medical-ai --remote --file <corpus.sql> -c services/retrieval/wrangler.toml
wrangler vectorize upsert medical-ai --file <vectors.ndjson>
```

The `topic` metadata index must exist before the first vector. Embedding and evaluation spend from the shared daily
neuron allowance. `corpus unload --version v1` writes the SQL that removes a version.
