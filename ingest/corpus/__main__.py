"""uv run python -m corpus build|approve|load|unload, from the ingest folder."""

import argparse
import json
from pathlib import Path

from corpus import load as loader
from corpus.build import build_corpus, passage_hash, read_corpus, write_corpus
from corpus.sources import load

INGEST = Path(__file__).resolve().parents[1]


def _approved(path: Path) -> dict[str, str]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def main(argv: list[str] | None = None) -> None:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--documents", type=Path, default=INGEST / "documents.yaml")
    common.add_argument("--approved", type=Path, default=INGEST / "approved.json")
    common.add_argument("--out", type=Path, default=INGEST.parent / "out")
    parser = argparse.ArgumentParser(prog="python -m corpus")
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", parents=[common], help="passages and review files")
    build.add_argument("--files", type=Path, required=True, help="folder of the source files")
    build.add_argument("--topics", type=Path, required=True, help="topics.json")
    approve = commands.add_parser("approve", parents=[common], help="only once the owner has read the passages")
    approve.add_argument("document", nargs="+")
    load_ = commands.add_parser("load", parents=[common], help="SQL and vectors of the approved passages")
    load_.add_argument("--version", required=True)
    load_.add_argument("--files", type=Path, required=True, help="folder of the source files")
    load_.add_argument("--topics", type=Path, required=True, help="topics.json")
    load_.add_argument("--worker", default="http://127.0.0.1:8819", help="the evaluation Worker")
    unload = commands.add_parser("unload", parents=[common], help="SQL that removes a version")
    unload.add_argument("--version", required=True)
    args = parser.parse_args(argv)

    if args.command in ("build", "load"):
        topics = {topic["id"] for topic in json.loads(args.topics.read_text(encoding="utf-8"))}
        documents = load(args.documents, args.files, topics)  # refuses a source file that changed
    if args.command == "build":
        chunks = build_corpus(documents, args.files)
        write_corpus(chunks, topics, args.out)
        print(f"{len(chunks)} passages in {args.out}")
    elif args.command == "load":
        folder = args.out / "load" / args.version
        loader.write_load(documents, read_corpus(args.out / "corpus.jsonl"), _approved(args.approved),
                          args.version, folder, loader.over_http(args.worker))
        print(f"load files in {folder}")
    elif args.command == "unload":
        folder = args.out / "load" / args.version
        loader.write_unload(args.version, folder)
        print(f"{folder / 'unload.sql'}; vector ids in {folder / 'ids.json'}")
    else:
        chunks = read_corpus(args.out / "corpus.jsonl")
        approved = _approved(args.approved)
        for name in args.document:
            own = [chunk for chunk in chunks if chunk.document_id == name]
            if not own:
                raise SystemExit(f"{name}: no passage in {args.out / 'corpus.jsonl'}")
            approved[name] = passage_hash(own)
        args.approved.write_text(json.dumps(approved, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        print(f"approved: {', '.join(args.document)}")


if __name__ == "__main__":
    main()
