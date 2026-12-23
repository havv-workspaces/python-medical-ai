"""uv run python -m corpus build|approve, from the ingest folder."""

import argparse
import json
from pathlib import Path

from corpus.build import build_corpus, passage_hash, read_corpus, write_corpus
from corpus.sources import load

INGEST = Path(__file__).resolve().parents[1]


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
    args = parser.parse_args(argv)

    if args.command == "build":
        topics = {topic["id"] for topic in json.loads(args.topics.read_text(encoding="utf-8"))}
        chunks = build_corpus(load(args.documents, args.files, topics), args.files)
        write_corpus(chunks, topics, args.out)
        print(f"{len(chunks)} passages in {args.out}")
    else:
        chunks = read_corpus(args.out / "corpus.jsonl")
        approved = json.loads(args.approved.read_text(encoding="utf-8")) if args.approved.exists() else {}
        for name in args.document:
            own = [chunk for chunk in chunks if chunk.document_id == name]
            if not own:
                raise SystemExit(f"{name}: no passage in {args.out / 'corpus.jsonl'}")
            approved[name] = passage_hash(own)
        args.approved.write_text(json.dumps(approved, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        print(f"approved: {', '.join(args.document)}")


if __name__ == "__main__":
    main()
