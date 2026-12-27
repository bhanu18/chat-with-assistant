"""Preview and export selected fine-tuning examples locally."""

import argparse
import json
import os
from pathlib import Path
import sys

from dotenv import load_dotenv


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m scripts.finetune", description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="List private account keys and masked labels")
    mode.add_argument("--account", metavar="KEY", help="Preview eligible pairs for this account")
    parser.add_argument("--limit", type=int, default=20,
                        help="Recent user inputs to consider (pairs: 1-100; trajectory: 0 for all; default 20)")
    parser.add_argument("--export", nargs="+", metavar="KEY", help="Save only the selected example keys")
    parser.add_argument("--format", choices=("pairs", "trajectory"), default="pairs",
                        help="pairs writes reviewed text replies; trajectory writes tool-calling turns")
    parser.add_argument("--export-all", action="store_true",
                        help="Save every eligible trajectory for the selected account")
    parser.add_argument("--eval-split", type=float, default=0.2,
                        help="Trajectory eval fraction (default 0.2). Use 0 for a single JSONL file")
    parser.add_argument("--seed", type=int, default=0, help="Deterministic trajectory train/eval split seed")
    parser.add_argument("--max-tool-chars", type=int, default=800,
                        help="Trim non-reply tool results to this many characters (default 800)")
    args = parser.parse_args(argv)
    if args.export and not args.account:
        parser.error("--export requires --account")
    if args.export_all and not args.account:
        parser.error("--export-all requires --account")
    if args.export and args.export_all:
        parser.error("Use either --export or --export-all")
    if args.export_all and args.format != "trajectory":
        parser.error("--export-all requires --format trajectory")
    if args.format == "pairs" and (args.eval_split != 0.2 or args.seed != 0 or args.max_tool_chars != 800):
        parser.error("Trajectory options require --format trajectory")
    if not args.list and args.account is None:
        parser.print_help()
        return

    from .exporter import Exporter, ReviewError

    try:
        load_dotenv(Path(__file__).resolve().parents[2] / ".env")
        folder = Path(os.getenv("DATA_DIR", "./data")).expanduser().resolve()
        if args.format == "pairs":
            exporter = Exporter(folder, args.limit)
        else:
            exporter = Exporter(folder, args.limit, export_format="trajectory",
                                max_tool_chars=args.max_tool_chars, eval_split=args.eval_split, seed=args.seed)
        if args.list:
            for key, label in exporter.labels().items():
                print(key, label)
            return

        if args.format == "pairs":
            result = exporter.review(args.account, "export" if args.export else "preview", args.export)
            if not args.export:
                for key, line in reversed(result["recent"].items()):
                    # Escape terminal control characters in untrusted conversation text.
                    print(key, json.dumps(json.loads(line), ensure_ascii=True))
            print(len(result["recent"]), "available,", len(result["saved"]), "saved in", result["file"])
            return

        exporting = bool(args.export or args.export_all)
        result = exporter.review_trajectories(
            args.account, "export" if exporting else "preview", args.export, export_all=args.export_all)
        if not exporting:
            for key, summary in reversed(result["summaries"].items()):
                print(key, f"{summary['messages']} messages, {summary['tools']} tools, {summary['tokens']} tokens")
            if result["skipped_private"] or result["skipped_tokens"]:
                print(result["skipped_private"], "blocked,", result["skipped_tokens"], "over token budget")
        saved_in = ", ".join(result["files"])
        print(len(result["recent"]), "available,", len(result["saved"]), "saved in", saved_in)
    except ReviewError as exc:
        sys.exit(str(exc))
    except Exception:
        sys.exit("Could not access local examples. Check DATA_DIR, permissions and checkpoint compatibility.")


if __name__ == "__main__":
    main()
