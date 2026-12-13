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
    parser.add_argument("--limit", type=int, default=20, help="Recent user inputs to consider (1-100, default 20)")
    parser.add_argument("--export", nargs="+", metavar="KEY", help="Save only the selected example keys")
    args = parser.parse_args(argv)
    if args.export and not args.account:
        parser.error("--export requires --account")
    if not args.list and args.account is None:
        parser.print_help()
        return

    from .exporter import Exporter, ReviewError

    try:
        load_dotenv(Path(__file__).resolve().parents[2] / ".env")
        folder = Path(os.getenv("DATA_DIR", "./data")).expanduser().resolve()
        exporter = Exporter(folder, args.limit)
        if args.list:
            for key, label in exporter.labels().items():
                print(key, label)
            return

        result = exporter.review(args.account, "export" if args.export else "preview", args.export)
        if not args.export:
            for key, line in reversed(result["recent"].items()):
                # Escape terminal control characters in untrusted conversation text.
                print(key, json.dumps(json.loads(line), ensure_ascii=True))
        print(len(result["recent"]), "available,", len(result["saved"]), "saved in", result["file"])
    except ReviewError as exc:
        sys.exit(str(exc))
    except Exception:
        sys.exit("Could not access local examples. Check DATA_DIR, permissions and checkpoint compatibility.")


if __name__ == "__main__":
    main()
