"""Rebuild human-only BC data at a different size without another game."""
import argparse
import json
from pathlib import Path

from scripts.collect_human import SIZES, export
from mc_rl.macros import MACROS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--size", type=int, choices=SIZES, required=True)
    args = parser.parse_args()
    meta = json.loads((args.episode / "episode.json").read_text(encoding="utf8"))
    if meta.get("format_version") != 2 or meta["macros"] != list(MACROS):
        parser.error("Expected a v2 episode with matching macro IDs")
    path = args.episode / f"demo-{args.size}.npz"
    if path.exists():
        parser.error(f"Already exists: {path}")
    n = export(args.episode, args.size, path)
    if not n:
        parser.error("No committed human decisions")
    print(f"{n} rows -> {path} ({meta['training_approval']}, {meta['status']})")


if __name__ == "__main__":
    main()
