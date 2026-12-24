"""Collect clip directories with control.mp4, target.mp4, sink.png and optional prompt.txt."""
import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("pairs.jsonl"))
    parser.add_argument("--prompt", default="")
    args = parser.parse_args()
    rows = []
    for control in sorted(args.root.rglob("control.mp4")):
        folder = control.parent
        paths = [control, folder / "target.mp4", folder / "sink.png"]
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(path)
        prompt = folder / "prompt.txt"
        row = {p.stem: Path(os.path.relpath(p, args.output.parent)).as_posix() for p in paths}
        row["prompt"] = prompt.read_text(encoding="utf-8").strip() if prompt.exists() else args.prompt
        rows.append(json.dumps(row, ensure_ascii=False))
    if not rows:
        parser.error("No control.mp4 files found")
    args.output.write_text("\n".join(rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
