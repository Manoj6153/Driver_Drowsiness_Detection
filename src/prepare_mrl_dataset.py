"""Convert the raw MRL Eye Dataset filename labels into open/closed folders."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from src.data import IMAGE_EXTENSIONS


def mrl_eye_state(path: Path) -> str | None:
    """Return `open`/`closed` from an MRL filename, or None when malformed.

    MRL filenames encode: subject, image, gender, glasses, eye_state,
    reflections, lighting, sensor. The eye_state field is 0 (closed) or 1 (open).
    """
    fields = path.stem.split("_")
    if len(fields) < 5 or fields[4] not in {"0", "1"}:
        return None
    return "open" if fields[4] == "1" else "closed"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", required=True, help="Unpacked mrlEyes_2018_01 directory")
    parser.add_argument("--output-dir", default="dataset", help="Destination with open/ and closed/ folders")
    parser.add_argument("--copy", action="store_true", help="Copy images instead of creating hard links")
    args = parser.parse_args()
    raw, out = Path(args.raw_dir), Path(args.output_dir)
    if not raw.is_dir():
        raise FileNotFoundError(f"Raw MRL directory does not exist: {raw}")
    destinations = {name: out / name for name in ("open", "closed")}
    for folder in destinations.values():
        folder.mkdir(parents=True, exist_ok=True)
    counts = {"open": 0, "closed": 0, "skipped": 0}
    for image in raw.rglob("*"):
        if not image.is_file() or image.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        state = mrl_eye_state(image)
        if state is None:
            counts["skipped"] += 1
            continue
        # Prefix avoids collisions if a future dataset has repeated image names.
        target = destinations[state] / f"{image.parent.name}_{image.name}"
        if not target.exists():
            if args.copy:
                shutil.copy2(image, target)
            else:
                target.hardlink_to(image)
        counts[state] += 1
    print(f"Prepared dataset at {out}: {counts}")


if __name__ == "__main__":
    main()
