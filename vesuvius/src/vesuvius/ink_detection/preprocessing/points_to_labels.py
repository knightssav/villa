"""Convert reviewed pixels on one full-resolution segment grid to paired label TIFFs."""

from __future__ import annotations

from collections.abc import Sequence
import csv
from pathlib import Path

import numpy as np
from vc_reader import images

from vesuvius.utils.cli import HyphenUnderscoreParser


def read_points(path: Path, width: int, height: int) -> dict[tuple[int, int], str]:
    """Validate every position, including skips, before creating either file."""
    points = {}
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        if next(rows, None) != ["x", "y", "ink"]:
            raise ValueError("Expected CSV header x,y,ink")
        for row in rows:
            if len(row) != 3 or row[2] not in ("0", "1", ""):
                raise ValueError(f"Row {rows.line_num} needs x,y and 0, 1 or a blank")
            if not all(s.isascii() and s.isdecimal() for s in row[:2]):
                raise ValueError(f"Row {rows.line_num} needs nonnegative integer x,y")
            x, y = int(row[0]), int(row[1])
            if x >= width or y >= height:
                raise ValueError(f"Row {rows.line_num} lies outside the segment grid")
            if (x, y) in points:
                raise ValueError(f"Duplicate point ({x}, {y}) at row {rows.line_num}")
            points[x, y] = row[2]
    if not any(points.values()):
        raise ValueError("No ink or clear pixels in the CSV")
    return points


def main(argv: Sequence[str] | None = None) -> int:
    parser = HyphenUnderscoreParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="x,y,ink CSV with zero-based coordinates")
    parser.add_argument("output", type=Path, help="New directory named for the segment")
    parser.add_argument("--width", type=int, required=True, help="Full level-0 columns")
    parser.add_argument("--height", type=int, required=True, help="Full level-0 rows")
    parser.add_argument("--version", type=int, default=1, help="1 is unversioned")
    args = parser.parse_args(argv)
    if min(args.width, args.height, args.version) < 1:
        parser.error("Width, height and version must be positive")
    try:
        points = read_points(args.csv, args.width, args.height)
    except (csv.Error, ValueError) as exc:
        parser.error(str(exc))

    directory = args.output
    suffix = "" if args.version == 1 else f"_v{args.version}"
    ink = directory / f"{directory.name}_inklabels{suffix}.tif"
    supervision = directory / f"{directory.name}_supervision_mask{suffix}.tif"
    directory.mkdir(parents=True, exist_ok=False)
    try:
        # Reuse a single plane. The second pass adds only observed negatives.
        mask = np.zeros((args.height, args.width), dtype=np.uint8)
        for value, path in (("1", ink), ("0", supervision)):
            for (x, y), label in points.items():
                if label == value:
                    mask[y, x] = 255
            images.write_tiff(path, mask, compression="deflate", tile=(256, 256))
    except BaseException:
        ink.unlink(missing_ok=True)
        supervision.unlink(missing_ok=True)
        directory.rmdir()
        raise
    counts = list(points.values())
    print(
        f"{directory}: {counts.count('1')} ink, {counts.count('0')} clear, "
        f"{counts.count('')} skipped. Check level 0 after conversion. "
        "Coarser levels can lose isolated pixels."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
