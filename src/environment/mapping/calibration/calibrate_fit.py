r"""
python src\environment\mapping\calibration\calibrate_fit.py data\callibrations\1_wild_things\near_zoo_calibration_points.json data\calibrations\1_wild_things\near_zoo_calibration.json --grid-width 64 --grid-height 64
"""

import argparse
import json
from pathlib import Path

import numpy as np


def fit_affine(points):
    """
    Fit:

        grid_row = r0 * pos_a + r1 * pos_b + r2
        grid_col = c0 * pos_a + c1 * pos_b + c2

    using least squares.
    """

    if len(points) < 3:
        raise ValueError("Need at least 3 calibration points for affine calibration.")

    x = np.array(
        [[p["pos_a"], p["pos_b"], 1.0] for p in points],
        dtype=np.float64,
    )

    rows = np.array([p["grid_row"] for p in points], dtype=np.float64)
    cols = np.array([p["grid_col"] for p in points], dtype=np.float64)

    row_coeff, _, _, _ = np.linalg.lstsq(x, rows, rcond=None)
    col_coeff, _, _, _ = np.linalg.lstsq(x, cols, rcond=None)

    return row_coeff, col_coeff


def load_points(points_file):
    with open(points_file, "r", encoding="utf-8") as f:
        points = json.load(f)

    if not isinstance(points, list):
        raise ValueError("Calibration points file must contain a JSON list.")

    return points


def save_calibration(output_file, calibration):
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(calibration, f, indent=4)


def build_calibration(points, grid_width, grid_height):
    row_coeff, col_coeff = fit_affine(points)

    return {
        "grid_width": grid_width,
        "grid_height": grid_height,
        "row_coeff": row_coeff.tolist(),
        "col_coeff": col_coeff.tolist(),
        "points_used": points,
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fit a calibration from PCSX2 memory coordinates to semantic grid coordinates."
    )

    parser.add_argument(
        "points_file",
        help="Input calibration points JSON file.",
    )

    parser.add_argument(
        "output_file",
        help="Output fitted calibration JSON file.",
    )

    parser.add_argument(
        "--grid-width",
        type=int,
        default=64,
        help="Semantic grid width. Default: 64.",
    )

    parser.add_argument(
        "--grid-height",
        type=int,
        default=64,
        help="Semantic grid height. Default: 64.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    points = load_points(args.points_file)

    calibration = build_calibration(
        points=points,
        grid_width=args.grid_width,
        grid_height=args.grid_height,
    )

    save_calibration(args.output_file, calibration)

    print("Calibration saved.")
    print(f"Input points file: {args.points_file}")
    print(f"Output file: {args.output_file}")
    print(f"Grid size: {args.grid_width}x{args.grid_height}")
    print(f"row_coeff = {calibration['row_coeff']}")
    print(f"col_coeff = {calibration['col_coeff']}")


if __name__ == "__main__":
    main()
