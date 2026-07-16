import json
import numpy as np


GRID_WIDTH = 64
GRID_HEIGHT = 64

CALIBRATION_FILE = "near_zoo_calibration_points.json"
OUTPUT_FILE = "near_zoo_calibration.json"


def fit_affine(points):
    """
    Fit:

        grid_col = c0 * pos_a + c1 * pos_b + c2
        grid_row = r0 * pos_a + r1 * pos_b + r2

    using least squares.
    """

    if len(points) < 3:
        raise ValueError("Need at least 3 calibration points for affine calibration.")

    x = np.array(
        [
            [p["pos_a"], p["pos_b"], 1.0]
            for p in points
        ],
        dtype=np.float64,
    )

    rows = np.array([p["grid_row"] for p in points], dtype=np.float64)
    cols = np.array([p["grid_col"] for p in points], dtype=np.float64)

    row_coeff, _, _, _ = np.linalg.lstsq(x, rows, rcond=None)
    col_coeff, _, _, _ = np.linalg.lstsq(x, cols, rcond=None)

    return row_coeff, col_coeff


def main():
    with open(CALIBRATION_FILE, "r", encoding="utf-8") as f:
        points = json.load(f)

    row_coeff, col_coeff = fit_affine(points)

    calibration = {
        "grid_width": GRID_WIDTH,
        "grid_height": GRID_HEIGHT,
        "row_coeff": row_coeff.tolist(),
        "col_coeff": col_coeff.tolist(),
        "points_used": points,
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(calibration, f, indent=4)

    print("Calibration saved.")
    print(f"row_coeff = {row_coeff}")
    print(f"col_coeff = {col_coeff}")
    print(f"Output file: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()