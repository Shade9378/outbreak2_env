import json


def clamp(value, low, high):
    return max(low, min(high, value))


class MapCalibrator:
    def __init__(self, calibration_file):
        with open(calibration_file, "r", encoding="utf-8") as f:
            cal = json.load(f)

        self.grid_width = cal["grid_width"]
        self.grid_height = cal["grid_height"]
        self.row_coeff = cal["row_coeff"]
        self.col_coeff = cal["col_coeff"]

    def world_to_grid(self, pos_a, pos_b):
        r0, r1, r2 = self.row_coeff
        c0, c1, c2 = self.col_coeff

        row_float = r0 * pos_a + r1 * pos_b + r2
        col_float = c0 * pos_a + c1 * pos_b + c2

        row = int(round(row_float))
        col = int(round(col_float))

        row = clamp(row, 0, self.grid_height - 1)
        col = clamp(col, 0, self.grid_width - 1)

        return row, col