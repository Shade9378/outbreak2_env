"""
Live Near-Zoo grid viewer with:
- Alyssa
- live Wild Things (Easy) item positions + names
- item collected-state handling
- enemy registry keyed by the actual enemy actor ID

Usage:

python tools/live_calibration.py data/gridmaps/1_wild_things/1_near_zoo_grid.json data/calibrations/1_wild_things/near_zoo_calibration.json

Important item behavior used here:
- Item record base:
      0x003E1C60 + (item_entry - 1) * 0x3C
- Current Coord A:
      item_addr + 0x04
- Current Coord B:
      item_addr + 0x0C
- Collected flag:
      item_addr + 0x24
      0 = item exists in world
      1 = item is collected / held

When an item is collected, its marker is hidden.
When it is dropped somewhere else, its live coordinates are read again and the
same marker moves to the new location.

Items are bright cyan, which is distinct from:
- floor = green
- wall = dark gray
- door = orange
- calibration = blue
- Alyssa = purple
- enemy = red
"""

import argparse
import json
import math
import os
import struct

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch






PLAYER_POS_A_ADDR = 0x004C5E48
PLAYER_POS_B_ADDR = 0x004C5E50


ENEMY_POS_A_ADDR = 0x00477D78
ENEMY_POS_B_ADDR = 0x00477D80
ENEMY_HEALTH_ADDR = 0x00478280
ENEMY_ACTOR_ID_ADDR = 0x00477F22
ENEMY_TYPE_ADDR = 0x00477D43
ENEMY_TYPE_COPY_ADDR = 0x0047828A

ENEMY_TYPE_NAMES = {
    0x01: "Zombie",
    0x41: "Elephant",
}


ITEM_BASE_ADDR = 0x003E1C60
ITEM_STRIDE = 0x3C
ITEM_FIRST_ENTRY = 0x01
ITEM_LAST_ENTRY = 0x7D

ITEM_ENTRY_OFFSET = 0x00
ITEM_APPEARANCE_OFFSET = 0x02
ITEM_POS_A_OFFSET = 0x04
ITEM_POS_B_OFFSET = 0x0C
ITEM_USES_OFFSET = 0x20
ITEM_COLLECTED_OFFSET = 0x24
ITEM_BEHAVIOR_OFFSET = 0x27
ITEM_POS_A_COPY_OFFSET = 0x2C
ITEM_POS_B_COPY_OFFSET = 0x34


ITEM_COLOR = "#00E5FF"
ITEM_EDGE_COLOR = "#003B46"

WILD_THINGS_EASY_ITEMS = {
    0x01: "Pesticide Spray (9)",
    0x02: "Green Herb",
    0x03: "Handgun (15)",
    0x04: "Green Herb",
    0x05: "Iron Pipe",
    0x06: "First Aid Spray",
    0x07: "First Aid Spray",
    0x08: "Bolt Cutter",
    0x09: "Scrub Brush",
    0x0A: "Handgun (15)",
    0x0B: "First Aid Spray",
    0x0C: "Butcher Knife",
    0x0D: "First Aid Spray",
    0x0E: "Scrub Brush",
    0x0F: "Green Herb",
    0x10: "Handgun Rounds (30)",
    0x11: "Shotgun E. (7)",
    0x12: "45 Auto Rounds (7)",
    0x13: "Green Herb",
    0x14: "Red Herb",
    0x15: "First Aid Spray",
    0x16: "First Aid Spray",
    0x17: "Green Herb",
    0x18: "Green Herb",
    0x19: "Handgun Rounds (30)",
    0x1A: "Mixed Herb (Green + Red)",
    0x1B: "Green Herb",
    0x1C: "Green Herb",
    0x1D: "Green Herb",
    0x1E: "Handgun Rounds (30)",
    0x1F: "Shotgun Rounds (14)",
    0x20: "Lighter",
    0x21: "Handgun (15)",
    0x22: "Handgun Rounds (45)",
    0x23: "Square Timber",
    0x24: "Iron Pipe",
    0x25: "Green Herb",
    0x26: "First Aid Spray",
    0x27: "Shotgun E. (7)",
    0x28: "Handgun (15)",
    0x29: "Green Herb",
    0x2A: "Butcher Knife",
    0x2B: "Shotgun E. (7)",
    0x2C: "Scrub Brush",
    0x2D: "Shotgun Rounds (7)",
    0x2E: "Elephant Key",
    0x2F: "First Aid Spray",
    0x30: "Mr. Raccoon Medal",
    0x31: "Rifle Rounds (2)",
    0x32: "Rifle Rounds (6)",
    0x33: "First Aid Spray",
    0x34: "Lion Emblem (Red)",
    0x35: "Rifle Rounds (2)",
    0x36: "Iron Pipe",
    0x37: "First Aid Spray",
    0x38: "Blank Tape",
    0x39: "Shotgun Rounds (14)",
    0x3A: "First Aid Spray",
    0x3B: "First Aid Spray",
    0x3C: "Antidote (1)",
    0x3D: "Survival Knife",
    0x3E: "Green Herb",
    0x3F: "Pesticide Spray (9)",
    0x40: "Scrub Brush",
    0x41: "Shotgun Rounds (21)",
    0x42: "Green Herb",
    0x43: "Rifle Rounds (2)",
    0x44: "Mr. Raccoon Medal",
    0x45: "Handgun Magazine (15)",
    0x46: "Green Herb",
    0x47: "Red Herb",
    0x48: "Blue Herb",
    0x49: "Stick",
    0x4A: "Stick",
    0x4B: "Square Timber",
    0x4C: "Mr. Raccoon Medal",
    0x4D: "Green Herb",
    0x4E: "Blue Herb",
    0x4F: "Red Herb",
    0x50: "Green Herb",
    0x51: "Iron Pipe",
    0x52: "Green Herb",
    0x53: "Blue Herb",
    0x54: "First Aid Spray",
    0x55: "Hunting Rifle (0)",
    0x56: "Mr. Raccoon Medal",
    0x57: "Long Pole",
    0x58: "Green Herb",
    0x59: "First Aid Spray",
    0x5A: "Lion Emblem (Red)",
    0x5B: "Rifle Rounds (2)",
    0x5C: "Curved Iron Pipe",
    0x5D: "First Aid Spray",
    0x5E: "Green Herb",
    0x5F: "Handgun Rounds (30)",
    0x60: "Mr. Raccoon Medal",
    0x61: "Parade BGM Tape",
    0x62: "Shotgun E. (7)",
    0x63: "Rifle Rounds (2)",
    0x64: "Iron Pipe",
    0x65: "Mr. Raccoon Medal",
    0x66: "Butcher Knife",
    0x67: "Red Herb",
    0x68: "Green Herb",
    0x69: "Mr. Raccoon Medal",
    0x6A: "Shotgun Rounds (14)",
    0x6B: "Handgun Rounds (30)",
    0x6C: "Red Green",
    0x6D: "First Aid Spray",
    0x6E: "Green Herb",
    0x6F: "Green Herb",
    0x70: "Survival Knife",
    0x71: "Handgun Rounds (30)",
    0x72: "First Aid Spray",
    0x73: "Long Pole",
    0x74: "Shotgun Rounds (14)",
    0x75: "Handgun Rounds (30)",
    0x76: "Green Herb",
    0x77: "Green Herb",
    0x78: "Iron Pipe",
    0x79: "Red Herb",
    0x7A: "Butcher Knife",
    0x7B: "Green Herb",
    0x7C: "Green Herb",
    0x7D: "Alligator Key",
}


DEFAULT_DLL_DIR = r"C:\msys64\ucrt64\bin"
POLL_INTERVAL_MS = 250

ACTIVE = "active"
INACTIVE = "inactive"






def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Show Alyssa, live Wild Things Easy item positions, and enemies "
            "keyed by actor ID."
        )
    )

    parser.add_argument("grid_file", help="Semantic grid JSON file.")
    parser.add_argument("calibration_file", help="Fitted calibration JSON file.")

    parser.add_argument(
        "--dll-dir",
        default=DEFAULT_DLL_DIR,
        help=f"Directory containing required MSYS2 DLLs. Default: {DEFAULT_DLL_DIR}",
    )

    return parser.parse_args()


def setup_pcsx2_interface(dll_dir):
    if dll_dir:
        os.add_dll_directory(dll_dir)

    import pcsx2_interface
    return pcsx2_interface


def read_u32(pcsx2_interface, address: int) -> int:
    return pcsx2_interface.read_int32(address) & 0xFFFFFFFF


def read_u8(pcsx2_interface, address: int) -> int:
    aligned_address = address & ~0x3
    byte_offset = address - aligned_address
    word = read_u32(pcsx2_interface, aligned_address)
    return (word >> (byte_offset * 8)) & 0xFF


def read_u16(pcsx2_interface, address: int) -> int:
    low = read_u8(pcsx2_interface, address)
    high = read_u8(pcsx2_interface, address + 1)
    return low | (high << 8)


def read_i16(pcsx2_interface, address: int) -> int:
    raw = read_u16(pcsx2_interface, address)
    return raw - 0x10000 if raw >= 0x8000 else raw


def read_float32(pcsx2_interface, address: int) -> float:
    raw = read_u32(pcsx2_interface, address)
    return struct.unpack("<f", struct.pack("<I", raw))[0]


def item_start_address(item_entry: int) -> int:
    return ITEM_BASE_ADDR + (item_entry - 1) * ITEM_STRIDE


def read_item_record(pcsx2_interface, expected_entry: int):
    start = item_start_address(expected_entry)

    return {
        "expected_entry": expected_entry,
        "entry": read_u8(pcsx2_interface, start + ITEM_ENTRY_OFFSET),
        "name": WILD_THINGS_EASY_ITEMS.get(expected_entry, "Unknown item"),
        "start": start,
        "appearance": read_u16(
            pcsx2_interface, start + ITEM_APPEARANCE_OFFSET
        ),
        "pos_a": read_float32(
            pcsx2_interface, start + ITEM_POS_A_OFFSET
        ),
        "pos_b": read_float32(
            pcsx2_interface, start + ITEM_POS_B_OFFSET
        ),
        "uses": read_u8(
            pcsx2_interface, start + ITEM_USES_OFFSET
        ),
        "collected": read_u8(
            pcsx2_interface, start + ITEM_COLLECTED_OFFSET
        ),
        "behavior": read_u8(
            pcsx2_interface, start + ITEM_BEHAVIOR_OFFSET
        ),
        "pos_a_copy": read_float32(
            pcsx2_interface, start + ITEM_POS_A_COPY_OFFSET
        ),
        "pos_b_copy": read_float32(
            pcsx2_interface, start + ITEM_POS_B_COPY_OFFSET
        ),
    }


def read_current_position(pcsx2_interface):
    return (
        read_float32(pcsx2_interface, PLAYER_POS_A_ADDR),
        read_float32(pcsx2_interface, PLAYER_POS_B_ADDR),
    )


def read_enemy_state(pcsx2_interface):
    return {
        "actor_id": read_u16(pcsx2_interface, ENEMY_ACTOR_ID_ADDR),
        "type": read_u8(pcsx2_interface, ENEMY_TYPE_ADDR),
        "type_copy": read_u8(pcsx2_interface, ENEMY_TYPE_COPY_ADDR),
        "pos_a": read_float32(pcsx2_interface, ENEMY_POS_A_ADDR),
        "pos_b": read_float32(pcsx2_interface, ENEMY_POS_B_ADDR),
        "health": read_i16(pcsx2_interface, ENEMY_HEALTH_ADDR),
    }


def enemy_type_label(type_code: int) -> str:
    name = ENEMY_TYPE_NAMES.get(type_code)
    if name is None:
        return f"0x{type_code:02X}"
    return f"0x{type_code:02X} {name}"






def load_grid(grid_file):
    with open(grid_file, "r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, dict):
        if "grid" not in data:
            raise ValueError("Grid JSON dict must contain a 'grid' field.")
        data = data["grid"]

    grid = np.array(data, dtype=np.int32)

    if grid.ndim != 2:
        raise ValueError("Grid must be a 2D list.")

    allowed_values = {0, 1, 2}
    actual_values = set(np.unique(grid).tolist())

    if not actual_values.issubset(allowed_values):
        raise ValueError(
            f"Grid contains invalid values: {actual_values}. Expected only 0, 1, 2."
        )

    return grid


def load_calibration(calibration_file):
    with open(calibration_file, "r", encoding="utf-8") as file:
        calibration = json.load(file)

    required_fields = {
        "grid_width",
        "grid_height",
        "row_coeff",
        "col_coeff",
    }

    missing = required_fields - set(calibration.keys())
    if missing:
        raise ValueError(f"Calibration file missing fields: {missing}")

    if len(calibration["row_coeff"]) != 3:
        raise ValueError("row_coeff must have length 3.")

    if len(calibration["col_coeff"]) != 3:
        raise ValueError("col_coeff must have length 3.")

    return calibration


def clamp(value, low, high):
    return max(low, min(high, value))


class MapCalibrator:
    def __init__(self, calibration):
        self.grid_width = int(calibration["grid_width"])
        self.grid_height = int(calibration["grid_height"])
        self.row_coeff = calibration["row_coeff"]
        self.col_coeff = calibration["col_coeff"]

    def world_to_grid_float(self, pos_a, pos_b):
        r0, r1, r2 = self.row_coeff
        c0, c1, c2 = self.col_coeff

        row_float = r0 * pos_a + r1 * pos_b + r2
        col_float = c0 * pos_a + c1 * pos_b + c2
        return row_float, col_float

    def world_to_grid(self, pos_a, pos_b):
        row_float, col_float = self.world_to_grid_float(pos_a, pos_b)

        row = clamp(int(round(row_float)), 0, self.grid_height - 1)
        col = clamp(int(round(col_float)), 0, self.grid_width - 1)

        return row, col, row_float, col_float


def print_fit_residuals(calibrator, calibration):
    points = calibration.get("points_used", [])

    if not points:
        print("No points_used field found in calibration file. Skipping residual check.")
        print()
        return

    print("Fit residual check:")
    print("label      target(row,col)   predicted(row,col)   error_cells")
    print("--------------------------------------------------------------")

    errors = []

    for point in points:
        label = point.get("label", "unknown")
        target_row = point["grid_row"]
        target_col = point["grid_col"]

        pred_row, pred_col, _, _ = calibrator.world_to_grid(
            point["pos_a"],
            point["pos_b"],
        )

        error = math.hypot(pred_row - target_row, pred_col - target_col)
        errors.append(error)

        print(
            f"{label:<10} "
            f"({target_row:2d},{target_col:2d})          "
            f"({pred_row:2d},{pred_col:2d})             "
            f"{error:6.2f}"
        )

    print("--------------------------------------------------------------")
    print(f"Mean error: {sum(errors) / len(errors):.2f} cells")
    print(f"Max error:  {max(errors):.2f} cells")
    print()






class LiveCalibrationViewer:
    def __init__(self, pcsx2_interface, grid, calibration):
        self.pcsx2_interface = pcsx2_interface
        self.grid = grid
        self.calibration = calibration
        self.calibrator = MapCalibrator(calibration)

        self.grid_height, self.grid_width = self.grid.shape

        if self.grid_width != self.calibrator.grid_width:
            raise ValueError(
                f"Grid width mismatch: grid={self.grid_width}, "
                f"calibration={self.calibrator.grid_width}"
            )

        if self.grid_height != self.calibrator.grid_height:
            raise ValueError(
                f"Grid height mismatch: grid={self.grid_height}, "
                f"calibration={self.calibrator.grid_height}"
            )

        self.fig, self.ax = plt.subplots(figsize=(10, 10))

        self.cmap = ListedColormap(
            [
                "#9be28f",
                "#303030",
                "#f2a93b",
            ]
        )
        self.norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], self.cmap.N)


        self.items = {}


        self.item_artists = {}

        self.draw_static_grid()
        self.create_item_artists()


        (self.alyssa_marker,) = self.ax.plot(
            [],
            [],
            marker="o",
            markersize=10,
            markerfacecolor="#C8A2C8",
            markeredgecolor="#6F4E7C",
            markeredgewidth=1.5,
            linestyle="None",
            zorder=12,
        )

        self.alyssa_text = self.ax.text(
            0,
            0,
            "",
            color="#6F4E7C",
            fontsize=8,
            fontweight="bold",
            zorder=13,
        )


        self.enemies = {}
        self.enemy_artists = {}
        self.current_enemy_id = None
        self.last_type_mismatch = None


        visible_items = self.refresh_items(verbose=True)
        print(f"Initial Near-Zoo visible item count: {visible_items}")
        print()

        self.timer = self.fig.canvas.new_timer(interval=POLL_INTERVAL_MS)
        self.timer.add_callback(self.on_timer)
        self.timer.start()





    def draw_static_grid(self):
        self.ax.imshow(
            self.grid,
            cmap=self.cmap,
            norm=self.norm,
            origin="upper",
            interpolation="nearest",
        )

        self.ax.set_title(
            "Live Near-Zoo Viewer\n"
            "Purple = Alyssa | Red X = enemy | Cyan diamond = live world item"
        )

        self.ax.set_xticks(np.arange(-0.5, self.grid_width, 1), minor=True)
        self.ax.set_yticks(np.arange(-0.5, self.grid_height, 1), minor=True)
        self.ax.grid(which="minor", color="black", linewidth=0.25)

        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.ax.tick_params(
            axis="both",
            which="both",
            bottom=False,
            top=False,
            left=False,
            right=False,
            labelbottom=False,
            labeltop=False,
            labelleft=False,
            labelright=False,
        )

        legend_items = [
            Patch(facecolor="#9be28f", edgecolor="black", label="0 = floor"),
            Patch(facecolor="#303030", edgecolor="black", label="1 = wall"),
            Patch(facecolor="#f2a93b", edgecolor="black", label="2 = door"),
            Line2D(
                [0],
                [0],
                marker="o",
                markerfacecolor="#C8A2C8",
                markeredgecolor="#6F4E7C",
                linestyle="None",
                markersize=8,
                label="Alyssa",
            ),
            Line2D(
                [0],
                [0],
                marker="x",
                color="red",
                linestyle="None",
                markersize=10,
                markeredgewidth=2.5,
                label="Active enemy",
            ),
            Line2D(
                [0],
                [0],
                marker="x",
                color="#8B3A3A",
                alpha=0.35,
                linestyle="None",
                markersize=9,
                markeredgewidth=2,
                label="Inactive enemy",
            ),
            Line2D(
                [0],
                [0],
                marker="D",
                markerfacecolor=ITEM_COLOR,
                markeredgecolor=ITEM_EDGE_COLOR,
                linestyle="None",
                markersize=7,
                label="Item in world",
            ),
        ]

        self.ax.legend(handles=legend_items, loc="upper right")

        for point in self.calibration.get("points_used", []):
            row = point["grid_row"]
            col = point["grid_col"]
            label = point.get("label", "")

            self.ax.plot(col, row, marker="o", color="blue", markersize=4)
            self.ax.text(
                col + 0.2,
                row + 0.2,
                label,
                color="blue",
                fontsize=7,
                zorder=3,
            )





    def create_item_artists(self):
        """
        Create one hidden marker/text pair for every scenario item entry.
        They are moved/shown/hidden by refresh_items().
        """
        for entry in range(ITEM_FIRST_ENTRY, ITEM_LAST_ENTRY + 1):
            (marker,) = self.ax.plot(
                [],
                [],
                marker="D",
                markersize=7,
                markerfacecolor=ITEM_COLOR,
                markeredgecolor=ITEM_EDGE_COLOR,
                markeredgewidth=1.0,
                linestyle="None",
                zorder=10,
            )

            text = self.ax.text(
                0,
                0,
                "",
                color=ITEM_EDGE_COLOR,
                fontsize=6.2,
                fontweight="bold",
                zorder=11,
                bbox={
                    "facecolor": ITEM_COLOR,
                    "edgecolor": ITEM_EDGE_COLOR,
                    "alpha": 0.78,
                    "pad": 0.8,
                },
            )

            self.item_artists[entry] = {
                "marker": marker,
                "text": text,
            }

    @staticmethod
    def item_coordinates_are_usable(pos_a, pos_b):
        return (
            math.isfinite(pos_a)
            and math.isfinite(pos_b)
            and not (abs(pos_a) <= 1e-6 and abs(pos_b) <= 1e-6)
        )

    def item_is_inside_grid(self, pos_a, pos_b):
        row_f, col_f = self.calibrator.world_to_grid_float(pos_a, pos_b)
        return (
            -0.5 <= row_f <= self.grid_height - 0.5
            and -0.5 <= col_f <= self.grid_width - 0.5
        )

    def hide_item_artist(self, entry):
        artists = self.item_artists[entry]
        artists["marker"].set_data([], [])
        artists["text"].set_text("")

    def refresh_items(self, verbose=False):
        """
        Re-read every item record.

        Rules:
        - collected == 1 -> hide it
        - collected == 0 -> use live +0x04/+0x0C coordinates
        - if primary coordinates are unusable, fall back to +0x2C/+0x34
        - only show items whose current coordinates fall inside the Near-Zoo grid
        """
        visible_count = 0
        entry_mismatch_count = 0
        coordinate_copy_mismatch_count = 0

        if verbose:
            print("Wild Things (Easy) live item scan:")

        for expected_entry in range(ITEM_FIRST_ENTRY, ITEM_LAST_ENTRY + 1):
            item = read_item_record(self.pcsx2_interface, expected_entry)
            self.items[expected_entry] = item

            if item["entry"] != expected_entry:
                entry_mismatch_count += 1


            if item["collected"] != 0:
                self.hide_item_artist(expected_entry)
                continue

            primary_ok = self.item_coordinates_are_usable(
                item["pos_a"],
                item["pos_b"],
            )
            copy_ok = self.item_coordinates_are_usable(
                item["pos_a_copy"],
                item["pos_b_copy"],
            )

            if primary_ok:
                plot_a = item["pos_a"]
                plot_b = item["pos_b"]
                coordinate_source = "primary"
            elif copy_ok:
                plot_a = item["pos_a_copy"]
                plot_b = item["pos_b_copy"]
                coordinate_source = "copy"
            else:
                self.hide_item_artist(expected_entry)
                continue

            if primary_ok and copy_ok and not (
                math.isclose(item["pos_a"], item["pos_a_copy"], abs_tol=1e-4)
                and math.isclose(item["pos_b"], item["pos_b_copy"], abs_tol=1e-4)
            ):
                coordinate_copy_mismatch_count += 1

            if not self.item_is_inside_grid(plot_a, plot_b):
                self.hide_item_artist(expected_entry)
                continue

            row_f, col_f = self.calibrator.world_to_grid_float(plot_a, plot_b)

            artists = self.item_artists[expected_entry]
            marker = artists["marker"]
            text = artists["text"]

            marker.set_data([col_f], [row_f])


            label = (
                f"{expected_entry:02X} {item['name']}\n"
                f"A={plot_a:.0f}  B={plot_b:.0f}"
            )

            text.set_position((col_f + 0.28, row_f - 0.28))
            text.set_text(label)

            visible_count += 1

            if verbose:
                print(
                    f"  0x{expected_entry:02X} {item['name']:<28} "
                    f"grid≈({row_f:6.2f},{col_f:6.2f}) "
                    f"world=({plot_a:10.3f},{plot_b:10.3f}) "
                    f"collected={item['collected']} "
                    f"coords={coordinate_source}"
                )

        if verbose:
            print(
                f"Item scan complete: visible={visible_count}, "
                f"entry mismatches={entry_mismatch_count}, "
                f"coordinate-copy mismatches={coordinate_copy_mismatch_count}"
            )

        return visible_count





    @staticmethod
    def enemy_coordinates_are_zero(pos_a, pos_b, epsilon=1e-6):
        return abs(pos_a) <= epsilon and abs(pos_b) <= epsilon

    def create_enemy_artists(self, enemy_id):
        (marker,) = self.ax.plot(
            [],
            [],
            marker="x",
            markersize=12,
            markeredgewidth=2.5,
            color="red",
            linestyle="None",
            zorder=6,
        )

        text = self.ax.text(
            0,
            0,
            "",
            color="red",
            fontsize=7,
            fontweight="bold",
            zorder=7,
        )

        self.enemy_artists[enemy_id] = {
            "marker": marker,
            "text": text,
        }

    def ensure_enemy(self, enemy_id, enemy_type, pos_a=None, pos_b=None):
        if enemy_id not in self.enemies:
            self.enemies[enemy_id] = {
                "coord_a": 0.0 if pos_a is None else pos_a,
                "coord_b": 0.0 if pos_b is None else pos_b,
                "active": False,
                "type": enemy_type,
            }

            self.create_enemy_artists(enemy_id)

            print(
                f"\nAdded enemy actor ID {enemy_id}: "
                f"type={enemy_type_label(enemy_type)}"
            )

        return self.enemies[enemy_id]

    def mark_enemy_inactive(self, enemy_id):
        if enemy_id is None or enemy_id not in self.enemies:
            return
        self.enemies[enemy_id]["active"] = False

    def mark_all_except_inactive(self, active_enemy_id):
        for enemy_id, enemy in self.enemies.items():
            enemy["active"] = enemy_id == active_enemy_id

    def remove_enemy(self, enemy_id):
        if enemy_id is None or enemy_id not in self.enemies:
            return False

        self.enemies.pop(enemy_id)
        artists = self.enemy_artists.pop(enemy_id, None)

        if artists is not None:
            artists["marker"].remove()
            artists["text"].remove()

        if self.current_enemy_id == enemy_id:
            self.current_enemy_id = None

        print(f"\nRemoved enemy actor ID {enemy_id}: observed health=-1.")
        return True

    def report_type_mismatch(self, enemy_type, enemy_type_copy):
        mismatch = (enemy_type, enemy_type_copy)

        if enemy_type == enemy_type_copy:
            self.last_type_mismatch = None
            return

        if mismatch != self.last_type_mismatch:
            print(
                "\nWARNING: enemy type bytes disagree: "
                f"primary=0x{enemy_type:02X}, copy=0x{enemy_type_copy:02X}"
            )
            self.last_type_mismatch = mismatch

    def observe_enemy_slot(self, state):
        actor_id = state["actor_id"]
        enemy_type = state["type"]
        enemy_type_copy = state["type_copy"]
        pos_a = state["pos_a"]
        pos_b = state["pos_b"]
        health = state["health"]

        self.report_type_mismatch(enemy_type, enemy_type_copy)
        coordinates_are_zero = self.enemy_coordinates_are_zero(pos_a, pos_b)

        if health == -1:
            dead_id = actor_id if actor_id != 0 else self.current_enemy_id

            if dead_id is None:
                return "dead-unmatched"

            self.remove_enemy(dead_id)
            return f"ID{dead_id}-removed"

        if actor_id == 0:
            previous_id = self.current_enemy_id
            self.mark_enemy_inactive(previous_id)
            self.current_enemy_id = None

            if previous_id is None:
                return "slot-empty"

            return f"ID{previous_id}-inactive"

        if self.current_enemy_id is not None and self.current_enemy_id != actor_id:
            self.mark_enemy_inactive(self.current_enemy_id)

        existing = self.enemies.get(actor_id)
        effective_type = enemy_type

        if enemy_type == 0 and existing is not None:
            effective_type = existing["type"]

        enemy = self.ensure_enemy(
            actor_id,
            effective_type,
            None if coordinates_are_zero else pos_a,
            None if coordinates_are_zero else pos_b,
        )

        enemy["type"] = effective_type

        if coordinates_are_zero:
            enemy["active"] = False
            self.current_enemy_id = None
            return f"ID{actor_id}-zero/inactive"

        enemy["coord_a"] = pos_a
        enemy["coord_b"] = pos_b

        self.mark_all_except_inactive(actor_id)
        self.current_enemy_id = actor_id

        return f"ID{actor_id}-active"

    def refresh_enemy_artists(self):
        for enemy_id, enemy in self.enemies.items():
            artists = self.enemy_artists[enemy_id]
            marker = artists["marker"]
            text = artists["text"]

            pos_a = enemy["coord_a"]
            pos_b = enemy["coord_b"]
            active = enemy["active"]
            enemy_type = enemy["type"]

            if self.enemy_coordinates_are_zero(pos_a, pos_b):
                marker.set_data([], [])
                text.set_text("")
                continue

            row, col, _, _ = self.calibrator.world_to_grid(pos_a, pos_b)
            marker.set_data([col], [row])
            text.set_position((col + 0.35, row - 0.35))

            label = f"ID={enemy_id} T={enemy_type_label(enemy_type)}"

            if active:
                marker.set_color("red")
                marker.set_alpha(1.0)
                marker.set_markersize(14)
                marker.set_markeredgewidth(3.0)

                text.set_color("red")
                text.set_alpha(1.0)
                text.set_text(label)
            else:
                marker.set_color("#8B3A3A")
                marker.set_alpha(0.35)
                marker.set_markersize(10)
                marker.set_markeredgewidth(2.0)

                text.set_color("#8B3A3A")
                text.set_alpha(0.45)
                text.set_text(f"{label} inactive")

    def registry_summary(self):
        active_count = sum(enemy["active"] for enemy in self.enemies.values())
        inactive_count = len(self.enemies) - active_count
        return active_count, inactive_count





    def on_timer(self):
        try:

            alyssa_a, alyssa_b = read_current_position(self.pcsx2_interface)

            alyssa_row, alyssa_col, _, _ = self.calibrator.world_to_grid(
                alyssa_a,
                alyssa_b,
            )

            alyssa_cell_type = int(self.grid[alyssa_row, alyssa_col])

            self.alyssa_marker.set_data([alyssa_col], [alyssa_row])
            self.alyssa_text.set_position((alyssa_col + 0.4, alyssa_row + 0.4))
            self.alyssa_text.set_text(f"A ({alyssa_row},{alyssa_col})")


            visible_items = self.refresh_items(verbose=False)


            enemy_state = read_enemy_state(self.pcsx2_interface)
            event = self.observe_enemy_slot(enemy_state)
            self.refresh_enemy_artists()

            active_count, inactive_count = self.registry_summary()

            print(
                f"\rAlyssa a={alyssa_a:10.3f} b={alyssa_b:10.3f} | "
                f"grid=({alyssa_row:2d},{alyssa_col:2d}) "
                f"cell={alyssa_cell_type} | "
                f"items={visible_items:2d} | "
                f"Enemy ID={enemy_state['actor_id']:3d} "
                f"type=0x{enemy_state['type']:02X}/0x{enemy_state['type_copy']:02X} "
                f"a={enemy_state['pos_a']:10.3f} "
                f"b={enemy_state['pos_b']:10.3f} "
                f"health={enemy_state['health']:5d} event={event:<22} | "
                f"registry={len(self.enemies):2d} "
                f"active={active_count:1d} inactive={inactive_count:2d}",
                end="",
                flush=True,
            )

            self.fig.canvas.draw_idle()

        except Exception as error:
            print(f"\nLive validation error: {error}")

        return True






def main():
    args = parse_args()

    grid = load_grid(args.grid_file)
    calibration = load_calibration(args.calibration_file)
    calibrator = MapCalibrator(calibration)

    print()
    print("Loaded files:")
    print(f"  grid_file        = {args.grid_file}")
    print(f"  calibration_file = {args.calibration_file}")
    print()

    print_fit_residuals(calibrator, calibration)

    pcsx2_interface = setup_pcsx2_interface(args.dll_dir)

    print("Connecting to PCSX2...")
    pcsx2_interface.connect()

    if not pcsx2_interface.is_connected():
        print("Failed to connect to PCSX2 IPC.")
        return

    print("Connected.")
    print()
    print("Live item rules:")
    print("  Coord A        = item_addr + 0x04")
    print("  Coord B        = item_addr + 0x0C")
    print("  Collected flag = item_addr + 0x24")
    print("  collected=0 -> show item at current coordinates")
    print("  collected=1 -> hide item from world map")
    print()
    print("Items are bright cyan and show:")
    print("  CODE NAME")
    print("  A=<current world Coord A> B=<current world Coord B>")
    print()
    print("Close the window or press Ctrl+C in the terminal to stop.")
    print()

    LiveCalibrationViewer(
        pcsx2_interface=pcsx2_interface,
        grid=grid,
        calibration=calibration,
    )

    plt.show()


if __name__ == "__main__":
    main()
