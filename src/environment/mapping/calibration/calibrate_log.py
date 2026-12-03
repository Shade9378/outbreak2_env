"""
Usage:

python src\\environment\\mapping\\calibration\\calibrate_log.py data\\gridmaps\\1_wild_things\\1_near_zoo_grid.json data\\calibrations\\1_wild_things\\near_zoo_calibration_points.json

With append:

python src\\environment\\mapping\\calibration\\calibrate_log.py data\\gridmaps\\1_wild_things\\1_near_zoo_grid.json data\\calibrations\\1_wild_things\\near_zoo_calibration_points.json --append
"""

import argparse
import json
import os
import struct
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch



PLAYER_POS_A_ADDR = 0x004C5E48
PLAYER_POS_B_ADDR = 0x004C5E50

DEFAULT_DLL_DIR = r"C:\msys64\ucrt64\bin"
POLL_INTERVAL = 0.10


def parse_args():
    parser = argparse.ArgumentParser(
        description="Log calibration points by clicking cells on the semantic grid map."
    )

    parser.add_argument(
        "grid_file",
        help="Semantic grid JSON file, e.g. data/gridmaps/1_wild_things/1_near_zoo_grid.json.",
    )

    parser.add_argument(
        "output_file",
        help="Output calibration points JSON file.",
    )

    parser.add_argument(
        "--dll-dir",
        default=DEFAULT_DLL_DIR,
        help=f"Directory containing required MSYS2 DLLs. Default: {DEFAULT_DLL_DIR}",
    )

    parser.add_argument(
        "--append",
        action="store_true",
        help="Append to existing calibration points instead of overwriting.",
    )

    return parser.parse_args()


def setup_pcsx2_interface(dll_dir):
    if dll_dir:
        os.add_dll_directory(dll_dir)

    import pcsx2_interface

    return pcsx2_interface


def read_u32(pcsx2_interface, address: int) -> int:
    return pcsx2_interface.read_int32(address) & 0xFFFFFFFF


def read_float32(pcsx2_interface, address: int) -> float:
    raw = read_u32(pcsx2_interface, address)
    return struct.unpack("<f", struct.pack("<I", raw))[0]


def read_current_position(pcsx2_interface):
    pos_a = read_float32(pcsx2_interface, PLAYER_POS_A_ADDR)
    pos_b = read_float32(pcsx2_interface, PLAYER_POS_B_ADDR)
    return pos_a, pos_b


def load_grid(grid_file):
    with open(grid_file, "r", encoding="utf-8") as f:
        data = json.load(f)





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


def load_existing_points(output_file):
    path = Path(output_file)

    if not path.exists():
        return []

    with open(path, "r", encoding="utf-8") as f:
        points = json.load(f)

    if not isinstance(points, list):
        raise ValueError("Existing calibration file must contain a JSON list.")

    return points


def save_points(points, output_file):
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(points, f, indent=4)


class GridCalibrationLogger:
    def __init__(
        self,
        pcsx2_interface,
        grid_file,
        output_file,
        append,
    ):
        self.pcsx2_interface = pcsx2_interface
        self.grid_file = grid_file
        self.output_file = output_file

        self.grid = load_grid(grid_file)
        self.grid_height, self.grid_width = self.grid.shape

        if append:
            self.points = load_existing_points(output_file)
        else:
            self.points = []

        self.pending_position = None
        self.pending_label = None

        self.fig, self.ax = plt.subplots(figsize=(9, 9))

        self.cmap = ListedColormap(
            [
                "#9be28f",
                "#303030",
                "#f2a93b",
            ]
        )
        self.norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], self.cmap.N)

        self.draw_grid()

        self.fig.canvas.mpl_connect("key_press_event", self.on_key_press)
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)

        self.timer = self.fig.canvas.new_timer(interval=int(POLL_INTERVAL * 1000))
        self.timer.add_callback(self.on_timer)
        self.timer.start()

    def title_text(self):
        if self.pending_label is None:
            pending_text = "Pending: none"
        else:
            pending_text = f"Pending: {self.pending_label}"

        return (
            "Semantic Grid Calibration Logger\n"
            "e = snapshot | click = save to cell | x/esc = cancel pending | "
            "u = undo last saved | q = save and quit\n"
            f"Grid: {self.grid_width}x{self.grid_height} | "
            f"Saved: {len(self.points)} | {pending_text}"
        )

    def draw_grid(self):
        self.ax.clear()

        self.ax.imshow(
            self.grid,
            cmap=self.cmap,
            norm=self.norm,
            origin="upper",
            interpolation="nearest",
        )

        self.ax.set_title(self.title_text())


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
        ]
        self.ax.legend(handles=legend_items, loc="upper right")

        for point in self.points:
            row = point["grid_row"]
            col = point["grid_col"]
            label = point.get("label", "")

            self.ax.plot(col, row, marker="o", color="red")
            self.ax.text(col + 0.2, row + 0.2, label, color="red", fontsize=8)

        self.fig.canvas.draw_idle()

    def on_timer(self):
        try:
            pos_a, pos_b = read_current_position(self.pcsx2_interface)

            print(
                f"\rLive pos_a={pos_a:12.4f} | pos_b={pos_b:12.4f} | "
                f"saved={len(self.points)}",
                end="",
                flush=True,
            )

        except Exception as e:
            print(f"\nMemory read error: {e}")

        return True

    def on_key_press(self, event):
        if event.key is None:
            return

        key = event.key.lower()

        if key == "e":
            self.snapshot_current_position()

        elif key in {"x", "escape"}:
            self.cancel_pending_point()

        elif key == "u":
            self.undo_last_point()

        elif key == "q":
            self.quit_and_save()

    def snapshot_current_position(self):
        if self.pending_position is not None:
            print()
            print(
                f"Already have a pending point: {self.pending_label}. "
                "Click a cell to save it, or press x/esc to cancel it."
            )
            print()
            return

        try:
            pos_a, pos_b = read_current_position(self.pcsx2_interface)
        except Exception as e:
            print(f"\nCould not read current position: {e}")
            return

        label = f"point_{len(self.points) + 1}"

        self.pending_position = (pos_a, pos_b)
        self.pending_label = label

        print()
        print("Snapshot saved temporarily:")
        print(f"  label = {label}")
        print(f"  pos_a = {pos_a:.4f}")
        print(f"  pos_b = {pos_b:.4f}")
        print("Now click the matching grid cell.")
        print()

        self.draw_grid()

    def cancel_pending_point(self):
        if self.pending_position is None:
            print()
            print("No pending point to cancel.")
            print()
            return

        print()
        print(f"Canceled pending point: {self.pending_label}")
        print()

        self.pending_position = None
        self.pending_label = None

        self.draw_grid()

    def undo_last_point(self):
        if not self.points:
            print()
            print("No saved points to undo.")
            print()
            return

        removed = self.points.pop()
        save_points(self.points, self.output_file)

        print()
        print("Undid last saved calibration point:")
        print(json.dumps(removed, indent=4))
        print()

        self.draw_grid()

    def on_click(self, event):
        if event.inaxes != self.ax:
            return

        if self.pending_position is None:
            print()
            print("No pending position. Press 'e' first, then click a grid cell.")
            print()
            return

        if event.xdata is None or event.ydata is None:
            return

        col = int(round(event.xdata))
        row = int(round(event.ydata))

        if not (0 <= row < self.grid_height and 0 <= col < self.grid_width):
            print()
            print(f"Clicked outside grid: row={row}, col={col}")
            print()
            return

        pos_a, pos_b = self.pending_position
        cell_type = int(self.grid[row, col])

        point = {
            "label": self.pending_label,
            "pos_a": pos_a,
            "pos_b": pos_b,
            "grid_row": row,
            "grid_col": col,
            "cell_type": cell_type,
        }

        self.points.append(point)
        save_points(self.points, self.output_file)

        print()
        print("Saved calibration point:")
        print(json.dumps(point, indent=4))
        print()

        self.pending_position = None
        self.pending_label = None

        self.draw_grid()

    def quit_and_save(self):
        print()
        save_points(self.points, self.output_file)
        print(f"Saved {len(self.points)} points to {self.output_file}")
        plt.close(self.fig)


def main():
    args = parse_args()

    pcsx2_interface = setup_pcsx2_interface(args.dll_dir)

    print("Connecting to PCSX2...")
    pcsx2_interface.connect()

    if not pcsx2_interface.is_connected():
        print("Failed to connect to PCSX2 IPC.")
        return

    print("Connected.")
    print()
    print("Grid calibration settings:")
    print(f"  grid_file   = {args.grid_file}")
    print(f"  output_file = {args.output_file}")
    print(f"  pos_a_addr  = 0x{PLAYER_POS_A_ADDR:08X}")
    print(f"  pos_b_addr  = 0x{PLAYER_POS_B_ADDR:08X}")
    print(f"  append      = {args.append}")
    print()
    print("Controls:")
    print("  e      = snapshot current Alyssa position")
    print("  click  = assign snapshot to clicked grid cell")
    print("  x/esc  = cancel pending snapshot before clicking")
    print("  u      = undo last saved calibration point")
    print("  q      = save and quit")
    print()
    print("Labels are auto-generated as point_1, point_2, ...")
    print()

    GridCalibrationLogger(
        pcsx2_interface=pcsx2_interface,
        grid_file=args.grid_file,
        output_file=args.output_file,
        append=args.append,
    )

    plt.show()


if __name__ == "__main__":
    main()