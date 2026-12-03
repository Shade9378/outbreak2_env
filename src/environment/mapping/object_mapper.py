r"""
General-purpose object mapper for a calibrated Resident Evil Outbreak semantic grid.

Usage:

python src\environment\mapping\object_mapper.py data\gridmaps\1_wild_things\1_near_zoo_grid.json data\calibrations\1_wild_things\near_zoo_calibration.json data\objects\1_wild_things\near_zoo_objects.json

This script:
  1. Loads the semantic grid.
  2. Loads the fitted calibration.
  3. Reads Alyssa's live memory position from PCSX2.
  4. Converts pos_a/pos_b -> grid row/col.
  5. Shows a live red X on the grid.
  6. Lets you map arbitrary named objects by clicking one grid cell.
  7. Lets you map multi-cell objects by click-dragging across grid cells.
  8. Lets you record Alyssa's current calibrated position as an object with the e key.

Controls:
  click                 = save clicked grid cell as an object
  click + drag          = save rectangular grid-cell region as one object
  e                     = save current Alyssa calibrated position as an object
  u                     = undo last object
  q                     = save and quit

Output:
  A JSON file with an "objects" list. Single-cell and multi-cell objects both include
  a "cells" list so the environment can load them uniformly.
"""

import argparse
import json
import os
import struct
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch, Rectangle


PLAYER_POS_A_ADDR = 0x004C5E48
PLAYER_POS_B_ADDR = 0x004C5E50

DEFAULT_DLL_DIR = r"C:\msys64\ucrt64\bin"
POLL_INTERVAL_MS = 250






def parse_args():
    parser = argparse.ArgumentParser(
        description="Map arbitrary objects on a calibrated semantic grid."
    )

    parser.add_argument(
        "grid_file",
        help="Semantic grid JSON file.",
    )

    parser.add_argument(
        "calibration_file",
        help="Fitted calibration JSON file.",
    )

    parser.add_argument(
        "output_file",
        help="Output JSON file for logged objects.",
    )

    parser.add_argument(
        "--append",
        action="store_true",
        help="Append to an existing object file instead of starting fresh.",
    )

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


def load_calibration(calibration_file):
    with open(calibration_file, "r", encoding="utf-8") as f:
        calibration = json.load(f)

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

        row = int(round(row_float))
        col = int(round(col_float))

        row = clamp(row, 0, self.grid_height - 1)
        col = clamp(col, 0, self.grid_width - 1)

        return row, col, row_float, col_float


def load_existing_objects(output_file):
    path = Path(output_file)

    if not path.exists():
        return []

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        return data

    if isinstance(data, dict):

        if "objects" in data:
            return data["objects"]


        if "items" in data:
            return data["items"]

    raise ValueError(f"Unsupported object JSON format in {output_file}")


def save_objects(output_file, grid_file, calibration_file, objects):
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "schema_version": 1,
        "description": (
            "Manually logged map objects using direct grid clicks, "
            "click-drag rectangular selections, or live Alyssa position."
        ),
        "grid_file": str(grid_file),
        "calibration_file": str(calibration_file),
        "objects": objects,
    }

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\nSaved {len(objects)} object(s) to {output_path}")






def prompt_object_name(default_name=""):
    import tkinter as tk

    result = {"name": None}

    root = tk.Tk()
    root.withdraw()

    dialog = tk.Toplevel(root)
    dialog.title("Save object")
    dialog.geometry("360x120")
    dialog.resizable(False, False)

    dialog.grab_set()
    dialog.focus_force()

    label = tk.Label(dialog, text="Object name:")
    label.pack(padx=12, pady=(12, 4), anchor="w")

    entry = tk.Entry(dialog, width=42)
    entry.pack(padx=12, pady=4, fill="x")
    entry.insert(0, default_name)
    entry.focus_set()

    button_frame = tk.Frame(dialog)
    button_frame.pack(padx=12, pady=10, anchor="e")

    def save_and_close():
        name = entry.get().strip()
        if name:
            result["name"] = name
        dialog.destroy()

    def cancel_and_close():
        result["name"] = None
        dialog.destroy()

    save_button = tk.Button(button_frame, text="Save", command=save_and_close)
    save_button.pack(side="left", padx=(0, 8))

    cancel_button = tk.Button(button_frame, text="Cancel", command=cancel_and_close)
    cancel_button.pack(side="left")

    entry.bind("<Return>", lambda event: save_and_close())
    dialog.protocol("WM_DELETE_WINDOW", cancel_and_close)

    root.wait_window(dialog)
    root.destroy()

    return result["name"]






class ObjectMapper:
    def __init__(
        self,
        pcsx2_interface,
        grid,
        calibration,
        grid_file,
        calibration_file,
        output_file,
        initial_objects,
    ):
        self.pcsx2_interface = pcsx2_interface
        self.grid = grid
        self.calibration = calibration
        self.calibrator = MapCalibrator(calibration)

        self.grid_file = grid_file
        self.calibration_file = calibration_file
        self.output_file = output_file

        self.objects = list(initial_objects)
        self.object_artists = []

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

        self.last_live_state = None
        self.drag_start_cell = None
        self.drag_current_cell = None
        self.is_dragging = False

        self.fig, self.ax = plt.subplots(figsize=(9, 9))

        self.cmap = ListedColormap(
            [
                "#9be28f",
                "#303030",
                "#f2a93b",
            ]
        )
        self.norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], self.cmap.N)

        self.draw_static_grid()
        self.draw_existing_objects()

        self.live_marker, = self.ax.plot(
            [],
            [],
            marker="x",
            markersize=14,
            markeredgewidth=3,
            color="red",
            linestyle="None",
            label="live Alyssa position",
        )

        self.live_text = self.ax.text(
            0,
            0,
            "",
            color="red",
            fontsize=8,
            fontweight="bold",
        )

        self.drag_preview = Rectangle(
            (0, 0),
            0,
            0,
            fill=False,
            edgecolor="purple",
            linewidth=2,
            linestyle="--",
            visible=False,
        )
        self.ax.add_patch(self.drag_preview)

        self.fig.canvas.mpl_connect("key_press_event", self.on_key_press)
        self.fig.canvas.mpl_connect("button_press_event", self.on_mouse_press)
        self.fig.canvas.mpl_connect("motion_notify_event", self.on_mouse_motion)
        self.fig.canvas.mpl_connect("button_release_event", self.on_mouse_release)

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
            "Object Mapper\n"
            "click = object cell | click-drag = object region | "
            "e = live Alyssa object | u = undo | q = save quit"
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
            Patch(facecolor="blue", edgecolor="black", label="mapped object"),
            Patch(facecolor="none", edgecolor="purple", label="drag selection"),
        ]

        self.ax.legend(handles=legend_items, loc="upper right")

    def draw_existing_objects(self):
        for obj in self.objects:
            self.draw_object_artist(obj)

    def draw_object_artist(self, obj):
        artists = []
        name = obj.get("name", "object")

        cells = obj.get("cells")
        if not cells:
            if "grid_row" in obj and "grid_col" in obj:
                cells = [
                    {
                        "grid_row": obj["grid_row"],
                        "grid_col": obj["grid_col"],
                        "cell_type": obj.get("cell_type"),
                    }
                ]
            else:
                cells = []

        if not cells:
            return

        rows = [cell["grid_row"] for cell in cells]
        cols = [cell["grid_col"] for cell in cells]

        if len(cells) == 1:
            marker, = self.ax.plot(
                cols[0],
                rows[0],
                marker="o",
                color="blue",
                markersize=6,
                linestyle="None",
            )
            artists.append(marker)
        else:
            marker, = self.ax.plot(
                cols,
                rows,
                marker="s",
                color="blue",
                markersize=5,
                linestyle="None",
                alpha=0.65,
            )
            artists.append(marker)

        label_row = min(rows)
        label_col = min(cols)
        text = self.ax.text(
            label_col + 0.25,
            label_row + 0.25,
            name,
            color="blue",
            fontsize=8,
            fontweight="bold",
        )
        artists.append(text)

        self.object_artists.append(artists)

    def get_live_state(self):
        pos_a, pos_b = read_current_position(self.pcsx2_interface)
        row, col, row_float, col_float = self.calibrator.world_to_grid(pos_a, pos_b)
        cell_type = int(self.grid[row, col])

        return {
            "pos_a": pos_a,
            "pos_b": pos_b,
            "grid_row": row,
            "grid_col": col,
            "row_float": row_float,
            "col_float": col_float,
            "cell_type": cell_type,
        }

    def on_timer(self):
        try:
            state = self.get_live_state()
            self.last_live_state = state

            row = state["grid_row"]
            col = state["grid_col"]

            self.live_marker.set_data([col], [row])
            self.live_text.set_position((col + 0.4, row + 0.4))
            self.live_text.set_text(f"({row},{col})")

            drag_status = "none"
            if self.is_dragging and self.drag_start_cell and self.drag_current_cell:
                drag_status = f"{self.drag_start_cell}->{self.drag_current_cell}"

            print(
                f"\rpos_a={state['pos_a']:10.3f} | pos_b={state['pos_b']:10.3f} | "
                f"row={row:2d} col={col:2d} | "
                f"row_f={state['row_float']:7.2f} col_f={state['col_float']:7.2f} | "
                f"cell={state['cell_type']} | objects={len(self.objects)} | drag={drag_status}",
                end="",
                flush=True,
            )

            self.fig.canvas.draw_idle()

        except Exception as e:
            print(f"\nLive object mapper error: {e}")

        return True

    def on_key_press(self, event):
        if event.key == "e":
            self.add_object_at_current_position()

        elif event.key == "u":
            self.undo_last_object()

        elif event.key == "q":
            self.save_and_quit()

    def event_to_cell(self, event):
        if event.inaxes != self.ax:
            return None

        if event.xdata is None or event.ydata is None:
            return None

        col = int(round(event.xdata))
        row = int(round(event.ydata))

        if not (0 <= row < self.grid_height and 0 <= col < self.grid_width):
            return None

        return row, col

    def on_mouse_press(self, event):
        if event.button != 1:
            return

        cell = self.event_to_cell(event)
        if cell is None:
            return

        self.drag_start_cell = cell
        self.drag_current_cell = cell
        self.is_dragging = True
        self.update_drag_preview()

    def on_mouse_motion(self, event):
        if not self.is_dragging:
            return

        cell = self.event_to_cell(event)
        if cell is None:
            return

        self.drag_current_cell = cell
        self.update_drag_preview()

    def on_mouse_release(self, event):
        if event.button != 1:
            return

        if not self.is_dragging or self.drag_start_cell is None:
            return

        end_cell = self.event_to_cell(event)
        if end_cell is None:
            end_cell = self.drag_current_cell

        start_cell = self.drag_start_cell

        self.is_dragging = False
        self.drag_start_cell = None
        self.drag_current_cell = None
        self.clear_drag_preview()

        if end_cell is None:
            return

        cells = self.cells_from_rectangle(start_cell, end_cell)
        self.add_object_at_cells(cells)

    def update_drag_preview(self):
        if not self.drag_start_cell or not self.drag_current_cell:
            self.clear_drag_preview()
            return

        start_row, start_col = self.drag_start_cell
        end_row, end_col = self.drag_current_cell

        min_row = min(start_row, end_row)
        max_row = max(start_row, end_row)
        min_col = min(start_col, end_col)
        max_col = max(start_col, end_col)

        self.drag_preview.set_xy((min_col - 0.5, min_row - 0.5))
        self.drag_preview.set_width(max_col - min_col + 1)
        self.drag_preview.set_height(max_row - min_row + 1)
        self.drag_preview.set_visible(True)
        self.fig.canvas.draw_idle()

    def clear_drag_preview(self):
        self.drag_preview.set_visible(False)
        self.fig.canvas.draw_idle()

    def cells_from_rectangle(self, start_cell, end_cell):
        start_row, start_col = start_cell
        end_row, end_col = end_cell

        min_row = min(start_row, end_row)
        max_row = max(start_row, end_row)
        min_col = min(start_col, end_col)
        max_col = max(start_col, end_col)

        cells = []
        for row in range(min_row, max_row + 1):
            for col in range(min_col, max_col + 1):
                cells.append(
                    {
                        "grid_row": row,
                        "grid_col": col,
                        "cell_type": int(self.grid[row, col]),
                    }
                )

        return cells

    def make_bbox(self, cells):
        rows = [cell["grid_row"] for cell in cells]
        cols = [cell["grid_col"] for cell in cells]

        return {
            "min_row": min(rows),
            "max_row": max(rows),
            "min_col": min(cols),
            "max_col": max(cols),
        }

    def add_object_at_cells(self, cells):
        if not cells:
            return

        default_name = f"object_{len(self.objects) + 1}"
        name = prompt_object_name(default_name=default_name)

        if not name:
            print("\nObject save cancelled.")
            return

        bbox = self.make_bbox(cells)
        source = (
            "manual_grid_click_object_mapper"
            if len(cells) == 1
            else "manual_grid_drag_object_mapper"
        )



        obj = {
            "name": name,
            "pos_a": None,
            "pos_b": None,
            "grid_row": bbox["min_row"],
            "grid_col": bbox["min_col"],
            "row_float": None,
            "col_float": None,
            "cell_type": cells[0]["cell_type"] if len(cells) == 1 else None,
            "cells": cells,
            "bbox": bbox,
            "source": source,
        }

        self.objects.append(obj)
        self.draw_object_artist(obj)

        if len(cells) == 1:
            cell = cells[0]
            print(
                f"\nAdded object: {name} | "
                f"grid=({cell['grid_row']},{cell['grid_col']}) | "
                f"cell={cell['cell_type']}"
            )
        else:
            print(
                f"\nAdded object region: {name} | "
                f"cells={len(cells)} | "
                f"bbox=(rows {bbox['min_row']}..{bbox['max_row']}, "
                f"cols {bbox['min_col']}..{bbox['max_col']})"
            )


        save_objects(
            self.output_file,
            self.grid_file,
            self.calibration_file,
            self.objects,
        )

        self.fig.canvas.draw_idle()

    def add_object_at_current_position(self):
        try:
            state = self.get_live_state()
        except Exception as e:
            print(f"\nCould not read current position: {e}")
            return

        default_name = f"object_{len(self.objects) + 1}"
        name = prompt_object_name(default_name=default_name)

        if not name:
            print("\nObject save cancelled.")
            return

        cell = {
            "grid_row": state["grid_row"],
            "grid_col": state["grid_col"],
            "cell_type": state["cell_type"],
        }

        obj = {
            "name": name,
            "pos_a": state["pos_a"],
            "pos_b": state["pos_b"],
            "grid_row": state["grid_row"],
            "grid_col": state["grid_col"],
            "row_float": state["row_float"],
            "col_float": state["col_float"],
            "cell_type": state["cell_type"],
            "cells": [cell],
            "bbox": self.make_bbox([cell]),
            "source": "manual_live_object_mapper",
        }

        self.objects.append(obj)
        self.draw_object_artist(obj)

        print(
            f"\nAdded live object: {name} | "
            f"pos_a={state['pos_a']:.3f}, pos_b={state['pos_b']:.3f} | "
            f"grid=({state['grid_row']},{state['grid_col']})"
        )


        save_objects(
            self.output_file,
            self.grid_file,
            self.calibration_file,
            self.objects,
        )

        self.fig.canvas.draw_idle()

    def undo_last_object(self):
        if not self.objects:
            print("\nNo object to undo.")
            return

        removed_object = self.objects.pop()

        if self.object_artists:
            artists = self.object_artists.pop()
            for artist in artists:
                artist.remove()

        print(f"\nUndid object: {removed_object.get('name', 'object')}")

        save_objects(
            self.output_file,
            self.grid_file,
            self.calibration_file,
            self.objects,
        )

        self.fig.canvas.draw_idle()

    def save_and_quit(self):
        save_objects(
            self.output_file,
            self.grid_file,
            self.calibration_file,
            self.objects,
        )

        print("\nSave complete. Closing viewer.")
        plt.close(self.fig)






def main():
    args = parse_args()

    grid = load_grid(args.grid_file)
    calibration = load_calibration(args.calibration_file)

    if args.append:
        initial_objects = load_existing_objects(args.output_file)
    else:
        initial_objects = []

    print()
    print("Loaded files:")
    print(f"  grid_file        = {args.grid_file}")
    print(f"  calibration_file = {args.calibration_file}")
    print(f"  output_file      = {args.output_file}")
    print()
    print("Controls:")
    print("  click        = manually save clicked grid cell as an object")
    print("  click + drag = manually save selected grid-cell rectangle as one object")
    print("  e            = save current Alyssa calibrated position as an object")
    print("  u            = undo last object")
    print("  q            = save and quit")
    print()

    pcsx2_interface = setup_pcsx2_interface(args.dll_dir)

    print("Connecting to PCSX2...")
    pcsx2_interface.connect()

    if not pcsx2_interface.is_connected():
        print("Failed to connect to PCSX2 IPC.")
        return

    print("Connected.")
    print()
    print("Use e to record Alyssa's current calibrated position.")
    print("Click one cell to manually record a single-cell object.")
    print("Click and drag to manually record a multi-cell object/obstacle/region.")
    print()

    ObjectMapper(
        pcsx2_interface=pcsx2_interface,
        grid=grid,
        calibration=calibration,
        grid_file=args.grid_file,
        calibration_file=args.calibration_file,
        output_file=args.output_file,
        initial_objects=initial_objects,
    )

    plt.show()


if __name__ == "__main__":
    main()