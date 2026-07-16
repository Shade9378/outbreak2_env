import numpy as np
from PIL import Image
import json

# Semantic cell types
FLOOR = 0
WALL = 1
DOOR = 2


def classify_pixel(r, g, b):
    """
    Return semantic class for one RGB pixel.
    """

    # Orange/yellow doors
    if r > 150 and g > 100 and b < 120:
        return DOOR

    # Green floor
    if g > 70 and g > r + 20 and g > b + 20:
        return FLOOR

    return WALL


def generate_semantic_grid(
    image_path,
    grid_width=32,
    grid_height=32,
    floor_threshold=0.35,
    door_threshold=0.01,
):
    img = Image.open(image_path).convert("RGB")
    pixels = np.array(img)

    img_height, img_width, _ = pixels.shape

    grid = np.ones((grid_height, grid_width), dtype=int)

    cell_w = img_width / grid_width
    cell_h = img_height / grid_height

    for row in range(grid_height):
        for col in range(grid_width):
            x0 = int(col * cell_w)
            x1 = int((col + 1) * cell_w)
            y0 = int(row * cell_h)
            y1 = int((row + 1) * cell_h)

            cell = pixels[y0:y1, x0:x1]

            if cell.size == 0:
                continue

            total_pixels = cell.shape[0] * cell.shape[1]

            floor_count = 0
            door_count = 0

            for y in range(cell.shape[0]):
                for x in range(cell.shape[1]):
                    r, g, b = cell[y, x]
                    cls = classify_pixel(r, g, b)

                    if cls == FLOOR:
                        floor_count += 1
                    elif cls == DOOR:
                        door_count += 1

            floor_ratio = floor_count / total_pixels
            door_ratio = door_count / total_pixels

            # Door gets priority because doors are thin/small.
            if door_ratio >= door_threshold:
                grid[row, col] = DOOR
            elif floor_ratio >= floor_threshold:
                grid[row, col] = FLOOR
            else:
                grid[row, col] = WALL

    return grid


def save_grid_rows_one_line(grid_list, output_filename):
    with open(output_filename, "w") as outfile:
        outfile.write("[\n")

        for i, row in enumerate(grid_list):
            row_text = json.dumps(row)

            if i < len(grid_list) - 1:
                outfile.write(f"  {row_text},\n")
            else:
                outfile.write(f"  {row_text}\n")

        outfile.write("]\n")


if __name__ == "__main__":
    map_file = r"data\maps\1_wild_things\1_near_zoo.png"

    semantic_grid = generate_semantic_grid(
        map_file,
        grid_width=64,
        grid_height=64,
        floor_threshold=0.35,
        door_threshold=0.01,
    )

    grid_list = semantic_grid.tolist()

    output_filename = "near_zoo_grid.json"
    save_grid_rows_one_line(grid_list, output_filename)

    unique, counts = np.unique(semantic_grid, return_counts=True)
    print("Cell counts:", dict(zip(unique.tolist(), counts.tolist())))

    print(f"Success! Semantic grid map saved to {output_filename}")