
import json
import os
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk, ImageDraw

# ==========================================
# VISTARA - F01_S01_V2 Annotation Tool
# ==========================================

IMAGE_ID = "F04_S05_V1"
IMAGE_PATH = "dataset/images/F04/candidates/F04_S05_V1.png"
OUTPUT_PATH = "dataset/annotations/F04/candidates/F04_S05_V1.json"
ANNOTATED_IMAGE_PATH = "dataset/images/F04/candidates/F04_S05_V1_annotated.png"

OBJECT_CLASSES = [
    "gauze_pad",
    "gauze_pad",
    "gauze_pad",
    "bandage_roll",
    "bandage_roll",
    "medical_tape_roll",
    "scissors",
    "forceps"
]



EXPECTED_OBJECTS = len(OBJECT_CLASSES)

# ==========================================
# Check image and prepare folders
# ==========================================

if not os.path.exists(IMAGE_PATH):
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

original_image = Image.open(IMAGE_PATH).convert("RGB")
IMAGE_WIDTH, IMAGE_HEIGHT = original_image.size

MAX_WIDTH = 1000
MAX_HEIGHT = 700

scale = min(
    MAX_WIDTH / IMAGE_WIDTH,
    MAX_HEIGHT / IMAGE_HEIGHT,
    1.0
)

DISPLAY_WIDTH = int(IMAGE_WIDTH * scale)
DISPLAY_HEIGHT = int(IMAGE_HEIGHT * scale)

display_image = original_image.resize(
    (DISPLAY_WIDTH, DISPLAY_HEIGHT)
)

# ==========================================
# Annotation state
# ==========================================

annotations = []
current_index = 0

start_x = None
start_y = None
rectangle_id = None

# ==========================================
# GUI
# ==========================================

root = tk.Tk()
root.title(f"VISTARA - {IMAGE_ID} Annotation")

photo = ImageTk.PhotoImage(display_image)

canvas = tk.Canvas(
    root,
    width=DISPLAY_WIDTH,
    height=DISPLAY_HEIGHT,
    cursor="cross"
)

canvas.pack(padx=10, pady=10)

canvas.create_image(
    0, 0,
    anchor="nw",
    image=photo
)

status = tk.Label(root, font=("Arial", 12))
status.pack(pady=5)


def update_status():
    if current_index < EXPECTED_OBJECTS:
        class_name = OBJECT_CLASSES[current_index]
        status.config(
            text=f"Draw object {current_index + 1}/{EXPECTED_OBJECTS}: {class_name}"
        )
    else:
        status.config(
            text=f"All {EXPECTED_OBJECTS} objects annotated. Click Save Annotations."
        )


def mouse_down(event):
    global start_x, start_y, rectangle_id

    if current_index >= EXPECTED_OBJECTS:
        return

    start_x = event.x
    start_y = event.y

    rectangle_id = canvas.create_rectangle(
        start_x, start_y,
        start_x, start_y,
        outline="red",
        width=2
    )


def mouse_move(event):
    if rectangle_id is not None:
        canvas.coords(
            rectangle_id,
            start_x, start_y,
            event.x, event.y
        )


def mouse_up(event):
    global current_index
    global start_x, start_y, rectangle_id

    if rectangle_id is None:
        return

    x1 = min(start_x, event.x)
    y1 = min(start_y, event.y)
    x2 = max(start_x, event.x)
    y2 = max(start_y, event.y)

    if x2 - x1 < 3 or y2 - y1 < 3:
        canvas.delete(rectangle_id)
        rectangle_id = None
        return

    bbox = [
        round(x1 / scale),
        round(y1 / scale),
        round(x2 / scale),
        round(y2 / scale)
    ]

    class_name = OBJECT_CLASSES[current_index]

    annotations.append({
        "class": class_name,
        "bbox": bbox,
        "bbox_normalized": [
            round(bbox[0] / IMAGE_WIDTH, 6),
            round(bbox[1] / IMAGE_HEIGHT, 6),
            round(bbox[2] / IMAGE_WIDTH, 6),
            round(bbox[3] / IMAGE_HEIGHT, 6)
        ],
        "visibility": "visible"
    })

    canvas.create_text(
        x1 + 4,
        max(10, y1 - 10),
        text=class_name,
        fill="red",
        anchor="sw",
        font=("Arial", 9, "bold")
    )

    current_index += 1

    rectangle_id = None
    start_x = None
    start_y = None

    update_status()


def redraw_annotations():
    canvas.delete("all")

    canvas.create_image(
        0, 0,
        anchor="nw",
        image=photo
    )

    for item in annotations:
        x1, y1, x2, y2 = item["bbox"]

        canvas.create_rectangle(
            x1 * scale,
            y1 * scale,
            x2 * scale,
            y2 * scale,
            outline="red",
            width=2
        )

        canvas.create_text(
            x1 * scale + 4,
            max(10, y1 * scale - 10),
            text=item["class"],
            fill="red",
            anchor="sw",
            font=("Arial", 9, "bold")
        )


def undo_last():
    global current_index

    if not annotations:
        return

    annotations.pop()
    current_index -= 1

    redraw_annotations()
    update_status()


def save_annotations():

    if len(annotations) != EXPECTED_OBJECTS:
        messagebox.showerror(
            "Incomplete annotations",
            f"Expected {EXPECTED_OBJECTS} annotations; found {len(annotations)}."
        )
        return

    counts = {}

    for item in annotations:
        class_name = item["class"]
        counts[class_name] = counts.get(class_name, 0) + 1

    data = {
        "image_id": IMAGE_ID,
        "image_path": IMAGE_PATH,

        "image_properties": {
            "style": "photorealistic",
            "width": IMAGE_WIDTH,
            "height": IMAGE_HEIGHT
        },

        "objects": annotations,
        "object_counts": counts,

        "verification": {
            "ground_truth_verified": False,
            "verified_by": None,
            "notes": (
                "Manually annotated; pending visual verification "
                "of all bounding boxes."
            )
        }
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)

    # Create annotated preview
    annotated = original_image.copy()
    draw = ImageDraw.Draw(annotated)

    for item in annotations:
        bbox = item["bbox"]

        draw.rectangle(
            bbox,
            outline="red",
            width=3
        )

        draw.text(
            (bbox[0], max(0, bbox[1] - 18)),
            item["class"],
            fill="red"
        )

    annotated.save(ANNOTATED_IMAGE_PATH)

    messagebox.showinfo(
        "Success",
        "Annotations saved successfully!\n\n"
        f"Objects: {len(annotations)}\n"
        f"JSON: {OUTPUT_PATH}\n"
        f"Preview: {ANNOTATED_IMAGE_PATH}"
    )

    root.destroy()


# ==========================================
# Mouse bindings and buttons
# ==========================================

canvas.bind("<ButtonPress-1>", mouse_down)
canvas.bind("<B1-Motion>", mouse_move)
canvas.bind("<ButtonRelease-1>", mouse_up)

button_frame = tk.Frame(root)
button_frame.pack(pady=8)

tk.Button(
    button_frame,
    text="Undo Last Box",
    command=undo_last
).pack(side=tk.LEFT, padx=8)

tk.Button(
    button_frame,
    text="Save Annotations",
    command=save_annotations
).pack(side=tk.LEFT, padx=8)

update_status()
root.mainloop()
