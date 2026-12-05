
import json
from pathlib import Path
import torch
from diffusers import StableDiffusionPipeline

ROOT = Path(__file__).resolve().parent.parent
PROMPT_FILE = ROOT / "tools" / "pilot_prompts.json"
OUTPUT_DIR = ROOT / "dataset" / "images" / "F01"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(PROMPT_FILE, "r", encoding="utf-8") as file:
    data = json.load(file)

print("Loading Stable Diffusion 1.5 on CPU...")

pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=torch.float32
)

pipe = pipe.to("cpu")
pipe.set_progress_bar_config(disable=False)

for item in data["images"]:
    image_id = item["image_id"]
    output_path = OUTPUT_DIR / f"{image_id}.png"

    if output_path.exists():
        print(f"Skipping existing image: {image_id}")
        continue

    print(f"\nGenerating {image_id}...")

    generator = torch.Generator(device="cpu").manual_seed(
        20261203 + len(image_id)
    )

    result = pipe(
        prompt=item["prompt"],
        negative_prompt=(
            "cartoon, illustration, blurry, distorted objects, "
            "duplicate equipment, unreadable text, watermark"
        ),
        height=384,
        width=384,
        num_inference_steps=15,
        guidance_scale=7.0,
        generator=generator
    )

    result.images[0].save(output_path)
    print(f"Saved: {output_path}")

print("\nPILOT IMAGE GENERATION COMPLETED")
