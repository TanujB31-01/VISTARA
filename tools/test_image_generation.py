
import torch
from diffusers import StableDiffusionPipeline
from pathlib import Path

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"

OUTPUT_DIR = Path("dataset/images/generated_test")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading Stable Diffusion 1.5...")

pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float32,
    safety_checker=None
)

# Start with CPU execution for compatibility.
# We will test XPU separately after confirming model loading.
pipe = pipe.to("cpu")

prompt = (
    "Photorealistic hospital emergency equipment cart, "
    "one oxygen mask, one syringe, one bandage roll, "
    "medical gloves and a patient monitor, "
    "clean organized equipment, realistic hospital background, "
    "front camera view, neutral lighting, "
    "documentary photography, no people, no text"
)

print("Generating test image...")

image = pipe(
    prompt,
    height=384,
    width=384,
    num_inference_steps=15,
    guidance_scale=7.0
).images[0]

output_path = OUTPUT_DIR / "test_cart.png"
image.save(output_path)

print("SUCCESS:", output_path.resolve())
