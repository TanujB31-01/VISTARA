
import torch
from diffusers import StableDiffusionPipeline
from pathlib import Path

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"

OUTPUT_DIR = Path("dataset/images/generated_test")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("PyTorch:", torch.__version__)
print("XPU available:", torch.xpu.is_available())

if not torch.xpu.is_available():
    raise RuntimeError("Intel XPU is unavailable.")

print("GPU:", torch.xpu.get_device_name(0))
print("Loading Stable Diffusion...")

pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float32,
    safety_checker=None
)

print("Moving model to Intel XPU...")
pipe = pipe.to("xpu")

prompt = (
    "Photorealistic hospital emergency equipment cart, "
    "one oxygen mask, one syringe, one bandage roll, "
    "medical gloves and patient monitor, "
    "organized medical equipment, realistic hospital background, "
    "front camera view, neutral lighting, no people, no text"
)

print("Generating image on Intel XPU...")

image = pipe(
    prompt,
    height=384,
    width=384,
    num_inference_steps=10,
    guidance_scale=7.0
).images[0]

output_path = OUTPUT_DIR / "test_cart_xpu.png"
image.save(output_path)

print("SUCCESS:", output_path.resolve())
