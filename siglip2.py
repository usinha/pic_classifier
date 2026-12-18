from pathlib import Path
import shutil
import torch
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
from transformers import AutoModel, AutoProcessor

register_heif_opener()

MODEL_ID = "google/siglip2-base-patch16-256"  # Try "google/siglip2-large-patch16-384" if VRAM allows
INPUT_DIR = Path("./input_photos")
OUTPUT_DIR = Path("./sorted_photos")
MOVE_FILES = False  # Keep False while testing accuracy
BATCH_SIZE = 8      # Lower from 16 if using 384px resolution or larger SigLIP 2 models
SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}
MAX_IMAGES = 150

CATEGORY_PROMPTS = {
    "persons": [
        "a photograph showing a person's face",
        "a person",
        "group of people",
    ],
    "museum": [
        "a painting or sculpture in a museum",
        "fine art or statue displayed in a gallery",
        "a painting or art exhibit on a wall or pedestal",
    ],
    "scenic": [
        "an outdoor scenic landscape or nature view",
        "outdoor nature scene with mountains, trees, water, or sky",
        "a wide outdoor landscape photograph",
          "building structure" , "ruins",

    ],
    "food" : ["food and dishes",],
}

# CATEGORY_PROMPTS = {
#     "persons": [
#         "a photo of a person",
#         "a portrait of a human face",
#         "people in a photo",
#     ],
#     "others": [
#         "an outdoor landscape with trees, mountains, water, or sky",
#         "a painting or sculpture on display",
#         "an indoor room, architecture, or object",
#         "building structure or ruins"
#         "food, dishes"
#     ],

# }    
device = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModel.from_pretrained(MODEL_ID).to(device)
processor = AutoProcessor.from_pretrained(MODEL_ID)
model.eval()

categories = list(CATEGORY_PROMPTS.keys())
flat_prompts = [p for cat in categories for p in CATEGORY_PROMPTS[cat]]
prompt_to_cat = [cat for cat in categories for _ in CATEGORY_PROMPTS[cat]]

for cat in categories:
    (OUTPUT_DIR / cat).mkdir(parents=True, exist_ok=True)

image_paths = sorted(
    p for p in INPUT_DIR.rglob("*")
    if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
)[100+MAX_IMAGES:]

for i in range(0, len(image_paths), BATCH_SIZE):
    batch_paths = image_paths[i : i + BATCH_SIZE]
    images = []
    valid_paths = []

    for img_path in batch_paths:
        try:
            with Image.open(img_path) as img:
                oriented = ImageOps.exif_transpose(img)
                images.append(oriented.convert("RGB"))
            valid_paths.append(img_path)
        except Exception as err:
            print(f"Skipping {img_path}: {err}")

    if not images:
        continue

    inputs = processor(
        text=flat_prompts,
        images=images,
        padding="max_length",
        max_length=64,
        truncation=True,
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.sigmoid(outputs.logits_per_image).cpu()

    for idx, src_path in enumerate(valid_paths):
        cat_scores = {cat: 0.0 for cat in categories}
        for p_idx, cat in enumerate(prompt_to_cat):
            score = float(probs[idx, p_idx])
            if score > cat_scores[cat]:
                cat_scores[cat] = score

        best_cat = max(cat_scores, key=cat_scores.get)
        dest_path = OUTPUT_DIR / best_cat / src_path.name

        if MOVE_FILES:
            shutil.move(str(src_path), str(dest_path))
        else:
            shutil.copy2(str(src_path), str(dest_path))

        #print(f"{src_path.name} -> {best_cat} | scores={cat_scores}")