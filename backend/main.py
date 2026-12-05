import re
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent

SUMMARY_FILE = ROOT / "evaluation" / "level2_v3_4_summary.json"
SCORES_FILE = ROOT / "evaluation" / "level2_v3_4_scored_results.json"
RESPONSES_FILE = ROOT / "evaluation" / "level2_model_responses.json"
QUESTIONS_FILE = ROOT / "dataset" / "questions_level2.json"
IMAGES_DIR = ROOT / "dataset" / "images"

app = FastAPI(
    title="VISTARA API",
    description="Visual Reasoning Evaluation for Hospital Equipment Readiness",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

def load_json(path: Path) -> Any:
    if not path.exists():
        raise HTTPException(
            status_code=500,
            detail=f"Required data file not found: {path.name}"
        )

    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except json.JSONDecodeError:
        raise HTTPException(
            status_code=500,
            detail=f"Invalid JSON file: {path.name}"
        )


@app.get("/")
def home():
    return {
        "project": "VISTARA",
        "message": "VISTARA backend is running",
        "version": "1.0.0"
    }


@app.get("/api/health")
def health():
    return {"status": "healthy"}


@app.get("/api/summary")
def summary():
    return load_json(SUMMARY_FILE)


@app.get("/api/questions")
def questions():
    return load_json(QUESTIONS_FILE)


@app.get("/api/responses")
def responses():
    return load_json(RESPONSES_FILE)


@app.get("/api/results")
def results():
    return load_json(SCORES_FILE)


@app.get("/api/results/{question_id}")
def result_detail(question_id: str):
    records = load_json(SCORES_FILE)

    for record in records:
        if record.get("question_id") == question_id:
            return record

    raise HTTPException(status_code=404, detail="Question not found")


@app.get("/api/categories")
def categories():
    data = load_json(SCORES_FILE)
    counts = {}

    for record in data:
        category = record.get("category", "unknown")
        counts[category] = counts.get(category, 0) + 1

    return counts



@app.get("/api/dataset")
def dataset():
    annotations_dir = ROOT / "dataset" / "annotations"
    families = {}

    for family in ["F01", "F02", "F03", "F04"]:
        image_folder = IMAGES_DIR / family / "candidates"
        annotation_folder = annotations_dir / family / "candidates"

        # Accept only canonical image filenames.
        images = [
            p for p in image_folder.glob("*.png")
            if re.fullmatch(
                rf"{family}_S\d+_V\d+\.png",
                p.name
            )
        ] if image_folder.exists() else []

        annotations = (
            list(annotation_folder.glob("*.json"))
            if annotation_folder.exists()
            else []
        )

        families[family] = {
            "images": len(images),
            "annotations": len(annotations)
        }

    return {
        "total_images": sum(
            v["images"] for v in families.values()
        ),
        "families": families
    }



if IMAGES_DIR.exists():
    app.mount("/images", StaticFiles(directory=str(IMAGES_DIR)), name="images")
