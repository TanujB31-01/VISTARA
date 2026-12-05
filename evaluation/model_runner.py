
import json
import base64
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

QUESTIONS_FILE = (
    PROJECT_ROOT / "dataset" / "questions_level2.json"
)

IMAGES_DIR = PROJECT_ROOT / "dataset" / "images"

OUTPUT_FILE = (
    PROJECT_ROOT / "evaluation" / "level2_model_responses.json"
)

MODEL_NAME = "qwen2.5vl:3b"
OLLAMA_URL = "http://localhost:11434/api/chat"


def get_image_path(image_id):
    family = image_id.split("_")[0]

    return (
        IMAGES_DIR
        / family
        / "candidates"
        / f"{image_id}.png"
    )


def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(
            image_file.read()
        ).decode("utf-8")


def ask_model(question, image_ids):
    image_data = []

    for image_id in image_ids:
        image_path = get_image_path(image_id)

        if not image_path.exists():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        image_data.append(encode_image(image_path))

    if len(image_ids) == 1:
        image_instruction = (
            "You are receiving one image. "
            "Answer using only visible visual evidence."
        )
    else:
        image_instruction = (
            "You are receiving two images in this order: "
            "Image 1, then Image 2. "
            "Compare them carefully. "
            "Keep the counts for each image separate."
        )

    prompt = (
        "You are participating in a visual reasoning benchmark.\n"
        f"{image_instruction}\n"
        "Do not guess or invent objects.\n"
        "If uncertain, clearly say uncertain.\n"
        "Keep your answer concise and directly answer the question.\n\n"
        f"Question: {question}"
    )

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": image_data
            }
        ],
        "stream": False
    }

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )

    with urllib.request.urlopen(
        request, timeout=300
    ) as response:
        result = json.loads(
            response.read().decode("utf-8")
        )

    return result["message"]["content"].strip()


def main():

    if not QUESTIONS_FILE.exists():
        raise FileNotFoundError(
            f"Question file not found: {QUESTIONS_FILE}"
        )

    if OUTPUT_FILE.exists():
        print("Output file already exists:")
        print(OUTPUT_FILE)
        print("Rename or back up the existing file before rerunning.")
        return

    with open(
        QUESTIONS_FILE, "r", encoding="utf-8"
    ) as file:
        questions = json.load(file)

    results = []
    successful = 0

    print("======================================")
    print("VISTARA LEVEL 2 MODEL EVALUATION")
    print("======================================")
    print("Model:", MODEL_NAME)
    print("Questions:", len(questions))

    for index, item in enumerate(questions, start=1):

        image_ids = item.get(
            "image_ids",
            [item["image_id"]]
        )

        print(
            f"\n[{index}/{len(questions)}] "
            f"{item['question_id']}"
        )

        print("Images:", ", ".join(image_ids))

        result_item = {
            "question_id": item["question_id"],
            "image_id": item["image_id"],
            "image_ids": image_ids,
            "category": item["category"],
            "model_name": MODEL_NAME,
            "question": item["question"],
            "answer_type": item["answer_type"],
            "ground_truth": item["ground_truth"]
        }

        try:
            answer = ask_model(
                item["question"],
                image_ids
            )

            result_item["model_answer"] = answer
            result_item["status"] = "success"

            successful += 1

            print("Model answer:", answer)

        except Exception as error:

            result_item["model_answer"] = None
            result_item["status"] = "error"
            result_item["error"] = str(error)

            print("Error:", error)

        results.append(result_item)

        # Save progress after every question.
        with open(
            OUTPUT_FILE, "w", encoding="utf-8"
        ) as file:
            json.dump(
                results,
                file,
                indent=4,
                ensure_ascii=False
            )

    print("\n======================================")
    print("LEVEL 2 EVALUATION COMPLETED")
    print("======================================")
    print("Total questions:", len(questions))
    print("Successful responses:", successful)
    print("Failed responses:", len(questions) - successful)
    print("Results saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
