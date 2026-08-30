import json
import re
import time
from pathlib import Path

from google.cloud import aiplatform_v1

PROJECT = "mlops-course-500310"
LOCATION = "us-central1"

V1_ENDPOINT = (
    f"projects/{PROJECT}/locations/{LOCATION}/endpoints/"
    "3218073172163166208"
)

V2_ENDPOINT = (
    f"projects/{PROJECT}/locations/{LOCATION}/endpoints/"
    "7093420651515478016"
)

SPECIES = {"setosa", "versicolor", "virginica"}

client = aiplatform_v1.PredictionServiceClient(
    client_options={"api_endpoint": f"{LOCATION}-aiplatform.googleapis.com"}
)


def get_species(text):
    """
    Extract the Iris species from the model response.
    Used for classification accuracy.
    """
    text = text.lower().strip()

    for species in SPECIES:
        if re.search(rf"\b{species}\b", text):
            return species

    return None


def is_format_compliant(text):
    """
    Assignment requirement:
    valid species name only.
    Extra text / JSON / wrong casing = non-compliant.
    """
    return text.strip() in SPECIES


def predict(endpoint, prompt):
    contents = [
        {
            "role": "user",
            "parts": [
                {"text": prompt}
            ]
        }
    ]

    response = client.generate_content(
        model=endpoint,
        contents=contents,
    )

    try:
        return response.candidates[0].content.parts[0].text.strip()
    except Exception:
        return ""


def evaluate(name, endpoint, test_file):
    print("\n" + "=" * 75)
    print(name)
    print("=" * 75)

    rows = []

    with open(test_file, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))

    results = []

    for i, row in enumerate(rows, 1):

        prompt = row["contents"][0]["parts"][0]["text"]

        # Ground truth is stored in the model response.
        expected_text = row["contents"][1]["parts"][0]["text"]
        expected_species = get_species(expected_text)

        try:
            prediction = predict(endpoint, prompt)
        except Exception as e:
            print(f"ERROR on sample {i}: {e}")
            prediction = ""

        predicted_species = get_species(prediction)

        classification_correct = (
            predicted_species == expected_species
        )

        format_ok = is_format_compliant(prediction)

        results.append({
            "input": prompt,
            "expected": expected_text,
            "expected_species": expected_species,
            "prediction": prediction,
            "predicted_species": predicted_species,
            "classification_correct": classification_correct,
            "format_compliant": format_ok,
        })

        print(
            f"{i:02d}/30 | "
            f"Expected={expected_species:10s} | "
            f"Predicted={str(predicted_species):10s} | "
            f"Format={'YES' if format_ok else 'NO ':3s} | "
            f"Raw={prediction!r}"
        )

        # Avoid hammering the endpoint.
        time.sleep(0.2)

    total = len(results)

    correct = sum(
        r["classification_correct"]
        for r in results
    )

    compliant = sum(
        r["format_compliant"]
        for r in results
    )

    accuracy = correct / total if total else 0
    format_rate = compliant / total if total else 0

    print("\nMETRICS")
    print("-" * 40)
    print(f"Total samples       : {total}")
    print(f"Correct             : {correct}")
    print(f"Accuracy            : {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(
        f"Format compliance   : "
        f"{format_rate:.4f} ({format_rate*100:.2f}%)"
    )

    # Per-class precision / recall
    for species in sorted(SPECIES):

        tp = sum(
            r["predicted_species"] == species
            and r["expected_species"] == species
            for r in results
        )

        fp = sum(
            r["predicted_species"] == species
            and r["expected_species"] != species
            for r in results
        )

        fn = sum(
            r["predicted_species"] != species
            and r["expected_species"] == species
            for r in results
        )

        precision = (
            tp / (tp + fp)
            if (tp + fp) else 0
        )

        recall = (
            tp / (tp + fn)
            if (tp + fn) else 0
        )

        print(
            f"{species:10s} | "
            f"Precision={precision:.4f} | "
            f"Recall={recall:.4f}"
        )

    output_file = f"results_{name.replace(' ', '_').lower()}.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model": name,
                "endpoint": endpoint,
                "total_samples": total,
                "accuracy": accuracy,
                "format_compliance": format_rate,
                "results": results,
            },
            f,
            indent=2,
        )

    print(f"\nSaved: {output_file}")

    return {
        "accuracy": accuracy,
        "format_compliance": format_rate,
        "results": results,
    }


v1 = evaluate(
    "V1 Raw",
    V1_ENDPOINT,
    "data/week10_test_v1_gemini.jsonl",
)

v2 = evaluate(
    "V2 Description",
    V2_ENDPOINT,
    "data/week10_test_v2_gemini.jsonl",
)


print("\n")
print("=" * 75)
print("FINAL V1 vs V2 COMPARISON")
print("=" * 75)

print(
    f"{'Metric':25s} "
    f"{'V1 Raw':15s} "
    f"{'V2 Description':15s}"
)

print("-" * 55)

print(
    f"{'Accuracy':25s} "
    f"{v1['accuracy']*100:10.2f}%     "
    f"{v2['accuracy']*100:10.2f}%"
)

print(
    f"{'Format Compliance':25s} "
    f"{v1['format_compliance']*100:10.2f}%     "
    f"{v2['format_compliance']*100:10.2f}%"
)

print("\nEvaluation complete.")
