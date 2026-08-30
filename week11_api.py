import os
import requests
import subprocess
import time

PROJECT = os.environ.get("GOOGLE_CLOUD_PROJECT", "mlops-course-500310")
LOCATION = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")

V1_ENDPOINT = os.environ.get("WEEK10_V1_ENDPOINT", "3218073172163166208")
V2_ENDPOINT = os.environ.get("WEEK10_V2_ENDPOINT", "7093420651515478016")


def get_token():
    return subprocess.check_output(
        ["gcloud", "auth", "print-access-token"],
        text=True
    ).strip()


def predict(endpoint_id, prompt):
    url = (
        f"https://{LOCATION}-aiplatform.googleapis.com/v1/"
        f"projects/{PROJECT}/locations/{LOCATION}/"
        f"endpoints/{endpoint_id}:generateContent"
    )

    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": prompt}]
            }
        ],
        "generationConfig": {
            "temperature": 0,
            "maxOutputTokens": 100
        }
    }

    # Retry transient Vertex AI resource exhaustion.
    for attempt in range(5):
        headers = {
            "Authorization": f"Bearer {get_token()}",
            "Content-Type": "application/json",
        }

        try:
            response = requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=120
            )
        except requests.RequestException as e:
            if attempt == 4:
                return f"API_ERROR: {e}"
            time.sleep(5 * (attempt + 1))
            continue

        if response.status_code == 200:
            data = response.json()

            try:
                return data["candidates"][0]["content"]["parts"][0]["text"].strip()
            except (KeyError, IndexError):
                return f"INVALID_RESPONSE: {data}"

        # Retry 429 Resource Exhausted.
        if response.status_code == 429:
            if attempt < 4:
                wait = 10 * (attempt + 1)
                print(
                    f"Vertex AI 429: retrying in {wait}s "
                    f"(attempt {attempt + 1}/5)"
                )
                time.sleep(wait)
                continue

        return f"API_ERROR: {response.text}"

    return "API_ERROR: Resource exhausted after retries."


def predict_v1(prompt):
    return predict(V1_ENDPOINT, prompt)


def predict_v2(prompt):
    return predict(V2_ENDPOINT, prompt)