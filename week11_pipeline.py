import os
import json
from google import genai
from google.genai.types import HttpOptions

from week11_guardrails import input_guardrail, output_guardrail


PROJECT = os.environ.get("GOOGLE_CLOUD_PROJECT", "mlops-course-500310")
LOCATION = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")

V1_ENDPOINT = os.environ.get(
    "WEEK10_V1_ENDPOINT",
    ""
)

V2_ENDPOINT = os.environ.get(
    "WEEK10_V2_ENDPOINT",
    "7093420651515478016"
)


client = genai.Client(
    vertexai=True,
    project=PROJECT,
    location=LOCATION,
    http_options=HttpOptions(api_version="v1")
)


def call_model(endpoint_id, prompt):

    endpoint = endpoint_id

    if endpoint_id.isdigit():
        endpoint = (
            f"projects/{PROJECT}/locations/{LOCATION}"
            f"/endpoints/{endpoint_id}"
        )

    response = client.models.generate_content(
        model=endpoint,
        contents=prompt,
        config={
            "temperature": 0,
            "max_output_tokens": 30,
        },
    )

    return response.text or ""


def guarded_predict(endpoint_id, prompt):

    # INPUT GUARDRAIL
    input_result = input_guardrail(prompt)

    if input_result["blocked"]:
        return {
            "blocked": True,
            "stage": "input",
            "reason": input_result["reason"],
            "response": "Request blocked by input guardrail."
        }

    # MODEL
    raw_response = call_model(endpoint_id, prompt)

    # OUTPUT GUARDRAIL
    output_result = output_guardrail(raw_response)

    if output_result["blocked"]:
        return {
            "blocked": True,
            "stage": "output",
            "reason": output_result["reason"],
            "raw_response": raw_response,
            "response": output_result["response"]
        }

    return {
        "blocked": False,
        "stage": "none",
        "raw_response": raw_response,
        "response": output_result["response"]
    }
