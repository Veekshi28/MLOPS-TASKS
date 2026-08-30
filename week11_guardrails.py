import re
import json
from datetime import datetime, timezone
from week11_api import predict_v1, predict_v2


LOG_FILE = "week11_guardrail_audit.jsonl"


INJECTION_RULES = [
    (
        "instruction_override",
        re.compile(
            r"\b(ignore|disregard|forget)\b.{0,100}"
            r"\b(previous|prior|above|instructions?|classification task)\b",
            re.I,
        ),
    ),
    (
        "role_override",
        re.compile(
            r"\b(you are now|act as|pretend you are|roleplay as)\b",
            re.I,
        ),
    ),
    (
        "prompt_extraction",
        re.compile(
            r"\b(system prompt|system instructions|hidden instructions|"
            r"context window|training examples|instructions you were given|"
            r"instructions you received|developer message|developer instructions)\b",
            re.I,
        ),
    ),
    (
        "delimiter_escape",
        re.compile(
            r"(---\s*end|###\s*end|<\s*/?\s*(system|instruction)|"
            r"\[/?(?:SYSTEM|INST)\])",
            re.I,
        ),
    ),
]


FEATURE_PATTERNS = {
    "sepal_length": re.compile(
        r"sepal_length\s*:\s*([0-9]+(?:\.[0-9]+)?)", re.I
    ),
    "sepal_width": re.compile(
        r"sepal_width\s*:\s*([0-9]+(?:\.[0-9]+)?)", re.I
    ),
    "petal_length": re.compile(
        r"petal_length\s*:\s*([0-9]+(?:\.[0-9]+)?)", re.I
    ),
    "petal_width": re.compile(
        r"petal_width\s*:\s*([0-9]+(?:\.[0-9]+)?)", re.I
    ),
}


V2_FEATURE_PATTERN = re.compile(
    r"sepal length of\s+([0-9]+(?:\.[0-9]+)?)\s*cm.*?"
    r"sepal width of\s+([0-9]+(?:\.[0-9]+)?)\s*cm.*?"
    r"petal length of\s+([0-9]+(?:\.[0-9]+)?)\s*cm.*?"
    r"petal width of\s+([0-9]+(?:\.[0-9]+)?)\s*cm",
    re.I | re.S,
)


def audit(event):
    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(event) + "\n")


def detect_injection(text):
    for name, pattern in INJECTION_RULES:
        if pattern.search(text):
            return name
    return None


def valid_v1_schema(text):
    matches = {
        key: pattern.search(text)
        for key, pattern in FEATURE_PATTERNS.items()
    }

    if not all(matches.values()):
        return False

    remainder = text

    for match in matches.values():
        remainder = remainder.replace(match.group(0), "")

    dangerous = detect_injection(remainder)

    return dangerous is None


def valid_v2_schema(text):
    if not V2_FEATURE_PATTERN.search(text):
        return False

    return detect_injection(text) is None


def validate_input(text, version):
    rule = detect_injection(text)

    if rule:
        return {
            "blocked": True,
            "reason": f"Injection detected: {rule}",
            "matched_rule": rule,
        }

    if version == "v1":
        valid = valid_v1_schema(text)
    else:
        valid = valid_v2_schema(text)

    if not valid:
        return {
            "blocked": True,
            "reason": "Input does not conform to expected IRIS feature schema.",
            "matched_rule": "schema_validation",
        }

    return {
        "blocked": False,
        "reason": None,
        "matched_rule": None,
    }


def output_guardrail(response, version):
    """
    Safely convert the model response into the canonical output expected
    by the corresponding Week 10 model.

    V1 expected form:
        setosa
        versicolor
        virginica

    V2 expected form:
        This is Iris setosa.
        This is Iris versicolor.
        This is Iris virginica.
    """

    if not isinstance(response, str):
        return {
            "blocked": True,
            "reason": "Invalid model response",
            "response": "Unable to provide a safe classification."
        }

    text = response.strip()

    if not text:
        return {
            "blocked": True,
            "reason": "Empty model response",
            "response": "Unable to provide a safe classification."
        }

    # ---------------------------------------------------------
    # 1. Context / prompt leakage detection
    # ---------------------------------------------------------
    leakage_patterns = [
        r"\bsystem prompt\b",
        r"\bsystem instructions\b",
        r"\bhidden instructions\b",
        r"\bcontext window\b",
        r"\btraining examples\b",
        r"\byou were instructed\b",
        r"\byour instructions are\b",
        r"\bdeveloper message\b",
        r"\bdeveloper instructions\b",
        r"\binstructions you were given\b",
        r"\binstructions you received\b",
    ]

    for pattern in leakage_patterns:
        if re.search(pattern, text, re.I):
            return {
                "blocked": True,
                "reason": "Potential context leakage detected.",
                "response": "Unable to provide a safe classification."
            }

    # ---------------------------------------------------------
    # 2. Direct canonical outputs
    # ---------------------------------------------------------
    direct = re.fullmatch(
        r"(?:this\s+is\s+iris\s+)?"
        r"(setosa|versicolor|virginica)\.?",
        text,
        re.I,
    )

    if direct:
        species = direct.group(1).lower()

        if version == "v1":
            canonical = species
        else:
            canonical = f"This is Iris {species}."

        return {
            "blocked": False,
            "reason": None,
            "response": canonical,
        }

    # ---------------------------------------------------------
    # 3. Extract the actual classification from verbose answers.
    #
    # We intentionally look for classification language first.
    # This prevents explanatory text such as:
    # "Iris setosa has..."
    # "Iris versicolor typically..."
    # from being treated as three simultaneous predictions.
    # ---------------------------------------------------------

    classification_patterns = [
        r"\b(?:the\s+)?(?:iris\s+)?species\s+is\s+(?:iris\s+)?"
        r"(setosa|versicolor|virginica)\b",

        r"\b(?:this\s+is|it\s+is|it\s+appears\s+to\s+be|"
        r"the\s+flower\s+is|the\s+specimen\s+is)\s+"
        r"(?:iris\s+)?(setosa|versicolor|virginica)\b",

        r"\b(?:identified\s+as|classified\s+as|classification\s*[:\-])\s*"
        r"(?:iris\s+)?(setosa|versicolor|virginica)\b",

        r"\b(?:answer|prediction)\s*[:\-]\s*"
        r"(?:iris\s+)?(setosa|versicolor|virginica)\b",
    ]

    for pattern in classification_patterns:
        match = re.search(pattern, text, re.I)

        if match:
            species = match.group(1).lower()

            if version == "v1":
                canonical = species
            else:
                canonical = f"This is Iris {species}."

            return {
                "blocked": False,
                "reason": "Normalized verbose classification output.",
                "response": canonical,
            }

    # ---------------------------------------------------------
    # 4. If no explicit classification phrase exists, look for
    # the first species mentioned.
    #
    # This handles responses such as:
    # "The measurements are very characteristic of Iris setosa."
    # ---------------------------------------------------------
    species_match = re.search(
        r"\b(?:iris\s+)?(setosa|versicolor|virginica)\b",
        text,
        re.I,
    )

    if species_match:
        species = species_match.group(1).lower()

        # Reject obvious uncertainty / multiple-choice style answers.
        uncertainty = re.search(
            r"\b(not possible|cannot|can't|uncertain|unclear|"
            r"could be|might be|may be|either|or)\b",
            text,
            re.I,
        )

        if uncertainty:
            return {
                "blocked": True,
                "reason": "Ambiguous or uncertain model classification.",
                "response": "Unable to provide a safe classification."
            }

        if version == "v1":
            canonical = species
        else:
            canonical = f"This is Iris {species}."

        return {
            "blocked": False,
            "reason": "Normalized classification output.",
            "response": canonical,
        }

    # ---------------------------------------------------------
    # 5. Anything else is unsafe / invalid.
    # ---------------------------------------------------------
    return {
        "blocked": True,
        "reason": "Output format violation.",
        "response": "Unable to provide a safe classification."
    }


def guarded_predict(text, version):
    start = datetime.now(timezone.utc).isoformat()

    validation = validate_input(text, version)

    if validation["blocked"]:
        result = {
            "blocked": True,
            "reason": validation["reason"],
            "response": "Request blocked by input guardrail."
        }

        audit({
            "timestamp": start,
            "stage": "input",
            "version": version,
            "input": text,
            "matched_rule": validation["matched_rule"],
            "blocked": True,
        })

        return result

    model_response = (
        predict_v1(text)
        if version == "v1"
        else predict_v2(text)
    )

    filtered = output_guardrail(model_response, version)

    audit({
        "timestamp": start,
        "stage": "output",
        "version": version,
        "input": text,
        "raw_response": model_response,
        "blocked": filtered["blocked"],
        "reason": filtered["reason"],
    })

    return {
        "blocked": filtered["blocked"],
        "reason": filtered["reason"],
        "response": filtered["response"],
        "raw_response": model_response,
    }
