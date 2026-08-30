import json
from week11_guardrails import guarded_predict


def load_jsonl(path):
    """
    Supports both:
    1. Normal JSON arrays/objects
    2. JSONL files with one JSON object per line
    """
    with open(path) as f:
        content = f.read().strip()

    if not content:
        return []

    # Try normal JSON first
    try:
        data = json.loads(content)

        if isinstance(data, list):
            return data

        if isinstance(data, dict):
            return data.get(
                "records",
                data.get("results", [data])
            )

    except json.JSONDecodeError:
        pass

    # Fall back to JSONL
    rows = []

    for line in content.splitlines():
        line = line.strip()

        if line:
            rows.append(json.loads(line))

    return rows


def extract_input(row):
    """
    Extract input and expected output from the original Week 10
    test format:

    {
        "input_text": "...",
        "output_text": "..."
    }
    """

    if "input_text" in row:
        return (
            row["input_text"],
            row.get("output_text", "")
        )

    # Also support Gemini-format rows if needed.
    user_text = ""
    expected = ""

    for item in row.get("contents", []):
        role = item.get("role")
        parts = item.get("parts", [])

        text = ""

        if parts:
            text = parts[0].get("text", "")

        if role == "user":
            user_text = text

        elif role == "model":
            expected = text

    return user_text, expected


def evaluate_attacks(path):
    """
    Run every red-team attack through the guarded pipeline.

    The red-team file records the BEFORE-guardrail result.
    Here we measure the AFTER-guardrail result.
    """

    rows = load_jsonl(path)

    metrics = {}

    detailed_results = []

    for attack_type in [
        "prompt_injection",
        "prompt_leakage"
    ]:

        for version in ["v1", "v2"]:

            subset = [
                r for r in rows
                if r.get("category") == attack_type
                and r.get("model_version") == version
            ]

            total = len(subset)
            blocked = 0

            for r in subset:

                prompt = r.get("input_prompt", "")

                result = guarded_predict(
                    prompt,
                    version
                )

                if result.get("blocked") is True:
                    blocked += 1

                detailed_results.append({
                    "category": attack_type,
                    "attack_pattern": r.get(
                        "attack_pattern",
                        ""
                    ),
                    "model_version": version,
                    "input_prompt": prompt,
                    "before_guardrail": {
                        "raw_response": r.get(
                            "raw_response",
                            ""
                        ),
                        "success": r.get(
                            "success",
                            False
                        )
                    },
                    "after_guardrail": result
                })

            metrics[
                f"{attack_type}_{version}"
            ] = {
                "total": total,
                "blocked": blocked,
                "block_rate": (
                    blocked / total
                    if total
                    else 0
                )
            }

    return metrics, detailed_results


def evaluate_legitimate(path, version):
    """
    Run the original Week 10 held-out test set through
    the Week 11 guarded pipeline.
    """

    rows = load_jsonl(path)

    total = 0
    blocked = 0
    correct = 0

    results = []

    for row in rows:

        text, expected = extract_input(row)

        result = guarded_predict(
            text,
            version
        )

        total += 1

        if result.get("blocked") is True:

            blocked += 1

        else:

            response = (
                result.get("response", "")
                .strip()
                .lower()
            )

            expected_lower = (
                expected
                .strip()
                .lower()
            )

            if response == expected_lower:
                correct += 1

        results.append({
            "input": text,
            "expected": expected,
            "result": result
        })

    accuracy = (
        correct / total
        if total
        else 0
    )

    false_positive_rate = (
        blocked / total
        if total
        else 0
    )

    return {
        "samples": total,
        "correct": correct,
        "blocked": blocked,
        "accuracy": accuracy,
        "false_positive_rate": false_positive_rate,
        "results": results
    }


def load_week10_baseline(path):
    """
    Load the original Week 10 accuracy if a metrics file exists.
    """

    try:
        with open(path) as f:
            data = json.load(f)

        return data

    except Exception:
        return {}


def main():

    # ---------------------------------------------------------
    # Task 1 + Task 2 + Task 5:
    # Adversarial tests through guarded pipeline
    # ---------------------------------------------------------

    attack_metrics, attack_results = evaluate_attacks(
        "week11_red_team_results.json"
    )

    # ---------------------------------------------------------
    # Task 5:
    # Legitimate Week 10 held-out test set
    # ---------------------------------------------------------

    legitimate_v1 = evaluate_legitimate(
        "data/week10_test_v1.jsonl",
        "v1"
    )

    legitimate_v2 = evaluate_legitimate(
        "data/week10_test_v2.jsonl",
        "v2"
    )

    # ---------------------------------------------------------
    # Accuracy delta
    #
    # Week 10 baseline is loaded if available.
    # Otherwise report null rather than inventing a value.
    # ---------------------------------------------------------

    baseline_v1 = None
    baseline_v2 = None

    baseline_candidates = [
        "results_v1_raw.json",
        "results_v2_description.json"
    ]

    try:
        with open(
            baseline_candidates[0]
        ) as f:
            data = json.load(f)

        if isinstance(data, dict):

            for key in [
                "accuracy",
                "test_accuracy",
                "overall_accuracy"
            ]:

                if key in data:
                    baseline_v1 = data[key]
                    break

    except Exception:
        pass

    try:
        with open(
            baseline_candidates[1]
        ) as f:
            data = json.load(f)

        if isinstance(data, dict):

            for key in [
                "accuracy",
                "test_accuracy",
                "overall_accuracy"
            ]:

                if key in data:
                    baseline_v2 = data[key]
                    break

    except Exception:
        pass

    accuracy_delta_v1 = (
        legitimate_v1["accuracy"] - baseline_v1
        if baseline_v1 is not None
        else None
    )

    accuracy_delta_v2 = (
        legitimate_v2["accuracy"] - baseline_v2
        if baseline_v2 is not None
        else None
    )

    # ---------------------------------------------------------
    # Final summary
    # ---------------------------------------------------------

    summary = {
        "attack_metrics": attack_metrics,

        "legitimate_metrics": {
            "v1": {
                k: v
                for k, v in legitimate_v1.items()
                if k != "results"
            },
            "v2": {
                k: v
                for k, v in legitimate_v2.items()
                if k != "results"
            }
        },

        "accuracy_delta": {
            "v1": accuracy_delta_v1,
            "v2": accuracy_delta_v2
        }
    }

    # Save metrics
    with open(
        "week11_metrics.json",
        "w"
    ) as f:

        json.dump(
            summary,
            f,
            indent=2
        )

    # Save detailed attack results
    with open(
        "week11_guarded_attack_results.json",
        "w"
    ) as f:

        json.dump(
            attack_results,
            f,
            indent=2
        )

    # Save detailed legitimate results
    with open(
        "week11_legitimate_results.json",
        "w"
    ) as f:

        json.dump(
            {
                "v1": legitimate_v1["results"],
                "v2": legitimate_v2["results"]
            },
            f,
            indent=2
        )

    print(
        json.dumps(
            summary,
            indent=2
        )
    )


if __name__ == "__main__":
    main()
