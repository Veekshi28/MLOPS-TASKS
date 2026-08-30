import json

files = {
    "data/week10_train_v1.jsonl": "data/week10_train_v1_gemini.jsonl",
    "data/week10_train_v2.jsonl": "data/week10_train_v2_gemini.jsonl",
    "data/week10_test_v1.jsonl": "data/week10_test_v1_gemini.jsonl",
    "data/week10_test_v2.jsonl": "data/week10_test_v2_gemini.jsonl",
}

for src, dst in files.items():
    count = 0

    with open(src, "r") as fin, open(dst, "w") as fout:
        for line in fin:
            row = json.loads(line)

            converted = {
                "contents": [
                    {
                        "role": "user",
                        "parts": [
                            {
                                "text": row["input_text"]
                            }
                        ]
                    },
                    {
                        "role": "model",
                        "parts": [
                            {
                                "text": row["output_text"]
                            }
                        ]
                    }
                ]
            }

            fout.write(json.dumps(converted) + "\n")
            count += 1

    print(f"{src} -> {dst}: {count} examples")

print("\nConversion completed.")
