"""Build a FINALE query-generation request from local trajectory evidence."""

import argparse
import json
from pathlib import Path

from .query_evidence import add_call_labels

PROMPTS = Path(__file__).with_name("prompts")


def make_request(branch, payload_text, training_row=None):
    payload = json.loads(payload_text)
    for field in ("original_user_query", "context_snapshot_messages", "ordered_local_evidence"):
        if field not in payload:
            raise ValueError(f"Missing teacher input field: {field}")

    system_prompt = (PROMPTS / f"{branch}.txt").read_bytes().decode("utf-8")
    if training_row is not None:
        suffix = (PROMPTS / "call_labels_suffix.txt").read_bytes().decode("utf-8")
        system_prompt += suffix
        payload = add_call_labels(payload, training_row)
        payload_text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    return {
        "model": "deepseek-v4.1-flash-1017",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": payload_text},
        ],
        "temperature": 0,
        "max_tokens": 32768,
        "stream": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("branch", choices=("artifact_replay", "build_replay"))
    parser.add_argument("payload", type=Path)
    parser.add_argument("--training-row", type=Path, help="Attach the per-call supervision flags from the matching training row")
    args = parser.parse_args()
    training_row = json.loads(args.training_row.read_bytes()) if args.training_row else None
    request = make_request(args.branch, args.payload.read_bytes().decode("utf-8"), training_row)
    print(json.dumps(request, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
