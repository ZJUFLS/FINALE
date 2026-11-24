import hashlib
import json

import pytest

from experiments.query_regeneration.make_request import PROMPTS, make_request

EXAMPLES = PROMPTS.parent / "examples"


@pytest.mark.parametrize("branch, expected_digest", [
    ("artifact_replay", "11147410da64cac82c2d890a4ef8364ce0f5b2b35ba60d0781fdeff1ec04fd39"),
    ("build_replay", "56f23652d0388a436c9d46085f5bb7792b3aa545c2bb6410c98c7bd2d9a0fbe1"),
])
def test_unlabelled_request_preserves_prompt_and_input(branch, expected_digest):
    payload = (EXAMPLES / "evidence.json").read_text()
    request = make_request(branch, payload)

    assert hashlib.sha256(request["messages"][0]["content"].encode()).hexdigest() == expected_digest
    assert request["messages"][1]["content"] == payload
    assert (request["temperature"], request["max_tokens"], request["stream"]) == (0, 32768, False)


def test_labelled_request_preserves_evidence_and_training_row():
    payload = (EXAMPLES / "evidence.json").read_text()
    row = json.loads((EXAMPLES / "training_row.json").read_text())
    branch = "artifact_replay"

    request = make_request(branch, payload, row)

    assert request["messages"][0]["content"] == (
        (PROMPTS / f"{branch}.txt").read_text() + (PROMPTS / "call_labels_suffix.txt").read_text()
    )
    evidence = json.loads(request["messages"][1]["content"])["ordered_local_evidence"]
    original_evidence = json.loads(payload)["ordered_local_evidence"]
    assert evidence[0].pop("supervised_tool_calls") == [False]
    assert evidence[2].pop("supervised_tool_calls") == [True]
    assert evidence == original_evidence
    assert row == json.loads((EXAMPLES / "training_row.json").read_text())


def test_labelled_request_rejects_mismatched_calls():
    payload = (EXAMPLES / "evidence.json").read_text()
    row = json.loads((EXAMPLES / "training_row.json").read_text())
    row["messages"][3]["content"] = '{"name":"delete_file"}'

    with pytest.raises(ValueError, match="do not match the frozen training row"):
        make_request("artifact_replay", payload, row)
