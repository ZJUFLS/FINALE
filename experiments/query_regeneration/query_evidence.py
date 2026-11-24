"""Attach the frozen per-call supervision to the complete generation evidence."""

import json


def _tool_events(messages):
    for message in messages:
        role = message["role"]
        if role in ("tool", "tool_response"):
            yield ("tool_response", None)
        elif role == "assistant":
            for call in message.get("tool_calls") or []:
                function = call.get("function", call)
                yield ("tool_call", function["name"])


def add_call_labels(payload, training_row):
    """Keep every event and attach flags in its existing tool-call order."""
    prestate = list(_tool_events(payload["context_snapshot_messages"]))
    evidence = payload["ordered_local_evidence"]
    target = list(_tool_events(evidence))

    observed = []
    flags = []
    for message in training_row["messages"]:
        role = message["role"]
        if role == "tool_call":
            observed.append((role, json.loads(message["content"])["name"]))
            loss = message["loss"]
            if type(loss) is not bool:
                raise ValueError("Expected an explicit boolean per-call loss")
            flags.append(loss)
        elif role == "tool_response":
            observed.append((role, None))
            flags.append(None)

    if observed != prestate + target:
        raise ValueError("Generation events do not match the frozen training row")

    target_flags = iter(flag for flag in flags[len(prestate):] if flag is not None)
    annotated = []
    for message in evidence:
        labelled = dict(message)
        if "supervised_tool_calls" in labelled:
            raise ValueError("Generation evidence already has call labels")
        calls = message.get("tool_calls") or []
        if calls:
            if message["role"] != "assistant":
                raise ValueError("Expected an assistant tool call")
            labelled["supervised_tool_calls"] = [next(target_flags) for _ in calls]
        annotated.append(labelled)
    if next(target_flags, None) is not None:
        raise ValueError("Unassigned target tool-call label")
    return {**payload, "ordered_local_evidence": annotated}
