"""Interleave three JSONL files and retain the fields used in supervised training."""
import argparse
import gzip
import json
import os
import random
import tempfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

KINDS = ("full_trajectory", "artifact_replay", "build_replay")


def build(inputs, counts, output, seed):
    remaining = list(counts)
    rng = random.Random(seed)
    totals = Counter()
    with ExitStack() as stack:
        sources = [stack.enter_context(path.open("rb", buffering=8 * 1024**2)) for path in inputs]
        with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as temp:
            temporary = Path(temp.name)
        try:
            with temporary.open("wb") as raw, gzip.GzipFile(
                filename="", fileobj=raw, mode="wb", compresslevel=1, mtime=0
            ) as target:
                while sum(remaining):
                    draw = rng.randrange(sum(remaining))
                    for i, size in enumerate(remaining):
                        if draw < size:
                            break
                        draw -= size
                    line = sources[i].readline()
                    if not line:
                        raise ValueError(f"Input shorter than expected: {KINDS[i]}")
                    row = json.loads(line)
                    messages = row["messages"]
                    tools = row["tools"]
                    if isinstance(tools, str):
                        tools = json.loads(tools)
                    if not isinstance(tools, list) or not isinstance(messages, list) or not messages:
                        raise ValueError(f"Invalid conversation in {KINDS[i]}")
                    item = {"property": KINDS[i], "messages": messages, "tools": tools}
                    target.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")).encode() + b"\n")
                    remaining[i] -= 1
                    totals[KINDS[i]] += 1
            if any(source.read(1) for source in sources):
                raise ValueError("Input longer than expected")
            os.link(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for kind in KINDS:
        parser.add_argument("--" + kind.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    paths = [getattr(args, kind) for kind in KINDS]
    counts = []
    for path in paths:
        with path.open("rb", buffering=8 * 1024**2) as src:
            counts.append(sum(1 for _ in src))
    print(json.dumps(build(paths, counts, args.output, args.seed), sort_keys=True))
