# Generating local task requests

FINALE turns an interval of a web-development trajectory into a user request. ArtifactReplay describes the change delivered by a group of files. BuildReplay describes the change made during a build interval. Both prompts use the original request, the workspace state before the interval, and the sequence of tool calls and results.

## Build a request

From the repository root, install the package and run the book-list example.

```sh
python3 -m pip install .
finale-query artifact_replay \
  experiments/query_regeneration/examples/evidence.json \
  --training-row experiments/query_regeneration/examples/training_row.json
```

The recorded trace contains a read of the validation logic followed by an edit that rejects blank book titles. The two calls carry supervision flags of `false` and `true`, respectively. The generator sees both results and can use the read to interpret the edit.

## Input fields

| Field | Contents |
| --- | --- |
| `original_user_query` | The user's request for the full trajectory. |
| `context_snapshot_messages` | The workspace context before the selected interval. |
| `ordered_local_evidence` | The interval's tool calls and results in execution order. |
| `target_files` | The file group used by ArtifactReplay. |
| `prior_validation_context` | Earlier validation evidence for BuildReplay, when available. |

Use `build_replay` as the first argument for a build interval. Supply the training row from the same trajectory interval. The adapter matches the event order and tool names against the training row, then attaches one boolean per call in `supervised_tool_calls`. Omit `--training-row` to construct a request from the evidence alone.

The command writes a JSON request body to standard output. It selects DeepSeek V4.1 Flash, temperature 0, a 32,768-token output limit and a single, non-streaming response.
