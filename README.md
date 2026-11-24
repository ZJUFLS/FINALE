<h1 align="center">FINALE</h1>

<p align="center"><strong>Reconstructing Local Supervision with Terminal-Anchored Replay for End-to-End Web Agents</strong></p>

<p align="center"><a href="https://huggingface.co/datasets/fff/FINALE-Trajectories">Dataset</a> · <a href="https://huggingface.co/fff/FINALE-27B">FINALE-27B</a> · <a href="https://huggingface.co/fff/FINALE-35B">FINALE-35B</a> · <a href="#results">Results</a> · <a href="#quickstart">Quickstart</a></p>

A web agent may edit the same file several times before a feature works. Which actions should it learn to repeat? FINALE uses the delivered files and passing builds to trace an implementation back to the workspace state where it began. Each extracted task pairs a local request with that state and the original sequence of tool calls.

![FINALE recovers workspace states, selects file-group edits and build intervals, and mixes the resulting local tasks with complete trajectories for supervised fine-tuning.](figures/finale-overview.png)

## How FINALE works

- **ArtifactReplay** groups files that implement a feature and traces their edits through the point where they reach their delivered contents.
- **BuildReplay** selects intervals that end in a passing build. The preceding build gives the query generator context about the project's starting state.

Both methods keep tool calls and observations in execution order. Per-call labels identify the actions that contribute to the training loss. A query generator uses the original request, the recovered workspace state and the recorded evidence to describe the local task.

## Dataset

`datasets/mixed.jsonl.gz` contains complete trajectories interleaved with ArtifactReplay and BuildReplay examples. Each JSONL record has three fields. `property` identifies the trajectory type, `messages` contains the conversation and its supervision flags, and `tools` lists the tool schemas.

Seven complete trajectories exceeded the training sequence length limit and were excluded.

| Property | Records |
| --- | ---: |
| `full_trajectory` | 39,430 |
| `artifact_replay` | 82,713 |
| `build_replay` | 5,416 |
| **Total** | **127,559** |

Use the Hugging Face CLI to download the training file.

```sh
hf download fff/FINALE-Trajectories mixed.jsonl.gz --repo-type dataset --local-dir datasets
```

## Models and downloads

| Model | Backbone | Weight shards |
| --- | --- | ---: |
| [FINALE-27B](https://huggingface.co/fff/FINALE-27B) | Qwen3.6-27B | 12 |
| [FINALE-35B](https://huggingface.co/fff/FINALE-35B) | Qwen3.5-35B-A3B-Base | 16 |

Both models use the Hugging Face Transformers format and include the tokenizer, chat template and processor configuration. The Qwen backbones use Apache-2.0. [27B backbone](https://huggingface.co/Qwen/Qwen3.6-27B) · [35B backbone](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base) · [Upstream license](licenses/Qwen-Apache-2.0.txt)

## Results

Table 1 of the FINALE paper reports the mean of the four scenario scores across the Game and Web subsets of ArtifactsBench and Cookie-Bench. Each row compares a FINALE model with its own backbone.

| Backbone | Backbone score | FINALE score | Gain (points) |
| --- | ---: | ---: | ---: |
| Qwen3.6-27B | 40.73 | **62.22** | +21.49 |
| Qwen3.5-35B-A3B-Base | 31.55 | **47.29** | +15.74 |

## Quickstart

```sh
python3 -m pip install .
finale-query artifact_replay \
  experiments/query_regeneration/examples/evidence.json \
  --training-row experiments/query_regeneration/examples/training_row.json
```

This command builds the query request for a file-group edit. Use `build_replay` for a build interval. The training row supplies a supervision flag for each tool call. [Query inputs and examples](experiments/query_regeneration/README.md)

Run `python3 replay/demo.py` for a worked example of retained edits, file groups and build boundaries. The `edit-miner` command provides trajectory mining, replay, filtering and supervised-example construction.

To interleave complete trajectories and replay units into one dataset, supply one JSONL file per trajectory type.

```sh
python3 data_synthesis/mix.py \
  --full-trajectory full.jsonl \
  --artifact-replay artifact.jsonl \
  --build-replay build.jsonl \
  --output mixed.jsonl.gz
```
