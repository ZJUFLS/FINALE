import json
from argparse import Namespace
from pathlib import Path

import edit_miner.dataset as dataset_module
from edit_miner.events import iter_tool_call_records
from edit_miner.base5w import full_messages
from edit_miner.dataset import (
    _final_source_quotas,
    _load_candidate_row,
    _rebalance_quotas,
    _row_skip_reason,
    _unit_skip_reason,
    parse_sources,
)
from edit_miner.judging.query_judge import build_judge_messages, prepare_resume_results, stratified_sample
from edit_miner.mining import (
    filter_write_closed_units,
    merge_identical_spans,
    mine_row,
    target_write_paths,
    unit_from_json,
    unit_to_json,
)
from edit_miner.query import (
    LLMConfig,
    OpenAICompatibleClient,
    build_constructor_messages,
    check_query_leakage,
)
from edit_miner.replay import replay_row
from edit_miner.sft import build_sft_row, diversify_sft_row_tools, row_tools_cover_prompt, tool_object_name
from edit_miner.types import FileUnit


def _assistant(*calls, text="", reasoning_content=""):
    return {
        "role": "assistant",
        "content": [{"type": "text", "text": text}],
        "reasoning_content": reasoning_content,
        "tool_calls": list(calls),
    }


def _call(name, **arguments):
    return {"name": name, "arguments": arguments}


def _tool(payload):
    return {
        "role": "tool",
        "tool_call_id": "toolu_1",
        "content": [{"type": "text", "text": json.dumps(payload)}],
    }


def _tool_text(text):
    return {
        "role": "tool",
        "tool_call_id": "toolu_1",
        "content": text,
    }


def _content_text(content):
    if isinstance(content, list):
        return "\n".join(str(item.get("text") or "") for item in content if isinstance(item, dict))
    return str(content or "")


def _row(messages, data_id="row"):
    return {
        "data_id": data_id,
        "category": "tool_calling",
        "prompt": [{"role": "user", "content": [{"type": "text", "text": "Build the app."}]}]
        + messages,
        "candidates": [[_assistant(text="Done.")]],
    }


def test_tool_records_pair_assistant_calls_with_following_tool_responses():
    messages = _row([
        _assistant(_call("create_file", path="index.html", content="<h1>ok</h1>")),
        _tool({"status": "success", "message": "Created index.html."}),
    ])["prompt"]

    records = list(iter_tool_call_records(messages))

    assert len(records) == 1
    assert records[0].name == "create_file"
    assert records[0].response_msg_idx == 2
    assert records[0].response_payload["status"] == "success"


def test_replay_create_then_edit_builds_final_file_state():
    messages = _row([
        _assistant(_call("create_file", path="index.html", content="<h1>bad</h1>")),
        _tool({"status": "success", "message": "Created index.html."}),
        _assistant(_call("edit_file", path="index.html", context="bad", replacement="ok")),
        _tool({"status": "success", "message": "Edited index.html."}),
    ])["prompt"]

    replay = replay_row(messages)

    assert replay.final_files["index.html"] == "<h1>ok</h1>"
    assert [e.op_type for e in replay.events] == ["create_file", "edit_file"]
    assert replay.events[1].snapshot_before["index.html"] == "<h1>bad</h1>"


def test_str_replace_editor_view_preserves_cat_numbered_indentation():
    messages = _row([
        _assistant(_call("str_replace_editor", command="view", path="/workspace/app-abc/src/App.tsx")),
        _tool_text(
            "Here's the result of running `cat -n` on the file: /workspace/app-abc/src/App.tsx:\n"
            "     1 export default function App() {\n"
            "     2   return <main />;\n"
            "     3 }\n"
        ),
        _assistant(
            _call(
                "str_replace_editor",
                command="str_replace",
                path="/workspace/app-abc/src/App.tsx",
                old_str="  return <main />;",
                new_str="  return <section />;",
            )
        ),
        _tool_text(
            "The file /workspace/app-abc/src/App.tsx has been edited. Here's the result of running `cat -n` "
            "on a snippet of /workspace/app-abc/src/App.tsx:\n"
            "     1 export default function App() {\n"
            "     2   return <section />;\n"
            "     3 }\n"
        ),
    ])["prompt"]

    replay = replay_row(messages)

    assert replay.audit == []
    assert [e.op_type for e in replay.events] == ["str_replace_editor.str_replace"]
    assert replay.events[0].snapshot_before["src/App.tsx"] == (
        "export default function App() {\n"
        "  return <main />;\n"
        "}"
    )
    assert replay.final_files["src/App.tsx"] == (
        "export default function App() {\n"
        "  return <section />;\n"
        "}"
    )


def test_str_replace_editor_view_empty_file_records_known_content():
    messages = _row([
        _assistant(_call("str_replace_editor", command="view", path="/workspace/app-abc/src/empty.ts")),
        _tool_text(
            "Here's the result of running `cat -n` on the file: /workspace/app-abc/src/empty.ts:\n"
        ),
        _assistant(
            _call(
                "str_replace_editor",
                command="insert",
                path="/workspace/app-abc/src/empty.ts",
                insert_line=0,
                new_str="export const value = 1;",
            )
        ),
        _tool_text("The file /workspace/app-abc/src/empty.ts has been edited."),
    ])["prompt"]

    replay = replay_row(messages)

    assert replay.audit == []
    assert [event.op_type for event in replay.events] == ["str_replace_editor.insert"]
    assert replay.events[0].before_content == ""
    assert replay.final_files["src/empty.ts"] == "export const value = 1;"


def test_str_replace_editor_directory_view_updates_known_paths():
    messages = _row([
        _assistant(_call("str_replace_editor", command="view", path="/workspace/app-abc")),
        _tool_text(
            "Here's the files and directories up to 2 levels deep in /workspace/app-abc, excluding hidden:\n"
            "/workspace/app-abc\n"
            "/workspace/app-abc/package.json\n"
            "/workspace/app-abc/src\n"
            "/workspace/app-abc/src/App.tsx\n"
        ),
    ])["prompt"]

    replay = replay_row(messages)

    assert replay.audit == []
    assert replay.known_paths == ["package.json", "src", "src/App.tsx"]


def test_chatml_src_tgt_rows_are_restored_to_messages():
    row = {
        "data_id": "conv-1",
        "src": [
            "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\nBuild it<|im_end|>\n<|im_start|>assistant\n<think>\nplan\n</think>\n",
            "<|im_start|>tool\n<tool_output>File created successfully at: /workspace/app-abc/src/App.tsx</tool_output><|im_end|>\n",
        ],
        "tgt": [
            '<response>\nOk\n</response>\n<tool_call>\n{"name":"str_replace_editor","arguments":{"command":"create","path":"/workspace/app-abc/src/App.tsx","file_text":"export default 1"}}\n</tool_call><|im_end|>',
            "",
        ],
        "label": [1, 1],
    }

    messages = full_messages(row)
    records = list(iter_tool_call_records(messages))

    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool"]
    assert messages[2]["reasoning_content"] == "plan"
    assert records[0].name == "str_replace_editor"
    assert records[0].arguments["command"] == "create"


def test_chatml_parallel_tool_outputs_are_preserved_per_call():
    row = {
        "data_id": "conv-parallel-tools",
        "src": [
            "<|im_start|>user\nBuild it<|im_end|>\n<|im_start|>assistant\n",
            "<|im_start|>tool\n"
            "<tool_output>File created successfully at: /workspace/app-abc/src/A.tsx</tool_output>\n"
            "<tool_output>File created successfully at: /workspace/app-abc/src/B.tsx</tool_output>"
            "<|im_end|>\n",
        ],
        "tgt": [
            "<tool_call>\n"
            '{"name":"str_replace_editor","arguments":{"command":"create","path":"/workspace/app-abc/src/A.tsx","file_text":"A"}}'
            "\n</tool_call>\n"
            "<tool_call>\n"
            '{"name":"str_replace_editor","arguments":{"command":"create","path":"/workspace/app-abc/src/B.tsx","file_text":"B"}}'
            "\n</tool_call><|im_end|>",
            "",
        ],
    }

    messages = full_messages(row)
    records = list(iter_tool_call_records(messages))

    assert [m["role"] for m in messages] == ["user", "assistant", "tool", "tool"]
    assert len(records) == 2
    assert records[0].arguments["path"].endswith("/src/A.tsx")
    assert "A.tsx" in records[0].response_text
    assert records[1].arguments["path"].endswith("/src/B.tsx")
    assert "B.tsx" in records[1].response_text


def test_chatml_stringified_function_arguments_are_parsed():
    call = {
        "id": "call_1",
        "function": {
            "name": "str_replace_editor",
            "arguments": json.dumps(
                {
                    "command": "create",
                    "path": "/workspace/app-abc/src/App.tsx",
                    "file_text": "export default 1",
                }
            ),
        },
    }
    row = {
        "data_id": "conv-2",
        "src": ["<|im_start|>user\nBuild it<|im_end|>\n<|im_start|>assistant\n"],
        "tgt": [f"<tool_call>\n{json.dumps(call)}\n</tool_call><|im_end|>"],
    }

    records = list(iter_tool_call_records(full_messages(row)))

    assert records[0].name == "str_replace_editor"
    assert records[0].arguments == {
        "command": "create",
        "path": "/workspace/app-abc/src/App.tsx",
        "file_text": "export default 1",
    }


def test_replay_str_replace_editor_create_replace_and_path_normalization():
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "name": "str_replace_editor",
                    "arguments": {
                        "command": "create",
                        "path": "/workspace/app-abc/src/App.tsx",
                        "file_text": "old",
                    },
                }
            ],
        },
        _tool_text("File created successfully at: /workspace/app-abc/src/App.tsx"),
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "name": "str_replace_editor",
                    "arguments": {
                        "command": "str_replace",
                        "path": "/workspace/app-abc/src/App.tsx",
                        "old_str": "old",
                        "new_str": "new",
                    },
                }
            ],
        },
        _tool_text("The file /workspace/app-abc/src/App.tsx has been edited."),
    ]

    replay = replay_row(messages)

    assert replay.final_files["src/App.tsx"] == "new"
    assert [event.op_type for event in replay.events] == [
        "str_replace_editor.create",
        "str_replace_editor.str_replace",
    ]
    assert replay.events[0].file_path == "src/App.tsx"


def test_replay_full_read_refreshes_known_file_content():
    messages = _row([
        _assistant(_call("read_file", path="index.html")),
        _tool({
            "status": "success",
            "file": {"path": "index.html", "content": "1: old\n\n(End of file - 1 lines)"},
            "totalLines": 1,
        }),
        _assistant(_call("read_file", path="index.html")),
        _tool({
            "status": "success",
            "file": {"path": "index.html", "content": "1: new\n\n(End of file - 1 lines)"},
            "totalLines": 1,
        }),
        _assistant(_call("edit_file", path="index.html", context="new", replacement="ok")),
        _tool({"status": "success", "message": "Edited index.html."}),
    ])["prompt"]

    replay = replay_row(messages)

    assert replay.final_files["index.html"] == "ok"
    assert replay.events[0].before_content == "new"


def test_mining_turns_created_then_fixed_file_into_add_repair_unit():
    row = _row([
        _assistant(_call("create_file", path="index.html", content="<h1>bad</h1>")),
        _tool({"status": "success", "message": "Created index.html."}),
        _assistant(_call("edit_file", path="index.html", context="bad", replacement="ok")),
        _tool({"status": "success", "message": "Edited index.html."}),
    ])

    units, audit = mine_row(row, line_no=7)

    assert not audit
    assert len(units) == 1
    assert units[0].unit_type == "AddRepair"
    assert units[0].target_files == ["index.html"]
    assert units[0].context_snapshot["index.html"] == "<h1>bad</h1>"
    assert units[0].target_start_msg_idx == 3
    assert units[0].target_end_msg_idx == 4
    assert units[0].event_indices == [1]


def test_mining_refine_when_existing_file_is_read_before_edit():
    row = _row([
        _assistant(_call("read_file", path="index.html")),
        _tool({
            "status": "success",
            "file": {
                "path": "index.html",
                "content": "1: <h1>bad</h1>\n\n(End of file - 1 lines)",
            },
            "totalLines": 1,
        }),
        _assistant(_call("edit_file", path="index.html", context="bad", replacement="ok")),
        _tool({"status": "success", "message": "Edited index.html."}),
    ])

    units, _audit = mine_row(row, line_no=8)

    assert len(units) == 1
    assert units[0].unit_type == "Refine"
    assert units[0].context_snapshot["index.html"] == "<h1>bad</h1>"


def test_mining_skips_refine_when_existing_file_content_is_unknown():
    row = _row([
        _assistant(_call("list_files")),
        _tool({"status": "success", "files": [{"path": "index.html"}]}),
        _assistant(_call("create_file", path="index.html", content="<h1>ok</h1>")),
        _tool({"status": "success", "message": "Created index.html."}),
    ])

    units, audit = mine_row(row, line_no=12)

    assert units == []
    assert any(item["reason"] == "skipped_unknown_before_content" for item in audit)


def test_mining_keeps_unread_listed_file_as_tree_only_context():
    row = _row([
        _assistant(_call("list_files")),
        _tool({"status": "success", "files": [{"path": "package.json"}]}),
        _assistant(_call("create_file", path="index.html", content="<h1>ok</h1>")),
        _tool({"status": "success", "message": "Created index.html."}),
    ])

    units, audit = mine_row(row, line_no=14)

    assert not audit
    assert len(units) == 1
    assert units[0].context_paths == ["package.json"]
    assert units[0].context_snapshot == {}

    units[0].generated_query = "Create the page."
    sft = build_sft_row(units[0])
    list_response = json.loads(_content_text(sft["messages"][2]["content"]))
    read_calls = [
        m["tool_calls"][0]["arguments"]["path"]
        for m in sft["messages"]
        if m["role"] == "assistant" and m.get("tool_calls") and m["tool_calls"][0]["name"] == "read_file"
    ]

    assert [f["path"] for f in list_response["files"]] == ["package.json"]
    assert read_calls == []


def test_partial_read_is_preserved_as_read_observation_context():
    partial_content = "(Showing lines 1-1 of 3)\n1: partial"
    row = _row([
        _assistant(_call("list_files")),
        _tool({"status": "success", "files": [{"path": "package.json"}]}),
        _assistant(_call("read_file", path="package.json")),
        _tool({
            "status": "success",
            "file": {"path": "package.json", "content": partial_content},
            "totalLines": 3,
        }),
        _assistant(_call("create_file", path="index.html", content="<h1>ok</h1>")),
        _tool({"status": "success", "message": "Created index.html."}),
    ])

    units, audit = mine_row(row, line_no=18)
    unit = units[0]
    unit.generated_query = "Create the page."
    sft = build_sft_row(unit)
    partial_tool_messages = [
        json.loads(_content_text(m["content"]))
        for m in sft["messages"]
        if m["role"] == "tool" and "partial" in _content_text(m["content"])
    ]

    assert any(item["reason"] == "partial_read_file" for item in audit)
    assert unit.context_snapshot == {}
    assert unit.context_read_observations[0]["path"] == "package.json"
    assert partial_tool_messages[0]["file"]["content"] == partial_content


def test_synthetic_context_batches_read_file_tool_calls():
    row = _row([
        _assistant(_call("create_file", path="package.json", content='{"scripts":{}}')),
        _tool({"status": "success", "message": "Created package.json."}),
        _assistant(_call("create_file", path="src/App.tsx", content="export default function App() { return null; }")),
        _tool({"status": "success", "message": "Created src/App.tsx."}),
        _assistant(_call("create_file", path="index.html", content="<h1>ok</h1>")),
        _tool({"status": "success", "message": "Created index.html."}),
    ])

    units, _audit = mine_row(row, line_no=27)
    unit = next(unit for unit in units if unit.target_files == ["index.html"])
    unit.generated_query = "Create the page."
    sft = build_sft_row(unit)
    read_messages = [
        m
        for m in sft["messages"]
        if m["role"] == "assistant"
        and m.get("tool_calls")
        and m["tool_calls"][0]["name"] == "read_file"
    ]

    assert len(read_messages) == 1
    assert [call["arguments"]["path"] for call in read_messages[0]["tool_calls"]] == [
        "package.json",
        "src/App.tsx",
    ]


def test_later_write_invalidates_partial_read_observation_for_same_file():
    row = _row([
        _assistant(_call("read_file", path="package.json")),
        _tool({
            "status": "success",
            "file": {"path": "package.json", "content": "(Showing lines 1-1 of 3)\n1: partial"},
            "totalLines": 3,
        }),
        _assistant(_call("create_file", path="package.json", content='{"scripts":{}}')),
        _tool({"status": "success", "message": "Created package.json."}),
        _assistant(_call("create_file", path="index.html", content="<h1>ok</h1>")),
        _tool({"status": "success", "message": "Created index.html."}),
    ])

    units, _audit = mine_row(row, line_no=19)
    unit = next(unit for unit in units if unit.target_files == ["index.html"])

    assert unit.context_snapshot["package.json"] == '{"scripts":{}}'
    assert unit.context_read_observations == []


def test_edit_updates_partial_read_observation_when_context_matches_excerpt():
    row = _row([
        _assistant(_call("read_file", path="package.json")),
        _tool({
            "status": "success",
            "file": {"path": "package.json", "content": "(Showing lines 1-1 of 3)\n1: old"},
            "totalLines": 3,
        }),
        _assistant(_call("edit_file", path="package.json", context="old", replacement="new")),
        _tool({"status": "success", "message": "Edited package.json."}),
        _assistant(_call("create_file", path="index.html", content="<h1>ok</h1>")),
        _tool({"status": "success", "message": "Created index.html."}),
    ])

    units, audit = mine_row(row, line_no=20)
    unit = next(unit for unit in units if unit.target_files == ["index.html"])
    content = unit.context_read_observations[0]["response_payload"]["file"]["content"]

    assert any(
        item["reason"] == "edit_without_known_before_content"
        and item.get("partial_observation_updated")
        for item in audit
    )
    assert "new" in content
    assert "old" not in content


def test_edit_invalidates_partial_read_observation_when_context_is_outside_excerpt():
    row = _row([
        _assistant(_call("read_file", path="package.json")),
        _tool({
            "status": "success",
            "file": {"path": "package.json", "content": "(Showing lines 1-1 of 3)\n1: visible"},
            "totalLines": 3,
        }),
        _assistant(_call("edit_file", path="package.json", context="hidden", replacement="changed")),
        _tool({"status": "success", "message": "Edited package.json."}),
        _assistant(_call("create_file", path="index.html", content="<h1>ok</h1>")),
        _tool({"status": "success", "message": "Created index.html."}),
    ])

    units, _audit = mine_row(row, line_no=21)
    unit = next(unit for unit in units if unit.target_files == ["index.html"])

    assert unit.context_read_observations == []


def test_sft_lists_and_reads_every_context_path():
    row = _row([
        _assistant(_call("list_files")),
        _tool({"status": "success", "files": [{"path": "package.json"}]}),
        _assistant(_call("read_file", path="package.json")),
        _tool({
            "status": "success",
            "file": {
                "path": "package.json",
                "content": "1: {\"scripts\":{\"build\":\"vite\"}}\n\n(End of file - 1 lines)",
            },
            "totalLines": 1,
        }),
        _assistant(_call("create_file", path="index.html", content="<h1>ok</h1>")),
        _tool({"status": "success", "message": "Created index.html."}),
    ])
    units, audit = mine_row(row, line_no=15)
    assert not audit
    unit = units[0]
    unit.generated_query = "Create the page."
    unit.query_status = "ok"

    sft = build_sft_row(unit)
    list_response = json.loads(_content_text(sft["messages"][2]["content"]))
    read_calls = [
        m["tool_calls"][0]["arguments"]["path"]
        for m in sft["messages"]
        if m["role"] == "assistant" and m.get("tool_calls") and m["tool_calls"][0]["name"] == "read_file"
    ]

    assert [f["path"] for f in list_response["files"]] == ["package.json"]
    assert read_calls == ["package.json"]


def test_context_snapshot_does_not_include_future_created_files():
    row = _row([
        _assistant(_call("list_files")),
        _tool({"status": "success", "files": [{"path": "package.json"}]}),
        _assistant(_call("create_file", path="index.html", content="<h1>ok</h1>")),
        _tool({"status": "success", "message": "Created index.html."}),
        _assistant(_call("create_file", path="later.css", content="body { color: red; }")),
        _tool({"status": "success", "message": "Created later.css."}),
    ])

    units, audit = mine_row(row, line_no=16)
    index_unit = next(unit for unit in units if unit.target_files == ["index.html"])

    assert not audit
    assert "later.css" not in index_unit.context_paths
    assert "later.css" not in index_unit.context_snapshot


def test_mining_advances_anchor_cut_to_end_of_parallel_tool_block():
    row = _row([
        _assistant(
            _call("create_file", path="src/index.css", content="old"),
            _call("create_file", path="src/App.tsx", content="app"),
        ),
        _tool({"status": "success", "message": "Created src/index.css."}),
        _tool({"status": "success", "message": "Created src/App.tsx."}),
        _assistant(
            _call("edit_file", path="src/index.css", context="old", replacement="mid"),
            _call("create_file", path="src/Page.tsx", content="page"),
            _call("create_file", path="src/routes.tsx", content="routes"),
        ),
        _tool({"status": "success", "message": "Edited src/index.css."}),
        _tool({"status": "success", "message": "Created src/Page.tsx."}),
        _tool({"status": "success", "message": "Created src/routes.tsx."}),
        _assistant(_call("edit_file", path="src/index.css", context="mid", replacement="final")),
        _tool({"status": "success", "message": "Edited src/index.css."}),
    ])

    units, _audit = mine_row(row, line_no=26)
    unit = next(unit for unit in units if unit.target_files == ["src/index.css"])

    assert unit.target_start_msg_idx == 8
    assert unit.target_end_msg_idx == 9
    assert [msg["role"] for msg in unit.target_messages] == ["assistant", "tool"]
    assert unit.context_snapshot["src/index.css"] == "mid"
    assert unit.context_snapshot["src/Page.tsx"] == "page"
    assert unit.context_snapshot["src/routes.tsx"] == "routes"

    unit.generated_query = "Finish the stylesheet update."
    sft = build_sft_row(unit)
    for idx, msg in enumerate(sft["prompt"]):
        calls = msg.get("tool_calls") or []
        if msg.get("role") != "assistant" or not calls:
            continue
        tool_count = 0
        for following in sft["prompt"][idx + 1 :]:
            if following.get("role") != "tool":
                break
            tool_count += 1
        assert tool_count == len(calls)


def test_merge_identical_spans_unions_context_snapshots():
    base = dict(
        unit_type="Refine",
        data_id="row",
        line_no=17,
        target_start_msg_idx=3,
        target_end_msg_idx=5,
        event_indices=[],
        raw_messages=[],
        target_messages=[],
        original_user_query="Build the app.",
    )
    units = [
        FileUnit(
            unit_id="17:a:3-5",
            target_files=["a.ts"],
            context_paths=["a.ts", "shared.ts"],
            context_snapshot={"a.ts": "a", "shared.ts": "shared"},
            **base,
        ),
        FileUnit(
            unit_id="17:b:3-5",
            target_files=["b.ts"],
            context_paths=["b.ts", "shared.ts"],
            context_snapshot={"b.ts": "b", "shared.ts": "shared"},
            **base,
        ),
    ]

    merged = merge_identical_spans(units)

    assert len(merged) == 1
    assert merged[0].unit_type == "MultiFile"
    assert merged[0].target_files == ["a.ts", "b.ts"]
    assert merged[0].context_snapshot == {
        "a.ts": "a",
        "b.ts": "b",
        "shared.ts": "shared",
    }


def test_write_closure_filter_keeps_repeated_writes_to_same_target_file():
    unit = FileUnit(
        unit_id="row:index.html:1-2",
        unit_type="Refine",
        data_id="row",
        line_no=24,
        target_files=["index.html"],
        context_paths=["index.html"],
        context_snapshot={"index.html": "old"},
        target_start_msg_idx=1,
        target_end_msg_idx=2,
        event_indices=[],
        raw_messages=[],
        target_messages=[
            _assistant(
                _call("edit_file", path="index.html", context="old", replacement="mid"),
                _call("edit_file", path="index.html", context="mid", replacement="new"),
            ),
            _tool({"status": "success", "message": "Edited index.html."}),
        ],
    )

    kept, audit = filter_write_closed_units([unit])

    assert target_write_paths(unit) == ["index.html", "index.html"]
    assert kept == [unit]
    assert audit == []


def test_write_closure_filter_drops_target_span_with_extra_write_path():
    unit = FileUnit(
        unit_id="row:index.html:1-2",
        unit_type="Add",
        data_id="row",
        line_no=25,
        target_files=["index.html"],
        context_paths=[],
        context_snapshot={},
        target_start_msg_idx=1,
        target_end_msg_idx=2,
        event_indices=[],
        raw_messages=[],
        target_messages=[
            _assistant(
                _call("create_file", path="index.html", content="<h1>ok</h1>"),
                _call("create_file", path="app.js", content="console.log('extra')"),
            ),
            _tool({"status": "success", "message": "Created index.html."}),
        ],
    )

    kept, audit = filter_write_closed_units([unit])

    assert kept == []
    assert audit[0]["reason"] == "filtered_non_closed_target_writes"
    assert audit[0]["target_files"] == ["index.html"]
    assert audit[0]["actual_write_paths"] == ["app.js", "index.html"]
    assert audit[0]["extra_write_paths"] == ["app.js"]
    assert audit[0]["missing_target_write_paths"] == []


def test_mining_filters_unit_when_target_span_writes_non_target_file():
    row = _row([
        _assistant(
            _call("create_file", path="index.html", content="<h1>ok</h1>"),
            _call("create_file", path="temp.txt", content="temporary"),
        ),
        _tool({"status": "success", "message": "Created index.html."}),
        _tool({"status": "success", "message": "Created temp.txt."}),
        _assistant(_call("delete_file", path="temp.txt")),
        _tool({"status": "success", "message": "Deleted temp.txt."}),
    ])

    units, audit = mine_row(row, line_no=26)

    assert units == []
    assert any(item["reason"] == "filtered_non_closed_target_writes" for item in audit)


def test_unit_filter_drops_target_span_containing_execute_bash():
    unit = FileUnit(
        unit_id="row:.biomeignore:83-84",
        unit_type="Add",
        data_id="row",
        line_no=83,
        target_files=[".biomeignore"],
        context_paths=[],
        context_snapshot={},
        target_start_msg_idx=83,
        target_end_msg_idx=84,
        event_indices=[],
        raw_messages=[],
        target_messages=[
            _assistant(
                _call(
                    "str_replace_editor",
                    command="create",
                    path="/workspace/app-abc/.biomeignore",
                    file_text="src/index.html\n",
                ),
                _call(
                    "execute_bash",
                    command="cd /workspace/app-abc && pnpm run lint",
                    timeout=60,
                ),
            ),
            _tool_text("File created successfully at: /workspace/app-abc/.biomeignore"),
        ],
        source_name="miaoda_non_required",
        raw_tools=[{"type": "function", "function": {"name": "str_replace_editor"}}],
    )
    args = Namespace(min_target_chars=0, max_target_chars=200000, max_context_chars=400000)

    assert _unit_skip_reason(unit, args) == "target_contains_shell_target"


def test_unit_filter_drops_target_span_containing_webdev_bash():
    unit = FileUnit(
        unit_id="row:src/App.tsx:8-12",
        unit_type="Add",
        data_id="row",
        line_no=8,
        target_files=["src/App.tsx"],
        context_paths=[],
        context_snapshot={},
        target_start_msg_idx=8,
        target_end_msg_idx=12,
        event_indices=[],
        raw_messages=[],
        target_messages=[
            _assistant(
                _call(
                    "create_file",
                    path="src/App.tsx",
                    content="export default function App() { return null }\n",
                )
            ),
            _tool_text("Created src/App.tsx."),
            _assistant(
                _call(
                    "bash",
                    command="set -o pipefail; npm run build 2>&1 | tee /tmp/build.log",
                    description="Run production build",
                )
            ),
        ],
        source_name="webdev_ready",
        raw_tools=[
            {"type": "function", "function": {"name": "list_files"}},
            {"type": "function", "function": {"name": "read_file"}},
            {"type": "function", "function": {"name": "bash"}},
        ],
    )
    args = Namespace(min_target_chars=0, max_target_chars=200000, max_context_chars=400000)

    assert _unit_skip_reason(unit, args) == "target_contains_shell_target"


def test_mining_keeps_refine_after_unknown_existing_file_gets_known_intermediate_state():
    row = _row([
        _assistant(_call("list_files")),
        _tool({"status": "success", "files": [{"path": "index.html"}]}),
        _assistant(_call("create_file", path="index.html", content="<h1>bad</h1>")),
        _tool({"status": "success", "message": "Created index.html."}),
        _assistant(_call("edit_file", path="index.html", context="bad", replacement="ok")),
        _tool({"status": "success", "message": "Edited index.html."}),
    ])

    units, audit = mine_row(row, line_no=13)

    assert not audit
    assert len(units) == 1
    assert units[0].unit_type == "Refine"
    assert units[0].context_snapshot["index.html"] == "<h1>bad</h1>"


def test_sft_row_uses_query_first_and_masks_target_assistant_only():
    row = _row([
        _assistant(_call("create_file", path="index.html", content="<h1>ok</h1>")),
        _tool({"status": "success", "message": "Created index.html."}),
    ])
    units, _audit = mine_row(row, line_no=9)
    unit = units[0]
    unit.generated_query = "Create the missing page."
    unit.query_status = "ok"

    sft = build_sft_row(unit)

    assert sft["messages"][0]["role"] == "user"
    assert sft["messages"][0]["loss_mask"] == 0
    assert any(m["role"] == "assistant" and m["loss_mask"] == 1 for m in sft["messages"])
    assert all(m["loss_mask"] == 0 for m in sft["messages"] if m["role"] == "tool")


def test_sft_prepends_original_system_prompt_with_zero_label():
    row = _row([
        _assistant(_call("create_file", path="index.html", content="<h1>ok</h1>")),
        _tool({"status": "success", "message": "Created index.html."}),
    ])
    row["prompt"].insert(
        0,
        {
            "role": "system",
            "content": [{"type": "text", "text": "Use the provided file tools only."}],
        },
    )
    units, _audit = mine_row(row, line_no=19)
    unit = unit_from_json(unit_to_json(units[0]))
    unit.generated_query = "Create the page."
    unit.query_status = "ok"

    sft = build_sft_row(unit)

    assert unit.row_meta["system_prompt"] == "Use the provided file tools only."
    assert sft["prompt"][0] == {
        "role": "system",
        "content": [{"type": "text", "text": "Use the provided file tools only."}],
    }
    assert sft["labels"][0] == 0
    assert sft["prompt"][1]["role"] == "user"
    assert sft["labels"][1] == 0
    assert len(sft["labels"]) == len(sft["prompt"])


def test_sft_exports_eb5_prompt_labels_and_fixed_candidate_without_reasoning():
    row = _row([
        _assistant(
            _call("create_file", path="index.html", content="<h1>ok</h1>"),
            reasoning_content="hidden reasoning",
        ),
        _tool({"status": "success", "message": "Created index.html."}),
    ])
    row["tools"] = [
        {
            "type": "function",
            "function": {
                "name": "create_file",
                "description": "",
                "parameters": {"type": "object", "properties": {}, "required": []},
                "strict": True,
            },
        }
    ]
    units, _audit = mine_row(row, line_no=29)
    unit = units[0]
    unit.generated_query = "Create the page."
    unit.query_status = "ok"
    unit.raw_tools = row["tools"]

    sft = build_sft_row(unit)

    assert len(sft["labels"]) == len(sft["prompt"])
    assert any(label == 1 for label in sft["labels"])
    assert sft["tools"] == row["tools"]
    assert sft["candidates"] == [[{"role": "assistant", "content": [{"type": "text", "text": "Done."}]}]]
    assert "reasoning_content" not in json.dumps(sft["prompt"], ensure_ascii=False)
    assert "tool_calls" not in json.dumps(sft["candidates"], ensure_ascii=False)
    assert sft["meta"]["schema_version"] == "EB5"


def test_tool_diversity_keeps_used_tools_across_tool_name_shapes():
    row = {
        "data_id": "row-tool-diverse",
        "source_data_id": "source-tool-diverse",
        "unit_id": "unit-tool-diverse",
        "line_no": 41,
        "prompt": [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "used_function"}},
                    {"function_call": {"name": "used_function_call"}},
                    {"functionCall": {"name": "used_function_call_camel"}},
                    {"tool_call": {"function_name": "used_tool_call"}},
                    {"tool": {"tool_name": "used_tool"}},
                    {"name": "used_top_level"},
                ],
            }
        ],
        "tools": [
            {"type": "function", "function": {"name": "used_function"}},
            {"type": "function", "function_call": {"name": "used_function_call"}},
            {"type": "function", "functionCall": {"name": "used_function_call_camel"}},
            {"type": "function", "tool_call": {"function_name": "used_tool_call"}},
            {"type": "function", "tool": {"tool_name": "used_tool"}},
            {"type": "function", "name": "used_top_level"},
            {"type": "function", "function": {"name": "unused_function"}},
            {"type": "function", "name": "unused_top_level"},
            {"type": "function", "function": {"description": "kept because unnamed"}},
        ],
    }

    for seed in range(100):
        diversified, stats = diversify_sft_row_tools(row, seed=seed)
        if stats["dropped_tools"]:
            break
    else:
        raise AssertionError("expected at least one seed to drop an unused tool")

    ok, missing, unresolved = row_tools_cover_prompt(diversified)
    remaining_names = {tool_object_name(tool) for tool in diversified["tools"]}

    assert ok
    assert missing == []
    assert unresolved == 0
    assert stats["dropped_tools"] > 0
    assert {
        "used_function",
        "used_function_call",
        "used_function_call_camel",
        "used_tool_call",
        "used_tool",
        "used_top_level",
    }.issubset(remaining_names)
    assert any(not tool_object_name(tool) for tool in diversified["tools"])


def test_tool_diversity_skips_rows_with_unresolved_prompt_tool_call_name():
    row = {
        "data_id": "row-unresolved-tool",
        "source_data_id": "source-unresolved-tool",
        "unit_id": "unit-unresolved-tool",
        "line_no": 42,
        "prompt": [{"role": "assistant", "content": "", "tool_calls": [{"arguments": {}}]}],
        "tools": [
            {"type": "function", "function": {"name": "unused_function"}},
            {"type": "function", "function": {"name": "another_unused_function"}},
        ],
    }

    diversified, stats = diversify_sft_row_tools(row, seed=20260614)

    assert diversified["tools"] == row["tools"]
    assert stats["status"] == "skip_unresolved_tool_call_name"
    assert stats["unresolved_tool_calls"] == 1


def test_miaoda_sft_context_uses_str_replace_editor_tools():
    unit = FileUnit(
        unit_id="u-miaoda",
        unit_type="Add",
        data_id="row",
        line_no=30,
        target_files=["src/App.tsx"],
        context_paths=["src/App.tsx"],
        context_snapshot={"src/App.tsx": "export default function App() { return null }"},
        target_start_msg_idx=1,
        target_end_msg_idx=2,
        event_indices=[],
        raw_messages=[],
        target_messages=[
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "name": "str_replace_editor",
                        "arguments": {
                            "command": "create",
                            "path": "/workspace/app-abc/src/New.tsx",
                            "file_text": "export default 1",
                        },
                    }
                ],
            },
            _tool_text("File created successfully at: /workspace/app-abc/src/New.tsx"),
        ],
        source_name="miaoda_non_required",
        raw_tools=[
            {"type": "function", "function": {"name": "execute_bash"}},
            {"type": "function", "function": {"name": "str_replace_editor"}},
        ],
        generated_query="Add the new file.",
        query_status="ok",
    )

    sft = build_sft_row(unit)
    context_calls = [
        call
        for msg in sft["prompt"]
        for call in (msg.get("tool_calls") or [])
        if call.get("id", "").startswith("ctx_")
    ]

    assert context_calls
    assert {call["name"] for call in context_calls} == {"str_replace_editor"}
    assert all(call["arguments"]["command"] == "view" for call in context_calls)
    assert "list_files" not in json.dumps(sft["prompt"], ensure_ascii=False)
    assert "read_file" not in json.dumps(sft["prompt"], ensure_ascii=False)
    file_view_messages = [
        _content_text(m["content"])
        for m in sft["prompt"]
        if m["role"] == "tool" and "cat -n" in _content_text(m["content"])
    ]
    assert file_view_messages
    assert "\n     1 export default function App()" in file_view_messages[0]
    assert "\n     1\texport default function App()" not in file_view_messages[0]

    constructor_payload = json.loads(build_constructor_messages(unit)[1]["content"])
    constructor_context_calls = [
        call
        for msg in constructor_payload["context_snapshot_messages"]
        for call in (msg.get("tool_calls") or [])
    ]
    assert constructor_context_calls
    assert {call["name"] for call in constructor_context_calls} == {"str_replace_editor"}
    assert all(call["arguments"]["command"] == "view" for call in constructor_context_calls)


def test_webdev_ready_source_prefers_ready_files_by_normalized_filename(tmp_path):
    ready = tmp_path / "ready"
    webdev = tmp_path / "webdev"
    ready.mkdir()
    webdev.mkdir()
    ready_file = ready / "foo.margin_fixed.toolclean.lint_p95_removed.jsonl"
    duplicate_webdev = webdev / "foo.margin_fixed.jsonl"
    unique_webdev = webdev / "bar.jsonl"
    for path in (ready_file, duplicate_webdev, unique_webdev):
        path.write_text("{}\n", encoding="utf-8")

    source = parse_sources([f"webdev_ready={ready}", f"webdev_ready={webdev}"])[0]

    assert source.paths == [ready_file, unique_webdev]
    assert source.skipped_files == [
        {
            "path": str(duplicate_webdev),
            "reason": "duplicate_normalized_filename",
            "normalized_filename": "foo",
            "kept_path": str(ready_file),
        }
    ]


def test_preselect_filters_non_miaoda_rows_without_list_and_read_tools():
    row = _row([
        _assistant(_call("create_file", path="index.html", content="<h1>ok</h1>")),
        _tool({"status": "success", "message": "Created index.html."}),
    ])
    row["tools"] = [{"type": "function", "function": {"name": "create_file"}}]
    line = json.dumps(row, ensure_ascii=False)
    candidate, reason = _load_candidate_row(line, "webdev_ready", Path("input.jsonl"), 1)

    assert reason == ""
    assert candidate is not None
    assert _row_skip_reason(candidate, line) == "missing_list_read_tools"


def test_preselect_does_not_fallback_webdev_tools_from_messages():
    row = _row([
        _assistant(_call("list_files")),
        _tool({"status": "success", "files": [{"path": "package.json"}]}),
        _assistant(_call("read_file", path="package.json")),
        _tool({
            "status": "success",
            "file": {
                "path": "package.json",
                "content": "1: {}\n\n(End of file - 1 lines)",
            },
            "totalLines": 1,
        }),
        _assistant(_call("create_file", path="index.html", content="<h1>ok</h1>")),
        _tool({"status": "success", "message": "Created index.html."}),
    ])
    line = json.dumps(row, ensure_ascii=False)
    candidate, reason = _load_candidate_row(line, "webdev_ready", Path("input.jsonl"), 1)

    assert reason == ""
    assert candidate is not None
    assert candidate["tools"] == []
    assert _row_skip_reason(candidate, line) == "missing_list_read_tools"


def test_preselect_allows_rows_without_original_system_prompt():
    row = _row([
        _assistant(_call("read_file", path="index.html")),
        _tool({"status": "success", "file": {"path": "index.html", "content": ""}}),
        _assistant(_call("create_file", path="index.html", content="<h1>ok</h1>")),
        _tool({"status": "success", "message": "Created index.html."}),
    ])
    row["tools"] = [
        {"type": "function", "function": {"name": "list_files"}},
        {"type": "function", "function": {"name": "read_file"}},
        {"type": "function", "function": {"name": "create_file"}},
    ]
    line = json.dumps(row, ensure_ascii=False)
    candidate, reason = _load_candidate_row(line, "webdev_ready", Path("webdev.jsonl"), 1)

    assert reason == ""
    assert candidate is not None
    assert _row_skip_reason(candidate, line) == ""


def test_preselect_does_not_fallback_miaoda_tools_from_messages():
    row = _row([
        _assistant(
            _call(
                "str_replace_editor",
                command="create",
                path="/workspace/app-abc/src/App.tsx",
                file_text="export default 1",
            )
        ),
        _tool_text("File created successfully at: /workspace/app-abc/src/App.tsx"),
    ])
    line = json.dumps(row, ensure_ascii=False)
    candidate, reason = _load_candidate_row(line, "miaoda_non_required", Path("input.jsonl"), 1)

    assert reason == ""
    assert candidate is not None
    assert candidate["tools"] == []
    assert _row_skip_reason(candidate, line) == "missing_str_replace_editor_tool"


def test_unit_json_roundtrip_preserves_query_inputs():
    row = _row([
        _assistant(_call("create_file", path="index.html", content="<h1>ok</h1>")),
        _tool({"status": "success", "message": "Created index.html."}),
    ])
    units, _audit = mine_row(row, line_no=10)

    restored = unit_from_json(unit_to_json(units[0]))

    assert restored.original_user_query == "Build the app."
    assert restored.target_messages


def test_query_constructor_payload_includes_unit_scope():
    row = _row([
        _assistant(
            _call("create_file", path="index.html", content="<h1>ok</h1>"),
            reasoning_content="do not send this",
        ),
        _tool({"status": "success", "message": "Created index.html."}),
    ])
    units, _audit = mine_row(row, line_no=22)

    messages = build_constructor_messages(units[0])
    payload = json.loads(messages[1]["content"])

    assert "target_span" in messages[0]["content"]
    assert "unit_type" not in payload
    assert payload["target_files"] == ["index.html"]
    assert "reasoning_content" not in json.dumps(payload["target_span"], ensure_ascii=False)


def test_query_constructor_uses_prompt_override():
    row = _row([
        _assistant(_call("create_file", path="index.html", content="<h1>ok</h1>")),
        _tool({"status": "success", "message": "Created index.html."}),
    ])
    units, _audit = mine_row(row, line_no=23)

    messages = build_constructor_messages(units[0], system_prompt="custom query prompt")

    assert messages[0]["content"] == "custom query prompt"


def test_generate_with_retries_preserves_leak_failed(monkeypatch):
    unit = FileUnit(
        unit_id="u-leak",
        unit_type="Add",
        data_id="row",
        line_no=31,
        target_files=["index.html"],
        context_snapshot={},
        context_paths=[],
        target_start_msg_idx=1,
        target_end_msg_idx=2,
        event_indices=[],
        raw_messages=[],
        target_messages=[
            _assistant(_call("create_file", path="index.html", content="<h1>secret</h1>")),
            _tool({"status": "success", "message": "Created index.html."}),
        ],
    )

    monkeypatch.setattr(
        dataset_module,
        "generate_query_for_unit",
        lambda _unit, _client: ("Create <h1>secret</h1>", "generated"),
    )
    monkeypatch.setattr(dataset_module, "check_query_leakage", lambda _query, _unit: ["target_leak"])

    dataset_module._generate_with_retries(unit, object(), max_retries=1)

    assert unit.query_status == "leak_failed"
    assert unit.query_notes == "generated"
    assert unit.leak_warnings == ["target_leak"]


def test_generate_queries_honors_query_shard_size(tmp_path):
    root = tmp_path / "dataset"
    base = root / "webdev_ready"
    (base / "filtered_unit_shards").mkdir(parents=True)
    (base / "query_shards").mkdir()
    (base / "manifests").mkdir()
    rows = []
    for idx in range(5):
        unit = FileUnit(
            unit_id=f"u-{idx}",
            unit_type="Add",
            data_id=f"row-{idx}",
            line_no=idx + 1,
            target_files=[f"file{idx}.txt"],
            context_snapshot={},
            context_paths=[],
            target_start_msg_idx=1,
            target_end_msg_idx=2,
            event_indices=[],
            raw_messages=[],
            target_messages=[
                _assistant(_call("create_file", path=f"file{idx}.txt", content="x")),
                _tool({"status": "success", "message": "Created file."}),
            ],
        )
        rows.append(unit_to_json(unit))
    (base / "filtered_unit_shards" / "filtered-units-00000.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    args = Namespace(
        resume=False,
        mock_query=True,
        llm_config=None,
        model=None,
        workers=1,
        max_retries=0,
        target_per_source=None,
        source_target_quota=[],
        query_shard_size=2,
        unit_shard_size=5,
    )

    manifest = dataset_module.generate_queries("webdev_ready", root, args)

    assert [Path(path).name for path in manifest["query_shards"]] == [
        "queries-00000.jsonl",
        "queries-00001.jsonl",
        "queries-00002.jsonl",
    ]
    assert [
        sum(1 for _line in Path(path).read_text(encoding="utf-8").splitlines())
        for path in manifest["query_shards"]
    ] == [2, 2, 1]
    assert [item["input_start"] for item in manifest["shard_manifests"]] == [0, 2, 4]
    assert [item["input_end"] for item in manifest["shard_manifests"]] == [2, 4, 5]


def test_leakage_detects_verbatim_target_code_line():
    row = _row([
        _assistant(_call("create_file", path="index.html", content="<script>const secretImplementationValue = 42; const anotherUniqueTargetOnlyThing = true;</script>")),
        _tool({"status": "success", "message": "Created index.html."}),
    ])
    units, _audit = mine_row(row, line_no=11)

    warnings = check_query_leakage(
        "Please add <script>const secretImplementationValue = 42; const anotherUniqueTargetOnlyThing = true;</script>",
        units[0],
    )

    assert warnings


def test_webdev_style_client_uses_raw_authorization(monkeypatch):
    monkeypatch.setenv("EDITMINER_TEST_KEY", "raw-key")
    cfg = LLMConfig(
        base_url="http://example.invalid/v1",
        model="m",
        api_key_env="EDITMINER_TEST_KEY",
        auth_prefix="",
    )
    client = OpenAICompatibleClient(cfg)

    assert client._auth_value() == "raw-key"
    assert client._chat_completions_url() == "http://example.invalid/v1/chat/completions"


def test_llm_config_inline_api_key_takes_precedence(monkeypatch):
    monkeypatch.setenv("EDITMINER_TEST_KEY", "env-key")
    cfg = LLMConfig(
        base_url="http://example.invalid/v1",
        model="m",
        api_key_env="EDITMINER_TEST_KEY",
        api_key="Bearer inline-key",
        auth_prefix="",
    )
    client = OpenAICompatibleClient(cfg)

    assert client._auth_value() == "Bearer inline-key"


def test_messages_endpoint_uses_exact_url_and_normalizes_response(monkeypatch):
    monkeypatch.setenv("EDITMINER_TEST_KEY", "raw-key")
    cfg = LLMConfig(
        base_url="https://example.invalid/v1/messages",
        model="deepseek-v4-flash",
        api_key_env="EDITMINER_TEST_KEY",
        api_style="messages",
        auth_prefix="",
        max_tokens=2048,
    )
    client = OpenAICompatibleClient(cfg)

    payload = client._build_payload(
        [
            {"role": "system", "content": "judge strictly"},
            {"role": "user", "content": [{"type": "text", "text": "trajectory"}]},
        ]
    )
    response = client._normalize_response({"content": [{"type": "text", "text": "{\"keep\": true}"}]})

    assert client._request_url() == "https://example.invalid/v1/messages"
    assert payload["model"] == "deepseek-v4-flash"
    assert payload["max_tokens"] == 2048
    assert payload["system"] == "judge strictly"
    assert payload["messages"] == [{"role": "user", "content": "trajectory"}]
    assert response["choices"][0]["message"]["content"] == "{\"keep\": true}"


def test_judge_stratified_sample_preserves_unit_type_mix():
    rows = [
        {"unit_id": f"add-{i}", "unit_type": "Add", "query_status": "ok"}
        for i in range(10)
    ] + [
        {"unit_id": f"refine-{i}", "unit_type": "Refine", "query_status": "ok"}
        for i in range(5)
    ] + [
        {"unit_id": f"repair-{i}", "unit_type": "AddRepair", "query_status": "ok"}
        for i in range(5)
    ]

    selected = stratified_sample(rows, sample_size=10, seed=1)
    counts = {}
    for row in selected:
        counts[row["unit_type"]] = counts.get(row["unit_type"], 0) + 1

    assert len(selected) == 10
    assert counts == {"Add": 5, "AddRepair": 2, "Refine": 3}


def test_judge_prompt_payload_contains_query_context_and_target_span():
    unit = {
        "unit_id": "u1",
        "unit_type": "Add",
        "target_files": ["index.html"],
        "original_user_query": "Build the app.",
        "generated_query": "Create a landing page.",
        "context_snapshot": {"package.json": "{}"},
        "context_paths": ["package.json"],
        "target_messages": [
            _assistant(_call("create_file", path="index.html", content="<h1>Hello</h1>")),
            _tool({"status": "success", "message": "Created index.html."}),
        ],
    }

    messages = build_judge_messages(unit, max_target_chars=10000, max_field_chars=1000)
    payload = json.loads(messages[1]["content"])

    assert "query-quality judge" in messages[0]["content"]
    assert "precision_score" in messages[0]["content"]
    assert "coverage_score" in messages[0]["content"]
    assert "actionability_score" in messages[0]["content"]
    assert "adjacent_step_drift_score" not in messages[0]["content"]
    assert "leakage_risk_score" not in messages[0]["content"]
    assert payload["generated_query"] == "Create a landing page."
    assert payload["original_user_query"] == "Build the app."
    assert payload["target_files"] == ["index.html"]
    assert payload["context_summary"]["snapshot_paths"] == ["package.json"]
    assert payload["target_span"]["messages"][0]["tool_calls"][0]["name"] == "create_file"


def test_judge_resume_keeps_only_existing_ok_results(tmp_path):
    result_path = tmp_path / "judge_results.jsonl"
    rows = [
        {"unit_id": "u1", "judge_status": "error"},
        {"unit_id": "u2", "judge_status": "ok", "overall_score": 5},
        {"unit_id": "u3", "judge_status": "ok", "overall_score": 4},
    ]
    result_path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )

    kept = prepare_resume_results(
        result_path,
        [{"unit_id": "u1"}, {"unit_id": "u2"}],
    )
    rewritten = [json.loads(line) for line in result_path.read_text(encoding="utf-8").splitlines()]

    assert kept == [{"unit_id": "u2", "judge_status": "ok", "overall_score": 5}]
    assert rewritten == kept
    assert result_path.with_name("judge_results.pre_resume.jsonl").exists()


def test_final_sft_quota_defaults_to_seventy_percent_miaoda():
    args = Namespace(final_source_quota=[], final_total=200000, target_per_source=None, final_miaoda_share=0.70)
    source_names = ["miaoda_non_required", "miaoda_toolcalls", "webdev_ready"]

    quotas = _final_source_quotas(args, source_names)

    assert quotas == {
        "miaoda_non_required": 70000,
        "miaoda_toolcalls": 70000,
        "webdev_ready": 60000,
    }


def test_final_sft_quota_rebalances_short_source_to_available_fill():
    quotas = {
        "miaoda_non_required": 70000,
        "miaoda_toolcalls": 70000,
        "webdev_ready": 60000,
    }
    available = {
        "miaoda_non_required": 60000,
        "miaoda_toolcalls": 80000,
        "webdev_ready": 70000,
    }

    balanced = _rebalance_quotas(quotas, available, list(quotas))

    assert balanced == {
        "miaoda_non_required": 60000,
        "miaoda_toolcalls": 80000,
        "webdev_ready": 60000,
    }
