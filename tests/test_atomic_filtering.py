import json
import shutil
from argparse import Namespace

import pytest

from edit_miner.filtering.delta_score import merge_delta_scores, score_delta_rows
from edit_miner.filtering.judge import (
    attach_route_decision,
    compact_judge_payload,
    decide_stage1_keep,
    judge_routed_rows,
    normalize_judge_response,
)
from edit_miner.filtering.route import (
    analyze_package_project_readiness,
    apply_target_edits,
    materialize_files,
    parse_atomic_row,
    route_atomic_rows,
    route_from_build_status,
    run_build_comparison,
)
from edit_miner.filtering.select import SelectionConfig, select_atomic_samples, select_scored_rows


def _assistant(*tool_calls, text=""):
    return {
        "role": "assistant",
        "content": [{"type": "text", "text": text}],
        "tool_calls": list(tool_calls),
    }


def _user(text):
    return {"role": "user", "content": [{"type": "text", "text": text}]}


def _tool(text):
    return {"role": "tool", "content": text}


def _tool_call(name, **arguments):
    return {"name": name, "arguments": arguments}


def _judge_json(scores, *, reject_flags=None, d2_loop_complete=False):
    return {
        "problem_solved": "improves the app behavior",
        "dimension_scores": {f"D{i}": scores.get(f"D{i}", 0) for i in range(1, 7)},
        "dimension_evidence": {f"D{i}": "" for i in range(1, 7)},
        "d2_loop_complete": d2_loop_complete,
        "reject_flags": reject_flags or [],
        "confidence": 0.8,
    }


def test_parse_atomic_row_keeps_prompt_context_and_candidate_writes():
    row = {
        "data_id": "row-1",
        "prompt": [
            _user("Build the app."),
            _assistant(_tool_call("read_file", path="src/App.tsx")),
            _tool('{"status":"success","file":{"path":"src/App.tsx","content":"old"}}'),
        ],
        "candidates": [
            [
                _assistant(
                    _tool_call(
                        "edit_file",
                        path="src/App.tsx",
                        context="old",
                        replacement="new",
                    )
                )
            ]
        ],
    }

    parsed = parse_atomic_row(row, include_source_row=False)

    assert parsed["data_id"] == "row-1"
    assert parsed["query"] == "Build the app."
    assert parsed["without_edit_files"] == {"src/App.tsx": "old"}
    assert parsed["with_edit_files"] == {"src/App.tsx": "new"}
    assert parsed["target_edits"][0]["op"] == "edit_file"
    assert parsed["target_edits"][0]["path"] == "src/App.tsx"


def test_apply_target_edits_applies_create_file_without_tool_response():
    final_files, edits, audit = apply_target_edits(
        {},
        [_assistant(_tool_call("create_file", path="src/App.tsx", content="export default null;"))],
    )

    assert final_files["src/App.tsx"] == "export default null;"
    assert edits[0]["status"] == "applied"
    assert audit == []


def test_apply_target_edits_applies_edit_file_without_tool_response():
    final_files, edits, _audit = apply_target_edits(
        {"src/App.tsx": "const label = 'old';"},
        [
            _assistant(
                _tool_call(
                    "edit_file",
                    path="src/App.tsx",
                    context="old",
                    replacement="new",
                )
            )
        ],
    )

    assert final_files["src/App.tsx"] == "const label = 'new';"
    assert edits[0]["op"] == "edit_file"


def test_apply_target_edits_applies_delete_file_without_tool_response():
    final_files, edits, _audit = apply_target_edits(
        {"src/App.tsx": "export default null;"},
        [_assistant(_tool_call("delete_file", path="src/App.tsx"))],
    )

    assert "src/App.tsx" not in final_files
    assert edits[0]["op"] == "delete_file"


def test_apply_target_edits_applies_str_replace_editor_without_tool_response():
    final_files, edits, _audit = apply_target_edits(
        {"src/App.tsx": "const label = 'old';"},
        [
            _assistant(
                _tool_call(
                    "str_replace_editor",
                    command="str_replace",
                    path="/workspace/app/src/App.tsx",
                    old_str="old",
                    new_str="new",
                )
            )
        ],
    )

    assert final_files["src/App.tsx"] == "const label = 'new';"
    assert edits[0]["path"] == "src/App.tsx"


def test_route_from_build_status_marks_failed_counterfactual_as_keep():
    result = route_from_build_status(
        {"target_edits": [{"path": "src/App.tsx"}], "build_counterfactual_status": "failed"}
    )

    assert result == "keep_build_required"


def test_route_from_build_status_marks_passing_counterfactual_as_llm_needed():
    result = route_from_build_status(
        {"target_edits": [{"path": "src/App.tsx"}], "build_counterfactual_status": "passed"}
    )

    assert result == "needs_llm"


def test_build_comparison_marks_target_fixing_build_as_keep():
    result = run_build_comparison(
        {"app.txt": "broken"},
        {"app.txt": "fixed"},
        "grep -q fixed app.txt",
    )

    assert result["before"]["status"] == "failed"
    assert result["after"]["status"] == "passed"
    assert result["status"] == "fixed_by_target"
    assert (
        route_from_build_status(
            {"target_edits": [{"path": "app.txt"}], "build_comparison_status": result["status"]}
        )
        == "keep_build_required"
    )


def test_build_comparison_skips_package_build_without_root_package_json():
    result = run_build_comparison(
        {"src/App.tsx": "old"},
        {"src/App.tsx": "new"},
        "npm run build --silent",
    )

    assert result["status"] == "skipped_incomplete_project"
    assert result["reason"] == "before_after_incomplete_project"
    assert result["before"]["status"] == "not_run"
    assert result["preflight"]["before"]["reason"] == "missing_root_package_json"
    assert (
        route_from_build_status(
            {"target_edits": [{"path": "src/App.tsx"}], "build_comparison_status": result["status"]}
        )
        == "needs_llm_without_build"
    )


def test_build_comparison_skips_repo_package_build_script_without_root_package_json():
    result = run_build_comparison(
        {"src/App.tsx": "old"},
        {"src/App.tsx": "new"},
        "bash /repo/analysis/filter_atomic_package_build.sh",
    )

    assert result["status"] == "skipped_incomplete_project"
    assert result["preflight"]["before"]["reason"] == "missing_root_package_json"


def test_build_comparison_skips_placeholder_package_build_script():
    package = json.dumps(
        {"scripts": {"build": "echo 'Do not use this command, only use lint to check'"}},
        ensure_ascii=False,
    )
    result = run_build_comparison(
        {"package.json": package},
        {"package.json": package, "src/App.tsx": "new"},
        "npm run build --silent",
    )

    assert result["status"] == "skipped_incomplete_project"
    assert result["preflight"]["before"]["reason"] == "placeholder_npm_script"


def test_build_comparison_skips_package_script_with_missing_local_refs():
    package = json.dumps(
        {"scripts": {"lint": "tsgo -p tsconfig.check.json; .rules/testBuild.sh"}},
        ensure_ascii=False,
    )
    result = run_build_comparison(
        {"package.json": package},
        {"package.json": package, "src/App.tsx": "new"},
        "npm run lint --silent",
    )

    assert result["status"] == "skipped_incomplete_project"
    assert result["preflight"]["before"]["reason"] == "missing_script_local_refs"
    assert result["preflight"]["before"]["missing_refs"] == ["tsconfig.check.json", ".rules/testBuild.sh"]


def test_package_project_readiness_skips_missing_alias_import_without_config():
    package = json.dumps({"scripts": {"build": "next build"}}, ensure_ascii=False)

    result = analyze_package_project_readiness(
        {
            "package.json": package,
            "src/app/page.tsx": "import db from '@/db'; export default function Page() { return db; }",
        },
        "bash /repo/analysis/filter_atomic_package_build.sh",
    )

    assert result["status"] == "incomplete"
    assert result["reason"] == "missing_local_import_refs"
    assert result["missing_imports"][0]["reason"] == "missing_alias_config"


def test_package_project_readiness_accepts_alias_import_with_root_target():
    package = json.dumps({"scripts": {"build": "next build"}}, ensure_ascii=False)

    result = analyze_package_project_readiness(
        {
            "package.json": package,
            "tsconfig.json": json.dumps({"compilerOptions": {"paths": {"@/*": ["./*"]}}}),
            "app/page.tsx": "import db from '@/lib/db'; export default function Page() { return db; }",
            "lib/db.ts": "export default 'ok';",
        },
        "bash /repo/analysis/filter_atomic_package_build.sh",
    )

    assert result == {"status": "ready", "reason": "package_script_ready", "script": "build"}


def test_build_comparison_runs_ready_package_build_script():
    if shutil.which("npm") is None:
        pytest.skip("npm is required for package build smoke")

    package = json.dumps({"scripts": {"build": "grep -q fixed app.txt"}}, ensure_ascii=False)
    result = run_build_comparison(
        {"package.json": package, "app.txt": "broken"},
        {"package.json": package, "app.txt": "fixed"},
        "npm run build --silent",
    )

    assert result["preflight"]["status"] == "ready"
    assert result["before"]["status"] == "failed"
    assert result["after"]["status"] == "passed"
    assert result["status"] == "fixed_by_target"


def test_run_build_comparison_timeout_result_is_json_serializable():
    result = run_build_comparison(
        {"app.py": "import time; time.sleep(1)"},
        {"app.py": "import time; time.sleep(1)"},
        "python app.py",
        timeout_s=0.01,
    )

    assert result["before"]["status"] == "failed"
    assert result["before"]["reason"] == "timeout"
    json.dumps(result)


def test_route_from_build_status_marks_target_breaking_build_as_reject():
    result = route_from_build_status(
        {"target_edits": [{"path": "app.txt"}], "build_comparison_status": "broken_by_target"}
    )

    assert result == "reject_build_regression"


def test_materialize_files_rejects_path_traversal(tmp_path):
    escape = tmp_path.parent / f"{tmp_path.name}_escape.txt"
    if escape.exists():
        escape.unlink()

    materialize_files(
        tmp_path,
        {
            f"../{escape.name}": "bad",
            "src/App.tsx": "ok",
        },
    )

    assert not escape.exists()
    assert (tmp_path / "src" / "App.tsx").read_text(encoding="utf-8") == "ok"


def test_route_atomic_rows_writes_slim_rows_by_default(tmp_path):
    input_path = tmp_path / "input.jsonl"
    output_dir = tmp_path / "route"
    row = {
        "data_id": "row-1",
        "prompt": [
            _user("Build the app."),
            _assistant(_tool_call("read_file", path="src/App.tsx")),
            _tool('{"status":"success","file":{"path":"src/App.tsx","content":"old"}}'),
        ],
        "candidates": [
            [
                _assistant(
                    _tool_call(
                        "edit_file",
                        path="src/App.tsx",
                        context="old",
                        replacement="new",
                    )
                )
            ]
        ],
    }
    input_path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")

    manifest = route_atomic_rows(
        Namespace(
            input=input_path,
            output_dir=output_dir,
            limit=None,
            build_command=None,
            build_timeout_s=120,
            workers=1,
            include_source_row=False,
            omit_source_row=False,
            include_file_snapshots=False,
        )
    )
    routed = json.loads((output_dir / "routed.jsonl").read_text(encoding="utf-8").splitlines()[0])

    assert manifest["output_schema"] == "slim"
    assert "source_row" not in routed
    assert "without_edit_files" not in routed
    assert "with_edit_files" not in routed
    assert routed["context_file_paths"] == ["src/App.tsx"]
    assert routed["stage1_route"] == "needs_llm_without_build"


def test_route_atomic_rows_parallel_preserves_order_and_manifest_workers(tmp_path):
    input_path = tmp_path / "input.jsonl"
    output_dir = tmp_path / "route"
    rows = [
        {
            "data_id": "row-1",
            "prompt": [_user("Create the first file.")],
            "candidates": [[_assistant(_tool_call("create_file", path="a.txt", content="first"))]],
        },
        {
            "data_id": "row-2",
            "prompt": [_user("Create the second file.")],
            "candidates": [[_assistant(_tool_call("create_file", path="b.txt", content="second"))]],
        },
    ]
    input_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )

    manifest = route_atomic_rows(
        Namespace(
            input=input_path,
            output_dir=output_dir,
            limit=None,
            build_command=None,
            build_timeout_s=600,
            workers=2,
            include_source_row=False,
            omit_source_row=False,
            include_file_snapshots=False,
        )
    )
    routed = [json.loads(line) for line in (output_dir / "routed.jsonl").read_text(encoding="utf-8").splitlines()]

    assert manifest["workers"] == 2
    assert manifest["build_timeout_s"] == 600
    assert [row["data_id"] for row in routed] == ["row-1", "row-2"]
    assert [row["source_line_no"] for row in routed] == [1, 2]


def test_route_decision_keeps_build_required_without_llm_override():
    judged = attach_route_decision(
        {"stage1_route": "keep_build_required", "query": "fix build", "data_id": "row-1"}
    )

    assert judged is not None
    assert judged["stage1_keep"] is True
    assert judged["stage1_decision"] == "keep"
    assert judged["stage1_reason"] == "build_fixed_by_target"


def test_normalize_judge_response_accepts_dimension_score_at_threshold():
    result = normalize_judge_response(json.dumps(_judge_json({"D1": 3})))
    decision = decide_stage1_keep(result)

    assert result["problem_solved"] == "improves the app behavior"
    assert result["dimension_scores"]["D1"] == 3
    assert decision["keep"] is True
    assert decision["reason"] == "max_score_ge_2"


def test_normalize_judge_response_rejects_bad_json():
    result = normalize_judge_response("{not json")
    decision = decide_stage1_keep(result)

    assert "invalid_output" in result["reject_flags"]
    assert decision["keep"] is False
    assert decision["reason"] == "strong_reject"


def test_normalize_judge_response_rejects_strong_flag():
    result = normalize_judge_response(json.dumps(_judge_json({"D1": 3}, reject_flags=["format_only"])))
    decision = decide_stage1_keep(result)

    assert decision["keep"] is False
    assert decision["reason"] == "strong_reject"


@pytest.mark.parametrize("score", [0, 1])
def test_normalize_judge_response_rejects_scores_below_default_threshold(score):
    result = normalize_judge_response(json.dumps(_judge_json({"D1": score})))
    decision = decide_stage1_keep(result)

    assert decision["keep"] is False


def test_compact_judge_payload_excludes_heavy_route_fields():
    payload = compact_judge_payload(
        {
            "sample_id": "row-1",
            "query": "fix app",
            "target_edits": [{"path": "src/App.tsx", "after_content": "new"}],
            "build_preflight_status": "skipped",
            "build_preflight_reason": "before_after_incomplete_project",
            "build_preflight": {
                "before": {"reason": "missing_script_local_refs", "missing_refs": ["tsconfig.check.json"]},
                "after": {"reason": "missing_script_local_refs", "missing_refs": ["tsconfig.check.json"]},
            },
            "source_row": {"prompt": ["heavy"]},
            "without_edit_files": {"src/App.tsx": "old"},
            "with_edit_files": {"src/App.tsx": "new"},
        },
        max_payload_chars=10000,
        max_field_chars=1000,
    )

    trajectory = payload["trajectory"]
    assert trajectory["sample_id"] == "row-1"
    assert "source_row" not in trajectory
    assert "without_edit_files" not in trajectory
    assert "with_edit_files" not in trajectory
    assert trajectory["build_preflight_reason"] == "before_after_incomplete_project"
    assert trajectory["build_preflight"]["before"]["missing_refs"] == ["tsconfig.check.json"]


def test_judge_routed_rows_writes_mock_results_without_loading_all_rows(tmp_path):
    routed_path = tmp_path / "routed.jsonl"
    output_dir = tmp_path / "judge"
    routed_rows = [
        {
            "data_id": "build-keep",
            "query": "fix build",
            "target_edits": [{"path": "src/App.tsx"}],
            "stage1_route": "keep_build_required",
        },
        {
            "data_id": "llm-keep",
            "query": "change app",
            "target_files": ["src/App.tsx"],
            "target_messages": [],
            "target_edits": [{"path": "src/App.tsx"}],
            "stage1_route": "needs_llm",
        },
    ]
    routed_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in routed_rows),
        encoding="utf-8",
    )

    manifest = judge_routed_rows(
        Namespace(
            routed=routed_path,
            output_dir=output_dir,
            llm_config="unused.yaml",
            model=None,
            workers=4,
            max_retries=2,
            mock_judge=True,
            include_low_priority=False,
            limit=None,
            max_payload_chars=60000,
            max_field_chars=12000,
        )
    )
    judged_rows = [
        json.loads(line)
        for line in (output_dir / "judged.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    assert manifest["rows"] == 2
    assert [row["data_id"] for row in judged_rows] == ["build-keep", "llm-keep"]
    assert judged_rows[0]["stage1_reason"] == "build_fixed_by_target"
    assert judged_rows[1]["stage1_keep"] is True


def test_merge_delta_scores_sets_positive_delta_when_teacher_loss_is_lower():
    merged = merge_delta_scores(
        [{"data_id": "row-1"}],
        [{"data_id": "row-1", "loss": 1.25}],
        [{"data_id": "row-1", "loss": 0.75}],
    )[0]

    assert merged["base_loss"] == 1.25
    assert merged["teacher_loss"] == 0.75
    assert merged["delta_score"] == pytest.approx(0.5)


def test_score_delta_rows_writes_loss_requests_and_pending_rows(tmp_path):
    kept_path = tmp_path / "kept.jsonl"
    output_path = tmp_path / "delta.jsonl"
    request_path = tmp_path / "requests.jsonl"
    kept_path.write_text(
        "".join(
            json.dumps({"data_id": data_id, "prompt": [], "candidates": []}, ensure_ascii=False) + "\n"
            for data_id in ("row-1", "row-2")
        ),
        encoding="utf-8",
    )

    manifest = score_delta_rows(
        Namespace(
            kept=kept_path,
            output=output_path,
            base_loss=None,
            teacher_loss=None,
            request_output=request_path,
        )
    )
    pending_rows = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    request_rows = [json.loads(line) for line in request_path.read_text(encoding="utf-8").splitlines()]

    assert manifest["rows"] == 2
    assert manifest["request_rows"] == 4
    assert [row["delta_score_status"] for row in pending_rows] == ["pending_loss", "pending_loss"]
    assert [row["request_id"] for row in request_rows] == [
        "base:row-1",
        "teacher:row-1",
        "base:row-2",
        "teacher:row-2",
    ]


def test_score_delta_rows_requires_base_and_teacher_loss_together(tmp_path):
    kept_path = tmp_path / "kept.jsonl"
    kept_path.write_text(json.dumps({"data_id": "row-1"}, ensure_ascii=False) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="provided together"):
        score_delta_rows(
            Namespace(
                kept=kept_path,
                output=tmp_path / "delta.jsonl",
                base_loss=tmp_path / "base.jsonl",
                teacher_loss=None,
                request_output=None,
            )
        )


def test_select_atomic_samples_respects_token_budget():
    rows = [
        {"data_id": "a", "stage1_keep": True, "token_count": 60, "cluster_id": "c1", "delta_score": 0.9},
        {"data_id": "b", "stage1_keep": True, "token_count": 50, "cluster_id": "c2", "delta_score": 0.8},
    ]

    selected = select_atomic_samples(rows, SelectionConfig(token_budget=100, cluster_key_limit=10)).selected

    assert [row["data_id"] for row in selected] == ["a"]


def test_select_atomic_samples_respects_cluster_cap():
    rows = [
        {"data_id": "a", "stage1_keep": True, "token_count": 10, "cluster_id": "same", "delta_score": 0.9},
        {"data_id": "b", "stage1_keep": True, "token_count": 10, "cluster_id": "same", "delta_score": 0.8},
        {"data_id": "c", "stage1_keep": True, "token_count": 10, "cluster_id": "same", "delta_score": 0.7},
    ]

    selected = select_atomic_samples(rows, SelectionConfig(token_budget=100, cluster_key_limit=2)).selected

    assert [row["data_id"] for row in selected] == ["a", "b"]


def test_select_atomic_samples_prioritizes_d2_loop_complete_within_budget():
    rows = [
        {
            "data_id": "lower-priority",
            "stage1_keep": True,
            "token_count": 80,
            "cluster_id": "c1",
            "delta_score": 0.7,
            "primary_dimension": "D2",
            "d2_loop_complete": False,
        },
        {
            "data_id": "d2-complete",
            "stage1_keep": True,
            "token_count": 80,
            "cluster_id": "c2",
            "delta_score": 0.6,
            "primary_dimension": "D2",
            "d2_loop_complete": True,
        },
    ]

    selected = select_atomic_samples(
        rows,
        SelectionConfig(token_budget=80, cluster_key_limit=10, d2_loop_complete_weight=1.5),
    ).selected

    assert [row["data_id"] for row in selected] == ["d2-complete"]


def test_select_scored_rows_streams_rejections_and_writes_manifest(tmp_path):
    scored_path = tmp_path / "scored.jsonl"
    output_path = tmp_path / "selected.jsonl"
    rows = [
        {"data_id": "keep-a", "stage1_keep": True, "token_count": 10, "cluster_id": "a", "delta_score": 0.9},
        {"data_id": "reject-a", "stage1_keep": False, "token_count": 10, "cluster_id": "b", "delta_score": 0.8},
        {"data_id": "keep-b", "stage1_keep": True, "token_count": 10, "cluster_id": "a", "delta_score": 0.7},
    ]
    scored_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )

    manifest = select_scored_rows(
        Namespace(
            scored=scored_path,
            output=output_path,
            max_token_proxy=100,
            cluster_cap=1,
            d3_weight=0.8,
            d2_complete_weight=1.2,
            d2_incomplete_weight=0.9,
            include_low_priority=False,
        )
    )
    selected = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    rejected = [
        json.loads(line)
        for line in output_path.with_suffix(output_path.suffix + ".rejected.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]

    assert manifest["rows_in"] == 3
    assert manifest["rows_selected"] == 1
    assert manifest["rows_rejected"] == 2
    assert [row["data_id"] for row in selected] == ["keep-a"]
    assert {row["reason"] for row in rejected} == {"not_stage1_keep", "cluster_limit"}
