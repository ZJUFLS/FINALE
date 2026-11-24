"""Run the selected components on deliberately synthetic inputs."""
import json

from atomic_editminer.diffing import terminal_match
from atomic_editminer.model import BuildEvent, ParsedTrajectory, WriteEvent
from atomic_editminer.workflows import normalize_groups, split_b_intervals


def main():
    before = "const score = 0;"
    after = "const score = 1;"
    terminal = "const score = 1;\nrenderScore(score);"
    paths = ["src/score.ts", "src/view.ts"]
    raw_groups = {"groups": [
        {"files": paths, "shared_function": "Display the score",
         "file_roles": {paths[0]: "Maintain score", paths[1]: "Render score"}},
        {"files": paths, "shared_function": "Display the score",
         "file_roles": {paths[0]: "Maintain score", paths[1]: "Render score"}},
    ]}
    groups, stats = normalize_groups(
        raw_groups, candidate_files=paths,
        project_files=paths + ["index.html"],
    )
    signature = ("build_project", ".", "default")
    # Event coordinates are synthetic and already parsed. No build is executed.
    trajectory = ParsedTrajectory(
        data_id_hash="synthetic-demo", score=0, original_query="Display a score",
        steps=[], terminal_files={}, states=[], state_hashes=[],
        writes=[WriteEvent(3, 4, "edit_file", paths[0], {}),
                WriteEvent(7, 8, "edit_file", paths[1], {})],
        builds=[BuildEvent(1, 2, signature, "F", "synthetic failure"),
                BuildEvent(5, 6, signature, "P", ""),
                BuildEvent(9, 10, signature, "P", "")],
        source_provenance={"synthetic": True},
    )
    result = {
        "synthetic": True,
        "retained_change": terminal_match(before, after, terminal),
        "formatting_only": terminal_match("const x=1;", "const x = 1;", "const x = 1;"),
        "normalized_groups": [g["files"] for g in groups],
        "duplicate_groups_removed": stats["duplicate_groups_removed"],
        "build_intervals": [
            {"type": kind, "start_after_return": start.return_step,
             "end_at_return": end.return_step}
            for kind, start, end in split_b_intervals(trajectory)
        ],
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
