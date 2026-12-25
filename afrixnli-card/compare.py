"""Compare rendered prompt 5 records. See README.md for the pinned checkouts."""

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

from evalrepro.adapters.huggingface import huggingface_dataset_source
from evalrepro.compare import Verdict, compare_manifest_data
from evalrepro.manifest import build_manifest

BASE = "65a25f43a712bceced763bcb2a1e31e16936253f"
PATCH = "5cd9d0e96ae2fa7d460794634fa90ba8282dc1f1"
SOURCES = {
    "direct": ("masakhane/afrixnli", "e3ca06b30f3e7af2a86f6c8609ea76fee326bc56"),
    "translate": (
        "masakhane/afrixnli-translate-test",
        "644f2fe8ea0eb588a4b4659de815f57fb822d1e5",
    ),
}
ANSWERS = ["true", "inconclusive", "false"]


def snapshots():
    import lm_eval
    from datasets import Dataset, disable_progress_bars
    from huggingface_hub import snapshot_download
    from lm_eval.api.task import ConfigurableTask
    from lm_eval.tasks._yaml_loader import load_yaml

    disable_progress_bars()
    assert Path(lm_eval.__file__).resolve().parent == Path("lm_eval").resolve()
    root = Path("lm_eval/tasks/afrixnli")
    result = {}
    for variant, (repo, revision) in SOURCES.items():
        data = snapshot_download(
            repo,
            repo_type="dataset",
            revision=revision,
            allow_patterns=["README.md", "data/*/*.tsv"],
        )
        for path in sorted((root / variant / "prompt_5").glob("*.yaml")):
            cfg = load_yaml(path)
            assert cfg["dataset_path"] == repo
            task = ConfigurableTask(config={**cfg, "dataset_path": data})
            splits = {"test": task.eval_docs}
            if variant == "direct":
                splits["validation"] = task.fewshot_docs()
            for split, docs in splits.items():
                rows = []
                errors = 0
                for doc in docs:
                    target = task.doc_to_target(doc)
                    choices = task.doc_to_choice(doc)
                    assert choices == ANSWERS and doc["label"] in range(3)
                    errors += target != ANSWERS[doc["label"]]
                    rows.append(
                        {
                            "input": task.doc_to_text(doc),
                            "choices": choices,
                            "target": target,
                            "metadata": doc["label"],
                        }
                    )
                table = Dataset.from_list(rows)
                manifests = []
                for view in (table, table.remove_columns("target")):
                    source = huggingface_dataset_source(
                        view,
                        dataset_name=repo,
                        config_name=cfg["task"],
                        split_name=split,
                        revision=revision,
                        field_map={field: field for field in view.column_names},
                    )
                    manifests.append(build_manifest(source, include_id_preview=False))
                result[f"{variant}/{split}/{cfg['task']}"] = [*manifests, errors]
    return result


def capture(folder, revision):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=folder, text=True).strip()

    if git("rev-parse", "HEAD") != revision or git("status", "--porcelain", "--", "lm_eval"):
        raise SystemExit(f"Expected a clean lm_eval tree at {revision}")
    # Isolate the two harness imports. Only manifests and counts cross the pipe.
    return json.loads(
        subprocess.check_output(
            [sys.executable, Path(__file__).resolve(), "--snapshot"],
            cwd=folder,
            env={**os.environ, "PYTHONPATH": str(Path(folder).resolve())},
        )
    )


def compare(before, after):
    assert len(before) == 53 and before.keys() == after.keys()
    totals = {}
    for name, (left, control_before, old_errors) in before.items():
        right, control_after, new_errors = after[name]
        assert compare_manifest_data(control_before, control_after).reproducible
        match = compare_manifest_data(left, right)
        assert left["manifest_schema_version"] == right["manifest_schema_version"] == 1
        assert match.verdict == Verdict.SEMANTIC_DRIFT and match.top_level_types_match
        assert left["coverage"]["complete"] and right["coverage"]["complete"]
        assert all(check["unordered"] for check in match.field_matches.values())
        assert {k for k, v in match.field_matches.items() if not v["ordered"]} == {"target"}
        a, b = (m["samples"]["ordered_hashes"] for m in (left, right))
        changed = sum(x != y for x, y in zip(a, b, strict=True))
        assert changed == old_errors and new_errors == 0
        group = name.rsplit("/", 1)[0]
        totals.setdefault(group, Counter()).update(
            semantic_drift=1,
            reproducible_without_target=1,
            rows=len(a),
            changed=changed,
            errors_after=new_errors,
        )
    print(json.dumps(totals, indent=2, sort_keys=True))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without Python optimization to enable validation.")
    if sys.argv[1:] == ["--snapshot"]:
        json.dump(snapshots(), sys.stdout)
    elif len(sys.argv) == 3:
        compare(capture(sys.argv[1], BASE), capture(sys.argv[2], PATCH))
    else:
        raise SystemExit("Usage: python compare.py BASE_DIR PATCH_DIR")
