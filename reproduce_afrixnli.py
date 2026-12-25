"""Reproduce the AfriXNLI prompt 5 scoring check for lm-evaluation-harness PR #5036.

From the root of a checkout at 65a25f43 (before) or 5cd9d0e9 (after), run

    python -m pip install -e .
    PYTHONPATH=. python /path/to/afrixnli.py

Python 3.12 and datasets 5.2.0 were used for the original check. The first run
downloads two pinned public datasets. Subsequent runs can use HF_HUB_OFFLINE=1.
The predictions are synthetic. No model or API key is needed.
"""

from pathlib import Path

from datasets import disable_progress_bars
from huggingface_hub import snapshot_download
from lm_eval.api.task import ConfigurableTask
from lm_eval.tasks._yaml_loader import load_yaml

ROOT = Path("lm_eval/tasks/afrixnli")
# Both dataset cards define 0 = entailment, 1 = neutral, 2 = contradiction.
ANSWERS = ["true", "inconclusive", "false"]


def check(variant, repo, revision, languages):
    snapshot = snapshot_download(
        repo,
        repo_type="dataset",
        revision=revision,
        allow_patterns=["README.md", "data/*/*.tsv"],
    )
    configs = [
        load_yaml(p) for p in sorted((ROOT / variant / "prompt_5").glob("*.yaml"))
    ]
    assert len(configs) == len({cfg["dataset_name"] for cfg in configs}) == languages
    errors = rows = validation_errors = validation_rows = 0
    for cfg in configs:
        assert cfg["dataset_path"] == repo
        task = ConfigurableTask(config={**cfg, "dataset_path": snapshot})
        scores = []
        for doc in task.eval_docs:
            label = doc["label"]
            choices = task.doc_to_choice(doc)
            assert choices == ANSWERS and 0 <= label < len(choices)
            errors += task.doc_to_target(doc) != ANSWERS[label]
            results = [
                (-1.0 if i == label else -9.0, False) for i in range(len(choices))
            ]
            scores.append(task.process_results(doc, results))
        rows += len(scores)
        agg = task.aggregation()
        acc = agg["acc"]([s["acc"] for s in scores])
        f1 = agg["f1"]([s["f1"] for s in scores])
        print(f"{task.task_name}  accuracy={acc:.6f}  weighted F1={f1:.6f}")
        if variant == "direct":
            for doc in task.fewshot_docs():
                validation_errors += task.doc_to_target(doc) != ANSWERS[doc["label"]]
                validation_rows += 1

    print(
        f"{variant} test ({len(configs)} languages)  incorrect targets={errors:,}/{rows:,}"
    )
    if variant == "direct":
        print(
            f"direct validation  incorrect targets={validation_errors:,}/{validation_rows:,}"
        )


if __name__ == "__main__":
    disable_progress_bars()
    check(
        "direct", "masakhane/afrixnli", "e3ca06b30f3e7af2a86f6c8609ea76fee326bc56", 18
    )
    check(
        "translate",
        "masakhane/afrixnli-translate-test",
        "644f2fe8ea0eb588a4b4659de815f57fb822d1e5",
        17,
    )
