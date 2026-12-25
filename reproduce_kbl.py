"""Replay KBL's exact-match filter on synthetic controls and public responses.

From the root of either lm-evaluation-harness checkout, run

    python -m pip install -e .
    PYTHONPATH=. python /path/to/reproduce_kbl.py

The first run downloads two pinned public datasets. Set HF_HUB_OFFLINE=1 to
reuse the cached data. The archive covers non-retrieval exact-match runs and
includes repeated questions. Counts describe responses, not unique questions.
No model, generated code or external API key is needed.
"""

import json
import logging
from collections import Counter, defaultdict
from pathlib import Path

from datasets import disable_progress_bars
from huggingface_hub import snapshot_download

from lm_eval.api.task import ConfigurableTask
from lm_eval.tasks._yaml_loader import load_yaml


def replay(task, examples):
    requests = []
    for doc, text in examples:
        request = task.construct_requests(doc, ctx="")
        request.resps = [text]
        requests.append(request)
    task._filters[0].apply(requests)
    for request in requests:
        answer = request.filtered_resps["get-answer"]
        score = task.process_results(request.doc, [answer])["exact_match"]
        yield answer, int(score)


def main():
    disable_progress_bars()
    logging.getLogger("lm_eval.config.task").setLevel(logging.ERROR)
    data = snapshot_download(
        "lbox/kbl",
        repo_type="dataset",
        revision="695653ba87affa2c3113896013179c81fc16786a",
        allow_patterns=[
            "README.md",
            "bar_exam/*/*.json",
            "knowledge/*.json",
            "reasoning/*.json",
        ],
    )
    samples = snapshot_download(
        "lbox/kbl-emnlp24-evaluation-results",
        repo_type="dataset",
        revision="f9c0fd87613dde4d9a88ee8e8b259f4c935829a4",
        allow_patterns=[
            f"{group}/*samples_kbl*_em_*.json"
            for group in ["bar-exam/wo_rag", "knowledge/wo_rag", "reasoning"]
        ],
    )
    runs = defaultdict(list)
    for file in sorted(Path(samples).rglob("*samples_kbl*_em_*.json")):
        if "w_rag" not in file.parts:
            name = file.name.split("samples_")[-1].split("_2024-")[0]
            runs[name].append(file)
    controls = [
        "답변: {}",
        "Answer: {}",
        "답변: {}입니다.",
        "({})",
        "답변: ABC",
        "Cannot answer",
        "N/A",
        "",
    ]
    total, correct = Counter(), Counter()
    for path in sorted(Path("lm_eval/tasks/kbl").rglob("*.yaml")):
        cfg = load_yaml(path)
        assert cfg["dataset_path"] == "lbox/kbl"
        task = ConfigurableTask(config={**cfg, "dataset_path": data})
        assert len(task._filters) == 1 and task._filters[0].name == "get-answer"
        total["tasks"] += 1
        labeled = []
        for doc in task.eval_docs:
            gold = task.doc_to_target(doc)
            if len(gold) != 1 or gold not in "ABCDE":
                print("Excluded non-letter key", task.task_name, doc.get("no"), gold)
                total["excluded"] += 1
                continue
            assert gold in doc
            if path.parent.name == "reasoning":
                assert set(doc).intersection("ABCDE") == {"A", "B"}
                total["binary reasoning"] += 1
            labeled.append((doc, gold))
        total["letter keys"] += len(labeled)
        for prompt in controls:
            cases = ((doc, prompt.format(gold)) for doc, gold in labeled)
            for answer, score in replay(task, cases):
                correct[prompt] += score
                if prompt == "Answer: {}":
                    total["English prefix parsed A"] += answer == "A"
        for file in runs.pop(task.task_name, []):
            total["archive files"] += 1
            rows = json.loads(file.read_text())
            cases = ((row["doc"], row["resps"][0][0]) for row in rows)
            for row, (answer, score) in zip(rows, replay(task, cases), strict=True):
                assert row["target"] == task.doc_to_target(row["doc"])
                total["responses"] += 1
                total["exact matches"] += score
                if answer != row["filtered_resps"][0]:
                    print(
                        "Differs from archive",
                        file.name,
                        row["doc_id"],
                        row["filtered_resps"][0],
                        "->",
                        answer,
                    )
    assert not runs and total["tasks"] == 65 and total["archive files"] == 94
    print(dict(total))
    for fmt in controls:
        print(repr(fmt), correct[fmt], "/", total["letter keys"])


if __name__ == "__main__":
    main()
