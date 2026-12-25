# A label swap that leaves every label count unchanged

AfriXNLI prompt 5 maps entailment, neutral and contradiction to English answer
choices. The original target function interchanged the last two labels. This
check compares the records the harness renders from the same source data
before and after [lm-evaluation-harness #5036](https://github.com/EleutherAI/lm-evaluation-harness/pull/5036).

| Sample pool | Language configs | Rows | Changed targets | Incorrect after |
| --- | ---: | ---: | ---: | ---: |
| Direct test | 18 | 10,800 | 7,200 | 0 |
| Translated test | 17 | 10,200 | 6,800 | 0 |
| Direct validation | 18 | 8,100 | 5,400 | 0 |

The test total is **14,000 corrections across 21,000 rows**. Validation is
the available few-shot pool. The translated task reuses its test split for
few-shot sampling, so it appears only once. Translations can share source
examples. These counts describe rows across configurations.

## What the comparison checks

Each language and split gets its own pair of EvalRepro manifests. A record
contains the rendered question, ordered choices, rendered target and numeric
source label (mapped to `metadata`). The dataset, task name, split and field
map are held fixed. The code revisions and task versions are documented
separately so a version bump cannot explain a content difference.

* All 53 comparisons yield `semantic_drift` for the complete record. The
  unordered digest of **each individual field** stays the same. Only
  `field_matches["target"]["ordered"]` is false. Counting labels alone misses
  the swap because the affected classes are equally frequent.
* Removing just the rendered target gives `reproducible` in all 53 controls.
  The script counts unequal row hashes by position and checks the target
  against the source label on each side. The dataset definitions establish
  the direction of the correction. A drift verdict by itself cannot do that.

## Reproduce

Save [compare.py](compare.py) in an empty directory and run the following
commands there with Git and uv. Both checkouts are public. The first run
also fetches the dataset cards and TSV files from Hugging Face.

```sh
patch=5cd9d0e96ae2fa7d460794634fa90ba8282dc1f1
base=65a25f43a712bceced763bcb2a1e31e16936253f
repro=a8b6683816994fe876d93589b87afac7518c6736
git init -q after
git -C after fetch -q --depth=2 https://github.com/Lazarus-coder/lm-evaluation-harness.git "$patch"
git -C after checkout -q --detach "$patch"
git -C after worktree add -q --detach ../before "$base"
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python ./after "evalrepro[huggingface] @ git+https://github.com/seva9523/EvalRepro.git@$repro" datasets==2.21.0 huggingface-hub==0.36.2 pyarrow==27.0.0
.venv/bin/python compare.py before after
```

The program prints [these aggregate counts](counts.json) and checks the
verdicts and controls. After caching both datasets, repeat with
`HF_HUB_OFFLINE=1 .venv/bin/python compare.py before after`. Use the two
clean checkouts above. The script imports each revision in a separate
interpreter. It passes manifests through a local pipe and disables ID
previews. No raw records or per-sample hashes are included here.

## Sources and scope

* The [baseline](https://github.com/EleutherAI/lm-evaluation-harness/tree/65a25f43a712bceced763bcb2a1e31e16936253f/lm_eval/tasks/afrixnli) uses prompt 5 version 1.0. The [candidate](https://github.com/Lazarus-coder/lm-evaluation-harness/tree/5cd9d0e96ae2fa7d460794634fa90ba8282dc1f1/lm_eval/tasks/afrixnli) uses version 2.0.
* Masakhane's [direct](https://huggingface.co/datasets/masakhane/afrixnli/blob/e3ca06b30f3e7af2a86f6c8609ea76fee326bc56/README.md) and [translated](https://huggingface.co/datasets/masakhane/afrixnli-translate-test/blob/644f2fe8ea0eb588a4b4659de815f57fb822d1e5/README.md) dataset cards define 0 as entailment, 1 as neutral and 2 as contradiction.
* [EvalRepro](https://github.com/seva9523/EvalRepro/tree/a8b6683816994fe876d93589b87afac7518c6736) 0.1.0a2, manifest schema 1 and Hugging Face adapter contract 1. Tested on Python 3.12.15 and 3.12.16.
* Review status is `fork-validated`. The comparison covers prompt 5 data preparation only. It makes no claim about model performance, downstream adoption or upstream approval.

Prepared with Codex.
