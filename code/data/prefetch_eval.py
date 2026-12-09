"""Download every lm-eval dataset the labels use and record what was cached, so label jobs run offline.

  python data/prefetch_eval.py OUT_JSON

OUT_JSON (committed as data/eval_datasets.json) lists, per task: dataset path / name and the
dataset-repo commits present in the HF cache, i.e. the exact data the labels were computed on.
"""
import json
import os
import sys

from huggingface_hub import scan_cache_dir
from lm_eval.tasks import TaskManager, get_task_dict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from wm.labels import TASKS, TASKS_V3  # noqa: E402

EXTRA = ("mmlu",)  # for >= 1B endpoints (dataset_gaps.md item 6)


def walk(d, out):
    for k, v in d.items():
        if isinstance(v, dict):
            walk(v, out)
        else:
            c = v.config
            out[getattr(v, "task_name", None) or str(k)] = {"dataset_path": c.dataset_path, "dataset_name": c.dataset_name}


def main():
    info = {}
    walk(get_task_dict(list(TASKS + TASKS_V3) + list(EXTRA), TaskManager()), info)  # building the tasks downloads the data
    cached = {r.repo_id: sorted(x.commit_hash for x in r.revisions) for r in scan_cache_dir().repos if r.repo_type == "dataset"}
    for t in info.values():
        t["cached_commits"] = cached.get(t["dataset_path"], [])
    missing = sorted({t["dataset_path"] for t in info.values() if not t["cached_commits"]})
    with open(sys.argv[1], "w") as f:
        json.dump(info, f, indent=1, sort_keys=True)
    print(f"{len(info)} tasks; dataset repos without a cached commit: {missing}", flush=True)


if __name__ == "__main__":
    main()
