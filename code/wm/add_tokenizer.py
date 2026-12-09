"""batch 3a: BLOOM's intermediate checkpoints ship weights and config only. Their parent dir: every file of the
snapshot linked, plus the tokenizer of the same size's release (BLOOM has one tokenizer for every size and checkpoint).

  python -m wm.add_tokenizer SNAPSHOT_DIR OUT_DIR TOKENIZER_REPO     # CPU job with network (tokenizer files only)

check.json (pass) is written only if the tokenizer loads, its vocabulary is the release's, and the model's embedding
has a row for every token id; wm.sched loads the parent from OUT_DIR once it exists.
"""
import json
import os
import shutil
import sys

FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")


def main(src, out, repo):
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    os.makedirs(out, exist_ok=True)
    for f in os.listdir(src):
        if not os.path.exists(os.path.join(out, f)):
            os.symlink(os.path.realpath(os.path.join(src, f)), os.path.join(out, f))
    for f in FILES:  # a linked file of the same name is replaced, never written through (that would edit the HF cache)
        if os.path.lexists(os.path.join(out, f)):
            os.remove(os.path.join(out, f))
        shutil.copyfile(hf_hub_download(repo, f), os.path.join(out, f))
    tok, ref = AutoTokenizer.from_pretrained(out), AutoTokenizer.from_pretrained(os.path.dirname(hf_hub_download(repo, FILES[0])))
    cfg = json.load(open(os.path.join(out, "config.json")))
    res = {"tokenizer_from": repo, "vocab": len(tok), "same_vocab": tok.get_vocab() == ref.get_vocab(), "embedding_rows": cfg["vocab_size"]}
    res["pass"] = res["same_vocab"] and len(tok) <= cfg["vocab_size"]
    json.dump(res, open(os.path.join(out, "check.json" if res["pass"] else "check_failed.json"), "w"), indent=1)
    print(json.dumps(res))
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main(*sys.argv[1:])
