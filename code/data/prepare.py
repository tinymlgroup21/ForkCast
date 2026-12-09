"""Token files shared by every node of one tokenizer: packed 2048-token rows, raw uint32.

  python prepare.py TOKENS_ROOT TOKENIZER_DIR     # writes TOKENS_ROOT/<vocab tag>/

Each split is <name>.u32 (np.memmap(..., dtype=np.uint32).reshape(-1, 2048)); manifest.json records
sources, snapshot commits, row counts and the document framing. The last partial row is dropped.

Document framing: [BOS] text SEP, where
  SEP = <|endoftext|> if the vocabulary has it, else <|end_of_text|> (Llama-3), else tokenizer.eos_token;
  BOS = tokenizer.bos_token only if the tokenizer adds it by default (Llama-3 does; Pythia, Qwen do not).
  For such a tokenizer every row also starts with BOS, in place of its first token (`bos_at_row_start`; BOS
  check, 11-25: Gemma 3's pruning effects moved by up to 0.75 nats without it), in every file.

  train         FineWeb-Edu sample-10BT 000 + 001   stream for R / C actions
  calib         FineWeb-Edu 002, rows 0-127         Wanda / SparseGPT / GPTQ calibration
  probe         FineWeb-Edu 002, rows 128-191       state probe batch
  calib2        FineWeb-Edu 002, rows 192-319       second calibration set, for seed replicates
  val_fwe       FineWeb-Edu 012, first 256 rows    validation only (LR choice, model selection), never a label
  heldout_fwe   FineWeb-Edu 013, first 256 rows    held-out NLL label, training domain
  heldout_c4    C4 en validation shard 0, 256 rows  held-out NLL label, outside the training domain
  wikitext_val  WikiText-103 validation, <= 256 rows held-out NLL label, outside the training domain
FineWeb-Edu files 000-002, 012 and 013 are disjoint.
"""
import gzip
import json
import os
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # one thread per worker process
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

FORMAT = 2  # bump when framing or splits change; a directory with another format is rebuilt
T = 2048
TOK = sys.argv[2]
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from wm.common import vocab_tag  # noqa: E402  same tag the loaders use
OUT = os.path.join(sys.argv[1], vocab_tag(AutoTokenizer.from_pretrained(TOK)))
FWE, WIKI, C4 = "HuggingFaceFW/fineweb-edu", "Salesforce/wikitext", "allenai/c4"
NPROC = len(os.sched_getaffinity(0))  # CPUs SLURM gave us, not the whole node
_tok = _frame = None


def framing(tok):
    vocab = tok.get_vocab()
    sep = next((s for s in ("<|endoftext|>", "<|end_of_text|>") if s in vocab), tok.eos_token)
    if sep is None or sep not in vocab:
        raise ValueError(f"no document separator for {TOK}")
    first = tok("a")["input_ids"][0]  # what the tokenizer prepends by default
    bos = tok.bos_token if tok.bos_token is not None and first == tok.bos_token_id else None
    out = {"separator": sep, "separator_id": vocab[sep], "bos": bos, "bos_id": vocab[bos] if bos else None}
    return {**out, "bos_at_row_start": True} if bos else out  # only then: the other families' manifests stay as they are


def row_start(rows, frame):
    """BOS in place of the first token of every packed row (rows: uint32 array of shape (n, T)), if the framing says so."""
    if frame.get("bos_at_row_start"):
        rows[:, 0] = frame["bos_id"]
    return rows


def _init():
    global _tok, _frame
    _tok = AutoTokenizer.from_pretrained(TOK)
    _frame = framing(_tok)


def _enc(texts):
    ids = _tok(texts, add_special_tokens=False)["input_ids"]
    pre = (_frame["bos_id"],) if _frame["bos_id"] is not None else ()
    sep = _frame["separator_id"]
    return np.fromiter((t for d in ids for t in (*pre, *d, sep)), dtype=np.uint32)


def docs(paths, batch_docs=2000):
    for p in paths:
        if p.endswith(".json.gz"):
            with gzip.open(p, "rt") as f:
                batch = []
                for line in f:
                    batch.append(json.loads(line)["text"])
                    if len(batch) == batch_docs:
                        yield batch
                        batch = []
                if batch:
                    yield batch
        else:
            for b in pq.ParquetFile(p).iter_batches(batch_size=batch_docs, columns=["text"]):
                yield b.column(0).to_pylist()


def ordered_pmap(ex, fn, items, window):
    """Like ex.map but keeps at most `window` batches in flight (ex.map reads everything up front)."""
    q = deque()
    for x in items:
        q.append(ex.submit(fn, x))
        if len(q) >= window:
            yield q.popleft().result()
    while q:
        yield q.popleft().result()


def framing_of_write():
    global _frame
    if _frame is None:  # write runs in the main process; _enc's workers have their own copy
        _frame = framing(AutoTokenizer.from_pretrained(TOK))
    return _frame


def write(name, batches, max_rows=None):
    dst = os.path.join(OUT, name + ".u32")
    tmp = f"{dst}.tmp.{os.getpid()}"  # per-process: concurrent builds of one tokenizer cannot clobber each other
    rows, carry = 0, np.empty(0, dtype=np.uint32)
    with open(tmp, "wb") as f, ProcessPoolExecutor(NPROC, initializer=_init) as ex:
        for arr in ordered_pmap(ex, _enc, batches, 2 * NPROC):
            carry = np.concatenate([carry, arr])
            n = len(carry) // T
            if max_rows is not None:
                n = min(n, max_rows - rows)
            f.write(row_start(carry[: n * T].reshape(-1, T).copy(), framing_of_write()).tobytes())
            rows, carry = rows + n, carry[n * T:]
            if max_rows is not None and rows >= max_rows:
                ex.shutdown(wait=True, cancel_futures=True)
                break
    os.replace(tmp, dst)
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    man_path = os.path.join(OUT, "manifest.json")
    man = json.load(open(man_path)) if os.path.exists(man_path) else {}
    tok = AutoTokenizer.from_pretrained(TOK)
    if man.get("format") != FORMAT or man.get("framing", framing(tok)) != framing(tok):
        man = {"format": FORMAT, "row_len": T, "splits": {}}  # rebuild everything under the current rules
    man.update(tokenizer=TOK, dtype="uint32", framing=framing(tok))

    def fwe(i):
        return hf_hub_download(FWE, f"sample/10BT/{i:03d}_00000.parquet", repo_type="dataset")

    def src(paths):  # hub paths look like .../snapshots/<commit>/<file>
        return [{"file": p.split("/snapshots/")[1].split("/", 1)[1], "commit": p.split("/snapshots/")[1].split("/")[0]}
                for p in paths]

    def save():
        json.dump(man, open(man_path, "w"), indent=1)

    jobs = {  # name -> (source files, row cap)
        "train": (lambda: [fwe(0), fwe(1)], None),
        "calib_probe_calib2": (lambda: [fwe(2)], 320),
        "val_fwe": (lambda: [fwe(12)], 256),
        "heldout_fwe": (lambda: [fwe(13)], 256),
        "heldout_c4": (lambda: [hf_hub_download(C4, "en/c4-validation.00000-of-00008.json.gz", repo_type="dataset")], 256),
        "wikitext_val": (lambda: [hf_hub_download(WIKI, "wikitext-103-raw-v1/validation-00000-of-00001.parquet",
                                                  repo_type="dataset")], 256),
    }
    for name, (get_paths, cap) in jobs.items():
        done = "calib2" if name == "calib_probe_calib2" else name
        if done in man["splits"]:
            print("skip", done, flush=True)
            continue
        paths = get_paths()
        if name == "wikitext_val":  # parquet rows are lines of one long text: tokenize as a single document
            batches = iter([["".join(line for b in docs(paths) for line in b)]])
        else:
            batches = docs(paths)
        rows = write(name, batches, cap)
        if name == "calib_probe_calib2":  # rows 0-127 / 128-191 / 192-319 of file 002
            assert rows == 320, rows
            a = np.memmap(os.path.join(OUT, name + ".u32"), dtype=np.uint32, mode="r").reshape(-1, T)
            for part, (lo, hi) in {"calib": (0, 128), "probe": (128, 192), "calib2": (192, 320)}.items():
                a[lo:hi].tofile(os.path.join(OUT, part + ".u32"))
                man["splits"][part] = {"rows": hi - lo, "tokens": (hi - lo) * T, "sources": src(paths),
                                       "rows_of_source": f"{lo}-{hi - 1}"}
            os.remove(os.path.join(OUT, name + ".u32"))
        else:
            man["splits"][name] = {"rows": rows, "tokens": rows * T, "sources": src(paths)}
        save()
        print(name, rows, "rows", flush=True)


if __name__ == "__main__":
    main()
