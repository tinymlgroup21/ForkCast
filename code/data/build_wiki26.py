"""heldout_wiki26: English Wikipedia articles first created 2026-01-01 .. 2026-10-31, the fourth held-out NLL split
(256 rows x 2048 tokens per tokenizer); its text was first public after every parent's last release.
Recipe: research_parent_data.md section 2.3, with the decisions below.

  python -I data/build_wiki26.py download new history ref   # pinned dump files, checked against the sha1sums
  python -I data/build_wiki26.py candidates                 # ns 0, page_id >= 82001497, no redirect, first edit in window
  python -I data/build_wiki26.py refscan all|task|I...      # reference chunks: 25-word window hashes, Template namespace
  python -I data/build_wiki26.py filter                     # provenance, type, extraction, >= 300 words, English
  python -I data/build_wiki26.py dedup                      # MinHash near-duplicates, <= 3 pages per first author
  python -I data/build_wiki26.py decontam                   # any 25-word window shared with the reference: dropped
  python -I data/build_wiki26.py pack [--tokdir DIR]        # month-balanced order; framed and written by data/prepare.py

CPU nodes only: sbatch -J llmwm_wiki26_<step> a batch job -I data/build_wiki26.py <step> ...
(refscan: sbatch --array=0-69 ... refscan task, one reference chunk per array task).
Every step skips outputs that exist and writes to a temporary name, then renames, so a preempted job can be resubmitted
as it is. Every step ends by printing its counts as one JSON line (kept in WORK/counts/<step>.json).
Downloads are untrusted data: they go to DL and are only decompressed and parsed. Requests carry a generic User-Agent
and go to dumps.wikimedia.org only (no API).

Decisions (see the report of 2026-11-22 for counts):
- Candidates: the two 20261101 chunks with page_id >= 82001497 (first id of 2026, research note 2.2 C), ns 0, no
  <redirect>; page_first_edit_timestamp from mediawiki_history 2026-10 in [2026-01-01, 2026-11-01); rev_id = the dump's
  revision. The earliest revision row of the page in the 2026-01..10 history files is its first revision (its timestamp
  must equal page_first_edit_timestamp, otherwise the page is dropped as "first revision not found").
- Provenance: first-revision tags, first-edit-summary regex and attribution templates of recipe step 4. Also dropped
  (EXTRA_TAGS, counted separately): first revisions tagged mw-recreated (the title had been deleted before: the dump-side
  stand-in for the recipe's delete-log check), editcheck-llm-paste-shown, editcheck-paste-shown, large unwikified new
  article. Pages created as a redirect get the same tag and summary checks on the edit that replaced the redirect
  by text (tagged mw-removed-redirect), since that edit, not the first one, brought the text. Attribution
  templates: the 7 of step 4, plus Free-content attribution and the Cite EB1911 / DANFS / Catholic
  Encyclopedia variants, plus every template whose source calls one of these, plus redirects to any of them (Template
  namespace of the reference dump and of the two 2026 chunks). Not done: the Talk-page templates and the delete log
  (API-only in the recipe), and the optional infini-gram check.
- Type: titles "List of" / "Lists of" / "(disambiguation)"; pages with __DISAMBIG__; pages using a disambiguation or
  set-index template (TYPE_TEMPLATES, the templates whose source calls one of them, and redirects); explicit
  disambiguation / set-index categories.
- Text (recipe step 6): HTML comments removed; cut at the first heading named See also, Notes, References, Citations,
  Sources, Bibliography, Further reading, External links, Footnotes or Works cited (or "X and Y" of two of them); then
  mwparserfromhell 0.7.2 with templates, tables, <ref> and similar tags, File / Image / Category / interlanguage links
  and bare URLs removed, like strip_code otherwise; the text of a few inline templates is kept ({{lang}}, {{langx}},
  {{lang-xx}}, {{ill}}, {{nowrap}}, dash and space templates) so their sentences keep their words. Document =
  "Title\n\nBody". Words = whitespace-separated tokens of the document.
- English (no language-ID model in the venv): >= 90% of the body's letters are a-z once diacritics are removed (NFKD),
  and >= 20% of its words are among the 40 English function words in STOP. The second rule also removes list-heavy
  English pages (track listings, rosters, "2026 in X" event lists).
- Near-duplicates: MinHash of word 5-grams (NFKC-lowercased alphanumeric words), 128 permutations, LSH with 32 bands x 4
  rows; pairs whose signatures agree on >= 70% of positions are linked, and each connected group keeps its lowest
  page_id. Then at most 3 pages per first-revision author (user id, else the user text): the first 3 in sha256 order.
- Decontamination: every 25-word window of the reference at stride 25 is hashed (blake2b-64 of the normalised words); a
  document is dropped if any of its 25-word windows (stride 1) is in that set, i.e. it shares a span of >= 49 words.
  Reference = enwiki-20260501, because enwiki-20251201 is no longer published (dumps.wikimedia.org keeps runs from
  20260501 on; the mirrors listed on Meta and the Internet Archive have no 2025 run either): its pages created before
  2026 (page_id < 82001497) in ns 0 and 118 (Draft), no redirects, extracted like the candidates but without the cut.
- Order: documents of more than MAX_WORDS words are left out (one would otherwise fill up to a tenth of the rows and
  tilt the month shares); the rest are sorted by sha256 of the decimal page_id within each month of first edit, and the
  sequence always takes the next document of the month with the fewest words so far, so every prefix has ~10% of its
  words from each month.
- Packing: per token dir with a manifest.json, data/prepare.py's own write and _enc ([BOS] text SEP framing, rows of
  2048, last partial row dropped) on the sequence, 256 rows; a tokenizer consumes a prefix of the sequence.
  data/heldout_wiki26_manifest.jsonl lists the longest prefix; each manifest entry gives its own range.
"""
import argparse
import bz2
import collections
import gzip
import hashlib
import importlib.util
import io
import itertools
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import unicodedata
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context

import numpy as np

ROOT = os.environ.get("WIKI26_ROOT", "llmwm-data/archive/wiki26")  # inputs kept: dumps are withdrawn after ~6 months
DL, WORK = os.path.join(ROOT, "dl"), os.path.join(ROOT, "work")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOKENS = os.path.join(os.environ.get("LLMWM_DATA", "llmwm-data"), "tokens")
DOC_MANIFEST = os.path.join(REPO, "data", "heldout_wiki26_manifest.jsonl")
SPLIT, ROWS, T = "heldout_wiki26", 256, 2048
NPROC = len(os.sched_getaffinity(0))  # CPUs SLURM gave us

# ---- pinned inputs --------------------------------------------------------------------------------------------------
UA = "llmwm-dataset-build/1.0"  # generic; no name or contact information in any request
DUMPS = "https://dumps.wikimedia.org"
NEW_RUN, REF_RUN, HIST_RUN = "20261101", "20260501", "2026-10"
SHA1SUMS = {"20261101": "31440be012b2912f8a6e3ccadedbf59082a4a2c3",  # sha1 of enwiki-<run>-sha1sums.txt itself
            "20260501": "f0de430e3d9bc58fe3f024fc655ad451b6861f64"}
NEW_CHUNKS = {"enwiki-20261101-pages-articles27.xml-p81975910p83475909.bz2": "91c6abfe9f551438fb84e79b9f881c5e079a3dda",
              "enwiki-20261101-pages-articles27.xml-p83475910p84714711.bz2": "d9be1475d27e8bc26b069d27e4ee9d05f298307f"}
HIST_SIZE = dict(zip((f"2026-10.enwiki.2026-{m:02d}.tsv.bz2" for m in range(1, 11)),
                     (581640351, 544916347, 585106294, 579113094, 562643989,
                      520930552, 548441539, 570537471, 557770750, 573546947)))  # bytes, from the directory listing
HIST_SHA1 = {  # no checksums are published for mediawiki_history: sha1 measured at the download of 2026-11-22
    "2026-10.enwiki.2026-01.tsv.bz2": "8148e8432d8ee481ac6e2627d5665618a955b6b2",
    "2026-10.enwiki.2026-02.tsv.bz2": "addd8656692b6ce9c933fdd0cf58816abdd8545b",
    "2026-10.enwiki.2026-03.tsv.bz2": "2e1195357b1e29458cc917c9797ec0823e3d6785",
    "2026-10.enwiki.2026-04.tsv.bz2": "8d3abaada8390dbe5e4fe2824a850c3e3b4df7ef",
    "2026-10.enwiki.2026-05.tsv.bz2": "2c89a00c25120781814df7d08677250d21a8a68f",
    "2026-10.enwiki.2026-06.tsv.bz2": "3bc8b2ffc7e53a4a91d118ac3437f9e5ca1e0b4d",
    "2026-10.enwiki.2026-07.tsv.bz2": "006771ad7c09d0d0e900ae4039f116115439d783",
    "2026-10.enwiki.2026-08.tsv.bz2": "c389fe62d1453ed8f84a4443a2ecbd42b9d87cee",
    "2026-10.enwiki.2026-09.tsv.bz2": "896d5aea8559eb0d4626b384f42887914fbf72b5",
    "2026-10.enwiki.2026-10.tsv.bz2": "42e41747ba9b53e2732b30fcacc60fe48d63f859"}
FIRST_ID = 82001497  # page_id created at 2026-01-01T00:00:00Z (creation log, research note 2.2 C)
T0, T1 = "2026-01-01T00:00:00Z", "2026-11-01T00:00:00Z"
MONTHS = tuple(f"2026-{m:02d}" for m in range(1, 11))

# Column order of the MediaWiki history TSV files (78 fields), from the schema table ("Schema details", source
# create_mediawiki_history_table.hql) of https://wikitech.wikimedia.org/wiki/Data_Platform/Data_Lake/Edits/
# MediaWiki_history_dumps (oldid=2433177, last edited 2026-07-05); every line must have exactly these 78 fields.
HIST_COLS = (
    "wiki_db", "event_log_id", "event_entity", "event_type", "event_timestamp", "event_comment",
    "event_user_id", "event_user_central_id", "event_user_text_historical", "event_user_text",
    "event_user_blocks_historical", "event_user_blocks", "event_user_groups_historical", "event_user_groups",
    "event_user_is_bot_by_historical", "event_user_is_bot_by", "event_user_is_created_by_self",
    "event_user_is_created_by_system", "event_user_is_created_by_peer", "event_user_is_anonymous",
    "event_user_is_temporary", "event_user_is_permanent", "event_user_is_cross_wiki",
    "event_user_registration_timestamp", "event_user_creation_timestamp", "event_user_first_edit_timestamp",
    "event_user_revision_count", "event_user_seconds_since_previous_revision",
    "page_id", "page_title_historical", "page_title", "page_namespace_historical",
    "page_namespace_is_content_historical", "page_namespace", "page_namespace_is_content", "page_is_redirect",
    "page_is_deleted", "page_creation_timestamp", "page_first_edit_timestamp", "page_revision_count",
    "page_seconds_since_previous_revision",
    "user_id", "user_central_id", "user_text_historical", "user_text", "user_blocks_historical", "user_blocks",
    "user_groups_historical", "user_groups", "user_is_bot_by_historical", "user_is_bot_by", "user_is_created_by_self",
    "user_is_created_by_system", "user_is_created_by_peer", "user_is_anonymous", "user_is_temporary",
    "user_is_permanent", "user_registration_timestamp", "user_creation_timestamp", "user_first_edit_timestamp",
    "revision_id", "revision_parent_id", "revision_minor_edit", "revision_deleted_parts",
    "revision_deleted_parts_are_suppressed", "revision_text_bytes", "revision_text_bytes_diff", "revision_text_sha1",
    "revision_content_model", "revision_content_format", "revision_is_deleted_by_page_deletion",
    "revision_deleted_by_page_deletion_timestamp", "revision_is_identity_reverted",
    "revision_first_identity_reverting_revision_id", "revision_seconds_to_identity_revert",
    "revision_is_identity_revert", "revision_is_from_before_page_creation", "revision_tags")
H = {c: i for i, c in enumerate(HIST_COLS)}

# ---- filters (recipe step 4-6) --------------------------------------------------------------------------------------
TAGS = ("contenttranslation", "contenttranslation-v2", "sectiontranslation", "campaign-external-machine-translation",
        "possible cut and paste move", "editcheck-llm-paste", "possible AI-generated citations")
# Not in the recipe; same kind of signal, so dropped too (counted separately): mw-recreated = the title was deleted
# before (dump-side stand-in for the recipe's delete-log check), the "-shown" variant of the listed LLM-paste tag, and
# two tags for pasted text.
EXTRA_TAGS = ("mw-recreated", "editcheck-llm-paste-shown", "editcheck-paste-shown", "large unwikified new article")
SUMMARY = re.compile(r"(?i)translat|split|cop(y|ied)|merg|moved from|content from|from \[\[")
ATTR_TEMPLATES = ("AI-generated", "EB1911", "DANFS", "Catholic Encyclopedia", "Include-USGov", "Source attribution",
                  "Creative Commons text attribution notice",  # recipe step 4; below: same purpose, not redirects
                  "Free-content attribution", "Cite EB1911", "Cite DANFS", "Cite Catholic Encyclopedia")
# Dmbox is the disambiguation message box: every disambiguation and set-index template calls it (Surname and Given
# name pages are set-index pages, WP:SIA).
TYPE_TEMPLATES = ("Dmbox", "Disambiguation", "Set index article", "Surname", "Given name")
MIN_WORDS, MIN_LATIN, MIN_STOP = 300, 0.9, 0.2
STOP = frozenset("the of and in to a is was for on as by with that at from his he it an were are which be this has had "
                 "its or her she their they also been not but who after have".split())
SEQ_WORDS = 1_200_000  # length of the ordered sequence; each tokenizer uses ~0.35-0.45M words of it
MAX_WORDS = 5000  # longer documents are left out of the sequence: none supplies more than ~1.5% of a tokenizer's rows
PERM, BANDS, JACCARD, NGRAM, WIN = 128, 32, 0.7, 5, 25


def tmp_of(path):  # unique across the nodes of an array job
    return f"{path}.tmp.{socket.gethostname()}.{os.getpid()}"


def write_json(path, obj):
    tmp = tmp_of(path)
    with (gzip.open(tmp, "wt", encoding="utf-8") if path.endswith(".gz") else open(tmp, "w", encoding="utf-8")) as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def read_json(path):
    with (gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")) as f:
        return json.load(f)


def write_jsonl(path, rows):
    tmp = tmp_of(path)
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=3) as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def read_jsonl(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def report(step, counts):
    os.makedirs(os.path.join(WORK, "counts"), exist_ok=True)
    write_json(os.path.join(WORK, "counts", step + ".json"), counts)
    print(json.dumps({"step": step, **counts}), flush=True)


def sha1_file(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while b := f.read(16 << 20):
            h.update(b)
    return h.hexdigest()


def iso(ts):
    """'2026-01-01 00:00:05.0' (history TSV) or '2026-01-01T00:00:05Z' (XML) -> '2026-01-01T00:00:05Z'."""
    ts = (ts or "").strip()
    return ts[:10] + "T" + ts[11:19] + "Z" if len(ts) >= 19 else ""


def order_key(page_id):
    return hashlib.sha256(str(page_id).encode()).hexdigest()


# ---- download -------------------------------------------------------------------------------------------------------
def _open(url, headers=None, method="GET"):
    req = urllib.request.Request(url, headers={"User-Agent": UA, **(headers or {})}, method=method)
    return urllib.request.urlopen(req, timeout=120)


def fetch(url, dst, sha1=None, size=None):
    """url -> dst, resuming dst.part; checks the size and sha1 before the rename. Returns the sha1 (also in dst.sha1)."""
    if os.path.exists(dst):
        return open(dst + ".sha1").read().strip()
    part = dst + ".part"
    with _open(url, method="HEAD") as r:
        total = int(r.headers["Content-Length"])
    if size is not None and total != size:
        raise RuntimeError(f"{url}: server size {total} != pinned {size}")
    for attempt in range(40):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have > total:
            os.remove(part)
            have = 0
        if have == total:
            break
        try:
            with _open(url, {"Range": f"bytes={have}-"} if have else None) as r:
                if have and r.status != 206:  # range ignored: start again
                    have = 0
                with open(part, "ab" if have else "wb") as f:
                    while b := r.read(16 << 20):
                        f.write(b)
        except Exception as e:  # network errors and short reads: resume from what is on disk
            print(f"retry {os.path.basename(dst)} at {have} bytes after {type(e).__name__}: {e}", flush=True)
            time.sleep(min(120, 10 * (attempt + 1)))
    if os.path.getsize(part) != total:
        raise RuntimeError(f"{dst}: incomplete download")
    h = sha1_file(part)
    if sha1 is not None and h != sha1:
        os.remove(part)
        raise RuntimeError(f"{dst}: sha1 {h} != published {sha1}")
    with open(dst + ".sha1.tmp", "w") as f:
        f.write(h + "\n")
    os.replace(dst + ".sha1.tmp", dst + ".sha1")
    os.replace(part, dst)
    print(f"downloaded {os.path.basename(dst)} {total} bytes sha1 {h}", flush=True)
    return h


def sha1sums(run):
    name = f"enwiki-{run}-sha1sums.txt"
    dst = os.path.join(DL, name)
    fetch(f"{DUMPS}/enwiki/{run}/{name}", dst, SHA1SUMS[run])
    return dict(reversed(line.split()) for line in open(dst) if line.strip())


def ref_chunks():
    """The 70 pages-articles chunks of the reference run, in page-id order, with their published sha1."""
    s = sha1sums(REF_RUN)
    names = [f for f in s if re.fullmatch(rf"enwiki-{REF_RUN}-pages-articles\d+\.xml-p\d+p\d+\.bz2", f)]
    return sorted(names, key=lambda f: int(re.search(r"xml-p(\d+)p", f).group(1))), s


def step_download(groups):
    os.makedirs(DL, exist_ok=True)
    jobs = []
    if "new" in groups:
        s = sha1sums(NEW_RUN)
        for f, h in NEW_CHUNKS.items():
            assert s[f] == h, f
            jobs.append((f"{DUMPS}/enwiki/{NEW_RUN}/{f}", f, h, None))
    if "history" in groups:
        jobs += [(f"{DUMPS}/other/mediawiki_history/{HIST_RUN}/enwiki/{f}", f, HIST_SHA1.get(f), n)
                 for f, n in HIST_SIZE.items()]
    if "ref" in groups:
        names, s = ref_chunks()
        jobs += [(f"{DUMPS}/enwiki/{REF_RUN}/{f}", f, s[f], None) for f in names]
    with ThreadPoolExecutor(2) as ex:  # dumps.wikimedia.org allows at most 3 connections per IP
        sums = dict(ex.map(lambda j: (j[1], fetch(j[0], os.path.join(DL, j[1]), j[2], j[3])), jobs))
    report("download_" + "_".join(groups), {
        "files": len(sums), "bytes": sum(os.path.getsize(os.path.join(DL, f)) for f in sums),
        "sha1_checked_against_published": sum(f in NEW_CHUNKS or f.startswith(f"enwiki-{REF_RUN}") for f in sums),
        "sha1_history": {f: h for f, h in sums.items() if f in HIST_SIZE}})


# ---- dump readers ---------------------------------------------------------------------------------------------------
def open_bz2(path):
    """Binary stream of a .bz2 file, decompressed by a separate process when a bzip2 binary is installed."""
    exe = shutil.which("lbzip2", path="/usr/bin:/bin") or shutil.which("bzip2", path="/usr/bin:/bin")  # system only
    if exe is None:
        return bz2.open(path, "rb"), None
    cmd = [exe, "-dc", "-n", "2", path] if exe.endswith("lbzip2") else [exe, "-dc", path]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=1 << 20)
    return p.stdout, p


def pages(path):
    """(ns, page_id, title, redirect target or None, rev_id, rev_timestamp, wikitext) of every page in a dump file."""
    f, proc = open_bz2(path)
    it = ET.iterparse(f, events=("start", "end"))
    _, root = next(it)
    P = root.tag[: root.tag.index("}") + 1] if root.tag.startswith("{") else ""
    t_page, t_ns, t_id, t_title, t_red, t_rev, t_ts, t_text = (
        P + x for x in ("page", "ns", "id", "title", "redirect", "revision", "timestamp", "text"))
    for ev, el in it:
        if ev == "end" and el.tag == t_page:
            rev, red = el.find(t_rev), el.find(t_red)
            yield (int(el.findtext(t_ns)), int(el.findtext(t_id)), el.findtext(t_title),
                   None if red is None else red.get("title", ""),
                   int(rev.findtext(t_id)), rev.findtext(t_ts), rev.findtext(t_text) or "")
            root.clear()
    f.close()
    if proc is not None and proc.wait() != 0:
        raise RuntimeError(f"decompressing {path} failed")


# ---- Template namespace ---------------------------------------------------------------------------------------------
_COMMENT = re.compile(r"<!--.*?-->", re.S)
_NOINCLUDE = re.compile(r"<noinclude>.*?</noinclude>", re.S | re.I)
_CALL = re.compile(r"(?<!\{)\{\{(?!\{)\s*([^{}|<>\[\]\n#]+?)\s*(?=\||\}\})")  # not {{{parameters}}}
TPL_VERSION = 2  # bump when the Template info changes: older files are rewritten by a Template-only pass


def tname(s):
    """Canonical template name: 'template:foo_bar#x' -> 'Foo bar' (MediaWiki: first letter case-insensitive)."""
    s = re.sub(r"[\s_]+", " ", s).strip()
    if s[:9].lower() == "template:":
        s = s[9:].lstrip()
    s = s.split("#", 1)[0].rstrip()
    return s[:1].upper() + s[1:]


def calls(wikitext):
    """Names of the templates a wikitext calls (parser functions and other namespaces left out)."""
    return {c for c in map(tname, _CALL.findall(wikitext)) if c and ":" not in c}


def new_tpl():
    return {"version": TPL_VERSION, "redirects": {}, "calls": {}}


def add_template(tpl, title, redirect, text):
    name = tname(title)
    if redirect is not None:
        tpl["redirects"][name] = tname(redirect)
        return
    c = calls(_NOINCLUDE.sub("", _COMMENT.sub("", text)))
    if c:
        tpl["calls"][name] = sorted(c)


def tpl_current(path):
    return os.path.exists(path) and read_json(path).get("version") == TPL_VERSION


def templates_only(dump, out):
    """Rewrites the Template-namespace info of one dump file (a pass without text extraction)."""
    tpl = new_tpl()
    for ns, pid, title, red, rid, rts, text in pages(dump):
        if ns == 10:
            add_template(tpl, title, red, text)
    write_json(out, tpl)


def template_sets():
    """Attribution and disambiguation / set-index template names from every Template namespace read: the seeds, the
    templates whose source calls a seed, and redirects to any of them; subpages (/doc, /sandbox, ...) left out."""
    names, _ = ref_chunks()
    files = [os.path.join(WORK, "ref", n + ".tpl.json.gz") for n in names]
    stale = [f for f in files if not tpl_current(f)]
    if stale:
        raise RuntimeError(f"{len(stale)} reference chunks have old Template info (e.g. {stale[0]}): rerun refscan")
    for n in NEW_CHUNKS:  # read last, so 2026 versions of a template win
        f = os.path.join(WORK, "cand", n + ".tpl.json.gz")
        if not tpl_current(f):
            templates_only(os.path.join(DL, n), f)
        files.append(f)
    red, call = {}, {}
    for f in files:
        t = read_json(f)
        red.update(t["redirects"])
        call.update(t["calls"])
    into = collections.defaultdict(set)
    for r, target in red.items():
        into[target].add(r)

    def with_redirects(s):
        s, todo = set(s), list(s)
        while todo:
            for r in into.get(todo.pop(), ()):
                if r not in s:
                    s.add(r)
                    todo.append(r)
        return s

    def closure(seed):
        s = with_redirects(seed)
        s |= {t for t, c in call.items() if "/" not in t and s.intersection(c)}
        return {t for t in with_redirects(s) if "/" not in t}

    sets = {"attribution": closure(ATTR_TEMPLATES), "disambiguation_or_set_index": closure(TYPE_TEMPLATES)}
    return sets, {"template_redirects": len(red), "templates_with_calls": len(call),
                  **{k + "_names": len(v) for k, v in sets.items()}}


# ---- text -----------------------------------------------------------------------------------------------------------
import mwparserfromhell as mwp  # noqa: E402  (pinned 0.7.2; installed for this script)
from mwparserfromhell.nodes import ExternalLink, Heading, HTMLEntity, Tag, Template, Text, Wikilink  # noqa: E402

_REFNAMES = r"(see also|notes|references|citations|sources|bibliography|further reading|external links|footnotes|works cited)"
_REFSECTION = re.compile(rf"{_REFNAMES}( and {_REFNAMES})?")
_HEADING = re.compile(r"^(={1,6})(.+?)\1[ \t]*$", re.M)
_DROP_TAGS = frozenset("table ref references gallery math chem ce score timeline graph imagemap inputbox categorytree "
                       "templatedata section mapframe maplink syntaxhighlight source pre includeonly".split())
_LINK_DROP = re.compile(r"\s*:?\s*(file|image|category|media)\s*:", re.I)
_INTERLANG = re.compile(r"\s*[a-z]{2,3}(-[a-z0-9]{2,8})*\s*:")
_RENDER_PARAM = {"Lang": "2", "Langx": "2", "Ill": "1", "Interlanguage link": "1", "Nowrap": "1", "Nobr": "1"}
_RENDER_TEXT = {"Ndash": "–", "Mdash": "\u2014", "Snd": " – ", "Spnd": " – ", "Spaced ndash": " – ",
                "Nbsp": " ", "'": "'", "'s": "'s"}
_MAGIC = re.compile(r"__[A-Z]+__")
_EMPTY_PARENS = re.compile(r"\((?:\s|[,;:])*\)")
_OPEN_PARENS = re.compile(r"\(\s*[,;]\s*")
_CLOSE_PARENS = re.compile(r"\s*[,;]\s*\)")
_SPACE_PUNCT = re.compile(r"[ \t]+([,;:]|\.(?=\s|$))")
_SPACES = re.compile(r"[ \t ]+")
_WORD = re.compile(r"[^\W_]+")


def cut_refs(wikitext):
    for m in _HEADING.finditer(wikitext):
        h = re.sub(r"\s+", " ", re.sub(r"'{2,}|<[^>]*>", "", m.group(2))).strip().rstrip(":").strip().lower()
        if _REFSECTION.fullmatch(h):
            return wikitext[: m.start()]
    return wikitext


def _strip(code):
    out = []
    for n in code.nodes:
        if isinstance(n, Text):
            out.append(n.value)
        elif isinstance(n, Wikilink):
            title = str(n.title)
            if _LINK_DROP.match(title) or _INTERLANG.match(title):
                continue
            s = _strip(n.text if n.text is not None else n.title)
            out.append(s[1:] if n.text is None and s.startswith(":") else s)
        elif isinstance(n, Template):
            name = tname(str(n.name))
            if name in _RENDER_TEXT:
                out.append(_RENDER_TEXT[name])
                continue
            key = _RENDER_PARAM.get(name) or ("1" if name.startswith("Lang-") else None)
            if name in ("Ill", "Interlanguage link") and n.has("lt"):
                key = "lt"
            if key is not None and n.has(key):
                out.append(_strip(n.get(key).value))
        elif isinstance(n, Tag):
            tag = str(n.tag).strip().lower()
            if tag in ("br", "hr"):
                out.append("\n")
            elif tag not in _DROP_TAGS and n.contents is not None:
                out.append(_strip(n.contents))
        elif isinstance(n, HTMLEntity):
            try:
                out.append(n.normalize())
            except ValueError:
                out.append(str(n))
        elif isinstance(n, Heading):
            out.append(_strip(n.title))
        elif isinstance(n, ExternalLink) and n.brackets and n.title is not None:
            out.append(_strip(n.title))
        # comments, other templates, arguments, bare URLs: nothing
    return "".join(out)


def extract(wikitext, cut=True):
    wikitext = _COMMENT.sub("", wikitext)
    if cut:
        wikitext = cut_refs(wikitext)
    text = _MAGIC.sub("", _strip(mwp.parse(wikitext)))
    text = _SPACE_PUNCT.sub(r"\1", _SPACES.sub(" ", _CLOSE_PARENS.sub(")", _OPEN_PARENS.sub("(", _EMPTY_PARENS.sub("", text)))))
    text = "\n".join(line.strip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def doc_text(title, wikitext, cut=True):
    return f"{title}\n\n{extract(wikitext, cut)}"


def norm_words(text):
    return _WORD.findall(unicodedata.normalize("NFKC", text).lower())


def h64(s):
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")


def windows(words, stride):
    return np.fromiter((h64(" ".join(words[i: i + WIN])) for i in range(0, len(words) - WIN + 1, stride)),
                       dtype=np.uint64)


def english(body):
    """(share of letters that are a-z once diacritics are removed, share of words that are in STOP)."""
    base = "".join(c for c in unicodedata.normalize("NFKD", body) if not unicodedata.combining(c))
    words = re.findall(r"[^\W\d_]+", body.lower())
    return (len(re.findall(r"[A-Za-z]", base)) / max(len(re.findall(r"[^\W\d_]", base)), 1),
            sum(w in STOP for w in words) / max(len(words), 1))


# ---- candidates -----------------------------------------------------------------------------------------------------
def _cand_xml(chunk):
    done = os.path.join(WORK, "cand", chunk + ".json")
    if os.path.exists(done):
        return
    n, by_ns, tpl, rows = collections.Counter(), collections.Counter(), new_tpl(), []
    for ns, pid, title, red, rid, rts, text in pages(os.path.join(DL, chunk)):
        by_ns[ns] += 1
        if ns == 10:
            add_template(tpl, title, red, text)
        if ns != 0:
            continue
        if pid < FIRST_ID:
            n["ns0_before_first_id"] += 1
        elif red is not None:
            n["ns0_redirects"] += 1
        else:
            rows.append({"page_id": pid, "title": title, "rev_id": rid, "rev_ts": rts, "wikitext": text})
    write_jsonl(os.path.join(WORK, "cand", chunk + ".pages.jsonl.gz"), rows)
    write_json(os.path.join(WORK, "cand", chunk + ".tpl.json.gz"), tpl)
    write_json(done, {"pages": sum(by_ns.values()), "by_ns": {str(k): v for k, v in sorted(by_ns.items())},
                      "ns0_id_ge_first_not_redirect": len(rows), **n})


def _cand_hist(fname):
    done = os.path.join(WORK, "cand", fname + ".json")
    if os.path.exists(done):
        return
    n, first, dered, examples = collections.Counter(), {}, {}, []
    f, proc = open_bz2(os.path.join(DL, fname))
    for line in io.TextIOWrapper(f, encoding="utf-8", errors="replace", newline="\n"):
        n["lines"] += 1
        p = line.rstrip("\n").split("\t")
        if len(p) != len(HIST_COLS) or p[0] != "enwiki":
            n["bad_lines"] += 1
            continue
        if p[H["event_entity"]] != "revision":
            continue
        n["revision_rows"] += 1
        pid = p[H["page_id"]]
        if not pid or int(pid) < FIRST_ID or p[H["page_namespace"]] != "0":
            continue
        n["revision_rows_ns0_id_ge_first"] += 1
        pid, key = int(pid), (iso(p[H["event_timestamp"]]), int(p[H["revision_id"]] or 0))
        if "mw-removed-redirect" in parse_tags(p[H["revision_tags"]]):  # the edit that turned a redirect into text
            d = dered.get(pid)
            if d is None or (d["ts"], d["rev"]) > key:
                dered[pid] = {"ts": key[0], "rev": key[1], "comment": p[H["event_comment"]],
                              "tags": p[H["revision_tags"]]}
        cur = first.get(pid)
        if cur is not None and (cur["ts"], cur["rev"]) <= key:
            if cur["fe"] != p[H["page_first_edit_timestamp"]]:
                n["first_edit_disagrees"] += 1
            continue
        first[pid] = {"ts": key[0], "rev": key[1], "fe": p[H["page_first_edit_timestamp"]],
                      "parent": p[H["revision_parent_id"]], "comment": p[H["event_comment"]],
                      "user_id": p[H["event_user_id"]], "user": p[H["event_user_text_historical"]],
                      "tags": p[H["revision_tags"]], "redirect": p[H["page_is_redirect"]],
                      "deleted": p[H["page_is_deleted"]], "created": p[H["page_creation_timestamp"]]}
        if len(examples) < 3:
            examples.append({k: p[H[k]] for k in ("event_timestamp", "page_first_edit_timestamp", "revision_tags",
                                                  "page_is_redirect", "revision_parent_id")})
    if proc is not None and proc.wait() != 0:
        raise RuntimeError(f"decompressing {fname} failed")
    write_json(os.path.join(WORK, "cand", fname + ".first.json.gz"), {"first": first, "dered": dered})
    write_json(done, {**n, "pages": len(first), "dered_pages": len(dered), "examples": examples})


def _part(p):
    kind, name = p
    (_cand_xml if kind == "xml" else _cand_hist)(name)


def parse_tags(s):
    """revision_tags: 'a,b,c' with commas inside values escaped (wikitech); also accepts 'array(a,b)'."""
    s = (s or "").strip()
    if s.startswith("array(") and s.endswith(")"):
        s = s[6:-1]
    return [t.replace("\\,", ",").strip() for t in re.split(r"(?<!\\),", s) if t.strip()] if s else []


def step_candidates():
    out = os.path.join(WORK, "candidates.jsonl.gz")
    counts_path = os.path.join(WORK, "counts", "candidates.json")
    if os.path.exists(out) and os.path.exists(counts_path):
        return print(json.dumps({"step": "candidates", **read_json(counts_path)}))
    os.makedirs(os.path.join(WORK, "cand"), exist_ok=True)
    parts = [("xml", c) for c in NEW_CHUNKS] + [("hist", f) for f in HIST_SIZE]
    todo = [p for p in parts if not os.path.exists(os.path.join(WORK, "cand", p[1] + ".json"))]
    if todo:
        with get_context("fork").Pool(min(len(todo), NPROC)) as pool:
            pool.map(_part, todo, chunksize=1)
    hist, dered, n = {}, {}, collections.Counter()
    for f in HIST_SIZE:
        c = read_json(os.path.join(WORK, "cand", f + ".json"))
        n["history_lines"] += c["lines"]
        n["history_bad_lines"] += c.get("bad_lines", 0)
        part = read_json(os.path.join(WORK, "cand", f + ".first.json.gz"))
        for pid, r in part["dered"].items():
            pid = int(pid)
            if pid not in dered or (r["ts"], r["rev"]) < (dered[pid]["ts"], dered[pid]["rev"]):
                dered[pid] = r
        for pid, r in part["first"].items():
            pid = int(pid)
            cur = hist.get(pid)
            if cur is None or (r["ts"], r["rev"]) < (cur["ts"], cur["rev"]):
                if cur is not None and cur["fe"] != r["fe"]:
                    n["first_edit_disagrees_across_months"] += 1
                hist[pid] = r
    rows, months = [], collections.Counter()
    for chunk in NEW_CHUNKS:
        c = read_json(os.path.join(WORK, "cand", chunk + ".json"))
        for k in ("pages", "ns0_before_first_id", "ns0_redirects", "ns0_id_ge_first_not_redirect"):
            n["xml_" + k] += c.get(k, 0)
        for r in read_jsonl(os.path.join(WORK, "cand", chunk + ".pages.jsonl.gz")):
            h = hist.get(r["page_id"])
            if h is None:
                n["drop_no_history_row_2026_01_10"] += 1
                continue
            fe = iso(h["fe"])
            if not T0 <= fe < T1:
                n["drop_first_edit_outside_window"] += 1
                continue
            if h["ts"] != fe:
                n["drop_first_revision_not_found"] += 1
                continue
            if h["redirect"] == "true":
                n["note_history_says_redirect"] += 1
            r["first_edit"] = fe
            r["first_rev"] = {"rev_id": h["rev"], "parent": h["parent"], "comment": h["comment"],
                              "author": f"id:{h['user_id']}" if h["user_id"] else f"text:{h['user']}" if h["user"]
                              else f"unknown:{r['page_id']}",  # a hidden user name counts as its own author
                              "tags": parse_tags(h["tags"])}
            d = dered.get(r["page_id"])  # pages created as a redirect: the edit that put the first text there
            r["dered_rev"] = d and {"rev_id": d["rev"], "comment": d["comment"], "tags": parse_tags(d["tags"])}
            n["with_redirect_conversion"] += d is not None
            months[fe[:7]] += 1
            rows.append(r)
    rows.sort(key=lambda r: r["page_id"])
    write_jsonl(out, rows)
    tags = collections.Counter(t for r in rows for t in r["first_rev"]["tags"])
    report("candidates", {**n, "candidates": len(rows), "by_month": dict(sorted(months.items())),
                          "first_revision_tags_top": dict(tags.most_common(40))})


# ---- reference scan -------------------------------------------------------------------------------------------------
def _ref_batch(batch):
    hs, words, failed = [], 0, 0
    for title, text in batch:
        try:
            w = norm_words(doc_text(title, text, cut=False))
        except Exception:  # unparsable page: its raw wikitext instead (more words, so more windows)
            failed += 1
            w = norm_words(f"{title}\n\n{text}")
        words += len(w)
        hs.append(windows(w, WIN))
    return (np.concatenate(hs) if hs else np.empty(0, np.uint64)), words, len(batch), failed


def refscan_chunk(name):
    done = os.path.join(WORK, "ref", name + ".json")
    if os.path.exists(done):
        if not tpl_current(os.path.join(WORK, "ref", name + ".tpl.json.gz")):
            templates_only(os.path.join(DL, name), os.path.join(WORK, "ref", name + ".tpl.json.gz"))
        return read_json(done)
    path = os.path.join(DL, name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path}: run download ref first")
    os.makedirs(os.path.join(WORK, "ref"), exist_ok=True)
    t0, n, by_ns, tpl, hashes, pending, batch = time.time(), collections.Counter(), collections.Counter(), new_tpl(), \
        [], collections.deque(), []
    with get_context("fork").Pool(max(1, NPROC - 2)) as pool:
        def drain(k):
            while len(pending) > k:
                h, w, d, e = pending.popleft().get()
                hashes.append(h)
                n["words"] += w
                n["docs"] += d
                n["parse_failed"] += e

        for ns, pid, title, red, rid, rts, text in pages(path):
            by_ns[ns] += 1
            if ns == 10:
                add_template(tpl, title, red, text)
            if ns not in (0, 118) or red is not None:
                continue
            if pid >= FIRST_ID:
                n["skipped_created_2026"] += 1
                continue
            batch.append((title, text))
            if len(batch) == 64:
                pending.append(pool.apply_async(_ref_batch, (batch,)))
                batch = []
                drain(4 * NPROC)
        if batch:
            pending.append(pool.apply_async(_ref_batch, (batch,)))
        drain(0)
    h = np.unique(np.concatenate(hashes)) if hashes else np.empty(0, np.uint64)
    tmp = tmp_of(os.path.join(WORK, "ref", name + ".npy"))
    with open(tmp, "wb") as f:
        np.save(f, h)
    os.replace(tmp, os.path.join(WORK, "ref", name + ".npy"))
    write_json(os.path.join(WORK, "ref", name + ".tpl.json.gz"), tpl)
    c = {"pages": sum(by_ns.values()), "by_ns": {str(k): v for k, v in sorted(by_ns.items())}, **n,
         "windows": int(h.size), "seconds": round(time.time() - t0)}
    write_json(done, c)
    print(name, json.dumps(c), flush=True)
    return c


def step_refscan(which):
    names, _ = ref_chunks()
    if which == ["task"]:
        which = [os.environ["SLURM_ARRAY_TASK_ID"]]
    idx = range(len(names)) if which == ["all"] else [int(i) for i in which]
    for i in idx:
        refscan_chunk(names[i])
    done = [read_json(os.path.join(WORK, "ref", m + ".json")) for m in names
            if os.path.exists(os.path.join(WORK, "ref", m + ".json"))]
    report("refscan", {"chunks": len(names), "chunks_done": len(done),
                       **{k: sum(d.get(k, 0) for d in done) for k in ("pages", "docs", "words", "windows",
                                                                      "skipped_created_2026")}})


# ---- filter ---------------------------------------------------------------------------------------------------------
_TYPE_CATEGORY = re.compile(r"\[\[\s*category\s*:\s*(all\s+)?(disambiguation pages|set index articles)", re.I)


def _analyse(item):
    title, wikitext = item
    try:
        text = doc_text(title, wikitext, cut=True)
    except Exception:
        return None
    body = text[len(title) + 2:]
    latin_share, stop_share = english(body)
    return {"templates": sorted(calls(_COMMENT.sub("", wikitext))), "magic_disambig": "__DISAMBIG__" in wikitext.upper(),
            "type_category": bool(_TYPE_CATEGORY.search(wikitext)), "text": text, "words": len(text.split()),
            "latin": latin_share, "stop": stop_share}


def step_filter():
    out = os.path.join(WORK, "filtered.jsonl.gz")
    counts_path = os.path.join(WORK, "counts", "filter.json")
    if os.path.exists(out) and os.path.exists(counts_path):
        return print(json.dumps({"step": "filter", **read_json(counts_path)}))
    sets, tstats = template_sets()
    cands = list(read_jsonl(os.path.join(WORK, "candidates.jsonl.gz")))
    n, hits = {"candidates": len(cands)}, collections.defaultdict(collections.Counter)
    tags = {t.lower() for t in TAGS}
    keep = []
    for c in cands:
        h = {t.lower() for t in c["first_rev"]["tags"]} & tags
        hits["tags"].update(h)
        if not h:
            keep.append(c)
    n["after_revision_tags"] = len(keep)
    extra, keep2 = {t.lower() for t in EXTRA_TAGS}, []
    for c in keep:
        h = {t.lower() for t in c["first_rev"]["tags"]} & extra
        hits["extra_tags"].update(h)
        if not h:
            keep2.append(c)
    keep = keep2
    n["after_extra_tags"] = len(keep)
    keep = [c for c in keep if not SUMMARY.search(c["first_rev"]["comment"] or "")]
    n["after_first_edit_summary"] = len(keep)
    every, keep2 = tags | extra, []
    for c in keep:  # pages created as a redirect: tags and summary of the edit that replaced it by text
        d = c.get("dered_rev")
        h = d and ({t.lower() for t in d["tags"]} & every or ({"summary"} if SUMMARY.search(d["comment"] or "") else set()))
        hits["redirect_conversion"].update(h or ())
        if not h:
            keep2.append(c)
    keep = keep2
    n["after_redirect_conversion_edit"] = len(keep)
    with get_context("fork").Pool(NPROC) as pool:
        res = pool.map(_analyse, [(c["title"], c["wikitext"]) for c in keep], chunksize=16)
    n["parse_failed"] = sum(r is None for r in res)
    stage = []
    for c, r in zip(keep, res):
        if r is None:
            continue
        h = set(r["templates"]) & sets["attribution"]
        hits["attribution_templates"].update(h)
        if not h:
            stage.append((c, r))
    n["after_attribution_templates"] = len(stage)
    nxt = []
    for c, r in stage:
        t, tpls = c["title"], set(r["templates"])
        dab = tpls & sets["disambiguation_or_set_index"]
        why = ("list" if t.startswith(("List of", "Lists of")) else
               "disambiguation_or_set_index" if t.endswith("(disambiguation)") or r["magic_disambig"] or dab else
               "category" if r["type_category"] else None)
        hits["type"][why or "kept"] += 1
        hits["type_templates"].update(dab)
        if why is None:
            nxt.append((c, r))
    n["after_type"] = len(nxt)
    nxt = [(c, r) for c, r in nxt if r["words"] >= MIN_WORDS]
    n["after_min_words"] = len(nxt)
    eng = [(c, r) for c, r in nxt if r["latin"] >= MIN_LATIN and r["stop"] >= MIN_STOP]
    n["after_english"] = len(eng)
    stop = np.array([r["stop"] for _, r in nxt])
    asc = np.array([r["latin"] for _, r in nxt])
    write_jsonl(out, ({"page_id": c["page_id"], "title": c["title"], "rev_id": c["rev_id"],
                       "first_edit": c["first_edit"], "month": c["first_edit"][:7], "author": c["first_rev"]["author"],
                       "words": r["words"], "text": r["text"]} for c, r in eng))
    report("filter", {**n, **tstats, "hits": {k: dict(v.most_common()) for k, v in hits.items()},
                      "stop_share_quantiles": np.quantile(stop, [0.001, 0.01, 0.05, 0.5]).round(3).tolist() if len(stop) else [],
                      "latin_share_quantiles": np.quantile(asc, [0.001, 0.01, 0.05, 0.5]).round(3).tolist() if len(asc) else [],
                      "by_month": dict(sorted(collections.Counter(c["first_edit"][:7] for c, _ in eng).items())),
                      "words": int(sum(r["words"] for _, r in eng))})


# ---- dedup ----------------------------------------------------------------------------------------------------------
_P31 = (1 << 31) - 1
_RNG = np.random.default_rng(20261122)
_A = _RNG.integers(1, _P31, PERM, dtype=np.uint64)
_B = _RNG.integers(0, _P31, PERM, dtype=np.uint64)


def _minhash(text):
    w = norm_words(text)
    sh = np.fromiter((int.from_bytes(hashlib.blake2b(" ".join(w[i: i + NGRAM]).encode(), digest_size=4).digest(),
                                     "little") for i in range(max(1, len(w) - NGRAM + 1))), dtype=np.uint64)
    sh = np.unique(sh) % np.uint64(_P31)
    return ((_A[:, None] * sh[None, :] + _B[:, None]) % np.uint64(_P31)).min(axis=1).astype(np.uint32)


def step_dedup():
    out = os.path.join(WORK, "dedup.json")
    if os.path.exists(out):
        return print(json.dumps({"step": "dedup", **read_json(os.path.join(WORK, "counts", "dedup.json"))}))
    docs = [(d["page_id"], d["author"]) for d in read_jsonl(os.path.join(WORK, "filtered.jsonl.gz"))]
    with get_context("fork").Pool(NPROC) as pool:
        sig = np.stack(pool.map(_minhash, (d["text"] for d in read_jsonl(os.path.join(WORK, "filtered.jsonl.gz"))),
                                chunksize=32))
    rows = PERM // BANDS
    pairs = set()
    for b in range(BANDS):
        key = np.ascontiguousarray(sig[:, b * rows:(b + 1) * rows]).view(np.dtype((np.void, 4 * rows))).ravel()
        _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        members = np.split(np.argsort(inv.ravel(), kind="stable"), np.cumsum(cnt)[:-1])
        for g in np.flatnonzero(cnt > 1):
            pairs.update(itertools.combinations(sorted(members[g].tolist()), 2))
    parent = list(range(len(docs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    linked = 0
    for i, j in pairs:
        if (sig[i] == sig[j]).mean() >= JACCARD:
            linked += 1
            a, b = find(i), find(j)
            if a != b:
                parent[max(a, b)] = min(a, b)  # docs are sorted by page_id: the root is the lowest page_id
    groups = collections.defaultdict(list)
    for i in range(len(docs)):
        groups[find(i)].append(i)
    keep = sorted(min(g) for g in groups.values())
    near = {docs[i][0]: docs[find(i)][0] for i in range(len(docs)) if find(i) != i}
    per_author, kept, capped = collections.Counter(), [], []
    for i in sorted(keep, key=lambda i: order_key(docs[i][0])):
        pid, author = docs[i]
        per_author[author] += 1
        (kept if per_author[author] <= 3 else capped).append(pid)
    write_json(out, {"kept": sorted(kept), "near_duplicate_of": near, "author_capped": sorted(capped)})
    report("dedup", {"documents": len(docs), "candidate_pairs": len(pairs), "linked_pairs": linked,
                     "after_minhash": len(keep), "groups_with_duplicates": sum(len(g) > 1 for g in groups.values()),
                     "after_author_cap": len(kept), "authors_capped": sum(v > 3 for v in per_author.values())})


# ---- decontamination ------------------------------------------------------------------------------------------------
def _cand_windows(text):
    return windows(norm_words(text), 1)


def step_decontam():
    out = os.path.join(WORK, "decontam.json")
    if os.path.exists(out):
        return print(json.dumps({"step": "decontam", **read_json(os.path.join(WORK, "counts", "decontam.json"))}))
    names, _ = ref_chunks()
    missing = [m for m in names if not os.path.exists(os.path.join(WORK, "ref", m + ".json"))]
    if missing:
        raise RuntimeError(f"{len(missing)} reference chunks not scanned yet, e.g. {missing[0]}")
    kept = set(read_json(os.path.join(WORK, "dedup.json"))["kept"])
    docs = [(d["page_id"], d["month"], d["text"]) for d in read_jsonl(os.path.join(WORK, "filtered.jsonl.gz"))
            if d["page_id"] in kept]
    with get_context("fork").Pool(NPROC) as pool:
        win = pool.map(_cand_windows, [t for _, _, t in docs], chunksize=32)
    hs = np.concatenate(win)
    owner = np.repeat(np.arange(len(docs)), [len(w) for w in win])
    ref = np.unique(np.concatenate([np.load(os.path.join(WORK, "ref", m + ".npy")) for m in names]))
    pos = np.minimum(np.searchsorted(ref, hs), len(ref) - 1)
    hit = ref[pos] == hs
    per_doc = np.bincount(owner[hit], minlength=len(docs))
    clean = [docs[i][0] for i in range(len(docs)) if per_doc[i] == 0]
    dropped = {docs[i][0]: int(per_doc[i]) for i in range(len(docs)) if per_doc[i]}
    write_json(out, {"kept": clean, "dropped_hits": dropped})
    hits = np.array(list(dropped.values()) or [0])
    report("decontam", {"documents": len(docs), "reference_windows": int(ref.size), "candidate_windows": int(hs.size),
                        "dropped": len(dropped), "after_decontam": len(clean),
                        "dropped_hits_quantiles": np.quantile(hits, [0.1, 0.5, 0.9]).tolist(),
                        "dropped_by_month": dict(sorted(collections.Counter(m for p, m, _ in docs if p in dropped).items())),
                        "kept_by_month": dict(sorted(collections.Counter(m for p, m, _ in docs if p not in dropped).items()))})


# ---- order and pack -------------------------------------------------------------------------------------------------
def sequence():
    path = os.path.join(WORK, "sequence.jsonl.gz")
    if not os.path.exists(path):
        kept = set(read_json(os.path.join(WORK, "decontam.json"))["kept"])
        by_month, too_long = {m: [] for m in MONTHS}, 0
        for d in read_jsonl(os.path.join(WORK, "filtered.jsonl.gz")):
            if d["page_id"] in kept:
                if d["words"] > MAX_WORDS:
                    too_long += 1
                else:
                    by_month[d["month"]].append(d)
        for m in MONTHS:
            by_month[m].sort(key=lambda d: order_key(d["page_id"]))
        words, pos, seq, total = dict.fromkeys(MONTHS, 0), dict.fromkeys(MONTHS, 0), [], 0
        while total < SEQ_WORDS:
            avail = [m for m in MONTHS if pos[m] < len(by_month[m])]
            if not avail:
                break
            m = min(avail, key=lambda m: (words[m], m))  # the month with the fewest words so far
            d = by_month[m][pos[m]]
            pos[m] += 1
            words[m] += d["words"]
            total += d["words"]
            seq.append({"page_id": d["page_id"], "rev_id": d["rev_id"], "title": d["title"],
                        "first_edit": d["first_edit"], "words": d["words"],
                        "sha256": hashlib.sha256(d["text"].encode()).hexdigest(), "text": d["text"]})
        write_jsonl(path, seq)
        report("sequence", {"pool": len(kept), "over_max_words": too_long, "docs": len(seq), "words": total,
                            "words_by_month": words})
    return list(read_jsonl(path))


def load_prepare(tok_path):
    """data/prepare.py as a module for one tokenizer (it reads TOKENS_ROOT and TOKENIZER_DIR from sys.argv)."""
    sys.argv = [os.path.join(REPO, "data", "prepare.py"), TOKENS, tok_path]
    spec = importlib.util.spec_from_file_location("prepare", sys.argv[0])
    mod = importlib.util.module_from_spec(spec)
    sys.modules["prepare"] = mod  # worker processes unpickle prepare._enc by this name
    spec.loader.exec_module(mod)
    return mod


def pack_one(tokdir):
    tag = os.path.basename(os.path.normpath(tokdir))
    res_path = os.path.join(WORK, "pack", tag + ".json")
    man_path = os.path.join(tokdir, "manifest.json")
    raw = open(man_path).read()
    man = json.loads(raw)
    prep = load_prepare(man["tokenizer"])
    assert os.path.realpath(prep.OUT) == os.path.realpath(tokdir), (prep.OUT, tokdir)
    tok = prep.AutoTokenizer.from_pretrained(man["tokenizer"])
    frame = prep.framing(tok)
    if "framing" in man:
        assert man["framing"] == frame, (man["framing"], frame)
    else:  # format 1 (no "format" key): documents joined by <|endoftext|>, no BOS; format 2 frames them the same way
        assert frame["bos_id"] is None and (man["separator"], man["separator_id"]) == (frame["separator"],
                                                                                        frame["separator_id"]), frame
    seq = sequence()
    texts = [d["text"] for d in seq]
    dst = os.path.join(tokdir, SPLIT + ".u32")
    if not os.path.exists(dst):
        for f in os.listdir(tokdir):  # leftovers of a preempted write of this split
            if f.startswith(SPLIT + ".u32.tmp."):
                os.remove(os.path.join(tokdir, f))
        rows = prep.write(SPLIT, (texts[i: i + 32] for i in range(0, len(texts), 32)), ROWS)
        assert rows == ROWS, f"only {rows} rows: lengthen the sequence"
    a = np.fromfile(dst, dtype=np.uint32)
    assert a.size == ROWS * T, a.size
    prep._init()  # the same tokenizer and framing in this process: the expected stream, document by document
    enc, total = [], 0
    for t in texts:
        enc.append(prep._enc([t]))
        total += len(enc[-1])
        if total >= ROWS * T:
            break
    expect = prep.row_start(np.concatenate(enc)[: ROWS * T].reshape(-1, T).copy(), frame).reshape(-1)  # BOS at row start
    assert np.array_equal(a, expect), "file differs from prepare._enc of the sequence"
    nd, pre = len(enc), 1 if frame["bos_id"] is not None else 0
    dec = [(tok.decode(e[pre:-1].tolist(), clean_up_tokenization_spaces=False), t) for e, t in zip(enc[:-1], texts)]
    bad = [(r, t) for r, t in dec if r not in (t, unicodedata.normalize("NFC", t))]  # exact round trip
    mismatch = len(bad)
    # a tokenizer without byte fallback that emits no <unk> drops the characters it cannot encode (Tucano, LLäMmlein,
    # ): allowed only if every mismatch is such a deletion (the decoded text is a subsequence of the document), and
    # recorded; any inserted or changed character still fails
    subseq = lambda x, y: (lambda it: all(c in it for c in x))(iter(y))
    # the tokenizer's own normalizer defines the text the model sees (Violet merges '' into "): a decode equal to the
    # normalized document, or a deletion from it, is allowed too and counted
    norm = getattr(getattr(tok, "backend_tokenizer", None), "normalizer", None)
    nt = lambda t: norm.normalize_str(t) if norm is not None else t
    dropped = all(subseq(r, t) or subseq(r, unicodedata.normalize("NFC", t)) or subseq(r, nt(t)) for r, t in bad)
    normalized = sum(not (subseq(r, t) or subseq(r, unicodedata.normalize("NFC", t))) and subseq(r, nt(t)) for r, t in bad)
    special = sum(any(s in t for s in tok.all_special_tokens) for t in texts[:nd])
    used = enc[-1].size - (total - ROWS * T)
    month_words = collections.Counter()  # the last document counts with the share of its tokens that was used
    for i, d in enumerate(seq[:nd]):
        month_words[d["first_edit"][:7]] += d["words"] * (used / enc[-1].size if i == nd - 1 else 1)
    res = {"tokdir": tag, "tokenizer": man["tokenizer"], "framing": frame, "docs": nd, "last_page_id": seq[nd - 1]["page_id"],
           "last_doc_tokens_used": int(used), "last_doc_tokens": int(enc[-1].size),
           "words": int(sum(d["words"] for d in seq[:nd - 1]) + seq[nd - 1]["words"] * used / enc[-1].size),
           "words_complete_docs": int(sum(d["words"] for d in seq[:nd - 1])),
           "separators": int((a == frame["separator_id"]).sum()), "decode_mismatch_docs": int(mismatch),
           "dropped_chars": int(sum(len(t) - len(r) for r, t in bad)), "chars": int(sum(len(t) for _, t in dec)),
           "normalized_docs": int(normalized),
           "docs_with_special_token_text": int(special),
           "month_word_share": {m: round(v / sum(month_words.values()), 4) for m, v in sorted(month_words.items())},
           "row0_head": tok.decode(a[:24].tolist(), clean_up_tokenization_spaces=False)}
    assert mismatch == 0 or dropped, res
    entry = {"rows": ROWS, "tokens": ROWS * T,
             "sources": [{"file": f, "sha1": h} for f, h in NEW_CHUNKS.items()] +
                        [{"file": "data/heldout_wiki26_manifest.jsonl"}],
             "docs_of_source": f"0-{nd - 1}", "last_page_id": seq[nd - 1]["page_id"],
             **({"lossy": {k: res[k] for k in ("decode_mismatch_docs", "dropped_chars", "chars", "normalized_docs")}} if mismatch else {})}
    if man["splits"].get(SPLIT) != entry:
        assert json.dumps(man, indent=1) == raw, "manifest.json is not in json.dump(indent=1) form"
        backup = man_path + ".bak_wiki26"
        if not os.path.exists(backup):
            shutil.copy2(man_path, backup)
        old = json.load(open(backup))
        man["splits"][SPLIT] = entry
        tmp = tmp_of(man_path)
        with open(tmp, "w") as f:
            json.dump(man, f, indent=1)  # as prepare.save writes it
        os.replace(tmp, man_path)
        new = json.load(open(man_path))
        assert {k: v for k, v in new.items() if k != "splits"} == {k: v for k, v in old.items() if k != "splits"}
        assert all(new["splits"][k] == v for k, v in old["splits"].items() if k != SPLIT)
    os.makedirs(os.path.dirname(res_path), exist_ok=True)
    write_json(res_path, res)
    print(json.dumps(res), flush=True)


def step_pack(tokdir=None):
    if tokdir:
        return pack_one(tokdir)
    seq = sequence()
    dirs = sorted(d for d in os.listdir(TOKENS) if os.path.exists(os.path.join(TOKENS, d, "manifest.json")))
    for d in dirs:
        done = os.path.join(WORK, "pack", d + ".json")
        if not (os.path.exists(done) and os.path.exists(os.path.join(TOKENS, d, SPLIT + ".u32"))):
            subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "pack", "--tokdir",
                            os.path.join(TOKENS, d)], check=True)
    res = [read_json(os.path.join(WORK, "pack", d + ".json")) for d in dirs]
    nd = max(r["docs"] for r in res)
    tmp = tmp_of(DOC_MANIFEST)
    with open(tmp, "w", encoding="utf-8") as f:
        for d in seq[:nd]:
            f.write(json.dumps({k: d[k] for k in ("page_id", "rev_id", "title", "first_edit", "words", "sha256")},
                               ensure_ascii=False) + "\n")
    os.replace(tmp, DOC_MANIFEST)
    report("pack", {"sequence_docs": len(seq), "sequence_words": sum(d["words"] for d in seq), "manifest_docs": nd,
                    "manifest_words": sum(d["words"] for d in seq[:nd]),
                    "per_tokenizer": {r["tokdir"]: {k: r[k] for k in ("docs", "last_page_id", "words", "separators",
                                                                     "month_word_share")} for r in res}})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="step", required=True)
    sub.add_parser("download").add_argument("groups", nargs="+", choices=("new", "history", "ref"))
    sub.add_parser("candidates")
    sub.add_parser("refscan").add_argument("chunks", nargs="+", help="chunk indices, 'all', or 'task' (array id)")
    sub.add_parser("filter")
    sub.add_parser("dedup")
    sub.add_parser("decontam")
    sub.add_parser("pack").add_argument("--tokdir")
    a = ap.parse_args()
    os.makedirs(WORK, exist_ok=True)
    {"download": lambda: step_download(a.groups), "candidates": step_candidates,
     "refscan": lambda: step_refscan(a.chunks), "filter": step_filter, "dedup": step_dedup,
     "decontam": step_decontam, "pack": lambda: step_pack(a.tokdir)}[a.step]()


if __name__ == "__main__":
    main()
