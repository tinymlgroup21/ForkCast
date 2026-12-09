"""Parent registry: every checkpoint of the Models table with an exact HF repo + revision (proposed rules).

  python -m wm.parents plan/parents.json      # queries the HF hub once, writes the registry (commit it)

Stage rules:
- Pythia 70M / 160M / 410M, PolyPythias seeds 1-9; Pythia 1.4B, 1.4B-deduped, 2.8B (original seed):
  steps 4000, 16000, 64000, 143000 (2.8%, 11%, 45%, 100% of training); 70M / 160M / 410M seeds 1-9 also
  at steps 100000 and 120000 (70%, 84%;), where the effects change fastest, and from v3 on at 80000, 110000 and
  130000 (56%, 77%, 91%;);
- OLMo-2 1B: stage 1 at ~5% / ~25% / 100% of its steps, and the final model (after stage 2);
- Olmo 3 7B: stage 1 at ~25% and 100%, end of stage 2, end of stage 3;
- Olmo 3 32B: end of stage 1 and the final model;
- SmolLM2, Qwen3 Base, Llama: the released model only; from v3 SmolLM2 also at three intermediate
  checkpoints per size and the 1.7B, plus TinyLlama, OLMo-1B (4 checkpoints each), Pleias, Qwen2.5 and the sealed
  Granite 3.3 base (`batch2`).
"""
import json
import re
import sys
import urllib.request

PYTHIA_STEPS = (4000, 16000, 64000, 143000)
PYTHIA_STEPS_LATE = (100000, 120000)  # 70M / 160M / 410M x seeds 1-9 only: 54 parents (added 11-22)
PYTHIA_STEPS_V3 = (80000, 110000, 130000)  # the same 27 models: 81 parents (added 11-23)


def branches(repo):
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/refs", timeout=60) as r:
        return [b["name"] for b in json.load(r)["branches"]]


def step(name):
    m = re.search(r"-step(\d+)", name)
    return int(m.group(1)) if m else None


def nearest(names, prefix, target):
    cand = [n for n in names if n.startswith(prefix + "-step")]
    return min(cand, key=lambda n: abs(step(n) - target))


def last(names, prefix):
    return max((n for n in names if n.startswith(prefix + "-step")), key=step)


# training-data facts per family, as primary sources state them ("not stated" otherwise); details and quotes in
# research_parent_data.md. cutoff_type: "text" = latest dated training text, "stated" = the card's cutoff.
FAMILY_DATA = {
    "pythia": {"data_cutoff": "2020-09", "cutoff_type": "text (newest dated Pile parts)", "fineweb_edu": "no", "c4": "no",
               "wikipedia": "yes", "data_sources": "Pile arXiv 2101.00027 Table 1, App. C; Pythia 2304.01373 2.2, 2.4; PolyPythias 2503.09543 2"},
    "smollm2": {"data_cutoff": "not stated (repos created 2024-10-31)", "cutoff_type": "upper bound", "fineweb_edu": "yes",
                "c4": "not stated", "wikipedia": "not stated", "data_sources": "arXiv 2502.02737 3.2, 6; HF model cards"},
    "qwen3": {"data_cutoff": "not stated (weights uploaded 2025-04-28)", "cutoff_type": "upper bound", "fineweb_edu": "not stated",
              "c4": "not stated", "wikipedia": "not stated", "data_sources": "arXiv 2505.09388 3.1-3.2; Qwen3 Base model cards"},
    "llama3": {"data_cutoff": "2023-12", "cutoff_type": "stated (model cards)", "fineweb_edu": "not stated", "c4": "not stated",
               "wikipedia": "not stated as a source (only as a quality-classifier target)",
               "data_sources": "meta-llama model cards; arXiv 2407.21783 3.1, 3.1.1",
               "shares": "tokenizer: holds OLMo-2's cl100k merges (the rule of Kanana 1.5; #42, 27 Nov)"},
    "olmo2": {"data_cutoff": "2024-09-30 (card states 2023-12)", "cutoff_type": "text (Stack Exchange dump in Dolmino)",
              "fineweb_edu": "no (its classifier selects DCLM data)", "c4": "no", "wikipedia": "yes",
              "data_sources": "allenai/OLMo-2-0425-1B card; arXiv 2501.00656 Tables 4-5, 4.3, App. B.1; Dolma 2402.00159 App. N.3"},
    "olmo3": {"data_cutoff": "2025-06-03 (cards state 2024-12)", "cutoff_type": "text (STEM-heavy crawl in mid-training)",
              "fineweb_edu": "no", "c4": "no", "wikipedia": "yes",
              "data_sources": "Olmo-3 model cards; arXiv 2512.13961 Tables 4-5, 3.4.1-3.4.3, 3.5.2, App. A.2.1"},
    # v3 batch 2 (11-23): research_v3_families.md section 5
    "tinyllama": {"data_cutoff": "2023-03 (Wikipedia dump 2023-03-20 via SlimPajama)", "cutoff_type": "text (newest dated component)",
                  "fineweb_edu": "no", "c4": "yes (26.7% of SlimPajama)", "wikipedia": "yes (3.8%)",
                  "data_sources": "arXiv 2401.02385 2.1, 2.4, 2.5; README; issues #27, #67, #83; SlimPajama-DC Table 1"},
    "olmo1": {"data_cutoff": "2023-03 (card: Feb./March 2023)", "cutoff_type": "stated (card)", "fineweb_edu": "no", "c4": "yes",
              "wikipedia": "yes", "data_sources": "allenai/OLMo-1B-hf card; configs/official-0724/OLMo-1B.yaml; arXiv 2402.00838 Table 1, 3.1-3.2"},
    "pleias": {"data_cutoff": "not stated (repos created 2024-11-19 / 27)", "cutoff_type": "upper bound", "fineweb_edu": "no",
               "c4": "no", "wikipedia": "yes", "data_sources": "Pleias 1.0 report Table 3, 3-4; Common Corpus arXiv 2506.01732"},
    "qwen25": {"data_cutoff": "not stated (repos created 2024-09-15)", "cutoff_type": "upper bound", "fineweb_edu": "not stated",
               "c4": "not stated", "wikipedia": "not stated", "data_sources": "arXiv 2412.15115 3.1-3.3; Qwen2.5 cards"},
    "opt": {"data_cutoff": "2021-09-28 (CCNews v2)", "cutoff_type": "text (newest dated component)", "fineweb_edu": "no",
            "c4": "not stated", "wikipedia": "yes", "data_sources": "arXiv 2205.01068 Table 1, 2.2-2.3"},
    "bloom": {"data_cutoff": "2021-02 (OSCAR 21.09)", "cutoff_type": "text (newest dated component)", "fineweb_edu": "no",
              "c4": "not stated", "wikipedia": "not stated", "data_sources": "arXiv 2211.05100 3.1, Table 3"},
    "datadecide": {"data_cutoff": "per corpus", "cutoff_type": "text", "fineweb_edu": "per corpus", "c4": "per corpus",
                   "wikipedia": "per corpus", "data_sources": "DataDecide card; arXiv 2504.11393 2, Table 2; Dolma card"},
    # batch 4 (11-25): research_v3_families.md 2.3
    "gemma3": {"data_cutoff": "2024-08 (270M card); 1B card: not stated", "cutoff_type": "stated (270M card)",
               "fineweb_edu": "not stated", "c4": "not stated", "wikipedia": "not stated",
               "data_sources": "arXiv 2503.19786 2; google/gemma-3-270m and google/gemma-3-1b-pt cards"},
    # batch 5 (11-25): sealed families of at most 2B, one base checkpoint each (research_sealed_v3.md)
    "ernie45": {"data_cutoff": "not stated (repo created 2025-06-28)", "cutoff_type": "upper bound", "fineweb_edu": "not stated",
                "c4": "not stated", "wikipedia": "not stated", "data_sources": "ERNIE 4.5 Technical Report Table 2, 3.1; model card"},
    "sarashina22": {"data_cutoff": "not stated (repo created 2025-03-03)", "cutoff_type": "upper bound", "fineweb_edu": "not stated",
                    "c4": "not stated", "wikipedia": "not stated", "data_sources": "sbintuitions/sarashina2.2-1b card"},
    "tri": {"data_cutoff": "not stated (repo created 2025-04-07)", "cutoff_type": "upper bound", "fineweb_edu": "not stated",
            "c4": "not stated", "wikipedia": "not stated", "data_sources": "trillionlabs/Tri-1.9B-Base card; arXiv 2504.15431 3.1"},
    "hunyuan": {"data_cutoff": "not stated (repo created 2025-07-28)", "cutoff_type": "upper bound", "fineweb_edu": "not stated",
                "c4": "not stated", "wikipedia": "not stated", "data_sources": "tencent/Hunyuan-0.5B-Pretrain card"},
    "tucano": {"data_cutoff": "not stated (repo created 2024-09-23)", "cutoff_type": "upper bound", "fineweb_edu": "no",
               "c4": "not stated", "wikipedia": "not stated", "data_sources": "arXiv 2411.07854 (GigaVerbo); TucanoBR/Tucano-1b1 card",
               "shares": "the Portuguese part of ROOTS, BLOOM's corpus (< 0.1% of GigaVerbo; #42, 27 Nov)"},
    "llammlein": {"data_cutoff": "not stated (repo created 2025-07-04)", "cutoff_type": "upper bound", "fineweb_edu": "no",
                  "c4": "no", "wikipedia": "not stated", "data_sources": "LSX-UniWue/LLaMmlein_1B card (RedPajama V2, German)"},
    "gpt3fi": {"data_cutoff": "not stated (repo created 2023-02-15)", "cutoff_type": "upper bound", "fineweb_edu": "no",
               "c4": "no (mC4-Fi)", "wikipedia": "yes (Finnish)", "data_sources": "TurkuNLP/gpt3-finnish-large card"},
    "opencalm": {"data_cutoff": "not stated (repo created 2023-05-15)", "cutoff_type": "upper bound", "fineweb_edu": "no",
                 "c4": "no", "wikipedia": "yes (Japanese)", "data_sources": "cyberagent/open-calm-1b card"},
    # batch 6 (11-25): research_round2_v3.md part B
    "llmjp": {"data_cutoff": "not stated (repos created 2025-01-27)", "cutoff_type": "upper bound", "fineweb_edu": "no",
              "c4": "yes (in Dolma)", "wikipedia": "yes", "data_sources": "llm-jp-3 cards; llm-jp/scripts f09c81a3 (corpus v3)"},
    # batch 7 (11-25): research_round2_v3.md part A
    "rakuten2": {"data_cutoff": "not stated (repo created 2025-02-05)", "cutoff_type": "upper bound", "fineweb_edu": "not stated",
                 "c4": "not stated", "wikipedia": "not stated", "data_sources": "Rakuten/RakutenAI-2.0-mini card"},
    "danube3": {"data_cutoff": "not stated (repo created 2024-07-04)", "cutoff_type": "upper bound", "fineweb_edu": "not stated",
                "c4": "not stated", "wikipedia": "yes (named as a category)", "data_sources": "arXiv 2407.09276 4; model card"},
    "croissant": {"data_cutoff": "not stated (repo created 2024-01-09)", "cutoff_type": "upper bound", "fineweb_edu": "no",
                  "c4": "not stated", "wikipedia": "not stated", "data_sources": "arXiv 2402.00786 (SlimPajama, StarCoderData, French corpus)"},
    # batch 8 (11-25): research_round3_v3.md
    "kl3m": {"data_cutoff": "2024-02 (trained Jan-Feb 2024)", "cutoff_type": "upper bound (training date)", "fineweb_edu": "no",
             "c4": "no", "wikipedia": "not stated", "data_sources": "alea-institute/kl3m-003-1.7b card (US public-domain legal and government text)"},
    "timecapsule": {"data_cutoff": "1875 (London texts 1800-1875)", "cutoff_type": "text", "fineweb_edu": "no", "c4": "no",
                    "wikipedia": "no", "data_sources": "card; GitHub data manifests (Internet Archive ids)"},
    "lfm25": {"data_cutoff": "mid-2024 (card)", "cutoff_type": "stated (card)", "fineweb_edu": "not stated", "c4": "not stated",
              "wikipedia": "not stated", "data_sources": "LiquidAI/LFM2.5-350M-Base card; LFM2 report (75% English, 20% multilingual, 5% code)"},
    "violet": {"data_cutoff": "1899 (period texts 1800-1899)", "cutoff_type": "text", "fineweb_edu": "no", "c4": "no",
               "wikipedia": "not stated", "data_sources": "zakarth/violet-1b4 card"},
    # batch 9b (eighteenth pass): research_round4_v3.md
    "internlm25": {"data_cutoff": "not stated (weights uploaded 2024-07-31)", "cutoff_type": "upper bound", "fineweb_edu": "not stated",
                   "c4": "not stated", "wikipedia": "not stated",
                   "data_sources": "internlm/internlm2_5-1_8b card; InternLM2 report arXiv 2403.17297 3.1-3.3 (Common Crawl web pages, books, techlit, code; English and Chinese)"},
    "minicpm5": {"data_cutoff": "not stated (2026 release, weights uploaded 2026-05-23)", "cutoff_type": "none stated: heldout_wiki26 masked",
                 "fineweb_edu": "no (Ultra-FineWeb is filtered from FineWeb, FineWeb-Edu's parent)", "c4": "not stated", "wikipedia": "not stated",
                 "data_sources": "openbmb/MiniCPM5-1B-Base card; Ultra-FineWeb, Ultra-FineWeb-L3, UltraData-Math dataset cards"},
    "kanana15": {"data_cutoff": "not stated (weights uploaded 2025-04-15)", "cutoff_type": "upper bound", "fineweb_edu": "no",
                 "c4": "not stated", "wikipedia": "yes (report 2.2)",
                 "data_sources": "Kanana report arXiv 2502.18934 2.2-2.3, A.3-A.4; Kanana 1.5 blog tech.kakao.com/posts/707"},
    "stablelm2": {"data_cutoff": "not stated (weights uploaded 2024-01-18)", "cutoff_type": "upper bound", "fineweb_edu": "no",
                  "c4": "yes (171.8B tokens, 8.6%; report Table 1)", "wikipedia": "yes (RedPajama Wiki, 3.6%)",
                  "data_sources": "arXiv 2402.17834 2.2, Table 1, App. E; stabilityai/stablelm-2-1_6b card"},
    "granite33": {"data_cutoff": "not stated (repos created 2025-04-09)", "cutoff_type": "upper bound",
                  "fineweb_edu": "not stated (3.0 report: FineWeb)", "c4": "not stated", "wikipedia": "yes (3.0 report)",
                  "data_sources": "granite-3.3-{2b,8b}-base cards; Granite 3.0 report 3, 4.2, App. B.1",
                  "shares": "FineWeb, DCLM-Baseline, StarCoderdata, peS2o, OpenWebMath, Algebraic-Stack and Pile parts (Granite 3.0 report, App. B.1; #42, 27 Nov)",
                  "synthetic_text": "'open source models like Mistral and Gemma' (granite-3.3 README; no version or stage, a covariate), Cosmopedia (Mixtral-8x7B), StarCoder2-15B, the maker's own (results/synthetic_text_42.json)"},
}


def entry(family, repo, rev, params, stage, stage_frac=None, seed=None, compress_only=False, distilled=False, **extra):
    """distilled ( batch 4): pretrained with knowledge distillation from a larger model (Gemma 3; Llama-3.2 1B / 3B).
    params: the size in the model's name, also kept as params_nominal for every look-up keyed by it (eta0, B_PRE,
    SMOLLM2_BATCH, program sets, splits, scheduling); `params` becomes the measured count."""
    return {"id": f"{repo.split('/')[1]}@{rev}", "family": family, "repo": repo, "revision": rev, "params": params,
            "params_nominal": params, "stage": stage, "stage_frac": stage_frac, "seed": seed, "compress_only": compress_only,
            "distilled": distilled, **FAMILY_DATA[family], **extra}


# v3 batch 2: new families of at most 2B and the second sealed family; revisions and final steps from
# research_v3_families.md sections 0.2 and 0.5. stage_frac = step / the run's final step.
SMOLLM2_STAGES = (("135M", 1.35e8, ("step-240000", "step-1200000", "step-1920000"), 2000000),
                  ("360M", 3.62e8, ("step-320000", "step-1600000", "step-2560000"), 2600000),
                  ("1.7B", 1.71e9, ("step-625000", "step-3125000", "step-5125000"), 5240000))
TINYLLAMA = (("TinyLlama-1.1B-step-50K-105b", 50000), ("TinyLlama-1.1B-intermediate-step-480k-1T", 480000),
             ("TinyLlama-1.1B-intermediate-step-955k-token-2T", 955000), ("TinyLlama-1.1B-intermediate-step-1431k-3T", 1431000))
TINYLLAMA_ISSUES = {  # research_v3_families.md 2.4: issue (min LR = max LR until ~503B tokens), (~35% of the
    # data not loaded until the ~1.5T-token resume), / README (bos_id, fixed between the 2T and 2.5T checkpoints)
    50000: ["constant_lr_issue27", "dataloader_issue67", "bos_id_issue83"], 480000: ["dataloader_issue67", "bos_id_issue83"],
    955000: ["bos_id_issue83"], 1431000: []}
OLMO1 = (("step40000-tokens167B", 40000), ("step117850-tokens494B", 117850), ("step370000-tokens1551B", 370000), ("main", 738020))


BLOOM = (("560m", 5.6e8, 524288), ("1b1", 1.1e9, 524288), ("1b7", 1.7e9, 1048576))  # tokens per step (BLOOM Table 3)


def batch3():
    """v3 batch 3a: OPT 125M / 350M / 1.3B (the released models; a positive control for recall) and BLOOM
    560M / 1.1B / 1.7B at the intermediate tags global_step100000 / 300000 and the release. stage_frac = tokens seen /
    the 341B tokens of the BLOOM runs."""
    out = [entry("opt", f"facebook/opt-{s}", "main", n, "final") for s, n in (("125m", 1.25e8), ("350m", 3.5e8), ("1.3b", 1.3e9))]
    for s, n, bt in BLOOM:
        for st in (100000, 300000):
            out.append(entry("bloom", f"bigscience/bloom-{s}-intermediate", f"global_step{st}", n, f"step{st}", st * bt / 341e9,
                             convert="add_tokenizer", tokenizer_from=f"bigscience/bloom-{s}"))  # no tokenizer files there
        out.append(entry("bloom", f"bigscience/bloom-{s}", "main", n, "final"))
    return out


DD_CORPORA = {  # research_v3_families.md 3.2; corpora chosen by the review ( cross-check item 1)
    "dolma1_7": {"data_cutoff": "2023-10", "c4": "yes (50% sample)", "fineweb_edu": "no", "wikipedia": "yes (200%)"},
    "fineweb-edu": {"data_cutoff": "not stated", "c4": "no", "fineweb_edu": "yes", "wikipedia": "not stated"},
    "c4": {"data_cutoff": "2019-04", "c4": "yes", "fineweb_edu": "no", "wikipedia": "not as a source (part of C4)"}}
DD_SIZES = (("150M", 1.5e8, 38157), ("530M", 5.3e8, 57776), ("1B", 1.0e9, 69369))  # final steps (branch names)


def batch3b():
    """v3 batch 3b: DataDecide as a data-recipe axis, converted to the Llama layout (wm.convert_hf_olmo,
    accepted per checkpoint by the logit check against ai2-olmo). 3 corpora x {150M, 530M (default seed), 1B (three
    full-length seeds: the only size with them)} at the final step, and dolma1_7-1B at 25 / 50 / 75% (default seed)."""
    out = []
    for corpus, data in DD_CORPORA.items():
        for size, n, last in DD_SIZES:
            for seed in (("default", "large-aux-2", "large-aux-3") if size == "1B" else ("default",)):
                out.append(entry("datadecide", f"allenai/DataDecide-{corpus}-{size}", f"step{last}-seed-{seed}", n, "final", 1.0,
                                 seed, convert="hf_olmo", corpus=corpus, tok_group="datadecide", **data))
    for st in (17500, 35000, 52500):
        out.append(entry("datadecide", "allenai/DataDecide-dolma1_7-1B", f"step{st}-seed-default", 1.0e9, f"step{st}", st / 69369,
                         "default", convert="hf_olmo", corpus="dolma1_7", tok_group="datadecide", **DD_CORPORA["dolma1_7"]))
    return out


# batch 4: Gemma 3 base; licence accepted by the owner 11-23, access with the cluster's token checked 11-25 (job
# 1625505); revisions pinned to these commits (sha; research_v3_families.md 2.3 read the same). 262,144-entry vocabulary.
GEMMA3 = (("gemma-3-270m", 2.68e8, "9b0cfec892e2bc2afd938c98eabe4e4a7b1e0ca1"),
          ("gemma-3-1b-pt", 1.0e9, "fcf18a2a879aab110ca39f8bffbccd5d49d8eb29"))


def batch4():
    """All Gemma 3 models are pretrained with knowledge distillation (2503.19786 2), no other visible family is. No
    published LR or batch: option A, C at factor 1. Weights stay on the cluster (Gemma terms); only labels go to HF."""
    return [entry("gemma3", f"google/{r}", "main", n, "final", distilled=True, sha=sha) for r, n, sha in GEMMA3]


# batch 5: at least 8 more sealed families for test_C, scored in stage 1; one family per lab, no tokenizer, data
# lineage or weights shared with a visible or sealed family, few published compression results (survey 11-25,
# research_sealed_v3.md). Revisions pinned (sha). The whole family is sealed: no sibling may join as a visible family.
SEALED42 = (  # family, repo, sha, params, languages, licence note
    ("ernie45", "baidu/ERNIE-4.5-0.3B-Base-PT", "2d64320bf1b5b97f19a7eccf221fedb57e7ec02a", 3.61e8, "not stated", "Apache-2.0"),
    ("sarashina22", "sbintuitions/sarashina2.2-1b", "3bb836ad7475ba192926be66651e4730825df7da", 1.41e9, "ja, en, code", "MIT"),
    ("tri", "trillionlabs/Tri-1.9B-Base", "08598ff6e3f2a00bd7fc7cd48eb3aa3d68424e4f", 1.81e9, "en, ko, ja, zh", "Apache-2.0"),
    ("tucano", "TucanoBR/Tucano-1b1", "bf7e4ea287fa2792fd7bc4a35f1b8ac5165bc257", 1.10e9, "pt", "Apache-2.0"),
    ("llammlein", "LSX-UniWue/LLaMmlein_1B", "81f05cb2240f9ed31944237207d55c68f960768f", 1.10e9, "de", "research-only RAIL-M"),
    ("gpt3fi", "TurkuNLP/gpt3-finnish-large", "b9a3dd97387fc70d07010d469888a918842d3449", 8.81e8, "fi", "Apache-2.0"),
    ("opencalm", "cyberagent/open-calm-1b", "81340b8150835767036baa4db7ec4b97d92ff2d7", 1.4e9, "ja", "CC BY-SA 4.0"),
)


# Tri-1.9B: config rope_theta 10,000 at every commit, the card 100,000; the root's NLL on 32 val_fwe rows is 4.941 as
# shipped and 2.724 with 100,000, so it is labelled from a copy with the card's theta
# (wm.convert_config; weights untouched), loaded once that copy's check passes
CONFIG_FIX = {"Tri-1.9B-Base@main": {"rope_theta": 100000.0}}


# two test_C strata fixed by the model card before any label; every claim rests on `en`, `xl` is a
# language-shift test without a claim. Hunyuan-0.5B left (its licence excludes the EU, UK and South Korea, and its
# instruct sibling's GPTQ / AWQ numbers are published).
STRATUM = {"ernie45": ("en", "card metadata: language en, zh"), "sarashina22": ("en", "card: Japanese, English and code"),
           "tri": ("en", "card: English, Korean, Japanese, Chinese"), "tucano": ("xl", "card: Portuguese only"),
           "llammlein": ("xl", "card: German only"), "gpt3fi": ("xl", "card: Finnish only"), "opencalm": ("xl", "card: Japanese only")}


def batch5():
    out = [entry(f, repo, "main", n, "final", sha=sha, languages=lang, licence=lic, test_c_stratum=STRATUM[f][0],
                 stratum_source=STRATUM[f][1]) for f, repo, sha, n, lang, lic in SEALED42]
    for e in out:
        if e["id"] in CONFIG_FIX:
            e.update(convert="config", config_override=CONFIG_FIX[e["id"]])
    return out


# batch 6 (review 11-25): LLM-jp-3, the extra visible family (four sizes of one recipe, base checkpoints); own
# lineage; its English data are Dolma (shared with OLMo-1 and DataDecide dolma1_7), recorded in `shares`. LR and batch are
# not on the cards: option A, C factor 1 (llm-jp/scripts f09c81a3 give 3e-4 and 2,097,152 tokens per step for the 150M /
# 980M / 1.8B recipes, not cited by the cards; for the review)
LLMJP3 = (("llm-jp-3-150m", 1.52e8, "b112feef602fff752e4dac4c30af6a2c2fa41c7a"),
          ("llm-jp-3-440m", 4.47e8, "0bfbf24efdcc5e4c57327e9c52e8cd832637adc2"),
          ("llm-jp-3-980m", 9.9e8, "37f7893701e0e872c1c65c28cde2f55e6dcfe28c"),
          ("llm-jp-3-1.8b", 1.87e9, "60acda32e07c72b82ce5a73d60b21b3d65e0c810"))


def batch6():
    return [entry("llmjp", f"llm-jp/{r}", "main", n, "final", sha=sha, shares="English data: Dolma (OLMo-1, DataDecide dolma1_7)")
            for r, n, sha in LLMJP3]


# batch 7 (review 11-25): further sealed `en` families (round 2 of the survey); Hunyuan left. RakutenAI-2.0-mini's
# tokenizer.model is converted wrongly by transformers 5.17; RakutenAI-7B's tokenizer.json (the same 48,000 pieces) matches
# sentencepiece, so its parent dir takes that tokenizer (wm.add_tokenizer, as the BLOOM intermediates)
SEALED42B = (  # family, repo, sha, params, languages, licence, stratum source, extra
    ("rakuten2", "Rakuten/RakutenAI-2.0-mini", "3740b0473010eb05d59143858408358bead777ba", 1.53e9, "ja, en", "Apache-2.0",
     "card: Japanese, English", {"convert": "add_tokenizer", "tokenizer_from": "Rakuten/RakutenAI-7B"}),
    ("danube3", "h2oai/h2o-danube3-500m-base", "0ac6d9d2999a15761bf1cb03d480a1f8e2c845a6", 5.14e8, "en", "Apache-2.0",
     "card: English", {}),
    ("croissant", "croissantllm/CroissantLLMBase", "47baabdf7ed66de1d33e159e62a5aa947c7e2553", 1.35e9, "fr, en", "MIT",
     "card: French, English", {"shares": "SlimPajama and StarCoderData (TinyLlama)"}),
)


def batch7():
    return [entry(f, repo, "main", n, "final", sha=sha, languages=lang, licence=lic, test_c_stratum="en", stratum_source=src, **x)
            for f, repo, sha, n, lang, lic, src, x in SEALED42B]


# batch 8 (review 11-25: at least 10 `en` families; survey round 3): every one with a caveat for the review, recorded
# in `caveat`. MzansiLM-125M is not taken (transformers 5.17 rejects its config); Minerva-1B waits for its gate
SEALED42C = (  # family, repo, sha, params, languages, licence, stratum source, extra
    ("kl3m", "alea-institute/kl3m-003-1.7b", "fdd9a4c6d2205a9fc9b88fd266b07ee1cd589d0f", 1.75e9, "en (primarily)", "CC BY 4.0",
     "card: Primarily English", {"caveat": "card: hybrid next-token and SFT co-training; legal text; its tokenizer needs 1.3-1.6x more tokens for English"}),
    ("timecapsule", "haykgrigorian/TimeCapsuleLLM-London-1800-1875-v2-1.2B", "04c6e27a412f01c12f981b14125760f06f57511b", 1.15e9,
     "en (1800-1875)", "MIT", "card: language en", {"caveat": "one developer; 19th-century London texts only"}),
    ("lfm25", "LiquidAI/LFM2.5-350M-Base", "9960764e30892e01f29a6dc23df2533fcd8bd5ae", 3.54e8, "en 75%, multilingual 20%, code 5%",
     "LFM Open License v1.0 (commercial use above US$10M revenue not licensed)", "card / LFM2 report: 75% English",
     {"distilled": True, "caveat": "10 of 16 blocks are short-convolution blocks (depthwise Conv1d, not compressed: only nn.Linear is)"}),
    ("violet", "zakarth/violet-1b4", "321019b67feea36a400a8f56d11fdb7f0ffd5345", 1.41e9, "en (1800-1899)", "CC0-1.0", "card: period English texts",
     {"shares": "Project Gutenberg (Dolma, the Pile)", "caveat": "one developer; period texts overlap TimeCapsuleLLM's; chat-format share unknown"}),
)


DOM = {"kl3m", "timecapsule", "violet"}  # English, but legal or 19th-century text: `dom`, no claim


def batch8():
    return [entry(f, repo, "main", n, "final", sha=sha, languages=lang, licence=lic, test_c_stratum="dom" if f in DOM else "en",
                  stratum_source=src, **x) for f, repo, sha, n, lang, lic, src, x in SEALED42C]


SEALED42D = (  # batch 9b (eighteenth pass, research_round4_v3.md): family, repo, sha, params, languages, licence, stratum source, extra
    ("internlm25", "internlm/internlm2_5-1_8b", "d5dd991c55b98edda3eda58fedd14eb34244c752", 1.89e9, "en, zh, code",
     "code Apache-2.0; weights fully open for academic research, free commercial licence on application (card)",
     "InternLM2 report linked from the card, 3.3: English, Chinese and code",
     {"convert": "internlm2", "caveat": "remote code; converted to the Llama layout (wm.convert_internlm2) and accepted by wm.logit_check "
                                        "against the remote-code original; the card: large amounts of synthetic data from the lab's own InternLM models"}),
    ("minicpm5", "openbmb/MiniCPM5-1B-Base", "777abd79fbb0d0d60c7c7b6d69d3f2c904b2f987", 1.08e9, "en, zh", "Apache-2.0", "card: language en, zh",
     {"shares": "FineWeb (Ultra-FineWeb; FineWeb-Edu of SmolLM2 and DataDecide is filtered from it); synthetic text written by Qwen3 / "
                "Qwen2.5 (Ultra-FineWeb-L3, UltraData-Math L3); FineMath as seed data",
      "masked_sets": ["heldout_wiki26"],
      "caveat": "2026 release without a stated data cutoff; part of its pretraining text was written by models of the visible Qwen lineage"}),
    ("kanana15", "kakaocorp/kanana-1.5-2.1b-base", "83fdd4426138b2becb3b33197126de2e4f5dfcd3", 2.09e9, "en, ko", "Apache-2.0", "card: language en, ko",
     {"distilled": True, "shares": "tokenizer = Llama-3's (sealed; holds OLMo-2's cl100k merges); code from StarCoder / The Stack v2",
      "convert": "config", "config_override": {"model_type": "mistral", "architectures": ["MistralForCausalLM"], "sliding_window": None},
      "caveat": "pruned and KL-distilled from Kakao's own 8B (Kanana report 2.3); transformers 5.17 rejects its llama config, loaded as "
                "the identical mistral block (wm.logit_check); config.model_type then reads mistral"}),
    ("stablelm2", "stabilityai/stablelm-2-1_6b", "f499ead74c53749bd93cebc6ce8bc0d7bdf1eaef", 1.64e9, "en, de, es, fr, it, nl, pt",
     "Stability AI Community License (research and non-commercial use; commercial use below US$1M revenue)",
     "card: Language(s): English; YAML en, de, es, fr, it, nl, pt",
     {"shares": "C4, Pile parts (OpenWebText2, StackExchange, FreeLaw, PG-19, ...), RedPajama Wiki, StarCoder, OpenWebMath, S2ORC, "
                "BookCorpusOpen; BPE merges = cl100k's (OLMo-2)",
      "convert": "config", "config_override": {"torch_dtype": "bfloat16"},
      "caveat": "about 1% instruction data (Restruct-v1: FLAN and others) in pretraining; weights are bf16 although config.json says "
                "float16; published compression numbers: MobileQuant W8A8 / W4A8, FCM 2x depth pruning (possibly known, #35)"}),
)


def batch9():
    return [entry(f, repo, "main", n, "final", sha=sha, languages=lang, licence=lic, test_c_stratum="en", stratum_source=src, **x)
            for f, repo, sha, n, lang, lic, src, x in SEALED42D]


def batch2():
    out = []
    for size, n, revs, last in SMOLLM2_STAGES:
        for r in revs:
            st = int(r.split("-")[1])
            out.append(entry("smollm2", f"HuggingFaceTB/SmolLM2-{size}-intermediate-checkpoints", r, n, f"step{st}", st / last))
    out.append(entry("smollm2", "HuggingFaceTB/SmolLM2-1.7B", "main", 1.71e9, "final"))
    for repo, st in TINYLLAMA:  # cross-check item 5: the documented training bugs, for a sensitivity check
        out.append(entry("tinyllama", f"TinyLlama/{repo}", "main", 1.1e9, f"step{st}", st / 1430512,
                         training_issues=TINYLLAMA_ISSUES[st]))
    for r, st in OLMO1:
        out.append(entry("olmo1", "allenai/OLMo-1B-hf", r, 1.18e9, "final" if r == "main" else f"step{st}", st / 739328))
    for repo, n in (("Pleias-350m-Preview", 3.53e8), ("Pleias-1.2b-Preview", 1.2e9)):
        out.append(entry("pleias", f"PleIAs/{repo}", "main", n, "final", tok_group=repo))  # the two tokenizers differ
    for repo, n in (("Qwen2.5-0.5B", 4.94e8), ("Qwen2.5-1.5B", 1.54e9)):
        out.append(entry("qwen25", f"Qwen/{repo}", "main", n, "final"))
    for repo, n in (("granite-3.3-2b-base", 2.53e9), ("granite-3.3-8b-base", 8.17e9)):  # sealed (test_C), phase 2
        out.append(entry("granite33", f"ibm-granite/{repo}", "main", n, "final"))
    return out


def build():
    out = []
    for size, n in (("70m", 7.0e7), ("160m", 1.62e8), ("410m", 4.05e8)):
        for seed in range(1, 10):
            for s in PYTHIA_STEPS + PYTHIA_STEPS_LATE + PYTHIA_STEPS_V3:
                out.append(entry("pythia", f"EleutherAI/pythia-{size}-seed{seed}", f"step{s}", n, f"step{s}", s / 143000, seed))
    for size, n in (("1.4b", 1.41e9), ("1.4b-deduped", 1.41e9), ("2.8b", 2.78e9)):
        for s in PYTHIA_STEPS:
            out.append(entry("pythia", f"EleutherAI/pythia-{size}", f"step{s}", n, f"step{s}", s / 143000, 0))
    b = branches("allenai/OLMo-2-0425-1B")
    s1 = step(last(b, "stage1"))
    for f in (0.05, 0.25):
        r = nearest(b, "stage1", f * s1)
        out.append(entry("olmo2", "allenai/OLMo-2-0425-1B", r, 1.48e9, "stage1", step(r) / s1))
    out.append(entry("olmo2", "allenai/OLMo-2-0425-1B", last(b, "stage1"), 1.48e9, "stage1", 1.0))
    out.append(entry("olmo2", "allenai/OLMo-2-0425-1B", "main", 1.48e9, "final"))
    b = branches("allenai/Olmo-3-1025-7B")
    s1 = step(last(b, "stage1"))
    r = nearest(b, "stage1", 0.25 * s1)
    out.append(entry("olmo3", "allenai/Olmo-3-1025-7B", r, 7.3e9, "stage1", step(r) / s1))
    out.append(entry("olmo3", "allenai/Olmo-3-1025-7B", last(b, "stage1"), 7.3e9, "stage1", 1.0))
    out.append(entry("olmo3", "allenai/Olmo-3-1025-7B", last(b, "stage2"), 7.3e9, "stage2"))
    out.append(entry("olmo3", "allenai/Olmo-3-1025-7B", last(b, "stage3"), 7.3e9, "stage3"))
    b = branches("allenai/Olmo-3-1125-32B")
    out.append(entry("olmo3", "allenai/Olmo-3-1125-32B", last(b, "stage1"), 32.2e9, "stage1", 1.0))
    out.append(entry("olmo3", "allenai/Olmo-3-1125-32B", "main", 32.2e9, "final"))
    for repo, n in (("HuggingFaceTB/SmolLM2-135M", 1.35e8), ("HuggingFaceTB/SmolLM2-360M", 3.62e8)):
        out.append(entry("smollm2", repo, "main", n, "final"))
    for size, n in (("0.6B", 6.0e8), ("1.7B", 1.7e9), ("4B", 4.02e9), ("8B", 8.19e9), ("14B", 14.8e9)):
        out.append(entry("qwen3", f"Qwen/Qwen3-{size}-Base", "main", n, "final"))
    for repo, n, co in (("meta-llama/Llama-3.2-1B", 1.24e9, False), ("meta-llama/Llama-3.2-3B", 3.21e9, False),
                        ("meta-llama/Llama-3.1-8B", 8.03e9, False), ("meta-llama/Llama-3.1-70B", 70.6e9, True)):
        # Llama 3.2 1B / 3B: logits of Llama 3.1 8B / 70B as token-level targets in pretraining (Llama 3.2 model card)
        out.append(entry("llama3", repo, "main", n, "final", compress_only=co, distilled="3.2" in repo))
    out += batch2() + batch3() + batch3b() + batch4() + batch5() + batch6() + batch7() + batch8() + batch9()
    ids = [e["id"] for e in out]
    assert len(ids) == len(set(ids)), "duplicate parent ids"
    return out


if __name__ == "__main__":
    reg = build()
    with open(sys.argv[1], "w") as f:
        json.dump(reg, f, indent=1)
    fam = {}
    for e in reg:
        fam[e["family"]] = fam.get(e["family"], 0) + 1
    print(json.dumps({"parents": len(reg), "by_family": fam}))
