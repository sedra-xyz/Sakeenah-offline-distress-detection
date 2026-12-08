"""Build the Phase 2 datasets from the raw sources.

Outputs (data/processed/):
  kaggle_phrases.csv   unique Kaggle sentences with 25-category prompt, 7-group label and split
  kaggle_asr_test.csv  real Whisper transcripts of the test-split recordings (RQ5)
  massive.csv          MASSIVE en-US + ar-SA utterances mapped to question / normal
  task1_{train,val,test}.csv   Task 1 pool (5 labels, both languages)
  task2_{train,val,test}.csv   Task 2 pool (7 symptom groups)
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from preprocess import preprocess

ROOT = Path(__file__).resolve().parents[1]
RAW, HB, OUT = ROOT / "data/raw", ROOT / "data/handbuilt", ROOT / "data/processed"
SEED = 42

GROUPS = {
    "Breathing difficulty": ["Hard to breath", "Cough"],
    "Chest or heart pain": ["Heart hurts"],
    "Dizziness or weakness": ["Feeling dizzy", "Body feels weak", "Feeling cold"],
    "Headache": ["Head ache"],
    "Stomach pain": ["Stomach ache", "Internal pain"],
    "Pain or injury": ["Foot ache", "Knee pain", "Joint pain", "Back pain", "Neck pain", "Shoulder pain",
                       "Muscle pain", "Injury from sports", "Open wound", "Infected wound"],
    "Other": ["Skin issue", "Acne", "Hair falling out", "Blurry vision", "Ear ache", "Emotional pain"],
}
PROMPT2GROUP = {p: g for g, ps in GROUPS.items() for p in ps}

# MASSIVE intents that ask for information -> "question"; everything else -> "normal".
QUESTION_INTENTS = {
    "alarm_query", "calendar_query", "cooking_query", "datetime_convert", "datetime_query", "email_query",
    "email_querycontact", "lists_query", "music_query", "news_query", "qa_currency", "qa_definition",
    "qa_factoid", "qa_maths", "qa_stock", "recommendation_events", "recommendation_locations",
    "recommendation_movies", "social_query", "takeaway_query", "transport_query", "transport_traffic",
    "weather_query",
}
# Utterances mentioning health or help are dropped from MASSIVE so they cannot contradict the distress class.
HEALTH_RE = re.compile(r"\b(sick|pain|hurt|ill|doctor|hospital|help|emergency|ambulance|dizzy|breath|medicine|"
                       r"headache|fever|ache|injur)\w*", re.I)
HEALTH_AR = re.compile(r"(مريض|الم|وجع|دكتور|طبيب|مستشفى|اسعاف|مساعده|ساعد|دوخه|دوا)")
MASSIVE_PER_LABEL = {"train": 500, "dev": 90, "test": 90}   # per label per language, before parallel alignment


def norm_key(s):
    return re.sub(r"[^a-z ]", "", str(s).lower()).split()


def build_kaggle():
    fp = pd.read_csv(RAW / "kaggle_filename_prompt.csv")
    rec = pd.concat([pd.read_csv(RAW / f"kaggle_whisper_{s}.csv") for s in ["train", "validate", "test"]])
    rec = rec.merge(fp, on="file_name", how="left")
    rec["key"] = rec.phrase.map(lambda s: " ".join(norm_key(s)))
    # one prompt per sentence (majority if a sentence was recorded under two prompts)
    ph = (rec.groupby("key").agg(phrase=("phrase", "first"), prompt=("prompt", lambda x: x.mode()[0]),
                                 n_recordings=("file_name", "size")).reset_index())
    ph["phrase"] = ph.phrase.str.strip().str.replace(r"\s+", " ", regex=True)
    ph["group"] = ph.prompt.map(PROMPT2GROUP)
    # split by sentence text (Phase 1, 7.1), stratified by symptom group: 70 / 15 / 15
    tr, rest = train_test_split(ph, test_size=0.30, stratify=ph.group, random_state=SEED)
    va, te = train_test_split(rest, test_size=0.50, stratify=rest.group, random_state=SEED)
    ph["split"] = "train"
    ph.loc[va.index, "split"] = "val"
    ph.loc[te.index, "split"] = "test"
    ph.sort_values(["split", "group", "phrase"]).to_csv(OUT / "kaggle_phrases.csv", index=False)

    asr = rec.merge(ph[["key", "split", "group"]], on="key")
    asr = asr[asr.split == "test"][["file_name", "phrase", "Transcription", "prompt", "group",
                                    "word_error_rate"]].rename(columns={"Transcription": "asr_text"})
    asr["asr_text"] = asr.asr_text.str.strip()
    asr.to_csv(OUT / "kaggle_asr_test.csv", index=False)
    return ph


def build_massive():
    rows = []
    for loc in ["en-US", "ar-SA"]:
        for line in open(RAW / f"{loc}.jsonl", encoding="utf-8"):
            x = json.loads(line)
            rows.append(dict(id=x["id"], locale=loc, partition=x["partition"], intent=x["intent"], text=x["utt"]))
    m = pd.DataFrame(rows)
    m["label"] = np.where(m.intent.isin(QUESTION_INTENTS), "question", "normal")
    bad = m[(m.locale == "en-US") & m.text.str.contains(HEALTH_RE)].id
    bad = set(bad) | set(m[(m.locale == "ar-SA") & m.text.map(preprocess).str.contains(HEALTH_AR)].id)
    m = m[~m.id.isin(bad)]
    # keep ids present in both languages so en/ar test sets are parallel
    both = m.groupby("id").locale.nunique()
    m = m[m.id.isin(both[both == 2].index)]
    rng = np.random.RandomState(SEED)
    keep = []
    en = m[m.locale == "en-US"]
    for part, n in MASSIVE_PER_LABEL.items():
        for lab in ["question", "normal"]:
            ids = en[(en.partition == part) & (en.label == lab)].id.values
            keep += list(rng.choice(ids, size=min(n, len(ids)), replace=False))
    m = m[m.id.isin(set(keep))].copy()
    m["split"] = m.partition.map({"train": "train", "dev": "val", "test": "test"})
    m["lang"] = m.locale.map({"en-US": "en", "ar-SA": "ar"})
    m.to_csv(OUT / "massive.csv", index=False)
    return m


def build_pools(ph, m):
    yn = pd.read_csv(HB / "yesno_set.csv")
    ard = pd.read_csv(HB / "arabic_distress_train.csv")
    parts = [
        pd.DataFrame(dict(text=ph.phrase, label="distress", group=ph.group, lang="en", split=ph.split,
                          source="kaggle")),
        pd.DataFrame(dict(text=m.text, label=m.label, group=None, lang=m.lang, split=m.split, source="massive",
                          massive_id=m.id)),
    ]
    # hand-built training sets: 80/20 train/val, stratified
    for df, lab_col, src in [(yn, "label", "yesno"), (ard, None, "ar_distress")]:
        df = df.copy()
        df["label"] = df[lab_col] if lab_col else "distress"
        strat = df.label + df.lang if lab_col else df.group
        tr, va = train_test_split(df, test_size=0.2, stratify=strat, random_state=SEED)
        df["split"] = "train"
        df.loc[va.index, "split"] = "val"
        parts.append(pd.DataFrame(dict(text=df.text, label=df.label, group=df.get("group"), lang=df.lang,
                                       split=df.split, source=src)))
    pool = pd.concat(parts, ignore_index=True)
    pool["clean"] = pool.text.map(preprocess)
    pool = pool.drop_duplicates(subset=["clean", "label"])
    # The hand-built test sets are never used for training (Phase 1, 7.1): drop any training or
    # validation row whose normalised text also appears in one of them.
    test_texts = set()
    for f in ["sakeenah_test.csv", "arabic_symptom_test.csv"]:
        test_texts |= set(pd.read_csv(HB / f).text.map(preprocess))
    leak = pool.split.isin(["train", "val"]) & pool.clean.isin(test_texts)
    print("rows removed because they appear in a hand-built test set:", int(leak.sum()))
    pool = pool[~leak]
    for s in ["train", "val", "test"]:
        pool[pool.split == s].to_csv(OUT / f"task1_{s}.csv", index=False)
        t2 = pool[(pool.split == s) & (pool.label == "distress")]
        t2.to_csv(OUT / f"task2_{s}.csv", index=False)
    return pool


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    ph = build_kaggle()
    print("Kaggle sentences:", len(ph), ph.split.value_counts().to_dict())
    print(ph.groupby(["group", "split"]).size().unstack())
    m = build_massive()
    print("MASSIVE:", m.groupby(["lang", "split", "label"]).size().unstack())
    if (HB / "yesno_set.csv").exists() and (HB / "arabic_distress_train.csv").exists():
        pool = build_pools(ph, m)
        print(pool.groupby(["split", "lang", "label"]).size().unstack(fill_value=0))
