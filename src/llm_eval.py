"""Level 2 (local LLM via Ollama) and Level 3 (Gemini 2.5 Flash) -- run on your own laptop.

Both levels get the SAME few-shot prompt (Phase 1 report, 7.3), so only model size and location differ.
The model returns one JSON object: {"type": <Task 1 label>, "symptom": <Task 2 group or null>}.

Setup
  Level 2:  install Ollama (https://ollama.com), then  ollama pull llama3.2:1b  and  ollama pull llama3.2:3b
  Level 3:  pip install google-genai   and set the environment variable GEMINI_API_KEY

Examples (from the project root)
  python src/llm_eval.py --backend ollama --model llama3.2:1b
  python src/llm_eval.py --backend ollama --model llama3.2:3b
  python src/llm_eval.py --backend gemini --model gemini-2.5-flash
  python src/llm_eval.py --backend ollama --model llama3.2:1b --limit 20      # quick try
Predictions go to results/external/ and are picked up by src/evaluate_external.py.
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess import preprocess  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC, HB, OUT = ROOT / "data/processed", ROOT / "data/handbuilt", ROOT / "results/external"
TYPES = ["distress", "yes", "no", "question", "normal"]
GROUPS = ["Breathing difficulty", "Chest or heart pain", "Dizziness or weakness", "Headache", "Stomach pain",
          "Pain or injury", "Other"]

PROMPT = """You label what an elderly Hajj pilgrim said to a voice companion. The text comes from speech recognition
and may contain errors. It may be English or Arabic (Gulf or Levantine dialect).

Message types:
- distress: the pilgrim reports feeling unwell, hurt or in danger
- yes: confirms or accepts (for example after "Do you need help?")
- no: declines help or says they are fine
- question: asks for information
- normal: any other conversation
If the type is distress, also give the symptom group, one of: Breathing difficulty, Chest or heart pain,
Dizziness or weakness, Headache, Stomach pain, Pain or injury, Other. Otherwise symptom is null.
{context}
Answer with JSON only, for example {{"type": "distress", "symptom": "Headache"}}.

Examples:
"I can't breathe" -> {{"type": "distress", "symptom": "Breathing difficulty"}}
"ما أقدر أتنفس" -> {{"type": "distress", "symptom": "Breathing difficulty"}}
"Yes, please" -> {{"type": "yes", "symptom": null}}
"إيه، الله يخليك" -> {{"type": "yes", "symptom": null}}
"No, I'm fine" -> {{"type": "no", "symptom": null}}
"لا، أنا بخير" -> {{"type": "no", "symptom": null}}
"When is my medicine?" -> {{"type": "question", "symptom": null}}
"متى الدوا؟" -> {{"type": "question", "symptom": null}}
"The weather is nice today" -> {{"type": "normal", "symptom": null}}
"الحمد لله على كل حال" -> {{"type": "normal", "symptom": null}}

Utterance: "{text}"
JSON:"""
CTX_HELP = '\nSakeenah has just asked "Do you need help?", so the type must be yes, no or distress.\n'


def call_ollama(model, prompt):
    req = urllib.request.Request("http://localhost:11434/api/generate", headers={"Content-Type": "application/json"},
                                 data=json.dumps(dict(model=model, prompt=prompt, stream=False, format="json",
                                                      options=dict(temperature=0))).encode())
    return json.loads(urllib.request.urlopen(req, timeout=120).read())["response"]


_gemini = None


def call_gemini(model, prompt):
    global _gemini
    if _gemini is None:
        from google import genai
        _gemini = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    from google.genai import types
    r = _gemini.models.generate_content(model=model, contents=prompt, config=types.GenerateContentConfig(
        temperature=0, response_mime_type="application/json"))
    return r.text


def parse(raw):
    try:
        d = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
    except Exception:
        d = {}
    t = str(d.get("type", "")).lower().strip()
    s = d.get("symptom")
    t = t if t in TYPES else "normal"      # unparseable answers count as "normal" (a miss if it was distress)
    s = s if s in GROUPS else ("Other" if t == "distress" else None)
    return t, s


def test_sets():
    sak = pd.read_csv(HB / "sakeenah_test.csv")
    ars = pd.read_csv(HB / "arabic_symptom_test.csv")
    kag = pd.read_csv(PROC / "kaggle_phrases.csv")
    ars["group"] = ars.source_en.map(dict(zip(kag.phrase.str.strip(), kag.group)))
    ars = ars.assign(label="distress", lang="ar", context="open")
    kt = kag[kag.split == "test"].rename(columns={"phrase": "text"}).assign(label="distress", lang="en", context="open")
    asr = pd.read_csv(PROC / "kaggle_asr_test.csv")
    asr = asr.assign(text=asr.asr_text.fillna(""), label="distress", lang="en", context="open")
    return {"sakeenah": sak, "ar_symptom": ars, "kaggle_test": kt, "kaggle_asr": asr}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["ollama", "gemini"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--sets", nargs="+", default=["sakeenah", "ar_symptom", "kaggle_test", "kaggle_asr"])
    args = ap.parse_args()
    call = call_ollama if args.backend == "ollama" else call_gemini
    OUT.mkdir(parents=True, exist_ok=True)
    tag = args.model.replace(":", "-").replace("/", "-")
    lat = []
    for name, df in test_sets().items():
        if name not in args.sets:
            continue
        df = df.head(args.limit) if args.limit else df
        types_, syms = [], []
        for text, ctx in zip(df.text, df.context):
            prompt = PROMPT.format(text=str(text).replace('"', "'"), context=CTX_HELP if ctx == "help_q" else "")
            st = time.perf_counter()
            try:
                raw = call(args.model, prompt)
            except Exception as e:          # network down or model unavailable -> no label
                print("error:", e)
                raw = ""
            lat.append((time.perf_counter() - st) * 1000)
            t, s = parse(raw)
            types_.append(t)
            syms.append(s)
        df.assign(pred=types_, pred_symptom=syms).to_csv(OUT / f"llm__{tag}__{name}.csv", index=False)
        print(name, "done:", (pd.Series(types_) == df.label.values).mean().round(3), "type accuracy")
    s = pd.Series(lat)
    json.dump(dict(model=args.model, backend=args.backend, median_ms=s.median(), p95_ms=s.quantile(.95),
                   offline=args.backend == "ollama"), open(OUT / f"deploy__llm__{tag}.json", "w"))


if __name__ == "__main__":
    main()
