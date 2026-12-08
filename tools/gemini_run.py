"""Safe runner for the Level 3 (Gemini) evaluation.

Runs src/llm_eval.py UNCHANGED (same prompt, same parsing, same output files), but replaces
how each Gemini request is sent:
  * paces requests to stay under the free-tier requests-per-minute limit
  * waits and retries on rate-limit (429) and server (5xx) errors instead of letting them
    turn into a "normal" label (which would look like a missed emergency)
  * saves every answer to results/external/gemini_cache__<model>.jsonl, so if the daily
    quota runs out (or you press Ctrl+C) the next run continues where it stopped
  * writes the latency file from the real API calls only (not cached replays)

Exit codes: 0 = finished, 2 = daily quota reached (run again later), 3 = key/model problem,
            4 = repeated errors.
Usage (from the project root, with GEMINI_API_KEY set):
  python tools/gemini_run.py --model gemini-3.8-flash [--rpm 9]
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import llm_eval  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="gemini-3.8-flash")
ap.add_argument("--rpm", type=float, default=9, help="max requests per minute (free tier is about 10)")
ap.add_argument("--sets", nargs="+", default=None)
args = ap.parse_args()

TAG = args.model.replace(":", "-").replace("/", "-")
CACHE = llm_eval.OUT / f"gemini_cache__{TAG}.jsonl"
llm_eval.OUT.mkdir(parents=True, exist_ok=True)

cache = {}
if CACHE.exists():
    for line in CACHE.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            cache[d["key"]] = d

def _key(model, prompt):
    return hashlib.sha256((model + "\n" + prompt).encode("utf-8")).hexdigest()


NEEDED = set()                     # identical sentences (same text + context) are asked only once
for _name, _df in llm_eval.test_sets().items():
    if args.sets is None or _name in args.sets:
        for _t, _c in zip(_df.text, _df.context):
            NEEDED.add(_key(args.model, llm_eval.PROMPT.format(
                text=str(_t).replace('"', "'"), context=llm_eval.CTX_HELP if _c == "help_q" else "")))
TOTAL = len(NEEDED)
state = dict(new=0, last_call=0.0, client=None)


def status_line():
    done = len(NEEDED & cache.keys())
    print(f"  progress: {done}/{TOTAL} requests done", flush=True)


def get_client():
    if state["client"] is None:
        from google import genai
        state["client"] = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    return state["client"]


def retry_delay(msg):
    m = re.search(r"retry(?:Delay)?['\"]?\s*[:=]?\s*['\"]?(\d+(?:\.\d+)?)s", msg, re.I) or \
        re.search(r"retry in (\d+(?:\.\d+)?)", msg, re.I)
    return float(m.group(1)) + 2 if m else 60.0


def safe_call(model, prompt):
    key = _key(model, prompt)
    if key in cache:
        return cache[key]["raw"]
    from google.genai import types
    gap = 60.0 / args.rpm
    rate_hits, other_errs = 0, 0
    while True:
        wait = state["last_call"] + gap - time.time()
        if wait > 0:
            time.sleep(wait)
        state["last_call"] = time.time()
        st = time.perf_counter()
        try:
            r = get_client().models.generate_content(model=model, contents=prompt, config=types.GenerateContentConfig(
                temperature=0, response_mime_type="application/json"))   # same settings as llm_eval.call_gemini
            ms = (time.perf_counter() - st) * 1000
            raw = r.text or ""
            break
        except Exception as e:
            code = getattr(e, "code", None)
            msg = str(e)
            if code == 429 or "RESOURCE_EXHAUSTED" in msg:
                rate_hits += 1
                if re.search(r"per ?day|PerDay|daily", msg, re.I) or rate_hits >= 6:
                    print("\nDAILY LIMIT reached for this API key.", flush=True)
                    status_line()
                    raise SystemExit(2)
                d = retry_delay(msg)
                print(f"  rate limit - waiting {d:.0f}s and retrying...", flush=True)
                time.sleep(d)
                continue
            if code in (400, 401, 403, 404) or "API_KEY_INVALID" in msg or "PERMISSION_DENIED" in msg:
                print("\nKEY OR MODEL PROBLEM:", msg[:400], flush=True)
                raise SystemExit(3)
            other_errs += 1                                   # 5xx, timeouts, network
            if other_errs >= 6:
                print("\nREPEATED ERRORS, stopping (progress is saved):", msg[:400], flush=True)
                status_line()
                raise SystemExit(4)
            d = min(10 * 2 ** other_errs, 300)
            print(f"  server/network error ({msg[:120]}) - waiting {d}s and retrying...", flush=True)
            time.sleep(d)
    entry = dict(key=key, raw=raw, ms=ms)
    cache[key] = entry
    with open(CACHE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    state["new"] += 1
    if state["new"] % 25 == 0:
        status_line()
    return raw


llm_eval.call_gemini = safe_call
print(f"Model {args.model}: {len(NEEDED & cache.keys())} of {TOTAL} requests already done. Pacing at {args.rpm:g} requests/minute.",
      flush=True)
sys.argv = ["llm_eval.py", "--backend", "gemini", "--model", args.model] + (["--sets", *args.sets] if args.sets else [])
llm_eval.main()

# Replace the latency file: llm_eval timed cached replays and waiting too; keep real API calls only.
ms = sorted(d["ms"] for d in cache.values() if d.get("ms") is not None)
if ms:
    s = llm_eval.pd.Series(ms)
    json.dump(dict(model=args.model, backend="gemini", median_ms=float(s.median()), p95_ms=float(s.quantile(.95)), offline=False,
                   n_api_calls=len(ms)), open(llm_eval.OUT / f"deploy__llm__{TAG}.json", "w"))
empty = sum(1 for d in cache.values() if not d["raw"].strip())
if empty:
    print(f"NOTE: {empty} empty answers from Gemini (probably safety blocks); they count as 'normal'.")
print("GEMINI RUN COMPLETE")
