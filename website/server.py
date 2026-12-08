"""Sakeenah website server (Phase 3 prototype).

Runs the Sakeenah demo website. Only the Python standard library is used (no pip install).

    python website/server.py            (from the project folder), then open http://localhost:8000

Level 1 (the phone model, TF-IDF + linear SVM) runs inside the browser, so it works offline.
Level 2 (Llama 3.2 1B) is asked through Ollama when Ollama is running on this computer.
Level 3 (Gemini) is asked when GEMINI_API_KEY is set, in the terminal or in the .env file in the
project folder. Both use the same prompt as src/llm_eval.py.
"""
import argparse
import ast
import json
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"
DATA = HERE / "data"
ROOT = HERE.parent


def load_env_file():
    """Read KEY=value lines from .env in the project folder (or website/.env).
    A value already set in the terminal wins. The file never leaves this computer."""
    loaded = []
    for path in (ROOT / ".env", HERE / ".env"):
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip().removeprefix("export ").strip()
            value = value.strip().strip('"').strip("'")
            if key and value and not os.environ.get(key):
                os.environ[key] = value
                loaded.append(key)
    return loaded


ENV_LOADED = load_env_file()
GEMINI_MODEL = os.environ.get("SAKEENAH_GEMINI_MODEL", "gemini-3.5-flash-lite")
LLAMA_MODEL = os.environ.get("SAKEENAH_LLAMA_MODEL", "llama3.2:1b")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")

TYPES = ["distress", "yes", "no", "question", "normal"]
GROUPS = ["Breathing difficulty", "Chest or heart pain", "Dizziness or weakness", "Headache", "Stomach pain",
          "Pain or injury", "Other"]

CAMPAIGN = {   # sample campaign; put your own in website/data/campaign.json
    "code": "NOOR-3", "name_en": "Al-Noor Hajj Campaign", "name_ar": "حملة النور للحج",
    "group_en": "Group 3", "group_ar": "المجموعة ٣", "place_en": "Mina camp 47", "place_ar": "مخيم منى ٤٧",
    "leader_en": "Abu Salem", "leader_ar": "أبو سالم", "phone": "050 000 0000", "sample": True,
}
SAMPLE_PILGRIMS = [("Abu Nasser", 0), ("Umm Ali", 3), ("Abu Yousef", 5), ("Abu Faisal", 9), ("Umm Saad", 15 * 60)]


def load_prompt():
    """Read PROMPT and CTX_HELP from src/llm_eval.py without importing it (it needs pandas)."""
    src = ROOT / "src" / "llm_eval.py"
    try:
        tree = ast.parse(src.read_text(encoding="utf-8"))
        found = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in ("PROMPT", "CTX_HELP"):
                found[node.targets[0].id] = ast.literal_eval(node.value)
        return found["PROMPT"], found["CTX_HELP"]
    except Exception:
        return None, None


PROMPT, CTX_HELP = load_prompt()


def parse_llm(raw):   # same rule as llm_eval.parse()
    try:
        d = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
    except Exception:
        d = {}
    t = str(d.get("type", "")).lower().strip()
    s = d.get("symptom")
    t = t if t in TYPES else "normal"
    s = s if s in GROUPS else ("Other" if t == "distress" else None)
    return t, s


def ask_gemini(text, context):
    key = os.environ.get("GEMINI_API_KEY")
    if not key or not PROMPT:
        return None
    prompt = PROMPT.format(text=str(text).replace('"', "'"), context=CTX_HELP if context == "help_q" else "")
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}}
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json", "x-goog-api-key": key})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=10) as r:
        out = json.loads(r.read())
    raw = out["candidates"][0]["content"]["parts"][0]["text"]
    t, s = parse_llm(raw)
    return {"type": t, "symptom": s, "model": GEMINI_MODEL, "ms": round((time.perf_counter() - t0) * 1000)}


def ask_llama(text, context):
    """Level 2: Llama 3.2 through Ollama, called exactly like llm_eval.call_ollama()."""
    if not PROMPT:
        return None
    prompt = PROMPT.format(text=str(text).replace('"', "'"), context=CTX_HELP if context == "help_q" else "")
    body = dict(model=LLAMA_MODEL, prompt=prompt, stream=False, format="json", options=dict(temperature=0))
    req = urllib.request.Request(OLLAMA_URL + "/api/generate", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as r:
        raw = json.loads(r.read())["response"]
    t, s = parse_llm(raw)
    return {"type": t, "symptom": s, "model": LLAMA_MODEL, "ms": round((time.perf_counter() - t0) * 1000)}


_llama_seen = {"ok": False, "at": 0.0}


def llama_ready():
    """Is Ollama running here with the Level 2 model pulled? Checked at most every 15 s."""
    if time.time() - _llama_seen["at"] < 15:
        return _llama_seen["ok"]
    ok = False
    try:
        with urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=0.8) as r:
            names = [m.get("name", "") for m in json.loads(r.read()).get("models", [])]
        ok = any(n == LLAMA_MODEL or n.startswith(LLAMA_MODEL + ":") or n.split(":")[0] == LLAMA_MODEL for n in names)
    except Exception:
        ok = False
    _llama_seen.update(ok=ok and bool(PROMPT), at=time.time())
    return _llama_seen["ok"]


class Store:
    def __init__(self, sample):
        DATA.mkdir(exist_ok=True)
        self.path = DATA / "live.json"
        self.lock = threading.Lock()
        self.campaign = dict(CAMPAIGN)
        cfile = DATA / "campaign.json"
        if cfile.exists():
            self.campaign.update(json.loads(cfile.read_text(encoding="utf-8")))
        self.db = {"alerts": [], "pilgrims": []}
        if self.path.exists():
            try:
                self.db = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                pass
        self.db["pilgrims"] = [p for p in self.db["pilgrims"] if not p.get("sample")]
        if sample:
            now = datetime.now(timezone.utc)
            for i, (name, mins) in enumerate(SAMPLE_PILGRIMS):
                self.db["pilgrims"].append({"id": f"sample-{i}", "name": name, "code": self.campaign["code"],
                                            "status": "fine", "sample": True,
                                            "seen": (now - timedelta(minutes=mins)).isoformat()})
        self.save()

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.db, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.path)

    def add_alert(self, a):
        now = datetime.now(timezone.utc).isoformat()
        clean = {k: a.get(k) for k in ("id", "quote", "lang", "symptom", "created", "pilgrim", "pilgrimId", "code", "madeOffline")}
        clean["quote"] = str(clean.get("quote") or "")[:500]
        if clean.get("symptom") not in GROUPS:
            clean["symptom"] = "Other"
        clean.update(status="received", received=now)
        with self.lock:
            for x in self.db["alerts"]:
                if x["id"] == clean["id"]:
                    return x                       # the phone retried: already have it
            self.db["alerts"].insert(0, clean)
            self.save()
        return clean

    def handled(self, aid):
        with self.lock:
            for x in self.db["alerts"]:
                if x["id"] == aid:
                    x.update(status="handled", handled=datetime.now(timezone.utc).isoformat())
            self.save()

    def heartbeat(self, p):
        p = {k: p.get(k) for k in ("id", "name", "code", "lang", "status")}
        p["name"] = str(p.get("name") or "")[:80]
        p["seen"] = datetime.now(timezone.utc).isoformat()
        with self.lock:
            self.db["pilgrims"] = [x for x in self.db["pilgrims"] if x["id"] != p["id"]] + [p]
            self.save()


class Handler(SimpleHTTPRequestHandler):
    store: Store = None
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".webmanifest": "application/manifest+json",
                      ".json": "application/json", ".js": "text/javascript", ".svg": "image/svg+xml"}

    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(STATIC), **k)

    def log_message(self, fmt, *args):   # quiet: help requests are printed on their own
        pass

    def end_headers(self):
        if self.path.endswith((".html", ".js", ".css", "/")) or self.path.startswith("/api/"):
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def send_json(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > 20000:
            raise ValueError("too large")
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/api/health":
            return self.send_json({"ok": True, "cloud": bool(os.environ.get("GEMINI_API_KEY") and PROMPT),
                                   "cloud_model": GEMINI_MODEL, "level2": llama_ready(), "level2_model": LLAMA_MODEL,
                                   "campaign": self.store.campaign})
        if path == "/api/alerts":
            return self.send_json({"alerts": self.store.db["alerts"]})
        if path == "/api/pilgrims":
            return self.send_json({"pilgrims": self.store.db["pilgrims"]})
        if path.startswith("/api/"):
            return self.send_json({"error": "not found"}, 404)
        return super().do_GET()

    def do_POST(self):
        path = self.path.split("?")[0]
        try:
            data = self.body()
        except Exception:
            return self.send_json({"error": "bad request"}, 400)
        if path == "/api/alerts":
            if not data.get("id"):
                return self.send_json({"error": "id missing"}, 400)
            a = self.store.add_alert(data)
            print(f"  help request from {a.get('pilgrim')}: \"{a['quote']}\" ({a['symptom']})", flush=True)
            return self.send_json({"alert": a})
        m = re.fullmatch(r"/api/alerts/([^/]+)/handled", path)
        if m:
            self.store.handled(urllib.request.unquote(m.group(1)))
            return self.send_json({"ok": True})
        if path == "/api/pilgrims":
            if not data.get("id"):
                return self.send_json({"error": "id missing"}, 400)
            self.store.heartbeat(data)
            return self.send_json({"ok": True})
        if path == "/api/level2":
            try:
                res = ask_llama(str(data.get("text", ""))[:500], data.get("context", "open"))
            except (urllib.error.URLError, KeyError, TimeoutError, ValueError, OSError) as e:
                print("  Llama (Level 2) not reached:", e, flush=True)
                _llama_seen.update(ok=False, at=time.time())
                res = None
            return self.send_json(res) if res else self.send_json({"error": "level 2 unavailable"}, 503)
        if path == "/api/second-opinion":
            try:
                res = ask_gemini(str(data.get("text", ""))[:500], data.get("context", "open"))
            except (urllib.error.URLError, KeyError, TimeoutError, ValueError) as e:
                print("  Gemini not reached:", e, flush=True)
                res = None
            return self.send_json(res) if res else self.send_json({"error": "cloud unavailable"}, 503)
        return self.send_json({"error": "not found"}, 404)


def lan_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description="Sakeenah website server")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--no-sample", action="store_true", help="don't add the sample pilgrims to the dashboard")
    ap.add_argument("--reset", action="store_true", help="clear saved help requests and pilgrims")
    args = ap.parse_args()
    if args.reset and (DATA / "live.json").exists():
        (DATA / "live.json").unlink()
    Handler.store = Store(sample=not args.no_sample)
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    cloud = ("on (" + GEMINI_MODEL + (", key from .env" if "GEMINI_API_KEY" in ENV_LOADED else "") + ")"
             if os.environ.get("GEMINI_API_KEY") else "off (put your key in the .env file to turn on)")
    l2 = "on (" + LLAMA_MODEL + " in Ollama)" if llama_ready() else "off (start Ollama and run: ollama pull " + LLAMA_MODEL + ")"
    print(f"\n  Sakeenah is running. Open this in Chrome:\n\n    http://localhost:{args.port}/\n\n"
          f"    Level 1, phone model:        always on (runs in the browser)\n"
          f"    Level 2, camp server (Llama): {l2}\n"
          f"    Level 3, cloud (Gemini):     {cloud}\n\n  Press Ctrl+C to stop.\n", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n  Stopped.")


if __name__ == "__main__":
    main()
