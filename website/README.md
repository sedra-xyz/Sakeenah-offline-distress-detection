# Sakeenah website (Phase 3 prototype)

Two pages:

- `index.html` (home): the full demo. A pilgrim's phone, what each of the three levels says about the message,
  and the campaign leader's screen.
- `chat.html` (`/chat` on Vercel): just the conversation with Sakeenah, made for phones, with voice.

## Run it

From the project folder (no `pip install` needed):

```
python website/server.py
```

Open **http://localhost:8000** (full demo) or **http://localhost:8000/chat.html** (chat only) in Chrome.

## The three levels on the page

| Level | What it is | In the demo |
|---|---|---|
| 1. Phone | TF-IDF + linear SVM (`results/models/task1_svm.joblib`, exported to JSON) | Always on. Runs in the browser, no internet. Decides every message. |
| 2. Camp server | Llama 3.2 1B through Ollama | Shown for comparison only (too many false alarms in Phase 2). Needs Ollama running. |
| 3. Cloud | Gemini 3.5 Flash-Lite | Decides only when Level 1 is unsure and there is signal. Needs a Gemini key. |

To turn on Level 2: start the Ollama app, run `ollama pull llama3.2:1b` once, then start the server.
To turn on Level 3: open the `.env` file in the project folder, paste your key after `GEMINI_API_KEY=`,
save, and start the server. The key stays on this computer (`.env` is in `.gitignore`); don't put it in a zip you share.
The server prints which levels are on. Levels 2 and 3 use the same prompt as `src/llm_eval.py`.

The "Ask all three levels" switch asks Levels 2 and 3 about every message, so you can compare them.
Sakeenah's own decision still follows the rule above.

## Numbers shown on the page (Sakeenah test set, 300 sentences)

| | Distress caught | Alarms that were real | Time |
|---|---|---|---|
| Level 1, SVM | 85% | 67% | 0.1 ms in the browser |
| Level 2, Llama 3.2 1B | 95% | 35% | 2.4 s |
| Level 3, Gemini 3.5 Flash-Lite | 98% | 92% | 1.5 s |
| Sakeenah (Level 1, then Level 3 when unsure) | 97% | 67% | cloud used for 38% of messages |

"Unsure" means: distress probability between 0.15 and the 0.2409 threshold, or the winning label below 0.40.
This band was chosen on the validation set only.

## Files

```
website/
  server.py                  serves the page; asks Llama (Level 2) and Gemini (Level 3)
  static/index.html          the full demo
  static/chat.html           the chat page for phones
  static/vercel.json         lets Vercel serve /chat
  static/css/sakeenah.css    styles from the Claude Design system
  static/js/sakeenah-nlp.js  the Level 1 model in JavaScript (checked against Python on 1,489 sentences: 0 differences)
  static/js/common.js        icons, language, conversation rules, server calls
  static/js/speech.js        hold-to-talk and read-aloud
  static/models/             the exported SVM models (Task 1 and Task 2)
  tools/export_models.py     rebuilds the model files (needs the project venv)
```

## Notes for the report

- Voice input uses the browser's speech recognition (Chrome/Edge, needs internet). Typing always works.
- The page is a prototype for CS-4083, not a medical device. Names and the campaign are sample data.
