<p align="center"><img src="docs/images/banner.png" alt="Sakeenah: an offline, bilingual companion for elderly Hajj pilgrims" width="100%"></p>

# Sakeenah (سكينة)

Sakeenah is a voice companion for elderly Hajj pilgrims. A pilgrim talks to it in Arabic (Gulf or Levantine) or English.
When it hears distress, it asks **"Do you need help?"**, and after a yes it tells the pilgrim's campaign leader,
with the pilgrim's own words and a likely symptom.

The hard part: at Mina and Arafat the mobile network often fails, exactly when help is needed most.
So the understanding runs **on the phone itself**, with no internet.

CS-4083 Text Mining & NLP course project, by Sedra Masalha and Danya Alshurafa.

> Sakeenah is a university prototype, not a medical device. In an emergency in Saudi Arabia, call 997.

<!-- After deploying on Vercel, add the links here, for example:
**Try it:** [talk to Sakeenah](https://YOUR-PROJECT.vercel.app/chat) · [full demo with all three levels](https://YOUR-PROJECT.vercel.app/)
-->

<p align="center"><img src="docs/images/chat.png" alt="The Sakeenah chat on a phone, in English and Arabic" width="85%"></p>

## How it works

Every message is understood on the phone first. The cloud is only a second opinion.

```mermaid
flowchart LR
    A["Pilgrim speaks or types<br/>(Arabic or English)"] --> B["Level 1: phone model<br/>TF-IDF + linear SVM<br/>no internet"]
    B -->|"distress"| ASK["Ask: Do you need help?"]
    B -->|"sure it's not distress"| REPLY["Reply normally"]
    B -->|"unsure"| C{"Signal?"}
    C -->|"yes"| D["Level 3: cloud<br/>Gemini decides"]
    C -->|"no"| ASK
    D -->|"distress"| ASK
    D -->|"not distress"| REPLY
    ASK -->|"yes, or describes a symptom"| ALERT["Alert the campaign leader<br/>(saved and sent later if offline)"]
```

**The rule:** a lost connection can cost an extra question, never a missed emergency.

There are two NLP tasks:

- **Task 1, message type:** distress, yes, no, question or normal chat. Right after "Do you need help?", only yes, no or distress count.
- **Task 2, symptom group:** for distress, one of 7 groups (breathing, chest or heart, dizziness or weakness, headache, stomach, pain or injury, other).

### Three levels

| Level | Where it runs | Model | Used in Sakeenah? |
|---|---|---|---|
| 1 | On the phone, offline | TF-IDF + linear SVM, 1.6 MB | Yes, for every message |
| 2 | A laptop in the camp, offline | Llama 3.2 1B (Ollama), about 1.3 GB | No: too many false alarms (tested only) |
| 3 | The cloud, needs internet | Gemini 3.5 Flash-Lite | Only when Level 1 is unsure and there is signal |

<p align="center"><img src="docs/images/levels.png" alt="The three levels on the demo website" width="90%"></p>

## Results

Measured on our held-out test set: 300 sentences, half Arabic and half English, never used for tuning.

| | Distress caught (recall) | Alarms that were real (precision) | Time per message |
|---|---|---|---|
| Old keyword system | 47% | | 0.02 ms |
| Level 1: phone (SVM) | 85% | 67% | 0.1 ms in the browser |
| Level 2: Llama 3.2 1B | 95% | 35% | 2.4 s |
| Level 3: Gemini 3.5 Flash-Lite | 98% | 92% | 1.5 s |
| **Sakeenah: Level 1, plus Level 3 when unsure** | **97%** | 67% | cloud needed for 38% of messages |

What this means:

- The trained phone model catches far more distress than the old keyword system (85% against 47%), with no internet.
- Arabic training data is essential: a model trained on English only caught 0% of Arabic distress.
- Llama 3.2 1B catches a lot, but only 35% of its alarms are real, so Sakeenah does not use it.
- Asking the cloud only when the phone is unsure gets close to the cloud's accuracy (97% against 98%), while most messages never leave the phone.

<p align="center">
  <img src="results/figures/fig1_distress_recall_ci.png" alt="Distress recall of the keyword baselines and the phone models" width="49%">
  <img src="results/figures/fig5_levels_recall.png" alt="Distress recall and precision for each level" width="49%">
</p>

Inter-annotator agreement on the hand-built test set: Cohen's kappa 0.86. Full tables are in `results/tables/`,
and the reports are in `reports/`.

## The demo website

Two pages, in English and Arabic:

- **`/chat`**: just the conversation with Sakeenah, made for phones. Hold the button and talk, or type.
- **`/`** (home): the full demo. A pilgrim's phone, what each of the three levels says about the message, and the campaign leader's screen.
  You can switch the signal off to see what changes.

<p align="center"><img src="docs/images/demo.png" alt="The full demo: pilgrim phone, what each level says, campaign leader" width="90%"></p>

The Level 1 model runs **inside the browser**. `website/static/js/sakeenah-nlp.js` is a line-by-line port of
`src/preprocess.py` and the scikit-learn TF-IDF + SVM, and it gives the same answer as Python on all
1,489 test sentences we checked.

### Run it on your computer

No extra installs needed:

```
python website/server.py
```

Then open http://localhost:8000 (full demo) or http://localhost:8000/chat.html (chat only) in Chrome.

To turn on the other levels (optional):

- **Level 2:** install [Ollama](https://ollama.com), run `ollama pull llama3.2:1b`, keep Ollama open, then start the server.
- **Level 3:** create a file called `.env` in the project folder with one line, `GEMINI_API_KEY=your-key`,
  then start the server. `.env` is in `.gitignore`, so the key never goes to GitHub.

### Put it online (Vercel)

Import this repository in Vercel and set **Root Directory** to `website/static`, with no build command.
The online version runs Level 1 only, which is the part that works on the phone. Voice input works in Chrome
and Safari over https.

## Reproduce the experiments

Needs Python 3.11 (camel-tools does not work on 3.13).

```bash
python -m venv .venv            # Windows: py -3.11 -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python src/prepare_data.py           # builds data/processed/
python src/run_experiments.py        # about 15 minutes on a laptop CPU
python src/hybrid_negation.py
python src/make_tables_figures.py
```

Transformers and LLMs (need internet once, to download the models):

```bash
pip install -r requirements-transformers.txt
python src/transformer_finetune.py --model distilbert-base-multilingual-cased --task 1 --seeds 0 1 2
python src/transformer_finetune.py --model CAMeL-Lab/bert-base-arabic-camelbert-da --task 1

ollama pull llama3.2:1b
python src/llm_eval.py --backend ollama --model llama3.2:1b      # Level 2 (or double-click RUN_OLLAMA.bat)
python src/llm_eval.py --backend gemini --model gemini-3.5-flash-lite   # Level 3 (or RUN_GEMINI_LITE.bat)

python src/evaluate_external.py      # scores them the same way, into results/external_results.csv
```

## Repository layout

```
├── src/                  all experiment code (preprocessing, models, metrics, LLM evaluation)
├── data/                 raw public data, hand-built sets, train/val/test splits (see data/README.md)
├── results/              tables, figures, predictions and the saved Level 1 models
├── reports/              literature review, Phase 1 report, Phase 2 report, final report
├── website/
│   ├── server.py         runs the demo website (and Levels 2 and 3 when they are turned on)
│   ├── static/           the website: index.html (full demo), chat.html, the model in JavaScript
│   └── tools/            exports the trained models to JSON for the browser
├── tools/                helper scripts for the Gemini runs and figures
├── docs/images/          pictures used in this README
└── RUN_OLLAMA.bat, RUN_GEMINI_LITE.bat   one-click Level 2 and Level 3 evaluation on Windows
```

## Data

| Source | What we used | Licence or origin |
|---|---|---|
| Medical Speech, Transcription, and Intent (Kaggle, Figure Eight) | 631 distinct English symptom sentences, with Whisper transcripts | public GitHub copies, see `data/README.md` |
| MASSIVE 1.1 (Amazon) | English and Saudi Arabic everyday utterances | CC BY 4.0 |
| Hand-built sets | Arabic distress and symptom sentences, yes/no replies, the 300-sentence test set | written for this project and reviewed by both team members |

## Notes

- Voice input uses the browser's own speech recognition, so it isn't part of the trained model. Typing always works.
- The negation rule from the Phase 2 follow-up is **not** used in the demo: it was designed after looking at test errors and still needs a fresh test set.
- Names in the demo (Abu Khalid, Abu Salem, Al-Noor Hajj Campaign) are sample data.
