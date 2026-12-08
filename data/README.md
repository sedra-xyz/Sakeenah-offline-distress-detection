# Data card

## raw/ (public data, downloaded unchanged)

| File | What it is | Origin |
| --- | --- | --- |
| `kaggle_filename_prompt.csv` | file name -> symptom prompt for all 6,661 recordings of *Medical Speech, Transcription, and Intent* (Kaggle, Figure Eight) | public GitHub copy (Sanskarsghyar/Medical-Symptoms-Text-Classification) |
| `kaggle_whisper_{train,validate,test}.csv` | 1,266 recordings with the original sentence, a Whisper transcript and its word/character error rate | public GitHub copy (Kunal18/Multi-Modal-Intent-Recognition-in-Healthcare) |
| `en-US.jsonl`, `ar-SA.jsonl` | MASSIVE 1.1, English and Saudi Arabic, 16,521 parallel utterances each | Amazon, `amazon-massive-nlu-dataset` S3 bucket (CC BY 4.0) |

The Kaggle dataset itself was not reachable from the environment used to build Phase 2. The two public copies
above were joined by file name. Their 1,266 recordings contain 631 distinct sentences covering all 25 prompts.

## handbuilt/ (written for this project, reviewed)

Drafted with `src/build_handbuilt.py` (original drafts kept in `drafts_v1/`), then reviewed by the team: blind labelling of 100
Sakeenah test items (Cohen's kappa 0.86) and item-by-item proofreading. The 50 approved changes are in `CHANGELOG_review.csv`.
Edit the CSV files directly from now on; re-running `build_handbuilt.py` would overwrite the review.

| File | Rows | Columns | Use |
| --- | --- | --- | --- |
| `yesno_set.csv` | 373 (400 drafted; 27 unnatural template rows removed in review). About half the rows are a base reply plus a polite ending ("yes" + "thanks") | text, label, lang, dialect | training / validation |
| `arabic_distress_train.csv` | 170 | text, group, lang, dialect | training / validation |
| `arabic_symptom_test.csv` | 190 (95 Kaggle test sentences x Gulf + Levantine) | text, source_en, dialect | test only |
| `sakeenah_test.csv` | 300 (60 per label, 30 EN + 30 AR each) | text, label, lang, dialect, context, hard_type | test only |

`context` = `help_q` when Sakeenah has just asked "Do you need help?", otherwise `open`.
`hard_type` marks the 62 hard cases (negation, religious_phrase, word_inside_word, asr_error, indirect, help_not_distress,
hedged, code_switch, mixed_yes_distress, elongation, idiom).

## processed/ (built by `src/prepare_data.py`)

- Kaggle sentences split 70/15/15 **by sentence text**, stratified by symptom group (441/95/95)
- MASSIVE keeps its own train/dev/test partitions, and the en-US and ar-SA items are aligned by id (parallel)
- MASSIVE utterances mentioning health or help words are removed
- Hand-built training sets split 80/20 train/val
- Any training or validation row whose normalised text appears in a hand-built test set is removed (85 rows)

Task 1 label mapping for MASSIVE: information-seeking intents (`*_query`, `qa_*`, `recommendation_*`,
`datetime_*`) are mapped to `question`, and all others to `normal`. Task 2 groups: see `src/prepare_data.py` (`GROUPS`).
