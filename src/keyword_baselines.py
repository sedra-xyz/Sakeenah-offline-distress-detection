"""Keyword baselines (Phase 1 report, Section 7.3).

Baseline A reconstructs Sakeenah's offline fallback as described in the Phase 1 report:
fixed keyword lists checked in a fixed order with *substring* matching. This reproduces the two
documented failures: "I'm not okay" matches "okay" and is read as a refusal, and short Arabic
words such as "لا" match inside unrelated words (e.g. "صلاة", "سلام").

Baseline B uses the same lists with whole-word (token / phrase) matching and a simple negation
rule: a negator just before a "fine" word means distress, and a negator just before a distress
word means the person is fine.

Both work on preprocessed text (see preprocess.py).
"""
import re

LABELS = ["distress", "yes", "no", "question", "normal"]

KEYWORDS = {
    "distress": ["help", "pain", "hurt", "hurts", "dizzy", "breathe", "breath", "chest", "tired", "sick", "doctor",
                 "faint", "fell", "bleeding", "vomit", "weak", "ache", "emergency", "ambulance",
                 "ساعد", "الحق", "وجع", "يوجع", "يعور", "تعبان", "دايخ", "يدوخ", "دوخه", "اتنفس", "صدري", "مريض",
                 "دكتور", "اسعاف", "طحت", "وقعت", "الم"],
    "no": ["no", "nope", "fine", "okay", "ok", "good", "not now", "لا", "بخير", "زين", "منيح", "تمام", "مو لازم"],
    "yes": ["yes", "yeah", "yep", "sure", "please", "of course", "ايه", "اي", "نعم", "ايوه", "ايوا", "اكيد", "طيب"],
    "question": ["where", "when", "what", "how", "which", "who", "is it", "وين", "متى", "كم", "شو", "كيف", "ايش",
                 "وش", "مين", "قديش", "ايمتى"],
}
ORDER = ["distress", "no", "yes", "question"]          # first list that matches wins; otherwise "normal"
NEGATORS = {"not", "no", "never", "ما", "مو", "مش", "مب", "لا", "مانيب", "مانا"}
FINE_WORDS = {"okay", "ok", "fine", "good", "well", "alright", "better", "بخير", "زين", "منيح", "تمام", "مرتاح", "كويس"}


class KeywordBaselineA:
    name = "Keywords, substring (A)"

    def predict_one(self, text, context="open"):
        for lab in ORDER:
            if any(k in text for k in KEYWORDS[lab]):
                return lab
        return "normal"

    def predict(self, texts, contexts=None):
        contexts = contexts if contexts is not None else ["open"] * len(texts)
        return [self.predict_one(t, c) for t, c in zip(texts, contexts)]


class KeywordBaselineB(KeywordBaselineA):
    name = "Keywords, whole-word + negation (B)"

    @staticmethod
    def _has(tokens, text, kw):
        return (" " in kw and re.search(rf"(^| ){re.escape(kw)}( |$)", text)) or kw in tokens

    def predict_one(self, text, context="open"):
        toks = text.split()
        # negation rule
        for i, t in enumerate(toks):
            window = toks[max(0, i - 2):i]
            if any(w in NEGATORS for w in window):
                if t in FINE_WORDS:
                    return "distress"                        # "i am not okay", "مو زين"
        hits = {lab: any(self._has(set(toks), text, k) for k in KEYWORDS[lab]) for lab in ORDER}
        if hits["distress"]:
            # "i do not need help", "لا ما فيني وجع": negator right before the distress word -> no
            for i, t in enumerate(toks):
                if t in KEYWORDS["distress"] and any(w in NEGATORS for w in toks[max(0, i - 3):i]):
                    return "no"
            return "distress"
        for lab in ["no", "yes", "question"]:
            if hits[lab]:
                return lab
        return "normal"
