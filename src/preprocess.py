"""Text preprocessing for Sakeenah Phase 2 (Phase 1 report, Section 7.2).

- Arabic: CAMeL Tools normalisation (alef forms -> ا, ة -> ه, ى -> ي), diacritic and
  tatweel removal, and reduction of stretched letters ("تعبااان" -> "تعبان").
- English: lower-casing and contraction expansion so negation is a separate token.
- No stop-word removal: negators (not, لا, ما, مو, مش) carry the meaning.
"""
import re

from camel_tools.utils.dediac import dediac_ar
from camel_tools.utils.normalize import (normalize_alef_ar, normalize_alef_maksura_ar,
                                         normalize_teh_marbuta_ar)

AR_CHARS = re.compile(r"[؀-ۿ]")
TATWEEL = "ـ"

CONTRACTIONS = {
    "can't": "can not", "cannot": "can not", "won't": "will not", "n't": " not",
    "i'm": "i am", "'re": " are", "'s": " is", "'ve": " have", "'ll": " will", "'d": " would",
    # ASR / informal spellings without the apostrophe
    "cant": "can not", "dont": "do not", "doesnt": "does not", "didnt": "did not",
    "isnt": "is not", "im": "i am", "wont": "will not", "havent": "have not",
    "wasnt": "was not", "arent": "are not", "couldnt": "could not", "shouldnt": "should not",
    "wouldnt": "would not", "aint": "is not", "ive": "i have",
}
_WORD_CONTR = {k: v for k, v in CONTRACTIONS.items() if not k.startswith("'") and k != "n't"}


def is_arabic(text: str) -> bool:
    return len(AR_CHARS.findall(text)) > 0.3 * max(1, len(re.sub(r"\s", "", text)))


def normalize_arabic(text: str) -> str:
    text = text.replace(TATWEEL, "")
    text = dediac_ar(text)
    text = normalize_alef_ar(text)
    text = normalize_alef_maksura_ar(text)
    text = normalize_teh_marbuta_ar(text)
    text = re.sub(r"([ء-ي])\1{2,}", r"\1", text)   # تعبااان -> تعبان
    text = re.sub(r"[،؛؟]", " ", text)            # Arabic comma, semicolon, ?
    return text


def normalize_english(text: str) -> str:
    text = text.lower().replace("’", "'")
    text = re.sub(r"(\w)\1{2,}", r"\1\1", text)                   # sooooo -> soo
    text = text.replace("can't", "can not").replace("won't", "will not")
    text = re.sub(r"n't\b", " not", text)
    text = re.sub(r"\bi'm\b", "i am", text)
    for suf, rep in [("'re", " are"), ("'ve", " have"), ("'ll", " will"), ("'d", " would"), ("'s", " is")]:
        text = text.replace(suf, rep)
    words = [_WORD_CONTR.get(w, w) for w in text.split()]
    return " ".join(words)


def preprocess(text: str) -> str:
    text = str(text).strip()
    text = normalize_arabic(text)          # no-op on Latin text
    text = normalize_english(text)         # lower-case + contractions (no-op on Arabic)
    text = re.sub(r"[^\w\s؀-ۿ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


if __name__ == "__main__":
    for s in ["I'm NOT okay!!", "I cant breathe", "تعبااااان والله", "أَنا مِش منيـــحة", "ما أقدر أتنفس؟"]:
        print(s, "->", preprocess(s))
