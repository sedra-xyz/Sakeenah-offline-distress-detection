"""Simulated speech-recognition noise (Phase 1 report, Section 7.2).

Each word is corrupted independently with probability 10% or 20%. A corrupted word is
either dropped (as when the recogniser misses a word) or has one letter replaced by a letter
that is often confused in speech. Arabic pairs follow the report (ز/ذ, ص/س, ط/ت) plus other
common confusions; English pairs are common phonetic / spelling confusions.
"""
import random

AR_CONFUSIONS = {"ز": "ذ", "ذ": "ز", "ص": "س", "س": "ص", "ط": "ت", "ت": "ط", "ض": "د", "د": "ض",
                 "ظ": "ز", "ث": "س", "ح": "ه", "ه": "ح", "ق": "ك", "ك": "ق", "ع": "ا", "ء": "ا"}
EN_CONFUSIONS = {"c": "k", "k": "c", "s": "z", "z": "s", "f": "v", "v": "f", "b": "p", "p": "b",
                 "d": "t", "t": "d", "i": "e", "e": "i", "a": "e", "o": "u", "u": "o", "m": "n", "n": "m"}
DROP_SHARE = 0.4   # of corrupted words, this share is dropped; the rest get a letter confusion


def _swap_letter(word, rng):
    table = AR_CONFUSIONS if any("؀" <= ch <= "ۿ" for ch in word) else EN_CONFUSIONS
    idx = [i for i, ch in enumerate(word) if ch in table]
    if not idx:
        return word[:-1] if len(word) > 2 else ""        # no confusable letter: lose the last sound
    i = rng.choice(idx)
    return word[:i] + table[word[i]] + word[i + 1:]


def add_noise(text, rate, seed=0):
    rng = random.Random(f"{seed}-{text}")
    words = str(text).split()
    if not words:
        return text
    out = []
    for w in words:
        if rng.random() >= rate:              # each word is corrupted with probability `rate`
            out.append(w)
        elif rng.random() < DROP_SHARE and len(words) > 1:
            continue
        else:
            w2 = _swap_letter(w, rng)
            if w2:
                out.append(w2)
    return " ".join(out) if out else words[0]


if __name__ == "__main__":
    for s in ["i can not breathe and my chest hurts", "ما اقدر اتنفس وصدري يعورني"]:
        print(add_noise(s, 0.1), "|", add_noise(s, 0.2))
