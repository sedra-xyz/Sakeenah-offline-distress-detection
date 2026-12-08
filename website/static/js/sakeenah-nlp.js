/* Sakeenah NLP in the browser.
 *
 * Runs the project's Level 1 phone model (TF-IDF word 1-2-grams + char_wb 2-5-grams, linear SVM)
 * with no internet. It is a line-by-line port of:
 *   src/preprocess.py           -> preprocess()
 *   sklearn TfidfVectorizer     -> vectorize()   (sublinear tf, idf, L2 norm per vectorizer)
 *   src/models.py SklearnText   -> scores = softmax(decision_function)
 *   src/models.py decide()      -> decide()      (distress threshold + "Do you need help?" context)
 * The weights come from results/models/task1_svm.joblib (Task 1) and a Task 2 SVM trained the
 * same way as in run_experiments.py, exported to JSON by tools/export_models.py.
 * Works in the browser (window.SakeenahNLP) and in Node (module.exports) for the parity test.
 */
(function (root) {
  'use strict';

  // ------------------------------------------------------------ preprocess.py
  const W = '[\\p{L}\\p{N}_]';                      // Python's Unicode \w
  const WORD_CONTR = {
    "cannot": "can not", "won't": "will not", "i'm": "i am", "can't": "can not",
    "cant": "can not", "dont": "do not", "doesnt": "does not", "didnt": "did not",
    "isnt": "is not", "im": "i am", "wont": "will not", "havent": "have not",
    "wasnt": "was not", "arent": "are not", "couldnt": "could not", "shouldnt": "should not",
    "wouldnt": "would not", "aint": "is not", "ive": "i have",
  };
  const RE = {
    diac: /[ً-ْٰـ]/g,             // camel_tools dediac_ar (+ tatweel)
    alef: /[إأٱآ]/g,              // normalize_alef_ar
    stretchAr: /([ء-ي])\1{2,}/g,            // تعبااان -> تعبان
    arPunct: /[،؛؟]/g,                 // ، ؛ ؟
    stretch: new RegExp('(' + W + ')\\1{2,}', 'gu'),  // sooooo -> soo
    nt: new RegExp("n't(?!" + W + ')', 'gu'),
    im: new RegExp('(?<!' + W + ")i'm(?!" + W + ')', 'gu'),
    junk: /[^\p{L}\p{N}_\s؀-ۿ]/gu,
    tokens: /[\p{L}\p{N}_]+/gu,
  };

  function normalizeArabic(t) {
    t = t.replace(RE.diac, '');
    t = t.replace(RE.alef, 'ا').replace(/ى/g, 'ي').replace(/ة/g, 'ه');
    t = t.replace(RE.stretchAr, '$1');
    return t.replace(RE.arPunct, ' ');
  }

  function normalizeEnglish(t) {
    t = t.toLowerCase().replace(/’/g, "'");
    t = t.replace(RE.stretch, '$1$1');
    t = t.split("can't").join('can not').split("won't").join('will not');
    t = t.replace(RE.nt, ' not').replace(RE.im, 'i am');
    for (const [suf, rep] of [["'re", ' are'], ["'ve", ' have'], ["'ll", ' will'], ["'d", ' would'], ["'s", ' is']]) {
      t = t.split(suf).join(rep);
    }
    return t.split(/\s+/).filter(Boolean).map((w) => (WORD_CONTR[w] !== undefined ? WORD_CONTR[w] : w)).join(' ');
  }

  function preprocess(text) {
    let t = String(text == null ? '' : text).trim();
    t = normalizeArabic(t);
    t = normalizeEnglish(t);
    t = t.replace(RE.junk, ' ');
    return t.replace(/\s+/g, ' ').trim();
  }

  function isArabic(text) {
    const s = String(text);
    const ar = (s.match(/[؀-ۿ]/g) || []).length;
    return ar > 0.3 * Math.max(1, s.replace(/\s/g, '').length);
  }

  // ------------------------------------------------------------ sklearn TfidfVectorizer
  function wordNgrams(doc, lo, hi) {
    const toks = doc.toLowerCase().match(RE.tokens) || [];
    const out = [];
    for (let n = lo; n <= hi; n++) {
      for (let i = 0; i + n <= toks.length; i++) out.push(toks.slice(i, i + n).join(' '));
    }
    return out;
  }

  function charWbNgrams(doc, lo, hi) {
    const out = [];
    const words = doc.toLowerCase().replace(/\s\s+/g, ' ').split(/\s+/).filter(Boolean);
    for (const word of words) {
      const w = Array.from(' ' + word + ' ');
      const len = w.length;
      for (let n = lo; n <= hi; n++) {
        let off = 0;
        out.push(w.slice(off, off + n).join(''));
        while (off + n < len) { off += 1; out.push(w.slice(off, off + n).join('')); }
        if (off === 0) break;
      }
    }
    return out;
  }

  function vectorize(doc, feat) {
    const grams = feat.analyzer === 'word'
      ? wordNgrams(doc, feat.ngram_range[0], feat.ngram_range[1])
      : charWbNgrams(doc, feat.ngram_range[0], feat.ngram_range[1]);
    const counts = new Map();
    for (const g of grams) if (feat.terms[g]) counts.set(g, (counts.get(g) || 0) + 1);
    let norm = 0;
    const vals = [];
    for (const [g, c] of counts) {
      const v = (1 + Math.log(c)) * feat.terms[g][0];
      vals.push([g, v]);
      norm += v * v;
    }
    norm = Math.sqrt(norm) || 1;
    return vals.map(([g, v]) => [g, v / norm]);
  }

  // ------------------------------------------------------------ model
  function softmax(z) {
    const m = Math.max(...z);
    const e = z.map((v) => Math.exp(v - m));
    const s = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / s);
  }

  function scoreText(model, clean) {
    const z = model.intercept.slice();
    for (const feat of model.features) {
      for (const [g, x] of vectorize(clean, feat)) {
        const row = feat.terms[g];
        for (let k = 0; k < z.length; k++) z[k] += x * row[k + 1];
      }
    }
    return softmax(z);
  }

  // models.py decide(): context restriction, then distress threshold, then argmax of the rest
  function decide(scores, classes, threshold, context, contextLabels) {
    const s = scores.slice();
    if (context === 'help_q') classes.forEach((c, i) => { if (!contextLabels.includes(c)) s[i] = -Infinity; });
    const di = classes.indexOf('distress');
    if (threshold != null && di >= 0 && s[di] >= threshold) return 'distress';
    if (threshold != null && di >= 0 && s.filter(Number.isFinite).length > 1) s[di] = -Infinity;
    let best = 0;
    for (let i = 1; i < s.length; i++) if (s[i] > s[best]) best = i;
    return classes[best];
  }

  // Cascade band for the cloud second opinion. Chosen on the VALIDATION set only (tools/export_models.py):
  // not distress by the threshold, but distress probability >= 0.15 or the winning label below 0.40.
  const UNSURE = { distressFloor: 0.15, minConfidence: 0.40 };

  class Brain {
    constructor(task1, task2) { this.m1 = task1; this.m2 = task2; }

    classify(text, context) {
      const t0 = (typeof performance !== 'undefined' ? performance : Date).now();
      const clean = preprocess(text);
      const p = scoreText(this.m1, clean);
      const cls = this.m1.classes;
      const label = decide(p, cls, this.m1.distress_threshold, context || 'open', this.m1.context_labels);
      const pDistress = p[cls.indexOf('distress')];
      const conf = p[cls.indexOf(label)];
      const unsure = label !== 'distress' && context !== 'help_q' &&
        (pDistress >= UNSURE.distressFloor || conf < UNSURE.minConfidence);
      let symptom = null;
      if (this.m2 && (label === 'distress' || unsure)) symptom = this.symptom(clean, true);
      const ms = (typeof performance !== 'undefined' ? performance : Date).now() - t0;
      return { text, clean, label, conf, pDistress, unsure, symptom, ms,
        scores: Object.fromEntries(cls.map((c, i) => [c, p[i]])) };
    }

    symptom(text, isClean) {
      const clean = isClean ? text : preprocess(text);
      const p = scoreText(this.m2, clean);
      let best = 0;
      for (let i = 1; i < p.length; i++) if (p[i] > p[best]) best = i;
      return this.m2.classes[best];
    }
  }

  const GROUPS = {
    'Breathing difficulty': { en: 'Breathing difficulty', ar: 'صعوبة في التنفس' },
    'Chest or heart pain': { en: 'Chest or heart pain', ar: 'ألم في الصدر أو القلب' },
    'Dizziness or weakness': { en: 'Dizziness or weakness', ar: 'دوخة أو ضعف' },
    'Headache': { en: 'Headache', ar: 'صداع' },
    'Stomach pain': { en: 'Stomach pain', ar: 'ألم في البطن' },
    'Pain or injury': { en: 'Pain or injury', ar: 'ألم أو إصابة' },
    'Other': { en: 'Other', ar: 'أخرى' },
  };

  const api = { preprocess, isArabic, scoreText, decide, Brain, UNSURE, GROUPS,
    _internals: { wordNgrams, charWbNgrams, vectorize } };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.SakeenahNLP = api;
})(typeof self !== 'undefined' ? self : this);
