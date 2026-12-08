/* Hold-to-talk with the browser's speech recognition (Web Speech API), and read-aloud.
 * Speech-to-text is the browser's own service (in Chrome it needs internet); the understanding
 * itself always runs on the phone with the Sakeenah model. Typing and quick phrases always work. */
(function () {
  'use strict';
  const Rec = window.SpeechRecognition || window.webkitSpeechRecognition;

  const Speech = {
    supported: !!Rec,
    rec: null, text: '', cancelled: false,

    /* cb: { partial(text), final(text), error(kind) } kind: 'blocked' | 'network' | 'nothing' | 'other' */
    start(lang, cb) {
      if (!Rec) { cb.error && cb.error('unsupported'); return false; }
      this.stop(true);
      const r = new Rec();
      r.lang = lang === 'ar' ? 'ar-SA' : 'en-US';
      r.interimResults = true; r.continuous = true; r.maxAlternatives = 1;
      this.rec = r; this.text = ''; this.cancelled = false;
      let finals = '';
      r.onresult = (e) => {
        let interim = '';
        for (let i = e.resultIndex; i < e.results.length; i++) {
          if (e.results[i].isFinal) finals += e.results[i][0].transcript + ' ';
          else interim += e.results[i][0].transcript;
        }
        this.text = (finals + interim).trim();
        cb.partial && cb.partial(this.text);
      };
      r.onerror = (e) => {
        const k = e.error === 'not-allowed' || e.error === 'service-not-allowed' ? 'blocked'
          : e.error === 'network' ? 'network' : e.error === 'no-speech' ? 'nothing' : e.error === 'aborted' ? 'aborted' : 'other';
        if (k !== 'aborted') cb.error && cb.error(k);
      };
      r.onend = () => {
        const t = this.text.trim();
        this.rec = null;
        if (!this.cancelled) cb.final && cb.final(t);
      };
      try { r.start(); } catch (e) { cb.error && cb.error('other'); return false; }
      return true;
    },
    stop(cancel) {
      if (!this.rec) return;
      this.cancelled = !!cancel;
      try { this.rec.stop(); } catch (e) { /* already stopped */ }
    },
    async micState() {
      try {
        if (!navigator.permissions) return 'prompt';
        const p = await navigator.permissions.query({ name: 'microphone' });
        return p.state;
      } catch (e) { return 'prompt'; }
    },

    say(text, lang) {
      if (!('speechSynthesis' in window) || !text) return;
      try {
        speechSynthesis.cancel();
        const u = new SpeechSynthesisUtterance(text);
        u.lang = lang === 'ar' ? 'ar-SA' : 'en-US';
        u.rate = 0.92;
        const v = speechSynthesis.getVoices().find((x) => x.lang && x.lang.toLowerCase().startsWith(lang === 'ar' ? 'ar' : 'en'));
        if (v) u.voice = v;
        speechSynthesis.speak(u);
      } catch (e) { /* no voice available */ }
    },
  };
  window.SKSpeech = Speech;
})();
