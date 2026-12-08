/* Shared pieces for every Sakeenah page: icons, logo, language, the live connection
 * (server API when server.py is running, otherwise this browser only), and the conversation engine. */
(function () {
  'use strict';

  // ------------------------------------------------------------ icons (24px grid, 2px round stroke)
  const P = {
    wave: '<path d="M4 10v4M8 7v10M12 4v16M16 8v8M20 10.5v3"/>',
    menu: '<path d="M4 7h16M4 12h16M4 17h16"/>',
    info: '<circle cx="12" cy="12" r="9"/><path d="M12 7.5v5.5"/><circle cx="12" cy="16.3" r=".6" fill="currentColor"/>',
    users: '<circle cx="9" cy="8" r="3.5"/><path d="M2.5 20a6.5 6.5 0 0 1 13 0"/><path d="M16 4.8a3.5 3.5 0 0 1 0 6.4M18 14a6.5 6.5 0 0 1 3.5 6"/>',
    nosignal: '<path d="M5 19v-3M10 19v-6"/><path d="M15 19v-3M20 19v-3" opacity=".4"/><path d="M14.5 4.5l6 6M20.5 4.5l-6 6"/>',
    signal: '<path d="M5 19v-3M10 19v-6M15 19v-9M20 19V5"/>',
    hand: '<path d="M8 13V5.5a1.5 1.5 0 0 1 3 0V11M11 10.5V4a1.5 1.5 0 0 1 3 0v6.5M14 10.5V5.5a1.5 1.5 0 0 1 3 0V14a7 7 0 0 1-7 7h-.6a6 6 0 0 1-4.6-2.2L2.9 15.5a1.6 1.6 0 0 1 2.4-2.1L8 16"/>',
    okcircle: '<circle cx="12" cy="12" r="9"/><path d="M8 12.3l2.8 2.7L16.2 9.5"/>',
    device: '<rect x="6.5" y="2.5" width="11" height="19" rx="2.5"/><path d="M10.5 18.5h3"/>',
    cloud: '<path d="M7 18.5h10.5a4 4 0 0 0 .6-8 6 6 0 0 0-11.6 1.2A3.4 3.4 0 0 0 7 18.5z"/>',
    bell: '<path d="M6 16.5V11a6 6 0 0 1 12 0v5.5l1.5 2h-15z"/><path d="M10 21h4"/>',
    server: '<rect x="3.5" y="4" width="17" height="7" rx="2"/><rect x="3.5" y="13" width="17" height="7" rx="2"/><path d="M7.5 7.5h.01M7.5 16.5h.01"/>',
    arrow: '<path d="M5 12h14M13 6l6 6-6 6"/>',
    globe: '<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3a14 14 0 0 1 0 18M12 3a14 14 0 0 0 0 18"/>',
    mic: '<rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5.5 11a6.5 6.5 0 0 0 13 0"/><path d="M12 17.5V21"/>',
    micoff: '<rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5.5 11a6.5 6.5 0 0 0 13 0"/><path d="M12 17.5V21"/><path d="M4 4l16 16"/>',
    lock: '<rect x="4.5" y="10.5" width="15" height="10" rx="2.5"/><path d="M8 10.5V7.5a4 4 0 0 1 8 0v3"/>',
    check: '<path d="M5 12.5 9.5 17 19 7"/>',
    phone: '<path d="M6.5 3.5h3l1.6 4.4-2.1 1.4a10.5 10.5 0 0 0 5.7 5.7l1.4-2.1 4.4 1.6v3a2 2 0 0 1-2.2 2A16 16 0 0 1 4.5 5.7a2 2 0 0 1 2-2.2z"/>',
    clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3.2 2"/>',
    settings: '<path d="M4 7h9M17 7h3M4 17h3M11 17h9"/><circle cx="15" cy="7" r="2.2"/><circle cx="9" cy="17" r="2.2"/>',
    restart: '<path d="M4.5 12a7.5 7.5 0 1 0 2.2-5.3"/><path d="M4.5 4v4.5H9"/>',
    send: '<path d="M5 12h13"/><path d="M13 6.5 18.5 12 13 17.5"/>',
    close: '<path d="M6 6l12 12M18 6 6 18"/>',
    back: '<path d="M15 6l-6 6 6 6"/>',
    loader: '<path d="M12 3a9 9 0 1 0 9 9"/>',
    speaker: '<path d="M4 9.5h3.5L12 5.5v13l-4.5-4H4z"/><path d="M15.5 9a4 4 0 0 1 0 6M18 6.5a7.5 7.5 0 0 1 0 11"/>',
  };
  function icon(name, size, extra) {
    const s = size ? ` width="${size}" height="${size}"` : '';
    return `<svg class="sk-icon"${s} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"${extra || ''}>${P[name]}</svg>`;
  }
  function logo(size) {
    return `<svg width="${size}" height="${size}" viewBox="0 0 64 64" aria-hidden="true"><circle cx="32" cy="32" r="32" fill="var(--teal)"/><g fill="none" stroke="var(--bronze)" stroke-width="4.2" stroke-linecap="round" stroke-linejoin="round"><path d="M46 27.5v7.5M39.5 21v14M33 25v10"/><path d="M48 35H27.5c-6 0-9 2.6-9 7 0 5.2 5.2 8.4 12 7.4"/></g><path fill="var(--sand)" d="M19 13.5l1.6 3.4 3.4 1.6-3.4 1.6-1.6 3.4-1.6-3.4-3.4-1.6 3.4-1.6z"/></svg>`;
  }
  const HORIZON = '<svg viewBox="0 0 1440 170" preserveAspectRatio="none"><path d="M0 120 C 240 80 420 96 640 110 S 1100 70 1440 96 L1440 170 L0 170 Z" fill="#E9C5A2"/><path d="M0 142 C 300 118 520 132 760 138 S 1180 116 1440 128 L1440 170 L0 170 Z" fill="#D9B48F"/><g fill="#FFF8EE" stroke="#D9B48F" stroke-width="1.5"><path d="M80 132 l22 -22 l22 22 z"/><path d="M132 132 l22 -22 l22 22 z"/><path d="M184 132 l22 -22 l22 22 z"/><path d="M236 132 l22 -22 l22 22 z"/><path d="M900 126 l20 -20 l20 20 z"/><path d="M948 126 l20 -20 l20 20 z"/><path d="M996 126 l20 -20 l20 20 z"/><path d="M1044 126 l20 -20 l20 20 z"/><path d="M1092 126 l20 -20 l20 20 z"/></g><path d="M1300 40 l5 11 l11 5 l-11 5 l-5 11 l-5 -11 l-11 -5 l11 -5 z" fill="#C18652" opacity=".5"/></svg>';

  // ------------------------------------------------------------ small helpers
  const esc = (s) => String(s == null ? '' : s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const arDigits = (s) => String(s).replace(/\d/g, (d) => '٠١٢٣٤٥٦٧٨٩'[d]);
  const store = {
    get(k, d) { try { const v = localStorage.getItem('sk_' + k); return v == null ? d : JSON.parse(v); } catch (e) { return d; } },
    set(k, v) { try { localStorage.setItem('sk_' + k, JSON.stringify(v)); } catch (e) { /* private mode */ } },
  };
  function getLang() {
    const q = new URLSearchParams(location.search).get('lang');
    if (q === 'ar' || q === 'en') { store.set('lang', q); return q; }
    return store.get('lang', (navigator.language || '').startsWith('ar') ? 'ar' : 'en');
  }
  function setLang(l) { store.set('lang', l); }
  function uid() { return Date.now().toString(36) + Math.random().toString(36).slice(2, 8); }
  function clock(iso, lang) {
    const d = new Date(iso);
    const s = String(d.getHours()).padStart(2, '0') + ':' + String(d.getMinutes()).padStart(2, '0');
    return lang === 'ar' ? arDigits(s) : s;
  }
  function ago(iso, lang) {
    const m = Math.round((Date.now() - new Date(iso).getTime()) / 60000);
    if (lang === 'ar') {
      if (m < 1) return 'الآن';
      if (m === 1) return 'قبل دقيقة';
      if (m === 2) return 'قبل دقيقتين';
      if (m < 60) return 'قبل ' + arDigits(m) + (m <= 10 ? ' دقائق' : ' دقيقة');
      return 'الساعة ' + clock(iso, lang);
    }
    if (m < 1) return 'Just now';
    if (m < 60) return m + ' min ago';
    return 'at ' + clock(iso, lang);
  }

  // ------------------------------------------------------------ model loading (with progress)
  async function fetchJSON(url, onProgress) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(url + ' ' + res.status);
    const total = +res.headers.get('Content-Length') || 0;
    if (!res.body || !onProgress) return res.json();
    const reader = res.body.getReader();
    const chunks = []; let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value); got += value.length; onProgress(got, total);
    }
    const buf = new Uint8Array(got); let o = 0;
    for (const c of chunks) { buf.set(c, o); o += c.length; }
    return JSON.parse(new TextDecoder().decode(buf));
  }
  let _brain = null;
  async function loadBrain(onProgress) {
    if (_brain) return _brain;
    const sizes = [0, 0], totals = [1558320, 604641];
    const prog = (i) => (got, total) => { sizes[i] = got; if (total) totals[i] = total; onProgress && onProgress(sizes[0] + sizes[1], totals[0] + totals[1]); };
    const [m1, m2] = await Promise.all([fetchJSON('models/task1_svm.json', prog(0)), fetchJSON('models/task2_svm.json', prog(1))]);
    _brain = new window.SakeenahNLP.Brain(m1, m2);
    return _brain;
  }

  // ------------------------------------------------------------ live connection
  // "server" when server.py answers (alerts reach the leader dashboard on any device);
  // "local" when the pages are opened without the server (alerts stay in this browser).
  const Live = {
    mode: 'local', cloud: false, level2ok: false, campaign: null, lastOk: 0, listeners: new Set(),
    bc: ('BroadcastChannel' in window) ? new BroadcastChannel('sakeenah') : null,
    DEFAULT_CAMPAIGN: { code: 'NOOR-3', name_en: 'Al-Noor Hajj Campaign', name_ar: 'حملة النور للحج', group_en: 'Group 3', group_ar: 'المجموعة ٣',
      place_en: 'Mina camp 47', place_ar: 'مخيم منى ٤٧', leader_en: 'Abu Salem', leader_ar: 'أبو سالم', phone: '050 000 0000', sample: true },

    async api(path, opts, timeout) {
      const ctl = new AbortController();
      const t = setTimeout(() => ctl.abort(), timeout || 4000);
      try {
        const r = await fetch('api/' + path, Object.assign({ signal: ctl.signal, headers: { 'Content-Type': 'application/json' } }, opts || {}));
        if (!r.ok) { const e = new Error('HTTP ' + r.status); e.status = r.status; throw e; }
        this.lastOk = Date.now();
        return await r.json();
      } finally { clearTimeout(t); }
    },
    async init() {
      try {
        const h = await this.api('health', null, 2500);
        this.mode = 'server'; this.cloud = !!h.cloud; this.level2ok = !!h.level2; this.campaign = h.campaign;
      } catch (e) { this.mode = 'local'; this.cloud = false; this.level2ok = false; this.campaign = this.DEFAULT_CAMPAIGN; }
      if (this.bc) this.bc.onmessage = () => this.emit();
      window.addEventListener('storage', (e) => { if (e.key && e.key.startsWith('sk_live_')) this.emit(); });
      return this;
    },
    on(fn) { this.listeners.add(fn); return () => this.listeners.delete(fn); },
    emit() { this.listeners.forEach((f) => f()); },
    online() { return navigator.onLine && (this.mode === 'local' || Date.now() - this.lastOk < 25000); },
    async ping() {
      if (this.mode !== 'server') return navigator.onLine;
      try { const h = await this.api('health', null, 2500); this.cloud = !!h.cloud; this.level2ok = !!h.level2; return true; } catch (e) { this.lastOk = 0; return false; }
    },
    _local(k, d) { return store.get('live_' + k, d); },
    _setLocal(k, v) { store.set('live_' + k, v); if (this.bc) this.bc.postMessage(k); },

    async listAlerts() {
      if (this.mode === 'server') return (await this.api('alerts')).alerts;
      return this._local('alerts', []);
    },
    async postAlert(a) {
      if (this.mode === 'server') return (await this.api('alerts', { method: 'POST', body: JSON.stringify(a) })).alert;
      const list = this._local('alerts', []).filter((x) => x.id !== a.id);
      const saved = Object.assign({}, a, { status: 'received', received: new Date().toISOString() });
      list.unshift(saved); this._setLocal('alerts', list); return saved;
    },
    async markHandled(id) {
      if (this.mode === 'server') return this.api('alerts/' + encodeURIComponent(id) + '/handled', { method: 'POST', body: '{}' });
      const list = this._local('alerts', []).map((x) => x.id === id ? Object.assign({}, x, { status: 'handled', handled: new Date().toISOString() }) : x);
      this._setLocal('alerts', list);
    },
    async heartbeat(p) {
      if (this.mode === 'server') return this.api('pilgrims', { method: 'POST', body: JSON.stringify(p) });
      const list = this._local('pilgrims', []).filter((x) => x.id !== p.id);
      list.push(Object.assign({}, p, { seen: new Date().toISOString() })); this._setLocal('pilgrims', list);
    },
    async listPilgrims() {
      if (this.mode === 'server') return (await this.api('pilgrims')).pilgrims;
      return this._local('pilgrims', []);
    },
    // Level 2: Llama on the camp server (Ollama). Works without internet; shown for comparison only.
    async level2(text, context) {
      if (this.mode !== 'server' || !this.level2ok) return null;
      try { return await this.api('level2', { method: 'POST', body: JSON.stringify({ text, context }) }, 65000); }
      catch (e) { return null; }
    },
    // Level 3: Gemini second opinion, only through the server (the key never reaches the browser)
    async secondOpinion(text, context) {
      if (this.mode !== 'server' || !this.cloud || !this.online()) return null;
      try { return await this.api('second-opinion', { method: 'POST', body: JSON.stringify({ text, context }) }, 12000); }
      catch (e) { return null; }
    },
  };

  // ------------------------------------------------------------ conversation engine
  const R = {
    en: {
      hello: (n) => `Peace be upon you${n ? ', ' + n : ''}. I'm here with you. Tell me how you feel.`,
      ask: () => 'Do you need help?',
      sent: () => 'Your campaign has been told. Stay where you are, someone is coming to you.',
      saved: () => "There's no signal right now. Your request is saved and will send by itself when the signal returns. Stay where you are.",
      back: (n, l) => `The signal is back. ${l} has your message.`,
      fine: () => "Alright. I'm here with you.",
      chat: () => "I'm here with you.",
      q: (n, l) => `${l}, your campaign leader, can help with that. Tell me if you feel unwell.`,
      hand: (n, l) => `${l} has seen your request.`,
      yes: () => 'Yes, I need help', no: () => "No, I'm fine",
    },
    ar: {
      hello: (n) => `السلام عليكم${n ? ' يا ' + n : ''}. أنا معك، قل لي كيف حالك.`,
      ask: () => 'تحتاج مساعدة؟',
      sent: () => 'تم إبلاغ الحملة. خلك مكانك، أحد جاي لك.',
      saved: () => 'ما في شبكة الحين. طلبك محفوظ وبيوصل لحاله أول ما ترجع الشبكة. خلك مكانك.',
      back: (n, l) => `رجعت الشبكة. ${l} وصلته رسالتك.`,
      fine: () => 'تمام، أنا معك.',
      chat: () => 'أنا معك.',
      q: (n, l) => `${l} مشرف حملتك يقدر يساعدك بهذا. قل لي إذا تعبت.`,
      hand: (n, l) => `${l} شاف طلبك.`,
      yes: () => 'نعم، أحتاج مساعدة', no: () => 'لا، أنا بخير',
    },
  };

  class Conversation {
    /* opts: brain, uiLang(), names() -> {pilgrim:{en,ar}, leader:{en,ar}}, online(), cloud(text, ctx),
             deliver(alert) -> 'sent' | 'saved', onChange() */
    constructor(opts) { this.o = opts; this.reset(); }
    reset() {
      this.msgs = [{ who: 's', key: 'hello', lng: null, label: 'greeting', why: '' }];
      this.asking = false; this.pend = null; this.busy = false; this.lastAlert = null;
    }
    name(kind, lng) { const n = this.o.names()[kind]; return (n && (n[lng] || n.en)) || ''; }
    text(m) {
      const lng = m.lng || this.o.uiLang();
      return m.who === 'p' ? m.text : R[lng][m.key](this.name('pilgrim', lng), this.name('leader', lng));
    }
    say(key, lng, label, why, alert) { this.msgs.push({ who: 's', key, lng, label, why, alert: !!alert }); }
    langOf(text) { return window.SakeenahNLP.isArabic(text) ? 'ar' : (/[a-z]/i.test(text) ? 'en' : this.o.uiLang()); }

    async send(text) {
      text = String(text || '').trim();
      if (!text || this.busy) return null;
      const lng = this.langOf(text);
      this.msgs.push({ who: 'p', text, lng });
      const ctx = this.asking ? 'help_q' : 'open';
      const r = this.o.brain.classify(text, ctx);
      const c = ' · ' + r.conf.toFixed(2);
      let result = r;
      if (this.asking) {
        if (r.label === 'no') { this.say('fine', lng, 'no', c + ' · on phone'); this.asking = false; this.pend = null; }
        else {
          const p = r.label === 'distress' ? { quote: text, lng, symptom: r.symptom } : this.pend;
          await this.alert(p, lng, r.label + c + ' · on phone');
        }
      } else if (r.label === 'distress') {
        this.ask(text, lng, r.symptom, 'distress', c + ' · on phone');
      } else if (r.unsure) {
        const base = r.label + c + ' on phone';
        if (this.o.online()) {
          this.busy = true; this.o.onChange();
          const cl = await this.o.cloud(text, 'open');
          this.busy = false;
          result = Object.assign({}, r, { cloud: cl });
          if (cl && cl.type === 'distress') this.ask(text, lng, cl.symptom || r.symptom, 'unsure', base + ' → cloud: distress');
          else if (cl) this.reply(cl.type, lng, 'unsure', base + ' → cloud: ' + cl.type);
          else this.ask(text, lng, r.symptom, 'unsure', base + ' → cloud not reached · ask anyway');
        } else this.ask(text, lng, r.symptom, 'unsure', base + ' · offline → ask anyway');
      } else this.reply(r.label, lng, r.label, c + ' · on phone');
      this.o.onChange();
      return result;
    }
    reply(label, lng, tag, why) {
      this.say(label === 'question' ? 'q' : label === 'no' ? 'fine' : 'chat', lng, tag, why);
    }
    ask(quote, lng, symptom, tag, why) {
      this.say('ask', lng, tag, why, true);
      this.asking = true; this.pend = { quote, lng, symptom };
    }
    async answer(yes) {
      if (!this.asking || this.busy) return;
      const lng = (this.pend && this.pend.lng) || this.o.uiLang();
      this.msgs.push({ who: 'p', text: R[lng][yes ? 'yes' : 'no'](), lng });
      if (yes) await this.alert(this.pend, lng, 'yes · button');
      else { this.say('fine', lng, 'no', ' · button'); this.asking = false; this.pend = null; }
      this.o.onChange();
    }
    async alert(p, lng, why) {
      p = p || { quote: '', lng, symptom: 'Other' };
      const a = { id: uid(), quote: p.quote, lang: p.lng || lng, symptom: p.symptom || 'Other', created: new Date().toISOString() };
      this.asking = false; this.pend = null; this.busy = true; this.o.onChange();
      const how = await this.o.deliver(a);
      this.busy = false;
      a.delivery = how; this.lastAlert = a;
      this.say(how === 'sent' ? 'sent' : 'saved', lng, 'alert', ' ' + why + (how === 'sent' ? ' · sent now' : ' · queued offline'));
      return a;
    }
  }

  window.SK = { icon, logo, HORIZON, esc, arDigits, store, getLang, setLang, uid, clock, ago, loadBrain, Live, Conversation, R };
})();
