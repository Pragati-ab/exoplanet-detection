/* ------------------------------------------------------------------
   TransitLens – app shell: router, intro, pages.
   Vanilla JS, no build step. Pages are small objects:
   { stage(), html(), mount(root), unmount() }
------------------------------------------------------------------- */
(function () {
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const view = $('#view'), overlay = $('#overlay');
  const seedOf = id => { let h = 0; for (const c of String(id)) h = (h * 31 + c.charCodeAt(0)) % 997; return 1 + h / 100; };
  const rgb = a => `rgb(${a.map(v => Math.round(Math.min(1, v) * 255)).join(',')})`;
  const orb = t => { const ty = TL.types[t.type]; return `radial-gradient(circle at 30% 28%,${rgb(ty.A)},${rgb(ty.B)} 78%)`; };
  const badge = t => { const s = TL.status[t.status] || TL.status.NA; return `<span class="badge ${s.cls}">${s.short}</span>`; };
  const arrow = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M7 17L17 7M8 7h9v9"/></svg>';
  const fmt = n => n == null || !isFinite(n) ? '—' : n.toLocaleString('en-US');
  const num = (v, d) => v == null || !isFinite(v) ? '—' : (+v).toFixed(d);
  const info = () => TL.info || {};
  const ticPage = t => '#/warp?tic=' + encodeURIComponent(t);
  let toastT;
  function toast(msg) { const t = $('#toast'); t.textContent = msg; t.classList.add('show'); clearTimeout(toastT); toastT = setTimeout(() => t.classList.remove('show'), 3200); }

  function setStageDefaults() {
    Stage.set({ op: 1, sop: 1, ringOp: 1, dim: 0, tilt: -.32 });
    Stage.autoPhase = true;
  }

  /* ================================================================
     HOME
  ================================================================ */
  const Home = {
    stage() {
      setStageDefaults();
      Stage.set({ x: .77, y: .5, r: .37, sx: .5, sy: .2, star: [.62, .74, 1] });
      Stage.setType('superE', 1.3);
    },
    async load() {
      try { await TL.api.model(); } catch (e) { Home.err = e.message; return; }
      Home.err = null;
    },
    html(args) {
      const m = info(), cat = m.catalogue || {};
      return `<section class="home page-in ${args[0] === 'paths' ? 'paths' : ''}" id="home">
        <div class="hero">
          <span class="chip"><span class="dot"></span>${Home.err ? 'Server not reachable' : 'TESS SPOC 2-min · live analysis'}</span>
          <h1 class="disp">Explore.<br>Vet.<br><span class="grad-t">Discover.</span></h1>
          <p class="lede">TransitLens measures transit signals in TESS light curves and tells you how planet-like they look — with the evidence behind every score.</p>
          <div class="cta">
            <button class="btn primary" id="begin">Begin exploration ${arrow}</button>
            <button class="btn ghost" id="how">How it works ▷</button>
          </div>
        </div>
        <div class="stats glass">
          <div class="s"><b>${fmt(m.n_train)}</b><span>Training signals</span></div>
          <div class="s"><b>${fmt(cat.trained_stars)}</b><span>Training stars</span></div>
          <div class="s"><b>${num((m.metrics || {}).blind_holdout_auc, 3)}</b><span>Hold-out AUC</span></div>
          <div class="s"><b>${fmt(m.n_features)}</b><span>Features / signal</span></div>
        </div>
        <div class="pathwrap">
          <h2>Choose your path</h2>
          <p class="lede">Three ways in. Pick whichever matches what you have in hand.</p>
          <div class="paths-row">
            <a class="pcard glass" href="#/explore" style="--art:url(../assets/img/landscape.jpg);--pos:70% 60%">
              <span class="num">01</span><span class="go">${arrow}</span>
              <h3>Explore</h3><p>Don't know a TIC ID? Browse known planets, candidates and curated stars.</p>
              <div class="tags"><span>Known planets</span><span>Candidates</span><span>Curated stars</span></div>
            </a>
            <a class="pcard glass" href="#/search" style="--art:url(../assets/img/intro-last.jpg);--pos:8% 24%">
              <span class="num">02</span><span class="go">${arrow}</span>
              <h3>Search a target</h3><p>Already know what you want? Look it up directly.</p>
              <div class="tags"><span>Star name</span><span>TOI number</span><span>TIC ID</span></div>
            </a>
            <a class="pcard glass" href="#/search/tic">
              <span class="num">03</span><span class="go">${arrow}</span>
              <div class="dipart"><svg viewBox="0 0 300 90"><path d="M0 30 H110 C125 30 128 62 150 62 C172 62 175 30 190 30 H300" fill="none" stroke="url(#dg)" stroke-width="2.4" stroke-linecap="round"/><defs><linearGradient id="dg" x1="0" x2="1"><stop offset="0" stop-color="#6b7cff"/><stop offset=".5" stop-color="#ffb35c"/><stop offset="1" stop-color="#a98bff"/></linearGradient></defs></svg></div>
              <h3>Analyze any star</h3><p>Enter a TIC ID. TransitLens downloads the light curve, searches it and vets every signal.</p>
              <div class="tags"><span>TIC ID</span><span>BLS search</span><span>Vetting</span></div>
            </a>
          </div>
        </div>
      </section>`;
    },
    mount() {
      if (Home.err) toast(Home.err);
      const h = $('#home');
      $('#begin').onclick = () => { h.classList.add('paths'); Stage.set({ x: .86, y: .62, r: .3 }); };
      $('#how').onclick = () => openLearn();
      if (h.classList.contains('paths')) Stage.set({ x: .86, y: .62, r: .3 });
    }
  };

  /* ================================================================
     EXPLORE (categories + gallery)
  ================================================================ */
  const CATS = {
    known:      { title: 'Known exoplanets',   blurb: 'Confirmed and known planets from the TOI catalogue, most of them in the sample TransitLens learned from.', count: () => fmt((info().catalogue || {}).known) + ' known planets', g: 'rgba(143,232,180,.55)', orb: ['#8fe8b4', '#1d5a46'] },
    candidates: { title: 'Planet candidates',  blurb: 'Unresolved TESS Objects of Interest. This is where a second opinion helps most.', count: () => fmt((info().catalogue || {}).candidates) + ' unresolved TOIs', g: 'rgba(169,139,255,.6)', orb: ['#c4a8ff', '#3a2a8a'] },
    stars:      { title: 'Interesting stars',  blurb: 'Lists built from the catalogue: faint stars, long periods, shallow transits and rejected signals.', count: () => ((info().catalogue || {}).collections || []).length + ' lists', g: 'rgba(255,179,92,.55)', orb: ['#ffd9a0', '#a8531c'] }
  };

  const Explore = {
    async load() { try { await TL.api.model(); Explore.err = null; } catch (e) { Explore.err = e.message; } },
    stage(args) {
      setStageDefaults();
      if (!args[0]) { Stage.set({ x: .84, y: .66, r: .3, sx: .56, sy: .22, star: [.62, .74, 1] }); Stage.setType('violet', 2.1); }
      else { Stage.set({ x: .73, y: .36, r: .24, sx: .5, sy: .12 }); }
    },
    html(args) {
      const key = args[0];
      if (!key) {
        return `<section class="page-in">
          <a class="back" href="#/home/paths">← Back</a>
          <div class="pagehead"><span class="eyebrow">Path 01</span><h1 class="disp">What would you like to explore?</h1><p class="lede">No TIC ID needed. Pick a category and choose a target from the list.</p></div>
          ${Explore.err ? `<div class="glass empty sugg">${esc(Explore.err)}</div>` : ''}
          <div class="cats">${Object.entries(CATS).map(([k, c]) => `
            <a class="cat glass" href="#/explore/${k}">
              <div class="orb" style="--g:${c.g};background:radial-gradient(circle at 30% 28%,${c.orb[0]},${c.orb[1]})"></div>
              <h3>${c.title}</h3><p>${c.blurb}</p><div class="count">${Explore.err ? '' : c.count()}</div>
            </a>`).join('')}
          </div></section>`;
      }
      const c = CATS[key] || CATS.known;
      return `<section class="page-in">
        <a class="back" href="#/explore">← Categories</a>
        <div class="gallery">
          <aside class="glist glass">
            <span class="eyebrow">${c.title}</span><h2>Pick a target</h2>
            <p class="sub">${key === 'known' ? 'Planets in the TOI catalogue.' : key === 'stars' ? 'Lists built from the TOI catalogue.' : 'Unresolved TOIs from the catalogue.'}</p>
            <div class="filters" id="filters"></div>
            <div class="items" id="items"></div>
          </aside>
          <div></div>
        </div>
        <div class="prev glass" id="prev"></div>
      </section>`;
    },
    mount(root, args) {
      const key = args[0]; if (!key) return;
      const lists = (info().catalogue || {}).collections || [];
      let rows = [], total = 0, sel = null, flt = 'all', loading = false, err = null;
      const FILT = key === 'known'
        ? [['all', 'All', () => true], ['new', 'Not in training', t => !t.inTraining], ['tr', 'In training', t => t.inTraining]]
        : key === 'candidates'
        ? [['all', 'All', () => true], ['short', 'Period < 5 d', t => t.period < 5], ['long', 'Period ≥ 5 d', t => t.period >= 5]]
        : lists.map(c => [c.id, c.label + ' (' + fmt(c.count) + ')', () => true]);
      if (key === 'stars' && lists.length) flt = lists[0].id;
      const fb = $('#filters'), items = $('#items'), prev = $('#prev');
      const query = (offset) => key === 'stars' ? { collection: flt, limit: 60, offset } : { category: key === 'known' ? 'known' : 'candidates', limit: 60, offset };
      async function fetchRows(more) {
        loading = true; err = null; draw();
        try {
          const r = await TL.api.toi(query(more ? rows.length : 0));
          total = r.total; rows = (more ? rows : []).concat(r.items.map(TL.fromToi));
        } catch (e) { err = e.message; }
        loading = false; draw();
      }
      function chips() { fb.innerHTML = FILT.map(f => `<button class="fchip ${f[0] === flt ? 'on' : ''}" data-f="${f[0]}">${f[1]}</button>`).join(''); }
      function draw() {
        chips();
        const fn = (FILT.find(f => f[0] === flt) || FILT[0])[2];
        const list = rows.filter(fn);
        if (!list.includes(sel)) sel = list[0] || null;
        const more = rows.length < total ? `<button class="fchip" id="more" style="margin:8px 0">${loading ? 'Loading…' : 'Show more (' + fmt(total - rows.length) + ' left)'}</button>` : '';
        items.innerHTML = err ? `<p class="small" style="padding:10px">${esc(err)}</p>` : list.length ? list.map(t => `
          <button class="item ${t === sel ? 'sel' : ''}" data-id="${esc(t.toi)}">
            <span class="mini" style="background:${orb(t)}"></span>
            <span><b>${t.toiLabel}</b><small>${t.ticLabel} · P ${num(t.period, 3)} d</small></span>
            ${badge(t)}
          </button>`).join('') + more : loading ? '<p class="small" style="padding:10px">Loading…</p>' : '<p class="small" style="padding:10px">Nothing in this list' + (more ? ' among the rows loaded so far.' : '.') + '</p>' + more;
        preview();
      }
      function preview() {
        if (!sel) { prev.style.display = 'none'; return; }
        prev.style.display = '';
        const t = sel;
        Stage.setType(t.type, seedOf(t.toi)); Stage.set({ star: Stage.starColor(t.teff || 5600) });
        prev.innerHTML = `<div class="k">Target</div><h3>${t.toiLabel}</h3>
          <div class="mono small">${t.ticLabel} · ${TL.types[t.type].label}</div>
          <div class="rows">
            <div><span>Period</span><b>${num(t.period, 3)} d</b></div><div><span>Depth</span><b>${fmt(t.depth)} ppm</b></div>
            <div><span>Tmag</span><b>${num(t.tmag, 1)}</b></div><div><span>Duration</span><b>${num(t.dur, 1)} h</b></div>
          </div>
          <button class="btn grad" id="go" style="width:100%;justify-content:center">Analyze target ${arrow}</button>
          ${t.inTraining ? '<p class="note">In the training sample – not an independent test.</p>' : '<p class="note">Illustrative planet, coloured by estimated size.</p>'}`;
        $('#go').onclick = () => location.hash = ticPage(t.tic);
      }
      fb.onclick = e => { const b = e.target.closest('[data-f]'); if (!b) return; flt = b.dataset.f; if (key === 'stars') { rows = []; sel = null; fetchRows(false); } else draw(); };
      items.onclick = e => {
        if (e.target.closest('#more')) { if (!loading) fetchRows(true); return; }
        const b = e.target.closest('.item'); if (b) { sel = rows.find(r => r.toi === b.dataset.id) || sel; $$('.item', items).forEach(i => i.classList.toggle('sel', i === b)); preview(); }
      };
      fetchRows(false);
    }
  };

  /* ================================================================
     SEARCH
  ================================================================ */
  const Search = {
    stage() { setStageDefaults(); Stage.set({ op: 0, ringOp: 0, sx: .86, sy: .16, sop: .55, star: [.62, .74, 1] }); },
    noPlanet: true,
    html() {
      return `<section class="center page-in">
        <div class="pagehead"><span class="eyebrow">Path 02</span><h1 class="disp">Find a target</h1><p class="lede" style="margin:0 auto">Search by TOI number or TIC ID.</p></div>
        <div class="seg" id="seg"><button data-m="toi" class="on">TOI number</button><button data-m="tic">TIC ID</button></div>
        <div class="sbar glass"><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#9199c2" stroke-width="1.8" stroke-linecap="round"><circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/></svg>
          <input id="q" autocomplete="off" spellcheck="false" placeholder="" aria-label="Search"></div>
        <p class="hint" id="hint"></p>
        <div id="res"></div>
      </section>`;
    },
    mount(root, args) {
      const MODES = {
        toi: ['e.g. 566.01', 'A TOI number finds the star and its catalogue period, depth and duration.'],
        tic: ['e.g. 1133072', 'Any TESS Input Catalog ID with SPOC 2-minute data. It does not have to be a TOI.']
      };
      let mode = args[0] === 'tic' ? 'tic' : 'toi', seq = 0, hits = [], timer;
      const q = $('#q'), res = $('#res');
      const ticOf = v => { const d = v.replace(/^tic[\s-]*/i, '').trim(); return /^\d{1,10}$/.test(d) ? d : null; };
      function setMode(m) { mode = m; $$('#seg button').forEach(b => b.classList.toggle('on', b.dataset.m === m)); q.placeholder = MODES[m][0]; $('#hint').textContent = MODES[m][1]; render(); }
      function row(t) { return `<button class="item" style="width:100%" data-id="${esc(t.toi || '')}" data-tic="${esc(t.tic)}"><span class="mini" style="background:${orb(t)}"></span><span><b>${t.toi ? t.toiLabel : t.ticLabel}</b><small>${t.toi ? t.ticLabel + ' · P ' + num(t.period, 3) + ' d' : 'Analyze this star directly'}</small></span>${badge(t)}</button>`; }
      async function render() {
        const v = q.value.trim(), my = ++seq;
        if (!v) { res.innerHTML = ''; hits = []; return; }
        const tic = mode === 'tic' ? ticOf(v) : null;
        let found = [], failed = null;
        try { found = (await TL.api.toi({ q: mode === 'tic' ? 'TIC ' + (tic || v) : v, limit: 20 })).items.map(TL.fromToi); }
        catch (e) { failed = e.message; }
        if (my !== seq) return;
        hits = found;
        const direct = tic && !found.some(t => t.tic === tic) ? [TL.fromToi({ tic: +tic, toi: '', disposition: 'NA', in_training: false })] : [];
        direct.forEach(t => { t.toi = ''; t.type = 'neptune'; });
        const all = direct.concat(found);
        if (!all.length) { res.innerHTML = `<div class="glass empty sugg">${failed ? esc(failed) : 'No TOI matching “' + esc(v) + '”. ' + (mode === 'toi' ? 'To analyze a star that is not a TOI, use the TIC ID tab.' : 'Enter the TIC ID as a whole number.')}</div>`; return; }
        res.innerHTML = `<div class="glass sugg">${all.map(row).join('')}</div>`;
      }
      function pick(b) {
        const tic = b.dataset.tic, t = hits.find(h => h.tic === tic && h.toi === b.dataset.id) || { tic, ticLabel: 'TIC ' + tic, toi: '', status: 'NA' };
        const cat = t.toi
          ? `<div class="f"><span>Tmag · Teff</span><b>${num(t.tmag, 1)} · ${t.teff ? fmt(Math.round(t.teff)) + ' K' : '—'}</b></div><div class="f"><span>Catalogue ephemeris</span><b>P ${num(t.period, 3)} d · ${num(t.dur, 1)} h</b></div>`
          : '<div class="f"><span>Catalogue</span><b>Not a TOI – the signal is searched blind</b></div>';
        res.innerHTML = `<div class="glass tpanel"><h3>${t.toi ? t.toiLabel : t.ticLabel}</h3>
          <div class="f"><span>TIC ID</span><b>${esc(tic)}</b></div>${cat}
          <div class="f"><span>Data</span><b>SPOC 2-min · all available sectors</b></div><div class="f"><span>Status</span>${badge(t)}</div>
          <div class="act"><span class="small">The light curve is downloaded and searched when you continue. This can take a few minutes.</span><button class="btn grad" id="go">Analyze target ${arrow}</button></div></div>`;
        $('#go').onclick = () => location.hash = ticPage(tic);
      }
      $('#seg').onclick = e => { const b = e.target.closest('button'); if (b) setMode(b.dataset.m); };
      q.oninput = () => { clearTimeout(timer); timer = setTimeout(render, 250); };
      res.onclick = e => { const b = e.target.closest('.item'); if (b) pick(b); };
      q.onkeydown = e => { if (e.key === 'Enter') { clearTimeout(timer); render().then(() => { const b = $('.item', res); if (b) pick(b); }); } };
      setMode(mode); q.focus();
    }
  };

  /* ================================================================
     WARP (processing)
  ================================================================ */
  const STEPS = ['Locating target', 'Downloading light curve', 'Cleaning & detrending', 'Searching for transits', 'Scoring and vetting', 'Preparing your analysis'];
  const STAGE_STEP = { queued: 0, download: 1, clean: 2, stellar: 2, search: 3, score: 4 };
  const Warp = {
    stage() { Stage.set({ op: 0, ringOp: 0, sop: 0 }); },
    html() { return ''; },
    mount(root, args, q) {
      const w = $('#warp'), v = $('video', w), ul = $('#steps'), bar = $('#wbar');
      document.body.classList.add('is-warp');
      w.classList.add('on'); v.currentTime = 0; v.play().catch(() => { });
      ul.innerHTML = STEPS.map(s => `<li><span class="ic"></span>${s}</li>`).join('');
      const lis = $$('li', ul); let dead = false, shown = -1;
      const show = i => { if (i === shown) return; shown = i; lis.forEach((li, k) => li.className = k < i ? 'done' : k === i ? 'run' : ''); bar.style.width = ((i + .6) / lis.length * 100) + '%'; };
      const fail = msg => {
        dead = true; $('h2', w).textContent = 'The analysis did not finish';
        ul.innerHTML = `<li class="warp-err">${esc(msg)}</li>`; bar.style.width = '0';
        const a = document.createElement('a'); a.className = 'btn ghost'; a.href = '#/search/tic'; a.textContent = 'Back to search'; ul.after(a);
      };
      (async function run() {
        try {
          show(0);
          let job = q.get('job') ? await TL.api.job(q.get('job')) : await TL.api.submit(q.get('tic'));
          while (!dead && job.status !== 'done' && job.status !== 'failed') {
            show(STAGE_STEP[job.status === 'queued' ? 'queued' : job.stage] ?? 3);
            await new Promise(r => setTimeout(r, 1500));
            if (dead) return;
            job = await TL.api.job(job.id);
          }
          if (dead) return;
          if (job.status === 'failed') return fail(job.error || 'The analysis failed.');
          show(5); bar.style.width = '100%'; $('#bloom').classList.add('go');
          setTimeout(() => { if (!dead) location.replace('#/analysis/' + job.id); }, 700);
        } catch (e) { if (!dead) fail(e.message); }
      })();
      Warp._off = () => { dead = true; };
    },
    unmount() {
      if (Warp._off) Warp._off();
      $$('#warp .warp-ui > a.btn').forEach(a => a.remove()); setTimeout(() => { const h = $('#warp h2'); if (h) h.textContent = 'Jumping to target'; }, 400);
      setTimeout(() => { $('#warp').classList.remove('on'); document.body.classList.remove('is-warp'); $('#warp video').pause(); }, 350);
      setTimeout(() => $('#bloom').classList.remove('go'), 1700);
    }
  };

  /* ================================================================
     ANALYSIS
  ================================================================ */
  let anHooks = [];
  const secLabel = n => n + ' sector' + (n === 1 ? '' : 's');
  const Analysis = {
    cur: null,
    /* fetch the finished job (and the TOIs on the star) before the page is drawn */
    async load(args) {
      const id = args[0]; if (!id) throw new Error('No analysis selected.');
      let job = TL.jobs && TL.jobs[id];
      if (!job) { job = await TL.api.job(id); (TL.jobs = TL.jobs || {})[id] = job; }
      if (job.status === 'queued' || job.status === 'running') { location.replace('#/warp?job=' + id); return 'redirect'; }
      if (job.status === 'failed') throw new Error(job.error || 'The analysis failed.');
      try { await TL.api.model(); } catch (e) { /* thresholds are optional */ }
      let rows = [];
      try { rows = (await TL.api.toi({ q: 'TIC ' + job.tic_id, limit: 20 })).items.map(TL.fromToi); } catch (e) { /* catalogue is optional */ }
      const cands = job.report.candidates || [];
      if (!cands.length) { Analysis.cur = { job, none: true }; return; }
      const i = Math.min(Math.max((parseInt(args[1], 10) || 1) - 1, 0), cands.length - 1);
      const t = TL.fromReport(job, i, rows);
      Analysis.cur = { job, i, t, lc: Charts.fromReport(job, cands[i]), rows };
    },
    resolve() { return Analysis.cur.t; },
    stage() {
      const c = Analysis.cur; setStageDefaults();
      if (c.none) { Stage.set({ op: 0, ringOp: 0, sx: .86, sy: .16, sop: .55, star: [.62, .74, 1] }); return; }
      const t = c.t;
      if (innerWidth < 1000) Stage.set({ x: .8, y: .17, r: .15, sx: .5, sy: .08, tilt: -.3 });
      else Stage.set({ x: .75, y: .38, r: .285, sx: .56, sy: .16, tilt: -.3 });
      Stage.set({ star: Stage.starColor(t.teff) });
      Stage.setType(t.type, seedOf(t.tic + '.' + t.rank)); Stage.autoPhase = false;
    },
    html() {
      const c = Analysis.cur, job = c.job, rep = job.report;
      if (c.none) {
        return `<section class="center page-in"><div class="pagehead"><span class="eyebrow">TIC ${job.tic_id}</span><h1 class="disp">No transit signal found</h1>
          <p class="lede" style="margin:0 auto">${secLabel(rep.n_sectors)} of SPOC 2-min data were searched and nothing stood out as a repeating dip.</p></div>
          <div class="glass sugg" style="text-align:left">${(rep.notes || []).map(n => `<p class="small">${esc(n)}</p>`).join('') || '<p class="small">Try another star.</p>'}</div>
          <div class="cta" style="justify-content:center;margin-top:18px"><button class="btn ghost" id="report">Generate report</button><a class="btn ghost" href="#/search/tic">Another target</a></div></section>`;
      }
      const t = c.t, cand = t.cand, p = t.prob, n = rep.candidates.length;
      const st = t.match ? TL.status[t.status].label : t.otherTois ? 'Not matching a catalogued TOI' : 'No TOI on this star';
      const verdict = p == null ? 'Not scored' : p >= .7 ? 'Resembles known planets' : p >= .4 ? 'Uncertain' : 'Resembles false positives';
      const ev = TL.evidence(cand), checks = TL.allChecks(cand);
      const cav = TL.caveats(cand, rep.notes);
      if (cand.possible_alias_of) cav.unshift({ ok: false, text: `This period is ${cand.alias_ratio ? (+cand.alias_ratio).toFixed(2) + '× ' : 'a multiple or fraction of '}the period of signal ${cand.possible_alias_of}, so it may be an alias of it.` });
      cav.push({ ok: true, text: t.inTraining ? 'This star is in the training sample, so its score is not an independent test.' : 'TransitLens found this signal by searching the light curve blind. The catalogue period is not an input to the score.' });
      const title = t.match ? 'TOI-' + t.match.toi : 'TIC ' + job.tic_id;
      const sig = n > 1 ? `<div class="pill" id="sigp" style="margin-top:14px">${rep.candidates.map((x, k) => `<button class="${k === c.i ? 'on' : ''}" data-k="${k + 1}">Signal ${k + 1}</button>`).join('')}</div>` : '';
      const fx = cand.explanation && cand.explanation.effects && cand.explanation.effects.length ? cand.explanation : null;
      const maxFx = fx ? Math.max(...fx.effects.map(e => Math.abs(e.effect)), .01) : 1;
      const ops = TL.operating();
      return `<section class="an page-in">
        <div class="an-hero">
          <div class="txt">
            <span class="chip violet"><span class="dot"></span>${secLabel(t.sectors)} · SPOC 2-min · ${esc(st)}</span>
            <h1 class="disp">${title}</h1>
            <div class="meta"><span>${n > 1 ? 'Signal ' + t.rank + ' of ' + n : 'TIC ' + job.tic_id}</span><span>${TL.types[t.type].label} (illustrative)</span><span>Tmag ${num(t.tmag, 1)}</span></div>
            ${sig}
            <div class="cta">
              <button class="btn primary" id="learn">Learn more ${arrow}</button>
              <button class="btn ghost" id="report">Generate report</button>
              <a class="btn ghost" href="#/explore">Another target</a>
            </div>
          </div>
          <aside class="rail glass">
            <div class="r"><small>Period</small><b>${t.period.toFixed(t.period < 10 ? 3 : 2)}</b><small>days</small></div>
            <div class="r"><small>Duration</small><b>${t.dur.toFixed(1)}</b><small>hours</small></div>
            <div class="r"><small>Depth</small><b>${fmt(Math.round(t.depth))}</b><small>ppm</small></div>
          </aside>
        </div>

        <div class="cards">
          <div class="card glass" id="c-verdict">
            <div class="ch"><span>Planet-likeness</span></div>
            ${Charts.gauge(p)}
            <div class="verdict-txt"><b>${verdict}</b>${p == null ? esc(cand.reason || 'The features could not be measured.') : 'Calibrated probability. Not a confirmation.'}</div>
          </div>
          <div class="card glass" id="c-lc">
            <div class="ch"><span>Light curve</span><div class="pill" id="syncp"><button class="on" data-s="1">Transit sync</button><button data-s="0">Pause</button></div></div>
            <canvas id="lc"></canvas>
          </div>
          <div class="card glass" id="c-fold">
            <div class="ch"><span>Folded transit</span><em>P ${t.period.toFixed(3)} d</em></div>
            <canvas id="fold"></canvas>
          </div>
          <div class="card glass" id="c-ev">
            <div class="ch"><span>Evidence</span></div>
            <div class="ev">${ev.length ? ev.map(e => `<div class="e ${e.lvl}" title="${esc(e.note)}"><i></i><span>${e.label}</span><b>${e.val}</b></div>`).join('') : '<div class="e warn"><i></i><span>Vetting not available</span><b>—</b></div>'}</div>
          </div>
          <button class="capsule glass" id="capsule"><small>Learn<br>more</small><span class="go">${arrow}</span></button>
        </div>

        <div class="deep">
          <h2>Deep dive</h2>
          <div class="glass big"><div class="ch" style="display:flex;justify-content:space-between;font-size:11px;letter-spacing:.16em;text-transform:uppercase;color:var(--mute);margin-bottom:8px"><span>Detrended light curve</span><span class="mono" style="letter-spacing:0;text-transform:none">amber = box model of this signal · ticks = predicted transits</span></div><canvas id="lcBig"></canvas></div>
          <div class="two">
            <div class="glass big"><div class="ch" style="display:flex;justify-content:space-between;align-items:center;font-size:11px;letter-spacing:.16em;text-transform:uppercase;color:var(--mute);margin-bottom:8px"><span>Phase-folded</span>
              <div class="pill" id="foldp"><button class="on" data-v="zoom">Zoom</button><button data-v="full">Full phase</button><button data-v="oe">Odd / even</button></div></div><canvas id="foldBig"></canvas></div>
            <div class="glass big">
              <div class="ch" style="font-size:11px;letter-spacing:.16em;text-transform:uppercase;color:var(--mute);margin-bottom:8px">Host star &amp; data</div>
              <div class="sysfig">${systemSvg(t)}</div>
              <table class="tbl"><tr><td>Teff</td><td>${t.teff && (job.report.stellar || {}).teff ? fmt(Math.round(t.teff)) + ' K' : '—'}</td></tr><tr><td>Radius</td><td>${t.radKnown ? num(t.rad, 2) + ' R☉' : '—'}</td></tr><tr><td>Tmag</td><td>${num(t.tmag, 2)}</td></tr><tr><td>Data</td><td>${secLabel(t.sectors)} · ${fmt(t.cadences)} cadences</td></tr><tr><td>Baseline</td><td>${num(t.baseline, 0)} d</td></tr><tr><td>Est. planet size</td><td>${t.radKnown ? '~' + t.rp.toFixed(1) + ' R⊕ <span class="small">(from depth)</span>' : '—'}</td></tr></table>
            </div>
          </div>
          <div class="two">
            <div class="glass big" id="c-why">
              <div class="ch" style="font-size:11px;letter-spacing:.16em;text-transform:uppercase;color:var(--mute);margin-bottom:6px">Why this score</div>
              ${fx ? `<p class="small" style="margin-bottom:12px">A typical training signal scores ${Math.round(fx.typical_probability * 100)}%; this one scores ${Math.round(fx.probability * 100)}%. Each bar shows how much the score moves when that one measurement is replaced by its typical value.</p>
              <div class="fx">${fx.effects.map(e => `<div class="fxr" title="${esc((e.label) + ': ' + (e.value == null ? 'not measured' : (+e.value).toPrecision(3)) + ' (typical ' + (+e.typical).toPrecision(3) + ')')}"><span>${esc(e.label)}</span><i class="${e.effect >= 0 ? 'up' : 'down'}" style="width:${Math.max(3, Math.abs(e.effect) / maxFx * 46)}%;${e.effect >= 0 ? 'left:50%' : 'right:50%'}"></i><b>${e.effect >= 0 ? '+' : '−'}${(Math.abs(e.effect) * 100).toFixed(1)}</b></div>`).join('')}</div>
              <p class="small" style="margin-top:10px">Points of probability. An approximation, not SHAP: correlated measurements can share credit.</p>`
              : `<p class="small">${p == null ? 'This signal was not scored.' : 'No explanation is available for this model file. Re-run scripts\\add_model_reference.py to add one.'}</p>`}
            </div>
            <div class="glass big">
              <div class="ch" style="font-size:11px;letter-spacing:.16em;text-transform:uppercase;color:var(--mute);margin-bottom:6px">Vetting checks</div>
              <table class="tbl">${checks.map(k => `<tr class="${k.status === 'fail' ? 'cur' : ''}" title="${esc(k.note)}"><td>${k.label}</td><td>${k.val}</td><td>${{ pass: 'Pass', fail: 'Fail', inconclusive: 'Unsure', not_run: 'Not run' }[k.status] || k.status}</td></tr>`).join('')}</table>
              <p class="small" style="margin-top:8px">Hover a row for the reason. A fail lowers confidence; it is not proof of a false positive.</p>
            </div>
          </div>
          <div class="two">
            <div class="glass big">
              <div class="ch" style="font-size:11px;letter-spacing:.16em;text-transform:uppercase;color:var(--mute);margin-bottom:6px">Transit search (BLS)</div>
              <p class="small" style="margin-bottom:12px">${rep.candidates.length} signal${n === 1 ? '' : 's'} from a search of ${num(rep.search_baseline_d, 0)} days${rep.sde != null ? ' · search SDE ' + num(rep.sde, 1) : ''}. Signal ${t.rank} is shown.</p>
              <table class="tbl"><tr><th>#</th><th>Period (d)</th><th>Depth (ppm)</th><th>SNR</th><th>Score</th></tr>
              ${rep.candidates.map((x, k) => `<tr class="${k === c.i ? 'cur' : ''}"><td>${x.rank}${x.possible_alias_of ? ' <span class="small">alias of ' + x.possible_alias_of + '</span>' : ''}</td><td>${num(x.period_d, x.period_d < 10 ? 3 : 2)}</td><td>${fmt(Math.round(x.depth_ppm))}</td><td>${num(x.snr, 1)}</td><td>${x.probability == null ? '—' : Math.round(x.probability * 100) + '%'}</td></tr>`).join('')}</table>
              ${ops ? `<div class="hr"></div><p class="small" style="margin-bottom:10px">On the hold-out set, a threshold on the probability gives these trade-offs.</p>
              <table class="tbl"><tr><th>Threshold</th><th>Precision</th><th>Recall</th><th>False-pos. rate</th></tr>
              ${ops.map((o, i, a) => `<tr class="${p != null && p >= o.thr && (!a[i + 1] || p < a[i + 1].thr) ? 'cur' : ''}"><td>≥ ${o.thr}</td><td>${o.precision}</td><td>${o.recall}</td><td>${o.fpr}</td></tr>`).join('')}</table>` : ''}
            </div>
            <div class="glass big">
              <div class="ch" style="font-size:11px;letter-spacing:.16em;text-transform:uppercase;color:var(--mute);margin-bottom:10px">Caveats for this target</div>
              <ul class="checks">${cav.map(w => `<li class="${w.ok ? '' : 'w'}">${esc(w.text)}</li>`).join('')}</ul>
              <div class="hr"></div>
              <p class="small">${esc(info().scope || 'A screening aid, not a confirmation.')}</p>
              <div style="display:flex;gap:10px;margin-top:16px;flex-wrap:wrap"><button class="btn grad sm" id="report2">Generate report (PDF)</button><button class="btn ghost sm" id="csv">Export CSV</button></div>
            </div>
          </div>
        </div>
      </section>
      `;
    },
    mount(root, args) {
      const c = Analysis.cur, job = c.job;
      $('#report').onclick = () => window.open(TL.api.reportUrl(job.id), '_blank');
      if (c.none) return;
      const t = c.t, lc = c.lc;
      document.documentElement.style.scrollBehavior = 'smooth';
      requestAnimationFrame(() => $$('.gauge-fill').forEach(p => p.style.strokeDashoffset = p.dataset.to));
      $('#learn').onclick = $('#capsule').onclick = () => openLearn();
      $('#report2').onclick = () => window.open(TL.api.reportUrl(job.id), '_blank');
      $('#csv').onclick = () => exportCsv(job);
      const sp = $('#sigp'); if (sp) sp.onclick = e => { const b = e.target.closest('[data-k]'); if (b) location.hash = '#/analysis/' + job.id + '/' + b.dataset.k; };

      /* overlay: hotspots + hover tag */
      overlay.innerHTML = `<div class="ttag glass" id="ttag"><div class="k">Target</div><b>${t.match ? 'TOI-' + t.match.toi : 'TIC ' + job.tic_id}</b><small>${t.ticLabel} · ${TL.types[t.type].label}</small></div>
        <button class="hotspot" id="h-planet"><span>Planet</span></button><button class="hotspot" id="h-star"><span>Host star</span></button><button class="hotspot" id="h-orbit"><span>Orbit</span></button>`;
      const hp = $('#h-planet'), hs = $('#h-star'), ho = $('#h-orbit'), tag = $('#ttag');
      const hot = el => { $$('.hot').forEach(x => x.classList.remove('hot')); if (el) { el.classList.add('hot'); setTimeout(() => el.classList.remove('hot'), 2600); } };
      hp.onclick = () => { $('#c-verdict').scrollIntoView({ block: 'center' }); hot($('#c-verdict')); };
      ho.onclick = () => { $('#c-fold').scrollIntoView({ block: 'center' }); hot($('#c-fold')); };
      hs.onclick = () => { $('.sysfig').closest('.glass').scrollIntoView({ block: 'center' }); hot($('.sysfig').closest('.glass')); };
      const move = e => {
        const p = Stage.px, d = Math.hypot(e.clientX - p.cx, e.clientY - p.cy);
        if (d < p.r && window.scrollY < 200) { tag.classList.add('show'); tag.style.left = e.clientX + 'px'; tag.style.top = (e.clientY - 20) + 'px'; } else tag.classList.remove('show');
      };
      addEventListener('pointermove', move);

      /* charts + transit sync */
      let sync = true, clock = 0, fv = 'zoom', frame = 0, lastCur = 0;
      const cLC = $('#lc'), cF = $('#fold'), cB = $('#lcBig'), cFB = $('#foldBig');
      const drawStatic = () => { Charts.drawLC(cB, lc, { big: true }); drawFoldBig(); };
      const drawFoldBig = () => Charts.drawFold(cFB, lc, { big: true, full: fv === 'full', oddEven: fv === 'oe' });
      $('#foldp').onclick = e => { const b = e.target.closest('button'); if (!b) return; fv = b.dataset.v; $$('#foldp button').forEach(x => x.classList.toggle('on', x === b)); drawFoldBig(); };
      $('#syncp').onclick = e => { const b = e.target.closest('button'); if (!b) return; sync = b.dataset.s === '1'; $$('#syncp button').forEach(x => x.classList.toggle('on', x === b)); };
      const W = Math.min(lc.span, Math.max(6, 3 * lc.P)), start = Math.max(0, lc.t0 - .35 * lc.P);
      const hook = (T, dt) => {
        if (sync) clock += dt;
        let cur = start + (clock / 13 % 1) * W; if (cur > lc.span) cur -= lc.span;
        lastCur = cur;
        const dep = Charts.phaseDepth(lc, cur);
        Stage.cur.dim = Stage.tgt.dim = dep * .62;
        Stage.phase = (((cur - lc.t0) / lc.P) % 1 + 1) % 1;
        if ((frame++ & 1) === 0) {
          Charts.drawLC(cLC, lc, { cursor: cur });
          Charts.drawFold(cF, lc, { cursor: ((cur - lc.t0) % lc.P + lc.P) % lc.P });
        }
        const f = Math.max(0, Math.min(1, 1 - scrollY / 480));
        Stage.cur.op = Stage.tgt.op = f; Stage.cur.ringOp = Stage.tgt.ringOp = f; Stage.cur.sop = Stage.tgt.sop = f;
        overlay.style.opacity = f; overlay.style.pointerEvents = f < .25 ? 'none' : '';
        const px = Stage.px;
        hp.style.left = (px.cx + px.r * .28) + 'px'; hp.style.top = (px.cy + px.r * .12) + 'px';
        hs.style.left = px.sx + 'px'; hs.style.top = px.sy + 'px';
        if (px.ringPt) { ho.style.left = px.ringPt[0] + 'px'; ho.style.top = px.ringPt[1] + 'px'; }
      };
      Stage.frameHooks.push(hook); anHooks = [hook, move];
      setTimeout(drawStatic, 60); addEventListener('resize', drawStatic); anHooks.push(drawStatic);
    },
    unmount() {
      const [hook, move, rs] = anHooks;
      if (hook) Stage.frameHooks.splice(Stage.frameHooks.indexOf(hook), 1);
      if (move) removeEventListener('pointermove', move);
      if (rs) removeEventListener('resize', rs);
      anHooks = []; overlay.innerHTML = ''; Stage.cur.dim = Stage.tgt.dim = 0; Stage.autoPhase = true;
      document.documentElement.style.scrollBehavior = '';
    }
  };

  function exportCsv(job) {
    const cols = ['rank', 'period_d', 'epoch_btjd', 'duration_h', 'depth_ppm', 'snr', 'n_transits', 'probability', 'possible_alias_of'];
    const names = [...new Set(job.report.candidates.flatMap(c => (c.vetting || []).map(v => v.name)))];
    const cell = v => v == null ? '' : /[",\n]/.test(String(v)) ? '"' + String(v).replace(/"/g, '""') + '"' : v;
    const lines = [['tic_id'].concat(cols, names.map(n => 'vet_' + n)).join(',')];
    job.report.candidates.forEach(c => lines.push([job.tic_id].concat(cols.map(k => c[k]), names.map(n => (c.vetting || []).find(v => v.name === n)?.status)).map(cell).join(',')));
    const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([lines.join('\n') + '\n'], { type: 'text/csv' }));
    a.download = 'transitlens_TIC' + job.tic_id + '.csv'; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  }

  function systemSvg(t) {
    const c = Stage.starColor(t.teff).map(v => Math.round(v * 255)).join(',');
    return `<svg viewBox="0 0 240 200" width="240" height="200" aria-label="Orbit diagram">
      <defs><radialGradient id="sg"><stop offset="0" stop-color="#fff"/><stop offset=".35" stop-color="rgb(${c})"/><stop offset="1" stop-color="rgba(${c},0)"/></radialGradient></defs>
      <circle cx="120" cy="100" r="86" fill="none" stroke="rgba(160,170,255,.16)" stroke-dasharray="2 5"/>
      <circle cx="120" cy="100" r="58" fill="none" stroke="rgba(160,170,255,.22)"/>
      <circle cx="120" cy="100" r="30" fill="none" stroke="rgba(160,170,255,.12)"/>
      <circle cx="120" cy="100" r="86" fill="none" stroke="rgba(143,232,180,.0)"/>
      <circle cx="120" cy="100" r="22" fill="url(#sg)"/><circle cx="120" cy="100" r="7" fill="#fff"/>
      <g><animateTransform attributeName="transform" type="rotate" from="0 120 100" to="360 120 100" dur="${Math.max(6, Math.min(30, t.period * 1.6))}s" repeatCount="indefinite"/>
        <circle cx="178" cy="100" r="5.5" fill="${rgb(TL.types[t.type].A)}" stroke="#fff" stroke-width="1"/></g>
    </svg>`;
  }

  /* ================================================================
     LEARN drawer
  ================================================================ */
  function learnHTML() {
    const m = info(), me = m.metrics || {}, cat = m.catalogue || {};
    return `<button class="iconbtn dx" id="dx" aria-label="Close">✕</button>
      <span class="eyebrow">Learn more</span><h2>How TransitLens works</h2>
      <p>When a planet passes in front of its star, the star's light dips slightly. TESS records that light for months. TransitLens searches the light curve for repeating dips and asks: does each one behave like the dips of planets we already know?</p>
      <svg class="tsvg" viewBox="0 0 440 190" aria-label="Transit explainer">
        <circle cx="130" cy="60" r="34" fill="#ffb35c"/><circle cx="130" cy="60" r="44" fill="#ffb35c" opacity=".12"/>
        <circle r="10" cy="60" fill="#0a0d24" stroke="rgba(255,255,255,.4)"><animate attributeName="cx" values="70;190;70" dur="7s" repeatCount="indefinite"/></circle>
        <path id="dp" d="M20 150 H110 C130 150 130 176 150 176 H170 C190 176 190 150 210 150 H420" fill="none" stroke="rgba(160,170,255,.35)" stroke-width="2"/>
        <path d="M230 150 H300 C316 150 318 176 334 176 H340 C356 176 358 150 374 150 H420" fill="none" stroke="none"/>
        <circle r="5" fill="#a98bff"><animateMotion dur="7s" repeatCount="indefinite" keyPoints="0;1;0" keyTimes="0;.5;1" calcMode="linear"><mpath href="#dp"/></animateMotion></circle>
        <text x="260" y="62" fill="#9199c2" font-size="11" font-family="Inter">Brightness drops a little</text><text x="260" y="78" fill="#9199c2" font-size="11" font-family="Inter">while the planet crosses.</text>
      </svg>
      <h3>What you get</h3>
      <ul><li>The <b>period</b>, <b>transit duration</b>, <b>depth</b> and signal-to-noise of each repeating dip a box-fitting (BLS) search finds.</li>
      <li>Ten vetting checks: signal strength, transit count, odd/even depths, secondary eclipse, transit shape, duration, data gaps, period aliases, momentum dumps and a catalogue cross-match.</li>
      <li>One calibrated <b>planet-likeness</b> probability, with the measurements that moved it. It is <i>not</i> a confirmation.</li></ul>
      <div class="art"><img src="assets/img/landscape.jpg" alt="Artist's concept of an alien world"><small>Artist's concept · not a photograph</small></div>
      <h3>The model, in numbers</h3>
      <div class="mgrid">
        <div><b>${num(me.blind_holdout_auc, 3)}</b><span>Hold-out ROC-AUC</span></div>
        <div><b>${me.bls_recovery == null ? '—' : Math.round(me.bls_recovery * 100) + '%'}</b><span>Known signals the search recovers</span></div>
        <div><b>${fmt(m.n_features)}</b><span>Features per signal</span></div>
        <div><b>${fmt(m.n_train)}</b><span>Training signals</span></div>
      </div>
      <p style="margin-top:12px">${esc(m.name || 'A gradient-boosted model')}, calibrated, trained on ${fmt(m.n_train)} signals from ${fmt(cat.trained_stars)} TESS stars and scored on stars it never saw. The catalogue period is never an input: the model only sees what the search measures.</p>
      <h3>Good to know</h3>
      <ul><li>It is a screening aid. A high score is a reason to look closer, not a confirmation.</li>
      <li>Labels come from TFOPWG dispositions, which are partly based on similar vetting.</li>
      <li>Blended eclipsing binaries can look planet-like without a pixel-level test.</li>
      <li>Planet pictures are illustrations coloured from the estimated size.</li></ul>`;
  }
  function openLearn() { $('#drawer').innerHTML = learnHTML(); $('#drawer').classList.add('open'); $('#scrim').classList.add('open'); $('#dx').onclick = closeLearn; }
  function closeLearn() { $('#drawer').classList.remove('open'); $('#scrim').classList.remove('open'); }
  $('#scrim').onclick = closeLearn; $('#learnBtn').onclick = openLearn;
  TL.api.model().catch(() => { });
  addEventListener('keydown', e => { if (e.key === 'Escape') closeLearn(); });

  /* ================================================================
     ROUTER
  ================================================================ */
  /* shown when a page cannot load its data (server off, unknown analysis, failed job) */
  const Problem = msg => ({
    noPlanet: true,
    stage() { setStageDefaults(); Stage.set({ op: 0, ringOp: 0, sx: .86, sy: .16, sop: .55, star: [.62, .74, 1] }); },
    html() { return `<section class="center page-in"><div class="pagehead"><span class="eyebrow">TransitLens</span><h1 class="disp">Nothing to show</h1><p class="lede" style="margin:0 auto">${esc(msg)}</p></div>
      <div class="cta" style="justify-content:center"><a class="btn ghost" href="#/search/tic">Search a target</a><a class="btn ghost" href="#/home">Home</a></div></section>`; }
  });
  const routes = { home: Home, explore: Explore, search: Search, warp: Warp, analysis: Analysis };
  let current = null, busy = false, pending = false;
  const parse = () => {
    const raw = location.hash.replace(/^#\/?/, '') || 'home';
    const [path, qs] = raw.split('?');
    const parts = path.split('/');
    return { name: parts[0], args: parts.slice(1), q: new URLSearchParams(qs || ''), qs };
  };
  async function navigate() {
    if (busy) { pending = true; return; }
    busy = true;
    const r = parse(); let page = routes[r.name] || Home;
    if (current && current.unmount) current.unmount();
    view.classList.add('out');
    await new Promise(res => setTimeout(res, current ? 280 : 0));
    if (page.load) {
      try { if (await page.load(r.args, r.q) === 'redirect') { busy = false; pending = false; current = null; navigate(); return; } }
      catch (e) { page = Problem(e.message); }
    }
    current = page;
    view.innerHTML = page.html(r.args, r.q) + (r.name === 'warp' ? '' : '<p class="foot">TESS SPOC 2-min · screening aid, not a planet confirmation</p>');
    view.classList.remove('out');
    document.body.classList.toggle('no-planet', !!page.noPlanet);
    $$('#navpill a').forEach(a => a.classList.toggle('on', a.dataset.r === r.name));
    page.stage(r.args);
    if (page.mount) page.mount(view, r.args, r.q);
    if (r.name !== 'analysis') scrollTo(0, 0); else scrollTo(0, 0);
    busy = false;
    if (pending) { pending = false; navigate(); }
  }
  addEventListener('hashchange', navigate);
  addEventListener('scroll', () => $('#nav').classList.toggle('scrolled', scrollY > 40), { passive: true });

  /* ================================================================
     INTRO
  ================================================================ */
  function runIntro() {
    const intro = $('#intro'), v = $('video', intro), wel = $('#welcome'), lock = $('#lockup');
    const params = new URLSearchParams(location.search);
    const seen = (() => { try { return sessionStorage.getItem('tl_intro'); } catch (e) { return null; } })();
    const skipAll = params.has('nointro') || (seen && !params.has('intro')) || matchMedia('(prefers-reduced-motion: reduce)').matches;
    const finish = () => {
      if (finish.done) return; finish.done = true;
      try { sessionStorage.setItem('tl_intro', '1'); } catch (e) { }
      document.body.classList.remove('in-intro'); intro.classList.add('fade');
      setTimeout(() => { intro.remove(); v.pause(); }, 1400);
    };
    if (skipAll) { intro.remove(); document.body.classList.remove('in-intro'); return; }
    $('#skip').onclick = finish;
    let stage = 0, synth = null, t0 = 0;
    const clock = () => (synth !== null ? (performance.now() - synth) / 1000 + 5.4 : v.currentTime);
    (function loop() {
      if (finish.done) return;
      const t = clock();
      if (t >= 5.6 && stage < 1) { stage = 1; wel.classList.add('show'); intro.classList.add('d1'); }
      if (t >= 8.8 && stage < 2) { stage = 2; intro.classList.replace('d1', 'd2'); wel.classList.remove('show'); wel.classList.add('gone'); lock.classList.add('show'); }
      if (t >= 9.2 && stage < 3) { stage = 3; intro.classList.add('push'); }
      if (t >= 11.6) { finish(); return; }
      requestAnimationFrame(loop);
    })();
    v.addEventListener('ended', finish);
    v.addEventListener('error', () => { synth = performance.now(); });
    const pr = v.play(); if (pr && pr.catch) pr.catch(() => { synth = performance.now(); });
    setTimeout(() => { if (!finish.done && v.currentTime === 0 && synth === null) synth = performance.now(); }, 2500);
  }

  navigate();
  runIntro();
  window.TLapp = { navigate, openLearn };
})();
