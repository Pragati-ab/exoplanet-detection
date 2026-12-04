/* ------------------------------------------------------------------
   Charts – light curve, phase fold and gauge.
   Drawn from the arrays the FastAPI backend returns with each analysis
   (see service/payload.py); nothing here is synthetic.
------------------------------------------------------------------- */
(function () {
  const C = window.Charts = {};

  /* transit profile 0..1 for an offset (days) from mid-transit */
  C.shape = (dt, durD) => {
    const x = Math.abs(dt) / (durD / 2);
    if (x >= 1) return 0;
    return x < .82 ? 1 : Math.pow((1 - x) / .18, .9);
  };

  const median = a => { const b = a.filter(isFinite).sort((x, y) => x - y); return b.length ? b[b.length >> 1] : 0; };
  const quantile = (a, q) => { const b = a.filter(isFinite).sort((x, y) => x - y); return b.length ? b[Math.min(b.length - 1, Math.max(0, Math.floor(q * b.length)))] : 0; };

  /* Chart data for one signal of an analysis report (the backend sends the binned light curve of
     every sector and, per signal, the folded points). Times are shifted so the first cadence is 0. */
  C.fromReport = function (job, cand) {
    const secs = (job.report.lightcurve && job.report.lightcurve.sectors) || [];
    const T = [], F = [];
    secs.forEach(s => s.t.forEach((v, i) => { T.push(v); F.push(s.f[i]); }));
    const tmin = T.length ? Math.min(...T) : 0, tmax = T.length ? Math.max(...T) : 1;
    const P = cand.period_d, durD = cand.duration_h / 24;
    let t0 = cand.epoch_btjd - tmin; t0 -= Math.floor(t0 / P) * P;                 // first transit inside the data
    const fold = cand.fold && cand.fold.points ? cand.fold.points : { d: [], y: [], odd: [] };
    const med = median(F), mad = median(F.map(v => Math.abs(v - med))) * 1.4826;
    return {
      t: T.map(v => v - tmin), f: F, tmin, span: Math.max(tmax - tmin, 1e-3), t0, P, durD, depth: cand.depth_ppm / 1e6,
      noise: (cand.fold && cand.fold.scatter_ppm ? cand.fold.scatter_ppm : mad) / 1e6, binNoise: mad / 1e6,
      lo: quantile(F, .004), hi: quantile(F, .996), fold, nSectors: secs.length
    };
  };

  /* depth fraction (0..1) of the model at time T – used for the star dimming sync */
  C.phaseDepth = (lc, time) => {
    const k = Math.round((time - lc.t0) / lc.P);
    return C.shape(time - lc.t0 - k * lc.P, lc.durD);
  };

  function setup(canvas) {
    const dpr = Math.min(devicePixelRatio || 1, 2);
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
    const g = canvas.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
    return { g, w, h };
  }

  function axes(g, w, h, pad, ymin, ymax, xlabel, ticks, xmin, xmax, big) {
    g.font = (big ? 11 : 9.5) + 'px JetBrains Mono, monospace'; g.fillStyle = 'rgba(150,158,200,.75)'; g.strokeStyle = 'rgba(150,160,255,.10)'; g.lineWidth = 1;
    for (let i = 0; i <= 3; i++) {
      const v = ymin + (ymax - ymin) * i / 3, y = pad.t + (h - pad.t - pad.b) * (1 - i / 3);
      g.beginPath(); g.moveTo(pad.l, y); g.lineTo(w - pad.r, y); g.stroke();
      g.textAlign = 'right'; g.fillText(Math.round(v), pad.l - 6, y + 3);
    }
    g.textAlign = 'center';
    for (const tk of ticks) { const x = pad.l + (tk - xmin) / (xmax - xmin) * (w - pad.l - pad.r); g.fillText(Number.isInteger(tk) ? tk : tk.toFixed(1), x, h - pad.b + 14); }
    if (xlabel) { g.textAlign = 'right'; g.fillText(xlabel, w - pad.r, h - 3); }
  }

  /* ---------------- light curve ---------------- */
  function niceStep(span, n) { const raw = span / n, p = Math.pow(10, Math.floor(Math.log10(raw))), m = raw / p; return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p; }

  C.drawLC = function (canvas, lc, o) {
    o = o || {};
    const { g, w, h } = setup(canvas); const big = !!o.big;
    const pad = { l: big ? 46 : 34, r: 8, t: 8, b: 20 };
    const xmin = 0, xmax = lc.span;
    const dep = lc.depth * 1e6, nz = lc.binNoise * 1e6;
    const ymax = Math.max(nz * 3, lc.hi, 100), ymin = Math.min(-Math.max(dep * 1.25, nz * 3.5), lc.lo);
    const X = t => pad.l + (t - xmin) / (xmax - xmin) * (w - pad.l - pad.r);
    const Y = p => pad.t + (1 - (p - ymin) / (ymax - ymin)) * (h - pad.t - pad.b);
    const step = niceStep(xmax - xmin, big ? 7 : 5), ticks = [];
    for (let v = 0; v <= xmax; v += step) ticks.push(v);
    axes(g, w, h, pad, ymin, ymax, big ? 'days from BTJD ' + Math.round(lc.tmin) : 'days', ticks, xmin, xmax, big);
    // zero line
    g.strokeStyle = 'rgba(150,160,255,.25)'; g.setLineDash([3, 4]); g.beginPath(); g.moveTo(pad.l, Y(0)); g.lineTo(w - pad.r, Y(0)); g.stroke(); g.setLineDash([]);
    // transit windows (skipped when they would be closer than ~3 px)
    const crowded = (w - pad.l - pad.r) / (xmax / lc.P) < 3;
    if (!crowded) for (let k = Math.floor(-lc.t0 / lc.P); ; k++) {
      const tc = lc.t0 + k * lc.P; if (tc > xmax + 1) break; if (tc < -1) continue;
      g.fillStyle = 'rgba(255,179,92,.09)'; g.fillRect(X(tc - lc.durD / 2 * 1.5), pad.t, Math.max(2, X(tc + lc.durD * .75) - X(tc - lc.durD * .75)), h - pad.t - pad.b);
      g.fillStyle = '#ffb35c'; g.beginPath(); g.moveTo(X(tc), pad.t + 7); g.lineTo(X(tc) - 3.5, pad.t); g.lineTo(X(tc) + 3.5, pad.t); g.fill();
    }
    // points
    g.fillStyle = 'rgba(150,175,255,.55)';
    const rad = big ? 1.5 : 1.15;
    for (let i = 0; i < lc.t.length; i++) { g.beginPath(); g.arc(X(lc.t[i]), Y(lc.f[i]), rad, 0, 6.283); g.fill(); }
    // box-shaped model of the measured period, epoch, duration and depth
    if (!crowded) {
      g.strokeStyle = '#ffb35c'; g.lineWidth = 1.5; g.beginPath();
      for (let k = Math.floor(-lc.t0 / lc.P); ; k++) {
        const tc = lc.t0 + k * lc.P; if (tc > xmax + lc.durD) break; if (tc < -lc.durD) continue;
        for (let i = 0; i <= 16; i++) { const d = (i / 16 - .5) * lc.durD * 1.1, x = X(tc + d), y = Y(-dep * C.shape(d, lc.durD)); i ? g.lineTo(x, y) : g.moveTo(x, y); }
      }
      g.stroke();
    }
    if (o.cursor != null) {
      const x = X(o.cursor);
      const lg = g.createLinearGradient(0, pad.t, 0, h - pad.b); lg.addColorStop(0, 'rgba(190,170,255,0)'); lg.addColorStop(.5, 'rgba(210,200,255,.9)'); lg.addColorStop(1, 'rgba(190,170,255,0)');
      g.strokeStyle = lg; g.lineWidth = 1.4; g.beginPath(); g.moveTo(x, pad.t); g.lineTo(x, h - pad.b); g.stroke();
    }
    if (big) { g.save(); g.translate(12, h / 2); g.rotate(-Math.PI / 2); g.textAlign = 'center'; g.fillStyle = 'rgba(150,158,200,.75)'; g.font = '10px JetBrains Mono, monospace'; g.fillText('flux (ppm)', 0, 0); g.restore(); }
  };

  /* ---------------- phase fold ---------------- */
  C.drawFold = function (canvas, lc, o) {
    o = o || {};
    const { g, w, h } = setup(canvas); const big = !!o.big;
    const pad = { l: big ? 46 : 34, r: 8, t: 8, b: 32 };
    const full = !!o.full;
    const half = full ? lc.P / 2 : lc.durD * 3;            // days either side of phase 0
    const dep = lc.depth * 1e6, nz = lc.noise * 1e6;
    const ymax = Math.max(nz * 1.2, 250), ymin = -Math.max(dep * 1.3, nz * 1.6);
    const X = d => pad.l + (d + half) / (2 * half) * (w - pad.l - pad.r);
    const Y = p => pad.t + (1 - (p - ymin) / (ymax - ymin)) * (h - pad.t - pad.b);
    const ticks = full ? [-.5, 0, .5].map(v => v * lc.P) : [-2, -1, 0, 1, 2].map(v => v * lc.durD);
    axes(g, w, h, pad, ymin, ymax, full ? 'phase' : 'days from mid-transit', [], -half, half, big);
    g.fillStyle = 'rgba(150,158,200,.75)'; g.textAlign = 'center'; g.font = (big ? 11 : 9.5) + 'px JetBrains Mono, monospace';
    ticks.forEach(tv => g.fillText(full ? (tv / lc.P).toFixed(1) : tv.toFixed(2), X(tv), h - pad.b + 14));
    g.strokeStyle = 'rgba(150,160,255,.25)'; g.setLineDash([3, 4]); g.beginPath(); g.moveTo(pad.l, Y(0)); g.lineTo(w - pad.r, Y(0)); g.stroke(); g.setLineDash([]);
    // fold + points (already folded by the backend: d = days from mid-transit, y = ppm)
    const fold = [], F = lc.fold;
    for (let i = 0; i < F.d.length; i++) if (Math.abs(F.d[i]) <= half) fold.push([F.d[i], F.y[i], F.odd[i]]);
    // binned
    const nb = full ? 70 : 26, bins = Array.from({ length: nb }, () => []);
    for (const [d, f] of fold) { const b = Math.min(nb - 1, Math.floor((d + half) / (2 * half) * nb)); bins[b].push(f); }
    g.strokeStyle = 'rgba(235,230,255,.95)'; g.lineWidth = 1.6; g.beginPath(); let first = true;
    bins.forEach((b, i) => { if (b.length < 2) return; const m = b.reduce((a, c) => a + c, 0) / b.length; const x = X(-half + (i + .5) * 2 * half / nb); first ? g.moveTo(x, Y(m)) : g.lineTo(x, Y(m)); first = false; });
    g.stroke();
    // model
    g.strokeStyle = '#ffb35c'; g.lineWidth = 1.8; g.beginPath();
    for (let i = 0; i <= 240; i++) { const d = -half + 2 * half * i / 240; const y = Y(-lc.depth * 1e6 * C.shape(d, lc.durD)); i ? g.lineTo(X(d), y) : g.moveTo(X(d), y); }
    g.stroke();
    if (o.cursor != null) {
      let d = o.cursor; if (d > lc.P / 2) d -= lc.P;
      if (Math.abs(d) <= half) { const x = X(d); g.strokeStyle = 'rgba(210,200,255,.85)'; g.lineWidth = 1.3; g.beginPath(); g.moveTo(x, pad.t); g.lineTo(x, h - pad.b); g.stroke(); }
    }
  };

  /* ---------------- gauge (SVG string) ---------------- */
  C.gauge = function (score) {
    const has = score != null, p = has ? score : 0;
    const R = 74, cx = 90, cy = 90, len = Math.PI * R;
    const col = p >= .7 ? 'var(--mint)' : p >= .4 ? 'var(--amber)' : 'var(--red)';
    return `<svg class="gauge" viewBox="0 0 180 112" aria-label="Planet-likeness ${has ? Math.round(p * 100) + ' percent' : 'not scored'}">
      <defs><linearGradient id="gg" x1="0" x2="1"><stop offset="0" stop-color="#6b7cff"/><stop offset="1" stop-color="#a98bff"/></linearGradient></defs>
      <path d="M ${cx - R} ${cy} A ${R} ${R} 0 0 1 ${cx + R} ${cy}" fill="none" stroke="rgba(160,170,255,.14)" stroke-width="10" stroke-linecap="round"/>
      <path class="gauge-fill" d="M ${cx - R} ${cy} A ${R} ${R} 0 0 1 ${cx + R} ${cy}" fill="none" stroke="url(#gg)" stroke-width="10" stroke-linecap="round" stroke-dasharray="${len}" stroke-dashoffset="${len}" data-to="${len * (1 - p)}"/>
      ${[.3, .5, .7, .9].map(th => { const a = Math.PI * (1 - th), x1 = cx + Math.cos(a) * (R - 9), y1 = cy - Math.sin(a) * (R - 9), x2 = cx + Math.cos(a) * (R + 9), y2 = cy - Math.sin(a) * (R + 9); return `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="rgba(230,235,255,.35)" stroke-width="1"/>`; }).join('')}
      <text x="${cx}" y="${cy - 8}" text-anchor="middle" class="gauge-num" style="fill:${has ? col : 'var(--mute)'}">${has ? Math.round(p * 100) : '—'}${has ? '<tspan font-size="14" dy="-12">%</tspan>' : ''}</text>
    </svg>`;
  };
})();
