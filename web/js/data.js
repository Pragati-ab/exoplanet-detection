/* ------------------------------------------------------------------
   TransitLens – data layer.
   Everything shown on the pages comes from the FastAPI backend (api/…).
   This file keeps the display tables the interface already used (status
   labels, the planet-picture recipes) and the small adapters that turn
   backend JSON into the field names the pages expect.
------------------------------------------------------------------- */
window.TL = window.TL || {};

/* Visual recipe per planet size class (used by the WebGL planet).
   The model does not predict a planet type: the class is only a picture,
   chosen from the radius estimated from depth and the star's radius. */
TL.types = {
  hotjup:  { label: 'Hot Jupiter',     A: [1.00, .62, .30], B: [.50, .18, .12], atm: [1.0, .65, .35], bands: 7, noise: .7, atmK: .8 },
  neptune: { label: 'Neptune-like',    A: [.42, .62, 1.0],  B: [.10, .16, .55], atm: [.45, .65, 1.], bands: 4, noise: .5, atmK: 1. },
  icegiant:{ label: 'Ice giant',       A: [.70, .86, .95],  B: [.30, .45, .75], atm: [.6, .8, 1.],   bands: 3, noise: .35, atmK: .9 },
  superE:  { label: 'Super-Earth',     A: [.50, .40, .36],  B: [.88, .90, .96], atm: [.35, .55, 1.], bands: 0, noise: 1., atmK: .9 },
  rocky:   { label: 'Rocky',           A: [.58, .42, .32],  B: [.22, .17, .17], atm: [.6, .45, .35], bands: 0, noise: 1., atmK: .35 },
  violet:  { label: 'Gas giant',       A: [.66, .55, 1.0],  B: [.22, .18, .62], atm: [.6, .5, 1.],   bands: 5, noise: .6, atmK: 1. }
};

/* TFOPWG dispositions of the TOI catalogue (display only) */
TL.status = {
  CP: { label: 'Confirmed planet', short: 'CP', cls: 'mint' },
  KP: { label: 'Known planet',     short: 'KP', cls: 'mint' },
  PC: { label: 'Planet candidate', short: 'PC', cls: 'violet' },
  APC:{ label: 'Ambiguous candidate', short: 'APC', cls: 'violet' },
  FP: { label: 'False positive',   short: 'FP', cls: 'red' },
  FA: { label: 'False alarm',      short: 'FA', cls: 'red' },
  NA: { label: 'Not in the TOI catalogue', short: '—', cls: 'amber' }
};

/* ---------- backend ---------- */
const OFFLINE = 'Cannot reach the TransitLens server. Start it with “python scripts\\serve.py” and open http://127.0.0.1:8000.';
async function call(url, options) {
  let r;
  try { r = await fetch(url, options); } catch (e) { throw new Error(OFFLINE); }
  let body = null;
  try { body = await r.json(); } catch (e) { /* not JSON */ }
  if (!r.ok) {
    const d = body && body.detail;
    throw new Error(typeof d === 'string' ? d : Array.isArray(d) ? 'Enter the TIC ID as a whole number.' : 'The request failed (' + r.status + ').');
  }
  return body;
}
TL.api = {
  model() { return TL._model || (TL._model = call('api/model').then(m => (TL.info = m)).catch(e => { TL._model = null; throw e; })); },
  toi(params) { return call('api/toi?' + new URLSearchParams(params)); },
  submit(tic) { return call('api/analyses', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ tic_id: String(tic) }) }); },
  job(id) { return call('api/analyses/' + encodeURIComponent(id)); },
  reportUrl: id => 'api/analyses/' + encodeURIComponent(id) + '/report?print=1',
  figureUrl: id => 'api/analyses/' + encodeURIComponent(id) + '/figure'
};

/* ---------- adapters ---------- */
/* rough planet radius (Earth radii) from depth ≈ (Rp/R*)², with the star's radius from the TIC */
TL.radiusEarth = (depthPpm, radSun) => Math.sqrt(Math.max(depthPpm, 0) / 1e6) * (radSun > 0 ? radSun : 1) * 109.1;
TL.sizeType = (rp, period) => rp < 1.3 ? 'rocky' : rp < 2.2 ? 'superE' : rp < 6 ? 'neptune' : rp < 8 ? 'icegiant' : (period < 10 ? 'hotjup' : 'violet');

/* a row of /api/toi → the fields the Explore and Search pages use */
TL.fromToi = it => {
  const t = Object.assign({}, it);
  t.toi = it.toi; t.tic = String(it.tic); t.status = TL.status[it.disposition] ? it.disposition : 'PC';
  t.period = it.period_d; t.dur = it.duration_h; t.depth = it.depth_ppm; t.inTraining = !!it.in_training;
  t.toiLabel = 'TOI-' + it.toi; t.ticLabel = 'TIC ' + it.tic;
  t.rp = TL.radiusEarth(it.depth_ppm || 0, it.rad);
  t.type = TL.sizeType(t.rp, it.period_d || 5);
  return t;
};

/* one signal of an analysis report → the fields the Analysis page uses */
TL.fromReport = (job, i, toiRows) => {
  const rep = job.report, c = rep.candidates[i], st = rep.stellar || {};
  const rows = toiRows || [];
  const exact = rows.find(r => r.period_d && Math.abs(r.period_d / c.period_d - 1) < .01) || null;
  const t = {
    tic: String(job.tic_id), ticLabel: 'TIC ' + job.tic_id, rank: c.rank, cand: c,
    period: c.period_d, dur: c.duration_h, depth: c.depth_ppm, snr: c.snr, nTr: c.n_transits, epoch: c.epoch_btjd,
    prob: c.probability, tmag: st.tmag, teff: st.teff || 5600, rad: st.rad, radKnown: st.rad > 0,
    sectors: rep.n_sectors, cadences: rep.n_cadences, baseline: rep.baseline_d,
    match: exact, otherTois: rows.length > 0 && !exact, inTraining: rows.some(r => r.in_training)
  };
  t.status = exact && TL.status[exact.disposition] ? exact.disposition : 'NA';
  t.rp = TL.radiusEarth(c.depth_ppm, st.rad);
  t.type = TL.sizeType(t.rp, c.period_d);
  return t;
};

/* ---------- evidence: the vetting checks of FR5 ---------- */
const LABEL = {
  signal_strength: 'Signal strength (SNR)', transit_count: 'Transits observed', odd_even_depth: 'Odd/even depth diff.',
  secondary_eclipse: 'Secondary eclipse', transit_shape: 'Transit shape ratio', duration_plausibility: 'Duration vs star',
  edge_systematics: 'Near data gaps', period_alias: 'Period alias', momentum_dump_overlap: 'Momentum dumps',
  catalogue_crossmatch: 'TOI catalogue match'
};
const VALUE = {
  signal_strength: v => v.toFixed(1), transit_count: v => String(Math.round(v)), odd_even_depth: v => v.toFixed(1) + ' σ',
  secondary_eclipse: v => v.toFixed(1) + ' σ', transit_shape: v => v.toFixed(2), duration_plausibility: v => v.toFixed(2) + '×',
  edge_systematics: v => Math.round(v * 100) + '%', period_alias: v => v.toFixed(2), momentum_dump_overlap: v => Math.round(v * 100) + '%',
  catalogue_crossmatch: v => v.toFixed(3) + ' d'
};
const LEVEL = { pass: 'good', inconclusive: 'warn', fail: 'bad', not_run: 'warn' };
const SHOWN = ['signal_strength', 'transit_count', 'odd_even_depth', 'secondary_eclipse', 'transit_shape', 'duration_plausibility'];
const STATUSWORD = { pass: 'Pass', inconclusive: 'Unsure', fail: 'Fail', not_run: 'Not run' };

TL.checkRow = c => ({
  key: c.name, label: LABEL[c.name] || c.name.replace(/_/g, ' '),
  val: c.value == null || !isFinite(c.value) ? STATUSWORD[c.status] : (VALUE[c.name] || (v => String(v)))(c.value),
  lvl: LEVEL[c.status] || 'warn', status: c.status, note: c.reason || ''
});
/* the six rows of the Evidence card */
TL.evidence = cand => SHOWN.map(n => (cand.vetting || []).find(c => c.name === n)).filter(Boolean).map(TL.checkRow);
TL.allChecks = cand => (cand.vetting || []).map(TL.checkRow);

/* the "Caveats for this target" list: everything that is not a clean pass, then the other checks */
TL.caveats = (cand, notes) => {
  const out = [];
  if (cand.reason) out.push({ ok: false, text: cand.reason });
  (cand.vetting || []).forEach(c => {
    const shown = SHOWN.includes(c.name);
    if (c.status !== 'pass' || !shown) out.push({ ok: c.status === 'pass', bad: c.status === 'fail', text: c.reason || '' });
  });
  (notes || []).forEach(n => out.push({ ok: false, text: n }));
  return out;
};

/* the hold-out threshold table, if the backend has one (its columns are matched by name) */
TL.operating = () => {
  const rows = TL.info && TL.info.thresholds;
  if (!rows || !rows.length) return null;
  const key = (re) => Object.keys(rows[0]).find(k => re.test(k));
  const kt = key(/thr/i), kp = key(/precision/i), kr = key(/recall/i), kf = key(/fpr|false/i);
  if (!kt || !kp || !kr) return null;
  const r3 = v => v == null ? '—' : (+v).toFixed(3);
  return rows.map(r => ({ thr: +r[kt], precision: r3(r[kp]), recall: r3(r[kr]), fpr: kf ? r3(r[kf]) : '—' }));
};
