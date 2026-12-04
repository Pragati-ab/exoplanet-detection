/* ------------------------------------------------------------------
   Stage – the persistent background of the whole app:
   • #sky     2D canvas: starfield + host-star flare
   • #planet  WebGL canvas: procedural planet (no libraries)
   • #ring    2D canvas: orbit ring + moving phase dot
   Pages only call Stage.set({...}); everything eases smoothly.
------------------------------------------------------------------- */
(function () {
  const sky = document.getElementById('sky'), ring = document.getElementById('ring'), pc = document.getElementById('planet');
  const sctx = sky.getContext('2d'), rctx = ring.getContext('2d');
  const gl = pc.getContext('webgl', { premultipliedAlpha: true, alpha: true, antialias: true });
  let W = 0, H = 0, DPR = 1;
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;

  const Stage = window.Stage = {
    cur: { x: .76, y: .52, r: .36, op: 1, sx: .5, sy: .2, sop: 1, ringOp: 1, dim: 0, tilt: -.32,
           A: [.5, .4, .36], B: [.88, .9, .96], atm: [.35, .55, 1], bands: 0, noise: 1, atmK: .9, seed: 1.3,
           star: [.55, .65, 1] },
    tgt: null,
    phase: 0,             // 0..1 orbit phase for the ring dot (set by pages)
    autoPhase: true,
    frameHooks: [],
    px: { cx: 0, cy: 0, r: 0, sx: 0, sy: 0, ringPt: [0, 0] },
    set(o) { Object.assign(this.tgt, o); },
    setType(key, seed) {
      const t = TL.types[key] || TL.types.violet;
      this.set({ A: t.A, B: t.B, atm: t.atm, bands: t.bands, noise: t.noise, atmK: t.atmK, seed: seed || 1 });
    },
    /* Host-star colour from temperature (K): cool = amber/red, hot = blue-white */
    starColor(teff) {
      const k = Math.max(0, Math.min(1, (teff - 3500) / 4500));
      const c0 = [1, .55, .28], c1 = [1, .86, .62], c2 = [.7, .82, 1];
      const m = (a, b, f) => a.map((v, i) => v + (b[i] - v) * f);
      return k < .5 ? m(c0, c1, k * 2) : m(c1, c2, (k - .5) * 2);
    },
    snap() { Object.assign(this.cur, JSON.parse(JSON.stringify(this.tgt))); }
  };
  Stage.tgt = JSON.parse(JSON.stringify(Stage.cur));

  /* ---------- starfield ---------- */
  let stars = [];
  function makeStars() {
    stars = [];
    const n = Math.round(W * H / 5500);
    for (let i = 0; i < n; i++) stars.push({ x: Math.random(), y: Math.random(), r: Math.random() * 1.2 + .25, p: Math.random() * 6.28, s: .4 + Math.random() * 1.6, d: Math.random(), hue: Math.random() < .12 ? 1 : 0 });
  }
  let mx = 0, my = 0;
  addEventListener('pointermove', e => { mx = e.clientX / innerWidth - .5; my = e.clientY / innerHeight - .5; Stage.mouse = { x: e.clientX, y: e.clientY }; });

  function resize() {
    DPR = Math.min(devicePixelRatio || 1, 1.5);
    W = innerWidth; H = innerHeight;
    for (const c of [sky, ring, pc]) { c.width = W * DPR; c.height = H * DPR; c.style.width = W + 'px'; c.style.height = H + 'px'; }
    makeStars();
  }
  addEventListener('resize', resize); resize();

  /* ---------- planet shader ---------- */
  let prog, loc = {};
  if (gl) {
    const vs = 'attribute vec2 a;void main(){gl_Position=vec4(a,0.,1.);}';
    const fs = `precision highp float;
uniform vec2 uC;uniform float uR,uT,uBands,uNoise,uAtmK,uSeed;uniform vec3 uA,uB,uAtm;uniform vec2 uL;uniform float uOp;
float hash(vec3 p){p=fract(p*.3183099+.1);p*=17.;return fract(p.x*p.y*p.z*(p.x+p.y+p.z));}
float noise(vec3 x){vec3 i=floor(x),f=fract(x);f=f*f*(3.-2.*f);
return mix(mix(mix(hash(i),hash(i+vec3(1,0,0)),f.x),mix(hash(i+vec3(0,1,0)),hash(i+vec3(1,1,0)),f.x),f.y),
mix(mix(hash(i+vec3(0,0,1)),hash(i+vec3(1,0,1)),f.x),mix(hash(i+vec3(0,1,1)),hash(i+vec3(1,1,1)),f.x),f.y),f.z);}
float fbm(vec3 p){float v=0.,a=.5;for(int i=0;i<5;i++){v+=a*noise(p);p=p*2.03+1.7;a*=.5;}return v;}
void main(){
  vec2 p=(gl_FragCoord.xy-uC)/uR;float d=length(p);
  vec3 L=normalize(vec3(uL,.5));
  vec3 col=vec3(0.);float alpha=0.;
  if(d<1.){
    vec3 n=vec3(p,sqrt(1.-d*d));
    float a=uT*.02;
    vec3 q=vec3(n.x*cos(a)+n.z*sin(a),n.y,-n.x*sin(a)+n.z*cos(a));
    float w=fbm(q*2.+uSeed);
    float terr=fbm(q*3.2+w*.9+uSeed);
    float bands=.5+.5*sin(q.y*uBands*3.14159+w*5.*uNoise+uSeed*3.);
    float m=uBands>.5?mix(terr,bands,.72):smoothstep(.40,.64,terr);
    vec3 base=mix(uA,uB,m);
    float ndl=dot(n,L);
    float term=smoothstep(-.08,.6,ndl);
    float rim=pow(1.-n.z,3.);
    col=base*(.035+1.15*term)+uAtm*rim*uAtmK*(.18+.9*term);
    alpha=1.-smoothstep(.992,1.,d);
  }
  float g=step(1.,d)*exp(-(d-1.)*10.);
  vec2 dir=normalize(p+1e-4);
  float lit=clamp(dot(dir,normalize(uL))*.55+.55,0.,1.);
  vec3 glow=uAtm*g*uAtmK*.5*lit;
  vec3 oc=col*alpha+glow*(1.-alpha);
  float oa=max(alpha,clamp(g*uAtmK*.45*lit,0.,1.));
  gl_FragColor=vec4(oc,oa)*uOp;
}`;
    const sh = (t, s) => { const o = gl.createShader(t); gl.shaderSource(o, s); gl.compileShader(o); if (!gl.getShaderParameter(o, gl.COMPILE_STATUS)) console.error(gl.getShaderInfoLog(o)); return o; };
    prog = gl.createProgram(); gl.attachShader(prog, sh(gl.VERTEX_SHADER, vs)); gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, fs)); gl.linkProgram(prog);
    gl.useProgram(prog);
    const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const a = gl.getAttribLocation(prog, 'a'); gl.enableVertexAttribArray(a); gl.vertexAttribPointer(a, 2, gl.FLOAT, false, 0, 0);
    ['uC', 'uR', 'uT', 'uBands', 'uNoise', 'uAtmK', 'uSeed', 'uA', 'uB', 'uAtm', 'uL', 'uOp'].forEach(n => loc[n] = gl.getUniformLocation(prog, n));
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  }

  const lerp = (a, b, f) => a + (b - a) * f;
  function ease(dt) {
    const f = reduce ? 1 : 1 - Math.pow(.0025, dt);   // frame-rate independent
    const c = Stage.cur, t = Stage.tgt;
    for (const k in t) {
      if (Array.isArray(t[k])) c[k] = c[k].map((v, i) => lerp(v, t[k][i], f));
      else if (typeof t[k] === 'number') c[k] = lerp(c[k], t[k], f);
    }
  }

  /* ---------- frame ---------- */
  let last = performance.now(), T = 0;
  function frame(now) {
    const dt = Math.min((now - last) / 1000, .1); last = now; T += dt;
    ease(dt);
    const c = Stage.cur;
    const R = Math.min(c.r * H, W * .3);
    const cx = c.x * W, cy = c.y * H;
    const sx = c.sx * W, sy = c.sy * H;
    Stage.px = { cx, cy, r: R, sx, sy };

    /* sky */
    sctx.setTransform(DPR, 0, 0, DPR, 0, 0);
    sctx.clearRect(0, 0, W, H);
    for (const s of stars) {
      const tw = .55 + .45 * Math.sin(T * s.s + s.p);
      const x = (s.x * W + mx * 14 * s.d + W) % W, y = (s.y * H + my * 10 * s.d + H) % H;
      sctx.globalAlpha = (.25 + .6 * s.d) * tw * (c.op > .05 ? 1 : .9);
      sctx.fillStyle = s.hue ? '#b9c6ff' : '#ffffff';
      sctx.beginPath(); sctx.arc(x, y, s.r, 0, 6.283); sctx.fill();
    }
    sctx.globalAlpha = 1;
    if (c.sop > .01) drawFlare(sctx, sx, sy, c);

    /* planet */
    if (gl) {
      gl.viewport(0, 0, pc.width, pc.height); gl.disable(gl.SCISSOR_TEST); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
      if (c.op > .01) {
        const box = R * 1.9;
        const x0 = Math.max(0, Math.floor((cx - box) * DPR)), y0 = Math.max(0, Math.floor((H - cy - box) * DPR));
        const w = Math.min(pc.width - x0, Math.ceil(box * 2 * DPR)), h = Math.min(pc.height - y0, Math.ceil(box * 2 * DPR));
        gl.enable(gl.SCISSOR_TEST); gl.scissor(x0, y0, w, h);
        gl.uniform2f(loc.uC, cx * DPR, (H - cy) * DPR); gl.uniform1f(loc.uR, R * DPR);
        gl.uniform1f(loc.uT, T); gl.uniform1f(loc.uBands, c.bands); gl.uniform1f(loc.uNoise, c.noise);
        gl.uniform1f(loc.uAtmK, c.atmK); gl.uniform1f(loc.uSeed, c.seed);
        gl.uniform3fv(loc.uA, c.A); gl.uniform3fv(loc.uB, c.B); gl.uniform3fv(loc.uAtm, c.atm);
        const lx = sx - cx, ly = -(sy - cy); const ll = Math.hypot(lx, ly) || 1;
        gl.uniform2f(loc.uL, lx / ll, ly / ll); gl.uniform1f(loc.uOp, c.op);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      }
    }

    /* ring + dot */
    rctx.setTransform(DPR, 0, 0, DPR, 0, 0); rctx.clearRect(0, 0, W, H);
    if (c.ringOp > .01 && c.op > .01) drawRing(rctx, cx, cy, R, c, T);

    for (const f of Stage.frameHooks) f(T, dt);
    requestAnimationFrame(frame);
  }

  function drawFlare(g, x, y, c) {
    const col = c.star.map(v => Math.round(v * 255));
    const I = c.sop * (1 - c.dim);
    const rgba = a => `rgba(${col[0]},${col[1]},${col[2]},${a})`;
    g.save(); g.globalCompositeOperation = 'lighter';
    let r = 260 * (.6 + .4 * I);
    let gr = g.createRadialGradient(x, y, 0, x, y, r);
    gr.addColorStop(0, rgba(.55 * I)); gr.addColorStop(.18, rgba(.22 * I)); gr.addColorStop(1, rgba(0));
    g.fillStyle = gr; g.fillRect(x - r, y - r, r * 2, r * 2);
    const L = 420 * I;
    for (const [dx, dy] of [[1, 0], [0, 1]]) {
      const lg = g.createLinearGradient(x - dx * L, y - dy * L, x + dx * L, y + dy * L);
      lg.addColorStop(0, rgba(0)); lg.addColorStop(.5, rgba(.85 * I)); lg.addColorStop(1, rgba(0));
      g.strokeStyle = lg; g.lineWidth = 1.2; g.beginPath(); g.moveTo(x - dx * L, y - dy * L); g.lineTo(x + dx * L, y + dy * L); g.stroke();
    }
    gr = g.createRadialGradient(x, y, 0, x, y, 18);
    gr.addColorStop(0, `rgba(255,255,255,${.95 * I})`); gr.addColorStop(.4, rgba(.6 * I)); gr.addColorStop(1, rgba(0));
    g.fillStyle = gr; g.fillRect(x - 20, y - 20, 40, 40);
    g.restore();
  }

  function drawRing(g, cx, cy, R, c, T) {
    const a = R * 1.62, b = R * .5, rot = c.tilt;
    const pt = th => {
      const x = Math.cos(th) * a, y = Math.sin(th) * b;
      return [cx + x * Math.cos(rot) - y * Math.sin(rot), cy + x * Math.sin(rot) + y * Math.cos(rot)];
    };
    g.save(); g.globalAlpha = c.ringOp;
    // back half (behind planet) fainter, front half brighter – drawn over planet
    for (const [s, e, al] of [[Math.PI, 2 * Math.PI, .22], [0, Math.PI, .72]]) {
      g.beginPath();
      for (let i = 0; i <= 90; i++) { const th = s + (e - s) * i / 90; const [x, y] = pt(th); i ? g.lineTo(x, y) : g.moveTo(x, y); }
      const lg = g.createLinearGradient(cx - a, cy, cx + a, cy);
      lg.addColorStop(0, `rgba(170,150,255,0)`); lg.addColorStop(.5, `rgba(210,215,255,${al})`); lg.addColorStop(1, `rgba(170,150,255,0)`);
      g.strokeStyle = lg; g.lineWidth = 1.3; g.stroke();
    }
    const ph = Stage.autoPhase ? (T / 9) % 1 : Stage.phase;
    const th = ph * 2 * Math.PI + Math.PI / 2;      // phase 0 → front-centre
    const [x, y] = pt(th);
    Stage.px.ringPt = [x, y]; Stage.px.ringFront = Math.sin(th) > 0;
    const grd = g.createRadialGradient(x, y, 0, x, y, 16);
    grd.addColorStop(0, 'rgba(255,255,255,.95)'); grd.addColorStop(.25, 'rgba(180,170,255,.7)'); grd.addColorStop(1, 'rgba(120,110,255,0)');
    g.fillStyle = grd; g.fillRect(x - 16, y - 16, 32, 32);
    g.restore();
  }

  requestAnimationFrame(frame);
})();
