/* Interactive widgets of the course. The "Python" widgets call the API of python/server.py. */
(function () {
  "use strict";

  // =========================================================================
  //  Pure maths (testable under node): 2D toy with the EXACT posterior
  // =========================================================================
  // p0 = N(0, I), p1 = finite set of points Y (empirical distribution).
  // Posterior of x1 given x_α : w_i ∝ exp(-||x_α - α y_i||² / (2 (1-α)²)).
  function rngMaker(seed) {
    let s = seed >>> 0;
    return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
  }
  function gauss(rng) {
    let u = 0; while (u === 0) u = rng();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
  }
  function toyData(kind, N, seed) {
    const rng = rngMaker(seed), P = [];
    for (let i = 0; i < N; i++) {
      if (kind === "moons") {
        const t = Math.PI * rng(), up = i % 2 === 0;
        const x = up ? Math.cos(t) : 1 - Math.cos(t), y = up ? Math.sin(t) : 0.45 - Math.sin(t);
        P.push([4.2 + 1.7 * (x - 0.5) + 0.07 * gauss(rng), 1.7 * (y - 0.35) + 0.07 * gauss(rng)]);
      } else if (kind === "spiral") {
        const t = 0.5 + 3.2 * Math.PI * rng(), r = 0.32 * t;
        P.push([4.6 + r * Math.cos(t) * 0.85 + 0.05 * gauss(rng), r * Math.sin(t) * 0.85 + 0.05 * gauss(rng)]);
      } else { // clusters
        const C = [[3.4, 1.9], [3.9, -1.7], [5.8, 0.2]], c = C[Math.floor(rng() * 3)];
        P.push([c[0] + 0.33 * gauss(rng), c[1] + 0.33 * gauss(rng)]);
      }
    }
    return P;
  }
  function posterior(Y, x, a) {
    const om = Math.max(1 - a, 1e-3), s2 = 2 * om * om, M = Y.length, w = new Float64Array(M);
    let mx = -Infinity;
    for (let i = 0; i < M; i++) {
      const dx = x[0] - a * Y[i][0], dy = x[1] - a * Y[i][1];
      w[i] = -(dx * dx + dy * dy) / s2; if (w[i] > mx) mx = w[i];
    }
    let Z = 0; for (let i = 0; i < M; i++) { w[i] = Math.exp(w[i] - mx); Z += w[i]; }
    let b1x = 0, b1y = 0;
    for (let i = 0; i < M; i++) { w[i] /= Z; b1x += w[i] * Y[i][0]; b1y += w[i] * Y[i][1]; }
    const x1b = [b1x, b1y], x0b = [(x[0] - a * b1x) / om, (x[1] - a * b1y) / om];
    return { w, x1b, x0b };
  }
  function sampleIdx(w, rng) {
    let r = rng(), c = 0;
    for (let i = 0; i < w.length; i++) { c += w[i]; if (r <= c) return i; }
    return w.length - 1;
  }
  // Algorithm 1 (stochastic) or 2 (deterministic), α_t = t/T. Returns [N][T+1][2].
  function toyRun(Y, X0, T, mode, seed) {
    const rng = rngMaker(seed), out = [];
    for (const x0init of X0) {
      let x = x0init.slice(); const path = [x.slice()];
      for (let t = 0; t < T; t++) {
        const a = t / T, an = (t + 1) / T, P = posterior(Y, x, a);
        let x0, x1;
        if (mode === "stoch") {
          x1 = Y[sampleIdx(P.w, rng)]; const om = Math.max(1 - a, 1e-3);
          x0 = [(x[0] - a * x1[0]) / om, (x[1] - a * x1[1]) / om];
        } else { x0 = P.x0b; x1 = P.x1b; }
        x = [(1 - an) * x0[0] + an * x1[0], (1 - an) * x0[1] + an * x1[1]];
        path.push(x);
      }
      out.push(path);
    }
    return out;
  }
  function alphaSchedule(kind, T) {
    const r = [];
    for (let t = 0; t <= T; t++) {
      const s = t / T;
      r.push(kind === "cosine" ? 1 - Math.cos(s * Math.PI / 2) : kind === "quadratic" ? s * s : s);
    }
    return r;
  }
  if (typeof module !== "undefined") module.exports = { toyData, posterior, toyRun, rngMaker, gauss, alphaSchedule };
  if (typeof document === "undefined") return;

  // =========================================================================
  //  DOM / API utilities
  // =========================================================================
  const h = (tag, props = {}, ...kids) => {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(props)) {
      if (k === "class") e.className = v;
      else if (k === "html") e.innerHTML = v;
      else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
      else e.setAttribute(k, v);
    }
    for (const k of kids.flat()) if (k != null) e.append(k.nodeType ? k : document.createTextNode(k));
    return e;
  };
  async function api(path, params = {}) {
    const qs = new URLSearchParams(params).toString();
    let r;
    try { r = await fetch("/api/" + path + "?" + qs); }
    catch (e) { throw new Error("Python server unreachable: run “python python/server.py” and open http://localhost:8000"); }
    let j; try { j = await r.json(); } catch (e) { throw new Error("Invalid response (open the course via http://localhost:8000, not file://)"); }
    if (j.error) throw new Error(j.error);
    return j;
  }
  const b64 = (s) => { const bin = atob(s), u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return u; };
  function gray(canvas, u8, off, w = 28, hh = 28) {
    canvas.width = w; canvas.height = hh;
    const ctx = canvas.getContext("2d"), id = ctx.createImageData(w, hh);
    for (let i = 0; i < w * hh; i++) { const v = u8[off + i]; id.data[4 * i] = id.data[4 * i + 1] = id.data[4 * i + 2] = v; id.data[4 * i + 3] = 255; }
    ctx.putImageData(id, 0, 0);
  }
  const imgCanvas = (size) => { const c = h("canvas", { class: "img", width: 28, height: 28 }); c.style.width = c.style.height = size + "px"; return c; };
  const cell = (canvas, label) => h("div", { class: "cell" }, canvas, label != null ? h("div", {}, label) : null);

  const FRIENDLY = {
    iadb_d: "IADB (d): x1−x0 ★", iadb_b: "IADB (b): noise x0 (≈ DDIM)", iadb_c: "IADB (c): image x1",
    iadb_a: "IADB (a): (x0,x1) naive", iadb_d_notime: "(d) without α", iadb_d_reflow: "(d) + reflow",
    ae: "AE: z ~ fitted Gaussian", vae: "VAE: z ~ N(0,I)", dae: "denoising AE", latent_iadb: "latent IADB (AE)", gan: "GAN",
    iadb_d_cond: "(d) class-conditional (unguided)", real: "real images (held out)",
  };
  let statusP = null;
  const getStatus = () => (statusP = statusP || api("status").catch((e) => { statusP = null; throw e; }));
  async function fillModelSelect(sel, list, selected) {
    let avail = [];
    try { avail = (await getStatus()).checkpoints.map((c) => c.name); } catch (e) { /* message shown by the buttons */ }
    sel.innerHTML = "";
    for (const m of list) {
      const o = h("option", { value: m }, (FRIENDLY[m] || m) + (avail.includes(m) || !avail.length ? "" : " (not trained)"));
      sel.append(o);
    }
    sel.value = selected && list.includes(selected) ? selected : list[0];
  }
  const modelsOf = (root, def) => (root.dataset.models || def).split(",").map((s) => s.trim());
  function runBtn(btn, statusEl, fn) {
    return async () => {
      btn.disabled = true; statusEl.classList.remove("err"); statusEl.textContent = "Computing…";
      const t0 = performance.now();
      try { await fn(); statusEl.textContent = `OK (${((performance.now() - t0) / 1000).toFixed(1)} s)`; }
      catch (e) { statusEl.classList.add("err"); statusEl.textContent = e.message; }
      finally { btn.disabled = false; }
    };
  }
  const num = (v, a, b, d) => { const x = parseFloat(v); return isNaN(x) ? d : Math.min(b, Math.max(a, x)); };
  const randSeed = () => Math.floor(Math.random() * 9999);
  const lab = (text, input) => h("label", {}, text, input);
  const slideBounds = (root) => root.closest("section");

  // =========================================================================
  //  Widget 1: generation with a step slider  (.w-gen)
  // =========================================================================
  function initGen(root) {
    const d = root.dataset, size = +d.size || 72;
    const sel = h("select"), T = h("input", { type: "number", min: 1, max: 512, value: d.t || 32 });
    const n = h("input", { type: "number", min: 1, max: 32, value: d.n || 6 }), seed = h("input", { type: "number", value: d.seed || 1 });
    const sch = h("select", {}, ...["uniform", "cosine", "quadratic"].map((s) => h("option", { value: s }, s)));
    const sol = h("select", {}, h("option", { value: "euler" }, "Euler (order 1)"), h("option", { value: "midpoint" }, "Midpoint (order 2)"));
    const eta = h("input", { type: "number", min: 0, max: 1, step: 0.25, value: d.eta || 0, title: "0 = deterministic ODE (DDIM); 1 = DDPM-like (fresh noise at every step, Euler only)" });
    sch.value = d.schedule || "uniform"; sol.value = d.solver || "euler";
    fillModelSelect(sel, modelsOf(root, "iadb_d"), d.model);
    const btn = h("button", {}, "▶ Generate"), dice = h("button", { class: "sec", title: "another seed" }, "🎲"), play = h("button", { class: "sec" }, "⏯ Play");
    const status = h("span", { class: "status" });
    const slider = h("input", { type: "range", min: 0, max: 32, value: 0 }), sl = h("span", {});
    const rowX = h("div", { class: "strip" }), rowH = h("div", { class: "strip" });
    const labX = h("div", { class: "lab" }, "current state x_α"), labH = h("div", { class: "lab" }, "x̄1: the image the model already “sees”");
    const ctrl = h("div", { class: "ctrl" }, lab("model", sel), lab("T", T), lab("n", n), lab("seed", seed), dice,
      d.noctrl ? null : [lab("schedule", sch), lab("solver", sol), lab("η (stochastic)", eta)], btn, status);
    const sliderRow = h("div", { class: "ctrl" }, play, slider, sl);
    root.append(ctrl, h("div", { class: "row" }, labX, rowX), h("div", { class: "row hhat" }, labH, rowH), sliderRow);
    let S = null, timer = null;
    const draw = (t) => {
      if (!S) return;
      const px = 28 * 28;
      S.cx.forEach((c, i) => gray(c, S.frames, (t * S.n + i) * px));
      if (S.xhat) S.ch.forEach((c, i) => (t < S.T ? gray(c, S.xhat, (t * S.n + i) * px) : gray(c, S.frames, (S.T * S.n + i) * px)));
      sl.textContent = S.T ? `step ${t}/${S.T}   α = ${S.alphas[t].toFixed(3)}` + (t === 0 ? "  (pure noise)" : t === S.T ? "  (result)" : "") : "single-pass generation";
    };
    const go = runBtn(btn, status, async () => {
      clearInterval(timer);
      const r = await api("generate", { model: sel.value, n: num(n.value, 1, 32, 6), T: num(T.value, 1, 512, 32), seed: seed.value || 0, schedule: sch.value, solver: sol.value, eta: num(eta.value, 0, 1, 0), nseed: seed.value || 0 });
      S = { frames: b64(r.frames), xhat: r.x1hat ? b64(r.x1hat) : null, n: r.n, T: r.T, alphas: r.alphas };
      S.cx = []; S.ch = []; rowX.innerHTML = ""; rowH.innerHTML = "";
      for (let i = 0; i < r.n; i++) { const c = imgCanvas(size); S.cx.push(c); rowX.append(c); if (S.xhat) { const c2 = imgCanvas(size); S.ch.push(c2); rowH.append(c2); } }
      root.querySelector(".hhat").style.display = S.xhat ? "" : "none";
      sliderRow.style.display = S.T ? "" : "none";
      slider.max = S.T; slider.value = 0; draw(0);
    });
    btn.onclick = go;
    dice.onclick = () => { seed.value = randSeed(); go(); };
    slider.oninput = () => draw(+slider.value);
    play.onclick = () => {
      if (!S || !S.T) return;
      clearInterval(timer); let t = 0; slider.value = 0;
      timer = setInterval(() => { t++; slider.value = t; draw(t); if (t >= S.T) clearInterval(timer); }, Math.max(40, 4000 / S.T));
    };
  }

  // =========================================================================
  //  Widget 2: same noise, different number of steps  (.w-steps)
  // =========================================================================
  function initSteps(root) {
    const d = root.dataset, size = +d.size || 52;
    const multi = d.multi ? d.multi.split(",") : null;
    const sel = h("select"), n = h("input", { type: "number", min: 1, max: 16, value: d.n || 5 }), seed = h("input", { type: "number", value: d.seed || 3 });
    const Ts = h("input", { type: "text", value: d.ts || "1,2,4,8,16,32,64", size: 18 });
    if (!multi) fillModelSelect(sel, modelsOf(root, "iadb_d"), d.model);
    const btn = h("button", {}, "▶ Compare"), status = h("span", { class: "status" }), out = h("div", { style: "display:flex;gap:2em;flex-wrap:wrap" });
    root.append(h("div", { class: "ctrl" }, multi ? null : lab("model", sel), lab("T", Ts), lab("n", n), lab("seed", seed), btn, status), out);
    btn.onclick = runBtn(btn, status, async () => {
      out.innerHTML = "";
      for (const m of multi || [sel.value]) {
        const r = await api("steps_compare", { model: m, Ts: Ts.value, n: num(n.value, 1, 16, 5), seed: seed.value || 0, schedule: d.schedule || "uniform", solver: d.solver || "euler" });
        const u = b64(r.imgs), g = h("div", {}, h("div", { class: "hint" }, FRIENDLY[m] || m));
        r.Ts.forEach((T, ti) => {
          const strip = h("div", { class: "strip" });
          for (let i = 0; i < r.n; i++) { const c = imgCanvas(size); gray(c, u, (ti * r.n + i) * 784); strip.append(c); }
          g.append(h("div", { class: "row", style: "margin:1px 0" }, h("div", { class: "lab", style: "width:3.6em" }, "T = " + T), strip));
        });
        out.append(g);
      }
    });
  }

  // =========================================================================
  //  Widget 3: one noising/denoising step  (.w-step)
  // =========================================================================
  function initStep(root) {
    const d = root.dataset, size = +d.size || 96;
    const sel = h("select"), idx = h("input", { type: "number", min: 0, max: 1999, value: d.idx || 7 }), seed = h("input", { type: "number", value: d.seed || 2 });
    fillModelSelect(sel, modelsOf(root, "iadb_d"), d.model);
    const a = h("input", { type: "range", min: 0.05, max: 0.95, step: 0.05, value: 0.4 }), da = h("input", { type: "range", min: 0.05, max: 0.6, step: 0.05, value: 0.2 });
    const va = h("span", {}, "0.40"), vda = h("span", {}, "0.20"), status = h("span", { class: "status" }), btn = h("button", {}, "▶ Compute");
    const names = ["x1", "x0", "xa", "x1bar", "x0bar", "xnext", "xnext_true"];
    const caps = ["image x₁", "noise x₀", "mix x_α", "estimated x̄₁", "estimated x̄₀", "x_{α+Δα} (model)", "x_{α+Δα} (ideal)"];
    const cv = {}, strip = h("div", { class: "strip", style: "align-items:flex-start" });
    const ar = () => h("div", { class: "arrow" }, "→");
    names.forEach((k, i) => { cv[k] = imgCanvas(size); strip.append(cell(cv[k], caps[i])); if (i === 1 || i === 2 || i === 4) strip.append(ar()); });
    root.append(h("div", { class: "ctrl" }, lab("model", sel), lab("digit #", idx), lab("seed", seed), lab("α", a), va, lab("Δα", da), vda, btn, status), strip,
      h("div", { class: "hint" }, "How to read: mix x₁ and x₀ (noising) → the network D(x_α, α) estimates x̄₁ and x̄₀ → re-mix with α+Δα (one step of the algorithm). The smaller α, the blurrier x̄₁."));
    const go = runBtn(btn, status, async () => {
      const r = await api("step", { model: sel.value, idx: idx.value, alpha: a.value, dalpha: da.value, seed: seed.value });
      names.forEach((k) => gray(cv[k], b64(r[k]), 0));
    });
    btn.onclick = go;
    let tm; const lazy = () => { va.textContent = (+a.value).toFixed(2); vda.textContent = (+da.value).toFixed(2); clearTimeout(tm); tm = setTimeout(go, 200); };
    a.oninput = da.oninput = lazy; idx.onchange = seed.onchange = sel.onchange = go;
  }

  // =========================================================================
  //  Widget 4: full process, noising then iterative denoising  (.w-film)
  // =========================================================================
  function initFilm(root) {
    const d = root.dataset;
    const sel = h("select"), idx = h("input", { type: "number", min: 0, max: 1999, value: d.idx || 3 }), seed = h("input", { type: "number", value: d.seed || 5 });
    const T = h("input", { type: "number", min: 2, max: 256, value: d.t || 20 }), a0 = h("input", { type: "range", min: 0, max: 0.9, step: 0.1, value: 0 });
    fillModelSelect(sel, modelsOf(root, "iadb_d"), d.model);
    const va0 = h("span", {}, "0.0"), btn = h("button", {}, "▶ Noise then denoise"), status = h("span", { class: "status" });
    const fw = h("div", { class: "strip" }), bw = h("div", { class: "strip" }), big = imgCanvas(150), bigLab = h("div", { class: "hint" });
    const slider = h("input", { type: "range", min: 0, max: 20, value: 0, style: "width:100%" });
    root.append(h("div", { class: "ctrl" }, lab("model", sel), lab("digit #", idx), lab("seed", seed), lab("T", T), lab("start α of denoising", a0), va0, btn, status),
      h("div", { style: "display:flex;gap:1.2em;align-items:flex-start" },
        h("div", { style: "flex:1" },
          h("div", { class: "hint" }, "Noising (forward): x_α = (1−α) x₀ + α x₁ ,  α: 1 → 0  — easy, no AI"), fw,
          h("div", { class: "hint", style: "margin-top:.6em" }, "Denoising (backward): x_{α+Δα} = x_α + Δα · D(x_α, α) ,  α: α₀ → 1  — learned"), bw),
        h("div", {}, big, bigLab, slider)));
    let S = null;
    const draw = (t) => { if (S) { gray(big, S.frames, t * 784); bigLab.textContent = `step ${t}/${S.T}  α = ${S.alphas[t].toFixed(2)}`; } };
    a0.oninput = () => (va0.textContent = (+a0.value).toFixed(1));
    btn.onclick = runBtn(btn, status, async () => {
      const f = await api("forward", { idx: idx.value, T: 10, seed: seed.value });
      const r = await api("denoise", { model: sel.value, idx: idx.value, alpha0: a0.value, T: num(T.value, 2, 256, 20), seed: seed.value });
      const fu = b64(f.frames); fw.innerHTML = bw.innerHTML = "";
      for (let t = 10; t >= 0; t--) { const c = imgCanvas(56); gray(c, fu, t * 784); fw.append(cell(c, "α=" + (t / 10).toFixed(1))); }
      S = { frames: b64(r.frames), alphas: r.alphas, T: r.T };
      for (let i = 0; i <= 10; i++) { const t = Math.round(i * r.T / 10), c = imgCanvas(56); gray(c, S.frames, t * 784); bw.append(cell(c, "α=" + r.alphas[t].toFixed(2))); }
      slider.max = r.T; slider.value = 0; draw(0);
    });
    slider.oninput = () => draw(+slider.value);
  }

  // =========================================================================
  //  Widget 5: MNIST trajectories projected in 2D  (.w-traj)
  // =========================================================================
  const PAL = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948", "#b07aa1", "#ff9da7", "#9c755f", "#7f7f7f"];
  function initTraj(root) {
    const d = root.dataset, sel = h("select"), T = h("input", { type: "number", min: 1, max: 256, value: d.t || 48 }), n = h("input", { type: "number", min: 10, max: 400, value: d.n || 150 });
    const seed = h("input", { type: "number", value: 1 });
    fillModelSelect(sel, modelsOf(root, "iadb_d"), d.model);
    const btn = h("button", {}, "▶ Compute"), play = h("button", { class: "sec" }, "⏯"), status = h("span", { class: "status" });
    const slider = h("input", { type: "range", min: 0, max: 48, value: 0 }), sl = h("span", {});
    const cv = h("canvas", { class: "plot", width: 900, height: 360 });
    root.append(h("div", { class: "ctrl" }, lab("model", sel), lab("T", T), lab("trajectories", n), lab("seed", seed), btn, status),
      cv, h("div", { class: "ctrl" }, play, slider, sl),
      h("div", { class: "hint" }, "2D projection of pixel space: horizontal axis = direction “noise → mean image”, vertical axis = 1st principal component of the digits. Colour = digit reached at the end."));
    let S = null, timer = null;
    const draw = (t) => {
      if (!S) return;
      const g = cv.getContext("2d"), W = cv.width, H = cv.height; g.clearRect(0, 0, W, H);
      const all = [...S.data, ...S.noise, ...S.traj.flat()];
      const xs = all.map((p) => p[0]), ys = all.map((p) => p[1]);
      const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys), pad = 30;
      const sc = Math.min((W - 2 * pad) / (x1 - x0), (H - 2 * pad) / (y1 - y0));
      const X = (v) => pad + (v - x0) * sc + ((W - 2 * pad) - (x1 - x0) * sc) / 2, Y = (v) => H - pad - (v - y0) * sc - ((H - 2 * pad) - (y1 - y0) * sc) / 2;
      g.fillStyle = "rgba(47,111,219,.35)"; S.noise.forEach((p) => { g.beginPath(); g.arc(X(p[0]), Y(p[1]), 3, 0, 7); g.fill(); });
      g.fillStyle = "rgba(217,130,43,.35)"; S.data.forEach((p) => { g.beginPath(); g.arc(X(p[0]), Y(p[1]), 3, 0, 7); g.fill(); });
      g.lineWidth = 1.4;
      S.traj.forEach((path, i) => {
        g.strokeStyle = PAL[S.cls[i]]; g.globalAlpha = .55; g.beginPath();
        path.slice(0, t + 1).forEach((p, k) => (k ? g.lineTo(X(p[0]), Y(p[1])) : g.moveTo(X(p[0]), Y(p[1])))); g.stroke();
        g.globalAlpha = 1; g.fillStyle = PAL[S.cls[i]]; g.beginPath(); g.arc(X(path[t][0]), Y(path[t][1]), 3.5, 0, 7); g.fill();
      });
      g.fillStyle = "#2f6fdb"; g.font = "600 17px system-ui"; g.fillText("noise N(0,I)", X(S.noise.reduce((a, p) => a + p[0], 0) / S.noise.length) - 40, H - 8);
      g.fillStyle = "#d9822b"; g.fillText("images (MNIST)", W - 150, 22);
      sl.textContent = `step ${t}/${S.T}  (α = ${(t / S.T).toFixed(2)})`;
    };
    btn.onclick = runBtn(btn, status, async () => {
      clearInterval(timer);
      S = await api("trajectories", { model: sel.value, n: n.value, T: T.value, seed: seed.value, schedule: d.schedule || "uniform" });
      slider.max = S.T; slider.value = S.T; draw(S.T);
    });
    slider.oninput = () => draw(+slider.value);
    play.onclick = () => { if (!S) return; clearInterval(timer); let t = 0; timer = setInterval(() => { slider.value = t; draw(t); if (++t > S.T) clearInterval(timer); }, 60); };
  }

  // =========================================================================
  //  Widget 6: denoising auto-encoder  (.w-ae)
  // =========================================================================
  function initAE(root) {
    const d = root.dataset, size = +d.size || 64, sel = h("select"), sig = h("input", { type: "range", min: 0, max: 1.2, step: 0.1, value: 0.5 });
    const vs = h("span", {}, "0.5"), idx = h("input", { type: "number", min: 0, max: 1900, value: 10 }), seed = h("input", { type: "number", value: 1 });
    fillModelSelect(sel, modelsOf(root, "dae,ae"), d.model);
    const btn = h("button", {}, "▶ Restore"), status = h("span", { class: "status" });
    const rows = ["orig", "noisy", "recon"], labs = ["original image", "noisy input x + σ·ε", "auto-encoder output"], out = h("div", {});
    root.append(h("div", { class: "ctrl" }, lab("model", sel), lab("σ (noise)", sig), vs, lab("images from #", idx), lab("seed", seed), btn, status), out);
    const go = runBtn(btn, status, async () => {
      const r = await api("ae_restore", { model: sel.value, n: 8, idx: idx.value, sigma: sig.value, seed: seed.value });
      out.innerHTML = "";
      rows.forEach((k, j) => { const u = b64(r[k]), s = h("div", { class: "strip" }); for (let i = 0; i < r.n; i++) { const c = imgCanvas(size); gray(c, u, i * 784); s.append(c); } out.append(h("div", { class: "row" }, h("div", { class: "lab" }, labs[j]), s)); });
    });
    btn.onclick = go; let tm; sig.oninput = () => { vs.textContent = (+sig.value).toFixed(1); clearTimeout(tm); tm = setTimeout(go, 250); };
  }

  // =========================================================================
  //  Widget 7: comparison of variants (a)(b)(c)(d)  (.w-variants)
  // =========================================================================
  function initVariants(root) {
    const d = root.dataset, models = modelsOf(root, "iadb_a,iadb_b,iadb_c,iadb_d"), Ts = (d.ts || "2,4,8,16,64,256").split(",").map(Number);
    const n = 3, seed = h("input", { type: "number", value: d.seed || 4 }), btn = h("button", {}, "▶ Compare the 4 variants"), status = h("span", { class: "status" }), out = h("div", {});
    root.append(h("div", { class: "ctrl" }, lab("seed", seed), btn, status), out);
    btn.onclick = runBtn(btn, status, async () => {
      out.innerHTML = "";
      const head = h("div", { class: "row" }, h("div", { class: "lab", style: "width:11em" }, ""), ...Ts.map((T) => h("div", { class: "grp", style: `width:${n * 52}px` }, "T = " + T)));
      out.append(head);
      for (const m of models) {
        let r; try { r = await api("steps_compare", { model: m, Ts: Ts.join(","), n, seed: seed.value }); } catch (e) { out.append(h("div", { class: "status err" }, m + " : " + e.message)); continue; }
        const u = b64(r.imgs), row = h("div", { class: "row" }, h("div", { class: "lab", style: "width:11em" }, FRIENDLY[m]));
        Ts.forEach((T, ti) => { const g = h("div", { class: "grp" }), s = h("div", { class: "strip" }); for (let i = 0; i < n; i++) { const c = imgCanvas(48); gray(c, u, (ti * n + i) * 784); s.append(c); } g.append(s); row.append(g); });
        out.append(row);
      }
    });
  }

  // =========================================================================
  //  Widget 8: test loss as a function of α, per model  (.w-loss)
  // =========================================================================
  function initLoss(root) {
    const d = root.dataset, models = modelsOf(root, "iadb_d,iadb_b,iadb_c");
    const space = h("select", {}, h("option", { value: "v" }, "v = x₁ − x₀ (common scale)"), h("option", { value: "x1" }, "x̄₁ (image)"), h("option", { value: "x0" }, "x̄₀ (noise)"));
    const logy = h("input", { type: "checkbox", checked: "" }), btn = h("button", {}, "▶ Measure"), status = h("span", { class: "status" });
    const cv = h("canvas", { class: "plot", width: 680, height: 380 });
    root.append(h("div", { class: "ctrl" }, lab("error on", space), lab("log scale", logy), btn, status), cv,
      h("div", { class: "hint" }, "Mean squared error per pixel on held-out MNIST images, fresh noise, for each α bin. Every model is converted to (x̄₀, x̄₁) first, so the curves are comparable."));
    let R = [];
    const draw = () => {
      const g = cv.getContext("2d"), W = cv.width, H = cv.height, L = 62, B = 40, Tp = 14, Rt = 14; g.clearRect(0, 0, W, H);
      if (!R.length) { g.fillStyle = "#6b7280"; g.font = "16px system-ui"; g.fillText("Click ▶ Measure", W / 2 - 60, H / 2); return; }
      const key = "mse_" + space.value, lg = logy.checked, f = (v) => (lg ? Math.log10(Math.max(v, 1e-5)) : v);
      const vals = R.flatMap((r) => r[key]).map(f);
      let y0 = Math.min(...vals), y1 = Math.max(...vals); if (!lg) y0 = 0; if (y1 - y0 < 1e-9) y1 = y0 + 1;
      const X = (a) => L + a * (W - L - Rt), Y = (v) => H - B - (f(v) - y0) / (y1 - y0) * (H - B - Tp);
      g.strokeStyle = "#999"; g.lineWidth = 1; g.beginPath(); g.moveTo(L, Tp); g.lineTo(L, H - B); g.lineTo(W - Rt, H - B); g.stroke();
      g.fillStyle = "#555"; g.font = "13px system-ui";
      [0, .25, .5, .75, 1].forEach((a) => g.fillText(a.toFixed(2), X(a) - 12, H - B + 16)); g.fillText("α", W - Rt - 10, H - B - 6);
      for (let i = 0; i <= 4; i++) { const v = y0 + (y1 - y0) * i / 4, py = H - B - i / 4 * (H - B - Tp); g.fillText(lg ? (10 ** v).toPrecision(2) : v.toPrecision(2), 6, py + 4);
        g.strokeStyle = "#eee"; g.beginPath(); g.moveTo(L + 1, py); g.lineTo(W - Rt, py); g.stroke(); }
      R.forEach((r, k) => {
        g.strokeStyle = g.fillStyle = PAL[k % PAL.length]; g.lineWidth = 2.2; g.beginPath();
        r.alphas.forEach((a, i) => (i ? g.lineTo(X(a), Y(r[key][i])) : g.moveTo(X(a), Y(r[key][i])))); g.stroke();
        r.alphas.forEach((a, i) => { g.beginPath(); g.arc(X(a), Y(r[key][i]), 2.6, 0, 7); g.fill(); });
        g.font = "600 14px system-ui"; g.fillText(FRIENDLY[r.model] || r.model, W - 230, Tp + 16 + 19 * k);
      });
    };
    btn.onclick = runBtn(btn, status, async () => {
      R = []; const errs = [];
      for (const m of models) {
        try { R.push(await api("loss_profile", { model: m, n: +d.n || 256, K: +d.k || 24, seed: d.seed || 1 })); }
        catch (e) { errs.push(m + ": " + e.message); }
        draw();
      }
      if (errs.length) throw new Error(errs.join(" · "));
    });
    space.onchange = logy.onchange = draw; draw();
  }

  // =========================================================================
  //  Widget 9: deterministic vs stochastic sampling  (.w-eta)
  // =========================================================================
  function initEta(root) {
    const d = root.dataset, size = +d.size || 44, sel = h("select");
    fillModelSelect(sel, modelsOf(root, "iadb_d"), d.model);
    const etas = h("input", { type: "text", value: d.etas || "0,0.5,1", size: 8 }), Ts = h("input", { type: "text", value: d.ts || "4,16,64", size: 9 });
    const n = +d.n || 4, seed = h("input", { type: "number", value: d.seed || 3 }), nseed = h("input", { type: "number", value: 1 });
    const btn = h("button", {}, "▶ Compare"), dice = h("button", { class: "sec", title: "new injected noise, same starting noise" }, "🎲 injected noise"), status = h("span", { class: "status" }), out = h("div", {});
    root.append(h("div", { class: "ctrl" }, lab("model", sel), lab("η", etas), lab("T", Ts), lab("start-noise seed", seed), lab("injected-noise seed", nseed), btn, dice, status), out,
      h("div", { class: "hint" }, "Same starting noise x₀ everywhere. η = 0: the ODE, the result depends only on x₀. η > 0: fresh noise is injected at every step → change the injected-noise seed."));
    const go = runBtn(btn, status, async () => {
      const r = await api("eta_compare", { model: sel.value, etas: etas.value, Ts: Ts.value, n, seed: seed.value, nseed: nseed.value });
      const u = b64(r.imgs); out.innerHTML = "";
      out.append(h("div", { class: "row" }, h("div", { class: "lab", style: "width:7em" }, ""), ...r.Ts.map((T) => h("div", { class: "grp", style: `width:${r.n * (size + 4)}px` }, "T = " + T))));
      r.etas.forEach((e, ei) => {
        const row = h("div", { class: "row" }, h("div", { class: "lab", style: "width:7em" }, `η = ${e}` + (e === 0 ? " (ODE)" : e === 1 ? " (≈ DDPM)" : "")));
        r.Ts.forEach((T, ti) => { const g = h("div", { class: "grp" }), s = h("div", { class: "strip" }); for (let i = 0; i < r.n; i++) { const c = imgCanvas(size); gray(c, u, ((ei * r.Ts.length + ti) * r.n + i) * 784); s.append(c); } g.append(s); row.append(g); });
        out.append(row);
      });
    });
    btn.onclick = go; dice.onclick = () => { nseed.value = randSeed(); go(); };
  }

  // =========================================================================
  //  Widget 10: classifier-free guidance  (.w-cfg)
  // =========================================================================
  function initCfg(root) {
    const d = root.dataset, size = +d.size || 48;
    const cls = h("select", {}, ...[...Array(10).keys()].map((k) => h("option", { value: k }, "digit " + k))); cls.value = d.cls || 7;
    const ws = h("input", { type: "text", value: d.ws || "0,1,2,4,8", size: 10 }), T = h("input", { type: "number", min: 1, max: 256, value: d.t || 32 });
    const n = +d.n || 10, seed = h("input", { type: "number", value: d.seed || 1 });
    const btn = h("button", {}, "▶ Generate"), dice = h("button", { class: "sec", title: "another seed" }, "🎲"), status = h("span", { class: "status" }), out = h("div", {});
    root.append(h("div", { class: "ctrl" }, lab("class c", cls), lab("guidance w", ws), lab("T", T), lab("seed", seed), dice, btn, status), out);
    const go = runBtn(btn, status, async () => {
      const r = await api("cfg", { cls: cls.value, ws: ws.value, n, T: num(T.value, 1, 256, 32), seed: seed.value });
      const u = b64(r.imgs); out.innerHTML = "";
      r.ws.forEach((w, k) => {
        const s = h("div", { class: "strip" }); for (let i = 0; i < r.n; i++) { const c = imgCanvas(size); gray(c, u, (k * r.n + i) * 784); s.append(c); }
        const tag = w === 0 ? "w = 0 (unconditional)" : w === 1 ? "w = 1 (conditional)" : `w = ${w} (guided)`;
        out.append(h("div", { class: "row" }, h("div", { class: "lab", style: "width:9.5em" }, tag, r.acc[k] != null ? h("div", { style: "font-size:.85em" }, `classified as ${r.cls}: ${Math.round(100 * r.acc[k])}%`) : null), s));
      });
    });
    btn.onclick = go; dice.onclick = () => { seed.value = randSeed(); go(); }; cls.onchange = go;
  }

  // =========================================================================
  //  Widget 11: interpolation pixels / AE latent / VAE latent  (.w-interp)
  // =========================================================================
  function initInterp(root) {
    const d = root.dataset, size = +d.size || 46;
    const ia = h("input", { type: "number", min: 0, max: 1999, value: d.a || 3 }), ib = h("input", { type: "number", min: 0, max: 1999, value: d.b || 2 });
    const btn = h("button", {}, "▶ Interpolate"), status = h("span", { class: "status" }), out = h("div", {});
    const LAB = { pixels: "pixels: (1−t) x_A + t x_B", ae: "AE latent: D((1−t) z_A + t z_B)", vae: "VAE latent: D((1−t) μ_A + t μ_B)" };
    root.append(h("div", { class: "ctrl" }, lab("digit A #", ia), lab("digit B #", ib), btn, status), out);
    const go = runBtn(btn, status, async () => {
      const r = await api("interp", { a: ia.value, b: ib.value, steps: +d.steps || 9 }), u = b64(r.imgs); out.innerHTML = "";
      r.rows.forEach((name, k) => { const s = h("div", { class: "strip" }); for (let i = 0; i < r.K; i++) { const c = imgCanvas(size); gray(c, u, (k * r.K + i) * 784); s.append(c); } out.append(h("div", { class: "row" }, h("div", { class: "lab", style: "width:13em" }, LAB[name] || name), s)); });
    });
    btn.onclick = go; ia.onchange = ib.onchange = go;
  }

  // =========================================================================
  //  Widget 12: evaluating generators (FID / precision / recall / classes)  (.w-eval)
  // =========================================================================
  function initEval(root) {
    const d = root.dataset, models = modelsOf(root, "real,iadb_d,gan,vae");
    const boxes = models.map((m) => { const c = h("input", { type: "checkbox", value: m }); c.checked = true; return c; });
    const T = h("input", { type: "number", min: 1, max: 256, value: d.t || 32 }), N = h("select", {}, ...[500, 1000, 2000].map((v) => h("option", { value: v }, v))); N.value = d.n || 1000;
    const btn = h("button", {}, "▶ Measure"), status = h("span", { class: "status" });
    const tbody = h("tbody"), table = h("table", { class: "t" }, h("thead", {}, h("tr", {}, ...["model", "samples", "FID ↓", "precision ↑ (quality)", "recall ↑ (diversity)", "predicted classes 0…9"].map((t) => h("th", {}, t)))), tbody);
    root.append(h("div", { class: "ctrl" }, ...boxes.map((b) => lab(FRIENDLY[b.value] || b.value, b)), lab("T (iterative models)", T), lab("n", N), btn, status), table,
      h("div", { class: "hint" }, "Features and classes from an MNIST classifier (the role of Inception for FID on photos). Reference: n held-out test images. Values depend on n: compare only at equal n."));
    const bars = (hist) => { const c = h("canvas", { width: 120, height: 30, style: "display:block" }), g = c.getContext("2d");
      hist.forEach((v, i) => { g.fillStyle = PAL[i]; const hh = Math.min(28, v * 140); g.fillRect(i * 12 + 1, 30 - hh, 10, hh); }); g.strokeStyle = "#999"; g.beginPath(); g.moveTo(0, 30 - 14); g.lineTo(120, 30 - 14); g.stroke(); return c; };
    btn.onclick = runBtn(btn, status, async () => {
      tbody.innerHTML = ""; const errs = [];
      for (const b of boxes.filter((b) => b.checked)) {
        let r; try { r = await api("evaluate", { model: b.value, n: N.value, T: num(T.value, 1, 256, 32) }); } catch (e) { errs.push(b.value + ": " + e.message); continue; }
        const u = b64(r.examples), ex = h("div", { class: "strip" }); for (let i = 0; i < 6; i++) { const c = imgCanvas(26); gray(c, u, i * 784); ex.append(c); }
        tbody.append(h("tr", {}, h("td", {}, FRIENDLY[r.model] || r.model), h("td", {}, ex), h("td", {}, r.fid.toFixed(1)), h("td", {}, r.precision.toFixed(2)), h("td", {}, r.recall.toFixed(2)), h("td", {}, bars(r.hist))));
      }
      if (errs.length) throw new Error(errs.join(" · "));
    });
  }

  // =========================================================================
  //  Detection widgets (part 11)
  // =========================================================================
  // float map [h*w] -> canvas; diverging colormap (blue < 0 < red) with symmetric range ±m, or gray (min..max)
  function heat(arr, w, hh, size, m = null, mode = "div") {
    const c = h("canvas", { class: "img", width: w, height: hh }); c.style.width = size + "px"; c.style.height = (size * hh / w) + "px"; c.style.background = "#fff";
    const g = c.getContext("2d"), id = g.createImageData(w, hh);
    let lo = Infinity, hi = -Infinity; for (const v of arr) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    const M = m || Math.max(Math.abs(lo), Math.abs(hi)) || 1;
    for (let i = 0; i < w * hh; i++) {
      let r, gg, b;
      if (mode === "div") { const t = Math.max(-1, Math.min(1, arr[i] / M)); if (t >= 0) { r = 255 - Math.round(63 * t); gg = b = Math.round(255 * (1 - t)); } else { b = 255 + Math.round(63 * t); r = gg = Math.round(255 * (1 + t)); } }
      else { const t = (arr[i] - lo) / ((hi - lo) || 1); r = gg = b = Math.round(255 * t); }
      id.data[4 * i] = r; id.data[4 * i + 1] = gg; id.data[4 * i + 2] = b; id.data[4 * i + 3] = 255;
    }
    g.putImageData(id, 0, 0); return c;
  }
  const aucColor = (a) => a == null ? "" : a >= 0.9 ? "background:#d1fae5" : a >= 0.75 ? "background:#fef3c7" : "background:#fee2e2";

  function initSpectrum(root) {
    const d = root.dataset, models = modelsOf(root, "gan,iadb_d,latent_iadb,vae");
    const btn = h("button", {}, "▶ Analyse residuals"), status = h("span", { class: "status" }), out = h("div", { style: "display:flex;gap:.6em;align-items:flex-start" });
    root.append(h("div", { class: "ctrl" }, btn, status, h("span", { class: "hint" }, "first run ≈ 1 min, then cached")), out,
      h("div", { class: "hint" }, "Row 1: images. Row 2: residuals r = x − f(x). Row 3: log power spectrum of r relative to real images (centre = low frequencies; red = more energy than real, blue = less). Row 4: fingerprint = mean residual minus that of real images."));
    btn.onclick = runBtn(btn, status, async () => {
      const r = await api("spectra", { models: models.join(","), n: d.n || 1000 }), S = r.size; out.innerHTML = "";
      const col = (title, imgs, resid, ratio, fp, aucs) => {
        const u = imgs ? b64(imgs) : null, a = h("div", { class: "strip" }), b = h("div", { class: "strip" });
        for (let i = 0; i < 3; i++) { if (u) { const c = imgCanvas(34); gray(c, u, i * 784); a.append(c); } b.append(heat(resid.slice(i * S * S, (i + 1) * S * S), S, S, 34, 0.5)); }
        const blk = (c) => { c.style.display = "block"; c.style.margin = "3px auto"; return c; };
        return h("div", { style: "text-align:center;width:116px" }, h("div", { style: "font-weight:600;margin-bottom:.2em;height:2.4em;line-height:1.15" }, title), a, b,
          ratio ? blk(heat(ratio, S, S, 108, 1.2)) : h("div", { style: "height:114px;line-height:114px", class: "hint" }, "(reference)"),
          fp ? blk(heat(fp, S, S, 108)) : h("div", { style: "height:114px" }), aucs ? h("div", { class: "hint", style: "line-height:1.2" }, aucs) : null);
      };
      out.append(col("real", r.real_imgs, r.real_resid, null, null, null));
      const SHORT = { gan: "GAN", iadb_d: "IADB (d)", latent_iadb: "latent IADB", vae: "VAE" };
      r.sources.forEach((s) => out.append(col(SHORT[s.model] || s.model, s.imgs, s.resid, s.ratio, s.fingerprint,
        [`AUC spectrum ${s.auc_spectral.toFixed(2)}`, h("br"), `AUC fingerprint ${s.auc_fingerprint.toFixed(2)}`])));
    });
  }

  function initDetect(root) {
    const d = root.dataset, models = modelsOf(root, "gan,iadb_d,latent_iadb,vae");
    const btn = h("button", {}, "▶ Run the 4 detectors"), status = h("span", { class: "status" }), out = h("div", {});
    const DET = {
      cnn: ["CNN real/fake, trained on GAN images only", "supervised: real + fakes of one generator"],
      spectral: ["Spectral fingerprint (fitted per generator)", "samples of the target generator"],
      aeroblade: ["AE reconstruction error (AEROBLADE-like)", "zero-shot: the auto-encoder"],
      inversion: ["ODE inversion: ‖z‖² of the recovered noise", "zero-shot: the diffusion model iadb_d"],
    };
    root.append(h("div", { class: "ctrl" }, btn, status, h("span", { class: "hint" }, "first run ≈ 2–3 min, then cached")), out);
    btn.onclick = runBtn(btn, status, async () => {
      const r = await api("detect", { models: models.join(","), n: d.n || 500 }); out.innerHTML = "";
      const head = h("tr", {}, h("th", {}, "detector"), h("th", {}, "needs"), ...r.models.map((m) => h("th", { style: "text-align:center" }, ({ gan: "GAN", iadb_d: "IADB (d)", latent_iadb: "latent IADB", vae: "VAE" })[m] || m)));
      const body = Object.entries(DET).map(([k, [name, needs]]) => h("tr", {}, h("td", {}, name), h("td", { class: "muted" }, needs),
        ...r.models.map((m) => { const a = r.auc[k][m]; return h("td", { style: aucColor(a) + ";text-align:center;font-weight:600" }, a == null ? "—" : a.toFixed(2)); })));
      out.append(h("table", { class: "t" }, h("thead", {}, head), h("tbody", {}, ...body)),
        h("div", { class: "hint" }, `ROC AUC, ${r.n} real vs ${r.n} generated images per cell (0.5 = chance, 1 = perfect). Green ≥ 0.9, red < 0.75.`));
    });
  }

  function initTreeRing(root) {
    const d = root.dataset;
    const keyKind = h("select", {}, h("option", { value: "rand" }, "random secret noise"), h("option", { value: "rings" }, "constant rings (original)")); keyKind.value = d.key || "rand";
    const radius = h("select", {}, ...[["1-5", "1 ≤ |f| < 5"], ["3-8", "3 ≤ |f| < 8"], ["6-12", "6 ≤ |f| < 12"]].map(([v, t]) => h("option", { value: v }, t))); radius.value = d.band || "3-8";
    const attack = h("select", {}, ...[["none", "no attack"], ["crop", "2-px crop (border reset)"], ["blur", "blur"], ["noise", "Gaussian noise"], ["shift", "translation"], ["regen", "regeneration (re-noise + denoise)"]].map(([v, t]) => h("option", { value: v }, t)));
    const strength = h("input", { type: "range", min: 0, max: 1, step: 0.05, value: 0.2 }), vs = h("span", {}, "0.20");
    const btn = h("button", {}, "▶ Watermark, attack, detect"), status = h("span", { class: "status" }), out = h("div", {});
    root.append(h("div", { class: "ctrl" }, lab("key", keyKind), lab("band", radius), lab("attack", attack), lab("strength", strength), vs, btn, status), out);
    const classBars = (hw, hc) => {
      const c = h("canvas", { width: 200, height: 70, style: "display:block" }), g = c.getContext("2d"), mx = Math.max(...hw, ...hc, 1);
      for (let i = 0; i < 10; i++) {
        g.fillStyle = "rgba(107,114,128,.6)"; const a = hc[i] / mx * 52; g.fillRect(i * 20 + 2, 56 - a, 7, a);
        g.fillStyle = "rgba(27,138,90,.85)"; const b = hw[i] / mx * 52; g.fillRect(i * 20 + 10, 56 - b, 7, b);
        g.fillStyle = "#555"; g.font = "11px system-ui"; g.fillText(i, i * 20 + 6, 68);
      }
      return c;
    };
    strength.oninput = () => (vs.textContent = (+strength.value).toFixed(2));
    const hist = (dw, dc) => {
      const c = h("canvas", { class: "plot", width: 360, height: 150 }), g = c.getContext("2d"), W = 360, H = 150, B = 30;
      const all = dw.concat(dc), lo = Math.min(...all), hi = Math.max(...all), bins = 30, cnt = (arr) => { const k = new Array(bins).fill(0); arr.forEach((v) => k[Math.min(bins - 1, Math.floor((v - lo) / (hi - lo + 1e-9) * bins))]++); return k; };
      const kw = cnt(dw), kc = cnt(dc), mx = Math.max(...kw, ...kc), bw = (W - 20) / bins;
      [[kc, "rgba(107,114,128,.6)"], [kw, "rgba(27,138,90,.7)"]].forEach(([k, col]) => { g.fillStyle = col; k.forEach((v, i) => g.fillRect(10 + i * bw, H - B - v / mx * (H - B - 10), bw - 1, v / mx * (H - B - 10))); });
      g.fillStyle = "#555"; g.font = "12px system-ui"; g.fillText("distance to the key →", W - 140, H - 10); g.fillStyle = "#1b8a5a"; g.fillText("watermarked", 12, 14); g.fillStyle = "#6b7280"; g.fillText("clean", 100, 14);
      return c;
    };
    btn.onclick = runBtn(btn, status, async () => {
      const r = await api("treering", { key: keyKind.value, band: radius.value, attack: attack.value, strength: strength.value, n: d.n || 200, seed: d.seed || 2 });
      out.innerHTML = "";
      const strip = (s) => { const u = b64(s), e = h("div", { class: "strip" }); for (let i = 0; i < 6; i++) { const c = imgCanvas(40); gray(c, u, i * 784); e.append(c); } return e; };
      const spec = (arr) => heat(arr.map((v) => Math.log(1 + v)), 32, 32, 96, null, "gray");
      out.append(h("div", { style: "display:flex;gap:1.2em;align-items:flex-start;flex-wrap:wrap" },
        h("div", {}, h("div", { class: "lab" }, "watermarked (after attack)"), strip(r.wm), h("div", { class: "lab", style: "margin-top:.3em" }, "clean"), strip(r.cl)),
        h("div", { style: "text-align:center" }, h("div", { class: "lab" }, "key in FFT(x₀)"), heat(r.key, 32, 32, 96)),
        h("div", { style: "text-align:center" }, h("div", { class: "lab" }, "|FFT| inverted, wm"), spec(r.spec_wm)),
        h("div", { style: "text-align:center" }, h("div", { class: "lab" }, "|FFT| inverted, clean"), spec(r.spec_cl)),
        h("div", {}, hist(r.d_wm, r.d_cl), h("div", { style: "font-weight:700;font-size:1.2em" }, `AUC = ${r.auc.toFixed(3)}`)),
        r.hist_wm ? h("div", {}, h("div", { class: "lab", style: "width:auto" }, "predicted digits: ", h("span", { style: "color:#6b7280" }, "clean"), " vs ", h("span", { style: "color:#1b8a5a" }, "watermarked")),
          classBars(r.hist_wm, r.hist_cl), h("div", { class: "hint" }, `the key fixes ${(100 * r.fixed).toFixed(0)} % of the noise coefficients`)) : null));
    });
    attack.onchange = radius.onchange = keyKind.onchange = () => btn.click();
  }

  // =========================================================================
  //  2D toy widgets (pure JS, exact posterior)
  // =========================================================================
  const VIEW = { x0: -3.6, x1: 8.2, y0: -3.6, y1: 3.6 };
  function mapper(cv) { const sx = cv.width / (VIEW.x1 - VIEW.x0), sy = cv.height / (VIEW.y1 - VIEW.y0), s = Math.min(sx, sy);
    return { X: (v) => (v - VIEW.x0) * s, Y: (v) => cv.height - (v - VIEW.y0) * s, ix: (px) => px / s + VIEW.x0, iy: (py) => (cv.height - py) / s + VIEW.y0, s }; }
  function dot(g, m, p, r, col, a = 1) { g.globalAlpha = a; g.fillStyle = col; g.beginPath(); g.arc(m.X(p[0]), m.Y(p[1]), r, 0, 7); g.fill(); g.globalAlpha = 1; }
  function drawBase(cv, Y) {
    const g = cv.getContext("2d"), m = mapper(cv); g.clearRect(0, 0, cv.width, cv.height);
    g.strokeStyle = "rgba(47,111,219,.35)"; g.lineWidth = 1.5;
    [1, 2].forEach((r) => { g.beginPath(); g.arc(m.X(0), m.Y(0), r * m.s, 0, 7); g.stroke(); });
    g.fillStyle = "#2f6fdb"; g.font = "600 15px system-ui"; g.fillText("p₀ = N(0,I)", m.X(-1.7), m.Y(-2.35));
    Y.forEach((p) => dot(g, m, p, 2.6, "#d9822b", .75)); g.fillStyle = "#d9822b"; g.fillText("p₁ (data)", m.X(4.3), m.Y(-2.8));
    return { g, m };
  }
  function initToyPost(root) {
    const d = root.dataset, Y = toyData(d.data || "moons", 500, 7), cv = h("canvas", { class: "plot", width: 760, height: 440 });
    const a = h("input", { type: "range", min: 0.05, max: 0.95, step: 0.01, value: +d.alpha || 0.5 }), va = h("span", {}, "0.50"), re = h("button", {}, "↻ Redraw samples");
    const score = h("input", { type: "checkbox" }); if (d.score) score.checked = true;
    root.append(h("div", { class: "ctrl" }, lab("α", a), va, re, lab("score field ∇log p_α", score), h("span", { class: "hint" }, "Click in the plot to move x_α")), cv);
    let xa = [2.0, 0.4], rng = rngMaker(1);
    const drawScore = (g, m, al) => { // s(x) = ∇ log p_α(x) = −x̄₀ / (1−α)  (Tweedie), normalised arrows on a grid
      g.strokeStyle = g.fillStyle = "rgba(192,57,43,.75)"; g.lineWidth = 1.3;
      for (let gx = VIEW.x0 + 0.3; gx < VIEW.x1; gx += 0.55) for (let gy = VIEW.y0 + 0.3; gy < VIEW.y1; gy += 0.55) {
        const P = posterior(Y, [gx, gy], al), sx = -P.x0b[0] / (1 - al), sy = -P.x0b[1] / (1 - al), nrm = Math.hypot(sx, sy) || 1;
        const L = 0.22 * Math.min(1, 0.25 + nrm / 6), ex = gx + L * sx / nrm, ey = gy + L * sy / nrm;
        g.beginPath(); g.moveTo(m.X(gx), m.Y(gy)); g.lineTo(m.X(ex), m.Y(ey)); g.stroke();
        g.beginPath(); g.arc(m.X(ex), m.Y(ey), 1.8, 0, 7); g.fill();
      }
    };
    const draw = () => {
      const al = +a.value; va.textContent = al.toFixed(2);
      const { g, m } = drawBase(cv, Y), P = posterior(Y, xa, al);
      if (score.checked) drawScore(g, m, al);
      g.lineWidth = 1; g.strokeStyle = "rgba(0,0,0,.35)";
      for (let k = 0; k < 28; k++) { // posterior samples: x0 (blue) —•— x1 (green), aligned with x_α
        const i = sampleIdx(P.w, rng), y = Y[i], x0 = [(xa[0] - al * y[0]) / (1 - al), (xa[1] - al * y[1]) / (1 - al)];
        g.beginPath(); g.moveTo(m.X(x0[0]), m.Y(x0[1])); g.lineTo(m.X(y[0]), m.Y(y[1])); g.stroke();
        dot(g, m, x0, 3.2, "#2f6fdb"); dot(g, m, y, 4, "#1b8a5a");
      }
      dot(g, m, P.x0b, 7, "#2f6fdb"); dot(g, m, P.x1b, 7, "#1b8a5a"); dot(g, m, xa, 6, "#111");
      g.fillStyle = "#111"; g.font = "600 15px system-ui"; g.fillText("x_α", m.X(xa[0]) + 8, m.Y(xa[1]) - 8);
      g.fillStyle = "#1b8a5a"; g.fillText("x̄₁", m.X(P.x1b[0]) + 9, m.Y(P.x1b[1]) - 6); g.fillStyle = "#2f6fdb"; g.fillText("x̄₀", m.X(P.x0b[0]) + 9, m.Y(P.x0b[1]) - 6);
    };
    const pick = (e) => { const r = cv.getBoundingClientRect(), m = mapper(cv), k = cv.width / r.width; xa = [m.ix((e.clientX - r.left) * k), m.iy((e.clientY - r.top) * k)]; draw(); };
    cv.addEventListener("click", pick); cv.addEventListener("mousemove", (e) => { if (e.buttons === 1) pick(e); });
    a.oninput = draw; re.onclick = draw; score.onchange = draw; draw();
  }
  function lerpColor(t) { const a = [47, 111, 219], b = [217, 130, 43]; return `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * t)).join(",")})`; }
  function initToyFlow(root) {
    const d = root.dataset, view = d.view || "both"; // both | det
    const ds = h("select", {}, ...["moons", "clusters", "spiral"].map((s) => h("option", { value: s }, s)));
    const Tsel = h("select", {}, ...[1, 2, 3, 5, 10, 20, 50, 100, 200].map((t) => h("option", { value: t }, "T = " + t))); Tsel.value = d.t || "5";
    const btn = h("button", {}, "▶ Run"), seedB = h("button", { class: "sec" }, "🎲 other noise");
    const step = h("input", { type: "range", min: 0, max: 5, value: 5 }), sl = h("span", {}), full = h("input", { type: "checkbox", checked: "" });
    const W = view === "both" ? 560 : 800, cvs = (view === "both" ? ["stoch", "det"] : ["det"]).map((k) => h("canvas", { class: "plot", width: W, height: view === "both" ? 330 : 440, "data-k": k }));
    root.append(h("div", { class: "ctrl" }, lab("dataset", ds), Tsel, btn, seedB, lab("full trajectories", full)),
      h("div", { style: "display:flex;gap:.6em" }, ...cvs.map((c) => h("div", {}, h("div", { class: "hint" }, c.dataset.k === "stoch" ? "Algorithm 1: sampled posterior (random)" : view === "both" ? "Algorithm 2: mean posterior (deterministic)" : "Deterministic trajectories (exact mean posterior)"), c))),
      h("div", { class: "ctrl" }, lab("step", step), sl));
    let R = null, Y = null, seed = 11;
    const draw = () => {
      if (!R) return;
      const t = +step.value; sl.textContent = `t = ${t}/${R.T}  (α = ${(t / R.T).toFixed(2)})`;
      cvs.forEach((cv) => {
        const { g, m } = drawBase(cv, Y), paths = R[cv.dataset.k];
        g.lineWidth = 1; paths.forEach((p, i) => {
          g.strokeStyle = "rgba(60,60,60,.28)"; g.beginPath();
          const upto = full.checked ? R.T : t; p.slice(0, upto + 1).forEach((q, k) => (k ? g.lineTo(m.X(q[0]), m.Y(q[1])) : g.moveTo(m.X(q[0]), m.Y(q[1])))); g.stroke();
        });
        paths.forEach((p) => dot(g, m, p[t], 3.2, lerpColor(t / R.T)));
      });
    };
    const go = () => {
      const T = +Tsel.value; Y = toyData(ds.value, 500, 7); const rng = rngMaker(seed), X0 = [];
      for (let i = 0; i < 90; i++) X0.push([gauss(rng), gauss(rng)]);
      R = { T, stoch: toyRun(Y, X0, T, "stoch", seed + 1), det: toyRun(Y, X0, T, "det", seed + 2) };
      step.max = T; step.value = 0; draw();
    };
    btn.onclick = go; seedB.onclick = () => { seed = randSeed(); go(); }; Tsel.onchange = ds.onchange = go; step.oninput = draw; full.onchange = draw;
    go();
  }

  // =========================================================================
  //  α_t schedules  (.w-sched)
  // =========================================================================
  function initSched(root) {
    const cv = h("canvas", { class: "plot", width: 640, height: 300 }), T = h("input", { type: "range", min: 2, max: 40, value: 10 }), vT = h("span", {}, "T = 10");
    root.append(h("div", { class: "ctrl" }, lab("T", T), vT), cv);
    const cols = { uniform: "#2f6fdb", cosine: "#d9822b", quadratic: "#1b8a5a" };
    const draw = () => {
      const g = cv.getContext("2d"), W = cv.width, H = cv.height, P = 40, t = +T.value; vT.textContent = "T = " + t; g.clearRect(0, 0, W, H);
      g.strokeStyle = "#999"; g.beginPath(); g.moveTo(P, 10); g.lineTo(P, H - P); g.lineTo(W - 10, H - P); g.stroke();
      g.fillStyle = "#555"; g.font = "14px system-ui"; g.fillText("t / T", W - 50, H - 14); g.fillText("α_t", 6, 14); g.fillText("0", P - 12, H - P + 14); g.fillText("1", P - 14, 34);
      let ly = H - P - 90;
      for (const [k, c] of Object.entries(cols)) {
        const X = (s) => P + s * (W - P - 20), Y = (a) => H - P - a * (H - P - 20);
        g.strokeStyle = c; g.lineWidth = 2; g.beginPath(); for (let i = 0; i <= 100; i++) { const s = i / 100, a = alphaSchedule(k, 100)[i]; i ? g.lineTo(X(s), Y(a)) : g.moveTo(X(s), Y(a)); } g.stroke();
        g.fillStyle = c; alphaSchedule(k, t).forEach((a, i) => { g.beginPath(); g.arc(X(i / t), Y(a), 4, 0, 7); g.fill(); });
        g.fillText({ uniform: "uniform: α = t/T", cosine: "cosine: 1 − cos(π t / 2T)", quadratic: "quadratic: (t/T)²" }[k], W - 250, (ly += 20));
      }
    };
    T.oninput = draw; draw();
  }

  // =========================================================================
  //  Part 5: the denoiser network (pure JavaScript, except .w-feat)
  // =========================================================================
  // A digit drawn with thick strokes on a 32x32 grid (values in [0,1]).
  const DIGITS = { "7": [[[9, 8], [23, 8], [14, 25]], [[12, 16], [20, 16]]], "0": "ellipse", "4": [[[18, 6], [9, 19], [23, 19]], [[18, 6], [18, 26]]] };
  function digitImage(name) {
    const img = new Float32Array(1024), segs = [];
    const d = DIGITS[name];
    if (d === "ellipse") { for (let i = 0; i < 48; i++) { const a = 2 * Math.PI * i / 48, b = 2 * Math.PI * (i + 1) / 48; segs.push([[16 + 6 * Math.cos(a), 16 + 9 * Math.sin(a)], [16 + 6 * Math.cos(b), 16 + 9 * Math.sin(b)]]); } }
    else for (const pl of d) for (let i = 0; i + 1 < pl.length; i++) segs.push([pl[i], pl[i + 1]]);
    for (let y = 0; y < 32; y++) for (let x = 0; x < 32; x++) {
      let best = 99;
      for (const [p, q] of segs) {
        const vx = q[0] - p[0], vy = q[1] - p[1], L = vx * vx + vy * vy || 1, t = Math.max(0, Math.min(1, ((x - p[0]) * vx + (y - p[1]) * vy) / L));
        best = Math.min(best, Math.hypot(x - p[0] - t * vx, y - p[1] - t * vy));
      }
      img[y * 32 + x] = Math.max(0, Math.min(1, 2.1 - best));
    }
    return img;
  }
  function paint(cv, n, fn) { // fn(i) -> [r,g,b]
    cv.width = cv.height = n; const g = cv.getContext("2d"), id = g.createImageData(n, n);
    for (let i = 0; i < n * n; i++) { const c = fn(i); id.data[4 * i] = c[0]; id.data[4 * i + 1] = c[1]; id.data[4 * i + 2] = c[2]; id.data[4 * i + 3] = 255; }
    g.putImageData(id, 0, 0);
  }
  const grayRGB = (v) => { const u = Math.round(255 * Math.max(0, Math.min(1, v))); return [u, u, u]; };
  const signedRGB = (v) => { // blue < 0 < orange, white = 0
    const a = Math.min(1, Math.abs(v)), c = v < 0 ? [47, 111, 219] : [217, 130, 43];
    return c.map((k) => Math.round(255 + (k - 255) * a));
  };
  const pixCanvas = (px) => { const c = h("canvas", { class: "img" }); c.style.width = c.style.height = px + "px"; return c; };

  function initConv(root) {
    const K = { "identity": [0, 0, 0, 0, 1, 0, 0, 0, 0], "blur (mean)": [1, 1, 1, 1, 1, 1, 1, 1, 1].map((v) => v / 9),
      "vertical edges": [-1, 0, 1, -2, 0, 2, -1, 0, 1], "horizontal edges": [-1, -2, -1, 0, 0, 0, 1, 2, 1],
      "all edges (Laplacian)": [0, 1, 0, 1, -4, 1, 0, 1, 0], "sharpen": [0, -1, 0, -1, 5, -1, 0, -1, 0], "diagonal ↘": [2, -1, -1, -1, 2, -1, -1, -1, 2] };
    let img = digitImage("7");
    const sel = h("select", {}, Object.keys(K).map((k) => h("option", { value: k }, k)));
    sel.value = "vertical edges";
    const ws = Array.from({ length: 9 }, () => h("input", { type: "number", step: "0.5", style: "width:3.2em" }));
    const grid = h("div", { style: "display:grid;grid-template-columns:repeat(3,auto);gap:2px" }, ws);
    const cin = pixCanvas(140), cout = pixCanvas(140), crelu = pixCanvas(140);
    cin.style.cursor = "crosshair"; cin.style.background = "#000";
    const setK = () => { K[sel.value].forEach((v, i) => (ws[i].value = +v.toFixed(2))); draw(); };
    function draw() {
      paint(cin, 32, (i) => grayRGB(img[i]));
      const w = ws.map((e) => parseFloat(e.value) || 0), out = new Float32Array(1024);
      let m = 1e-6;
      for (let y = 0; y < 32; y++) for (let x = 0; x < 32; x++) {
        let s = 0;
        for (let u = -1; u <= 1; u++) for (let v = -1; v <= 1; v++) { const yy = y + u, xx = x + v; if (yy >= 0 && yy < 32 && xx >= 0 && xx < 32) s += w[(u + 1) * 3 + v + 1] * img[yy * 32 + xx]; }
        out[y * 32 + x] = s; m = Math.max(m, Math.abs(s));
      }
      paint(cout, 32, (i) => signedRGB(out[i] / m));
      paint(crelu, 32, (i) => grayRGB(Math.max(0, out[i]) / m));
    }
    let down = false;
    const pen = (e) => {
      const r = cin.getBoundingClientRect(), x = Math.floor((e.clientX - r.left) / r.width * 32), y = Math.floor((e.clientY - r.top) / r.height * 32);
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) { const xx = x + dx, yy = y + dy; if (xx >= 0 && xx < 32 && yy >= 0 && yy < 32) img[yy * 32 + xx] = Math.max(img[yy * 32 + xx], dx || dy ? 0.6 : 1); }
      draw();
    };
    cin.addEventListener("pointerdown", (e) => { down = true; pen(e); e.preventDefault(); });
    cin.addEventListener("pointermove", (e) => down && pen(e));
    window.addEventListener("pointerup", () => (down = false));
    sel.onchange = setK; ws.forEach((e) => (e.oninput = draw));
    const btn = (t, f, cls = "sec") => h("button", { class: cls, onclick: f }, t);
    root.append(
      h("div", { class: "ctrl" }, lab("filter", sel),
        btn("clear", () => { img = new Float32Array(1024); draw(); }), btn("7", () => { img = digitImage("7"); draw(); }),
        btn("0", () => { img = digitImage("0"); draw(); }), btn("4", () => { img = digitImage("4"); draw(); }),
        btn("+ noise", () => { const r = rngMaker(randSeed()); img = img.map((v) => Math.max(0, Math.min(1, v + 0.25 * gauss(r)))); draw(); })),
      h("div", { class: "row", style: "gap:.5em;align-items:flex-start;flex-wrap:nowrap" },
        cell(cin, "input (draw on it)"), h("div", { class: "cell", style: "align-self:center" }, grid, h("div", {}, "3×3 weights (editable)")),
        cell(cout, "output: − blue / + orange"), cell(crelu, "after ReLU (max(0, ·))")));
    setK();
  }

  // ----- activation functions + a tiny MLP trained in the browser
  const ACTS = {
    none: { f: (x) => x, d: () => 1, col: "#9ca3af" },
    sigmoid: { f: (x) => 1 / (1 + Math.exp(-x)), d: (x) => { const s = 1 / (1 + Math.exp(-x)); return s * (1 - s); }, col: "#8b5cf6" },
    tanh: { f: Math.tanh, d: (x) => 1 - Math.tanh(x) ** 2, col: "#1b8a5a" },
    ReLU: { f: (x) => Math.max(0, x), d: (x) => (x > 0 ? 1 : 0), col: "#c0392b" },
    SiLU: { f: (x) => x / (1 + Math.exp(-x)), d: (x) => { const s = 1 / (1 + Math.exp(-x)); return s * (1 + x * (1 - s)); }, col: "#d9822b" },
  };
  function makeMLP(sizes, seed) {
    const r = rngMaker(seed), L = [];
    for (let l = 0; l + 1 < sizes.length; l++) {
      const n = sizes[l], m = sizes[l + 1], W = new Float64Array(m * n), b = new Float64Array(m), sc = Math.sqrt(2 / n);
      for (let i = 0; i < W.length; i++) W[i] = sc * gauss(r);
      L.push({ n, m, W, b, gW: new Float64Array(m * n), gb: new Float64Array(m), mW: new Float64Array(m * n), vW: new Float64Array(m * n), mb: new Float64Array(m), vb: new Float64Array(m) });
    }
    return { L, t: 0 };
  }
  function mlpStep(net, X, Y, act, lr) { // full batch, MSE, Adam. Returns the loss.
    const A = ACTS[act], N = X.length, L = net.L;
    for (const l of L) { l.gW.fill(0); l.gb.fill(0); }
    let loss = 0;
    for (let s = 0; s < N; s++) {
      const as = [[X[s]]], zs = [];
      for (let k = 0; k < L.length; k++) {
        const l = L[k], a = as[k], z = new Float64Array(l.m);
        for (let i = 0; i < l.m; i++) { let v = l.b[i]; for (let j = 0; j < l.n; j++) v += l.W[i * l.n + j] * a[j]; z[i] = v; }
        zs.push(z); as.push(k === L.length - 1 ? z : z.map(A.f));
      }
      const e = as[L.length][0] - Y[s]; loss += e * e / N;
      let g = [2 * e / N];
      for (let k = L.length - 1; k >= 0; k--) {
        const l = L[k], a = as[k];
        if (k < L.length - 1) g = g.map((v, i) => v * A.d(zs[k][i]));
        const gp = new Float64Array(l.n);
        for (let i = 0; i < l.m; i++) { l.gb[i] += g[i]; for (let j = 0; j < l.n; j++) { l.gW[i * l.n + j] += g[i] * a[j]; gp[j] += l.W[i * l.n + j] * g[i]; } }
        g = gp;
      }
    }
    net.t++;
    const b1 = 0.9, b2 = 0.999, c1 = 1 - b1 ** net.t, c2 = 1 - b2 ** net.t;
    for (const l of L) for (const [p, gr, m, v] of [[l.W, l.gW, l.mW, l.vW], [l.b, l.gb, l.mb, l.vb]])
      for (let i = 0; i < p.length; i++) { m[i] = b1 * m[i] + (1 - b1) * gr[i]; v[i] = b2 * v[i] + (1 - b2) * gr[i] * gr[i]; p[i] -= lr * (m[i] / c1) / (Math.sqrt(v[i] / c2) + 1e-8); }
    return loss;
  }
  function mlpEval(net, x, act) {
    let a = [x];
    net.L.forEach((l, k) => { const z = new Float64Array(l.m); for (let i = 0; i < l.m; i++) { let v = l.b[i]; for (let j = 0; j < l.n; j++) v += l.W[i * l.n + j] * a[j]; z[i] = v; } a = k === net.L.length - 1 ? z : z.map(ACTS[act].f); });
    return a[0];
  }
  function axes(g, W, H, P, xr, yr, xl) {
    const X = (x) => P + (x - xr[0]) / (xr[1] - xr[0]) * (W - P - 10), Y = (y) => H - P + 10 - (y - yr[0]) / (yr[1] - yr[0]) * (H - P);
    g.clearRect(0, 0, W, H); g.strokeStyle = "#ddd"; g.lineWidth = 1;
    g.beginPath(); g.moveTo(X(xr[0]), Y(0)); g.lineTo(X(xr[1]), Y(0)); g.moveTo(X(0), Y(yr[0])); g.lineTo(X(0), Y(yr[1])); g.stroke();
    g.fillStyle = "#6b7280"; g.font = "13px system-ui"; g.fillText(xl, W - 20, Y(0) - 6);
    return { X, Y };
  }
  function curve(g, X, Y, f, xr, col, w = 2.5, dash = []) {
    g.strokeStyle = col; g.lineWidth = w; g.setLineDash(dash); g.beginPath();
    for (let i = 0; i <= 200; i++) { const x = xr[0] + (xr[1] - xr[0]) * i / 200, y = f(x); i ? g.lineTo(X(x), Y(y)) : g.moveTo(X(x), Y(y)); }
    g.stroke(); g.setLineDash([]);
  }
  function initAct(root) {
    const pf = h("canvas", { class: "plot", width: 330, height: 250 }), pm = h("canvas", { class: "plot", width: 330, height: 250 });
    const der = h("input", { type: "checkbox" }), act = h("select", {}, Object.keys(ACTS).map((k) => h("option", { value: k }, k)));
    const depth = h("select", {}, h("option", { value: "2" }, "2 hidden layers"), h("option", { value: "6" }, "6 hidden layers"));
    const info = h("span", { class: "status" }), go = h("button", {}, "▶ Train");
    act.value = "SiLU";
    const NPT = 48, Xs = Array.from({ length: NPT }, (_, i) => -2.5 + 5 * i / (NPT - 1)), target = (x) => Math.sin(2.2 * x) + 0.3 * x;
    const Ys = Xs.map(target);
    let net = null, running = false, steps = 0, loss = NaN;
    const reset = () => { net = makeMLP([1, ...Array(+depth.value).fill(16), 1], 3); steps = 0; loss = NaN; running = false; go.textContent = "▶ Train"; drawFit(); };
    function drawFunctions() {
      const g = pf.getContext("2d"), xr = [-3, 3], { X, Y } = axes(g, pf.width, pf.height, 14, xr, [-1.2, 3], "x");
      let ly = 10;
      for (const [k, A] of Object.entries(ACTS)) {
        if (k === "none") continue;
        const sel = k === act.value;
        curve(g, X, Y, A.f, xr, A.col, sel ? 4 : 1.6);
        if (der.checked) curve(g, X, Y, A.d, xr, A.col, sel ? 2.5 : 1.2, [5, 4]);
        g.fillStyle = A.col; g.font = (sel ? "700 " : "") + "14px system-ui"; g.fillText(k, 22, (ly += 17));
      }
      if (der.checked) { g.fillStyle = "#6b7280"; g.font = "12px system-ui"; g.fillText("dashed: derivative φ′", 190, pf.height - 12); }
    }
    function drawFit() {
      const g = pm.getContext("2d"), xr = [-2.7, 2.7], { X, Y } = axes(g, pm.width, pm.height, 14, xr, [-2, 2], "x");
      g.fillStyle = "#1f2937"; Xs.forEach((x, i) => { g.beginPath(); g.arc(X(x), Y(Ys[i]), 2.6, 0, 7); g.fill(); });
      if (net) curve(g, X, Y, (x) => mlpEval(net, x, act.value), xr, ACTS[act.value].col, 3);
      info.textContent = `${steps} steps · loss ${isNaN(loss) ? "–" : loss.toFixed(4)}`;
    }
    function loop() {
      if (!running) return;
      for (let i = 0; i < 25; i++) { loss = mlpStep(net, Xs, Ys, act.value, 0.01); steps++; }
      drawFit();
      if (steps >= 2000) { running = false; go.textContent = "▶ Train"; return; }
      requestAnimationFrame(loop);
    }
    go.onclick = () => { if (running) { running = false; go.textContent = "▶ Train"; return; } if (steps >= 2000) reset(); running = true; go.textContent = "❚❚ Pause"; loop(); };
    act.onchange = () => { drawFunctions(); reset(); }; depth.onchange = reset; der.onchange = drawFunctions;
    root.append(h("div", { class: "ctrl" }, lab("activation", act), depth, go, h("button", { class: "sec", onclick: reset }, "reset"), lab("derivatives", der)),
      h("div", { class: "row", style: "gap:.6em;align-items:flex-start" }, cell(pf, "activation functions φ"), cell(pm, "a small network learns the dots")), info);
    drawFunctions(); reset();
  }

  // ----- receptive field
  function initRF(root) {
    const N = h("input", { type: "range", min: 1, max: 16, value: 4 }), ds = h("input", { type: "checkbox" }), txt = h("span", { class: "status" });
    const cv = h("canvas", { class: "plot", width: 320, height: 320 }), img = digitImage("7");
    let px = [16, 12];
    const layers = () => { const L = []; for (let i = 1; i <= +N.value; i++) L.push(ds.checked && (i === 4 || i === 7) ? 2 : 1); return L; };
    function draw() {
      const L = layers(); let rf = 1, jump = 1;
      for (const s of L) { rf += 2 * jump; jump *= s; }
      const g = cv.getContext("2d"), c = 10;
      for (let i = 0; i < 1024; i++) { const v = Math.round(255 * (1 - 0.85 * img[i])); g.fillStyle = `rgb(${v},${v},${v})`; g.fillRect((i % 32) * c, Math.floor(i / 32) * c, c, c); }
      g.strokeStyle = "rgba(0,0,0,.08)"; g.lineWidth = 1;
      for (let i = 0; i <= 32; i++) { g.beginPath(); g.moveTo(i * c, 0); g.lineTo(i * c, 320); g.moveTo(0, i * c); g.lineTo(320, i * c); g.stroke(); }
      // unit at the final resolution containing the clicked pixel
      const ux = Math.floor(px[0] / jump) * jump, uy = Math.floor(px[1] / jump) * jump;
      const cx = ux + (jump - 1) / 2, cy = uy + (jump - 1) / 2, r0 = Math.max(0, cx - (rf - 1) / 2), r1 = Math.min(31, cx + (rf - 1) / 2), q0 = Math.max(0, cy - (rf - 1) / 2), q1 = Math.min(31, cy + (rf - 1) / 2);
      g.fillStyle = "rgba(47,111,219,.25)"; g.fillRect(r0 * c, q0 * c, (r1 - r0 + 1) * c, (q1 - q0 + 1) * c);
      g.strokeStyle = "#2f6fdb"; g.lineWidth = 2.5; g.strokeRect(r0 * c, q0 * c, (r1 - r0 + 1) * c, (q1 - q0 + 1) * c);
      g.fillStyle = "#d9822b"; g.fillRect(ux * c, uy * c, jump * c, jump * c);
      const res = 32 / jump, nd = L.filter((s) => s === 2).length;
      txt.innerHTML = `${L.length} layers 3×3${nd ? ` (${nd} with stride 2)` : ""} → resolution <b>${res}×${res}</b>, receptive field <b>${rf}×${rf} px</b>` + (rf >= 32 ? " — sees the whole image" : "");
    }
    cv.addEventListener("click", (e) => { const r = cv.getBoundingClientRect(); px = [Math.floor((e.clientX - r.left) / r.width * 32), Math.floor((e.clientY - r.top) / r.height * 32)]; draw(); });
    N.oninput = draw; ds.onchange = draw;
    root.append(h("div", { class: "ctrl" }, lab("layers", N), lab("stride 2 at layers 4 and 7 (as our U-Net)", ds)),
      h("div", { class: "row", style: "gap:1em;align-items:flex-start" }, cv,
        h("div", { class: "hint", style: "max-width:13em" }, h("p", {}, "Click a pixel. ", h("span", { style: "color:#d9822b;font-weight:600" }, "Orange"), ": one unit of the last layer. ", h("span", { style: "color:#2f6fdb;font-weight:600" }, "Blue"), ": all the input pixels it depends on."), h("p", {}, "Our U-Net = 11 layers with stride 2 at 4 and 7: 53 px."))), txt);
    draw();
  }

  // ----- feature maps of the trained U-Net (server)
  function initFeat(root) {
    const alpha = h("input", { type: "range", min: 0, max: 1, step: 0.05, value: 0.5 }), va = h("span", {}, "α = 0.50");
    const idx = h("input", { type: "number", value: 0, min: 0 }), seed = h("input", { type: "number", value: 1 });
    const btn = h("button", {}, "▶ Look inside"), st = h("div", { class: "status" }), out = h("div", {});
    const k = +(root.dataset.k || 6), model = root.dataset.model || "iadb_d";
    const run = runBtn(btn, st, async () => {
      const r = await api("features", { model, idx: idx.value, alpha: alpha.value, seed: seed.value, k });
      out.innerHTML = "";
      const top = h("div", { class: "row", style: "gap:.5em" });
      const im = (s, size) => { const c = imgCanvas(size); gray(c, b64(s), 0); return c; };
      top.append(h("span", { class: "lab" }, "input → output"), cell(im(r.xa, 52), "x_α"), h("span", { class: "arrow" }, "→"), cell(im(r.x1bar, 52), "x̄1 predicted"), cell(im(r.x1, 52), "true x1"));
      const fu = b64(r.filters), fl = h("div", { style: "display:grid;grid-template-columns:repeat(8,auto);gap:2px" });
      for (let i = 0; i < r.nfilters; i++) { const c = pixCanvas(15); paint(c, 3, (j) => grayRGB(fu[i * 9 + j] / 255)); c.style.background = "#888"; fl.append(c); }
      top.append(h("span", { style: "width:.8em" }), h("div", { class: "cell" }, fl, h("div", {}, `${r.nfilters} learned 3×3 filters (1st layer)`)));
      out.append(top);
      for (const L of r.levels) {
        const u = b64(L.maps), row = h("div", { class: "row" }, h("span", { class: "lab" }, `${L.title} (${L.channels} ch)`));
        for (let c = 0; c < u.length / (L.h * L.w); c++) { const cv = pixCanvas(44); paint(cv, L.h, (j) => grayRGB(u[c * L.h * L.w + j] / 255)); row.append(cv); }
        out.append(row);
      }
    });
    let tm = null;
    alpha.oninput = () => { va.textContent = `α = ${(+alpha.value).toFixed(2)}`; clearTimeout(tm); tm = setTimeout(() => out.childElementCount && run(), 150); };
    btn.onclick = run; idx.onchange = seed.onchange = () => out.childElementCount && run();
    root.append(h("div", { class: "ctrl" }, lab("noise level", alpha), va, lab("digit #", idx), lab("noise seed", seed), btn), st, out);
  }

  // =========================================================================
  //  Pseudo-space of images (2D diagram driven by fragments)  (canvas.space)
  // =========================================================================
  function initSpace(cv) {
    const modes = (cv.dataset.modes || "data").split(","), W = cv.width, H = cv.height, rng = rngMaker(42);
    const NC = [0.17 * W, 0.5 * H], SIG = 0.13 * H;
    const noise = Array.from({ length: 420 }, () => [NC[0] + SIG * 1.3 * gauss(rng), NC[1] + SIG * gauss(rng)]);
    const curve = (t) => [0.76 * W + 0.07 * W * Math.sin(2 * Math.PI * t), 0.08 * H + 0.84 * H * t];
    const data = Array.from({ length: 1100 }, () => { const t = rng(), c = curve(t); return [c[0] + 0.022 * W * gauss(rng), c[1] + 0.012 * H * gauss(rng), t]; });
    const bez = (p0, c, p1, s) => [(1 - s) * (1 - s) * p0[0] + 2 * (1 - s) * s * c[0] + s * s * p1[0], (1 - s) * (1 - s) * p0[1] + 2 * (1 - s) * s * c[1] + s * s * p1[1]];
    const arrow = (g, a, b, col) => { const ang = Math.atan2(b[1] - a[1], b[0] - a[0]); g.fillStyle = col; g.beginPath(); g.moveTo(b[0], b[1]); g.lineTo(b[0] - 14 * Math.cos(ang - .4), b[1] - 14 * Math.sin(ang - .4)); g.lineTo(b[0] - 14 * Math.cos(ang + .4), b[1] - 14 * Math.sin(ang + .4)); g.fill(); };
    const txt = (g, s, x, y, col, size = 20) => { g.fillStyle = col; g.font = `600 ${size}px system-ui`; g.fillText(s, x, y); };
    function draw(step) {
      const layers = (modes[Math.min(step, modes.length - 1)] || "data").split("+"), has = (k) => layers.includes(k), g = cv.getContext("2d");
      g.clearRect(0, 0, W, H); g.fillStyle = "#f7f7f8"; g.fillRect(0, 0, W, H);
      txt(g, "space of all possible images (ℝᵈ, d = number of pixels) — projected to 2D", 14, 26, "#6b7280", 16);
      const dim = has("prompt") ? 0.25 : 1;
      if (has("data") || has("noise")) data.forEach((p) => { const inP = p[2] > .52 && p[2] < .72; g.fillStyle = "#d9822b"; g.globalAlpha = has("prompt") && !inP ? .13 : .6; g.beginPath(); g.arc(p[0], p[1], 2.4, 0, 7); g.fill(); }); g.globalAlpha = 1;
      txt(g, has("prompt") ? "natural images p_data" : "realistic images: p_data", 0.64 * W, H - 14, "#d9822b");
      if (has("noise")) { noise.forEach((p) => { g.fillStyle = "#2f6fdb"; g.globalAlpha = .5; g.beginPath(); g.arc(p[0], p[1], 2.4, 0, 7); g.fill(); }); g.globalAlpha = 1; txt(g, "Gaussian noise N(0, I)", 0.05 * W, H - 14, "#2f6fdb"); txt(g, "easy to sample", 0.05 * W, H - 38, "#2f6fdb", 16); }
      if (has("prompt")) { const c = curve(.62); g.strokeStyle = "#1f2937"; g.lineWidth = 2.5; g.setLineDash([7, 5]); g.beginPath(); g.ellipse(c[0], c[1], 0.085 * W, 0.17 * H, 0, 0, 7); g.stroke(); g.setLineDash([]); txt(g, "p(x | “a handwritten 7”)", c[0] - 0.33 * W, c[1] - 0.2 * H, "#1f2937"); txt(g, "guided by a prompt c", c[0] - 0.33 * W, c[1] - 0.2 * H + 24, "#6b7280", 16); }
      if (has("segments")) { const r2 = rngMaker(9); g.lineWidth = 1.2; g.strokeStyle = "rgba(0,0,0,.28)"; for (let i = 0; i < 16; i++) { const a = noise[Math.floor(r2() * noise.length)], b = data[Math.floor(r2() * data.length)]; g.beginPath(); g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]); g.stroke(); } txt(g, "training pairs (x₀, x₁): straight segments that cross", 0.2 * W, 0.08 * H + 30, "#6b7280", 16); }
      if (has("path") || has("curved")) {
        const p0 = [NC[0] + 30, NC[1] + 28], p1 = curve(.36), c = [0.47 * W, 0.46 * H];
        g.lineWidth = 4; g.strokeStyle = "#1f2937"; g.beginPath(); for (let i = 0; i <= 60; i++) { const q = bez(p0, c, p1, i / 60); i ? g.lineTo(q[0], q[1]) : g.moveTo(q[0], q[1]); } g.stroke();
        for (let i = 0; i <= 4; i++) { const q = bez(p0, c, p1, i / 4); dot2(g, q, i === 4 ? 9 : 6, i === 4 ? "#d9822b" : i === 0 ? "#2f6fdb" : "#1f2937"); txt(g, "α=" + (i / 4).toFixed(2), q[0] - 20, q[1] + (i % 2 ? -14 : 28), "#1f2937", 15); }
        if (has("path")) { const a = bez(p0, c, p1, .55), b = bez(p0, c, p1, .35); arrow(g, a, b, "#2f6fdb"); const a2 = bez(p0, c, p1, .62), b2 = bez(p0, c, p1, .8); arrow(g, a2, b2, "#1b8a5a"); txt(g, "forward: + noise (known, easy)", 0.2 * W, 0.2 * H, "#2f6fdb", 18); txt(g, "backward: − noise (to be learned)", 0.4 * W, 0.82 * H, "#1b8a5a", 18); }
        if (has("curved")) { g.setLineDash([8, 6]); g.lineWidth = 2; g.strokeStyle = "#999"; g.beginPath(); g.moveTo(p0[0], p0[1]); g.lineTo(p1[0], p1[1]); g.stroke(); g.setLineDash([]); txt(g, "learned trajectory: curved (mean of the segments)", 0.3 * W, 0.93 * H - 30, "#1f2937", 17); }
      }
      if (has("flow")) {
        const r3 = rngMaker(5); g.lineWidth = 1.6;
        for (let i = 0; i < 46; i++) { const a = noise[i * 7 % noise.length], b = data[(i * 23 + 11) % data.length], c = [0.46 * W, 0.5 * H + 0.1 * (b[1] - 0.5 * H)];
          g.strokeStyle = `rgba(31,41,55,.5)`; g.beginPath(); for (let k = 0; k <= 40; k++) { const q = bez(a, c, b, k / 40); k ? g.lineTo(q[0], q[1]) : g.moveTo(q[0], q[1]); } g.stroke(); }
        txt(g, "↘ converges to the mean…", 0.24 * W, 0.2 * H, "#1f2937", 18); txt(g, "…then diverges to specific images ↗", 0.5 * W, 0.12 * H + 18, "#1f2937", 18);
      }
    }
    function dot2(g, p, r, col) { g.fillStyle = col; g.beginPath(); g.arc(p[0], p[1], r, 0, 7); g.fill(); }
    const refresh = () => { const sec = cv.closest("section"); draw(/print-pdf/.test(location.search) ? modes.length - 1 : sec ? sec.querySelectorAll(".fragment.visible").length : 0); };
    cv._refresh = refresh; refresh();
  }

  // =========================================================================
  const INIT = { ".w-gen": initGen, ".w-steps": initSteps, ".w-step": initStep, ".w-film": initFilm, ".w-traj": initTraj, ".w-ae": initAE, ".w-variants": initVariants, ".w-loss": initLoss, ".w-eta": initEta, ".w-cfg": initCfg, ".w-interp": initInterp, ".w-eval": initEval, ".w-spectrum": initSpectrum, ".w-detect": initDetect, ".w-treering": initTreeRing, ".w-toy-post": initToyPost, ".w-toy-flow": initToyFlow, ".w-sched": initSched, ".w-conv": initConv, ".w-act": initAct, ".w-rf": initRF, ".w-feat": initFeat };
  function boot() {
    for (const [sel, fn] of Object.entries(INIT)) document.querySelectorAll(sel).forEach((el) => { el.classList.add("widget"); try { fn(el); } catch (e) { el.textContent = "Initialisation error: " + e.message; console.error(e); } });
    document.querySelectorAll("canvas.space").forEach(initSpace);
    // 2D navigation: tag the slides that have optional slides below them, and the optional slides themselves
    document.querySelectorAll(".reveal .slides > section").forEach((stack) => {
      const kids = [...stack.children].filter((e) => e.tagName === "SECTION");
      if (kids.length < 2) return;
      kids[0].append(h("div", { class: "nav-tag down" }, `↓ details (${kids.length - 1})`));
      kids.slice(1).forEach((k, i) => k.append(h("div", { class: "nav-tag opt-slide" }, `optional ${i + 1}/${kids.length - 1}`)));
    });
    const upd = () => document.querySelectorAll("canvas.space").forEach((c) => c._refresh && c._refresh());
    // PDF export (?print-pdf): run every demo once so that the printed slides show results instead of empty widgets
    if (/print-pdf/.test(location.search))
      setTimeout(() => document.querySelectorAll(".widget button").forEach((b) => { if (/^▶/.test(b.textContent) && !/Train|Play/.test(b.textContent)) b.click(); }), 300);
    if (window.Reveal) { Reveal.on("fragmentshown", upd); Reveal.on("fragmenthidden", upd); Reveal.on("slidechanged", upd); }
  }
  // Slides that leave free space: larger text and more line spacing (title unchanged). Slides with demos are left
  // alone (their content grows when the demo runs). Recomputed when a slide is shown (KaTeX / fonts may load late).
  const FIT = [[1.1, 1.5], [1.07, 1.47], [1.04, 1.44], [1.02, 1.42], [1, 1.4]];
  function fitSlide(sec) {
    if (!sec || sec.classList.contains("stack") || sec.classList.contains("title-slide")) return;
    const dyn = [...sec.querySelectorAll(".widget, canvas.space")];
    let kids;
    if (!dyn.length) kids = [...sec.children].filter((e) => e.tagName !== "H2" && e.tagName !== "ASIDE" && !e.classList.contains("nav-tag"));
    else { // only text that sits in a column without a demo: the demo itself must not move
      kids = [...sec.querySelectorAll(".cols > *")].filter((c) => !dyn.some((d) => c.contains(d) || d.contains(c)));
      if (!kids.length) return;
    }
    const dynTop = () => dyn.map((d) => d.getBoundingClientRect().top);
    const top0 = dynTop();
    kids.forEach((e) => { if (e.dataset.fs0 === undefined) e.dataset.fs0 = e.style.fontSize || ""; });
    const setFs = (fs) => kids.forEach((e) => { const b0 = parseFloat(e.dataset.fs0) || 1; e.style.fontSize = fs === 1 ? e.dataset.fs0 : (b0 * fs).toFixed(3) + "em"; });
    const k = () => (window.Reveal && Reveal.getScale()) || 1;
    const ok = () => { const top = sec.getBoundingClientRect().top;
      const all = [...kids, ...[...sec.children].filter((e) => e.tagName !== "ASIDE" && !e.classList.contains("nav-tag"))];
      const wide = [...sec.querySelectorAll("pre code, table")].some((e) => e.scrollWidth > e.clientWidth + 1 || e.getBoundingClientRect().right > sec.getBoundingClientRect().right + 1);
      return !wide && Math.max(0, ...all.map((e) => (e.getBoundingClientRect().bottom - top) / k())) <= 670 && dynTop().every((t, i) => Math.abs(t - top0[i]) < 1); };
    for (const [fs, lh] of FIT) {
      setFs(fs);
      sec.style.setProperty("--lh", lh);
      sec.classList.toggle("airy", lh > 1.4);
      if (ok()) return;
    }
    setFs(1); sec.classList.remove("airy");
  }
  const fitCurrent = () => window.Reveal && fitSlide(Reveal.getCurrentSlide());
  function bootFit() {
    if (!window.Reveal) return;
    Reveal.on("slidechanged", fitCurrent);
    const all = () => document.querySelectorAll(".reveal .slides section").forEach((s) => { if (!s.querySelector("section")) fitSlide(s); });
    const later = () => (/print-pdf/.test(location.search) ? all() : fitCurrent());
    setTimeout(later, 400); setTimeout(later, 1500);
    if (document.fonts) document.fonts.ready.then(later);
  }
  if (!/print-pdf/.test(location.search)) document.documentElement.classList.add("wrap-pretty");
  window.DeckBoot = () => { boot(); bootFit(); };
})();
