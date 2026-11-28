// In-browser screening for the static site: the same pipeline as webapp/app.py's /api/predict, run with
// onnxruntime-web so the photo never leaves the device. It runs on the visitor's GPU (WebGPU) when the browser has
// one and site_meta.json enables it (set only after the GPU passed the agreement check), else on the CPU (WebAssembly).
// Each step mirrors its Python source:
//   scope gate      skinlesion/ood.py ScopeGate.decide   (kNN on each model's penultimate features, view 0)
//   quality check   skinlesion/triage.py check_quality   (min side 64 px, greyscale std >= 5)
//   preprocessing   torchvision Resize((224, 224)) on a PIL image = Pillow's antialiased bilinear resample
//   ensemble + TTA  skinlesion/predict.py                (softmax averaged over 8 dihedral views, then members)
//   calibration     apply_temperature                    (p ** (1/T), renormalised; display only)
//   flag            skinlesion/triage.py assess_risk     (on RAW probabilities rounded to 4 decimals)
// The models are int8 exports checked against PyTorch by scripts/export_onnx.py (static/models/export_report.json).
(function () {
  "use strict";
  const BASE = "/static/models/";
  let meta = null;      // site_meta.json: members (file, mean, std), classes, gate, calibration, texts
  let sessions = null;  // one onnxruntime InferenceSession per member
  let banks = null;     // unit-length float32 feature banks for the scope gate
  let loading = null;
  let backend = null;   // "gpu" (WebGPU) or "cpu" (WebAssembly), once loaded

  function loadScript(src) {
    if (window.ort) return Promise.resolve();
    return new Promise((ok, fail) => {
      const s = document.createElement("script");
      s.src = src; s.onload = ok; s.onerror = () => fail(new Error("Could not load " + src));
      document.head.appendChild(s);
    });
  }

  // ---------------------------------------------------------------- downloads (with byte progress, cached)
  async function fetchBytes(url, onBytes) {
    let cache = null;
    try { cache = await caches.open("skin-screening-models-v1"); } catch (e) { /* private mode: no cache */ }
    if (cache) {
      const hit = await cache.match(url);
      if (hit) { const b = new Uint8Array(await hit.arrayBuffer()); onBytes(b.length); return b; }
    }
    const r = await fetch(url);
    if (!r.ok) throw new Error("Could not download " + url.split("/").pop() + " (HTTP " + r.status + ").");
    const reader = r.body.getReader();
    const parts = []; let n = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value); n += value.length; onBytes(value.length);
    }
    const out = new Uint8Array(n); let o = 0;
    for (const p of parts) { out.set(p, o); o += p.length; }
    if (cache) { try { await cache.put(url, new Response(out)); } catch (e) { /* quota: fine */ } }
    return out;
  }

  function f16ToF32(u16) {
    const out = new Float32Array(u16.length);
    for (let i = 0; i < u16.length; i++) {
      const h = u16[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
      out[i] = e === 0 ? s * Math.pow(2, -14) * (f / 1024)
             : e === 31 ? (f ? NaN : s * Infinity)
             : s * Math.pow(2, e - 15) * (1 + f / 1024);
    }
    return out;
  }

  async function load(onProgress) {
    if (sessions) return;
    if (loading) return loading;
    loading = (async () => {
      meta = await (await fetch(BASE + "site_meta.json", { cache: "no-cache" })).json();
      // ?v=<content hash>: a re-exported model gets a new URL, so neither the HTTP cache nor the Cache API serves it stale
      const files = meta.members.map((m) => ({ url: BASE + m.file + "?v=" + m.v, bytes: m.bytes }))
        .concat(meta.gate.banks.map((b) => ({ url: BASE + b.file + "?v=" + b.v, bytes: b.bytes })));
      try {  // drop cached copies of earlier model versions (they are large)
        const c = await caches.open("skin-screening-models-v1");
        const want = new Set(files.map((f) => new URL(f.url, location.href).href));
        for (const req of await c.keys()) if (!want.has(req.url)) await c.delete(req);
      } catch (e) { /* no Cache API: nothing to clean */ }
      const total = files.reduce((a, f) => a + f.bytes, 0);
      let got = 0;
      const tick = (n) => { got += n; onProgress && onProgress(Math.min(got / total, 1), total); };
      const blobs = [];
      for (const f of files) blobs.push(await fetchBytes(f.url, tick));
      // GPU (WebGPU) when the browser has it and site_meta.json says it passed the agreement check against the
      // Python app; otherwise the CPU (WebAssembly, up to 4 threads). ?backend=cpu|gpu forces one, for testing.
      const forced = new URLSearchParams(location.search).get("backend");
      let useGpu = forced ? forced === "gpu" : !!meta.webgpu;
      let adapter = null;
      if (useGpu) {
        try { adapter = navigator.gpu && (await navigator.gpu.requestAdapter({ powerPreference: "high-performance" })); }
        catch (e) { adapter = null; }
      }
      useGpu = useGpu && !!adapter;
      await loadScript("/static/vendor/ort/" + (useGpu ? "ort.webgpu.min.js" : "ort.min.js"));
      if (useGpu) ort.env.webgpu.powerPreference = "high-performance";  // a laptop's discrete GPU when it has one
      ort.env.wasm.wasmPaths = "/static/vendor/ort/";
      ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
      const create = async (eps) => {
        const out = [];
        for (let i = 0; i < meta.members.length; i++) {
          out.push(await ort.InferenceSession.create(blobs[i], { executionProviders: eps, graphOptimizationLevel: "all" }));
        }
        return out;
      };
      let made;
      if (useGpu) {
        try { made = await create(["webgpu"]); backend = "gpu"; }
        catch (e) { console.warn("WebGPU unavailable, using the CPU:", e); made = null; }
      }
      if (!made) { made = await create(["wasm"]); backend = "cpu"; }
      banks = meta.gate.banks.map((b, j) => {
        const raw = blobs[meta.members.length + j];
        const bank = f16ToF32(new Uint16Array(raw.buffer, raw.byteOffset, raw.byteLength / 2));
        // ood.knn_score re-normalises the stored (half-precision) unit rows; do the same
        for (let o = 0; o < bank.length; o += b.dim) {
          let n = 0; for (let d = 0; d < b.dim; d++) n += bank[o + d] * bank[o + d];
          n = Math.max(Math.sqrt(n), 1e-8);
          for (let d = 0; d < b.dim; d++) bank[o + d] /= n;
        }
        return bank;
      });
      sessions = made;
    })();
    try { await loading; } finally { loading = null; }
  }

  // ---------------------------------------------------------------- pixels
  async function decode(file) {
    // imageOrientation "none": PIL does not apply EXIF rotation either (and the 8-view TTA covers rotations)
    const bmp = await createImageBitmap(file, { imageOrientation: "none", premultiplyAlpha: "none", colorSpaceConversion: "none" });
    const c = new OffscreenCanvas(bmp.width, bmp.height);
    const g = c.getContext("2d", { willReadFrequently: true });
    g.drawImage(bmp, 0, 0);
    const { data } = g.getImageData(0, 0, bmp.width, bmp.height);
    return { w: bmp.width, h: bmp.height, rgba: data };
  }

  // Pillow's ImagingResample with the BILINEAR (triangle) filter: separable, antialiased when shrinking,
  // each pass rounded to 8 bits like Pillow does for 8-bit images.
  function coeffs(inSize, outSize) {
    const scale = inSize / outSize, fscale = Math.max(scale, 1), support = fscale;
    const out = [];
    for (let i = 0; i < outSize; i++) {
      const center = (i + 0.5) * scale;
      const xmin = Math.max(Math.trunc(center - support + 0.5), 0);
      const xmax = Math.min(Math.trunc(center + support + 0.5), inSize);
      const w = []; let sum = 0;
      for (let x = xmin; x < xmax; x++) {
        const t = Math.abs((x - center + 0.5) / fscale), v = t < 1 ? 1 - t : 0;
        w.push(v); sum += v;
      }
      out.push({ xmin, w: w.map((v) => (sum ? v / sum : 0)) });
    }
    return out;
  }
  const clamp8 = (v) => (v < 0 ? 0 : v > 255 ? 255 : Math.round(v));

  function resizeRGB(img, size) {
    const { w, h, rgba } = img;
    const cx = coeffs(w, size), cy = coeffs(h, size);
    const mid = new Uint8ClampedArray(size * h * 3);        // horizontal pass
    for (let y = 0; y < h; y++) {
      for (let i = 0; i < size; i++) {
        const { xmin, w: ws } = cx[i]; let r = 0, g = 0, b = 0;
        for (let k = 0; k < ws.length; k++) {
          const p = (y * w + xmin + k) * 4, c = ws[k];
          r += rgba[p] * c; g += rgba[p + 1] * c; b += rgba[p + 2] * c;
        }
        const q = (y * size + i) * 3;
        mid[q] = clamp8(r); mid[q + 1] = clamp8(g); mid[q + 2] = clamp8(b);
      }
    }
    const out = new Uint8ClampedArray(size * size * 3);    // vertical pass
    for (let j = 0; j < size; j++) {
      const { xmin: ymin, w: ws } = cy[j];
      for (let i = 0; i < size; i++) {
        let r = 0, g = 0, b = 0;
        for (let k = 0; k < ws.length; k++) {
          const p = ((ymin + k) * size + i) * 3, c = ws[k];
          r += mid[p] * c; g += mid[p + 1] * c; b += mid[p + 2] * c;
        }
        const q = (j * size + i) * 3;
        out[q] = clamp8(r); out[q + 1] = clamp8(g); out[q + 2] = clamp8(b);
      }
    }
    return out;
  }

  // the 8 dihedral views in skinlesion.predict.dihedral_views order: rot90^k (k=0..3), then rot90^k of the
  // horizontally flipped image. torch.rot90(x, 1, (2,3)) maps out[i][j] = in[j][S-1-i].
  function views(rgb, size, mean, std) {
    const S = size, plane = S * S, data = new Float32Array(8 * 3 * plane);
    const src = (i, j, flip) => ((i * S + (flip ? S - 1 - j : j)) * 3);
    for (let v = 0; v < 8; v++) {
      const k = v % 4, flip = v >= 4;
      for (let i = 0; i < S; i++) {
        for (let j = 0; j < S; j++) {
          let a = i, b = j;                                  // undo k quarter-turns to find the source pixel
          for (let t = 0; t < k; t++) { const na = b, nb = S - 1 - a; a = na; b = nb; }
          const p = src(a, b, flip), o = v * 3 * plane + i * S + j;
          for (let c = 0; c < 3; c++) data[o + c * plane] = (rgb[p + c] / 255 - mean[c]) / std[c];
        }
      }
    }
    return data;
  }

  // ---------------------------------------------------------------- the pipeline
  function softmaxMean(logits, n, k) {
    const out = new Float64Array(k);
    for (let r = 0; r < n; r++) {
      let m = -Infinity; for (let c = 0; c < k; c++) m = Math.max(m, logits[r * k + c]);
      let s = 0; const e = [];
      for (let c = 0; c < k; c++) { e.push(Math.exp(logits[r * k + c] - m)); s += e[c]; }
      for (let c = 0; c < k; c++) out[c] += e[c] / s / n;
    }
    return out;
  }

  function knnScore(feat, bank, dim, k) {
    let norm = 0; for (let d = 0; d < dim; d++) norm += feat[d] * feat[d];
    norm = Math.max(Math.sqrt(norm), 1e-8);
    const n = bank.length / dim, sims = new Float32Array(n);
    for (let r = 0; r < n; r++) {
      let s = 0; const o = r * dim;
      for (let d = 0; d < dim; d++) s += bank[o + d] * feat[d];
      sims[r] = s / norm;
    }
    sims.sort();
    let top = 0; for (let r = n - k; r < n; r++) top += sims[r];
    return 1 - top / k;
  }

  function qualityProblem(img) {
    if (Math.min(img.w, img.h) < 64) return "Image is too small (min 64px per side).";
    // Pillow's RGB -> L conversion (fixed point): (R*19595 + G*38470 + B*7471 + 0x8000) >> 16
    const n = img.w * img.h; let s = 0, s2 = 0;
    for (let p = 0; p < n; p++) {
      const L = (img.rgba[p * 4] * 19595 + img.rgba[p * 4 + 1] * 38470 + img.rgba[p * 4 + 2] * 7471 + 0x8000) >> 16;
      s += L; s2 += L * L;
    }
    const mean = s / n, sd = Math.sqrt(Math.max(s2 / n - mean * mean, 0));
    return sd < 5 ? "Image looks blank or uniform; please retake the photo." : null;
  }

  const r4 = (x) => Math.round(x * 1e4) / 1e4;

  async function predict(file, onStage) {
    const say = (stage, frac, total) => onStage && onStage(stage, frac, total);
    await load((frac, total) => say("download", frac, total));
    say("scope");
    const img = await decode(file);
    const K = meta.classes.length;
    const raw = new Float64Array(K), feats = [];
    for (let m = 0; m < sessions.length; m++) {
      const mem = meta.members[m];
      if (m === 0) say("models", backend);
      const x = views(resizeRGB(img, mem.img_size), mem.img_size, mem.mean, mem.std);
      const out = await sessions[m].run({ input: new ort.Tensor("float32", x, [8, 3, mem.img_size, mem.img_size]) });
      const p = softmaxMean(out.logits.data, 8, K);
      for (let c = 0; c < K; c++) raw[c] += p[c] / sessions.length;
      const dim = out.features.dims[1];
      feats.push(out.features.data.slice(0, dim));            // view 0: the unrotated image
    }
    // scope gate first, as in /api/predict
    const g = meta.gate;
    let score = 0;
    for (let m = 0; m < feats.length; m++) {
      score += (knnScore(feats[m], banks[m], feats[m].length, g.k) - g.mus[m]) / g.sds[m] / feats.length;
    }
    if (score > g.threshold) {
      const err = new Error(meta.texts.out_of_scope); err.status = 422; throw err;
    }
    const q = qualityProblem(img);
    if (q) { const err = new Error(q); err.status = 422; throw err; }

    // calibration (display only)
    const T = meta.temperature; let z = 0;
    const shown = Array.from(raw, (p) => { const v = Math.pow(Math.max(p, 1e-8), 1 / T); z += v; return v; }).map((v) => v / z);
    const order = shown.map((p, i) => i).sort((a, b) => shown[b] - shown[a]);
    const predictions = order.map((i) => ({
      code: meta.classes[i], name: meta.class_names[meta.classes[i]] || meta.classes[i],
      probability: r4(shown[i]), raw_probability: r4(raw[i]),
    }));
    // flag: skinlesion/triage.py assess_risk
    const BAD = new Set(["mel", "bcc", "akiec"]);
    const concern = predictions.filter((p) => BAD.has(p.code)).reduce((a, p) => a + p.raw_probability, 0);
    const top = predictions[0];
    const topRaw = Math.max(...predictions.map((p) => p.raw_probability));
    const risk = BAD.has(top.code) || concern >= 0.2 ? "high" : topRaw < 0.5 ? "elevated" : "low";
    const t = meta.texts, parts = [`The model's closest match is '${top.name}' (${Math.round(top.probability * 100)}% confidence).`];
    parts.push(risk === "high" ? t.explain_high : risk === "elevated" ? t.explain_elevated : t.explain_low);
    return {
      predictions, risk, concern_probability: r4(concern), needs_review: risk !== "low" || topRaw < 0.5,
      explanation: parts.join(" "), disclaimer: t.disclaimer, info: meta.class_info[top.code] || null,
      scope: { score: r4(score), threshold: r4(g.threshold) }, backend,
    };
  }

  window.LocalScreen = { predict, load, backend: () => backend };
})();
