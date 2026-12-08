// The whole "LLM runtime": tokenizer + forward pass of the trained mini GPT, in plain JavaScript.
function makeModel(J) {
  const { V, D, L, H, CTX } = J.cfg, hs = D / H;
  // --- weights: one long list of numbers (stored as 16-bit floats, base64) ---
  const s = atob(J.w), n = s.length / 2, W = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const h = s.charCodeAt(2 * i) | (s.charCodeAt(2 * i + 1) << 8), e = (h >> 10) & 31, f = h & 1023, sg = h >> 15 ? -1 : 1;
    W[i] = e === 0 ? sg * f * 2 ** -24 : e === 31 ? (f ? NaN : sg * Infinity) : sg * (1 + f / 1024) * 2 ** (e - 15);
  }
  const P = {}; let off = 0;
  for (const p of J.layout) { P[p.name] = W.subarray(off, off + p.n); off += p.n; }

  // --- tokenizer ---
  const tid = new Map(J.vocab.map((t, i) => [t, i]));
  const rank = new Map(J.merges.map((m, i) => [m[0] + "\u0000" + m[1], i]));
  function encode(text) {
    const ids = []; let dropped = 0;
    for (const w of text.match(/ ?[A-Za-z0-9_]+|[^A-Za-z0-9_]/g) || []) {
      let sym = [];
      for (const c of w) { if (tid.has(c)) sym.push(c); else dropped++; }
      while (sym.length > 1) {
        let best = Infinity, at = -1;
        for (let i = 0; i < sym.length - 1; i++) {
          const r = rank.get(sym[i] + "\u0000" + sym[i + 1]);
          if (r !== undefined && r < best) { best = r; at = i; }
        }
        if (at < 0) break;
        sym.splice(at, 2, sym[at] + sym[at + 1]);
      }
      for (const x of sym) ids.push(tid.get(x));
    }
    return { ids, dropped };
  }
  const decode = ids => ids.map(i => J.vocab[i]).join("");

  // --- forward pass ---
  function linear(x, T, inD, outD, Wm, b) {
    const y = new Float32Array(T * outD);
    for (let t = 0; t < T; t++) for (let o = 0; o < outD; o++) {
      let a = b[o]; const wo = o * inD, xo = t * inD;
      for (let i = 0; i < inD; i++) a += Wm[wo + i] * x[xo + i];
      y[t * outD + o] = a;
    }
    return y;
  }
  function norm(x, T, g, b) {
    const y = new Float32Array(T * D);
    for (let t = 0; t < T; t++) {
      let m = 0, v = 0;
      for (let j = 0; j < D; j++) m += x[t * D + j];
      m /= D;
      for (let j = 0; j < D; j++) v += (x[t * D + j] - m) ** 2;
      const sd = Math.sqrt(v / D + 1e-5);
      for (let j = 0; j < D; j++) y[t * D + j] = (x[t * D + j] - m) / sd * g[j] + b[j];
    }
    return y;
  }
  // ids: up to CTX token ids. Returns scores for the next token + where the last layer "looked".
  function forward(ids) {
    const T = ids.length, x = new Float32Array(T * D), look = new Float32Array(T);
    for (let t = 0; t < T; t++) for (let j = 0; j < D; j++) x[t * D + j] = P["tok.weight"][ids[t] * D + j] + P["pos.weight"][t * D + j];
    for (let l = 0; l < L; l++) {
      const p = k => P[`blocks.${l}.${k}`];
      const qkv = linear(norm(x, T, p("ln1.weight"), p("ln1.bias")), T, D, 3 * D, p("qkv.weight"), p("qkv.bias"));
      const a = new Float32Array(T * D), sc = new Float32Array(T);
      for (let h = 0; h < H; h++) for (let t = 0; t < T; t++) {
        let mx = -Infinity;
        for (let u = 0; u <= t; u++) {
          let d = 0;
          for (let j = 0; j < hs; j++) d += qkv[t * 3 * D + h * hs + j] * qkv[u * 3 * D + D + h * hs + j];
          sc[u] = d / Math.sqrt(hs); if (sc[u] > mx) mx = sc[u];
        }
        let z = 0;
        for (let u = 0; u <= t; u++) { sc[u] = Math.exp(sc[u] - mx); z += sc[u]; }
        for (let u = 0; u <= t; u++) {
          const w = sc[u] / z;
          if (l === L - 1 && t === T - 1) look[u] += w / H;
          for (let j = 0; j < hs; j++) a[t * D + h * hs + j] += w * qkv[u * 3 * D + 2 * D + h * hs + j];
        }
      }
      const pr = linear(a, T, D, D, p("proj.weight"), p("proj.bias"));
      for (let i = 0; i < x.length; i++) x[i] += pr[i];
      const m = linear(norm(x, T, p("ln2.weight"), p("ln2.bias")), T, D, 4 * D, p("fc1.weight"), p("fc1.bias"));
      for (let i = 0; i < m.length; i++) { const v = m[i]; m[i] = 0.5 * v * (1 + Math.tanh(0.7978845608 * (v + 0.044715 * v * v * v))); }
      const o = linear(m, T, 4 * D, D, p("fc2.weight"), p("fc2.bias"));
      for (let i = 0; i < x.length; i++) x[i] += o[i];
    }
    const xf = norm(x, T, P["lnf.weight"], P["lnf.bias"]), logits = new Float32Array(V), base = (T - 1) * D;
    for (let v = 0; v < V; v++) { let d = 0; for (let j = 0; j < D; j++) d += xf[base + j] * P["tok.weight"][v * D + j]; logits[v] = d; }
    return { logits, look };
  }
  function probs(logits, temp) {
    const t = Math.max(temp, 0.05); let mx = -Infinity;
    for (const v of logits) if (v > mx) mx = v;
    const p = Float32Array.from(logits, v => Math.exp((v - mx) / t)); let z = 0;
    for (const v of p) z += v;
    return p.map(v => v / z);
  }
  return { cfg: J.cfg, vocab: J.vocab, P, encode, decode, forward, probs };
}
if (typeof module !== "undefined") module.exports = { makeModel };
