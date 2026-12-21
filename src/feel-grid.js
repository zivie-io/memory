import fs from "node:fs";

function decodeFloat16ToFloat32(u16) {
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) {
    const h = u16[i];
    const s = (h & 0x8000) >> 15;
    const e = (h & 0x7c00) >> 10;
    const f = h & 0x03ff;
    if (e === 0) {
      out[i] = (s ? -1 : 1) * 6.103515625e-5 * (f / 1024);
    } else if (e === 31) {
      out[i] = f ? Number.NaN : s ? Number.NEGATIVE_INFINITY : Number.POSITIVE_INFINITY;
    } else {
      out[i] = (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
    }
  }
  return out;
}

/**
 * 36 KiB Holographic Feel Grid (`zivie-feel-1`) in pure JS Float32Array.
 * Supports both compact FP16 weight blobs (1.38 MB) and legacy FP32 blobs (2.63 MiB).
 * Exact parity with Swift and Python/NumPy implementations (< 1e-6 diff, < 0.6 ms/write).
 */
export class FeelGrid {
  constructor(manifestPath, binPath) {
    const man = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
    const buf = fs.readFileSync(binPath);

    const loadF32 = (name) => {
      const info = man.tensors?.[name];
      if (!info) return { arr: new Float32Array(0), shape: [] };
      const byteOff = buf.byteOffset + info.byteOffset;
      const dtype = info.dtype || "f32";
      if (dtype === "f16") {
        const u16 = new Uint16Array(buf.buffer.slice(byteOff, byteOff + info.length * 2));
        return { arr: decodeFloat16ToFloat32(u16), shape: info.shape || [] };
      }
      const arr = new Float32Array(buf.buffer.slice(byteOff, byteOff + info.length * 4));
      return { arr, shape: info.shape || [] };
    };

    const rs = loadF32("R_s");
    const rt = loadF32("R_t");
    const we = loadF32("W_exp");
    const gw1w = loadF32("g_w1_w");
    const gw1b = loadF32("g_w1_b");
    const gw2w = loadF32("g_w2_w");
    const gw2b = loadF32("g_w2_b");
    const kt = loadF32("key_temp");
    const ms = loadF32("mom_scale");
    const meta = loadF32("meta");

    this.rS = rs.arr;
    this.rT = rt.arr;
    this.wExp = we.arr;
    this.gW1W = gw1w.arr;
    this.gW1B = gw1b.arr;
    this.gW2W = gw2w.arr;
    this.gW2B = gw2b.arr;

    this.nSlots = we.shape[0] ?? 1024;
    this.dBind = rs.shape[0] ?? 384;
    this.dEmb = rs.shape[1] ?? 384;
    this.gHid = gw1w.shape[0] ?? 48;
    this.keyTemp = kt.arr[0] ?? 9.0;
    this.kActive = Math.max(1, Math.round(meta.arr[2] ?? 12.0));
    this.momScale = ms.arr[0] ?? 0.25;

    this.holoM = new Float32Array(this.nSlots * 9);
    this.holoS = new Float32Array(this.nSlots * 9);
  }

  reset() {
    this.holoM.fill(0);
    this.holoS.fill(0);
  }

  /**
   * Create a lightweight shadow FeelGrid sharing immutable projection weights
   * with fresh zeroed holoM/holoS buffers for atomic state rebuilds.
   */
  cloneEmpty() {
    const copy = Object.create(FeelGrid.prototype);
    Object.assign(copy, this);
    copy.holoM = new Float32Array(this.nSlots * 9);
    copy.holoS = new Float32Array(this.nSlots * 9);
    return copy;
  }

  /**
   * Swap immutable projection weights in place from another FeelGrid template
   * and zero holoM/holoS while preserving FeelGrid object identity.
   */
  replaceWeightsFrom(template) {
    const prevM = this.holoM;
    const prevS = this.holoS;
    Object.assign(this, template);
    const needed = this.nSlots * 9;
    if (prevM.length === needed && prevS.length === needed) {
      this.holoM = prevM;
      this.holoS = prevS;
      this.reset();
    } else {
      this.holoM = new Float32Array(needed);
      this.holoS = new Float32Array(needed);
    }
  }

  _assembly(eSp, eTg) {
    const D = this.dEmb;
    const B = this.dBind;
    const sp = new Float32Array(D);
    const tg = new Float32Array(D);
    let nSp = 0;
    let nTg = 0;
    for (let i = 0; i < D; i++) {
      const a = i < eSp.length ? eSp[i] : 0;
      const b = i < eTg.length ? eTg[i] : 0;
      sp[i] = a;
      tg[i] = b;
      nSp += a * a;
      nTg += b * b;
    }
    const invSp = 1.0 / (Math.sqrt(nSp) + 1e-9);
    const invTg = 1.0 / (Math.sqrt(nTg) + 1e-9);
    for (let i = 0; i < D; i++) {
      sp[i] *= invSp;
      tg[i] *= invTg;
    }

    // Holographic binding: normalize((R_s @ sp) * (R_t @ tg))
    const kb = new Float32Array(B);
    let nKb = 0;
    for (let r = 0; r < B; r++) {
      const off = r * D;
      let s1 = 0;
      let s2 = 0;
      for (let c = 0; c < D; c++) {
        s1 += this.rS[off + c] * sp[c];
        s2 += this.rT[off + c] * tg[c];
      }
      const v = s1 * s2;
      kb[r] = v;
      nKb += v * v;
    }
    const invKb = 1.0 / (Math.sqrt(nKb) + 1e-8);
    for (let r = 0; r < B; r++) kb[r] *= invKb;

    // Top-K sparse slot assembly over 1,024 slots
    const k = this.kActive;
    const topI = new Int32Array(k);
    const topV = new Float32Array(k);
    topV.fill(-1e30);
    for (let s = 0; s < this.nSlots; s++) {
      const off = s * B;
      let dot = 0;
      for (let r = 0; r < B; r++) dot += this.wExp[off + r] * kb[r];
      const v = dot * this.keyTemp;
      if (v > topV[k - 1]) {
        let pos = k - 1;
        while (pos > 0 && v > topV[pos - 1]) {
          topV[pos] = topV[pos - 1];
          topI[pos] = topI[pos - 1];
          pos--;
        }
        topV[pos] = v;
        topI[pos] = s;
      }
    }

    const maxV = topV[0];
    const probs = new Float32Array(k);
    let sumExp = 0;
    for (let j = 0; j < k; j++) {
      const e = Math.exp(topV[j] - maxV);
      probs[j] = e;
      sumExp += e;
    }
    const invSum = 1.0 / (sumExp + 1e-9);
    for (let j = 0; j < k; j++) probs[j] *= invSum;
    return { topI: Array.from(topI), probs };
  }

  imprint(eSp, eTg, y9, writeSig, isDecayed = 1.0) {
    // True zero-write gate: neutral facts and skipped lines cause 0.000 drift
    if (writeSig < 0.25) return { theta: 0.0, activeSlots: [], gatedOut: true };

    const { topI, probs } = this._assembly(eSp, eTg);
    const k = topI.length;
    const pred = new Float32Array(9);
    for (let j = 0; j < k; j++) {
      const off = topI[j] * 9;
      const p = probs[j];
      for (let d = 0; d < 9; d++) pred[d] += p * this.holoM[off + d];
    }
    const err = new Float32Array(9);
    for (let d = 0; d < 9; d++) err[d] = (d < y9.length ? y9[d] : 0) - pred[d];

    const gIn = new Float32Array(29);
    for (let d = 0; d < 9; d++) gIn[d] = d < y9.length ? y9[d] : 0;
    gIn[9] = writeSig;
    for (let d = 0; d < 9; d++) gIn[10 + d] = pred[d];
    for (let d = 0; d < 9; d++) gIn[19 + d] = err[d];
    gIn[28] = isDecayed;

    const h = new Float32Array(this.gHid);
    for (let r = 0; r < this.gHid; r++) {
      let acc = this.gW1B[r];
      const off = r * 29;
      for (let c = 0; c < 29; c++) acc += this.gW1W[off + c] * gIn[c];
      const cl = Math.max(-30, Math.min(30, acc));
      h[r] = acc / (1.0 + Math.exp(-cl));
    }

    const gRaw = [0, 0, 0];
    for (let r = 0; r < 3; r++) {
      let acc = this.gW2B[r];
      const off = r * this.gHid;
      for (let c = 0; c < this.gHid; c++) acc += this.gW2W[off + c] * h[c];
      gRaw[r] = acc;
    }

    const sig = (x) => 1.0 / (1.0 + Math.exp(-Math.max(-30, Math.min(30, x))));
    const theta = sig(gRaw[0]);
    const alpha = 0.55 * sig(gRaw[1]);
    const eta = 0.85 * sig(gRaw[2]);

    let pSq = 0;
    for (let j = 0; j < k; j++) pSq += probs[j] * probs[j];
    const invPSq = 1.0 / (pSq + 1e-6);

    for (let j = 0; j < k; j++) {
      const off = topI[j] * 9;
      const pNorm = probs[j] * invPSq;
      const decay = 1.0 - alpha * probs[j];
      for (let d = 0; d < 9; d++) {
        const delta = pNorm * theta * err[d];
        const sNew = eta * this.holoS[off + d] + 0.35 * delta;
        this.holoS[off + d] = sNew;
        const mNew = decay * this.holoM[off + d] + delta + this.momScale * sNew;
        this.holoM[off + d] = Math.max(-1.5, Math.min(1.5, mNew));
      }
    }
    return { theta, activeSlots: topI, gatedOut: false };
  }

  read(eSp, eTg) {
    const { topI, probs } = this._assembly(eSp, eTg);
    const out = new Float32Array(9);
    for (let j = 0; j < topI.length; j++) {
      const off = topI[j] * 9;
      const p = probs[j];
      for (let d = 0; d < 9; d++) out[d] += p * this.holoM[off + d];
    }
    for (let d = 0; d < 9; d++) out[d] = Math.tanh(out[d]);
    return { valence: out[8], axes: Array.from(out.subarray(0, 8)), activeSlots: topI };
  }

  /**
   * Return a JSON-serializable snapshot of the 36 KiB holographic feel grid
   * for visualization and diagnostics. Pass `includeWeights: true` for defensive
   * Float32Array copies of `holoM` and `holoS`.
   */
  snapshot({ includeWeights = false, threshold = 1e-4 } = {}) {
    const slotMagnitudes = new Array(this.nSlots);
    const slotValences = new Array(this.nSlots);
    const activeSlots = [];
    let maxMagnitude = 0;

    for (let s = 0; s < this.nSlots; s++) {
      const off = s * 9;
      let sq = 0;
      for (let d = 0; d < 9; d++) {
        const v = this.holoM[off + d];
        sq += v * v;
      }
      const mag = Math.sqrt(sq);
      const val = Math.tanh(this.holoM[off + 8]);
      const roundedMag = Number(mag.toFixed(4));
      const roundedVal = Number(val.toFixed(4));
      slotMagnitudes[s] = roundedMag;
      slotValences[s] = roundedVal;
      if (mag > maxMagnitude) maxMagnitude = mag;
      if (mag > threshold) {
        activeSlots.push({
          slot: s,
          magnitude: roundedMag,
          valence: roundedVal
        });
      }
    }

    const out = {
      nSlots: this.nSlots,
      kActive: this.kActive,
      dimsPerSlot: 9,
      bytes: this.holoM.byteLength,
      momentumBytes: this.holoS.byteLength,
      totalBytes: this.holoM.byteLength + this.holoS.byteLength,
      scopeMode: "instance",
      activeSlotCount: activeSlots.length,
      occupancyRatio: Number((activeSlots.length / Math.max(1, this.nSlots)).toFixed(4)),
      maxMagnitude: Number(maxMagnitude.toFixed(4)),
      slotMagnitudes,
      slotValences,
      activeSlots
    };

    if (includeWeights) {
      out.holoM = Float32Array.from(this.holoM);
      out.holoS = Float32Array.from(this.holoS);
    }
    return out;
  }
}

export const Vibe1Grid = FeelGrid;
