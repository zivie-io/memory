import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { createRequire } from "node:module";
import { MemoryStore } from "./store.js";
import { WordPieceTokenizer, ByteLevelBPETokenizer, UnigramTokenizer } from "./tokenizers.js";
import { extractStylometrics, summarizeStyle, STYLO_DIM } from "./stylometrics.js";
import { FeelGrid } from "./feel-grid.js";
import { resolveModelFile, resolveModelsDir } from "./models.js";

let _ortCache = null;

function realExecDir() {
  try {
    return path.dirname(fs.realpathSync(process.execPath));
  } catch {
    return path.dirname(process.execPath);
  }
}

function loadOrt() {
  if (_ortCache) return _ortCache;
  const execDir = realExecDir();
  const bundledOrt = path.join(execDir, "runtime", "ort.cjs");
  const pkgName = "onnxruntime-node";
  const resolvers = [
    () => (fs.existsSync(bundledOrt) ? createRequire(bundledOrt)(bundledOrt) : null),
    () => createRequire(import.meta.url)(pkgName),
    () => createRequire(path.join(process.cwd(), "package.json"))(pkgName)
  ];
  const errors = [];
  for (const fn of resolvers) {
    try {
      const mod = fn();
      if (mod?.InferenceSession) {
        mod.env.logLevel = "error";
        _ortCache = mod;
        return mod;
      }
    } catch (err) {
      errors.push(err?.message || String(err));
    }
  }
  throw new Error(
    `Could not load onnxruntime-node (execDir=${execDir}). Run "bun install" or "npm install" first.\n${errors.join("\n")}`
  );
}

const DEFAULT_CONFIG = {
  localToneGuard: false, // off by default when a frontier agent compacts; true for standalone/small models
  rerank: "auto",        // "off" | "auto" | "always"
  verify: "off",         // "off" | "auto" | "always" (lazy DeBERTa-v3-xsmall NLI verifier)
  loading: "lazy",       // "lazy" (~39 MiB core idle) | "eager" (preload specialists at boot)
  idleUnloadMs: 120_000  // auto-evict lazy specialists after 2 min idle (0 = keep loaded)
};

function l2Normalize(vec) {
  const out = new Float32Array(vec.length);
  let sq = 0;
  for (let i = 0; i < vec.length; i++) sq += vec[i] * vec[i];
  const inv = 1.0 / (Math.sqrt(sq) + 1e-9);
  for (let i = 0; i < vec.length; i++) out[i] = vec[i] * inv;
  return out;
}

function dot(a, b) {
  const n = Math.min(a.length, b.length);
  let s = 0;
  for (let i = 0; i < n; i++) s += a[i] * b[i];
  return s;
}

function sigmoid(x) {
  return 1.0 / (1.0 + Math.exp(-Math.max(-20, Math.min(20, x))));
}

function hasNonZero(v) {
  for (let i = 0; i < v.length; i++) if (Math.abs(v[i]) > 1e-5) return true;
  return false;
}

function normalizedFact(text) {
  return String(text || "")
    .normalize("NFC")
    .toLowerCase()
    .trim()
    .replace(/\s+/g, " ")
    .replace(/[.!? ]+$/g, "");
}

function simpleBM25(query, docs) {
  const toks = (s) =>
    String(s || "")
      .toLowerCase()
      .split(/[^a-z0-9_./:-]+/)
      .filter((t) => t.length >= 2);
  const qToks = toks(query);
  if (qToks.length === 0 || docs.length === 0) return docs.map(() => 0);
  const dToks = docs.map(toks);
  const N = docs.length;
  const avgdl = Math.max(1.0, dToks.reduce((a, d) => a + d.length, 0) / N);
  const df = new Map();
  for (const d of dToks) for (const w of new Set(d)) df.set(w, (df.get(w) ?? 0) + 1);
  return dToks.map((d) => {
    if (d.length === 0) return 0;
    const tf = new Map();
    for (const w of d) tf.set(w, (tf.get(w) ?? 0) + 1);
    const dl = d.length;
    let s = 0;
    for (const w of qToks) {
      const f = tf.get(w);
      if (!f) continue;
      const dfw = df.get(w) ?? 0;
      const idf = Math.log(1.0 + (N - dfw + 0.5) / (dfw + 0.5));
      s += (idf * (f * 2.5)) / (f + 1.5 * (0.25 + (0.75 * dl) / avgdl));
    }
    return s;
  });
}

function computeLookupEvidenceStats(query, memTexts, memCos, memBmRaw, epTopCos, epTopBmRaw) {
  const stop = new Set([
    "what", "which", "when", "where", "why", "how", "did", "does", "that", "this", "with", "from",
    "into", "have", "were", "been", "about", "would", "should", "could", "there", "their", "then",
    "than", "also", "just", "like", "your", "they", "them", "some", "more", "most", "very", "much",
    "still", "really"
  ]);
  const content = (s) =>
    new Set(
      String(s || "")
        .toLowerCase()
        .split(/[^a-z0-9_./-]+/)
        .filter((t) => t.length >= 3 && !stop.has(t))
    );
  const qt = content(query);
  const joined = memTexts.join(" ").toLowerCase();
  const ct = content(joined);
  let inter = 0;
  for (const w of qt) if (ct.has(w)) inter++;
  const qCov = inter / Math.max(1, qt.size);
  const techTokens = String(query || "")
    .split(/\s+/)
    .filter((t) => t.length >= 3 && (/\d/.test(t) || /[_/. -]/.test(t)));
  const rareSet = techTokens.length
    ? new Set(techTokens.map((t) => t.toLowerCase()))
    : new Set([...qt].filter((w) => w.length >= 7));
  let rareHits = 0;
  for (const r of rareSet) if (joined.includes(r)) rareHits++;
  const rareCov = rareHits / Math.max(1, rareSet.size);
  const topJoined = memTexts.slice(0, 3).join(" ");
  const digitRuns = (topJoined.match(/\d+/g) || []).length;
  const detailHits = Math.min(1.0, digitRuns / 6.0);
  const cTop = memCos[0] ?? 0;
  const c2nd = memCos[1] ?? cTop;
  const cMean = memCos.length ? memCos.reduce((a, b) => a + b, 0) / memCos.length : 0;
  const cBmTop = memBmRaw[0] ?? 0;
  const epCosGap = epTopCos - cTop;
  const epBmGap = Math.tanh((epTopBmRaw - cBmTop) / 6.0);
  const lowQ = String(query || "").toLowerCase();
  const cues = [
    "exact", "which file", "what file", "which function", "what function", "which line",
    "formula", "condition", "allowlist", "host", "url", "port", "flag", "command",
    "error", "pid", "budget", "exit code", "why did we leave"
  ];
  const qCue = cues.some((c) => lowQ.includes(c)) ? 1.0 : 0.0;
  const hasTechQ = techTokens.length > 0 ? 1.0 : 0.0;
  return Float32Array.from([
    qCov, rareCov, detailHits, epTopCos, epCosGap, epBmGap, qCue, hasTechQ,
    cTop, cTop - c2nd, cMean, Math.min(1.0, cBmTop / 12.0)
  ]);
}

function looksLikePatternQuery(q) {
  const low = String(q || "").toLowerCase();
  return [
    "most common", "over and over", "recurring", "repeatedly", "keep running into",
    "running into", "kind of issues", "types of bugs", "overall", "patterns",
    "themes", "biggest friction", "usually"
  ].some((s) => low.includes(s));
}

export { resolveModelsDir };

/**
 * Core local memory engine (`zivie-mem-1`) for Bun and Node 22.5+.
 * Embeddable directly in-process or wrapped by the `zm` CLI and MCP server.
 */
export class ZivieMemory {
  constructor({ dbPath, modelsDir, config = {} }) {
    this.dbPath = dbPath;
    this.modelsDir = modelsDir;
    this.config = { ...DEFAULT_CONFIG, ...config };
    this.store = new MemoryStore(dbPath);
    this.ort = loadOrt();

    const senseTokPath = resolveModelFile(modelsDir, "senseTokenizer");
    if (!senseTokPath) {
      throw new Error(`Missing tokenizer for zivie-sense-1 in ${modelsDir}`);
    }
    this.wordPiece = new WordPieceTokenizer(senseTokPath);

    const feelManifestPath = resolveModelFile(modelsDir, "feelManifest");
    const feelWeightsPath = resolveModelFile(modelsDir, "feelWeights");
    if (!feelManifestPath || !feelWeightsPath) {
      throw new Error(`Missing zivie-feel-1 grid assets in ${modelsDir}`);
    }
    this.feelGrid = new FeelGrid(feelManifestPath, feelWeightsPath);
    this.vibeGrid = this.feelGrid;

    // Always-on core ONNX sessions (~38 MiB total)
    this.senseSess = null;
    this.episodeSess = null;
    this.lookupSess = null;
    this.tasteStepSess = null;
    this.tasteScorerSess = null;
    this.expandStepSess = null;
    this.expandSess = null;

    // Lazy specialists (loaded on demand, auto-evicted after idleUnloadMs)
    this.rerankSess = null;
    this.rerankTokenizer = null;
    this._rerankTimer = null;

    this.verifySess = null;
    this.verifyTokenizer = null;
    this._verifyTimer = null;

    this._resetStates();
    this.impressionsMap = new Map();
    this._entityEmbCache = new Map();
    this._userEmb = null;
    this.coldStartMs = 0;
  }

  _resetStates() {
    this.tasteMSlow = new Float32Array(4 * 32);
    this.tasteMFast = new Float32Array(4 * 32);
    this.tasteYSlow = new Float32Array(32);
    this.tasteYFast = new Float32Array(32);
    this.tasteNEff = new Float32Array([0]);
    this.expandState = new Float32Array(16 * 384);
    this.slowStylo = new Float32Array(STYLO_DIM);
    this.fastStylo = new Float32Array(STYLO_DIM);
    this.styleTurnCount = 0;
  }

  async init() {
    const ort = this.ort;
    const sessOpts = (threads = 1) => ({
      executionProviders: ["cpu"],
      intraOpNumThreads: threads,
      interOpNumThreads: 1,
      graphOptimizationLevel: "all"
    });
    const loadOptional = async (key, threads = 1) => {
      const p = resolveModelFile(this.modelsDir, key);
      if (!p) return null;
      return ort.InferenceSession.create(p, sessOpts(threads));
    };

    const t0 = performance.now();
    const sensePath = resolveModelFile(this.modelsDir, "senseModel");
    if (!sensePath) {
      throw new Error(`Missing zivie-sense-1.onnx in ${this.modelsDir}`);
    }
    this.senseSess = await ort.InferenceSession.create(sensePath, sessOpts(4));

    [
      this.episodeSess,
      this.lookupSess,
      this.tasteStepSess,
      this.tasteScorerSess,
      this.expandStepSess,
      this.expandSess
    ] = await Promise.all([
      loadOptional("episodeModel", 1),
      loadOptional("lookupModel", 1),
      loadOptional("tasteStepModel", 1),
      loadOptional("tasteScorerModel", 1),
      loadOptional("expandStepModel", 1),
      loadOptional("expandModel", 1)
    ]);

    const [u] = await this.encode(["User"]);
    this._userEmb = u.embedding;

    await this.rebuildStates();

    if (this.config.loading === "eager") {
      if (this.config.rerank !== "off") await this.ensureRerankerLoaded();
      if (this.config.verify !== "off") await this.ensureVerifierLoaded();
    }

    this.coldStartMs = performance.now() - t0;
    return this;
  }

  async close() {
    if (this._rerankTimer) clearTimeout(this._rerankTimer);
    if (this._verifyTimer) clearTimeout(this._verifyTimer);
    await this._unloadReranker();
    await this._unloadVerifier();
    this.store.close();
  }

  async ensureRerankerLoaded() {
    if (this.rerankSess) {
      this._bumpRerankIdleTimer();
      return true;
    }
    const modelPath = resolveModelFile(this.modelsDir, "rerankModel");
    const tokPath = resolveModelFile(this.modelsDir, "rerankTokenizer");
    if (!modelPath || !tokPath) return false;
    if (!this.rerankTokenizer) {
      this.rerankTokenizer = new ByteLevelBPETokenizer(tokPath);
    }
    const threads = Math.min(8, Math.max(4, os.cpus().length));
    this.rerankSess = await this.ort.InferenceSession.create(modelPath, {
      executionProviders: ["cpu"],
      intraOpNumThreads: threads,
      interOpNumThreads: 1,
      graphOptimizationLevel: "all"
    });
    this._bumpRerankIdleTimer();
    return true;
  }

  _bumpRerankIdleTimer() {
    if (this._rerankTimer) clearTimeout(this._rerankTimer);
    const ms = Number(this.config.idleUnloadMs ?? 0);
    if (ms > 0) {
      this._rerankTimer = setTimeout(() => {
        this._unloadReranker().catch(() => {});
      }, ms);
      this._rerankTimer.unref?.();
    }
  }

  async _unloadReranker() {
    if (this._rerankTimer) {
      clearTimeout(this._rerankTimer);
      this._rerankTimer = null;
    }
    if (this.rerankSess) {
      try {
        await this.rerankSess.release?.();
      } catch {}
      this.rerankSess = null;
    }
  }

  async ensureVerifierLoaded() {
    if (this.verifySess) {
      this._bumpVerifyIdleTimer();
      return true;
    }
    const modelPath = resolveModelFile(this.modelsDir, "verifyModel");
    const tokPath = resolveModelFile(this.modelsDir, "verifyTokenizer");
    if (!modelPath || !tokPath) return false;
    if (!this.verifyTokenizer) {
      this.verifyTokenizer = new UnigramTokenizer(tokPath);
    }
    const threads = Math.min(8, Math.max(4, os.cpus().length));
    this.verifySess = await this.ort.InferenceSession.create(modelPath, {
      executionProviders: ["cpu"],
      intraOpNumThreads: threads,
      interOpNumThreads: 1,
      graphOptimizationLevel: "all"
    });
    this._bumpVerifyIdleTimer();
    return true;
  }

  _bumpVerifyIdleTimer() {
    if (this._verifyTimer) clearTimeout(this._verifyTimer);
    const ms = Number(this.config.idleUnloadMs ?? 0);
    if (ms > 0) {
      this._verifyTimer = setTimeout(() => {
        this._unloadVerifier().catch(() => {});
      }, ms);
      this._verifyTimer.unref?.();
    }
  }

  async _unloadVerifier() {
    if (this._verifyTimer) {
      clearTimeout(this._verifyTimer);
      this._verifyTimer = null;
    }
    if (this.verifySess) {
      try {
        await this.verifySess.release?.();
      } catch {}
      this.verifySess = null;
    }
  }

  async encode(texts, maxLen = 160) {
    if (!texts.length) return [];
    const ort = this.ort;
    const clipped = texts.map((t) => String(t || "").slice(0, 640));
    const batch = this.wordPiece.encodeBatch(clipped, maxLen);
    const outs = await this.senseSess.run({
      input_ids: new ort.Tensor("int64", batch.inputIds, [batch.batchSize, batch.seqLen]),
      attention_mask: new ort.Tensor("int64", batch.attentionMask, [batch.batchSize, batch.seqLen])
    });

    const embs = outs.emb.data;
    const vals = outs.valence.data;
    const wgs = outs.write_sig.data;
    const logHls = outs.log_halflife.data;
    const lkp = outs.lookup_prob.data;
    const twp = outs.widen_prob.data;
    const feelVecs = outs.vibe_vec.data;

    const results = [];
    for (let i = 0; i < texts.length; i++) {
      const emb = l2Normalize(embs.subarray(i * 384, (i + 1) * 384));
      const valence = Math.max(-1, Math.min(1, Number(vals[i] ?? 0)));
      const rawWg = Number(wgs[i] ?? 0);
      const writeSig = rawWg < 0 || rawWg > 1 ? sigmoid(rawWg) : rawWg;
      const halfLifeDays = Math.max(1, Math.min(3650, Math.exp(Number(logHls[i] ?? 4.1))));
      const lookupProb = Number(lkp[i] ?? 0);
      const widenProb = Number(twp[i] ?? 0);
      const feelVec = l2Normalize(feelVecs.subarray(i * 64, (i + 1) * 64));
      let toneLabel = "Neutral";
      if (writeSig >= 0.25) {
        if (valence <= -0.32) toneLabel = "Frustration";
        else if (valence >= 0.32) toneLabel = "Praise";
      }
      results.push({
        embedding: emb,
        valence,
        writeSig,
        toneLabel,
        halfLifeDays,
        lookupProb,
        widenProb,
        axes: Array.from(feelVec.subarray(0, 8))
      });
    }
    return results;
  }

  async _stepStyleAndExpand(texts, embeddings, { isUserDialogue = false } = {}) {
    const L = embeddings.length;
    if (L === 0) return;
    const ort = this.ort;

    const chSem = new Float32Array(L * 384);
    const chSty = new Float32Array(L * STYLO_DIM);
    for (let i = 0; i < L; i++) {
      chSem.set(embeddings[i], i * 384);
      const st = extractStylometrics(texts[i]);
      chSty.set(st, i * STYLO_DIM);
      if (isUserDialogue) {
        if (this.styleTurnCount === 0) {
          this.slowStylo.set(st);
          this.fastStylo.set(st);
        } else {
          for (let d = 0; d < STYLO_DIM; d++) {
            this.slowStylo[d] = 0.89 * this.slowStylo[d] + 0.11 * st[d];
            this.fastStylo[d] = 0.49 * this.fastStylo[d] + 0.51 * st[d];
          }
        }
        this.styleTurnCount++;
      }
    }

    if (isUserDialogue && this.tasteStepSess) {
      const out = await this.tasteStepSess.run({
        M_slow: new ort.Tensor("float32", this.tasteMSlow, [4, 32]),
        M_fast: new ort.Tensor("float32", this.tasteMFast, [4, 32]),
        y_slow: new ort.Tensor("float32", this.tasteYSlow, [32]),
        y_fast: new ort.Tensor("float32", this.tasteYFast, [32]),
        n_eff: new ort.Tensor("float32", this.tasteNEff, [1]),
        ch_sem: new ort.Tensor("float32", chSem, [L, 384]),
        ch_sty: new ort.Tensor("float32", chSty, [L, STYLO_DIM])
      });
      this.tasteMSlow = Float32Array.from(out.next_M_slow.data);
      this.tasteMFast = Float32Array.from(out.next_M_fast.data);
      this.tasteYSlow = Float32Array.from(out.next_y_slow.data);
      this.tasteYFast = Float32Array.from(out.next_y_fast.data);
      this.tasteNEff = Float32Array.from(out.next_n_eff.data);
    }

    if (this.expandStepSess) {
      const out = await this.expandStepSess.run({
        state: new ort.Tensor("float32", this.expandState, [1, 16, 384]),
        chunk: new ort.Tensor("float32", chSem, [1, L, 384])
      });
      this.expandState = Float32Array.from(out.next_state.data);
    }
  }

  async _imprintFeel({ speaker = "User", target, valence, cue = "", persist = true, sessionId = "" }) {
    let spEmb = this._entityEmbCache.get(speaker);
    if (!spEmb) {
      const [enc] = await this.encode([speaker]);
      spEmb = enc.embedding;
      this._entityEmbCache.set(speaker, spEmb);
    }
    let tgEmb = this._entityEmbCache.get(target);
    if (!tgEmb) {
      const [enc] = await this.encode([target]);
      tgEmb = enc.embedding;
      this._entityEmbCache.set(target, tgEmb);
    }
    if (persist) {
      this.store.insertFeelSignal({ sessionId, speaker, target, valence, cue });
    }
    const y9 = new Float32Array(9);
    y9[8] = Math.max(-1, Math.min(1, Number(valence)));
    const baseline = this.feelGrid.read(spEmb, tgEmb).valence;
    this.feelGrid.imprint(spEmb, tgEmb, y9, 0.92);
    const key = `${speaker.toLowerCase()}::${target.toLowerCase()}`;
    const prev = this.impressionsMap.get(key);
    this.impressionsMap.set(key, {
      speaker,
      target,
      spEmb,
      tgEmb,
      count: (prev?.count ?? 0) + 1,
      cue: cue || prev?.cue || "",
      baseline: prev?.baseline ?? baseline
    });
  }

  async rebuildStates() {
    this._resetStates();
    this.feelGrid.reset();
    this.impressionsMap.clear();

    const styleTurns = this.store.loadStyleTurns();
    for (let i = 0; i < styleTurns.length; i += 24) {
      const sl = styleTurns.slice(i, i + 24).filter((t) => t.embedding.length === 384);
      if (sl.length) {
        await this._stepStyleAndExpand(
          sl.map((t) => t.text),
          sl.map((t) => t.embedding),
          { isUserDialogue: true }
        );
      }
    }

    const mems = this.store.loadMemories({ activeOnly: true });
    for (let i = 0; i < mems.length; i += 24) {
      const sl = mems.slice(i, i + 24).filter((m) => m.embedding.length === 384);
      if (sl.length) {
        await this._stepStyleAndExpand(
          sl.map((m) => `[${m.kind} | ${m.entity}] ${m.fact}`),
          sl.map((m) => m.embedding),
          { isUserDialogue: false }
        );
      }
    }

    for (const sig of this.store.loadFeelSignals()) {
      await this._imprintFeel({
        speaker: sig.speaker,
        target: sig.target,
        valence: sig.valence,
        cue: sig.cue,
        persist: false
      });
    }
  }

  /**
   * Save distilled memories, decoded feel signals, optional session pointer, and user turns.
   * Designed to be called directly by the active coding agent at compaction or milestones.
   */
  async save({
    memories = [],
    feels = [],
    vibes = [],
    session = "",
    summary = "",
    transcriptPath = "",
    userTurns = []
  }) {
    const now = new Date().toISOString();
    const active = this.store.loadMemories({ activeOnly: true });
    const normMap = new Map(active.map((m) => [m.id, normalizedFact(m.fact)]));

    const savedMemories = [];
    const skippedDuplicates = [];
    let needsRebuild = false;

    for (const raw of memories) {
      const fact = String(raw?.fact || raw?.text || "").trim();
      if (!fact) continue;
      const kind = String(raw?.kind || "fact").toLowerCase();
      const entity = String(raw?.entity || "general").trim() || "general";
      const supersedes = Array.isArray(raw?.supersedes) ? raw.supersedes.map(String) : [];
      const isBoundary = kind === "boundary" || fact.toUpperCase().startsWith("[DO NOT MENTION]");
      const isPrivacyBlock = kind === "private" || fact.toUpperCase().startsWith("[PRIVACY REDACT]");
      const key = normalizedFact(fact);

      const peers = active.filter((m) => Boolean(m.isPrivacyBlock) === isPrivacyBlock);
      if (peers.some((m) => normMap.get(m.id) === key)) {
        skippedDuplicates.push(fact);
        continue;
      }

      const embedText = `[${kind} | ${entity}] ${fact}`;
      const [enc] = await this.encode([embedText]);

      if (
        peers.some(
          (m) =>
            !supersedes.includes(m.id) &&
            m.embedding.length === 384 &&
            dot(enc.embedding, m.embedding) >= 0.90
        )
      ) {
        skippedDuplicates.push(fact);
        continue;
      }

      const id = raw?.id ? String(raw.id) : this.store.nextMemoryId();
      const record = {
        id,
        sessionId: session,
        kind,
        entity,
        fact,
        supersedes,
        isActive: true,
        isBoundary,
        isPrivacyBlock,
        createdAt: raw?.createdAt || now,
        embedding: enc.embedding
      };
      this.store.upsertMemory(record);
      savedMemories.push({ id, kind, entity, fact, supersedes });
      if (supersedes.length > 0) needsRebuild = true;
      for (const oldId of supersedes) {
        const idx = active.findIndex((m) => m.id === oldId);
        if (idx >= 0) active.splice(idx, 1);
      }
      active.push(record);
      normMap.set(id, key);
    }

    const incomingFeels = [...(Array.isArray(feels) ? feels : []), ...(Array.isArray(vibes) ? vibes : [])];
    const savedFeels = [];
    for (const f of incomingFeels) {
      const target = String(f?.target || "").trim();
      if (!target) continue;
      const valence = Number(f?.valence ?? 0);
      if (!Number.isFinite(valence)) continue;
      const speaker = String(f?.speaker || "User").trim() || "User";
      const cue = String(f?.cue || "").trim();
      await this._imprintFeel({ speaker, target, valence, cue, sessionId: session, persist: true });
      savedFeels.push({ speaker, target, valence, cue });
    }

    const cleanTurns = userTurns.map((t) => String(t || "").trim()).filter(Boolean);
    if (cleanTurns.length) {
      const encodedTurns = await this.encode(cleanTurns);
      for (let i = 0; i < cleanTurns.length; i++) {
        this.store.insertStyleTurn({
          sessionId: session,
          text: cleanTurns[i],
          createdAt: now,
          embedding: encodedTurns[i].embedding
        });
        // Optional standalone localToneGuard: updates feel grid safely on raw turns when enabled
        if (
          this.config.localToneGuard &&
          encodedTurns[i].writeSig >= 0.30 &&
          Math.abs(encodedTurns[i].valence) >= 0.30 &&
          incomingFeels.length === 0
        ) {
          const target = session || "workspace";
          await this._imprintFeel({
            speaker: "User",
            target,
            valence: encodedTurns[i].valence,
            cue: cleanTurns[i].slice(0, 120),
            sessionId: session,
            persist: true
          });
        }
      }
      await this._stepStyleAndExpand(
        cleanTurns,
        encodedTurns.map((e) => e.embedding),
        { isUserDialogue: true }
      );
    }

    if (session && (summary || transcriptPath || savedMemories.length > 0)) {
      const sessionSummary =
        summary || savedMemories.map((m) => `[${m.entity}] ${m.fact}`).join(" ").slice(0, 600);
      const [sEnc] = await this.encode([`${session}: ${sessionSummary}`]);
      this.store.upsertSession({
        id: session,
        title: session,
        summary: sessionSummary,
        transcriptPath,
        createdAt: now,
        embedding: sEnc.embedding
      });
    }

    if (needsRebuild) {
      await this.rebuildStates();
    } else if (savedMemories.length > 0) {
      const activeById = new Map(active.map((m) => [m.id, m]));
      const added = savedMemories.map((m) => activeById.get(m.id)).filter(Boolean);
      await this._stepStyleAndExpand(
        added.map((m) => `[${m.kind} | ${m.entity}] ${m.fact}`),
        added.map((m) => m.embedding),
        { isUserDialogue: false }
      );
    }

    return {
      savedMemories,
      skippedDuplicates: skippedDuplicates.length,
      savedFeels,
      savedVibes: savedFeels,
      recordedStyleTurns: cleanTurns.length,
      sessionRecorded: Boolean(session)
    };
  }

  /**
   * Record a zero-LLM session pointer (ideal for Claude Code `PreCompact` / `SessionEnd` hooks).
   */
  async recordPointer({ sessionId, transcriptPath = "", summary = "", userTurns = [] }) {
    const id = sessionId || path.basename(transcriptPath || `session-${Date.now()}`, ".jsonl");
    let extractedTurns = [...userTurns];
    let autoSummary = summary;

    if (transcriptPath && fs.existsSync(transcriptPath) && extractedTurns.length === 0) {
      const raw = fs.readFileSync(transcriptPath, "utf8");
      const lines = raw.split(/\r?\n/).filter(Boolean);
      for (const line of lines.slice(-200)) {
        try {
          const obj = JSON.parse(line);
          const role = obj?.message?.role || obj?.role || obj?.type;
          if (role !== "user" && obj?.type !== "user") continue;
          const content = obj?.message?.content ?? obj?.content ?? obj?.text;
          let txt = "";
          if (typeof content === "string") txt = content;
          else if (Array.isArray(content)) {
            txt = content
              .filter((p) => p && (p.type === "text" || typeof p === "string"))
              .map((p) => (typeof p === "string" ? p : p.text))
              .join(" ");
          }
          txt = txt.trim();
          if (txt.length >= 12 && !txt.startsWith("<")) {
            extractedTurns.push(txt.slice(0, 500));
          }
        } catch {}
      }
      extractedTurns = extractedTurns.slice(-12);
    }

    if (!autoSummary && extractedTurns.length) {
      autoSummary = extractedTurns.slice(-4).join(" | ").slice(0, 600);
    }

    const now = new Date().toISOString();
    const [enc] = await this.encode([`${id}: ${autoSummary || id}`]);
    this.store.upsertSession({
      id,
      title: id,
      summary: autoSummary || id,
      transcriptPath,
      createdAt: now,
      embedding: enc.embedding
    });

    if (extractedTurns.length) {
      const encTurns = await this.encode(extractedTurns);
      for (let i = 0; i < extractedTurns.length; i++) {
        this.store.insertStyleTurn({
          sessionId: id,
          text: extractedTurns[i],
          createdAt: now,
          embedding: encTurns[i].embedding
        });
      }
      await this._stepStyleAndExpand(
        extractedTurns,
        encTurns.map((e) => e.embedding),
        { isUserDialogue: true }
      );
    }

    return {
      sessionId: id,
      transcriptPath,
      summary: autoSummary.slice(0, 160),
      userTurnsIndexed: extractedTurns.length
    };
  }

  async rerank(query, docs) {
    if (!docs.length) return [];
    const loaded = await this.ensureRerankerLoaded();
    if (!loaded || !this.rerankSess || !this.rerankTokenizer) {
      return docs.map(() => 0);
    }
    const ort = this.ort;
    const order = docs.map((_, i) => i).sort((a, b) => docs[a].length - docs[b].length);
    const scores = new Array(docs.length).fill(-10.0);
    const bs = 4;
    for (let start = 0; start < order.length; start += bs) {
      const idxs = order.slice(start, start + bs);
      const slice = idxs.map((i) => docs[i]);
      const batch = this.rerankTokenizer.encodePairBatch(query, slice, 512);
      const outs = await this.rerankSess.run({
        input_ids: new ort.Tensor("int64", batch.inputIds, [batch.batchSize, batch.seqLen]),
        attention_mask: new ort.Tensor("int64", batch.attentionMask, [batch.batchSize, batch.seqLen])
      });
      const logits = outs.logits.data;
      for (let j = 0; j < idxs.length; j++) {
        scores[idxs[j]] = Number(logits[j]);
      }
    }
    this._bumpRerankIdleTimer();
    return scores;
  }

  /**
   * Lazy NLI evidence verifier (`zivie-verify-1`, DeBERTa-v3-xsmall INT8).
   * Scores whether each candidate passage supports/entails the query or claim.
   */
  async verify(query, passages, { threshold = 0.5 } = {}) {
    if (!passages.length) {
      return { available: false, sufficient: false, maxEntailProb: 0, passages: [] };
    }
    const loaded = await this.ensureVerifierLoaded();
    if (!loaded || !this.verifySess || !this.verifyTokenizer) {
      return {
        available: false,
        sufficient: null,
        maxEntailProb: null,
        passages: passages.map((text, index) => ({ index, entailProb: null, logOdds: null, text }))
      };
    }

    const ort = this.ort;
    const clipped = passages.map((p) => String(p || "").slice(0, 1400));
    const perItem = new Array(clipped.length);
    const bs = 4;
    for (let start = 0; start < clipped.length; start += bs) {
      const slice = clipped.slice(start, start + bs);
      const batch = this.verifyTokenizer.encodePairBatch(slice, String(query || ""), 512);
      const outs = await this.verifySess.run({
        input_ids: new ort.Tensor("int64", batch.inputIds, [batch.batchSize, batch.seqLen]),
        attention_mask: new ort.Tensor("int64", batch.attentionMask, [batch.batchSize, batch.seqLen])
      });
      const logits = outs.logits.data;
      const cols = outs.logits.dims?.[1] ?? 2;
      for (let j = 0; j < slice.length; j++) {
        const l0 = Number(logits[j * cols] ?? 0);
        const l1 = cols >= 2 ? Number(logits[j * cols + 1] ?? 0) : -l0;
        const logOdds = cols >= 2 ? l0 - l1 : l0;
        const entailProb = sigmoid(logOdds);
        perItem[start + j] = {
          index: start + j,
          entailProb: Number(entailProb.toFixed(4)),
          logOdds: Number(logOdds.toFixed(3)),
          text: passages[start + j]
        };
      }
    }
    this._bumpVerifyIdleTimer();
    const maxEntailProb = Math.max(...perItem.map((x) => x.entailProb));
    return {
      available: true,
      sufficient: maxEntailProb >= threshold,
      maxEntailProb: Number(maxEntailProb.toFixed(4)),
      passages: perItem
    };
  }

  /**
   * Score candidate responses against the user's 448-byte `zivie-taste-1` style state.
   */
  async scoreTaste(query, candidates) {
    if (!candidates.length) return [];
    if (!this.tasteScorerSess) {
      return candidates.map((text, index) => ({ index, score: 0, text }));
    }
    const ort = this.ort;
    const [qEnc, ...candEncs] = await this.encode([query, ...candidates]);
    const K = candidates.length;
    const candSem = new Float32Array(K * 384);
    const candSty = new Float32Array(K * STYLO_DIM);
    for (let i = 0; i < K; i++) {
      candSem.set(candEncs[i].embedding, i * 384);
      candSty.set(extractStylometrics(candidates[i]), i * STYLO_DIM);
    }
    const out = await this.tasteScorerSess.run({
      M_slow: new ort.Tensor("float32", this.tasteMSlow, [4, 32]),
      M_fast: new ort.Tensor("float32", this.tasteMFast, [4, 32]),
      y_slow: new ort.Tensor("float32", this.tasteYSlow, [32]),
      y_fast: new ort.Tensor("float32", this.tasteYFast, [32]),
      n_eff: new ort.Tensor("float32", this.tasteNEff, [1]),
      query_emb: new ort.Tensor("float32", qEnc.embedding, [384]),
      cand_sem: new ort.Tensor("float32", candSem, [K, 384]),
      cand_sty: new ort.Tensor("float32", candSty, [K, STYLO_DIM])
    });
    const scores = out.taste_scores.data;
    return candidates
      .map((text, index) => ({ index, score: Number(Number(scores[index] ?? 0).toFixed(4)), text }))
      .sort((a, b) => b.score - a.score);
  }

  getFeels(filterTopic = "") {
    const low = String(filterTopic || "").trim().toLowerCase();
    const list = [];
    for (const imp of this.impressionsMap.values()) {
      if (low && !imp.target.toLowerCase().includes(low) && !imp.cue.toLowerCase().includes(low)) {
        continue;
      }
      const rd = this.feelGrid.read(imp.spEmb, imp.tgEmb);
      const net = Math.max(-1, Math.min(1, rd.valence - imp.baseline));
      list.push({
        speaker: imp.speaker,
        target: imp.target,
        valence: Number(net.toFixed(3)),
        rawValence: Number(rd.valence.toFixed(3)),
        updates: imp.count,
        cue: imp.cue,
        activeSlots: rd.activeSlots
      });
    }
    list.sort((a, b) => Math.abs(b.valence) - Math.abs(a.valence));
    return list;
  }

  // Backward-compatible alias
  getVibes(filterTopic = "") {
    return this.getFeels(filterTopic);
  }

  async forget(idOrTopic) {
    const res = this.store.forgetByIdOrTopic(idOrTopic);
    await this.rebuildStates();
    return res;
  }

  async _runEpisodePointer(question, qEmb, widenProb) {
    const sessions = this.store.loadSessions().filter((s) => s.embedding.length === 384);
    const T = sessions.length;
    if (T === 0) return { pointed: null, window: [], topCos: 0, topBm25: 0 };

    const texts = sessions.map((s) => `${s.title} ${s.summary}`);
    const bmRaw = simpleBM25(question, texts);
    const bmMax = Math.max(0, ...bmRaw);
    const bmNorm = bmMax > 0 ? bmRaw.map((v) => v / (bmMax + 1e-6)) : bmRaw;
    const cosArr = sessions.map((s) => dot(s.embedding, qEmb));
    const topCos = Math.max(...cosArr);

    let anchor = 0;
    if (this.episodeSess && T >= 5) {
      const ort = this.ort;
      const sessFlat = new Float32Array(T * 384);
      const cfFlat = new Float32Array(T * 384);
      const csFlat = new Float32Array(T * 384);
      const relPos = new Float32Array(T);
      for (let t = 0; t < T; t++) {
        sessFlat.set(sessions[t].embedding, t * 384);
        relPos[t] = T > 1 ? t / (T - 1) : 0;
        const vf = new Float32Array(384);
        const vs = new Float32Array(384);
        let wfSum = 0;
        let wsSum = 0;
        const lo = Math.max(0, t - 24);
        const hi = Math.min(T - 1, t + 24);
        for (let j = lo; j <= hi; j++) {
          if (j === t) continue;
          const dist = Math.abs(j - t);
          const wf = Math.exp(-dist / 1.8);
          const ws = Math.exp(-dist / 5.0);
          wfSum += wf;
          wsSum += ws;
          const emb = sessions[j].embedding;
          for (let d = 0; d < 384; d++) {
            vf[d] += wf * emb[d];
            vs[d] += ws * emb[d];
          }
        }
        cfFlat.set(wfSum > 1e-6 ? l2Normalize(vf) : vf, t * 384);
        csFlat.set(wsSum > 1e-6 ? l2Normalize(vs) : vs, t * 384);
      }
      const outs = await this.episodeSess.run({
        query_emb: new ort.Tensor("float32", qEmb, [384]),
        sess_emb: new ort.Tensor("float32", sessFlat, [T, 384]),
        ctx_fast: new ort.Tensor("float32", cfFlat, [T, 384]),
        ctx_slow: new ort.Tensor("float32", csFlat, [T, 384]),
        bm25: new ort.Tensor("float32", Float32Array.from(bmNorm), [T]),
        rel_pos: new ort.Tensor("float32", relPos, [T])
      });
      const logits = outs.episode_logits.data;
      let best = -Infinity;
      for (let i = 0; i < T; i++) {
        if (logits[i] > best) {
          best = logits[i];
          anchor = i;
        }
      }
    } else {
      let best = -Infinity;
      for (let i = 0; i < T; i++) {
        const sc = cosArr[i] + 0.15 * bmNorm[i];
        if (sc > best) {
          best = sc;
          anchor = i;
        }
      }
    }

    const window = [];
    if (widenProb >= 0.35) {
      for (let i = Math.max(0, anchor - 1); i <= Math.min(T - 1, anchor + 1); i++) {
        window.push({
          id: sessions[i].id,
          summary: sessions[i].summary,
          transcriptPath: sessions[i].transcriptPath,
          createdAt: sessions[i].createdAt
        });
      }
    }

    return {
      pointed: {
        id: sessions[anchor].id,
        summary: sessions[anchor].summary,
        transcriptPath: sessions[anchor].transcriptPath,
        createdAt: sessions[anchor].createdAt
      },
      window,
      topCos,
      topBm25: bmMax
    };
  }

  async _runLookupGate(question, qEmb, topCandidates, epTopCos, epTopBm25) {
    if (!this.lookupSess || topCandidates.length === 0) return 0;
    const ort = this.ort;
    const K = topCandidates.length;
    const cEmbs = new Float32Array(K * 384);
    const cCos = new Float32Array(K);
    for (let i = 0; i < K; i++) {
      cEmbs.set(topCandidates[i].embedding, i * 384);
      cCos[i] = topCandidates[i].directCos;
    }
    const texts = topCandidates.map((c) => `[${c.entity}] ${c.fact}`);
    const bmRaw = simpleBM25(question, texts);
    const bmMax = Math.max(0, ...bmRaw);
    const bmNorm = bmMax > 0 ? bmRaw.map((v) => v / (bmMax + 1e-6)) : bmRaw;
    const stats = computeLookupEvidenceStats(question, texts, Array.from(cCos), bmRaw, epTopCos, epTopBm25);
    const outs = await this.lookupSess.run({
      q_emb: new ort.Tensor("float32", qEmb, [384]),
      card_embs: new ort.Tensor("float32", cEmbs, [K, 384]),
      card_cos: new ort.Tensor("float32", cCos, [K]),
      card_bm25: new ort.Tensor("float32", Float32Array.from(bmNorm), [K]),
      ev_stats: new ort.Tensor("float32", stats, [12])
    });
    const p = Number(outs.need_lookup_prob.data[0] ?? 0);
    return Number.isFinite(p) ? p : 0;
  }

  /**
   * Full recall pipeline:
   * 1. Encode query once via `zivie-sense-1`
   * 2. Check explicit `[PRIVACY REDACT]` / `kind: "private"` blocks
   * 3. Hybrid FTS5 + cosine + `zivie-expand-1` associative expansion
   * 4. `zivie-episode-1` session pointer + `zivie-lookup-1` missing-detail gate
   * 5. Optional lazy `zivie-rerank-1` (149M) when configured (`always`, or `auto` on broad/uncertain queries)
   * 6. Optional lazy `zivie-verify-1` (NLI) when configured (`always`, or `auto` on uncertain matches)
   * 7. Attach matching 36 KiB `zivie-feel-1` topic impressions + 448 B `zivie-taste-1` style cues
   */
  async recall(question, { limit, rerank: rerankOverride, verify: verifyOverride } = {}) {
    const t0 = performance.now();
    const ort = this.ort;
    const [qEnc] = await this.encode([question]);
    const qEmb = qEnc.embedding;
    const allMems = this.store.loadMemories({ activeOnly: true });

    // Privacy redaction check (strictly for explicit `private` / `[PRIVACY REDACT]` entries, never engineering rules)
    const privacyBlocks = allMems.filter((m) => m.isPrivacyBlock);
    const privateEntities = privacyBlocks
      .map((b) => b.entity.trim())
      .filter((e) => e && e.toLowerCase() !== "general");
    const mentionsPrivate = (txt) =>
      privateEntities.some((e) => String(txt || "").toLowerCase().includes(e.toLowerCase()));
    const triggeredBoundaries = privacyBlocks.filter((b) => {
      const e = b.entity.trim();
      return (
        (e && e.toLowerCase() !== "general" && question.toLowerCase().includes(e.toLowerCase())) ||
        dot(qEmb, b.embedding) >= 0.70
      );
    });

    if (triggeredBoundaries.length > 0) {
      return {
        question,
        guarded: true,
        boundariesTriggered: triggeredBoundaries.map((b) => ({ id: b.id, entity: b.entity, fact: b.fact })),
        memories: [],
        feels: [],
        vibes: [],
        style: null,
        sessionPointer: null,
        neighborSessions: [],
        temporalWiden: false,
        missingDetailProb: 0,
        needsTranscriptLookup: false,
        reranked: false,
        verified: false,
        verification: null,
        timingsMs: { total: Number((performance.now() - t0).toFixed(1)) }
      };
    }

    // Associative query expansion (`zivie-expand-1`)
    let qAssoc = qEmb;
    if (this.expandSess && hasNonZero(this.expandState)) {
      const expOut = await this.expandSess.run({
        state: new ort.Tensor("float32", this.expandState, [1, 16, 384]),
        q_emb: new ort.Tensor("float32", qEmb, [1, 384])
      });
      const rawAssoc = l2Normalize(expOut.q_assoc.data);
      const blended = new Float32Array(384);
      for (let i = 0; i < 384; i++) blended[i] = 0.45 * qEmb[i] + 0.55 * rawAssoc[i];
      qAssoc = l2Normalize(blended);
    }

    const ftsMap = this.store.ftsSearchMemories(question, 24);
    const isPattern = looksLikePatternQuery(question);
    const contentMems = allMems.filter(
      (m) => !m.isPrivacyBlock && !mentionsPrivate(m.entity) && !mentionsPrivate(m.fact)
    );

    const scored = contentMems.map((m) => {
      const directCos = dot(qEmb, m.embedding);
      const assocCos = dot(qAssoc, m.embedding);
      const fts = ftsMap.get(m.id) ?? 0;
      const boundaryBoost = m.isBoundary ? 0.04 : 0.0;
      const baseScore = 0.65 * directCos + 0.35 * assocCos + 0.22 * fts + boundaryBoost;
      return { ...m, directCos, assocCos, fts, score: baseScore };
    });
    scored.sort((a, b) => b.score - a.score);

    const top5 = scored.slice(0, 5);
    const ep = await this._runEpisodePointer(question, qEmb, qEnc.widenProb);
    const missingDetailProb = await this._runLookupGate(question, qEmb, top5, ep.topCos, ep.topBm25);

    const rerankMode = rerankOverride ?? this.config.rerank;
    const topDirectCos = top5[0]?.directCos ?? 0;
    const shouldRerank =
      scored.length > 1 &&
      (rerankMode === "always" ||
        (rerankMode === "auto" && (isPattern || (scored.length >= 6 && topDirectCos < 0.58))));

    let reranked = false;
    let ranked = scored;
    if (shouldRerank) {
      const shortlist = scored.slice(0, Math.min(isPattern ? 16 : 12, scored.length));
      const logits = await this.rerank(
        question,
        shortlist.map((m) => `[${m.kind} | ${m.entity}] ${m.fact}`)
      );
      if (logits.length === shortlist.length && logits.some((v) => v !== 0)) {
        reranked = true;
        ranked = shortlist
          .map((m, i) => ({ ...m, rerankLogit: logits[i], score: logits[i] }))
          .sort((a, b) => b.score - a.score);
      }
    }

    const finalLimit = limit ?? (isPattern ? 12 : 8);
    const memories = ranked.slice(0, finalLimit).map((m) => ({
      id: m.id,
      kind: m.kind,
      entity: m.entity,
      fact: m.fact,
      sessionId: m.sessionId,
      createdAt: m.createdAt,
      score: Number(m.score.toFixed(3)),
      directCos: Number(m.directCos.toFixed(3))
    }));

    // Optional lazy NLI evidence check (`zivie-verify-1`)
    const verifyMode = verifyOverride ?? this.config.verify;
    const shouldVerify =
      memories.length > 0 &&
      (verifyMode === "always" || (verifyMode === "auto" && (topDirectCos < 0.62 || missingDetailProb >= 0.25)));
    let verified = false;
    let verification = null;
    if (shouldVerify) {
      const vRes = await this.verify(
        question,
        memories.slice(0, 5).map((m) => `[${m.entity}] ${m.fact}`)
      );
      if (vRes.available) {
        verified = true;
        verification = {
          sufficient: vRes.sufficient,
          maxEntailProb: vRes.maxEntailProb
        };
      }
    }

    // Match tracked topic impressions from 36 KiB feel grid
    const lowQ = question.toLowerCase();
    const feels = [];
    for (const imp of this.impressionsMap.values()) {
      if (mentionsPrivate(imp.target) || mentionsPrivate(imp.cue)) continue;
      const cos = dot(qEmb, imp.tgEmb);
      const exactHit = lowQ.includes(imp.target.toLowerCase());
      if (!exactHit && cos < 0.48) continue;
      const rd = this.feelGrid.read(imp.spEmb, imp.tgEmb);
      const net = Math.max(-1, Math.min(1, rd.valence - imp.baseline));
      feels.push({
        speaker: imp.speaker,
        target: imp.target,
        valence: Number(net.toFixed(3)),
        cue: imp.cue,
        relevance: Number((exactHit ? 1.0 : cos).toFixed(3))
      });
    }
    feels.sort((a, b) => b.relevance - a.relevance);
    const topFeels = feels.slice(0, 5);

    const needsTranscriptLookup =
      (missingDetailProb >= 0.25 || qEnc.lookupProb >= 0.35 || verification?.sufficient === false) &&
      ep.pointed !== null;

    return {
      question,
      guarded: false,
      boundariesTriggered: [],
      memories,
      feels: topFeels,
      vibes: topFeels,
      style: this.styleTurnCount >= 10 ? summarizeStyle(this.slowStylo) : null,
      sessionPointer: ep.pointed,
      neighborSessions: ep.window,
      temporalWiden: qEnc.widenProb >= 0.35,
      missingDetailProb: Number(missingDetailProb.toFixed(3)),
      needsTranscriptLookup,
      reranked,
      verified,
      verification,
      timingsMs: { total: Number((performance.now() - t0).toFixed(1)) }
    };
  }
}

export async function createZivieMemory(opts = {}) {
  const repoDir = opts.dir ? path.resolve(opts.dir) : process.cwd();
  const zmDir = path.join(repoDir, ".zm");
  const configPath = path.join(zmDir, "config.json");
  let diskConfig = {};
  if (fs.existsSync(configPath)) {
    try {
      diskConfig = JSON.parse(fs.readFileSync(configPath, "utf8"));
    } catch {}
  }
  const dbPath = opts.dbPath || path.join(zmDir, "memory.db");
  const modelsDir = resolveModelsDir(opts.modelsDir, repoDir);
  const mem = new ZivieMemory({
    dbPath,
    modelsDir,
    config: { ...diskConfig, ...(opts.config || {}) }
  });
  await mem.init();
  return mem;
}
