import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { createRequire } from "node:module";
import {
  MemoryStore,
  PRIVACY_MARKER,
  validateStore,
  normalizeScope,
  isPrivacyMemory,
  isBoundaryMemory,
  containsPrivacyMarker,
  normalizeIsActive,
  cloneJsonMeta,
  parseMeta,
  normalizeScopeFilter,
  normalizeKindsFilter,
  parseTimestampMs,
  normalizeTimestampIso,
  parseSinceMs
} from "./store.js";
import { WordPieceTokenizer, ByteLevelBPETokenizer, UnigramTokenizer } from "./tokenizers.js";
import { extractStylometrics, summarizeStyle, STYLO_DIM } from "./stylometrics.js";
import { FeelGrid } from "./feel-grid.js";
import { normalizeModelsDirs, resolveModelFile, resolveModelPair, resolveModelsDir, sha256File } from "./models.js";

const _ortCache = new Map();
const MAX_FEEL_HISTORY = 32;
const MAX_ID_COLLISION_RETRIES = 5;

function realExecDir() {
  try {
    return path.dirname(fs.realpathSync(process.execPath));
  } catch {
    return path.dirname(process.execPath);
  }
}

function canonicalPath(p) {
  const resolved = path.resolve(String(p));
  try {
    return fs.realpathSync(resolved);
  } catch {
    return resolved;
  }
}

function loadOrt({ ort, ortPath } = {}) {
  if (ort) {
    if (typeof ort !== "object" || !ort.InferenceSession) {
      throw new TypeError("Custom 'ort' option must be an onnxruntime-node compatible module with InferenceSession.");
    }
    // Preserve host-provided runtime configuration without mutating ort.env.
    return ort;
  }

  if (ortPath) {
    const resolved = path.resolve(String(ortPath));
    if (!fs.existsSync(resolved)) {
      throw new Error(`Configured ortPath does not exist: ${resolved}`);
    }
    const cacheKey = canonicalPath(resolved);
    if (_ortCache.has(cacheKey)) return _ortCache.get(cacheKey);
    const mod = createRequire(cacheKey)(cacheKey);
    if (!mod?.InferenceSession) {
      throw new Error(`Module loaded from ortPath (${resolved}) does not export InferenceSession.`);
    }
    if (mod.env) mod.env.logLevel = "error";
    _ortCache.set(cacheKey, mod);
    return mod;
  }

  if (_ortCache.has("__default__")) return _ortCache.get("__default__");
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
        if (mod.env) mod.env.logLevel = "error";
        _ortCache.set("__default__", mod);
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

async function safeReleaseSession(sess) {
  if (!sess) return;
  try {
    await sess.release?.();
  } catch {
    // Ignore native release errors during teardown.
  }
}

function roundMs(ms) {
  return Number(Math.max(0, ms).toFixed(1));
}

function normalizeEmbedding(emb) {
  if (emb instanceof Float32Array) return emb;
  if (Array.isArray(emb)) return Float32Array.from(emb);
  if (emb instanceof Uint8Array || emb instanceof DataView) {
    if (emb.byteLength < 4) return new Float32Array(0);
    const aligned = emb.byteLength - (emb.byteLength % 4);
    return new Float32Array(emb.buffer.slice(emb.byteOffset, emb.byteOffset + aligned));
  }
  if (ArrayBuffer.isView(emb) && typeof emb.length === "number") {
    return Float32Array.from(emb);
  }
  return new Float32Array(0);
}

function isObjectRecord(x) {
  return Boolean(x) && typeof x === "object";
}

function coerceRecordTimestamp(val) {
  if (val === undefined || val === null || val === "") return "";
  if (val instanceof Date || typeof val === "number") {
    const ms = parseTimestampMs(val);
    return Number.isFinite(ms) ? new Date(ms).toISOString() : "";
  }
  return String(val);
}

function normalizeMemoryRecord(m) {
  const fact = String(m?.fact || "");
  const kind = String(m?.kind || "fact");
  return {
    id: String(m?.id || ""),
    sessionId: String(m?.sessionId || ""),
    kind,
    entity: String(m?.entity || "general"),
    fact,
    scope: normalizeScope(m?.scope),
    meta: parseMeta(m?.meta),
    supersedes: Array.isArray(m?.supersedes) ? m.supersedes.map(String) : [],
    isActive: normalizeIsActive(m?.isActive),
    isBoundary: Boolean(m?.isBoundary) || isBoundaryMemory(kind, fact),
    isPrivacyBlock: Boolean(m?.isPrivacyBlock) || isPrivacyMemory(kind, fact),
    createdAt: coerceRecordTimestamp(m?.createdAt),
    embedding: normalizeEmbedding(m?.embedding)
  };
}

function normalizeSessionRecord(s) {
  return {
    id: String(s?.id || ""),
    title: String(s?.title || s?.id || ""),
    summary: String(s?.summary || ""),
    transcriptPath: String(s?.transcriptPath || ""),
    scope: normalizeScope(s?.scope),
    meta: parseMeta(s?.meta),
    createdAt: coerceRecordTimestamp(s?.createdAt),
    embedding: normalizeEmbedding(s?.embedding)
  };
}

function normalizeFeelSignalRecord(sig) {
  return {
    id: sig?.id,
    sessionId: String(sig?.sessionId || ""),
    speaker: String(sig?.speaker || "User").trim() || "User",
    target: String(sig?.target || "").trim(),
    valence: Number(sig?.valence ?? 0),
    cue: String(sig?.cue || ""),
    scope: normalizeScope(sig?.scope),
    meta: parseMeta(sig?.meta),
    createdAt: coerceRecordTimestamp(sig?.createdAt)
  };
}

function normalizeStyleTurnRecord(t) {
  return {
    id: t?.id,
    sessionId: String(t?.sessionId || ""),
    scope: normalizeScope(t?.scope),
    text: String(t?.text || ""),
    createdAt: coerceRecordTimestamp(t?.createdAt),
    embedding: normalizeEmbedding(t?.embedding)
  };
}

function normalizeFtsMap(raw) {
  const out = new Map();
  if (raw instanceof Map) {
    for (const [k, v] of raw.entries()) {
      const n = Number(v);
      if (Number.isFinite(n)) out.set(String(k), n);
    }
  } else if (Array.isArray(raw)) {
    for (const pair of raw) {
      if (Array.isArray(pair) && pair.length >= 2) {
        const n = Number(pair[1]);
        if (Number.isFinite(n)) out.set(String(pair[0]), n);
      }
    }
  } else if (raw && typeof raw === "object") {
    for (const [k, v] of Object.entries(raw)) {
      const n = Number(v);
      if (Number.isFinite(n)) out.set(k, n);
    }
  }
  return out;
}

function matchesSinceMs(createdAt, sinceMs) {
  if (sinceMs === null) return true;
  const ts = parseTimestampMs(createdAt);
  return Number.isFinite(ts) && ts >= sinceMs;
}

function impressionKey(scope, speaker, target) {
  return JSON.stringify([normalizeScope(scope), speaker.toLowerCase(), target.toLowerCase()]);
}

function feelPairKey(speaker, target) {
  return JSON.stringify([speaker.toLowerCase(), target.toLowerCase()]);
}

const DEFAULT_CONFIG = {
  localToneGuard: false, // off by default when a frontier agent compacts; true for standalone/small models
  rerank: "auto", // "off" | "auto" | "always"
  verify: "off", // "off" | "auto" | "always" (lazy DeBERTa-v3-xsmall NLI verifier)
  loading: "lazy", // "lazy" (~39 MiB core idle) | "eager" (preload specialists at boot)
  idleUnloadMs: 120_000 // auto-evict lazy specialists after 2 min idle (0 = keep loaded)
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

function stripPrivacyPrefix(text) {
  return String(text || "")
    .trim()
    .replace(/\[privacy redact\]\s*/gi, "");
}

function escapeRegExp(str) {
  return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function entityMatchesText(entity, text) {
  const e = String(entity || "")
    .trim()
    .toLowerCase();
  if (!e || e === "general") return false;
  const low = String(text || "").toLowerCase();
  if (!low) return false;
  // Short alphanumeric entities (<= 4 chars like "hr" or "ci") use word boundaries
  // so they never over-block ordinary words like "thread" or "decision".
  if (e.length <= 4 && /^[a-z0-9_]+$/.test(e)) {
    const re = new RegExp(`(?<![a-z0-9_])${escapeRegExp(e)}(?![a-z0-9_])`);
    return re.test(low);
  }
  return low.includes(e);
}

function buildPrivacyIndexByScope(blocks) {
  const byScope = new Map();
  for (const b of blocks) {
    if (!b?.isPrivacyBlock) continue;
    const sc = normalizeScope(b.scope);
    let bucket = byScope.get(sc);
    if (!bucket) {
      bucket = { entities: new Set(), factNorms: new Set() };
      byScope.set(sc, bucket);
    }
    const e = String(b.entity || "")
      .trim()
      .toLowerCase();
    if (e && e !== "general") bucket.entities.add(e);
    const stripped = normalizedFact(stripPrivacyPrefix(b.fact));
    if (stripped.length >= 6) bucket.factNorms.add(stripped);
  }
  return byScope;
}

function getPrivacySetsForScope(byScope, scope) {
  const entities = new Set();
  const factNorms = new Set();
  const addBucket = (bucket) => {
    if (!bucket) return;
    for (const e of bucket.entities) entities.add(e);
    for (const f of bucket.factNorms) factNorms.add(f);
  };
  if (scope === undefined || scope === null) {
    for (const bucket of byScope.values()) addBucket(bucket);
    return { entities, factNorms };
  }
  // Global privacy blocks ("") apply to every scope; scoped blocks apply to matching scope.
  addBucket(byScope.get(""));
  const norm = normalizeScope(scope);
  if (norm !== "") addBucket(byScope.get(norm));
  return { entities, factNorms };
}

function textMatchesPrivacy(text, policy) {
  if (containsPrivacyMarker(text)) return true;
  if (!policy) return false;
  const { entities, factNorms } = policy;
  if (entities && entities.size > 0) {
    for (const e of entities) {
      if (entityMatchesText(e, text)) return true;
    }
  }
  if (factNorms && factNorms.size > 0) {
    const nf = normalizedFact(stripPrivacyPrefix(text));
    if (nf) {
      if (factNorms.has(nf)) return true;
      for (const norm of factNorms) {
        if (norm.length >= 10 && nf.includes(norm)) return true;
      }
    }
  }
  return false;
}

function metaMatchesPrivacy(meta, policy) {
  if (!meta || typeof meta !== "object") return false;
  const stack = [meta];
  while (stack.length > 0) {
    const cur = stack.pop();
    if (typeof cur === "string") {
      if (textMatchesPrivacy(cur, policy)) return true;
    } else if (Array.isArray(cur)) {
      for (const item of cur) stack.push(item);
    } else if (cur && typeof cur === "object") {
      for (const [k, v] of Object.entries(cur)) {
        if (textMatchesPrivacy(k, policy)) return true;
        stack.push(v);
      }
    }
  }
  return false;
}

function memoryMatchesPrivacy(mem, policy) {
  if (mem.isPrivacyBlock) return true;
  if (
    textMatchesPrivacy(mem.id, policy) ||
    textMatchesPrivacy(mem.entity, policy) ||
    textMatchesPrivacy(mem.fact, policy) ||
    textMatchesPrivacy(mem.sessionId, policy) ||
    metaMatchesPrivacy(mem.meta, policy)
  ) {
    return true;
  }
  return false;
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
    "what",
    "which",
    "when",
    "where",
    "why",
    "how",
    "did",
    "does",
    "that",
    "this",
    "with",
    "from",
    "into",
    "have",
    "were",
    "been",
    "about",
    "would",
    "should",
    "could",
    "there",
    "their",
    "then",
    "than",
    "also",
    "just",
    "like",
    "your",
    "they",
    "them",
    "some",
    "more",
    "most",
    "very",
    "much",
    "still",
    "really"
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
    "exact",
    "which file",
    "what file",
    "which function",
    "what function",
    "which line",
    "formula",
    "condition",
    "allowlist",
    "host",
    "url",
    "port",
    "flag",
    "command",
    "error",
    "pid",
    "budget",
    "exit code",
    "why did we leave"
  ];
  const qCue = cues.some((c) => lowQ.includes(c)) ? 1.0 : 0.0;
  const hasTechQ = techTokens.length > 0 ? 1.0 : 0.0;
  return Float32Array.from([
    qCov,
    rareCov,
    detailHits,
    epTopCos,
    epCosGap,
    epBmGap,
    qCue,
    hasTechQ,
    cTop,
    cTop - c2nd,
    cMean,
    Math.min(1.0, cBmTop / 12.0)
  ]);
}

function looksLikePatternQuery(q) {
  const low = String(q || "").toLowerCase();
  return [
    "most common",
    "over and over",
    "recurring",
    "repeatedly",
    "keep running into",
    "running into",
    "kind of issues",
    "types of bugs",
    "overall",
    "patterns",
    "themes",
    "biggest friction",
    "usually"
  ].some((s) => low.includes(s));
}

function createEmptyDerivedBuffers() {
  return {
    tasteMSlow: new Float32Array(4 * 32),
    tasteMFast: new Float32Array(4 * 32),
    tasteYSlow: new Float32Array(32),
    tasteYFast: new Float32Array(32),
    tasteNEff: new Float32Array([0]),
    expandState: new Float32Array(16 * 384),
    slowStylo: new Float32Array(STYLO_DIM),
    fastStylo: new Float32Array(STYLO_DIM),
    styleTurnCount: 0
  };
}

const CORE_MODEL_KEYS = [
  "senseModel",
  "senseTokenizer",
  "feelManifest",
  "feelWeights",
  "episodeModel",
  "lookupModel",
  "tasteStepModel",
  "tasteScorerModel",
  "expandStepModel",
  "expandModel"
];
const RERANK_MODEL_KEYS = ["rerankModel", "rerankTokenizer"];
const VERIFY_MODEL_KEYS = ["verifyModel", "verifyTokenizer"];
const ALL_MODEL_KEYS = [...CORE_MODEL_KEYS, ...RERANK_MODEL_KEYS, ...VERIFY_MODEL_KEYS];
const PRIVATE_RUNTIME_FLAG = Symbol("zivie.privateRuntime");
const SPECIALIST_ERROR_TTL_MS = 60_000;

function statAssetIdentity(filePath) {
  if (!filePath) return null;
  const canon = canonicalPath(filePath);
  try {
    const st = fs.statSync(canon);
    if (!st.isFile()) return null;
    return {
      path: filePath,
      canonicalPath: canon,
      size: st.size,
      mtimeMs: st.mtimeMs,
      ino: st.ino
    };
  } catch {
    return null;
  }
}

function resolveAssetMap(dirs) {
  const [senseModel, senseTokenizer] = resolveModelPair(dirs, "senseModel", "senseTokenizer");
  const [feelManifest, feelWeights] = resolveModelPair(dirs, "feelManifest", "feelWeights");
  const [rerankModel, rerankTokenizer] = resolveModelPair(dirs, "rerankModel", "rerankTokenizer");
  const [verifyModel, verifyTokenizer] = resolveModelPair(dirs, "verifyModel", "verifyTokenizer");
  const raw = {
    senseModel,
    senseTokenizer,
    feelManifest,
    feelWeights,
    episodeModel: resolveModelFile(dirs, "episodeModel"),
    lookupModel: resolveModelFile(dirs, "lookupModel"),
    tasteStepModel: resolveModelFile(dirs, "tasteStepModel"),
    tasteScorerModel: resolveModelFile(dirs, "tasteScorerModel"),
    expandStepModel: resolveModelFile(dirs, "expandStepModel"),
    expandModel: resolveModelFile(dirs, "expandModel"),
    rerankModel,
    rerankTokenizer,
    verifyModel,
    verifyTokenizer
  };
  const out = new Map();
  for (const key of ALL_MODEL_KEYS) {
    out.set(key, statAssetIdentity(raw[key]));
  }
  return out;
}

function assetIdentityEquals(a, b) {
  if (!a && !b) return true;
  if (!a || !b) return false;
  return a.canonicalPath === b.canonicalPath && a.size === b.size && a.mtimeMs === b.mtimeMs && a.ino === b.ino;
}

function assetKeysDiffer(prevMap, nextMap, keys) {
  for (const k of keys) {
    if (!assetIdentityEquals(prevMap.get(k), nextMap.get(k))) return true;
  }
  return false;
}

function assetPairSignature(a, b) {
  if (!a || !b) return "";
  return `${a.canonicalPath}|${a.size}|${a.mtimeMs}|${a.ino}::${b.canonicalPath}|${b.size}|${b.mtimeMs}|${b.ino}`;
}

export { resolveModelsDir };

/**
 * Shared stateless ONNX runtime & tokenizer pool for `zivie-mem-1`.
 * One `MemoryRuntime` can back any number of concurrent `ZivieMemory` instances
 * (e.g. multiple active projects) without duplicating ONNX sessions or weights,
 * while each `ZivieMemory` keeps its own isolated store, feel grid, expand state,
 * and style state.
 */
export class MemoryRuntime {
  constructor(opts = {}) {
    const { modelsDir, ort = null, ortPath = null, config = {} } = opts;
    const dirs = normalizeModelsDirs(modelsDir);
    if (dirs.length === 0) {
      throw new Error("Missing required 'modelsDir' option for MemoryRuntime.");
    }

    const loadedOrt = loadOrt({ ort, ortPath });
    const initialAssets = resolveAssetMap(dirs);

    const senseAsset = initialAssets.get("senseModel");
    if (!senseAsset) {
      throw new Error(`Missing zivie-sense-1.onnx in ${dirs.join(", ")}`);
    }
    const senseTokAsset = initialAssets.get("senseTokenizer");
    if (!senseTokAsset) {
      throw new Error(`Missing tokenizer for zivie-sense-1 in ${dirs.join(", ")}`);
    }
    const wordPiece = new WordPieceTokenizer(senseTokAsset.path);

    const feelManifestAsset = initialAssets.get("feelManifest");
    const feelWeightsAsset = initialAssets.get("feelWeights");
    if (!feelManifestAsset || !feelWeightsAsset) {
      throw new Error(`Missing zivie-feel-1 grid assets in ${dirs.join(", ")}`);
    }
    const feelGridTemplate = new FeelGrid(feelManifestAsset.path, feelWeightsAsset.path);

    this._shared = !opts[PRIVATE_RUNTIME_FLAG];
    this._modelsDirs = dirs;
    this._committedAssets = initialAssets;
    this._fingerprintCache = null;
    this.ort = loadedOrt;
    this.wordPiece = wordPiece;
    this._feelGridTemplate = feelGridTemplate;
    this.config = this._shared
      ? {
          loading: config.loading ?? DEFAULT_CONFIG.loading,
          rerank: config.rerank ?? DEFAULT_CONFIG.rerank,
          verify: config.verify ?? DEFAULT_CONFIG.verify,
          idleUnloadMs: config.idleUnloadMs ?? DEFAULT_CONFIG.idleUnloadMs
        }
      : config;

    // Always-on core ONNX sessions (~38 MiB total, shared across all attached instances)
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
    this._rerankTokenizerSig = null;
    this._rerankTimer = null;
    this._rerankReleasePromise = null;

    this.verifySess = null;
    this.verifyTokenizer = null;
    this._verifyTokenizerSig = null;
    this._verifyTimer = null;
    this._verifyReleasePromise = null;

    // Negative failure cache for optional specialists during nested recall
    this._specialistErrors = new Map();

    // Lifecycle, concurrency, reconfiguration, and active-operation leases
    this._coreLoaded = false;
    this._closing = false;
    this._disposed = false;
    this._lifecycleGen = 0;
    this._rerankGen = 0;
    this._verifyGen = 0;
    this._coreLoadPromise = null;
    this._rerankLoadPromise = null;
    this._verifyLoadPromise = null;
    this._unloadCorePromise = null;
    this._unloadSpecialistsPromise = null;
    this._reconfigurePromise = null;
    this._rerankReconfigurePromise = null;
    this._verifyReconfigurePromise = null;
    this._setModelsDirTail = Promise.resolve();
    this._disposePromise = null;

    this._activeOps = { core: 0, rerank: 0, verify: 0 };
    this._idleWaiters = { core: [], rerank: [], verify: [] };
    this._clients = new Set();
  }

  get modelsDir() {
    return this._modelsDirs[0];
  }

  get modelsDirs() {
    return [...this._modelsDirs];
  }

  get closing() {
    return this._closing;
  }

  get disposed() {
    return this._disposed;
  }

  get clientCount() {
    return this._clients.size;
  }

  /**
   * Return a cached SHA-256 fingerprint of the currently committed model assets
   * so hosts (such as Zivie's `memory-index.db`) can version persisted vectors
   * and trigger re-embedding when the sense encoder changes.
   */
  getModelFingerprint() {
    if (this._fingerprintCache) {
      return { ...this._fingerprintCache };
    }
    const hashOf = (key) => {
      const asset = this._committedAssets.get(key);
      if (!asset) return null;
      try {
        return sha256File(asset.canonicalPath);
      } catch {
        return null;
      }
    };
    const senseAsset = this._committedAssets.get("senseModel");
    const fp = {
      sensePath: senseAsset ? senseAsset.canonicalPath : null,
      senseSize: senseAsset ? senseAsset.size : null,
      senseMtimeMs: senseAsset ? senseAsset.mtimeMs : null,
      senseSha256: hashOf("senseModel"),
      feelSha256: hashOf("feelWeights"),
      rerankSha256: hashOf("rerankModel"),
      verifySha256: hashOf("verifyModel")
    };
    this._fingerprintCache = fp;
    return { ...fp };
  }

  _attachClient(client) {
    this._clients.add(client);
  }

  _detachClient(client) {
    this._clients.delete(client);
  }

  createFeelGrid() {
    return this._feelGridTemplate.cloneEmpty();
  }

  _assertOpen() {
    if (this._closing || this._disposed) {
      throw new Error("MemoryRuntime instance has been disposed.");
    }
  }

  _assertNotDisposed() {
    if (this._disposed) {
      throw new Error("MemoryRuntime instance has been disposed.");
    }
  }

  _releaseOp(kind) {
    if (this._activeOps[kind] > 0) this._activeOps[kind]--;
    if (this._activeOps[kind] === 0 && this._idleWaiters[kind].length > 0) {
      const waiters = this._idleWaiters[kind].splice(0);
      for (const resolve of waiters) resolve();
    }
  }

  _waitForOpsIdle(kind) {
    if (this._activeOps[kind] === 0) return Promise.resolve();
    return new Promise((resolve) => {
      this._idleWaiters[kind].push(resolve);
    });
  }

  getLoadedModels() {
    return {
      core: this._coreLoaded && Boolean(this.senseSess),
      sense: Boolean(this.senseSess),
      episode: Boolean(this.episodeSess),
      lookup: Boolean(this.lookupSess),
      tasteStep: Boolean(this.tasteStepSess),
      tasteScorer: Boolean(this.tasteScorerSess),
      expandStep: Boolean(this.expandStepSess),
      expand: Boolean(this.expandSess),
      rerank: Boolean(this.rerankSess),
      verify: Boolean(this.verifySess)
    };
  }

  async _withCoreLease(fn, { allowClosing = false } = {}) {
    const check = () => (allowClosing ? this._assertNotDisposed() : this._assertOpen());
    while (true) {
      check();
      if (this._reconfigurePromise) {
        await this._reconfigurePromise.catch(() => {});
        continue;
      }
      if (this._unloadCorePromise) {
        await this._unloadCorePromise;
        continue;
      }
      await this._ensureCoreSessions({ allowClosing });
      if (this._reconfigurePromise || this._unloadCorePromise || !this._coreLoaded || !this.senseSess) {
        check();
        continue;
      }
      this._activeOps.core++;
      break;
    }

    try {
      return await fn();
    } finally {
      this._releaseOp("core");
    }
  }

  async _withSpecialistLease(kind, fn, { allowClosing = false, nestedInCore = false } = {}) {
    const isRerank = kind === "rerank";
    const getSpecReconfig = () => (isRerank ? this._rerankReconfigurePromise : this._verifyReconfigurePromise);
    const check = () => (allowClosing ? this._assertNotDisposed() : this._assertOpen());

    while (true) {
      // If called while already holding a core lease (e.g. recall()) and a core unload,
      // full reconfiguration, or shutdown is waiting for core ops to drain, skip optional
      // specialist loading immediately to avoid deadlocks and let core drain cleanly.
      if (nestedInCore && (this._closing || this._disposed || this._unloadCorePromise || this._reconfigurePromise)) {
        return { loaded: false, value: null };
      }
      check();
      if (this._reconfigurePromise) {
        await this._reconfigurePromise.catch(() => {});
        continue;
      }
      const specReconfig = getSpecReconfig();
      if (specReconfig) {
        await specReconfig.catch(() => {});
        continue;
      }
      if (this._unloadSpecialistsPromise) {
        await this._unloadSpecialistsPromise;
        continue;
      }
      if (!nestedInCore && !allowClosing && this._unloadCorePromise) {
        await this._unloadCorePromise;
        continue;
      }

      let loadRes;
      try {
        loadRes = isRerank
          ? await this._ensureRerankerLoadedInternal({ allowClosing: allowClosing && !nestedInCore, nestedInCore })
          : await this._ensureVerifierLoadedInternal({ allowClosing: allowClosing && !nestedInCore, nestedInCore });
      } catch (err) {
        if (nestedInCore) {
          return { loaded: false, value: null, error: err?.message || String(err) };
        }
        throw err;
      }

      if (loadRes.status === "missing") return { loaded: false, value: null };
      if (loadRes.status === "failed") return { loaded: false, value: null, error: loadRes.error };
      if (loadRes.status === "aborted") {
        if (nestedInCore && (this._closing || this._disposed || this._unloadCorePromise || this._reconfigurePromise)) {
          return { loaded: false, value: null };
        }
        check();
        if (this._reconfigurePromise) await this._reconfigurePromise.catch(() => {});
        const sr = getSpecReconfig();
        if (sr) await sr.catch(() => {});
        if (this._unloadSpecialistsPromise) await this._unloadSpecialistsPromise;
        if (!nestedInCore && !allowClosing && this._unloadCorePromise) await this._unloadCorePromise;
        continue;
      }

      if (
        this._reconfigurePromise ||
        getSpecReconfig() ||
        this._unloadSpecialistsPromise ||
        (!nestedInCore && !allowClosing && this._unloadCorePromise)
      ) {
        if (nestedInCore && (this._closing || this._disposed || this._unloadCorePromise || this._reconfigurePromise)) {
          return { loaded: false, value: null };
        }
        check();
        continue;
      }
      const sess = isRerank ? this.rerankSess : this.verifySess;
      const tokenizer = isRerank ? this.rerankTokenizer : this.verifyTokenizer;
      if (!sess || !tokenizer) {
        check();
        continue;
      }
      if (isRerank) {
        if (this._rerankTimer) {
          clearTimeout(this._rerankTimer);
          this._rerankTimer = null;
        }
      } else {
        if (this._verifyTimer) {
          clearTimeout(this._verifyTimer);
          this._verifyTimer = null;
        }
      }
      this._activeOps[kind]++;
      try {
        const value = await fn(sess, tokenizer);
        return { loaded: true, value };
      } finally {
        this._releaseOp(kind);
        if (
          this._activeOps[kind] === 0 &&
          !this._closing &&
          !this._disposed &&
          !this._unloadSpecialistsPromise &&
          !this._reconfigurePromise &&
          !getSpecReconfig() &&
          (isRerank ? this.rerankSess === sess : this.verifySess === sess)
        ) {
          if (isRerank) this._bumpRerankIdleTimer();
          else this._bumpVerifyIdleTimer();
        }
      }
    }
  }

  async _createCoreSessionSet(assets) {
    const ort = this.ort;
    const sessOpts = (threads = 1) => ({
      executionProviders: ["cpu"],
      intraOpNumThreads: threads,
      interOpNumThreads: 1,
      graphOptimizationLevel: "all"
    });

    const senseAsset = assets.get("senseModel");
    if (!senseAsset) {
      throw new Error(`Missing zivie-sense-1.onnx in ${this._modelsDirs.join(", ")}`);
    }

    const loadOptional = async (key, threads = 1) => {
      const asset = assets.get(key);
      if (!asset) return null;
      return ort.InferenceSession.create(asset.path, sessOpts(threads));
    };

    // Use allSettled so a single failure never orphans remaining in-flight native sessions.
    const settled = await Promise.allSettled([
      ort.InferenceSession.create(senseAsset.path, sessOpts(4)),
      loadOptional("episodeModel", 1),
      loadOptional("lookupModel", 1),
      loadOptional("tasteStepModel", 1),
      loadOptional("tasteScorerModel", 1),
      loadOptional("expandStepModel", 1),
      loadOptional("expandModel", 1)
    ]);

    const fulfilledSessions = settled.filter((r) => r.status === "fulfilled" && r.value).map((r) => r.value);
    const firstRejected = settled.find((r) => r.status === "rejected");

    if (firstRejected) {
      await Promise.allSettled(fulfilledSessions.map(safeReleaseSession));
      throw firstRejected.reason;
    }

    const [sense, episode, lookup, tasteStep, tasteScorer, expandStep, expand] = settled.map((r) => r.value);
    return {
      sense,
      episode,
      lookup,
      tasteStep,
      tasteScorer,
      expandStep,
      expand,
      all: fulfilledSessions
    };
  }

  async _ensureCoreSessions({ allowClosing = false } = {}) {
    if (allowClosing) this._assertNotDisposed();
    else this._assertOpen();
    if (this._coreLoaded && this.senseSess) return;
    if (this._coreLoadPromise) {
      await this._coreLoadPromise;
      return;
    }

    const gen = this._lifecycleGen;
    const assets = this._committedAssets;

    const loadTask = (async () => {
      const created = await this._createCoreSessionSet(assets);
      if (this._disposed || gen !== this._lifecycleGen || this._reconfigurePromise) {
        await Promise.allSettled(created.all.map(safeReleaseSession));
        return;
      }
      this.senseSess = created.sense;
      this.episodeSess = created.episode;
      this.lookupSess = created.lookup;
      this.tasteStepSess = created.tasteStep;
      this.tasteScorerSess = created.tasteScorer;
      this.expandStepSess = created.expandStep;
      this.expandSess = created.expand;
      this._coreLoaded = true;
    })().finally(() => {
      if (this._coreLoadPromise === loadTask) {
        this._coreLoadPromise = null;
      }
    });

    this._coreLoadPromise = loadTask;
    await loadTask;
  }

  async ensureCoreLoaded() {
    this._assertOpen();
    await this._withCoreLease(async () => {});
    return this;
  }

  async init() {
    this._assertOpen();
    await this.ensureCoreLoaded();
    if (this.config.loading === "eager") {
      if (this.config.rerank !== "off") await this.ensureRerankerLoaded();
      if (this.config.verify !== "off") await this.ensureVerifierLoaded();
    }
    return this;
  }

  /**
   * Update the ordered model search directories on a live runtime (for example,
   * hot-attaching background-downloaded `rerank` weights alongside bundled `core`
   * weights without interrupting warm core sessions or active projects).
   *
   * Core swaps are staged atomically: candidate tokenizer, feel weights, and (when
   * core is loaded) candidate ONNX sessions are constructed BEFORE unloading existing
   * sessions, so corrupt or invalid replacement files leave the live runtime intact.
   */
  async setModelsDir(modelsDir) {
    this._assertOpen();
    const newDirs = normalizeModelsDirs(modelsDir);
    if (newDirs.length === 0) {
      throw new Error("Missing required 'modelsDir' option for setModelsDir().");
    }

    const run = this._setModelsDirTail.then(async () => {
      this._assertOpen();

      const nextAssets = resolveAssetMap(newDirs);

      // Validate all required core assets exist in newDirs BEFORE mutating anything.
      const senseAsset = nextAssets.get("senseModel");
      if (!senseAsset) {
        throw new Error(`Missing zivie-sense-1.onnx in ${newDirs.join(", ")}`);
      }
      const senseTokAsset = nextAssets.get("senseTokenizer");
      if (!senseTokAsset) {
        throw new Error(`Missing tokenizer for zivie-sense-1 in ${newDirs.join(", ")}`);
      }
      const feelManifestAsset = nextAssets.get("feelManifest");
      const feelWeightsAsset = nextAssets.get("feelWeights");
      if (!feelManifestAsset || !feelWeightsAsset) {
        throw new Error(`Missing zivie-feel-1 grid assets in ${newDirs.join(", ")}`);
      }

      const prevAssets = this._committedAssets;
      const coreChanged = assetKeysDiffer(prevAssets, nextAssets, CORE_MODEL_KEYS);
      const senseModelChanged = !assetIdentityEquals(prevAssets.get("senseModel"), nextAssets.get("senseModel"));
      const feelChanged =
        !assetIdentityEquals(prevAssets.get("feelManifest"), nextAssets.get("feelManifest")) ||
        !assetIdentityEquals(prevAssets.get("feelWeights"), nextAssets.get("feelWeights"));
      const rerankChanged = assetKeysDiffer(prevAssets, nextAssets, RERANK_MODEL_KEYS);
      const verifyChanged = assetKeysDiffer(prevAssets, nextAssets, VERIFY_MODEL_KEYS);

      if (!coreChanged) {
        const needRerankReset =
          rerankChanged && Boolean(this.rerankSess || this._rerankLoadPromise || this.rerankTokenizer);
        const needVerifyReset =
          verifyChanged && Boolean(this.verifySess || this._verifyLoadPromise || this.verifyTokenizer);

        if (!needRerankReset && !needVerifyReset) {
          this._assertOpen();
          this._modelsDirs = newDirs;
          this._committedAssets = nextAssets;
          this._fingerprintCache = null;
          if (rerankChanged) this._specialistErrors.delete("rerank");
          if (verifyChanged) this._specialistErrors.delete("verify");
          return {
            modelsDirs: [...this._modelsDirs],
            coreReloaded: false,
            senseModelChanged: false,
            specialistsChanged: rerankChanged || verifyChanged,
            specialistsReset: false
          };
        }

        const drainRerank = async () => {
          this._rerankGen++;
          if (this._rerankLoadPromise) {
            await this._rerankLoadPromise.catch(() => {});
          }
          await this._waitForOpsIdle("rerank");
          await this._unloadReranker();
          this.rerankTokenizer?.clearCache?.();
          this.rerankTokenizer = null;
          this._rerankTokenizerSig = null;
          this._specialistErrors.delete("rerank");
        };

        const drainVerify = async () => {
          this._verifyGen++;
          if (this._verifyLoadPromise) {
            await this._verifyLoadPromise.catch(() => {});
          }
          await this._waitForOpsIdle("verify");
          await this._unloadVerifier();
          this.verifyTokenizer = null;
          this._verifyTokenizerSig = null;
          this._specialistErrors.delete("verify");
        };

        let releaseRerankGate = null;
        let releaseVerifyGate = null;
        if (needRerankReset) {
          this._rerankReconfigurePromise = new Promise((r) => {
            releaseRerankGate = r;
          });
        }
        if (needVerifyReset) {
          this._verifyReconfigurePromise = new Promise((r) => {
            releaseVerifyGate = r;
          });
        }

        try {
          await Promise.all([
            needRerankReset ? drainRerank() : Promise.resolve(),
            needVerifyReset ? drainVerify() : Promise.resolve()
          ]);
          this._assertOpen();
          this._modelsDirs = newDirs;
          this._committedAssets = nextAssets;
          this._fingerprintCache = null;
          if (rerankChanged) this._specialistErrors.delete("rerank");
          if (verifyChanged) this._specialistErrors.delete("verify");
        } finally {
          if (releaseRerankGate) {
            this._rerankReconfigurePromise = null;
            releaseRerankGate();
          }
          if (releaseVerifyGate) {
            this._verifyReconfigurePromise = null;
            releaseVerifyGate();
          }
        }
        return {
          modelsDirs: [...this._modelsDirs],
          coreReloaded: false,
          senseModelChanged: false,
          specialistsChanged: true,
          specialistsReset: true
        };
      }

      // Core assets changed: stage tokenizer, feel weights, and (when core is loaded)
      // new ONNX sessions BEFORE disrupting existing live sessions.
      const nextWordPiece = !assetIdentityEquals(prevAssets.get("senseTokenizer"), nextAssets.get("senseTokenizer"))
        ? new WordPieceTokenizer(senseTokAsset.path)
        : this.wordPiece;
      const nextFeelTemplate = feelChanged
        ? new FeelGrid(feelManifestAsset.path, feelWeightsAsset.path)
        : this._feelGridTemplate;

      const stageCoreSessions = this._coreLoaded || Boolean(this._coreLoadPromise);
      let stagedCore = null;
      if (stageCoreSessions) {
        stagedCore = await this._createCoreSessionSet(nextAssets);
      }

      if (this._closing || this._disposed) {
        if (stagedCore) {
          await Promise.allSettled(stagedCore.all.map(safeReleaseSession));
        }
        this._assertOpen();
      }

      const coreTask = (async () => {
        try {
          this._lifecycleGen++;
          if (this._coreLoadPromise) {
            await this._coreLoadPromise.catch(() => {});
          }
          await this._waitForOpsIdle("core");
          if (this._coreLoadPromise) {
            await this._coreLoadPromise.catch(() => {});
          }

          const oldCoreSessions = [
            this.senseSess,
            this.episodeSess,
            this.lookupSess,
            this.tasteStepSess,
            this.tasteScorerSess,
            this.expandStepSess,
            this.expandSess
          ].filter(Boolean);

          const hadSpecialists = Boolean(
            this.rerankSess ||
            this._rerankLoadPromise ||
            this.rerankTokenizer ||
            this.verifySess ||
            this._verifyLoadPromise ||
            this.verifyTokenizer
          );
          await this.unloadSpecialists();

          if (this._closing || this._disposed) {
            if (stagedCore) {
              await Promise.allSettled(stagedCore.all.map(safeReleaseSession));
              stagedCore = null;
            }
            this._assertOpen();
          }

          this._modelsDirs = newDirs;
          this._committedAssets = nextAssets;
          this._fingerprintCache = null;
          this._specialistErrors.clear();
          this.wordPiece = nextWordPiece;
          this._feelGridTemplate = nextFeelTemplate;
          this.rerankTokenizer?.clearCache?.();
          this.rerankTokenizer = null;
          this._rerankTokenizerSig = null;
          this.verifyTokenizer = null;
          this._verifyTokenizerSig = null;

          if (stagedCore) {
            this.senseSess = stagedCore.sense;
            this.episodeSess = stagedCore.episode;
            this.lookupSess = stagedCore.lookup;
            this.tasteStepSess = stagedCore.tasteStep;
            this.tasteScorerSess = stagedCore.tasteScorer;
            this.expandStepSess = stagedCore.expandStep;
            this.expandSess = stagedCore.expand;
            this._coreLoaded = true;
            stagedCore = null;
          } else {
            this.senseSess = null;
            this.episodeSess = null;
            this.lookupSess = null;
            this.tasteStepSess = null;
            this.tasteScorerSess = null;
            this.expandStepSess = null;
            this.expandSess = null;
            this._coreLoaded = false;
          }

          for (const client of this._clients) {
            client._onCoreModelsSwapped(nextFeelTemplate, feelChanged);
          }

          if (oldCoreSessions.length > 0) {
            await Promise.allSettled(oldCoreSessions.map(safeReleaseSession));
          }

          return {
            modelsDirs: [...this._modelsDirs],
            coreReloaded: true,
            senseModelChanged,
            specialistsChanged: rerankChanged || verifyChanged,
            specialistsReset: hadSpecialists
          };
        } catch (err) {
          if (stagedCore) {
            await Promise.allSettled(stagedCore.all.map(safeReleaseSession));
          }
          throw err;
        }
      })().finally(() => {
        if (this._reconfigurePromise === coreTask) {
          this._reconfigurePromise = null;
        }
      });

      this._reconfigurePromise = coreTask;
      return coreTask;
    });

    this._setModelsDirTail = run.then(
      () => {},
      () => {}
    );
    return run;
  }

  /**
   * Evict heavy lazy specialists (`zivie-rerank-1`, `zivie-verify-1`) while keeping
   * the ~39 MiB core models warm. Waits for any active specialist inference and
   * pending idle-timer releases to finish first.
   */
  async unloadSpecialists() {
    if (this._unloadSpecialistsPromise) {
      return this._unloadSpecialistsPromise;
    }
    const task = (async () => {
      this._rerankGen++;
      this._verifyGen++;
      this._specialistErrors.clear();
      if (this._rerankLoadPromise) {
        await this._rerankLoadPromise.catch(() => {});
      }
      if (this._verifyLoadPromise) {
        await this._verifyLoadPromise.catch(() => {});
      }
      await Promise.all([this._waitForOpsIdle("rerank"), this._waitForOpsIdle("verify")]);
      await Promise.all([this._unloadReranker(), this._unloadVerifier()]);
    })().finally(() => {
      if (this._unloadSpecialistsPromise === task) {
        this._unloadSpecialistsPromise = null;
      }
    });
    this._unloadSpecialistsPromise = task;
    return task;
  }

  /**
   * Release all ONNX Runtime sessions (core + specialists) to reclaim native memory
   * under memory pressure. Waits for active operations across all attached instances
   * to complete before releasing sessions. Subsequent calls reload transparently
   * unless `dispose()` / `close()` was called.
   */
  async unloadAll() {
    if (this._unloadCorePromise) {
      return this._unloadCorePromise;
    }
    const task = (async () => {
      this._lifecycleGen++;
      if (this._coreLoadPromise) {
        await this._coreLoadPromise.catch(() => {});
      }
      // Wait for active core ops across all clients before unloading specialists or core.
      await this._waitForOpsIdle("core");
      if (this._coreLoadPromise) {
        await this._coreLoadPromise.catch(() => {});
      }

      const coreSessions = [
        this.senseSess,
        this.episodeSess,
        this.lookupSess,
        this.tasteStepSess,
        this.tasteScorerSess,
        this.expandStepSess,
        this.expandSess
      ].filter(Boolean);

      this.senseSess = null;
      this.episodeSess = null;
      this.lookupSess = null;
      this.tasteStepSess = null;
      this.tasteScorerSess = null;
      this.expandStepSess = null;
      this.expandSess = null;
      this._coreLoaded = false;

      await this.unloadSpecialists();

      if (coreSessions.length > 0) {
        await Promise.allSettled(coreSessions.map(safeReleaseSession));
      }
    })().finally(() => {
      if (this._unloadCorePromise === task) {
        this._unloadCorePromise = null;
      }
    });
    this._unloadCorePromise = task;
    return task;
  }

  async dispose() {
    this._closing = true;
    if (!this._disposePromise) {
      this._disposePromise = (async () => {
        // 1. Drain and close all attached clients so already-accepted queued writes
        //    commit and owned SQLite handles close cleanly while core sessions stay live.
        const attached = [...this._clients];
        for (const client of attached) {
          client._closing = true;
        }
        if (attached.length > 0) {
          await Promise.allSettled(attached.map((client) => client._closeForRuntimeDispose()));
        }

        // 2. Wait for any in-flight reconfiguration before releasing ONNX sessions.
        if (this._reconfigurePromise) {
          await this._reconfigurePromise.catch(() => {});
        }
        if (this._rerankReconfigurePromise) {
          await this._rerankReconfigurePromise.catch(() => {});
        }
        if (this._verifyReconfigurePromise) {
          await this._verifyReconfigurePromise.catch(() => {});
        }

        await this.unloadAll();
        this._disposed = true;
        await this.unloadSpecialists();
        this.rerankTokenizer?.clearCache?.();
        this.rerankTokenizer = null;
        this._rerankTokenizerSig = null;
        this.verifyTokenizer = null;
        this._verifyTokenizerSig = null;
        this._specialistErrors.clear();
        this._clients.clear();
      })();
    }
    await this._disposePromise;
  }

  async close() {
    return this.dispose();
  }

  async _ensureRerankerLoadedInternal({ allowClosing = false, nestedInCore = false } = {}) {
    if (allowClosing) this._assertNotDisposed();
    else this._assertOpen();
    if (this._rerankReleasePromise) {
      await this._rerankReleasePromise.catch(() => {});
      // Force the caller loop to re-check transition gates, directories, and generation.
      return { status: "aborted" };
    }
    if (this.rerankSess && this.rerankTokenizer) return { status: "loaded" };
    if (this._rerankLoadPromise) {
      return this._rerankLoadPromise;
    }

    const modelAsset = this._committedAssets.get("rerankModel");
    const tokAsset = this._committedAssets.get("rerankTokenizer");
    if (!modelAsset || !tokAsset) return { status: "missing" };

    const pairSig = assetPairSignature(modelAsset, tokAsset);
    if (nestedInCore) {
      const cachedErr = this._specialistErrors.get("rerank");
      if (cachedErr && cachedErr.sig === pairSig && Date.now() - cachedErr.at < SPECIALIST_ERROR_TTL_MS) {
        return { status: "failed", error: cachedErr.message };
      }
    }

    const tokSig = `${tokAsset.canonicalPath}|${tokAsset.size}|${tokAsset.mtimeMs}|${tokAsset.ino}`;
    const gen = this._rerankGen;
    const threads = Math.min(8, Math.max(4, os.cpus().length));
    const task = (async () => {
      try {
        const tokenizer =
          this.rerankTokenizer && this._rerankTokenizerSig === tokSig
            ? this.rerankTokenizer
            : new ByteLevelBPETokenizer(tokAsset.path);
        const sess = await this.ort.InferenceSession.create(modelAsset.path, {
          executionProviders: ["cpu"],
          intraOpNumThreads: threads,
          interOpNumThreads: 1,
          graphOptimizationLevel: "all"
        });
        if (
          this._disposed ||
          (!allowClosing && this._closing) ||
          gen !== this._rerankGen ||
          this._reconfigurePromise ||
          this._rerankReconfigurePromise ||
          this._unloadSpecialistsPromise
        ) {
          await safeReleaseSession(sess);
          return { status: "aborted" };
        }
        this.rerankTokenizer = tokenizer;
        this._rerankTokenizerSig = tokSig;
        this.rerankSess = sess;
        this._specialistErrors.delete("rerank");
        return { status: "loaded" };
      } catch (err) {
        const message = err?.message || String(err);
        if (gen === this._rerankGen) {
          this._specialistErrors.set("rerank", { sig: pairSig, message, at: Date.now() });
        }
        if (nestedInCore) {
          return { status: "failed", error: message };
        }
        throw err;
      }
    })().finally(() => {
      if (this._rerankLoadPromise === task) {
        this._rerankLoadPromise = null;
      }
    });

    this._rerankLoadPromise = task;
    return task;
  }

  async ensureRerankerLoaded() {
    while (true) {
      this._assertOpen();
      if (this._reconfigurePromise) {
        await this._reconfigurePromise.catch(() => {});
        continue;
      }
      if (this._rerankReconfigurePromise) {
        await this._rerankReconfigurePromise.catch(() => {});
        continue;
      }
      if (this._unloadSpecialistsPromise) {
        await this._unloadSpecialistsPromise;
        continue;
      }
      if (this._unloadCorePromise) {
        await this._unloadCorePromise;
        continue;
      }
      const res = await this._ensureRerankerLoadedInternal({ allowClosing: false, nestedInCore: false });
      if (res.status === "missing") return false;
      if (res.status === "aborted") {
        this._assertOpen();
        continue;
      }
      if (this._activeOps.rerank === 0 && !this._closing && !this._disposed) {
        this._bumpRerankIdleTimer();
      }
      return true;
    }
  }

  _bumpRerankIdleTimer() {
    if (this._rerankTimer) {
      clearTimeout(this._rerankTimer);
      this._rerankTimer = null;
    }
    if (this._closing || this._disposed || this._activeOps.rerank > 0) return;
    const ms = Number(this.config.idleUnloadMs ?? 0);
    if (ms > 0) {
      this._rerankTimer = setTimeout(() => {
        if (this._activeOps.rerank === 0) {
          this._unloadReranker().catch(() => {});
        }
      }, ms);
      this._rerankTimer.unref?.();
    }
  }

  async _unloadReranker() {
    if (this._rerankTimer) {
      clearTimeout(this._rerankTimer);
      this._rerankTimer = null;
    }
    if (this._activeOps.rerank > 0) return;
    this.rerankTokenizer?.clearCache?.();
    const sess = this.rerankSess;
    this.rerankSess = null;
    if (sess) {
      const p = safeReleaseSession(sess).finally(() => {
        if (this._rerankReleasePromise === p) this._rerankReleasePromise = null;
      });
      this._rerankReleasePromise = p;
      await p;
    } else if (this._rerankReleasePromise) {
      await this._rerankReleasePromise.catch(() => {});
    }
  }

  async _ensureVerifierLoadedInternal({ allowClosing = false, nestedInCore = false } = {}) {
    if (allowClosing) this._assertNotDisposed();
    else this._assertOpen();
    if (this._verifyReleasePromise) {
      await this._verifyReleasePromise.catch(() => {});
      // Force the caller loop to re-check transition gates, directories, and generation.
      return { status: "aborted" };
    }
    if (this.verifySess && this.verifyTokenizer) return { status: "loaded" };
    if (this._verifyLoadPromise) {
      return this._verifyLoadPromise;
    }

    const modelAsset = this._committedAssets.get("verifyModel");
    const tokAsset = this._committedAssets.get("verifyTokenizer");
    if (!modelAsset || !tokAsset) return { status: "missing" };

    const pairSig = assetPairSignature(modelAsset, tokAsset);
    if (nestedInCore) {
      const cachedErr = this._specialistErrors.get("verify");
      if (cachedErr && cachedErr.sig === pairSig && Date.now() - cachedErr.at < SPECIALIST_ERROR_TTL_MS) {
        return { status: "failed", error: cachedErr.message };
      }
    }

    const tokSig = `${tokAsset.canonicalPath}|${tokAsset.size}|${tokAsset.mtimeMs}|${tokAsset.ino}`;
    const gen = this._verifyGen;
    const threads = Math.min(8, Math.max(4, os.cpus().length));
    const task = (async () => {
      try {
        const tokenizer =
          this.verifyTokenizer && this._verifyTokenizerSig === tokSig
            ? this.verifyTokenizer
            : new UnigramTokenizer(tokAsset.path);
        const sess = await this.ort.InferenceSession.create(modelAsset.path, {
          executionProviders: ["cpu"],
          intraOpNumThreads: threads,
          interOpNumThreads: 1,
          graphOptimizationLevel: "all"
        });
        if (
          this._disposed ||
          (!allowClosing && this._closing) ||
          gen !== this._verifyGen ||
          this._reconfigurePromise ||
          this._verifyReconfigurePromise ||
          this._unloadSpecialistsPromise
        ) {
          await safeReleaseSession(sess);
          return { status: "aborted" };
        }
        this.verifyTokenizer = tokenizer;
        this._verifyTokenizerSig = tokSig;
        this.verifySess = sess;
        this._specialistErrors.delete("verify");
        return { status: "loaded" };
      } catch (err) {
        const message = err?.message || String(err);
        if (gen === this._verifyGen) {
          this._specialistErrors.set("verify", { sig: pairSig, message, at: Date.now() });
        }
        if (nestedInCore) {
          return { status: "failed", error: message };
        }
        throw err;
      }
    })().finally(() => {
      if (this._verifyLoadPromise === task) {
        this._verifyLoadPromise = null;
      }
    });

    this._verifyLoadPromise = task;
    return task;
  }

  async ensureVerifierLoaded() {
    while (true) {
      this._assertOpen();
      if (this._reconfigurePromise) {
        await this._reconfigurePromise.catch(() => {});
        continue;
      }
      if (this._verifyReconfigurePromise) {
        await this._verifyReconfigurePromise.catch(() => {});
        continue;
      }
      if (this._unloadSpecialistsPromise) {
        await this._unloadSpecialistsPromise;
        continue;
      }
      if (this._unloadCorePromise) {
        await this._unloadCorePromise;
        continue;
      }
      const res = await this._ensureVerifierLoadedInternal({ allowClosing: false, nestedInCore: false });
      if (res.status === "missing") return false;
      if (res.status === "aborted") {
        this._assertOpen();
        continue;
      }
      if (this._activeOps.verify === 0 && !this._closing && !this._disposed) {
        this._bumpVerifyIdleTimer();
      }
      return true;
    }
  }

  _bumpVerifyIdleTimer() {
    if (this._verifyTimer) {
      clearTimeout(this._verifyTimer);
      this._verifyTimer = null;
    }
    if (this._closing || this._disposed || this._activeOps.verify > 0) return;
    const ms = Number(this.config.idleUnloadMs ?? 0);
    if (ms > 0) {
      this._verifyTimer = setTimeout(() => {
        if (this._activeOps.verify === 0) {
          this._unloadVerifier().catch(() => {});
        }
      }, ms);
      this._verifyTimer.unref?.();
    }
  }

  async _unloadVerifier() {
    if (this._verifyTimer) {
      clearTimeout(this._verifyTimer);
      this._verifyTimer = null;
    }
    if (this._activeOps.verify > 0) return;
    const sess = this.verifySess;
    this.verifySess = null;
    if (sess) {
      const p = safeReleaseSession(sess).finally(() => {
        if (this._verifyReleasePromise === p) this._verifyReleasePromise = null;
      });
      this._verifyReleasePromise = p;
      await p;
    } else if (this._verifyReleasePromise) {
      await this._verifyReleasePromise.catch(() => {});
    }
  }
}

export async function createSharedRuntime(opts = {}) {
  const explicitDir = opts.dir ? path.resolve(opts.dir) : null;
  const repoDir = explicitDir || process.cwd();
  const modelsDir = resolveModelsDir(opts.modelsDir, repoDir);
  const runtime = new MemoryRuntime({
    modelsDir,
    ort: opts.ort || null,
    ortPath: opts.ortPath || null,
    config: opts.config || {}
  });
  try {
    await runtime.init();
    return runtime;
  } catch (err) {
    await runtime.dispose().catch(() => {});
    throw err;
  }
}

/**
 * Core local memory engine (`zivie-mem-1`) for Bun and Node 24+.
 * Embeddable directly in-process (standalone or attached to a shared `MemoryRuntime`)
 * or wrapped by the `zm` CLI and MCP server.
 */
export class ZivieMemory {
  constructor({
    dbPath = null,
    store = null,
    runtime = null,
    modelsDir,
    ort = null,
    ortPath = null,
    config = {}
  } = {}) {
    const mergedConfig = { ...DEFAULT_CONFIG, ...config };

    if (store) {
      validateStore(store);
    } else if (!dbPath) {
      throw new Error("Either 'store' or 'dbPath' must be provided to ZivieMemory.");
    }

    let resolvedRuntime;
    let ownsRuntime;

    if (runtime !== null && runtime !== undefined) {
      if (!(runtime instanceof MemoryRuntime)) {
        throw new TypeError("'runtime' option must be an instance of MemoryRuntime.");
      }
      if (!runtime._shared) {
        throw new TypeError(
          "Cannot attach to a privately owned MemoryRuntime; create a shared runtime with createSharedRuntime()."
        );
      }
      if (runtime._closing || runtime._disposed) {
        throw new Error("Cannot create ZivieMemory with a disposed MemoryRuntime.");
      }
      if (modelsDir !== undefined && modelsDir !== null) {
        throw new TypeError("Do not pass 'modelsDir' alongside 'runtime'; configure modelsDir on MemoryRuntime.");
      }
      if (ort !== null && ort !== undefined) {
        throw new TypeError("Do not pass 'ort' alongside 'runtime'; configure ort on MemoryRuntime.");
      }
      if (ortPath !== null && ortPath !== undefined) {
        throw new TypeError("Do not pass 'ortPath' alongside 'runtime'; configure ortPath on MemoryRuntime.");
      }
      resolvedRuntime = runtime;
      ownsRuntime = false;
    } else {
      if (!modelsDir) {
        throw new Error("Missing required 'modelsDir' option for ZivieMemory.");
      }
      // Validate ONNX runtime and model assets BEFORE opening an owned SQLite handle
      // so invalid configuration never leaks a database file descriptor.
      resolvedRuntime = new MemoryRuntime({
        modelsDir,
        ort,
        ortPath,
        config: mergedConfig,
        [PRIVATE_RUNTIME_FLAG]: true
      });
      ownsRuntime = true;
    }

    this._runtime = resolvedRuntime;
    this._ownsRuntime = ownsRuntime;
    this.config = mergedConfig;
    this.feelGrid = resolvedRuntime.createFeelGrid();
    this.vibeGrid = this.feelGrid;

    if (store) {
      this.store = store;
      this._ownsStore = false;
      this.dbPath = dbPath ?? store.dbPath ?? null;
    } else {
      this.dbPath = dbPath;
      this.store = new MemoryStore(dbPath);
      this._ownsStore = true;
    }

    // Per-instance derived state, concurrency, and lifecycle
    this._statesLoaded = false;
    this._statesVersion = 0;
    this._closing = false;
    this._disposed = false;
    this._storeClosed = false;
    this._rebuildPromise = null;
    this._closePromise = null;
    this._storeClosePromise = null;
    this._mutationTail = Promise.resolve();
    this._projectActiveOps = 0;
    this._projectIdleWaiters = [];

    // Scope-aware cached privacy policy for synchronous inspection and ingestion
    this._privacyByScope = new Map();

    // Pre-imprint FeelGrid baselines keyed per (speaker, target) so multi-scope
    // impressions share the true neutral pre-imprint baseline.
    this._feelBaselines = new Map();

    this._resetStates();
    this.impressionsMap = new Map();
    this._entityEmbCache = new Map();
    this._userEmb = null;
    this.coldStartMs = 0;

    this._runtime._attachClient(this);
  }

  get runtime() {
    return this._runtime;
  }

  get modelsDir() {
    return this._runtime.modelsDir;
  }

  get modelsDirs() {
    return this._runtime.modelsDirs;
  }

  get ort() {
    return this._runtime.ort;
  }

  get wordPiece() {
    return this._runtime.wordPiece;
  }

  get senseSess() {
    return this._runtime.senseSess;
  }

  get episodeSess() {
    return this._runtime.episodeSess;
  }

  get lookupSess() {
    return this._runtime.lookupSess;
  }

  get tasteStepSess() {
    return this._runtime.tasteStepSess;
  }

  get tasteScorerSess() {
    return this._runtime.tasteScorerSess;
  }

  get expandStepSess() {
    return this._runtime.expandStepSess;
  }

  get expandSess() {
    return this._runtime.expandSess;
  }

  get rerankSess() {
    return this._runtime.rerankSess;
  }

  get rerankTokenizer() {
    return this._runtime.rerankTokenizer;
  }

  get verifySess() {
    return this._runtime.verifySess;
  }

  get verifyTokenizer() {
    return this._runtime.verifyTokenizer;
  }

  get statesLoaded() {
    return this._statesLoaded;
  }

  getModelFingerprint() {
    return this._runtime.getModelFingerprint();
  }

  _assertOpen() {
    if (this._closing || this._disposed) {
      throw new Error("ZivieMemory instance has been disposed.");
    }
    this._runtime._assertOpen();
  }

  _assertNotDisposed() {
    if (this._disposed) {
      throw new Error("ZivieMemory instance has been disposed.");
    }
    this._runtime._assertNotDisposed();
  }

  _onCoreModelsSwapped(newFeelTemplate, feelChanged) {
    if (feelChanged) {
      this.feelGrid.replaceWeightsFrom(newFeelTemplate);
    } else {
      this.feelGrid.reset();
    }
    this.impressionsMap.clear();
    this._feelBaselines.clear();
    this._privacyByScope.clear();
    this._resetStates();
    this._entityEmbCache.clear();
    this._userEmb = null;
    this._statesVersion++;
    this._statesLoaded = false;
  }

  _enqueueMutation(fn) {
    this._assertOpen();
    const run = this._mutationTail.then(() => {
      // Already-accepted mutations drain during close() / runtime.dispose() before _disposed flips true.
      this._assertNotDisposed();
      return fn();
    });
    this._mutationTail = run.then(
      () => {},
      () => {}
    );
    return run;
  }

  _releaseProjectOp() {
    if (this._projectActiveOps > 0) this._projectActiveOps--;
    if (this._projectActiveOps === 0 && this._projectIdleWaiters.length > 0) {
      const waiters = this._projectIdleWaiters.splice(0);
      for (const resolve of waiters) resolve();
    }
  }

  _waitForProjectOpsIdle() {
    if (this._projectActiveOps === 0) return Promise.resolve();
    return new Promise((resolve) => {
      this._projectIdleWaiters.push(resolve);
    });
  }

  async _withCoreLease(fn, { ensureStates = true, allowClosing = false } = {}) {
    if (allowClosing) this._assertNotDisposed();
    else this._assertOpen();
    this._projectActiveOps++;
    try {
      return await this._runtime._withCoreLease(
        async () => {
          if (ensureStates && !this._statesLoaded) {
            await this._ensureStatesLoadedInternal();
          }
          return await fn();
        },
        { allowClosing }
      );
    } finally {
      this._releaseProjectOp();
    }
  }

  async _withSpecialistLease(kind, fn, { allowClosing = false, nestedInCore = false } = {}) {
    if (nestedInCore) {
      if (this._disposed) {
        throw new Error("ZivieMemory instance has been disposed.");
      }
    } else if (allowClosing) {
      this._assertNotDisposed();
    } else {
      this._assertOpen();
    }
    this._projectActiveOps++;
    try {
      return await this._runtime._withSpecialistLease(kind, fn, {
        allowClosing: allowClosing && !nestedInCore,
        nestedInCore
      });
    } finally {
      this._releaseProjectOp();
    }
  }

  _resetStates() {
    const buf = createEmptyDerivedBuffers();
    this.tasteMSlow = buf.tasteMSlow;
    this.tasteMFast = buf.tasteMFast;
    this.tasteYSlow = buf.tasteYSlow;
    this.tasteYFast = buf.tasteYFast;
    this.tasteNEff = buf.tasteNEff;
    this.expandState = buf.expandState;
    this.slowStylo = buf.slowStylo;
    this.fastStylo = buf.fastStylo;
    this.styleTurnCount = buf.styleTurnCount;
  }

  _updatePrivacyCache(activeMems) {
    this._privacyByScope = buildPrivacyIndexByScope(activeMems);
  }

  getLoadedModels() {
    return this.runtime.getLoadedModels();
  }

  /**
   * Single-flight atomic derived-state rebuild coordinator.
   * All callers (`_ensureStatesLoadedInternal`, `refresh`, `rebuildStates`, `save`, `forget`)
   * share this coordinator so concurrent rebuilds never double-apply signals or expose
   * half-wiped live buffers to concurrent readers.
   */
  async _runSingleFlightRebuild({ force = false } = {}) {
    while (true) {
      if (this._rebuildPromise) {
        await this._rebuildPromise;
        if (!force && this._statesLoaded) return;
        force = false;
        continue;
      }
      if (!force && this._statesLoaded) return;

      const targetVersion = this._statesVersion;
      const task = (async () => {
        try {
          if (!this._userEmb) {
            const [u] = await this._encodeInternal(["User"]);
            this._userEmb = u.embedding;
          }
          await this._rebuildStatesAtomic(targetVersion);
        } catch (err) {
          this._statesLoaded = false;
          throw err;
        }
      })().finally(() => {
        if (this._rebuildPromise === task) {
          this._rebuildPromise = null;
        }
      });

      this._rebuildPromise = task;
      await task;
      if (this._statesVersion === targetVersion && this._statesLoaded) return;
      force = false;
    }
  }

  async _ensureStatesLoadedInternal() {
    if (this._statesLoaded) return;
    await this._runSingleFlightRebuild({ force: false });
  }

  async ensureCoreLoaded() {
    this._assertOpen();
    await this._withCoreLease(async () => {}, { ensureStates: true });
    return this;
  }

  /**
   * Mark derived in-memory states (feel grid, expand state, style state, privacy cache)
   * stale so the next operation rebuilds them from the backing store.
   */
  invalidateStates() {
    this._assertOpen();
    this._statesVersion++;
    this._statesLoaded = false;
  }

  /**
   * Explicitly rebuild derived in-memory states from the backing store.
   * Useful when a host app mutates rows directly through its own DB adapter.
   */
  async refresh() {
    return this._enqueueMutation(() =>
      this._withCoreLease(
        async () => {
          this._statesVersion++;
          await this._runSingleFlightRebuild({ force: true });
          return {
            trackedFeels: this.impressionsMap.size,
            styleTurns: this.styleTurnCount
          };
        },
        { ensureStates: false, allowClosing: true }
      )
    );
  }

  async init() {
    this._assertOpen();
    const alreadyReady = this.runtime._coreLoaded && this._statesLoaded;
    const t0 = performance.now();
    await this.ensureCoreLoaded();

    if (this.config.loading === "eager") {
      if (this.config.rerank !== "off") await this.ensureRerankerLoaded();
      if (this.config.verify !== "off") await this.ensureVerifierLoaded();
    }

    if (!alreadyReady) {
      this.coldStartMs = performance.now() - t0;
    }
    return this;
  }

  /**
   * Evict heavy lazy specialists (`zivie-rerank-1`, `zivie-verify-1`) while keeping
   * the ~39 MiB core models warm. Waits for any active specialist inference and
   * pending idle-timer releases to finish first.
   */
  async unloadSpecialists() {
    this._assertOpen();
    return this.runtime.unloadSpecialists();
  }

  /**
   * Release all ONNX Runtime sessions (core + specialists) to reclaim native memory
   * under memory pressure. Waits for active operations to complete before releasing
   * sessions. In-memory states and the store stay intact; subsequent calls reload
   * core sessions transparently unless `close()` / `dispose()` was called.
   */
  async unloadAll() {
    this._assertOpen();
    return this.runtime.unloadAll();
  }

  async _closeForRuntimeDispose() {
    return this.close({ closeStore: this._ownsStore, _fromRuntimeDispose: true });
  }

  /**
   * Drain accepted mutations and active operations on this instance, release JS
   * caches, and (when owning a private runtime) release ONNX sessions. Shared
   * `MemoryRuntime` instances passed via `{ runtime }` are left active for other
   * attached instances. Host-provided `store` instances are left open by default
   * unless `{ closeStore: true }` is passed.
   */
  async close({ closeStore = this._ownsStore, _fromRuntimeDispose = false } = {}) {
    this._closing = true;
    try {
      if (!this._closePromise) {
        const task = (async () => {
          // 1. Drain already-accepted queued mutations while sessions remain usable
          await this._mutationTail;
          // 2. Drain any in-flight reads/encodes/specialists started on this instance
          await this._waitForProjectOpsIdle();
          // 3. Mark instance disposed and detach from runtime
          this._disposed = true;
          this._runtime._detachClient(this);
          // 4. Only dispose runtime if owned privately by this instance
          if (this._ownsRuntime && !_fromRuntimeDispose) {
            await this._runtime.dispose();
          }
          // 5. Release per-instance JS caches
          this._entityEmbCache.clear();
          this.impressionsMap.clear();
          this._feelBaselines.clear();
          this.feelGrid.reset();
          this._privacyByScope.clear();
          this._resetStates();
          this._statesLoaded = false;
        })();
        this._closePromise = task;
      }
      await this._closePromise;
    } finally {
      this._disposed = true;
      if (closeStore && !this._storeClosed && typeof this.store?.close === "function") {
        if (!this._storeClosePromise) {
          const closeTask = Promise.resolve()
            .then(() => this.store.close())
            .then(() => {
              this._storeClosed = true;
            })
            .finally(() => {
              if (this._storeClosePromise === closeTask) {
                this._storeClosePromise = null;
              }
            });
          this._storeClosePromise = closeTask;
        }
        await this._storeClosePromise;
      }
    }
  }

  async dispose(opts) {
    return this.close(opts);
  }

  async ensureRerankerLoaded() {
    this._assertOpen();
    return this.runtime.ensureRerankerLoaded();
  }

  async ensureVerifierLoaded() {
    this._assertOpen();
    return this.runtime.ensureVerifierLoaded();
  }

  async _encodeInternal(texts, maxLen = 160) {
    if (!texts.length) return [];
    const sess = this.senseSess;
    if (!sess) {
      throw new Error("zivie-sense-1 session is not loaded.");
    }
    const ort = this.ort;
    const clipped = texts.map((t) => String(t || "").slice(0, 640));
    const batch = this.wordPiece.encodeBatch(clipped, maxLen);
    const outs = await sess.run({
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

  async encode(texts, maxLen = 160) {
    this._assertOpen();
    if (!texts.length) return [];
    return this._withCoreLease(() => this._encodeInternal(texts, maxLen), { ensureStates: false });
  }

  async _stepStyleInto(target, texts, embeddings) {
    const L = embeddings.length;
    if (L === 0) return;
    const ort = this.ort;
    const chSem = new Float32Array(L * 384);
    const chSty = new Float32Array(L * STYLO_DIM);
    for (let i = 0; i < L; i++) {
      chSem.set(embeddings[i], i * 384);
      const st = extractStylometrics(texts[i]);
      chSty.set(st, i * STYLO_DIM);
      if (target.styleTurnCount === 0) {
        target.slowStylo.set(st);
        target.fastStylo.set(st);
      } else {
        for (let d = 0; d < STYLO_DIM; d++) {
          target.slowStylo[d] = 0.89 * target.slowStylo[d] + 0.11 * st[d];
          target.fastStylo[d] = 0.49 * target.fastStylo[d] + 0.51 * st[d];
        }
      }
      target.styleTurnCount++;
    }
    if (this.tasteStepSess) {
      const out = await this.tasteStepSess.run({
        M_slow: new ort.Tensor("float32", target.tasteMSlow, [4, 32]),
        M_fast: new ort.Tensor("float32", target.tasteMFast, [4, 32]),
        y_slow: new ort.Tensor("float32", target.tasteYSlow, [32]),
        y_fast: new ort.Tensor("float32", target.tasteYFast, [32]),
        n_eff: new ort.Tensor("float32", target.tasteNEff, [1]),
        ch_sem: new ort.Tensor("float32", chSem, [L, 384]),
        ch_sty: new ort.Tensor("float32", chSty, [L, STYLO_DIM])
      });
      target.tasteMSlow = Float32Array.from(out.next_M_slow.data);
      target.tasteMFast = Float32Array.from(out.next_M_fast.data);
      target.tasteYSlow = Float32Array.from(out.next_y_slow.data);
      target.tasteYFast = Float32Array.from(out.next_y_fast.data);
      target.tasteNEff = Float32Array.from(out.next_n_eff.data);
    }
  }

  async _stepExpandInto(target, embeddings) {
    const L = embeddings.length;
    if (L === 0 || !this.expandStepSess) return;
    const ort = this.ort;
    const chSem = new Float32Array(L * 384);
    for (let i = 0; i < L; i++) {
      chSem.set(embeddings[i], i * 384);
    }
    const out = await this.expandStepSess.run({
      state: new ort.Tensor("float32", target.expandState, [1, 16, 384]),
      chunk: new ort.Tensor("float32", chSem, [1, L, 384])
    });
    target.expandState = Float32Array.from(out.next_state.data);
  }

  async _stepStyleAndExpand(texts, embeddings, { isUserDialogue = false } = {}) {
    if (embeddings.length === 0) return;
    if (isUserDialogue) {
      await this._stepStyleInto(this, texts, embeddings);
    }
    await this._stepExpandInto(this, embeddings);
  }

  async _imprintFeelInto(
    { grid, impressionsMap, feelBaselines, privacyByScope },
    {
      speaker = "User",
      target,
      valence,
      cue = "",
      persist = true,
      sessionId = "",
      scope = "",
      meta = {},
      createdAt = ""
    }
  ) {
    const normScope = normalizeScope(scope);
    const normMeta = cloneJsonMeta(meta);
    const policy = getPrivacySetsForScope(privacyByScope, normScope);
    if (
      textMatchesPrivacy(speaker, policy) ||
      textMatchesPrivacy(target, policy) ||
      textMatchesPrivacy(cue, policy) ||
      textMatchesPrivacy(sessionId, policy) ||
      metaMatchesPrivacy(normMeta, policy)
    ) {
      return false;
    }

    let ts;
    if (persist) {
      ts = normalizeTimestampIso(createdAt || new Date(), { fieldName: "createdAt" });
    } else {
      const parsedMs = parseTimestampMs(createdAt);
      ts = Number.isFinite(parsedMs) ? new Date(parsedMs).toISOString() : "";
    }

    let spEmb = this._entityEmbCache.get(speaker);
    if (!spEmb) {
      const [enc] = await this._encodeInternal([speaker]);
      spEmb = enc.embedding;
      this._entityEmbCache.set(speaker, spEmb);
    }
    let tgEmb = this._entityEmbCache.get(target);
    if (!tgEmb) {
      const [enc] = await this._encodeInternal([target]);
      tgEmb = enc.embedding;
      this._entityEmbCache.set(target, tgEmb);
    }
    const clampedValence = Math.max(-1, Math.min(1, Number(valence)));
    if (persist) {
      await this.store.insertFeelSignal({
        sessionId,
        speaker,
        target,
        valence: clampedValence,
        cue,
        scope: normScope,
        meta: cloneJsonMeta(normMeta),
        createdAt: ts
      });
    }
    const y9 = new Float32Array(9);
    y9[8] = clampedValence;
    const beforeRead = grid.read(spEmb, tgEmb);
    const pairKey = feelPairKey(speaker, target);
    // Capture neutral baseline ONCE per (speaker, target) before any scope imprints that pair.
    if (!feelBaselines.has(pairKey)) {
      feelBaselines.set(pairKey, beforeRead.valence);
    }
    const baseline = feelBaselines.get(pairKey);

    const imprintRes = grid.imprint(spEmb, tgEmb, y9, 0.92);
    const afterRead = grid.read(spEmb, tgEmb);

    // Key impressions by case-preserving (scope, speaker, target) so cues, metadata,
    // and dial history stay isolated per scope without colliding on case.
    const key = impressionKey(normScope, speaker, target);
    const prev = impressionsMap.get(key);
    const netAfter = Math.max(-1, Math.min(1, afterRead.valence - baseline));
    const history = prev?.history ? [...prev.history] : [];
    history.push({
      at: ts,
      sessionId: String(sessionId || ""),
      valence: Number(clampedValence.toFixed(3)),
      gridValence: Number(netAfter.toFixed(3)),
      rawValence: Number(afterRead.valence.toFixed(3)),
      cue: String(cue || ""),
      theta: Number((imprintRes.theta ?? 0).toFixed(4)),
      scope: normScope,
      meta: cloneJsonMeta(normMeta)
    });
    if (history.length > MAX_FEEL_HISTORY) {
      history.splice(0, history.length - MAX_FEEL_HISTORY);
    }
    impressionsMap.set(key, {
      speaker,
      target,
      spEmb,
      tgEmb,
      count: (prev?.count ?? 0) + 1,
      cue: cue || prev?.cue || "",
      baseline,
      scope: normScope,
      meta: Object.keys(normMeta).length > 0 ? cloneJsonMeta(normMeta) : cloneJsonMeta(prev?.meta || {}),
      lastUpdatedAt: ts,
      history
    });
    return true;
  }

  async _imprintFeel(sig) {
    return this._imprintFeelInto(
      {
        grid: this.feelGrid,
        impressionsMap: this.impressionsMap,
        feelBaselines: this._feelBaselines,
        privacyByScope: this._privacyByScope
      },
      sig
    );
  }

  async _rebuildStatesAtomic(targetVersion) {
    const staging = createEmptyDerivedBuffers();
    const stagingGrid = this.feelGrid.cloneEmpty();
    const stagingImpressions = new Map();
    const stagingBaselines = new Map();

    // 1. Load active memories FIRST to establish authoritative per-scope privacy policy
    const loadedMemsRaw = await this.store.loadMemories({ activeOnly: true });
    const rawMems = (Array.isArray(loadedMemsRaw) ? loadedMemsRaw : [])
      .filter(isObjectRecord)
      .map(normalizeMemoryRecord)
      .filter((m) => m.isActive);
    const stagingPrivacyByScope = buildPrivacyIndexByScope(rawMems);

    const publicMems = rawMems.filter(
      (m) =>
        m.embedding.length === 384 && !memoryMatchesPrivacy(m, getPrivacySetsForScope(stagingPrivacyByScope, m.scope))
    );

    const loadedTurnsRaw = await this.store.loadStyleTurns();
    const styleTurns = (Array.isArray(loadedTurnsRaw) ? loadedTurnsRaw : [])
      .filter(isObjectRecord)
      .map(normalizeStyleTurnRecord)
      .filter(
        (t) =>
          t.embedding.length === 384 &&
          !textMatchesPrivacy(t.text, getPrivacySetsForScope(stagingPrivacyByScope, t.scope))
      );

    // 2. Replay style state over non-private user turns
    for (let i = 0; i < styleTurns.length; i += 24) {
      const sl = styleTurns.slice(i, i + 24);
      if (sl.length) {
        await this._stepStyleInto(
          staging,
          sl.map((t) => t.text),
          sl.map((t) => t.embedding)
        );
      }
    }

    // 3. Replay associative expansion in chronological order across turns and memories
    const expandEvents = [
      ...styleTurns.map((t, idx) => ({
        ts: parseTimestampMs(t.createdAt),
        kindOrder: 0,
        idx,
        embedding: t.embedding
      })),
      ...publicMems.map((m, idx) => ({
        ts: parseTimestampMs(m.createdAt),
        kindOrder: 1,
        idx,
        embedding: m.embedding
      }))
    ];
    expandEvents.sort((a, b) => {
      const ta = Number.isFinite(a.ts) ? a.ts : 0;
      const tb = Number.isFinite(b.ts) ? b.ts : 0;
      if (ta !== tb) return ta - tb;
      if (a.kindOrder !== b.kindOrder) return a.kindOrder - b.kindOrder;
      return a.idx - b.idx;
    });
    for (let i = 0; i < expandEvents.length; i += 24) {
      const sl = expandEvents.slice(i, i + 24);
      if (sl.length) {
        await this._stepExpandInto(
          staging,
          sl.map((e) => e.embedding)
        );
      }
    }

    // 4. Replay non-private feel signals into the staging 36 KiB FeelGrid
    // Yield periodically to keep host HTTP/SSE event loops responsive on large histories.
    const loadedSignalsRaw = await this.store.loadFeelSignals();
    const signals = (Array.isArray(loadedSignalsRaw) ? loadedSignalsRaw : [])
      .filter(isObjectRecord)
      .map(normalizeFeelSignalRecord);
    for (let i = 0; i < signals.length; i++) {
      const sig = signals[i];
      if (!sig.target || !Number.isFinite(sig.valence)) continue;
      await this._imprintFeelInto(
        {
          grid: stagingGrid,
          impressionsMap: stagingImpressions,
          feelBaselines: stagingBaselines,
          privacyByScope: stagingPrivacyByScope
        },
        {
          speaker: sig.speaker,
          target: sig.target,
          valence: sig.valence,
          cue: sig.cue,
          sessionId: sig.sessionId,
          scope: sig.scope,
          meta: sig.meta,
          createdAt: sig.createdAt,
          persist: false
        }
      );
      if ((i + 1) % 32 === 0) {
        await new Promise((r) => setImmediate(r));
      }
    }

    // 5. Publish all rebuilt state atomically (copying holoM/holoS in place so
    // `mem.feelGrid` object identity remains stable for host references).
    this.tasteMSlow = staging.tasteMSlow;
    this.tasteMFast = staging.tasteMFast;
    this.tasteYSlow = staging.tasteYSlow;
    this.tasteYFast = staging.tasteYFast;
    this.tasteNEff = staging.tasteNEff;
    this.expandState = staging.expandState;
    this.slowStylo = staging.slowStylo;
    this.fastStylo = staging.fastStylo;
    this.styleTurnCount = staging.styleTurnCount;
    this.feelGrid.holoM.set(stagingGrid.holoM);
    this.feelGrid.holoS.set(stagingGrid.holoS);
    this.impressionsMap = stagingImpressions;
    this._feelBaselines = stagingBaselines;
    this._privacyByScope = stagingPrivacyByScope;
    this._statesLoaded = this._statesVersion === targetVersion;
  }

  async rebuildStates() {
    return this._enqueueMutation(() =>
      this._withCoreLease(
        async () => {
          this._statesVersion++;
          await this._runSingleFlightRebuild({ force: true });
        },
        { ensureStates: false, allowClosing: true }
      )
    );
  }

  /**
   * Save distilled memories, decoded feel signals, optional session pointer, and user turns.
   * Serialized through the engine mutation queue to prevent concurrent ID collisions or
   * state interleaving.
   */
  async save({
    memories = [],
    feels = [],
    vibes = [],
    session = "",
    summary = "",
    transcriptPath = "",
    userTurns = [],
    scope = "",
    meta = {}
  } = {}) {
    this._assertOpen();
    // Pre-validate and canonicalize ALL inputs BEFORE mutating storage so bad inputs
    // (e.g. BigInt/circular meta, invalid timestamps, duplicate explicit IDs) fail atomically.
    const now = new Date().toISOString();
    const defaultScope = normalizeScope(scope);
    const defaultMeta = cloneJsonMeta(meta);

    const preparedMemories = [];
    const reservedExplicitIds = new Set();
    for (const raw of Array.isArray(memories) ? memories : []) {
      const fact = String(raw?.fact || raw?.text || "").trim();
      if (!fact) continue;
      const kind =
        String(raw?.kind || "fact")
          .trim()
          .toLowerCase() || "fact";
      const entity = String(raw?.entity || "general").trim() || "general";
      const itemScope = raw?.scope !== undefined ? normalizeScope(raw.scope) : defaultScope;
      const itemMeta = raw?.meta !== undefined ? cloneJsonMeta(raw.meta) : cloneJsonMeta(defaultMeta);
      const createdAt =
        raw?.createdAt !== undefined && raw?.createdAt !== ""
          ? normalizeTimestampIso(raw.createdAt, { fieldName: "createdAt" })
          : now;
      const supersedes = Array.isArray(raw?.supersedes) ? raw.supersedes.map(String) : [];
      const explicitId = raw?.id ? String(raw.id) : null;
      if (explicitId) {
        if (reservedExplicitIds.has(explicitId)) {
          throw new Error(`Duplicate explicit memory ID '${explicitId}' in save() batch.`);
        }
        reservedExplicitIds.add(explicitId);
      }
      const allowCrossScopeSupersedes = Boolean(raw?.allowCrossScopeSupersedes);
      const isBoundary = isBoundaryMemory(kind, fact);
      const isPrivacyBlock = isPrivacyMemory(kind, fact);
      preparedMemories.push({
        explicitId,
        kind,
        entity,
        fact,
        itemScope,
        itemMeta,
        createdAt,
        supersedes,
        allowCrossScopeSupersedes,
        isBoundary,
        isPrivacyBlock
      });
    }

    const incomingFeels = [...(Array.isArray(feels) ? feels : []), ...(Array.isArray(vibes) ? vibes : [])];
    const preparedFeels = [];
    for (const f of incomingFeels) {
      const target = String(f?.target || "").trim();
      if (!target) continue;
      const valence = Number(f?.valence ?? 0);
      if (!Number.isFinite(valence)) continue;
      const clampedValence = Math.max(-1, Math.min(1, valence));
      const speaker = String(f?.speaker || "User").trim() || "User";
      const cue = String(f?.cue || "").trim();
      const itemScope = f?.scope !== undefined ? normalizeScope(f.scope) : defaultScope;
      const itemMeta = f?.meta !== undefined ? cloneJsonMeta(f.meta) : cloneJsonMeta(defaultMeta);
      const createdAt =
        f?.createdAt !== undefined && f?.createdAt !== ""
          ? normalizeTimestampIso(f.createdAt, { fieldName: "createdAt" })
          : now;
      preparedFeels.push({
        speaker,
        target,
        valence: clampedValence,
        cue,
        itemScope,
        itemMeta,
        createdAt
      });
    }

    const cleanTurns = (Array.isArray(userTurns) ? userTurns : []).map((t) => String(t || "").trim()).filter(Boolean);

    return this._enqueueMutation(() =>
      this._withCoreLease(
        async () => {
          const startStatesVersion = this._statesVersion;
          const loadedActiveRaw = await this.store.loadMemories({ activeOnly: true });
          const active = (Array.isArray(loadedActiveRaw) ? loadedActiveRaw : [])
            .filter(isObjectRecord)
            .map(normalizeMemoryRecord)
            .filter((m) => m.isActive);
          this._updatePrivacyCache(active);

          // Hoist explicit-ID privacy/scope safety checks across BOTH active and inactive rows
          // BEFORE any write commits!
          if (reservedExplicitIds.size > 0) {
            const allRowsRaw = await this.store.loadMemories({ activeOnly: false });
            const allById = new Map(
              (Array.isArray(allRowsRaw) ? allRowsRaw : [])
                .filter(isObjectRecord)
                .map(normalizeMemoryRecord)
                .map((m) => [m.id, m])
            );
            for (const item of preparedMemories) {
              if (!item.explicitId) continue;
              const existing = allById.get(item.explicitId);
              if (!existing) continue;
              if (existing.isPrivacyBlock && (!item.isPrivacyBlock || existing.scope !== item.itemScope)) {
                throw new Error(
                  `Cannot overwrite privacy block '${item.explicitId}' with a non-private or differently scoped memory.`
                );
              }
              if (!item.allowCrossScopeSupersedes && existing.scope !== item.itemScope) {
                throw new Error(
                  `Cannot move memory '${item.explicitId}' across scopes ('${existing.scope}' -> '${item.itemScope}') without allowCrossScopeSupersedes.`
                );
              }
            }
          }

          const normMap = new Map(active.map((m) => [m.id, normalizedFact(m.fact)]));
          const savedMemories = [];
          const savedPublicForSummary = [];
          const skippedDuplicates = [];
          let needsRebuild = false;

          try {
            for (const item of preparedMemories) {
              const key = normalizedFact(item.fact);
              const activeById = new Map(active.map((m) => [m.id, m]));

              // Enforce safe supersedes: never allow non-private or cross-scope supersession of privacy blocks,
              // and restrict ordinary supersession to matching scope unless explicitly opted in.
              const validSupersedes = item.supersedes.filter((oldId) => {
                const target = activeById.get(oldId);
                if (!target) return true;
                if (target.isPrivacyBlock && (!item.isPrivacyBlock || target.scope !== item.itemScope)) {
                  return false;
                }
                if (!item.allowCrossScopeSupersedes && target.scope !== item.itemScope) {
                  return false;
                }
                return true;
              });

              const peers = active.filter(
                (m) =>
                  Boolean(m.isPrivacyBlock) === item.isPrivacyBlock &&
                  normalizeScope(m.scope) === item.itemScope &&
                  !validSupersedes.includes(m.id) &&
                  m.id !== item.explicitId
              );

              // Privacy blocks dedup on (scope, entity, normalizedFact) and never run semantic >= 0.90 dedup.
              if (item.isPrivacyBlock) {
                const entityLow = item.entity.toLowerCase();
                if (peers.some((m) => m.entity.toLowerCase() === entityLow && normMap.get(m.id) === key)) {
                  skippedDuplicates.push(item.fact);
                  continue;
                }
              } else if (peers.some((m) => normMap.get(m.id) === key)) {
                skippedDuplicates.push(item.fact);
                continue;
              }

              const embedText = `[${item.kind} | ${item.entity}] ${item.fact}`;
              const [enc] = await this._encodeInternal([embedText]);

              if (
                !item.isPrivacyBlock &&
                peers.some((m) => m.embedding.length === 384 && dot(enc.embedding, m.embedding) >= 0.9)
              ) {
                skippedDuplicates.push(item.fact);
                continue;
              }

              const isGeneratedId = !item.explicitId;
              let record = null;
              let allocatedId = item.explicitId;

              for (let attempt = 0; attempt < MAX_ID_COLLISION_RETRIES; attempt++) {
                if (isGeneratedId) {
                  allocatedId = String(await this.store.nextMemoryId());
                  // Avoid allocating an ID reserved by an explicit ID later in this same batch
                  let skipCount = 0;
                  while (reservedExplicitIds.has(allocatedId) && skipCount < 100) {
                    allocatedId = String(await this.store.nextMemoryId());
                    skipCount++;
                  }
                  if (reservedExplicitIds.has(allocatedId)) {
                    allocatedId = `${allocatedId}-${Date.now()}-${attempt}`;
                  }
                }

                record = {
                  id: allocatedId,
                  sessionId: session,
                  kind: item.kind,
                  entity: item.entity,
                  fact: item.fact,
                  scope: item.itemScope,
                  meta: cloneJsonMeta(item.itemMeta),
                  supersedes: validSupersedes,
                  allowCrossScopeSupersedes: item.allowCrossScopeSupersedes,
                  _isGeneratedId: isGeneratedId,
                  isActive: true,
                  isBoundary: item.isBoundary,
                  isPrivacyBlock: item.isPrivacyBlock,
                  createdAt: item.createdAt,
                  embedding: enc.embedding
                };

                try {
                  await this.store.upsertMemory(record);
                  break;
                } catch (err) {
                  const isCollision =
                    isGeneratedId && /collision|unique constraint/i.test(String(err?.message || err || ""));
                  if (isCollision && attempt < MAX_ID_COLLISION_RETRIES - 1) {
                    continue;
                  }
                  throw err;
                }
              }

              const overwrittenIdx = active.findIndex((m) => m.id === record.id);
              if (overwrittenIdx >= 0) {
                needsRebuild = true;
                active.splice(overwrittenIdx, 1);
              }
              if (item.isPrivacyBlock || validSupersedes.length > 0) {
                needsRebuild = true;
              }
              for (const oldId of validSupersedes) {
                const idx = active.findIndex((m) => m.id === oldId);
                if (idx >= 0) active.splice(idx, 1);
              }
              active.push(record);
              normMap.set(record.id, key);
              if (item.isPrivacyBlock) {
                this._updatePrivacyCache(active);
              }

              // Never echo raw private facts, entities, or metadata in return payloads.
              const itemPolicy = getPrivacySetsForScope(this._privacyByScope, item.itemScope);
              const redactEcho = item.isPrivacyBlock || memoryMatchesPrivacy(record, itemPolicy);
              savedMemories.push({
                id: record.id,
                kind: item.kind,
                entity: redactEcho ? "" : item.entity,
                fact: redactEcho ? PRIVACY_MARKER : item.fact,
                scope: item.itemScope,
                meta: redactEcho ? {} : cloneJsonMeta(item.itemMeta),
                supersedes: validSupersedes
              });
              if (!redactEcho) {
                savedPublicForSummary.push(record);
              }
            }

            const savedFeels = [];
            for (const f of preparedFeels) {
              const accepted = await this._imprintFeel({
                speaker: f.speaker,
                target: f.target,
                valence: f.valence,
                cue: f.cue,
                sessionId: session,
                scope: f.itemScope,
                meta: f.itemMeta,
                createdAt: f.createdAt,
                persist: true
              });
              if (accepted) {
                savedFeels.push({
                  speaker: f.speaker,
                  target: f.target,
                  valence: f.valence,
                  cue: f.cue,
                  scope: f.itemScope,
                  meta: cloneJsonMeta(f.itemMeta)
                });
              }
            }

            // Exclude privacy-marked or private-entity turns under the scope's policy
            const defaultPolicy = getPrivacySetsForScope(this._privacyByScope, defaultScope);
            const safeTurns = cleanTurns.filter((t) => !textMatchesPrivacy(t, defaultPolicy));
            if (safeTurns.length) {
              const encodedTurns = await this._encodeInternal(safeTurns);
              for (let i = 0; i < safeTurns.length; i++) {
                await this.store.insertStyleTurn({
                  sessionId: session,
                  scope: defaultScope,
                  text: safeTurns[i],
                  createdAt: now,
                  embedding: encodedTurns[i].embedding
                });
                if (
                  this.config.localToneGuard &&
                  encodedTurns[i].writeSig >= 0.3 &&
                  Math.abs(encodedTurns[i].valence) >= 0.3 &&
                  preparedFeels.length === 0
                ) {
                  const target = session || "workspace";
                  await this._imprintFeel({
                    speaker: "User",
                    target,
                    valence: encodedTurns[i].valence,
                    cue: safeTurns[i].slice(0, 120),
                    sessionId: session,
                    scope: defaultScope,
                    meta: cloneJsonMeta(defaultMeta),
                    createdAt: now,
                    persist: true
                  });
                }
              }
              await this._stepStyleAndExpand(
                safeTurns,
                encodedTurns.map((e) => e.embedding),
                { isUserDialogue: true }
              );
            }

            // Auto-generated session summaries only draw from non-private memories in matching scope,
            // and session fields containing private text are scrubbed or suppressed.
            const scopedPublicForSummary = savedPublicForSummary.filter(
              (m) => m.scope === defaultScope && !memoryMatchesPrivacy(m, defaultPolicy)
            );
            const safeExplicitSummary = summary && !textMatchesPrivacy(summary, defaultPolicy) ? String(summary) : "";
            const sessionHasPrivateMetadata =
              textMatchesPrivacy(session, defaultPolicy) ||
              textMatchesPrivacy(transcriptPath, defaultPolicy) ||
              metaMatchesPrivacy(defaultMeta, defaultPolicy);

            let sessionRecorded = false;
            if (
              session &&
              !sessionHasPrivateMetadata &&
              (safeExplicitSummary || transcriptPath || scopedPublicForSummary.length > 0)
            ) {
              const sessionSummary =
                safeExplicitSummary ||
                scopedPublicForSummary
                  .map((m) => `[${m.entity}] ${m.fact}`)
                  .join(" ")
                  .slice(0, 600);
              const [sEnc] = await this._encodeInternal([`${session}: ${sessionSummary || session}`]);
              await this.store.upsertSession({
                id: session,
                title: "",
                summary: sessionSummary,
                transcriptPath,
                scope: defaultScope,
                meta: cloneJsonMeta(defaultMeta),
                createdAt: now,
                embedding: sEnc.embedding
              });
              sessionRecorded = true;
            }

            // If invalidateStates() or a concurrent rebuild ran while save() was awaiting I/O,
            // rebuild atomically so incremental state updates are never lost on stale buffers.
            if (needsRebuild || this._statesVersion !== startStatesVersion || this._rebuildPromise) {
              this._statesVersion++;
              await this._runSingleFlightRebuild({ force: true });
            } else if (savedPublicForSummary.length > 0) {
              const added = savedPublicForSummary.filter(
                (m) => !memoryMatchesPrivacy(m, getPrivacySetsForScope(this._privacyByScope, m.scope))
              );
              if (added.length > 0) {
                await this._stepExpandInto(
                  this,
                  added.map((m) => m.embedding)
                );
              }
            }

            return {
              savedMemories,
              skippedDuplicates: skippedDuplicates.length,
              savedFeels,
              savedVibes: savedFeels,
              recordedStyleTurns: safeTurns.length,
              sessionRecorded
            };
          } catch (err) {
            // Invalidate derived state on any error during the write phase so partial adapter writes repair cleanly.
            this._statesVersion++;
            this._statesLoaded = false;
            throw err;
          }
        },
        { allowClosing: true }
      )
    );
  }

  /**
   * Record a zero-LLM session pointer (ideal for Claude Code `PreCompact` / `SessionEnd` hooks).
   */
  async recordPointer({
    sessionId,
    title = "",
    transcriptPath = "",
    summary = "",
    userTurns = [],
    scope = "",
    meta = {}
  } = {}) {
    this._assertOpen();
    const id = sessionId || path.basename(transcriptPath || `session-${Date.now()}`, ".jsonl");
    const normTitle = String(title || "").trim() || id;
    const normScope = normalizeScope(scope);
    const normMeta = cloneJsonMeta(meta);

    return this._enqueueMutation(() =>
      this._withCoreLease(
        async () => {
          const startStatesVersion = this._statesVersion;
          const policy = getPrivacySetsForScope(this._privacyByScope, normScope);
          let extractedTurns = [...(Array.isArray(userTurns) ? userTurns : [])];
          let autoSummary = String(summary || "");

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
                // Check privacy on the FULL turn text BEFORE truncating to 500 chars
                // so a late [PRIVACY REDACT] marker can never be sliced off.
                if (txt.length >= 12 && !txt.startsWith("<") && !textMatchesPrivacy(txt, policy)) {
                  extractedTurns.push(txt.slice(0, 500));
                }
              } catch {
                // Skip malformed JSONL lines in transcript files.
              }
            }
            extractedTurns = extractedTurns.slice(-12);
          }

          // Enforce privacy filter before persisting turns or auto-summaries
          const safeTurns = extractedTurns
            .map((t) => String(t || "").trim())
            .filter((t) => t && !textMatchesPrivacy(t, policy));

          if (!autoSummary && safeTurns.length) {
            autoSummary = safeTurns.slice(-4).join(" | ").slice(0, 600);
          }
          const safeSummary = textMatchesPrivacy(autoSummary, policy) ? "" : autoSummary;
          const titleIsPrivate = textMatchesPrivacy(normTitle, policy);
          const safeTitle = titleIsPrivate ? "session" : normTitle;
          const idOrPathOrMetaPrivate =
            textMatchesPrivacy(id, policy) ||
            textMatchesPrivacy(transcriptPath, policy) ||
            metaMatchesPrivacy(normMeta, policy);

          const now = new Date().toISOString();
          try {
            let recordedSession = false;
            if (!idOrPathOrMetaPrivate && (safeSummary || transcriptPath || !titleIsPrivate)) {
              const [enc] = await this._encodeInternal([`${safeTitle}: ${safeSummary || safeTitle}`]);
              await this.store.upsertSession({
                id,
                title: safeTitle,
                summary: safeSummary,
                transcriptPath,
                scope: normScope,
                meta: cloneJsonMeta(normMeta),
                createdAt: now,
                embedding: enc.embedding
              });
              recordedSession = true;
            }

            if (safeTurns.length) {
              const encTurns = await this._encodeInternal(safeTurns);
              for (let i = 0; i < safeTurns.length; i++) {
                await this.store.insertStyleTurn({
                  sessionId: idOrPathOrMetaPrivate ? "" : id,
                  scope: normScope,
                  text: safeTurns[i],
                  createdAt: now,
                  embedding: encTurns[i].embedding
                });
              }
              await this._stepStyleAndExpand(
                safeTurns,
                encTurns.map((e) => e.embedding),
                { isUserDialogue: true }
              );
            }

            if (this._statesVersion !== startStatesVersion || this._rebuildPromise) {
              this._statesVersion++;
              await this._runSingleFlightRebuild({ force: true });
            }

            return {
              sessionId: idOrPathOrMetaPrivate ? "" : id,
              title: safeTitle,
              scope: normScope,
              meta: idOrPathOrMetaPrivate ? {} : cloneJsonMeta(normMeta),
              transcriptPath: idOrPathOrMetaPrivate ? "" : transcriptPath,
              summary: safeSummary.slice(0, 160),
              userTurnsIndexed: safeTurns.length,
              sessionRecorded: recordedSession
            };
          } catch (err) {
            this._statesVersion++;
            this._statesLoaded = false;
            throw err;
          }
        },
        { allowClosing: true }
      )
    );
  }

  async _rerankInternal(query, docs, { allowClosing = false, nestedInCore = false } = {}) {
    if (!docs.length) return { executed: false, scores: [] };
    const leased = await this._withSpecialistLease(
      "rerank",
      async (sess, tokenizer) => {
        if (!tokenizer) return null;
        const ort = this.ort;
        const order = docs.map((_, i) => i).sort((a, b) => docs[a].length - docs[b].length);
        const scores = new Array(docs.length).fill(-10.0);
        const bs = 4;
        for (let start = 0; start < order.length; start += bs) {
          const idxs = order.slice(start, start + bs);
          const slice = idxs.map((i) => docs[i]);
          const batch = tokenizer.encodePairBatch(query, slice, 512);
          const outs = await sess.run({
            input_ids: new ort.Tensor("int64", batch.inputIds, [batch.batchSize, batch.seqLen]),
            attention_mask: new ort.Tensor("int64", batch.attentionMask, [batch.batchSize, batch.seqLen])
          });
          const logits = outs.logits.data;
          for (let j = 0; j < idxs.length; j++) {
            scores[idxs[j]] = Number(logits[j]);
          }
        }
        return scores;
      },
      { allowClosing, nestedInCore }
    );
    if (!leased.loaded || !Array.isArray(leased.value)) {
      return { executed: false, scores: docs.map(() => 0), ...(leased.error ? { error: leased.error } : {}) };
    }
    return { executed: true, scores: leased.value };
  }

  async rerank(query, docs) {
    this._assertOpen();
    if (!docs.length) return [];
    const { scores } = await this._rerankInternal(query, docs, { allowClosing: false, nestedInCore: false });
    return scores;
  }

  async _verifyInternal(query, passages, { threshold = 0.5, allowClosing = false, nestedInCore = false } = {}) {
    if (!passages.length) {
      return { available: false, sufficient: false, maxEntailProb: 0, passages: [] };
    }
    const leased = await this._withSpecialistLease(
      "verify",
      async (sess, tokenizer) => {
        if (!tokenizer) return null;
        const ort = this.ort;
        const clipped = passages.map((p) => String(p || "").slice(0, 1400));
        const perItem = new Array(clipped.length);
        const bs = 4;
        for (let start = 0; start < clipped.length; start += bs) {
          const slice = clipped.slice(start, start + bs);
          const batch = tokenizer.encodePairBatch(slice, String(query || ""), 512);
          const outs = await sess.run({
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
        const maxEntailProb = Math.max(...perItem.map((x) => x.entailProb));
        return {
          available: true,
          sufficient: maxEntailProb >= threshold,
          maxEntailProb: Number(maxEntailProb.toFixed(4)),
          passages: perItem
        };
      },
      { allowClosing, nestedInCore }
    );

    if (!leased.loaded || !leased.value) {
      return {
        available: false,
        sufficient: null,
        maxEntailProb: null,
        passages: passages.map((text, index) => ({ index, entailProb: null, logOdds: null, text })),
        ...(leased.error ? { error: leased.error } : {})
      };
    }
    return leased.value;
  }

  /**
   * Lazy NLI evidence verifier (`zivie-verify-1`, DeBERTa-v3-xsmall INT8).
   * Scores whether each candidate passage supports/entails the query or claim.
   */
  async verify(query, passages, { threshold = 0.5 } = {}) {
    this._assertOpen();
    return this._verifyInternal(query, passages, { threshold, allowClosing: false });
  }

  /**
   * Score candidate responses against the user's 448-byte `zivie-taste-1` style state.
   */
  async scoreTaste(query, candidates) {
    this._assertOpen();
    if (!candidates.length) return [];
    return this._withCoreLease(async () => {
      if (!this.tasteScorerSess) {
        return candidates.map((text, index) => ({ index, score: 0, text }));
      }
      const ort = this.ort;
      const [qEnc, ...candEncs] = await this._encodeInternal([query, ...candidates]);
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
    });
  }

  _impressionMatchesPrivacy(imp, policy) {
    if (
      textMatchesPrivacy(imp.speaker, policy) ||
      textMatchesPrivacy(imp.target, policy) ||
      textMatchesPrivacy(imp.cue, policy) ||
      metaMatchesPrivacy(imp.meta, policy)
    ) {
      return true;
    }
    return imp.history.some(
      (h) =>
        textMatchesPrivacy(h.cue, policy) ||
        textMatchesPrivacy(h.sessionId, policy) ||
        metaMatchesPrivacy(h.meta, policy)
    );
  }

  getFeels(filterTopic = "", opts = {}) {
    this._assertOpen();
    let topicStr = filterTopic;
    let options = opts;
    if (filterTopic && typeof filterTopic === "object") {
      options = filterTopic;
      topicStr = options.topic ?? "";
    }
    const { includeHistory = false, scope, since, filter } = options || {};
    if (filter !== undefined && filter !== null && typeof filter !== "function") {
      throw new TypeError("getFeels() 'filter' option must be a function.");
    }
    const scopeSet = normalizeScopeFilter(scope);
    const sinceMs = parseSinceMs(since);
    if (scopeSet && scopeSet.size === 0) return [];

    const low = String(topicStr || "")
      .trim()
      .toLowerCase();
    const list = [];
    for (const imp of this.impressionsMap.values()) {
      const impPolicy = getPrivacySetsForScope(this._privacyByScope, imp.scope);
      if (this._impressionMatchesPrivacy(imp, impPolicy)) continue;
      if (scopeSet && !scopeSet.has(imp.scope)) continue;

      const filteredHistory = sinceMs === null ? imp.history : imp.history.filter((h) => matchesSinceMs(h.at, sinceMs));
      if (sinceMs !== null && filteredHistory.length === 0) {
        continue;
      }

      // Derive filtered cue/meta strictly from eligible events when `since` is set.
      const latestItem = filteredHistory[filteredHistory.length - 1];
      const effectiveCue = sinceMs === null ? imp.cue : ([...filteredHistory].reverse().find((h) => h.cue)?.cue ?? "");
      const effectiveMeta =
        sinceMs === null
          ? imp.meta
          : ([...filteredHistory].reverse().find((h) => Object.keys(h.meta || {}).length > 0)?.meta ?? {});

      if (low && !imp.target.toLowerCase().includes(low) && !effectiveCue.toLowerCase().includes(low)) {
        continue;
      }

      const rd = this.feelGrid.read(imp.spEmb, imp.tgEmb);
      const net = Math.max(-1, Math.min(1, rd.valence - imp.baseline));
      const entry = {
        speaker: imp.speaker,
        target: imp.target,
        valence: Number(net.toFixed(3)),
        rawValence: Number(rd.valence.toFixed(3)),
        baseline: Number(imp.baseline.toFixed(3)),
        updates: sinceMs === null ? imp.count : filteredHistory.length,
        retainedUpdates: filteredHistory.length,
        cue: effectiveCue,
        scope: imp.scope,
        meta: cloneJsonMeta(effectiveMeta),
        lastUpdatedAt: latestItem ? latestItem.at : imp.lastUpdatedAt,
        activeSlots: [...rd.activeSlots]
      };
      if (includeHistory) {
        entry.history = filteredHistory.map((h) => ({ ...h, meta: cloneJsonMeta(h.meta) }));
      }
      if (filter) {
        const filterView = {
          ...entry,
          meta: cloneJsonMeta(entry.meta),
          activeSlots: [...entry.activeSlots],
          ...(entry.history ? { history: entry.history.map((h) => ({ ...h, meta: cloneJsonMeta(h.meta) })) } : {})
        };
        const keep = filter(filterView, "feel");
        if (keep && typeof keep.then === "function") {
          throw new TypeError("getFeels() is synchronous; 'filter' must not return a Promise.");
        }
        if (!keep) continue;
      }
      list.push(entry);
    }
    list.sort((a, b) => Math.abs(b.valence) - Math.abs(a.valence));
    return list;
  }

  /**
   * Return a full snapshot of the instance-wide 36 KiB feel grid plus scope-filtered
   * tracked impressions and dial history.
   */
  getFeelGridSnapshot({ includeWeights = false, includeHistory = true, threshold = 1e-4, scope, since, filter } = {}) {
    this._assertOpen();
    return {
      ...this.feelGrid.snapshot({ includeWeights, threshold }),
      impressions: this.getFeels("", { includeHistory, scope, since, filter })
    };
  }

  // Backward-compatible alias
  getVibes(filterTopic = "", opts = {}) {
    return this.getFeels(filterTopic, opts);
  }

  async forget(idOrTopic, opts = {}) {
    this._assertOpen();
    let needle = idOrTopic;
    let options = opts && typeof opts === "object" ? { ...opts } : {};
    if (idOrTopic && typeof idOrTopic === "object") {
      // Support primary single-object form `forget({ topic, scope })` / `forget({ id, scope })`
      // while safely merging `opts` if a caller passes a second argument.
      options = { ...options, ...idOrTopic };
      if (options.id !== undefined) {
        needle = String(options.id);
        options.mode = "id";
      } else if (options.topic !== undefined) {
        needle = String(options.topic);
        options.mode = "topic";
      } else {
        needle = "";
      }
    }
    return this._enqueueMutation(() =>
      this._withCoreLease(
        async () => {
          let res;
          try {
            res = await this.store.forgetByIdOrTopic(needle, options);
          } catch (err) {
            this._statesVersion++;
            this._statesLoaded = false;
            throw err;
          }
          this._statesVersion++;
          await this._runSingleFlightRebuild({ force: true });
          return res;
        },
        { ensureStates: false, allowClosing: true }
      )
    );
  }

  async _runEpisodePointer(
    question,
    qEmb,
    widenProb,
    { scope, since, scopeSet = null, sinceMs = null, filter = null, privacyByScope = this._privacyByScope } = {}
  ) {
    const loadedSessionsRaw = await this.store.loadSessions({ scope, since });
    const rawSessions = (Array.isArray(loadedSessionsRaw) ? loadedSessionsRaw : [])
      .filter(isObjectRecord)
      .map(normalizeSessionRecord);
    const sessions = [];
    for (const s of rawSessions) {
      if (s.embedding.length !== 384) continue;
      const policy = getPrivacySetsForScope(privacyByScope, s.scope);
      if (
        textMatchesPrivacy(s.id, policy) ||
        textMatchesPrivacy(s.title, policy) ||
        textMatchesPrivacy(s.summary, policy) ||
        textMatchesPrivacy(s.transcriptPath, policy) ||
        metaMatchesPrivacy(s.meta, policy)
      ) {
        continue;
      }
      if (scopeSet && !scopeSet.has(s.scope)) continue;
      if (sinceMs !== null && !matchesSinceMs(s.createdAt, sinceMs)) continue;
      if (filter) {
        const view = {
          id: s.id,
          title: s.title,
          summary: s.summary,
          transcriptPath: s.transcriptPath,
          scope: s.scope,
          meta: cloneJsonMeta(s.meta),
          createdAt: s.createdAt
        };
        if (!(await filter(view, "session"))) continue;
      }
      sessions.push(s);
    }

    const T = sessions.length;
    if (T === 0) {
      return { pointed: null, window: [], topCos: 0, topBm25: 0, usedModel: false, sessionsEvaluated: 0 };
    }

    const texts = sessions.map((s) => `${s.title} ${s.summary}`);
    const bmRaw = simpleBM25(question, texts);
    const bmMax = Math.max(0, ...bmRaw);
    const bmNorm = bmMax > 0 ? bmRaw.map((v) => v / (bmMax + 1e-6)) : bmRaw;
    const cosArr = sessions.map((s) => dot(s.embedding, qEmb));
    const topCos = Math.max(...cosArr);

    let anchor = 0;
    let usedModel = false;
    if (this.episodeSess && T >= 5) {
      usedModel = true;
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

    const toPointer = (s) => ({
      id: s.id,
      title: s.title,
      summary: s.summary,
      transcriptPath: s.transcriptPath,
      scope: s.scope,
      meta: cloneJsonMeta(s.meta),
      createdAt: s.createdAt
    });

    const window = [];
    if (widenProb >= 0.35) {
      for (let i = Math.max(0, anchor - 1); i <= Math.min(T - 1, anchor + 1); i++) {
        window.push(toPointer(sessions[i]));
      }
    }

    return {
      pointed: toPointer(sessions[anchor]),
      window,
      topCos,
      topBm25: bmMax,
      usedModel,
      sessionsEvaluated: T
    };
  }

  async _runLookupGate(question, qEmb, topCandidates, epTopCos, epTopBm25) {
    const valid = topCandidates.filter((c) => c.embedding && c.embedding.length === 384);
    if (!this.lookupSess || valid.length === 0) return 0;
    const ort = this.ort;
    const K = valid.length;
    const cEmbs = new Float32Array(K * 384);
    const cCos = new Float32Array(K);
    for (let i = 0; i < K; i++) {
      cEmbs.set(valid[i].embedding, i * 384);
      cCos[i] = valid[i].directCos;
    }
    const texts = valid.map((c) => `[${c.entity}] ${c.fact}`);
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
   * 2. Check explicit `[PRIVACY REDACT]` / `kind: "private"` blocks (always enforced before host filters)
   * 3. Hybrid FTS5 + cosine + `zivie-expand-1` associative expansion
   * 4. `zivie-episode-1` session pointer + `zivie-lookup-1` missing-detail gate
   * 5. Optional lazy `zivie-rerank-1` (149M) when configured (`always`, or `auto` on broad/uncertain queries)
   * 6. Optional lazy `zivie-verify-1` (NLI) when configured (`always`, or `auto` on uncertain matches)
   * 7. Attach matching 36 KiB `zivie-feel-1` topic impressions + 448 B `zivie-taste-1` style cues + structured `trace`
   */
  async recall(
    question,
    { limit, rerank: rerankOverride, verify: verifyOverride, scope, kinds, since, filter, onStage } = {}
  ) {
    this._assertOpen();
    if (filter !== undefined && filter !== null && typeof filter !== "function") {
      throw new TypeError("recall() 'filter' option must be a function.");
    }
    if (onStage !== undefined && onStage !== null && typeof onStage !== "function") {
      throw new TypeError("recall() 'onStage' option must be a function.");
    }
    const scopeSet = normalizeScopeFilter(scope);
    const kindsSet = normalizeKindsFilter(kinds);
    const sinceMs = parseSinceMs(since);

    const t0 = performance.now();
    const emitStage = (stage, phase, extra = {}) => {
      if (!onStage) return;
      try {
        onStage({ stage, phase, elapsedMs: roundMs(performance.now() - t0), ...extra });
      } catch {
        // Diagnostic UI listeners must not abort recall or leak leases.
      }
    };

    const tLoad0 = performance.now();
    emitStage("load", "start");

    return this._withCoreLease(async () => {
      const loadMs = roundMs(performance.now() - tLoad0);
      emitStage("load", "end", { ms: loadMs });

      const ort = this.ort;

      const tSense0 = performance.now();
      emitStage("sense", "start");
      const [qEnc] = await this._encodeInternal([question]);
      const qEmb = qEnc.embedding;
      const senseMs = roundMs(performance.now() - tSense0);
      emitStage("sense", "end", { ms: senseMs });

      // Privacy redaction check runs BEFORE host kinds/since/filter so filters can never bypass privacy blocks.
      const tPriv0 = performance.now();
      emitStage("privacy", "start");
      let privacyBlocks;
      let rawCandidates;
      const hasFilterOpts = scopeSet !== null || kindsSet !== null || sinceMs !== null;

      if (hasFilterOpts && typeof this.store.loadPrivacyBlocks === "function") {
        const privacyScope = scopeSet ? [...new Set(["", ...scopeSet])] : undefined;
        // Use allSettled so a sibling read can never outlive the core lease on failure.
        const [blocksRes, candsRes] = await Promise.allSettled([
          Promise.resolve().then(() => this.store.loadPrivacyBlocks({ scope: privacyScope })),
          Promise.resolve().then(() => this.store.loadMemories({ activeOnly: true, scope, kinds, since }))
        ]);
        if (blocksRes.status === "rejected") throw blocksRes.reason;
        if (candsRes.status === "rejected") throw candsRes.reason;

        const blocksRaw = blocksRes.value;
        const candsRaw = candsRes.value;
        if (Array.isArray(blocksRaw)) {
          privacyBlocks = blocksRaw
            .filter(isObjectRecord)
            .map(normalizeMemoryRecord)
            .filter((m) => m.isActive && m.isPrivacyBlock && (!scopeSet || m.scope === "" || scopeSet.has(m.scope)));
          rawCandidates = (Array.isArray(candsRaw) ? candsRaw : [])
            .filter(isObjectRecord)
            .map(normalizeMemoryRecord)
            .filter((m) => m.isActive);
          const seenBlockIds = new Set(privacyBlocks.map((b) => b.id));
          for (const m of rawCandidates) {
            if (m.isPrivacyBlock && (!scopeSet || m.scope === "" || scopeSet.has(m.scope)) && !seenBlockIds.has(m.id)) {
              privacyBlocks.push(m);
              seenBlockIds.add(m.id);
            }
          }
        } else {
          // Malformed adapter response: fall back to authoritative unfiltered active read.
          const allActiveRaw = await this.store.loadMemories({ activeOnly: true });
          const allActive = (Array.isArray(allActiveRaw) ? allActiveRaw : [])
            .filter(isObjectRecord)
            .map(normalizeMemoryRecord)
            .filter((m) => m.isActive);
          privacyBlocks = allActive.filter(
            (m) => m.isPrivacyBlock && (!scopeSet || m.scope === "" || scopeSet.has(m.scope))
          );
          rawCandidates = allActive;
        }
      } else {
        const allActiveRaw = await this.store.loadMemories({ activeOnly: true });
        const allActive = (Array.isArray(allActiveRaw) ? allActiveRaw : [])
          .filter(isObjectRecord)
          .map(normalizeMemoryRecord)
          .filter((m) => m.isActive);
        privacyBlocks = allActive.filter(
          (m) => m.isPrivacyBlock && (!scopeSet || m.scope === "" || scopeSet.has(m.scope))
        );
        rawCandidates = allActive;
      }

      const recallPrivacyByScope = buildPrivacyIndexByScope(privacyBlocks);
      const triggeredBoundaries = privacyBlocks.filter((b) => {
        const entityHit = entityMatchesText(b.entity, question);
        const embHit = b.embedding.length === 384 && dot(qEmb, b.embedding) >= 0.7;
        return entityHit || embHit;
      });
      const privacyMs = roundMs(performance.now() - tPriv0);
      emitStage("privacy", "end", { ms: privacyMs, triggered: triggeredBoundaries.length });

      const filterSummary = {
        scope: scopeSet ? [...scopeSet] : null,
        kinds: kindsSet ? [...kindsSet] : null,
        since: sinceMs !== null ? new Date(sinceMs).toISOString() : null,
        hasCustomFilter: Boolean(filter)
      };

      if (triggeredBoundaries.length > 0) {
        const totalMs = roundMs(performance.now() - t0);
        return {
          question,
          guarded: true,
          // Return opaque boundary references only: never echo private facts, entities, or metadata.
          boundariesTriggered: triggeredBoundaries.map((b) => ({
            id: b.id,
            reason: "privacy_redacted"
          })),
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
          timingsMs: { total: totalMs, load: loadMs, sense: senseMs, privacy: privacyMs },
          trace: {
            guarded: true,
            isPatternQuery: false,
            filters: filterSummary,
            candidates: {
              loaded: rawCandidates.length,
              afterPrivacy: 0,
              afterFilter: 0,
              ftsHits: 0,
              eligibleFtsHits: 0,
              rerankShortlist: 0,
              returned: 0
            },
            stages: {
              load: { ran: loadMs > 0, ms: loadMs },
              sense: {
                ran: true,
                ms: senseMs,
                lookupProb: Number(qEnc.lookupProb.toFixed(3)),
                widenProb: Number(qEnc.widenProb.toFixed(3)),
                valence: Number(qEnc.valence.toFixed(3)),
                writeSig: Number(qEnc.writeSig.toFixed(3))
              },
              privacy: {
                ran: true,
                ms: privacyMs,
                blocksChecked: privacyBlocks.length,
                triggered: triggeredBoundaries.length
              },
              expand: { ran: false, ms: 0 },
              fts: { ran: false, ms: 0, hits: 0, eligibleHits: 0 },
              episode: { ran: false, ms: 0, usedModel: false, sessionsEvaluated: 0, topCos: 0, topBm25: 0 },
              lookup: { ran: false, ms: 0, prob: 0 },
              rerank: {
                attempted: false,
                ran: false,
                applied: false,
                mode: rerankOverride ?? this.config.rerank,
                ms: 0,
                shortlist: 0
              },
              verify: {
                ran: false,
                mode: verifyOverride ?? this.config.verify,
                ms: 0,
                sufficient: null,
                maxEntailProb: null
              },
              feel: { ran: false, ms: 0, trackedImpressions: this.impressionsMap.size, matched: 0 }
            },
            modelsLoaded: this.getLoadedModels()
          }
        };
      }

      // Associative query expansion (`zivie-expand-1`)
      const tExpand0 = performance.now();
      emitStage("expand", "start");
      let qAssoc = qEmb;
      let expandRan = false;
      if (this.expandSess && hasNonZero(this.expandState)) {
        const expOut = await this.expandSess.run({
          state: new ort.Tensor("float32", this.expandState, [1, 16, 384]),
          q_emb: new ort.Tensor("float32", qEmb, [1, 384])
        });
        const rawAssoc = l2Normalize(expOut.q_assoc.data);
        const blended = new Float32Array(384);
        for (let i = 0; i < 384; i++) blended[i] = 0.45 * qEmb[i] + 0.55 * rawAssoc[i];
        qAssoc = l2Normalize(blended);
        expandRan = true;
      }
      const expandMs = roundMs(performance.now() - tExpand0);
      emitStage("expand", "end", { ms: expandMs, ran: expandRan });

      const tFts0 = performance.now();
      emitStage("fts", "start");
      const ftsMap = normalizeFtsMap(await this.store.ftsSearchMemories(question, 24, { scope, kinds, since }));
      const ftsMs = roundMs(performance.now() - tFts0);
      emitStage("fts", "end", { ms: ftsMs, hits: ftsMap.size });

      const isPattern = looksLikePatternQuery(question);
      const nonPrivateMems = rawCandidates.filter(
        (m) => !memoryMatchesPrivacy(m, getPrivacySetsForScope(recallPrivacyByScope, m.scope))
      );
      const contentMems = [];
      for (const m of nonPrivateMems) {
        if (scopeSet && !scopeSet.has(m.scope)) continue;
        if (kindsSet && !kindsSet.has(m.kind.toLowerCase())) continue;
        if (sinceMs !== null && !matchesSinceMs(m.createdAt, sinceMs)) continue;
        if (filter) {
          const view = {
            id: m.id,
            sessionId: m.sessionId,
            kind: m.kind,
            entity: m.entity,
            fact: m.fact,
            scope: m.scope,
            meta: cloneJsonMeta(m.meta),
            isBoundary: m.isBoundary,
            createdAt: m.createdAt
          };
          if (!(await filter(view, "memory"))) continue;
        }
        contentMems.push(m);
      }

      let eligibleFtsHits = 0;
      const scored = contentMems.map((m) => {
        const directCos = m.embedding.length === 384 ? dot(qEmb, m.embedding) : 0;
        const assocCos = m.embedding.length === 384 ? dot(qAssoc, m.embedding) : 0;
        const fts = ftsMap.get(m.id) ?? 0;
        if (fts > 0) eligibleFtsHits++;
        const boundaryBoost = m.isBoundary ? 0.04 : 0.0;
        const baseScore = 0.65 * directCos + 0.35 * assocCos + 0.22 * fts + boundaryBoost;
        return { ...m, directCos, assocCos, fts, score: baseScore };
      });
      scored.sort((a, b) => b.score - a.score);

      const top5 = scored.slice(0, 5);

      const tEp0 = performance.now();
      emitStage("episode", "start");
      const ep = await this._runEpisodePointer(question, qEmb, qEnc.widenProb, {
        scope,
        since,
        scopeSet,
        sinceMs,
        filter,
        privacyByScope: recallPrivacyByScope
      });
      const episodeMs = roundMs(performance.now() - tEp0);
      emitStage("episode", "end", { ms: episodeMs, sessionsEvaluated: ep.sessionsEvaluated });

      const tLookup0 = performance.now();
      emitStage("lookup", "start");
      const lookupRan = Boolean(this.lookupSess && top5.some((c) => c.embedding.length === 384));
      const missingDetailProb = await this._runLookupGate(question, qEmb, top5, ep.topCos, ep.topBm25);
      const lookupMs = roundMs(performance.now() - tLookup0);
      emitStage("lookup", "end", { ms: lookupMs, prob: Number(missingDetailProb.toFixed(3)) });

      const defaultLimit = isPattern ? 12 : 8;
      const parsedLimit = limit === undefined || limit === null ? defaultLimit : Number(limit);
      const finalLimit = Number.isFinite(parsedLimit) ? Math.max(0, Math.floor(parsedLimit)) : defaultLimit;

      const rerankMode = rerankOverride ?? this.config.rerank;
      const topDirectCos = top5[0]?.directCos ?? 0;
      const shouldRerank =
        finalLimit > 0 &&
        scored.length > 1 &&
        (rerankMode === "always" ||
          (rerankMode === "auto" && (isPattern || (scored.length >= 6 && topDirectCos < 0.58))));

      let rerankExecuted = false;
      let reranked = false;
      let rerankShortlistCount = 0;
      let rerankError = null;
      let ranked = scored;
      const tRerank0 = performance.now();
      if (shouldRerank) {
        emitStage("rerank", "start");
        // Cap the 149M cross-encoder shortlist at 32 so large `limit` calls stay fast
        // while preserving all remaining candidates via the tail append below.
        const shortlistSize = Math.min(Math.max(isPattern ? 16 : 12, Math.min(finalLimit, 32)), scored.length);
        const shortlist = scored.slice(0, shortlistSize);
        rerankShortlistCount = shortlist.length;
        const rr = await this._rerankInternal(
          question,
          shortlist.map((m) => `[${m.kind} | ${m.entity}] ${m.fact}`),
          { allowClosing: true, nestedInCore: true }
        );
        rerankExecuted = rr.executed;
        if (rr.error) rerankError = rr.error;
        if (rr.executed && rr.scores.length === shortlist.length) {
          reranked = true;
          const rerankedHead = shortlist
            .map((m, i) => ({ ...m, rerankLogit: rr.scores[i], score: rr.scores[i] }))
            .sort((a, b) => b.score - a.score);
          // Preserve any candidates beyond the reranked prefix instead of truncating them.
          ranked = [...rerankedHead, ...scored.slice(shortlist.length)];
        }
      }
      const rerankMs = roundMs(performance.now() - tRerank0);
      if (shouldRerank) {
        emitStage("rerank", "end", {
          ms: rerankMs,
          applied: reranked,
          ...(rerankError ? { error: rerankError } : {})
        });
      }

      const memories = ranked.slice(0, finalLimit).map((m) => ({
        id: m.id,
        kind: m.kind,
        entity: m.entity,
        fact: m.fact,
        scope: m.scope,
        meta: cloneJsonMeta(m.meta),
        sessionId: m.sessionId,
        createdAt: m.createdAt,
        score: Number(m.score.toFixed(3)),
        directCos: Number(m.directCos.toFixed(3)),
        assocCos: Number(m.assocCos.toFixed(3)),
        ftsScore: Number(m.fts.toFixed(3)),
        ...(m.rerankLogit !== undefined ? { rerankLogit: Number(m.rerankLogit.toFixed(3)) } : {})
      }));

      // Optional lazy NLI evidence check (`zivie-verify-1`)
      const verifyMode = verifyOverride ?? this.config.verify;
      const shouldVerify =
        memories.length > 0 &&
        (verifyMode === "always" || (verifyMode === "auto" && (topDirectCos < 0.62 || missingDetailProb >= 0.25)));
      let verified = false;
      let verification = null;
      let verifyError = null;
      const tVerify0 = performance.now();
      if (shouldVerify) {
        emitStage("verify", "start");
        const vRes = await this._verifyInternal(
          question,
          memories.slice(0, 5).map((m) => `[${m.entity}] ${m.fact}`),
          { allowClosing: true, nestedInCore: true }
        );
        if (vRes.error) verifyError = vRes.error;
        if (vRes.available) {
          verified = true;
          verification = {
            sufficient: vRes.sufficient,
            maxEntailProb: vRes.maxEntailProb
          };
        }
      }
      const verifyMs = roundMs(performance.now() - tVerify0);
      if (shouldVerify) {
        emitStage("verify", "end", {
          ms: verifyMs,
          ran: verified,
          ...(verifyError ? { error: verifyError } : {})
        });
      }

      // Match tracked topic impressions from 36 KiB feel grid
      const tFeel0 = performance.now();
      emitStage("feel", "start");
      const lowQ = question.toLowerCase();
      const feels = [];
      for (const imp of this.impressionsMap.values()) {
        const impPolicy = getPrivacySetsForScope(recallPrivacyByScope, imp.scope);
        if (this._impressionMatchesPrivacy(imp, impPolicy)) continue;
        if (scopeSet && !scopeSet.has(imp.scope)) continue;
        const filteredHistory =
          sinceMs === null ? imp.history : imp.history.filter((h) => matchesSinceMs(h.at, sinceMs));
        if (sinceMs !== null && filteredHistory.length === 0) {
          continue;
        }
        const cos = dot(qEmb, imp.tgEmb);
        const exactHit = lowQ.includes(imp.target.toLowerCase());
        if (!exactHit && cos < 0.48) continue;
        const rd = this.feelGrid.read(imp.spEmb, imp.tgEmb);
        const net = Math.max(-1, Math.min(1, rd.valence - imp.baseline));
        const latestItem = filteredHistory[filteredHistory.length - 1];
        const effectiveCue =
          sinceMs === null ? imp.cue : ([...filteredHistory].reverse().find((h) => h.cue)?.cue ?? "");
        const effectiveMeta =
          sinceMs === null
            ? imp.meta
            : ([...filteredHistory].reverse().find((h) => Object.keys(h.meta || {}).length > 0)?.meta ?? {});
        const feelEntry = {
          speaker: imp.speaker,
          target: imp.target,
          valence: Number(net.toFixed(3)),
          cue: effectiveCue,
          scope: imp.scope,
          meta: cloneJsonMeta(effectiveMeta),
          updates: sinceMs === null ? imp.count : filteredHistory.length,
          retainedUpdates: filteredHistory.length,
          lastUpdatedAt: latestItem ? latestItem.at : imp.lastUpdatedAt,
          activeSlots: [...rd.activeSlots],
          relevance: Number((exactHit ? 1.0 : cos).toFixed(3))
        };
        if (filter) {
          const filterView = {
            ...feelEntry,
            meta: cloneJsonMeta(feelEntry.meta),
            activeSlots: [...feelEntry.activeSlots]
          };
          if (!(await filter(filterView, "feel"))) continue;
        }
        feels.push(feelEntry);
      }
      feels.sort((a, b) => b.relevance - a.relevance);
      const topFeels = feels.slice(0, 5);
      const feelMs = roundMs(performance.now() - tFeel0);
      emitStage("feel", "end", { ms: feelMs, matched: topFeels.length });

      const needsTranscriptLookup =
        (missingDetailProb >= 0.25 || qEnc.lookupProb >= 0.35 || verification?.sufficient === false) &&
        ep.pointed !== null;
      const totalMs = roundMs(performance.now() - t0);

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
        timingsMs: {
          total: totalMs,
          load: loadMs,
          sense: senseMs,
          privacy: privacyMs,
          expand: expandMs,
          fts: ftsMs,
          episode: episodeMs,
          lookup: lookupMs,
          rerank: rerankMs,
          verify: verifyMs,
          feel: feelMs
        },
        trace: {
          guarded: false,
          isPatternQuery: isPattern,
          filters: filterSummary,
          candidates: {
            loaded: rawCandidates.length,
            afterPrivacy: nonPrivateMems.length,
            afterFilter: contentMems.length,
            ftsHits: ftsMap.size,
            eligibleFtsHits,
            rerankShortlist: rerankShortlistCount,
            returned: memories.length
          },
          stages: {
            load: { ran: loadMs > 0, ms: loadMs },
            sense: {
              ran: true,
              ms: senseMs,
              lookupProb: Number(qEnc.lookupProb.toFixed(3)),
              widenProb: Number(qEnc.widenProb.toFixed(3)),
              valence: Number(qEnc.valence.toFixed(3)),
              writeSig: Number(qEnc.writeSig.toFixed(3))
            },
            privacy: {
              ran: true,
              ms: privacyMs,
              blocksChecked: privacyBlocks.length,
              triggered: 0
            },
            expand: { ran: expandRan, ms: expandMs },
            fts: { ran: true, ms: ftsMs, hits: ftsMap.size, eligibleHits: eligibleFtsHits },
            episode: {
              ran: true,
              ms: episodeMs,
              usedModel: ep.usedModel,
              sessionsEvaluated: ep.sessionsEvaluated,
              topCos: Number(ep.topCos.toFixed(3)),
              topBm25: Number(ep.topBm25.toFixed(3))
            },
            lookup: {
              ran: lookupRan,
              ms: lookupMs,
              prob: Number(missingDetailProb.toFixed(3))
            },
            rerank: {
              attempted: shouldRerank,
              ran: rerankExecuted,
              applied: reranked,
              mode: rerankMode,
              ms: rerankMs,
              shortlist: rerankShortlistCount,
              ...(rerankError ? { error: rerankError } : {})
            },
            verify: {
              ran: verified,
              mode: verifyMode,
              ms: verifyMs,
              sufficient: verification?.sufficient ?? null,
              maxEntailProb: verification?.maxEntailProb ?? null,
              ...(verifyError ? { error: verifyError } : {})
            },
            feel: {
              ran: true,
              ms: feelMs,
              trackedImpressions: this.impressionsMap.size,
              matched: topFeels.length
            }
          },
          modelsLoaded: this.getLoadedModels()
        }
      };
    });
  }
}

export async function createZivieMemory(opts = {}) {
  const hasCustomStore = Boolean(opts.store);
  const explicitDir = opts.dir ? path.resolve(opts.dir) : null;
  const repoDir = explicitDir || process.cwd();
  const zmDir = path.join(repoDir, ".zm");

  let diskConfig = {};
  if (!hasCustomStore || explicitDir) {
    const configPath = path.join(zmDir, "config.json");
    if (fs.existsSync(configPath)) {
      try {
        diskConfig = JSON.parse(fs.readFileSync(configPath, "utf8"));
      } catch {
        // Ignore malformed .zm/config.json and fall back to defaults.
      }
    }
  }

  const dbPath = hasCustomStore ? (opts.dbPath ?? null) : opts.dbPath || path.join(zmDir, "memory.db");
  const hasRuntime = opts.runtime !== undefined && opts.runtime !== null;
  const modelsDir = hasRuntime ? opts.modelsDir : resolveModelsDir(opts.modelsDir, repoDir);
  const mem = new ZivieMemory({
    store: opts.store || null,
    dbPath,
    runtime: opts.runtime || null,
    modelsDir,
    ort: opts.ort || null,
    ortPath: opts.ortPath || null,
    config: { ...diskConfig, ...(opts.config || {}) }
  });
  try {
    await mem.init();
    return mem;
  } catch (err) {
    await mem.close({ closeStore: mem._ownsStore }).catch(() => {});
    throw err;
  }
}
