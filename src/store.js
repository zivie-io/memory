import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";

const nodeRequire = createRequire(import.meta.url);
const MAX_SQL_IN_PARAMS = 400;
const MAX_DATE_MS = 8.64e15;

export const PRIVACY_MARKER = "[PRIVACY REDACT]";
export const BOUNDARY_MARKER = "[DO NOT MENTION]";

function openSqliteDatabase(dbPath) {
  if (typeof globalThis.Bun !== "undefined") {
    const { Database } = nodeRequire("bun:sqlite");
    return new Database(dbPath, { create: true });
  }
  const { DatabaseSync } = nodeRequire("node:sqlite");
  return new DatabaseSync(dbPath);
}

export const STORE_REQUIRED_METHODS = Object.freeze([
  "nextMemoryId",
  "upsertMemory",
  "loadMemories",
  "ftsSearchMemories",
  "forgetByIdOrTopic",
  "insertFeelSignal",
  "loadFeelSignals",
  "upsertSession",
  "loadSessions",
  "insertStyleTurn",
  "loadStyleTurns",
  "counts"
]);

export function validateStore(store) {
  if (!store || typeof store !== "object") {
    throw new TypeError("Custom store must be an object implementing the MemoryStore interface.");
  }
  const missing = STORE_REQUIRED_METHODS.filter((name) => typeof store[name] !== "function");
  if (missing.length > 0) {
    throw new TypeError(`Custom store is missing required method(s): ${missing.join(", ")}`);
  }
  return store;
}

export function normalizeScope(scope) {
  if (scope === undefined || scope === null) return "";
  return String(scope).trim();
}

export function containsPrivacyMarker(text) {
  return String(text || "")
    .toUpperCase()
    .includes(PRIVACY_MARKER);
}

export function isPrivacyMemory(kind, fact) {
  const k = String(kind || "")
    .trim()
    .toLowerCase();
  return k === "private" || containsPrivacyMarker(fact);
}

export function isBoundaryMemory(kind, fact) {
  const k = String(kind || "")
    .trim()
    .toLowerCase();
  const f = String(fact || "")
    .trim()
    .toUpperCase();
  return k === "boundary" || f.startsWith(BOUNDARY_MARKER);
}

export function normalizeIsActive(val) {
  if (val === false || val === 0 || val === "0") return false;
  return true;
}

/**
 * Validate and deep-clone metadata as a plain JSON object so nested mutations
 * cannot corrupt engine state and non-JSON values (e.g. BigInt, circular refs)
 * fail fast before partial commits.
 */
export function cloneJsonMeta(meta) {
  if (meta === undefined || meta === null) return {};
  if (
    typeof meta !== "object" ||
    Array.isArray(meta) ||
    meta instanceof Date ||
    meta instanceof Map ||
    meta instanceof Set
  ) {
    throw new TypeError("Metadata 'meta' must be a plain JSON object.");
  }
  const serialized = JSON.stringify(meta);
  if (typeof serialized !== "string") return {};
  const parsed = JSON.parse(serialized);
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new TypeError("Metadata 'meta' must serialize to a plain JSON object.");
  }
  return parsed;
}

export function normalizeMeta(meta) {
  return cloneJsonMeta(meta);
}

export function serializeMeta(meta) {
  return JSON.stringify(cloneJsonMeta(meta));
}

export function parseMeta(raw) {
  if (raw && typeof raw === "object" && !Array.isArray(raw)) {
    try {
      const parsed = JSON.parse(JSON.stringify(raw));
      return parsed && typeof parsed === "object" && !Array.isArray(parsed) ? parsed : {};
    } catch {
      return {};
    }
  }
  if (typeof raw !== "string" || !raw.trim()) return {};
  try {
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" && !Array.isArray(parsed) ? parsed : {};
  } catch {
    return {};
  }
}

function parseJsonArray(raw) {
  if (Array.isArray(raw)) return raw.map(String);
  if (typeof raw !== "string" || !raw.trim()) return [];
  try {
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.map(String) : [];
  } catch {
    return [];
  }
}

export function normalizeScopeFilter(scope) {
  if (scope === undefined || scope === null) return null;
  if (Array.isArray(scope)) return new Set(scope.map((s) => normalizeScope(s)));
  return new Set([normalizeScope(scope)]);
}

export function normalizeKindsFilter(kinds) {
  if (kinds === undefined || kinds === null) return null;
  const arr = Array.isArray(kinds) ? kinds : [kinds];
  return new Set(
    arr
      .map((k) =>
        String(k || "")
          .trim()
          .toLowerCase()
      )
      .filter(Boolean)
  );
}

export function parseTimestampMs(val) {
  if (val === undefined || val === null || val === "") return Number.NaN;
  if (val instanceof Date) {
    const t = val.getTime();
    return Number.isFinite(t) && Math.abs(t) <= MAX_DATE_MS ? t : Number.NaN;
  }
  if (typeof val === "number") {
    return Number.isFinite(val) && Math.abs(val) <= MAX_DATE_MS ? val : Number.NaN;
  }
  if (typeof val === "string") {
    const t = Date.parse(val);
    return Number.isFinite(t) && Math.abs(t) <= MAX_DATE_MS ? t : Number.NaN;
  }
  return Number.NaN;
}

export function normalizeTimestampIso(val, { allowEmpty = false, fieldName = "timestamp" } = {}) {
  if (val === undefined || val === null || val === "") {
    return allowEmpty ? "" : new Date().toISOString();
  }
  if (!(val instanceof Date) && typeof val !== "number" && typeof val !== "string") {
    throw new TypeError(`Invalid '${fieldName}' option: expected Date, ISO string, or epoch milliseconds.`);
  }
  const ms = parseTimestampMs(val);
  if (!Number.isFinite(ms)) {
    throw new RangeError(`Invalid '${fieldName}' timestamp: ${val}`);
  }
  return new Date(ms).toISOString();
}

export function parseSinceMs(since) {
  if (since === undefined || since === null || since === "") return null;
  if (!(since instanceof Date) && typeof since !== "number" && typeof since !== "string") {
    throw new TypeError("Invalid 'since' option: expected Date, ISO string, or epoch milliseconds.");
  }
  const ms = parseTimestampMs(since);
  if (!Number.isFinite(ms)) {
    throw new RangeError(`Invalid 'since' timestamp: ${since}`);
  }
  return ms;
}

function matchesSince(createdAt, sinceMs) {
  if (sinceMs === null) return true;
  const ts = parseTimestampMs(createdAt);
  return Number.isFinite(ts) && ts >= sinceMs;
}

function isAutoGeneratedIdShape(needle) {
  return /^m\d+$/i.test(needle);
}

function escapeRegExp(str) {
  return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function matchesTopicNeedle(text, needleLower) {
  const low = String(text || "").toLowerCase();
  if (!low || !needleLower) return false;
  // Short alphanumeric needles (<= 4 chars like "ci" or "hr") require word boundaries
  // so forgetting "ci" never wipes unrelated words like "decision" or "pricing".
  if (needleLower.length <= 4 && /^[a-z0-9_]+$/.test(needleLower)) {
    const re = new RegExp(`(?<![a-z0-9_])${escapeRegExp(needleLower)}(?![a-z0-9_])`);
    return re.test(low);
  }
  return low.includes(needleLower);
}

function tokenizeLexical(text) {
  return String(text || "")
    .toLowerCase()
    .split(/[^a-z0-9_]+/)
    .filter((t) => t.length >= 2);
}

function fallbackBm25Search(queryTokens, rows, limit) {
  if (queryTokens.length === 0 || rows.length === 0 || limit <= 0) return new Map();
  const docs = rows.map((r) => tokenizeLexical(`${r.entity || ""} ${r.fact || ""}`));
  const N = docs.length;
  const avgdl = Math.max(1.0, docs.reduce((acc, d) => acc + d.length, 0) / N);
  const df = new Map();
  for (const d of docs) {
    for (const w of new Set(d)) df.set(w, (df.get(w) ?? 0) + 1);
  }
  const scored = [];
  for (let i = 0; i < N; i++) {
    const d = docs[i];
    if (d.length === 0) continue;
    const tf = new Map();
    for (const w of d) tf.set(w, (tf.get(w) ?? 0) + 1);
    let score = 0;
    for (const q of queryTokens) {
      const f = tf.get(q);
      if (!f) continue;
      const dfq = df.get(q) ?? 0;
      const idf = Math.log(1.0 + (N - dfq + 0.5) / (dfq + 0.5));
      score += (idf * (f * 2.5)) / (f + 1.5 * (0.25 + (0.75 * d.length) / avgdl));
    }
    if (score > 0) {
      scored.push({ id: rows[i].id, score: 1.0 / (1.0 + Math.exp(-score * 0.35)) });
    }
  }
  scored.sort((a, b) => b.score - a.score);
  const out = new Map();
  for (const item of scored.slice(0, limit)) out.set(item.id, item.score);
  return out;
}

function mapMemoryRow(r) {
  const fact = String(r.fact || "");
  const kind = String(r.kind || "fact");
  const isPrivacy = Number(r.is_privacy_block ?? 0) === 1 || isPrivacyMemory(kind, fact);
  return {
    id: r.id,
    sessionId: r.session_id,
    kind,
    entity: r.entity,
    fact,
    scope: normalizeScope(r.scope),
    meta: parseMeta(r.meta),
    supersedes: parseJsonArray(r.supersedes),
    isActive: normalizeIsActive(r.is_active),
    isBoundary: isBoundaryMemory(kind, fact),
    isPrivacyBlock: isPrivacy,
    createdAt: r.created_at,
    embedding: MemoryStore.unpackEmbedding(r.embedding)
  };
}

/**
 * Per-repo SQLite store (`.zm/memory.db`) with FTS5 full-text search (and automatic
 * in-process BM25 fallback on SQLite builds compiled without FTS5).
 * Works natively on Bun (`bun:sqlite`) and Node 24+ (`node:sqlite`)
 * with zero extra native dependencies.
 */
export class MemoryStore {
  constructor(dbPath) {
    if (dbPath !== ":memory:") {
      fs.mkdirSync(path.dirname(dbPath), { recursive: true });
    }
    this.dbPath = dbPath;
    this.db = openSqliteDatabase(dbPath);
    this.ftsAvailable = true;
    this._inTransaction = false;
    try {
      this.db.exec("PRAGMA busy_timeout = 5000;");
      this.db.exec("PRAGMA journal_mode = WAL;");
      this.db.exec("PRAGMA foreign_keys = ON;");
      this._migrate();
      this._maxMemNum = this._scanMaxMemoryNum();
    } catch (err) {
      try {
        this.db.close();
      } catch {
        // Ignore secondary close error after init failure.
      }
      throw err;
    }
  }

  _transaction(fn, { immediate = false } = {}) {
    if (this._inTransaction) {
      return fn();
    }
    this.db.exec(immediate ? "BEGIN IMMEDIATE" : "BEGIN");
    this._inTransaction = true;
    try {
      const result = fn();
      this.db.exec("COMMIT");
      return result;
    } catch (err) {
      try {
        this.db.exec("ROLLBACK");
      } catch {
        // Ignore rollback error if SQLite already rolled back.
      }
      throw err;
    } finally {
      this._inTransaction = false;
    }
  }

  transaction(fn) {
    return this._transaction(fn, { immediate: true });
  }

  _ensureColumn(table, column, definition) {
    const cols = this.db.prepare(`PRAGMA table_info(${table})`).all();
    if (!cols.some((c) => c.name === column)) {
      this.db.exec(`ALTER TABLE ${table} ADD COLUMN ${column} ${definition}`);
    }
  }

  _scanMaxMemoryNum() {
    const rows = this.db.prepare("SELECT id FROM memories WHERE id LIKE 'm%'").all();
    let maxN = 0;
    for (const r of rows) {
      const m = /^m(\d+)$/.exec(String(r.id || ""));
      if (m) {
        const n = Number(m[1]);
        if (Number.isSafeInteger(n) && n > maxN) maxN = n;
      }
    }
    return maxN;
  }

  _migrate() {
    this._transaction(
      () => {
        this.db.exec(`
          CREATE TABLE IF NOT EXISTS memories (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL DEFAULT '',
            kind TEXT NOT NULL DEFAULT 'fact',
            entity TEXT NOT NULL DEFAULT 'general',
            fact TEXT NOT NULL,
            scope TEXT NOT NULL DEFAULT '',
            meta TEXT NOT NULL DEFAULT '{}',
            supersedes TEXT NOT NULL DEFAULT '[]',
            is_active INTEGER NOT NULL DEFAULT 1,
            is_privacy_block INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            embedding BLOB NOT NULL
          );

          CREATE TABLE IF NOT EXISTS feel_signals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL DEFAULT '',
            speaker TEXT NOT NULL DEFAULT 'User',
            target TEXT NOT NULL,
            valence REAL NOT NULL,
            cue TEXT NOT NULL DEFAULT '',
            scope TEXT NOT NULL DEFAULT '',
            meta TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL
          );

          CREATE TABLE IF NOT EXISTS sessions (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            summary TEXT NOT NULL DEFAULT '',
            transcript_path TEXT NOT NULL DEFAULT '',
            scope TEXT NOT NULL DEFAULT '',
            meta TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            embedding BLOB NOT NULL
          );

          CREATE TABLE IF NOT EXISTS style_turns (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL DEFAULT '',
            scope TEXT NOT NULL DEFAULT '',
            text TEXT NOT NULL,
            created_at TEXT NOT NULL,
            embedding BLOB NOT NULL
          );
        `);

        // Feature-detect FTS5 so custom SQLite builds without SQLITE_ENABLE_FTS5
        // degrade gracefully to in-process BM25 instead of failing at open.
        try {
          this.db.exec(`
            CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
              id UNINDEXED,
              entity,
              fact,
              tokenize = 'porter unicode61'
            );
          `);
          this.ftsAvailable = true;
        } catch (err) {
          const msg = String(err?.message || err || "").toLowerCase();
          if (msg.includes("fts5") || msg.includes("no such module")) {
            this.ftsAvailable = false;
          } else {
            throw err;
          }
        }

        // Non-destructive column upgrades for existing .zm/memory.db files
        this._ensureColumn("memories", "scope", "TEXT NOT NULL DEFAULT ''");
        this._ensureColumn("memories", "meta", "TEXT NOT NULL DEFAULT '{}'");
        this._ensureColumn("memories", "is_privacy_block", "INTEGER NOT NULL DEFAULT 0");
        this._ensureColumn("feel_signals", "scope", "TEXT NOT NULL DEFAULT ''");
        this._ensureColumn("feel_signals", "meta", "TEXT NOT NULL DEFAULT '{}'");
        this._ensureColumn("sessions", "scope", "TEXT NOT NULL DEFAULT ''");
        this._ensureColumn("sessions", "meta", "TEXT NOT NULL DEFAULT '{}'");
        this._ensureColumn("style_turns", "scope", "TEXT NOT NULL DEFAULT ''");

        // Backfill canonical privacy classification (handles legacy tabs/newlines/mid-fact markers)
        // and remove any privacy blocks from the FTS content index.
        const candidates = this.db.prepare("SELECT id, kind, fact FROM memories WHERE is_privacy_block = 0").all();
        const markPriv = this.db.prepare("UPDATE memories SET is_privacy_block = 1 WHERE id = ?");
        for (const r of candidates) {
          if (isPrivacyMemory(r.kind, r.fact)) {
            markPriv.run(r.id);
          }
        }
        if (this.ftsAvailable) {
          this.db.exec("DELETE FROM memories_fts WHERE id IN (SELECT id FROM memories WHERE is_privacy_block = 1);");
        }

        this.db.exec(`
          CREATE INDEX IF NOT EXISTS idx_memories_active_scope ON memories(is_active, scope);
          CREATE INDEX IF NOT EXISTS idx_memories_privacy ON memories(is_active, is_privacy_block, scope);
          CREATE INDEX IF NOT EXISTS idx_sessions_scope ON sessions(scope);
          CREATE INDEX IF NOT EXISTS idx_feel_signals_scope ON feel_signals(scope);
          CREATE INDEX IF NOT EXISTS idx_style_turns_scope ON style_turns(scope);
        `);

        // Merge any legacy `vibe_signals` rows without discarding data when `feel_signals`
        // already contains entries.
        const legacy = this.db
          .prepare("SELECT name FROM sqlite_master WHERE type='table' AND name='vibe_signals'")
          .get();
        if (legacy) {
          this.db.exec(`
            INSERT INTO feel_signals (session_id, speaker, target, valence, cue, created_at)
            SELECT v.session_id, v.speaker, v.target, v.valence, v.cue, v.created_at
            FROM vibe_signals v
            WHERE NOT EXISTS (
              SELECT 1 FROM feel_signals f
              WHERE f.session_id = v.session_id
                AND f.speaker = v.speaker
                AND f.target = v.target
                AND f.valence = v.valence
                AND f.cue = v.cue
                AND f.created_at = v.created_at
            )
            ORDER BY v.id ASC;
          `);
          this.db.exec("DROP TABLE vibe_signals;");
        }
      },
      { immediate: true }
    );
  }

  close() {
    this.db.close();
  }

  static packEmbedding(arr) {
    const f32 = arr instanceof Float32Array ? arr : Float32Array.from(arr);
    return new Uint8Array(f32.buffer, f32.byteOffset, f32.byteLength);
  }

  static unpackEmbedding(blob) {
    if (!blob || blob.byteLength < 4) return new Float32Array(0);
    const alignedBytes = blob.byteLength - (blob.byteLength % 4);
    const ab = blob.buffer.slice(blob.byteOffset, blob.byteOffset + alignedBytes);
    return new Float32Array(ab);
  }

  nextMemoryId() {
    const row = this.db.prepare("SELECT COUNT(*) AS n FROM memories").get();
    let n = Math.max(this._maxMemNum + 1, Number(row?.n ?? 0) + 1);
    const check = this.db.prepare("SELECT 1 FROM memories WHERE id = ?");
    while (check.get(`m${n}`)) n++;
    this._maxMemNum = n;
    return `m${n}`;
  }

  upsertMemory(mem) {
    const supersedes = Array.isArray(mem.supersedes) ? mem.supersedes.map(String) : [];
    const blob = MemoryStore.packEmbedding(mem.embedding);
    const scope = normalizeScope(mem.scope);
    const metaJson = serializeMeta(mem.meta);
    const createdAt = normalizeTimestampIso(mem.createdAt ?? new Date(), { fieldName: "createdAt" });
    const kind = String(mem.kind || "fact");
    const fact = String(mem.fact || "");
    const isActive = normalizeIsActive(mem.isActive);
    const isPrivacy = Boolean(mem.isPrivacyBlock) || isPrivacyMemory(kind, fact);
    const allowCrossScope = Boolean(mem.allowCrossScopeSupersedes);

    this._transaction(
      () => {
        const existing = this.db.prepare("SELECT is_privacy_block, scope FROM memories WHERE id = ?").get(mem.id);
        if (existing) {
          if (mem._isGeneratedId || mem.insertOnly) {
            throw new Error(`Memory ID collision: ${mem.id}`);
          }
          const existingIsPrivacy = Number(existing.is_privacy_block) === 1;
          const existingScope = normalizeScope(existing.scope);
          if (existingIsPrivacy && (!isPrivacy || existingScope !== scope)) {
            throw new Error(
              `Cannot overwrite privacy block '${mem.id}' with a non-private or differently scoped memory.`
            );
          }
          if (!allowCrossScope && existingScope !== scope) {
            throw new Error(
              `Cannot move memory '${mem.id}' across scopes ('${existingScope}' -> '${scope}') without allowCrossScopeSupersedes.`
            );
          }
        }

        const lookupOld = this.db.prepare("SELECT is_privacy_block, scope FROM memories WHERE id = ?");
        const deactivate = this.db.prepare("UPDATE memories SET is_active = 0 WHERE id = ?");
        const delFts = this.ftsAvailable ? this.db.prepare("DELETE FROM memories_fts WHERE id = ?") : null;
        for (const oldId of supersedes) {
          const oldRow = lookupOld.get(oldId);
          if (!oldRow) continue;
          const oldIsPrivacy = Number(oldRow.is_privacy_block) === 1;
          const oldScope = normalizeScope(oldRow.scope);
          if (oldIsPrivacy && (!isPrivacy || oldScope !== scope)) continue;
          if (!allowCrossScope && oldScope !== scope) continue;
          deactivate.run(oldId);
          delFts?.run(oldId);
        }

        const insertVerb = mem._isGeneratedId || mem.insertOnly ? "INSERT INTO" : "INSERT OR REPLACE INTO";
        this.db
          .prepare(
            `${insertVerb} memories
             (id, session_id, kind, entity, fact, scope, meta, supersedes, is_active, is_privacy_block, created_at, embedding)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
          )
          .run(
            mem.id,
            mem.sessionId || "",
            kind,
            mem.entity || "general",
            fact,
            scope,
            metaJson,
            JSON.stringify(supersedes),
            isActive ? 1 : 0,
            isPrivacy ? 1 : 0,
            createdAt,
            blob
          );

        const matchNum = /^m(\d+)$/.exec(String(mem.id || ""));
        if (matchNum) {
          const n = Number(matchNum[1]);
          if (Number.isSafeInteger(n) && n > this._maxMemNum) this._maxMemNum = n;
        }

        if (this.ftsAvailable) {
          delFts.run(mem.id);
          if (isActive && !isPrivacy) {
            this.db
              .prepare("INSERT INTO memories_fts (id, entity, fact) VALUES (?, ?, ?)")
              .run(mem.id, mem.entity || "general", fact);
          }
        }
      },
      { immediate: true }
    );
  }

  loadMemories({ activeOnly = true, scope, kinds, since } = {}) {
    const scopeSet = normalizeScopeFilter(scope);
    const kindsSet = normalizeKindsFilter(kinds);
    const sinceMs = parseSinceMs(since);
    if ((scopeSet && scopeSet.size === 0) || (kindsSet && kindsSet.size === 0)) {
      return [];
    }

    const where = [];
    const params = [];
    let filterScopeInJs = false;
    let filterKindsInJs = false;

    if (activeOnly) where.push("is_active = 1");
    if (scopeSet) {
      if (scopeSet.size <= MAX_SQL_IN_PARAMS) {
        const vals = [...scopeSet];
        where.push(`scope IN (${vals.map(() => "?").join(", ")})`);
        params.push(...vals);
      } else {
        filterScopeInJs = true;
      }
    }
    if (kindsSet) {
      if (kindsSet.size <= MAX_SQL_IN_PARAMS) {
        const vals = [...kindsSet];
        where.push(`lower(kind) IN (${vals.map(() => "?").join(", ")})`);
        params.push(...vals);
      } else {
        filterKindsInJs = true;
      }
    }

    const sql =
      where.length > 0
        ? `SELECT * FROM memories WHERE ${where.join(" AND ")} ORDER BY rowid ASC`
        : "SELECT * FROM memories ORDER BY rowid ASC";
    let rows = this.db
      .prepare(sql)
      .all(...params)
      .map(mapMemoryRow);
    if (filterScopeInJs) rows = rows.filter((m) => scopeSet.has(m.scope));
    if (filterKindsInJs) rows = rows.filter((m) => kindsSet.has(m.kind.toLowerCase()));
    return sinceMs === null ? rows : rows.filter((m) => matchesSince(m.createdAt, sinceMs));
  }

  loadPrivacyBlocks({ scope } = {}) {
    const scopeSet = normalizeScopeFilter(scope);
    if (scopeSet && scopeSet.size === 0) return [];
    const where = ["is_active = 1", "is_privacy_block = 1"];
    const params = [];
    let filterScopeInJs = false;
    if (scopeSet) {
      if (scopeSet.size <= MAX_SQL_IN_PARAMS) {
        const vals = [...scopeSet];
        where.push(`scope IN (${vals.map(() => "?").join(", ")})`);
        params.push(...vals);
      } else {
        filterScopeInJs = true;
      }
    }
    const sql = `SELECT * FROM memories WHERE ${where.join(" AND ")} ORDER BY rowid ASC`;
    let rows = this.db
      .prepare(sql)
      .all(...params)
      .map(mapMemoryRow);
    if (filterScopeInJs) rows = rows.filter((m) => scopeSet.has(m.scope));
    return rows;
  }

  ftsSearchMemories(query, limit = 20, { scope, kinds, since } = {}) {
    const maxHits = Number(limit);
    if (!Number.isFinite(maxHits) || maxHits <= 0) return new Map();

    const scopeSet = normalizeScopeFilter(scope);
    const kindsSet = normalizeKindsFilter(kinds);
    const sinceMs = parseSinceMs(since);
    if ((scopeSet && scopeSet.size === 0) || (kindsSet && kindsSet.size === 0)) {
      return new Map();
    }

    const tokens = tokenizeLexical(query);
    if (tokens.length === 0) return new Map();

    // Graceful in-process BM25 fallback when SQLite lacks FTS5
    if (!this.ftsAvailable) {
      const eligible = this.loadMemories({ activeOnly: true, scope, kinds, since }).filter((m) => !m.isPrivacyBlock);
      return fallbackBm25Search(tokens.slice(0, 12), eligible, Math.floor(maxHits));
    }

    const expr = tokens
      .slice(0, 10)
      .map((t) => `"${t}"`)
      .join(" OR ");

    const filterScopeInJs = Boolean(scopeSet && scopeSet.size > MAX_SQL_IN_PARAMS);
    const filterKindsInJs = Boolean(kindsSet && kindsSet.size > MAX_SQL_IN_PARAMS);
    const filterSinceInJs = sinceMs !== null;

    const where = ["memories_fts MATCH ?", "m.is_active = 1", "m.is_privacy_block = 0"];
    const params = [expr];
    if (scopeSet && !filterScopeInJs) {
      const vals = [...scopeSet];
      where.push(`m.scope IN (${vals.map(() => "?").join(", ")})`);
      params.push(...vals);
    }
    if (kindsSet && !filterKindsInJs) {
      const vals = [...kindsSet];
      where.push(`lower(m.kind) IN (${vals.map(() => "?").join(", ")})`);
      params.push(...vals);
    }

    const needsJsFilter = filterScopeInJs || filterKindsInJs || filterSinceInJs;
    const sql = needsJsFilter
      ? `SELECT memories_fts.id AS id, bm25(memories_fts) AS rank, m.scope AS scope, m.kind AS kind, m.created_at AS created_at
         FROM memories_fts
         JOIN memories m ON m.id = memories_fts.id
         WHERE ${where.join(" AND ")}
         ORDER BY rank`
      : `SELECT memories_fts.id AS id, bm25(memories_fts) AS rank
         FROM memories_fts
         JOIN memories m ON m.id = memories_fts.id
         WHERE ${where.join(" AND ")}
         ORDER BY rank
         LIMIT ?`;
    if (!needsJsFilter) params.push(Math.floor(maxHits));

    try {
      const rows = this.db.prepare(sql).all(...params);
      const out = new Map();
      for (const r of rows) {
        if (filterScopeInJs && !scopeSet.has(normalizeScope(r.scope))) continue;
        if (filterKindsInJs && !kindsSet.has(String(r.kind || "").toLowerCase())) continue;
        if (filterSinceInJs && !matchesSince(r.created_at, sinceMs)) continue;
        // bm25 is more negative when better; normalize smoothly into (0, 1]
        const score = 1.0 / (1.0 + Math.exp(Number(r.rank) * 0.35));
        out.set(r.id, score);
        if (out.size >= Math.floor(maxHits)) break;
      }
      return out;
    } catch {
      return new Map();
    }
  }

  forgetByIdOrTopic(idOrTopic, { scope, mode = "auto" } = {}) {
    const needle = String(idOrTopic || "").trim();
    const empty = {
      removedMemories: 0,
      removedFeels: 0,
      removedVibes: 0,
      removedSessions: 0,
      removedStyleTurns: 0
    };
    if (!needle) return empty;
    const scopeSet = normalizeScopeFilter(scope);
    if (scopeSet && scopeSet.size === 0) return empty;

    const low = needle.toLowerCase();
    let removedMemories = 0;
    let removedFeels = 0;
    let removedSessions = 0;
    let removedStyleTurns = 0;

    this._transaction(
      () => {
        const matchesScope = (s) => !scopeSet || scopeSet.has(normalizeScope(s));
        const delFts = this.ftsAvailable ? this.db.prepare("DELETE FROM memories_fts WHERE id = ?") : null;

        // 1. Exact ID lookup: explicit `mode: "id"` matches exact case only so double-forgetting
        // "case" can never fall back to deleting a distinct "Case" record.
        if (mode === "id" || mode === "auto") {
          let targetRow = this.db.prepare("SELECT id, scope, fact, session_id FROM memories WHERE id = ?").get(needle);
          if (!targetRow && mode === "auto" && isAutoGeneratedIdShape(needle)) {
            const ciMatches = this.db
              .prepare("SELECT id, scope, fact, session_id FROM memories WHERE lower(id) = ?")
              .all(low);
            if (ciMatches.length === 1) {
              targetRow = ciMatches[0];
            } else if (ciMatches.length > 1 && scopeSet) {
              const inScope = ciMatches.filter((r) => matchesScope(r.scope));
              if (inScope.length === 1) targetRow = inScope[0];
            }
          }

          if (targetRow) {
            if (matchesScope(targetRow.scope)) {
              this.db.prepare("DELETE FROM memories WHERE id = ?").run(targetRow.id);
              delFts?.run(targetRow.id);
              removedMemories = 1;

              // Scrub any session summary that contains the deleted memory's exact fact text
              const factStr = String(targetRow.fact || "").trim();
              if (factStr.length >= 4) {
                const sessRows = targetRow.session_id
                  ? this.db.prepare("SELECT id, summary, scope FROM sessions WHERE id = ?").all(targetRow.session_id)
                  : this.db.prepare("SELECT id, summary, scope FROM sessions WHERE instr(summary, ?) > 0").all(factStr);
                const delSess = this.db.prepare("DELETE FROM sessions WHERE id = ?");
                for (const sr of sessRows) {
                  if (matchesScope(sr.scope) && String(sr.summary || "").includes(factStr)) {
                    delSess.run(sr.id);
                    removedSessions++;
                  }
                }
              }
            }
            return;
          }

          // Never fall through to substring topic deletion for explicit ID mode or auto-ID needles (`m23`)
          if (mode === "id" || isAutoGeneratedIdShape(needle)) {
            return;
          }
        }

        // 2. Topic deletion: Unicode-safe case-insensitive matching in JS with word-boundary
        // protection for short (<= 4 char) alphanumeric needles, and zero SQL LIKE wildcards.
        // Privacy blocks (`is_privacy_block = 1`) are excluded from topic forget so forgetting
        // "privacy" or a topic keyword can never silently drop a redaction guard.
        const memRows = this.db
          .prepare("SELECT id, scope, entity, fact FROM memories WHERE is_privacy_block = 0")
          .all();
        const delMem = this.db.prepare("DELETE FROM memories WHERE id = ?");
        for (const r of memRows) {
          if (!matchesScope(r.scope)) continue;
          if (!matchesTopicNeedle(r.entity, low) && !matchesTopicNeedle(r.fact, low)) continue;
          delMem.run(r.id);
          delFts?.run(r.id);
          removedMemories++;
        }

        const feelRows = this.db.prepare("SELECT id, scope, speaker, target, cue FROM feel_signals").all();
        const delFeel = this.db.prepare("DELETE FROM feel_signals WHERE id = ?");
        for (const r of feelRows) {
          if (!matchesScope(r.scope)) continue;
          if (
            !matchesTopicNeedle(r.speaker, low) &&
            !matchesTopicNeedle(r.target, low) &&
            !matchesTopicNeedle(r.cue, low)
          ) {
            continue;
          }
          delFeel.run(r.id);
          removedFeels++;
        }

        const sessRows = this.db.prepare("SELECT id, scope, title, summary, transcript_path FROM sessions").all();
        const delSess = this.db.prepare("DELETE FROM sessions WHERE id = ?");
        for (const r of sessRows) {
          if (!matchesScope(r.scope)) continue;
          if (
            !matchesTopicNeedle(r.id, low) &&
            !matchesTopicNeedle(r.title, low) &&
            !matchesTopicNeedle(r.summary, low) &&
            !matchesTopicNeedle(r.transcript_path, low)
          ) {
            continue;
          }
          delSess.run(r.id);
          removedSessions++;
        }

        const turnRows = this.db.prepare("SELECT id, scope, text FROM style_turns").all();
        const delTurn = this.db.prepare("DELETE FROM style_turns WHERE id = ?");
        for (const r of turnRows) {
          if (!matchesScope(r.scope)) continue;
          if (!matchesTopicNeedle(r.text, low)) continue;
          delTurn.run(r.id);
          removedStyleTurns++;
        }
      },
      { immediate: true }
    );

    return {
      removedMemories,
      removedFeels,
      removedVibes: removedFeels,
      removedSessions,
      removedStyleTurns
    };
  }

  insertFeelSignal({ sessionId = "", speaker = "User", target, valence, cue = "", scope = "", meta = {}, createdAt }) {
    const createdIso = normalizeTimestampIso(createdAt ?? new Date(), { fieldName: "createdAt" });
    this.db
      .prepare(
        `INSERT INTO feel_signals (session_id, speaker, target, valence, cue, scope, meta, created_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?)`
      )
      .run(sessionId, speaker, target, valence, cue, normalizeScope(scope), serializeMeta(meta), createdIso);
  }

  loadFeelSignals({ scope, since } = {}) {
    const scopeSet = normalizeScopeFilter(scope);
    const sinceMs = parseSinceMs(since);
    if (scopeSet && scopeSet.size === 0) return [];
    const params = [];
    let filterScopeInJs = false;
    let sql = "SELECT * FROM feel_signals";
    if (scopeSet) {
      if (scopeSet.size <= MAX_SQL_IN_PARAMS) {
        const vals = [...scopeSet];
        sql += ` WHERE scope IN (${vals.map(() => "?").join(", ")})`;
        params.push(...vals);
      } else {
        filterScopeInJs = true;
      }
    }
    sql += " ORDER BY id ASC";
    let rows = this.db
      .prepare(sql)
      .all(...params)
      .map((r) => ({
        id: Number(r.id),
        sessionId: r.session_id,
        speaker: r.speaker,
        target: r.target,
        valence: Number(r.valence),
        cue: r.cue,
        scope: normalizeScope(r.scope),
        meta: parseMeta(r.meta),
        createdAt: r.created_at
      }));
    if (filterScopeInJs) rows = rows.filter((f) => scopeSet.has(f.scope));
    return sinceMs === null ? rows : rows.filter((f) => matchesSince(f.createdAt, sinceMs));
  }

  // Backward-compatible aliases
  insertVibeSignal(sig) {
    return this.insertFeelSignal(sig);
  }

  loadVibeSignals(opts) {
    return this.loadFeelSignals(opts);
  }

  upsertSession({ id, title, summary = "", transcriptPath = "", scope = "", meta = {}, createdAt, embedding }) {
    const incomingScope = normalizeScope(scope);
    const incomingMeta = cloneJsonMeta(meta);
    const incomingCreatedIso =
      createdAt !== undefined && createdAt !== "" ? normalizeTimestampIso(createdAt, { fieldName: "createdAt" }) : null;

    this._transaction(
      () => {
        // Merge with an existing session row ONLY within the same scope (or when incoming
        // scope is omitted), so a follow-up save({ session }) preserves PreCompact's
        // transcriptPath, created_at, and summary embedding without leaking fields across scopes.
        const existing = this.db
          .prepare(
            "SELECT title, summary, transcript_path, scope, meta, created_at, embedding FROM sessions WHERE id = ?"
          )
          .get(id);

        const existingScope = existing ? normalizeScope(existing.scope) : "";
        const canMerge = Boolean(existing) && (!incomingScope || existingScope === incomingScope);
        const incomingTitle = String(title || "").trim();
        const incomingSummary = String(summary || "").trim();
        const incomingTranscript = String(transcriptPath || "").trim();

        const finalTitle = incomingTitle || (canMerge ? existing.title : "") || id;
        const finalSummary = incomingSummary || (canMerge ? existing.summary : "") || "";
        const finalTranscriptPath = incomingTranscript || (canMerge ? existing.transcript_path : "") || "";
        const finalScope = incomingScope || (canMerge ? existingScope : "");
        const finalMeta = canMerge ? { ...parseMeta(existing.meta), ...incomingMeta } : incomingMeta;
        const finalCreatedAt = (canMerge && existing.created_at) || incomingCreatedIso || new Date().toISOString();
        const keepExistingEmbedding =
          canMerge &&
          incomingSummary === "" &&
          Boolean(existing.summary) &&
          existing.embedding &&
          existing.embedding.byteLength >= 4;
        const finalEmbedding = keepExistingEmbedding ? existing.embedding : MemoryStore.packEmbedding(embedding);

        this.db
          .prepare(
            `INSERT OR REPLACE INTO sessions (id, title, summary, transcript_path, scope, meta, created_at, embedding)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?)`
          )
          .run(
            id,
            finalTitle,
            finalSummary,
            finalTranscriptPath,
            finalScope,
            JSON.stringify(finalMeta),
            finalCreatedAt,
            finalEmbedding
          );
      },
      { immediate: true }
    );
  }

  loadSessions({ scope, since } = {}) {
    const scopeSet = normalizeScopeFilter(scope);
    const sinceMs = parseSinceMs(since);
    if (scopeSet && scopeSet.size === 0) return [];
    const params = [];
    let filterScopeInJs = false;
    let sql = "SELECT * FROM sessions";
    if (scopeSet) {
      if (scopeSet.size <= MAX_SQL_IN_PARAMS) {
        const vals = [...scopeSet];
        sql += ` WHERE scope IN (${vals.map(() => "?").join(", ")})`;
        params.push(...vals);
      } else {
        filterScopeInJs = true;
      }
    }
    sql += " ORDER BY created_at ASC, rowid ASC";
    let rows = this.db
      .prepare(sql)
      .all(...params)
      .map((r) => ({
        id: r.id,
        title: r.title,
        summary: r.summary,
        transcriptPath: r.transcript_path,
        scope: normalizeScope(r.scope),
        meta: parseMeta(r.meta),
        createdAt: r.created_at,
        embedding: MemoryStore.unpackEmbedding(r.embedding)
      }));
    if (filterScopeInJs) rows = rows.filter((s) => scopeSet.has(s.scope));
    return sinceMs === null ? rows : rows.filter((s) => matchesSince(s.createdAt, sinceMs));
  }

  insertStyleTurn({ sessionId = "", scope = "", text, createdAt, embedding }) {
    const createdIso = normalizeTimestampIso(createdAt ?? new Date(), { fieldName: "createdAt" });
    this.db
      .prepare("INSERT INTO style_turns (session_id, scope, text, created_at, embedding) VALUES (?, ?, ?, ?, ?)")
      .run(sessionId, normalizeScope(scope), text, createdIso, MemoryStore.packEmbedding(embedding));
  }

  loadStyleTurns() {
    return this.db
      .prepare("SELECT * FROM style_turns ORDER BY id ASC")
      .all()
      .map((r) => ({
        id: Number(r.id),
        sessionId: r.session_id,
        scope: normalizeScope(r.scope),
        text: r.text,
        createdAt: r.created_at,
        embedding: MemoryStore.unpackEmbedding(r.embedding)
      }));
  }

  counts() {
    const activeMemories = Number(
      this.db.prepare("SELECT COUNT(*) AS n FROM memories WHERE is_active = 1").get()?.n ?? 0
    );
    const totalMemories = Number(this.db.prepare("SELECT COUNT(*) AS n FROM memories").get()?.n ?? 0);
    const feelSignals = Number(this.db.prepare("SELECT COUNT(*) AS n FROM feel_signals").get()?.n ?? 0);
    const sessions = Number(this.db.prepare("SELECT COUNT(*) AS n FROM sessions").get()?.n ?? 0);
    const styleTurns = Number(this.db.prepare("SELECT COUNT(*) AS n FROM style_turns").get()?.n ?? 0);
    return {
      activeMemories,
      totalMemories,
      feelSignals,
      vibeSignals: feelSignals,
      sessions,
      styleTurns
    };
  }
}
