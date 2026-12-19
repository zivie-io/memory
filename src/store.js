import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";

const nodeRequire = createRequire(import.meta.url);

function openSqliteDatabase(dbPath) {
  if (typeof globalThis.Bun !== "undefined") {
    const { Database } = nodeRequire("bun:sqlite");
    return new Database(dbPath, { create: true });
  }
  const { DatabaseSync } = nodeRequire("node:sqlite");
  return new DatabaseSync(dbPath);
}

/**
 * Per-repo SQLite store (`.zm/memory.db`) with FTS5 full-text search.
 * Works natively on both Bun (`bun:sqlite`) and Node 22.5+ (`node:sqlite`)
 * with zero extra native dependencies.
 */
export class MemoryStore {
  constructor(dbPath) {
    fs.mkdirSync(path.dirname(dbPath), { recursive: true });
    this.dbPath = dbPath;
    this.db = openSqliteDatabase(dbPath);
    this.db.exec("PRAGMA journal_mode = WAL;");
    this.db.exec("PRAGMA foreign_keys = ON;");
    this._migrate();
  }

  _transaction(fn) {
    this.db.exec("BEGIN");
    try {
      const result = fn();
      this.db.exec("COMMIT");
      return result;
    } catch (err) {
      try {
        this.db.exec("ROLLBACK");
      } catch {}
      throw err;
    }
  }

  _migrate() {
    this.db.exec(`
      CREATE TABLE IF NOT EXISTS memories (
        id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL DEFAULT '',
        kind TEXT NOT NULL DEFAULT 'fact',
        entity TEXT NOT NULL DEFAULT 'general',
        fact TEXT NOT NULL,
        supersedes TEXT NOT NULL DEFAULT '[]',
        is_active INTEGER NOT NULL DEFAULT 1,
        created_at TEXT NOT NULL,
        embedding BLOB NOT NULL
      );

      CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
        id UNINDEXED,
        entity,
        fact,
        tokenize = 'porter unicode61'
      );

      CREATE TABLE IF NOT EXISTS feel_signals (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL DEFAULT '',
        speaker TEXT NOT NULL DEFAULT 'User',
        target TEXT NOT NULL,
        valence REAL NOT NULL,
        cue TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL
      );

      CREATE TABLE IF NOT EXISTS sessions (
        id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        summary TEXT NOT NULL DEFAULT '',
        transcript_path TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL,
        embedding BLOB NOT NULL
      );

      CREATE TABLE IF NOT EXISTS style_turns (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL DEFAULT '',
        text TEXT NOT NULL,
        created_at TEXT NOT NULL,
        embedding BLOB NOT NULL
      );
    `);

    // Seamlessly migrate legacy `vibe_signals` table if opening an older prototype DB
    const legacy = this.db
      .prepare("SELECT name FROM sqlite_master WHERE type='table' AND name='vibe_signals'")
      .get();
    if (legacy) {
      const existingFeel = this.db.prepare("SELECT COUNT(*) AS n FROM feel_signals").get()?.n ?? 0;
      if (existingFeel === 0) {
        this.db.exec(`
          INSERT INTO feel_signals (session_id, speaker, target, valence, cue, created_at)
          SELECT session_id, speaker, target, valence, cue, created_at FROM vibe_signals ORDER BY id ASC;
        `);
      }
      this.db.exec("DROP TABLE vibe_signals;");
    }
  }

  close() {
    this.db.close();
  }

  static packEmbedding(arr) {
    const f32 = arr instanceof Float32Array ? arr : Float32Array.from(arr);
    return new Uint8Array(f32.buffer, f32.byteOffset, f32.byteLength);
  }

  static unpackEmbedding(blob) {
    if (!blob || blob.byteLength === 0) return new Float32Array(0);
    const ab = blob.buffer.slice(blob.byteOffset, blob.byteOffset + blob.byteLength);
    return new Float32Array(ab);
  }

  nextMemoryId() {
    const row = this.db.prepare("SELECT COUNT(*) AS n FROM memories").get();
    let n = Number(row?.n ?? 0) + 1;
    const check = this.db.prepare("SELECT 1 FROM memories WHERE id = ?");
    while (check.get(`m${n}`)) n++;
    return `m${n}`;
  }

  upsertMemory(mem) {
    const supersedes = Array.isArray(mem.supersedes) ? mem.supersedes : [];
    const blob = MemoryStore.packEmbedding(mem.embedding);
    this._transaction(() => {
      const deactivate = this.db.prepare("UPDATE memories SET is_active = 0 WHERE id = ?");
      const delFts = this.db.prepare("DELETE FROM memories_fts WHERE id = ?");
      for (const oldId of supersedes) {
        deactivate.run(String(oldId));
        delFts.run(String(oldId));
      }
      this.db
        .prepare(
          `INSERT OR REPLACE INTO memories
           (id, session_id, kind, entity, fact, supersedes, is_active, created_at, embedding)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`
        )
        .run(
          mem.id,
          mem.sessionId || "",
          mem.kind || "fact",
          mem.entity || "general",
          mem.fact,
          JSON.stringify(supersedes),
          mem.isActive === false ? 0 : 1,
          mem.createdAt || new Date().toISOString(),
          blob
        );
      delFts.run(mem.id);
      if (mem.isActive !== false) {
        this.db
          .prepare("INSERT INTO memories_fts (id, entity, fact) VALUES (?, ?, ?)")
          .run(mem.id, mem.entity || "general", mem.fact);
      }
    });
  }

  loadMemories({ activeOnly = true } = {}) {
    const sql = activeOnly
      ? "SELECT * FROM memories WHERE is_active = 1 ORDER BY rowid ASC"
      : "SELECT * FROM memories ORDER BY rowid ASC";
    return this.db
      .prepare(sql)
      .all()
      .map((r) => ({
        id: r.id,
        sessionId: r.session_id,
        kind: r.kind,
        entity: r.entity,
        fact: r.fact,
        supersedes: JSON.parse(r.supersedes || "[]"),
        isActive: Number(r.is_active) === 1,
        isBoundary: r.kind === "boundary" || r.fact.toUpperCase().startsWith("[DO NOT MENTION]"),
        isPrivacyBlock: r.kind === "private" || r.fact.toUpperCase().startsWith("[PRIVACY REDACT]"),
        createdAt: r.created_at,
        embedding: MemoryStore.unpackEmbedding(r.embedding)
      }));
  }

  ftsSearchMemories(query, limit = 20) {
    const tokens = String(query || "")
      .toLowerCase()
      .split(/[^a-z0-9_]+/)
      .filter((t) => t.length >= 2);
    if (tokens.length === 0) return new Map();
    const expr = tokens
      .slice(0, 10)
      .map((t) => `"${t}"`)
      .join(" OR ");
    try {
      const rows = this.db
        .prepare("SELECT id, bm25(memories_fts) AS rank FROM memories_fts WHERE memories_fts MATCH ? ORDER BY rank LIMIT ?")
        .all(expr, limit);
      const out = new Map();
      for (const r of rows) {
        // bm25 is more negative when better; normalize smoothly into (0, 1]
        const score = 1.0 / (1.0 + Math.exp(Number(r.rank) * 0.35));
        out.set(r.id, score);
      }
      return out;
    } catch {
      return new Map();
    }
  }

  forgetByIdOrTopic(idOrTopic) {
    const needle = String(idOrTopic || "").trim();
    if (!needle) return { removedMemories: 0, removedFeels: 0, removedVibes: 0 };
    const low = needle.toLowerCase();
    let removedMemories = 0;
    let removedFeels = 0;
    this._transaction(() => {
      const byId = this.db.prepare("SELECT id FROM memories WHERE lower(id) = ?").get(low);
      if (byId) {
        this.db.prepare("DELETE FROM memories WHERE id = ?").run(byId.id);
        this.db.prepare("DELETE FROM memories_fts WHERE id = ?").run(byId.id);
        removedMemories = 1;
      } else {
        const rows = this.db
          .prepare("SELECT id FROM memories WHERE lower(entity) LIKE ? OR lower(fact) LIKE ?")
          .all(`%${low}%`, `%${low}%`);
        const delMem = this.db.prepare("DELETE FROM memories WHERE id = ?");
        const delFts = this.db.prepare("DELETE FROM memories_fts WHERE id = ?");
        for (const r of rows) {
          delMem.run(r.id);
          delFts.run(r.id);
          removedMemories++;
        }
        const fRes = this.db
          .prepare("DELETE FROM feel_signals WHERE lower(target) LIKE ? OR lower(cue) LIKE ?")
          .run(`%${low}%`, `%${low}%`);
        removedFeels = Number(fRes?.changes ?? 0);
      }
    });
    return { removedMemories, removedFeels, removedVibes: removedFeels };
  }

  insertFeelSignal({ sessionId = "", speaker = "User", target, valence, cue = "", createdAt }) {
    this.db
      .prepare(
        `INSERT INTO feel_signals (session_id, speaker, target, valence, cue, created_at)
         VALUES (?, ?, ?, ?, ?, ?)`
      )
      .run(sessionId, speaker, target, valence, cue, createdAt || new Date().toISOString());
  }

  loadFeelSignals() {
    return this.db
      .prepare("SELECT * FROM feel_signals ORDER BY id ASC")
      .all()
      .map((r) => ({
        id: Number(r.id),
        sessionId: r.session_id,
        speaker: r.speaker,
        target: r.target,
        valence: Number(r.valence),
        cue: r.cue,
        createdAt: r.created_at
      }));
  }

  // Backward-compatible aliases
  insertVibeSignal(sig) {
    return this.insertFeelSignal(sig);
  }

  loadVibeSignals() {
    return this.loadFeelSignals();
  }

  upsertSession({ id, title, summary = "", transcriptPath = "", createdAt, embedding }) {
    this.db
      .prepare(
        `INSERT OR REPLACE INTO sessions (id, title, summary, transcript_path, created_at, embedding)
         VALUES (?, ?, ?, ?, ?, ?)`
      )
      .run(
        id,
        title || id,
        summary,
        transcriptPath,
        createdAt || new Date().toISOString(),
        MemoryStore.packEmbedding(embedding)
      );
  }

  loadSessions() {
    return this.db
      .prepare("SELECT * FROM sessions ORDER BY created_at ASC, rowid ASC")
      .all()
      .map((r) => ({
        id: r.id,
        title: r.title,
        summary: r.summary,
        transcriptPath: r.transcript_path,
        createdAt: r.created_at,
        embedding: MemoryStore.unpackEmbedding(r.embedding)
      }));
  }

  insertStyleTurn({ sessionId = "", text, createdAt, embedding }) {
    this.db
      .prepare("INSERT INTO style_turns (session_id, text, created_at, embedding) VALUES (?, ?, ?, ?)")
      .run(sessionId, text, createdAt || new Date().toISOString(), MemoryStore.packEmbedding(embedding));
  }

  loadStyleTurns() {
    return this.db
      .prepare("SELECT * FROM style_turns ORDER BY id ASC")
      .all()
      .map((r) => ({
        id: Number(r.id),
        sessionId: r.session_id,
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
