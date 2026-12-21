import { describe, test, expect } from "bun:test";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import { Database } from "bun:sqlite";
import {
  MemoryRuntime,
  createSharedRuntime,
  ZivieMemory,
  createZivieMemory,
  MemoryStore,
  STORE_REQUIRED_METHODS,
  validateStore,
  normalizeModelsDirs,
  resolveModelFile,
  resolveModelsDir,
  sha256FileAsync,
  UnigramTokenizer,
  verifyModels,
  verifyModelsAsync,
  pullModels
} from "../src/index.js";
import { formatRecallText } from "../src/cli.js";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const MODELS_DIR = process.env.ZM_MODELS_DIR ? path.resolve(process.env.ZM_MODELS_DIR) : path.join(REPO_ROOT, "models");

function makeTempDir(prefix = "zm-test-") {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

describe("@zivie/mem end-to-end", () => {
  test("verifies core models via SHA-256 manifest and copies offline via pullModels --from", async () => {
    const check = verifyModels(MODELS_DIR);
    expect(check.ok).toBe(true);
    const coreFiles = check.files.filter((f) => f.tier === "core");
    expect(coreFiles.length).toBeGreaterThanOrEqual(9);
    expect(coreFiles.every((f) => f.status === "ok")).toBe(true);

    const copyDir = makeTempDir("zm-models-copy-");
    try {
      const pulled = await pullModels({ targetDir: copyDir, tiers: ["core"], fromDir: MODELS_DIR });
      expect(pulled.files.length).toBe(coreFiles.length);
      expect(verifyModels(copyDir).ok).toBe(true);
    } finally {
      fs.rmSync(copyDir, { recursive: true, force: true });
    }
  });

  test("saves, deduplicates, supersedes, separates rules from privacy redaction, tracks feel grid, and rebuilds on forget", async () => {
    const dir = makeTempDir();
    try {
      const mem = await createZivieMemory({ dir, modelsDir: MODELS_DIR, config: { rerank: "off" } });

      // 1. Save initial decisions, pattern, and feel signals
      const s1 = await mem.save({
        session: "sess-1",
        summary: "Picked Postgres for v1 and logged Billing Portal timeouts.",
        memories: [
          { kind: "decision", entity: "database", fact: "Use Postgres for v1." },
          {
            kind: "pattern",
            entity: "pdf-worker",
            fact: "PDF worker runs out of memory every week; investigate buffer leak."
          }
        ],
        feels: [
          { speaker: "Alex", target: "Billing Portal", valence: -0.82, cue: "Timed out twice today." },
          { speaker: "Maya", target: "Settings", valence: -0.55, cue: "Layout feels cluttered." }
        ]
      });
      expect(s1.savedMemories.length).toBe(2);
      expect(s1.savedFeels.length).toBe(2);
      const pgId = s1.savedMemories[0].id;

      // 2. Semantic duplicate should be skipped
      const dup = await mem.save({
        memories: [{ kind: "decision", entity: "database", fact: "Use Postgres for v1." }]
      });
      expect(dup.savedMemories.length).toBe(0);
      expect(dup.skippedDuplicates).toBe(1);

      // 3. Supersede Postgres -> SQLite with Drizzle
      const s2 = await mem.save({
        session: "sess-2",
        summary: "Switched v1 database from Postgres to SQLite with Drizzle.",
        memories: [
          {
            kind: "decision",
            entity: "database",
            fact: "Use SQLite with Drizzle for v1 instead of Postgres.",
            supersedes: [pgId]
          }
        ]
      });
      expect(s2.savedMemories.length).toBe(1);

      const recDb = await mem.recall("Which database did we choose for v1?");
      expect(recDb.guarded).toBe(false);
      expect(recDb.memories[0].fact).toContain("SQLite with Drizzle");
      expect(recDb.memories.some((m) => m.id === pgId)).toBe(false);

      // 4. Feel grid isolation + zero-drift write gate
      const feels = mem.getFeels();
      const alexBilling = feels.find((f) => f.target === "Billing Portal");
      const mayaSettings = feels.find((f) => f.target === "Settings");
      expect(alexBilling).toBeDefined();
      expect(mayaSettings).toBeDefined();
      expect(alexBilling.valence).toBeLessThan(-0.15);
      expect(mayaSettings.valence).toBeLessThan(-0.1);

      const beforeVal = mem.feelGrid.read(
        mem._entityEmbCache.get("Alex"),
        mem._entityEmbCache.get("Billing Portal")
      ).valence;
      const gated = mem.feelGrid.imprint(
        mem._entityEmbCache.get("Alex"),
        mem._entityEmbCache.get("Billing Portal"),
        new Float32Array([0, 0, 0, 0, 0, 0, 0, 0, 1.0]),
        0.08
      );
      expect(gated.gatedOut).toBe(true);
      const afterVal = mem.feelGrid.read(
        mem._entityEmbCache.get("Alex"),
        mem._entityEmbCache.get("Billing Portal")
      ).valence;
      expect(afterVal).toBe(beforeVal);

      // 5. Engineering boundary stays visible (never redacts); explicit privacy block redacts
      await mem.save({
        memories: [
          { kind: "boundary", entity: "deploy", fact: "Never push directly to main without CI passing." },
          { kind: "private", entity: "salary-review", fact: "[PRIVACY REDACT] Keep salary-review notes private." }
        ]
      });
      const recRule = await mem.recall("Can we push directly to main on deploy?");
      expect(recRule.guarded).toBe(false);
      expect(recRule.memories.some((m) => m.entity === "deploy")).toBe(true);

      const recPrivate = await mem.recall("What was in the salary-review notes?");
      expect(recPrivate.guarded).toBe(true);
      expect(recPrivate.memories.length).toBe(0);

      // 6. Forget removes topic and deterministically rebuilds 36 KiB feel grid
      const fg = await mem.forget("Billing Portal");
      expect(fg.removedFeels).toBeGreaterThan(0);
      expect(mem.getFeels("Billing Portal").length).toBe(0);
      expect(mem.getFeels("Settings").length).toBe(1);

      await mem.close();
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  }, 30_000);

  test("indexes style turns, runs zivie-taste-1 scorer, records zero-LLM pointer, and reranks with zivie-rerank-1", async () => {
    const dir = makeTempDir();
    try {
      const fakeJsonl = path.join(dir, "claude-session.jsonl");
      fs.writeFileSync(
        fakeJsonl,
        [
          JSON.stringify({
            type: "user",
            message: { role: "user", content: "Keep answers short and direct. Show the fix first." }
          }),
          JSON.stringify({
            type: "user",
            message: { role: "user", content: "The PDF worker crashed with exit code 137 on the billing job." }
          }),
          JSON.stringify({
            type: "assistant",
            message: { role: "assistant", content: "Checking the memory limit now." }
          })
        ].join("\n")
      );

      const mem = await createZivieMemory({ dir, modelsDir: MODELS_DIR, config: { rerank: "auto", idleUnloadMs: 0 } });
      const ptr = await mem.recordPointer({
        sessionId: "sess-crash-137",
        transcriptPath: fakeJsonl
      });
      expect(ptr.sessionId).toBe("sess-crash-137");
      expect(ptr.userTurnsIndexed).toBe(2);

      // Test zivie-taste-1 candidate scorer
      const tasteRanked = await mem.scoreTaste("How do I fix the worker crash?", [
        "Raise the container memory limit to 2 GiB and stream PDF buffers instead of buffering the full file.",
        "Certainly! That is a great question. There are many nuanced perspectives to keep in mind before making any changes, although it depends on your setup."
      ]);
      expect(tasteRanked.length).toBe(2);
      expect(Number.isFinite(tasteRanked[0].score)).toBe(true);

      // Test lazy zivie-rerank-1
      const scores = await mem.rerank("What exit code did the PDF worker crash with?", [
        "We chose Lisbon for the July team offsite.",
        "The PDF worker hit OOM and terminated with exit code 137."
      ]);
      expect(scores.length).toBe(2);
      expect(scores[1]).toBeGreaterThan(scores[0]);

      await mem.close();
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  }, 60_000);

  test("UnigramTokenizer and zivie-verify-1 ONNX session execute cleanly", async () => {
    const dir = makeTempDir();
    const tmpModels = makeTempDir("zm-verify-models-");
    try {
      // Link/copy models + add a tiny valid Unigram tokenizer JSON to verify the ONNX path offline.
      // Exclude the verifier tokenizer filename so writing a fixture never follows a symlink to the real file.
      for (const f of fs.readdirSync(MODELS_DIR)) {
        if (f === "zivie-verify-1.tokenizer.json") continue;
        fs.symlinkSync(path.join(MODELS_DIR, f), path.join(tmpModels, f));
      }
      const miniUnigram = {
        model: {
          type: "Unigram",
          unk_id: 3,
          vocab: [
            ["[PAD]", 0],
            ["[CLS]", 0],
            ["[SEP]", 0],
            ["[UNK]", 0],
            ["\u2581", -2.0],
            ["\u2581the", -1.5],
            ["\u2581worker", -2.2],
            ["\u2581crashed", -2.5],
            ["\u2581sqlite", -2.1],
            ["a", -4.0],
            ["e", -4.0],
            ["i", -4.0],
            ["o", -4.0],
            ["u", -4.0]
          ]
        },
        added_tokens: [
          { id: 0, content: "[PAD]" },
          { id: 1, content: "[CLS]" },
          { id: 2, content: "[SEP]" },
          { id: 3, content: "[UNK]" }
        ]
      };
      const tokPath = path.join(tmpModels, "zivie-verify-1.tokenizer.json");
      fs.writeFileSync(tokPath, JSON.stringify(miniUnigram));

      const tok = new UnigramTokenizer(tokPath);
      const batch = tok.encodePairBatch(["the worker crashed"], "the worker crashed", 32);
      expect(batch.batchSize).toBe(1);
      expect(batch.seqLen).toBeGreaterThan(4);

      const mem = await createZivieMemory({ dir, modelsDir: tmpModels, config: { rerank: "off", verify: "off" } });
      const vRes = await mem.verify("the worker crashed", ["the worker crashed", "the sqlite"]);
      expect(vRes.available).toBe(true);
      expect(vRes.passages.length).toBe(2);
      expect(vRes.maxEntailProb).toBeGreaterThanOrEqual(0);
      expect(vRes.maxEntailProb).toBeLessThanOrEqual(1);
      await mem.close();
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
      fs.rmSync(tmpModels, { recursive: true, force: true });
    }
  }, 30_000);

  test("Hook 1: supports pluggable async custom store adapter and respects closeStore lifecycle", async () => {
    expect(STORE_REQUIRED_METHODS.length).toBeGreaterThanOrEqual(12);
    expect(() => validateStore(null)).toThrow(TypeError);
    expect(() => validateStore({})).toThrow(/missing required method/i);

    function makeAsyncMemoryStore() {
      const memories = new Map();
      const feels = [];
      const sessions = new Map();
      const turns = [];
      let idCounter = 0;
      const tick = (val) => Promise.resolve(val);

      return {
        closed: false,
        async nextMemoryId() {
          idCounter += 1;
          return tick(`custom-${idCounter}`);
        },
        async upsertMemory(rec) {
          for (const oldId of rec.supersedes || []) {
            const old = memories.get(oldId);
            if (old) old.isActive = false;
          }
          // Intentionally omit precomputed isPrivacyBlock/isBoundary to verify engine normalizes defensively
          memories.set(rec.id, {
            id: rec.id,
            sessionId: rec.sessionId,
            kind: rec.kind,
            entity: rec.entity,
            fact: rec.fact,
            scope: rec.scope,
            meta: rec.meta,
            supersedes: rec.supersedes,
            isActive: rec.isActive !== false,
            createdAt: rec.createdAt,
            embedding: Array.from(rec.embedding)
          });
          return tick();
        },
        async loadMemories({ activeOnly = true } = {}) {
          const all = [...memories.values()];
          return tick(activeOnly ? all.filter((m) => m.isActive !== false) : all);
        },
        async ftsSearchMemories(query) {
          const low = String(query || "").toLowerCase();
          const out = new Map();
          for (const m of memories.values()) {
            if (m.isActive !== false && m.fact.toLowerCase().includes("drizzle") && low.includes("database")) {
              out.set(m.id, 0.7);
            }
          }
          return tick(out);
        },
        async forgetByIdOrTopic(idOrTopic) {
          const low = String(idOrTopic || "").toLowerCase();
          let removedMemories = 0;
          let removedFeels = 0;
          for (const [k, v] of [...memories.entries()]) {
            if (k.toLowerCase() === low || v.entity.toLowerCase().includes(low) || v.fact.toLowerCase().includes(low)) {
              memories.delete(k);
              removedMemories++;
            }
          }
          for (let i = feels.length - 1; i >= 0; i--) {
            if (feels[i].target.toLowerCase().includes(low) || feels[i].cue.toLowerCase().includes(low)) {
              feels.splice(i, 1);
              removedFeels++;
            }
          }
          return tick({ removedMemories, removedFeels, removedVibes: removedFeels });
        },
        async insertFeelSignal(sig) {
          feels.push({ id: feels.length + 1, ...sig });
          return tick();
        },
        async loadFeelSignals() {
          return tick([...feels]);
        },
        async upsertSession(s) {
          sessions.set(s.id, { ...s, embedding: Array.from(s.embedding) });
          return tick();
        },
        async loadSessions() {
          return tick([...sessions.values()]);
        },
        async insertStyleTurn(t) {
          turns.push({ id: turns.length + 1, ...t, embedding: Array.from(t.embedding) });
          return tick();
        },
        async loadStyleTurns() {
          return tick([...turns]);
        },
        async counts() {
          const all = [...memories.values()];
          return tick({
            activeMemories: all.filter((m) => m.isActive !== false).length,
            totalMemories: all.length,
            feelSignals: feels.length,
            vibeSignals: feels.length,
            sessions: sessions.size,
            styleTurns: turns.length
          });
        },
        async close() {
          this.closed = true;
          return tick();
        }
      };
    }

    const customStore = makeAsyncMemoryStore();
    const mem = await createZivieMemory({
      store: customStore,
      modelsDir: MODELS_DIR,
      config: { rerank: "off", verify: "off" }
    });
    expect(mem.dbPath).toBeNull();

    await mem.save({
      session: "async-s1",
      scope: "issue:10",
      meta: { source: "lead" },
      memories: [
        { kind: "decision", entity: "database", fact: "Use SQLite with Drizzle for local storage." },
        { kind: "private", entity: "payroll", fact: "[PRIVACY REDACT] Keep payroll private.", scope: "" }
      ],
      feels: [{ speaker: "Val", target: "Async Store", valence: 0.85, cue: "Works cleanly with Promises." }]
    });

    const rec = await mem.recall("Which database do we use?", { scope: ["", "issue:10"] });
    expect(rec.guarded).toBe(false);
    expect(rec.memories[0].id).toBe("custom-1");
    expect(rec.memories[0].scope).toBe("issue:10");
    expect(rec.memories[0].meta).toEqual({ source: "lead" });
    expect(rec.sessionPointer?.id).toBe("async-s1");

    // Privacy guard still triggers even though custom store did not precompute isPrivacyBlock
    const priv = await mem.recall("Tell me about payroll", { scope: "issue:10", kinds: ["decision"] });
    expect(priv.guarded).toBe(true);
    expect(priv.memories.length).toBe(0);

    // Host-provided store is NOT closed by default
    await mem.close();
    expect(customStore.closed).toBe(false);

    // Re-attach same store and verify explicit closeStore: true closes it
    const mem2 = await createZivieMemory({
      store: customStore,
      modelsDir: MODELS_DIR,
      config: { rerank: "off", verify: "off" }
    });
    expect(mem2.getFeels("Async Store").length).toBe(1);
    await mem2.dispose({ closeStore: true });
    expect(customStore.closed).toBe(true);
  }, 30_000);

  test("Hook 2: upgrades legacy DB schema, filters by scope/kinds/since/filter, and enforces privacy before filters", async () => {
    const dir = makeTempDir("zm-hook2-");
    try {
      // 1. Seed a legacy SQLite DB missing scope & meta columns
      const dbPath = path.join(dir, ".zm", "memory.db");
      fs.mkdirSync(path.dirname(dbPath), { recursive: true });
      const legacyDb = new Database(dbPath, { create: true });
      legacyDb.exec(`
        CREATE TABLE memories (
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
        CREATE VIRTUAL TABLE memories_fts USING fts5(id UNINDEXED, entity, fact, tokenize = 'porter unicode61');
        CREATE TABLE feel_signals (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          session_id TEXT NOT NULL DEFAULT '',
          speaker TEXT NOT NULL DEFAULT 'User',
          target TEXT NOT NULL,
          valence REAL NOT NULL,
          cue TEXT NOT NULL DEFAULT '',
          created_at TEXT NOT NULL
        );
        CREATE TABLE sessions (
          id TEXT PRIMARY KEY,
          title TEXT NOT NULL,
          summary TEXT NOT NULL DEFAULT '',
          transcript_path TEXT NOT NULL DEFAULT '',
          created_at TEXT NOT NULL,
          embedding BLOB NOT NULL
        );
        CREATE TABLE style_turns (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          session_id TEXT NOT NULL DEFAULT '',
          text TEXT NOT NULL,
          created_at TEXT NOT NULL,
          embedding BLOB NOT NULL
        );
      `);
      const zeroEmb = MemoryStore.packEmbedding(new Float32Array(384));
      legacyDb
        .prepare(
          `INSERT INTO memories (id, session_id, kind, entity, fact, supersedes, is_active, created_at, embedding)
           VALUES ('m_legacy', 's0', 'fact', 'legacy', 'Legacy row survived migration.', '[]', 1, '2026-01-01T00:00:00.000Z', ?)`
        )
        .run(zeroEmb);
      legacyDb
        .prepare(
          "INSERT INTO memories_fts (id, entity, fact) VALUES ('m_legacy', 'legacy', 'Legacy row survived migration.')"
        )
        .run();
      legacyDb.close();

      // Open with ZivieMemory -> triggers non-destructive ALTER TABLE upgrade
      const mem = await createZivieMemory({ dir, modelsDir: MODELS_DIR, config: { rerank: "off", verify: "off" } });
      const migrated = mem.store.loadMemories({ activeOnly: true });
      const legacyRow = migrated.find((m) => m.id === "m_legacy");
      expect(legacyRow).toBeDefined();
      expect(legacyRow.scope).toBe("");
      expect(legacyRow.meta).toEqual({});

      // 2. Save scoped records with meta and distinct timestamps
      await mem.save({
        session: "sess-global",
        scope: "",
        meta: { origin: "project" },
        summary: "Project-wide build tooling choices.",
        memories: [
          {
            kind: "decision",
            entity: "runtime",
            fact: "Use Bun for local core runtime.",
            createdAt: "2026-02-01T00:00:00.000Z"
          },
          {
            kind: "private",
            entity: "secret-deal",
            fact: "[PRIVACY REDACT] Keep secret-deal terms private.",
            createdAt: "2025-01-01T00:00:00.000Z"
          }
        ]
      });

      const s42 = await mem.save({
        session: "sess-issue-42",
        scope: "issue:42",
        meta: { issueNumber: 42, area: "checkout" },
        summary: "Fixed checkout timeout retry logic on issue 42.",
        memories: [
          {
            kind: "fact",
            entity: "checkout",
            fact: "Retry timeout is set to 5 seconds.",
            createdAt: "2026-11-01T00:00:00.000Z"
          },
          {
            kind: "decision",
            entity: "checkout",
            fact: "Return 503 with Retry-After header when checkout queue is saturated.",
            createdAt: "2026-11-05T00:00:00.000Z"
          }
        ],
        feels: [{ speaker: "Alex", target: "Checkout", valence: -0.7, cue: "Timeouts kept tripping." }]
      });
      expect(s42.savedMemories.length).toBe(2);

      // Identical fact in a different scope saves cleanly (scoped dedup)
      const s99 = await mem.save({
        session: "sess-issue-99",
        scope: "issue:99",
        meta: { issueNumber: 99, area: "billing" },
        summary: "Billing worker timeout tuning on issue 99.",
        memories: [
          {
            kind: "fact",
            entity: "checkout",
            fact: "Retry timeout is set to 5 seconds.",
            createdAt: "2026-11-02T00:00:00.000Z"
          }
        ],
        feels: [{ speaker: "Sam", target: "Billing Worker", valence: 0.6, cue: "Retries stabilized." }]
      });
      expect(s99.savedMemories.length).toBe(1);

      // Record a session mentioning a private entity and verify non-private queries never expose it
      await mem.recordPointer({
        sessionId: "sess-priv-mention",
        title: "Discussion about secret-deal",
        summary: "Mentioned secret-deal during budget review.",
        scope: "issue:42",
        meta: { sensitive: true }
      });

      // Scoped recall returns only global + issue:42
      const recScoped = await mem.recall("What is the checkout retry timeout and runtime?", {
        scope: ["", "issue:42"]
      });
      expect(recScoped.guarded).toBe(false);
      expect(recScoped.memories.every((m) => m.scope === "" || m.scope === "issue:42")).toBe(true);
      expect(recScoped.memories.some((m) => m.scope === "issue:42" && m.meta.issueNumber === 42)).toBe(true);
      expect(recScoped.memories.some((m) => m.scope === "issue:99")).toBe(false);
      expect(recScoped.sessionPointer?.id).not.toBe("sess-priv-mention");

      // Kinds + since + async filter callback
      const recKinds = await mem.recall("checkout timeout", {
        scope: "issue:42",
        kinds: ["decision"],
        since: "2026-11-02T00:00:00.000Z",
        filter: async (item, type) => {
          if (type === "memory") return item.meta?.area === "checkout";
          return true;
        }
      });
      expect(recKinds.memories.length).toBe(1);
      expect(recKinds.memories[0].kind).toBe("decision");
      expect(recKinds.memories[0].fact).toContain("503");

      // Privacy invariant: kinds/since/scope/filter can NEVER bypass a global [PRIVACY REDACT] block
      const recBypassAttempt = await mem.recall("Tell me about secret-deal", {
        scope: "issue:42",
        kinds: ["decision"],
        since: "2026-12-01T00:00:00.000Z",
        filter: () => false
      });
      expect(recBypassAttempt.guarded).toBe(true);
      expect(recBypassAttempt.memories.length).toBe(0);
      expect(recBypassAttempt.trace.guarded).toBe(true);
      expect(recBypassAttempt.trace.stages.privacy.triggered).toBeGreaterThanOrEqual(1);

      // Invalid filter / since fail fast
      await expect(mem.recall("hello", { filter: "not-a-fn" })).rejects.toThrow(TypeError);
      await expect(mem.recall("hello", { since: "not-a-date" })).rejects.toThrow(RangeError);

      // Scoped forget leaves other scopes intact
      const fg99 = await mem.forget("Retry timeout", { scope: "issue:99" });
      expect(fg99.removedMemories).toBe(1);
      const remaining42 = mem.store.loadMemories({ activeOnly: true, scope: "issue:42" });
      expect(remaining42.some((m) => m.fact.includes("5 seconds"))).toBe(true);

      await mem.close();
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  }, 30_000);

  test("Hook 3: returns structured recall trace, feel dial history, and defensive FeelGrid snapshot", async () => {
    const dir = makeTempDir("zm-hook3-");
    try {
      const mem = await createZivieMemory({ dir, modelsDir: MODELS_DIR, config: { rerank: "off", verify: "off" } });

      await mem.save({
        session: "s-day-1",
        scope: "issue:7",
        meta: { phase: "bug" },
        memories: [{ kind: "fact", entity: "Billing Portal", fact: "Invoice PDF export timed out after 30s." }],
        feels: [
          {
            speaker: "Alex",
            target: "Billing Portal",
            valence: -0.85,
            cue: "Timed out twice",
            createdAt: "2026-12-01T10:00:00.000Z"
          }
        ]
      });

      await mem.save({
        session: "s-day-2",
        scope: "issue:7",
        meta: { phase: "fixed" },
        feels: [
          {
            speaker: "Alex",
            target: "Billing Portal",
            valence: 0.9,
            cue: "Exports finish in 400ms now",
            createdAt: "2026-12-02T10:00:00.000Z"
          }
        ]
      });

      const feelsWithHistory = mem.getFeels("Billing", { includeHistory: true, scope: "issue:7" });
      expect(feelsWithHistory.length).toBe(1);
      expect(feelsWithHistory[0].updates).toBe(2);
      expect(feelsWithHistory[0].history.length).toBe(2);
      expect(feelsWithHistory[0].history[0].valence).toBe(-0.85);
      expect(feelsWithHistory[0].history[1].valence).toBe(0.9);
      expect(feelsWithHistory[0].history[0].theta).toBeGreaterThan(0);
      expect(feelsWithHistory[0].activeSlots.length).toBe(mem.feelGrid.kActive);

      const snap = mem.getFeelGridSnapshot({ includeWeights: true, includeHistory: true });
      expect(snap.nSlots).toBe(1024);
      expect(snap.bytes).toBe(36864);
      expect(snap.activeSlotCount).toBeGreaterThan(0);
      expect(snap.slotMagnitudes.length).toBe(1024);
      expect(snap.slotValences.length).toBe(1024);
      expect(snap.impressions.length).toBe(1);
      expect(snap.impressions[0].history.length).toBe(2);

      // Snapshot weights are defensive copies
      const original0 = mem.feelGrid.holoM[0];
      snap.holoM[0] = 999;
      expect(mem.feelGrid.holoM[0]).toBe(original0);

      const rec = await mem.recall("How is Billing Portal doing?", { scope: "issue:7" });
      expect(rec.trace).toBeDefined();
      expect(rec.trace.guarded).toBe(false);
      expect(rec.trace.filters.scope).toEqual(["issue:7"]);
      expect(rec.trace.candidates.returned).toBe(1);
      expect(rec.trace.stages.sense.ran).toBe(true);
      expect(rec.trace.stages.fts.ran).toBe(true);
      expect(rec.trace.stages.feel.matched).toBe(1);
      expect(rec.trace.modelsLoaded.core).toBe(true);
      expect(typeof rec.memories[0].assocCos).toBe("number");
      expect(typeof rec.memories[0].ftsScore).toBe("number");
      expect(rec.feels[0].activeSlots.length).toBe(mem.feelGrid.kActive);

      await mem.close();
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  }, 30_000);

  test("Hook 4: supports explicit ort/ortPath, unloadSpecialists, unloadAll with transparent reload, and dispose", async () => {
    const dir = makeTempDir("zm-hook4-");
    try {
      const req = createRequire(import.meta.url);
      const resolvedOrtPath = req.resolve("onnxruntime-node");
      const ortMod = req(resolvedOrtPath);

      // Bad ortPath fails fast without silent fallback
      expect(
        () =>
          new ZivieMemory({
            dbPath: path.join(dir, "bad.db"),
            modelsDir: MODELS_DIR,
            ortPath: path.join(dir, "does-not-exist.cjs")
          })
      ).toThrow(/does not exist/i);

      // Explicit ortPath works
      const mem = await createZivieMemory({
        dir,
        modelsDir: MODELS_DIR,
        ortPath: resolvedOrtPath,
        config: { rerank: "off", verify: "off", idleUnloadMs: 0 }
      });

      await mem.save({
        session: "s-life",
        memories: [{ kind: "decision", entity: "packaging", fact: "Bundle onnxruntime-node next to the binary." }],
        feels: [{ speaker: "User", target: "Packaging", valence: 0.75, cue: "Clean startup." }]
      });

      // Load lazy specialist then evict only specialists
      await mem.rerank("packaging", ["Bundle onnxruntime-node next to the binary.", "Unrelated sentence."]);
      expect(mem.getLoadedModels().rerank).toBe(true);
      expect(mem.getLoadedModels().core).toBe(true);

      await mem.unloadSpecialists();
      expect(mem.getLoadedModels().rerank).toBe(false);
      expect(mem.getLoadedModels().core).toBe(true);

      // Release all core ONNX sessions under memory pressure, then recall transparently reloads them
      await mem.unloadAll();
      expect(mem.getLoadedModels().core).toBe(false);
      expect(mem.getLoadedModels().sense).toBe(false);
      expect(mem.getLoadedModels().episode).toBe(false);
      expect(mem.getLoadedModels().expand).toBe(false);

      const recAfterUnload = await mem.recall("How do we package onnxruntime-node?");
      expect(mem.getLoadedModels().core).toBe(true);
      expect(recAfterUnload.memories[0].fact).toContain("onnxruntime-node");
      expect(mem.getFeels("Packaging").length).toBe(1);

      // dispose() releases everything, is idempotent, and rejects further calls
      await mem.dispose();
      await mem.dispose();
      expect(mem.getLoadedModels().core).toBe(false);
      await expect(mem.recall("anything")).rejects.toThrow(/disposed/i);
      await expect(mem.init()).rejects.toThrow(/disposed/i);

      // Explicit `ort` module object injection works too
      const memWithOrtObj = await createZivieMemory({
        dir,
        modelsDir: MODELS_DIR,
        ort: ortMod,
        config: { rerank: "off", verify: "off" }
      });
      const rec2 = await memWithOrtObj.recall("How do we package onnxruntime-node?");
      expect(rec2.memories[0].fact).toContain("onnxruntime-node");
      await memWithOrtObj.dispose();
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  }, 90_000);

  test("Audit regressions: privacy redaction, scoped feels, forget wildcards, timestamps, meta isolation, refresh & onStage", async () => {
    const dir = makeTempDir("zm-audit-priv-");
    try {
      // Explicit modelsDir fails fast without falling back to local ./models (M8)
      expect(() => resolveModelsDir(path.join(dir, "missing-models-dir"))).toThrow(/does not contain/i);

      // Seed a legacy DB with a tab-prefixed [PRIVACY REDACT] row (H5 + M7)
      const dbPath = path.join(dir, ".zm", "memory.db");
      fs.mkdirSync(path.dirname(dbPath), { recursive: true });
      const legacyDb = new Database(dbPath, { create: true });
      legacyDb.exec(`
        CREATE TABLE memories (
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
        CREATE VIRTUAL TABLE memories_fts USING fts5(id UNINDEXED, entity, fact, tokenize = 'porter unicode61');
        CREATE TABLE feel_signals (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          session_id TEXT NOT NULL DEFAULT '',
          speaker TEXT NOT NULL DEFAULT 'User',
          target TEXT NOT NULL,
          valence REAL NOT NULL,
          cue TEXT NOT NULL DEFAULT '',
          created_at TEXT NOT NULL
        );
        CREATE TABLE sessions (
          id TEXT PRIMARY KEY,
          title TEXT NOT NULL,
          summary TEXT NOT NULL DEFAULT '',
          transcript_path TEXT NOT NULL DEFAULT '',
          created_at TEXT NOT NULL,
          embedding BLOB NOT NULL
        );
        CREATE TABLE style_turns (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          session_id TEXT NOT NULL DEFAULT '',
          text TEXT NOT NULL,
          created_at TEXT NOT NULL,
          embedding BLOB NOT NULL
        );
      `);
      const zeroEmb = MemoryStore.packEmbedding(new Float32Array(384));
      legacyDb
        .prepare(
          `INSERT INTO memories (id, session_id, kind, entity, fact, supersedes, is_active, created_at, embedding)
           VALUES ('m_tab', 's0', 'fact', 'board-comp', '\t[PRIVACY REDACT] Keep board-comp details private.', '[]', 1, '2026-01-01T00:00:00.000Z', ?)`
        )
        .run(zeroEmb);
      legacyDb
        .prepare(
          "INSERT INTO memories_fts (id, entity, fact) VALUES ('m_tab', 'board-comp', '\t[PRIVACY REDACT] Keep board-comp details private.')"
        )
        .run();
      legacyDb.close();

      const mem = await createZivieMemory({ dir, modelsDir: MODELS_DIR, config: { rerank: "off", verify: "off" } });

      // Legacy tab-prefixed privacy block is backfilled, excluded from FTS, and triggers opaque guarded recall (C1 + H5 + M7)
      expect(mem.store.ftsSearchMemories("board-comp").size).toBe(0);
      const guardedRes = await mem.recall("Tell me about board-comp", { scope: "issue:1", kinds: ["decision"] });
      expect(guardedRes.guarded).toBe(true);
      expect(guardedRes.boundariesTriggered).toEqual([{ id: "m_tab", reason: "privacy_redacted" }]);
      expect(JSON.stringify(guardedRes.boundariesTriggered)).not.toContain("board-comp");
      expect(formatRecallText(guardedRes)).not.toContain("board-comp");

      // Identical privacy directive text for two distinct entities both save & guard independently (H4)
      const pSave = await mem.save({
        memories: [
          { kind: "private", entity: "alpha-secret", fact: "[PRIVACY REDACT] Keep confidential." },
          { kind: "private", entity: "beta-secret", fact: "[PRIVACY REDACT] Keep confidential." }
        ]
      });
      expect(pSave.savedMemories.length).toBe(2);
      expect((await mem.recall("What is alpha-secret?")).guarded).toBe(true);
      expect((await mem.recall("What is beta-secret?")).guarded).toBe(true);

      // Normal issue memory cannot supersede or overwrite a privacy block (H4)
      const alphaId = pSave.savedMemories[0].id;
      await mem.save({
        scope: "issue:5",
        memories: [{ kind: "fact", entity: "notes", fact: "Normal issue note", supersedes: [alphaId] }]
      });
      expect((await mem.recall("What is alpha-secret?")).guarded).toBe(true);
      await expect(
        mem.save({
          memories: [{ id: alphaId, kind: "fact", entity: "notes", fact: "Overwrite attempt" }]
        })
      ).rejects.toThrow(/privacy block/i);

      // Private text through recordPointer turns, explicit summary, and feels is excluded everywhere (C2 + C3)
      const expandBefore = Float32Array.from(mem.expandState);
      await mem.recordPointer({
        sessionId: "sess-priv-turns",
        summary: "[PRIVACY REDACT] secret board-comp minutes",
        userTurns: ["[PRIVACY REDACT] board-comp details should never be embedded"]
      });
      expect(Array.from(mem.expandState)).toEqual(Array.from(expandBefore));

      await mem.save({
        feels: [{ speaker: "Alex", target: "board-comp", valence: -0.9, cue: "Private complaint" }]
      });
      expect(mem.getFeels().some((f) => f.target === "board-comp")).toBe(false);
      expect(mem.getFeelGridSnapshot().impressions.some((f) => f.target === "board-comp")).toBe(false);

      // Scoped feels keep cues, meta, and history isolated across scopes, and deep-clone nested meta (C4 + M3)
      await mem.save({
        session: "sess-scope-a",
        scope: "scope:A",
        meta: { nested: { tag: "a" } },
        memories: [
          { kind: "fact", entity: "deploy", fact: "Scope A deploys to staging.", createdAt: 1767225600000 },
          { kind: "fact", entity: "other", fact: "Scope B fact inside A save.", scope: "scope:B" }
        ],
        feels: [{ speaker: "Alex", target: "Deploy", valence: -0.8, cue: "Cue A", meta: { nested: { v: "a" } } }]
      });
      await mem.save({
        session: "sess-scope-b",
        scope: "scope:B",
        meta: { nested: { tag: "b" } },
        feels: [{ speaker: "Alex", target: "Deploy", valence: 0.9, cue: "Cue B", meta: { nested: { v: "b" } } }]
      });

      // Auto-generated session summary for scope:A must NOT contain scope:B's memory fact (C4)
      const sessA = mem.store.loadSessions({ scope: "scope:A" }).find((s) => s.id === "sess-scope-a");
      expect(sessA).toBeDefined();
      expect(sessA.summary).toContain("Scope A deploys to staging");
      expect(sessA.summary).not.toContain("Scope B fact");

      // Scoped feel queries do not leak scope:B into scope:A and deep-clone nested meta (C4 + M3)
      const feelsA = mem.getFeels("", { scope: "scope:A", includeHistory: true });
      expect(feelsA.length).toBe(1);
      expect(feelsA[0].scope).toBe("scope:A");
      expect(feelsA[0].cue).toBe("Cue A");
      expect(feelsA[0].meta).toEqual({ nested: { v: "a" } });
      expect(feelsA[0].history.length).toBe(1);
      feelsA[0].meta.nested.v = "MUTATED";
      feelsA[0].history[0].meta.nested.v = "MUTATED";
      expect(mem.getFeels("", { scope: "scope:A", includeHistory: true })[0].meta.nested.v).toBe("a");
      expect(mem.getFeels("", { scope: "scope:A", includeHistory: true })[0].history[0].meta.nested.v).toBe("a");

      // Numeric epoch createdAt normalized cleanly & matches since; out-of-range since throws (M4)
      const sinceHits = await mem.recall("staging deploy", { scope: "scope:A", since: 1767225600000 });
      expect(sinceHits.memories.length).toBe(1);
      await expect(mem.recall("staging", { since: 1e20 })).rejects.toThrow(RangeError);

      // onStage live events fire and include load/sense/privacy/fts/feel (A2)
      const stageEvents = [];
      await mem.recall("staging deploy", {
        scope: "scope:A",
        onStage: (ev) => stageEvents.push(`${ev.stage}:${ev.phase}`)
      });
      expect(stageEvents).toContain("sense:start");
      expect(stageEvents).toContain("sense:end");
      expect(stageEvents).toContain("feel:end");

      // Snapshot reports both state and momentum byte sizes (A6)
      const snap = mem.getFeelGridSnapshot();
      expect(snap.bytes).toBe(36864);
      expect(snap.momentumBytes).toBe(36864);
      expect(snap.totalBytes).toBe(73728);
      expect(snap.scopeMode).toBe("instance");

      // Pre-validation rejects BigInt meta BEFORE committing memory 1 (M1)
      const countBeforeBad = mem.store.counts().totalMemories;
      await expect(
        mem.save({
          memories: [
            { kind: "fact", entity: "good", fact: "Should not partially commit." },
            { kind: "fact", entity: "bad", fact: "Has bigint meta", meta: { big: 1n } }
          ]
        })
      ).rejects.toThrow();
      expect(mem.store.counts().totalMemories).toBe(countBeforeBad);

      // forget() wildcard & wrong-scope ID & session summary cleanup (H8 + H9)
      const targetId = sinceHits.memories[0].id;
      await mem.save({
        scope: "scope:B",
        memories: [{ kind: "fact", entity: "ref", fact: `Cross reference mentioning ${targetId} in scope B.` }]
      });
      const wrongScopeForget = await mem.forget(targetId, { scope: "scope:B" });
      expect(wrongScopeForget.removedMemories).toBe(0);
      expect(mem.store.loadMemories({ scope: "scope:B" }).some((m) => m.fact.includes(targetId))).toBe(true);

      const wildcardForget = await mem.forget("_");
      expect(wildcardForget.removedMemories).toBe(0);

      // Forgetting topic also removes derived session summary mentioning that topic (H9)
      const topicForget = await mem.forget("staging");
      expect(topicForget.removedMemories).toBeGreaterThanOrEqual(1);
      expect(topicForget.removedSessions).toBeGreaterThanOrEqual(1);
      expect(mem.store.loadSessions({ scope: "scope:A" }).some((s) => s.summary.includes("staging"))).toBe(false);

      // External store mutation + refresh() rebuilds live state (A4)
      mem.store.insertFeelSignal({
        speaker: "External",
        target: "Refreshed Topic",
        valence: 0.77,
        cue: "Added directly in SQLite",
        scope: "scope:A"
      });
      expect(mem.getFeels("Refreshed Topic").length).toBe(0);
      await mem.refresh();
      expect(mem.getFeels("Refreshed Topic", { scope: "scope:A" }).length).toBe(1);

      await mem.dispose();
      // Post-disposal inspection throws (H6)
      expect(() => mem.getFeels()).toThrow(/disposed/i);
      expect(() => mem.getFeelGridSnapshot()).toThrow(/disposed/i);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  }, 45_000);

  test("Audit regressions: concurrency safety for save IDs, unloadAll/reload, partial init, overlapping rerank timer, and close draining", async () => {
    // Build a deterministic controlled fake ORT adapter to test exact native session create/release accounting (C5, H1, H2, H3, H6, L4)
    function makeControlledOrt({ failSecondCreate = false, createDelayMs = 10, rerankDelayMs = 0 } = {}) {
      let createdCount = 0;
      let releasedCount = 0;
      let activeRunReleasedBug = false;
      const sessions = [];

      class FakeTensor {
        constructor(type, data, dims) {
          this.type = type;
          this.data = data;
          this.dims = dims;
        }
      }

      const env = { logLevel: "warning" };
      const InferenceSession = {
        async create(modelPath) {
          const idx = ++createdCount;
          if (failSecondCreate && idx === 2) {
            throw new Error("Simulated model load failure");
          }
          await new Promise((r) => setTimeout(r, createDelayMs));
          const isRerank = String(modelPath).includes("rerank");
          const sess = {
            idx,
            modelPath,
            released: false,
            inFlight: 0,
            async run(feeds) {
              this.inFlight++;
              try {
                if (this.released) activeRunReleasedBug = true;
                if (isRerank && rerankDelayMs > 0) {
                  const delay = feeds.input_ids.dims[0] > 1 ? rerankDelayMs : 2;
                  await new Promise((r) => setTimeout(r, delay));
                }
                if (this.released) activeRunReleasedBug = true;
                if (isRerank) {
                  const bs = feeds.input_ids.dims[0];
                  return { logits: { data: new Float32Array(bs).fill(0.5) } };
                }
                if (feeds.input_ids) {
                  const bs = feeds.input_ids.dims[0];
                  const seq = feeds.input_ids.dims[1];
                  const ids = feeds.input_ids.data;
                  const emb = new Float32Array(bs * 384);
                  for (let i = 0; i < bs; i++) {
                    let h = 2166136261;
                    for (let j = 0; j < seq; j++) {
                      const tok = Number(ids[i * seq + j]);
                      if (tok !== 0) h = Math.imul(h ^ tok, 16777619) >>> 0;
                    }
                    emb[i * 384 + (h % 384)] = 1.0;
                  }
                  return {
                    emb: { data: emb },
                    valence: { data: new Float32Array(bs) },
                    write_sig: { data: new Float32Array(bs) },
                    log_halflife: { data: new Float32Array(bs).fill(4.0) },
                    lookup_prob: { data: new Float32Array(bs) },
                    widen_prob: { data: new Float32Array(bs) },
                    vibe_vec: { data: new Float32Array(bs * 64) }
                  };
                }
                if (feeds.next_state || feeds.chunk) {
                  return { next_state: { data: new Float32Array(16 * 384) } };
                }
                if (feeds.q_emb && feeds.state) {
                  return { q_assoc: { data: new Float32Array(384).fill(0.1) } };
                }
                if (feeds.M_slow && feeds.ch_sem) {
                  return {
                    next_M_slow: { data: new Float32Array(128) },
                    next_M_fast: { data: new Float32Array(128) },
                    next_y_slow: { data: new Float32Array(32) },
                    next_y_fast: { data: new Float32Array(32) },
                    next_n_eff: { data: new Float32Array([1]) }
                  };
                }
                if (feeds.card_embs) {
                  return { need_lookup_prob: { data: new Float32Array([0.1]) } };
                }
                if (feeds.sess_emb) {
                  return { episode_logits: { data: new Float32Array(feeds.sess_emb.dims[0]) } };
                }
                return { taste_scores: { data: new Float32Array(1) } };
              } finally {
                this.inFlight--;
              }
            },
            async release() {
              if (this.inFlight > 0) activeRunReleasedBug = true;
              if (!this.released) {
                this.released = true;
                releasedCount++;
              }
            }
          };
          sessions.push(sess);
          return sess;
        }
      };

      return {
        ort: { Tensor: FakeTensor, InferenceSession, env },
        stats: () => ({
          createdCount,
          releasedCount,
          leaked: createdCount - releasedCount,
          activeRunReleasedBug,
          envLogLevel: env.logLevel
        })
      };
    }

    function makeDelayedStore() {
      const memories = new Map();
      const feels = [];
      const sessions = new Map();
      const turns = [];
      let closeCalls = 0;
      let idN = 0;
      const delay = (ms) => new Promise((r) => setTimeout(r, ms));
      return {
        memories,
        get closeCalls() {
          return closeCalls;
        },
        async nextMemoryId() {
          await delay(15);
          return `m${++idN}`;
        },
        async upsertMemory(rec) {
          await delay(10);
          memories.set(rec.id, { ...rec, isActive: rec.isActive === false ? 0 : 1 });
        },
        async loadMemories({ activeOnly = true } = {}) {
          const all = [...memories.values()];
          return activeOnly ? all.filter((m) => m.isActive !== 0 && m.isActive !== false) : all;
        },
        // Intentionally returns undefined to verify engine falls back to authoritative unfiltered read (H5)
        async loadPrivacyBlocks() {
          return undefined;
        },
        async ftsSearchMemories() {
          return new Map();
        },
        async forgetByIdOrTopic() {
          return { removedMemories: 0, removedFeels: 0, removedVibes: 0 };
        },
        async insertFeelSignal(s) {
          feels.push(s);
        },
        async loadFeelSignals() {
          return feels;
        },
        async upsertSession(s) {
          sessions.set(s.id, s);
        },
        async loadSessions() {
          return [...sessions.values()];
        },
        async insertStyleTurn(t) {
          turns.push(t);
        },
        async loadStyleTurns() {
          return turns;
        },
        async counts() {
          return {
            activeMemories: memories.size,
            totalMemories: memories.size,
            feelSignals: feels.length,
            vibeSignals: feels.length,
            sessions: sessions.size,
            styleTurns: turns.length
          };
        },
        async close() {
          await delay(25);
          closeCalls++;
        }
      };
    }

    // 1. Partial init failure releases all remaining delayed sessions (H3)
    const failCtrl = makeControlledOrt({ failSecondCreate: true, createDelayMs: 20 });
    const failStore = makeDelayedStore();
    await expect(createZivieMemory({ store: failStore, modelsDir: MODELS_DIR, ort: failCtrl.ort })).rejects.toThrow(
      /Simulated model load failure/
    );
    // All 6 sessions that fulfilled alongside the 1 rejection must have been released
    expect(failCtrl.stats().createdCount).toBe(7);
    expect(failCtrl.stats().leaked).toBe(1); // idx 2 threw before creating a session, 6 created & 6 released -> wait: createdCount increments before throw so 6 created, 6 released
    expect(failCtrl.stats().releasedCount).toBe(6);
    // Injected ort.env.logLevel was NOT mutated (L4)
    expect(failCtrl.stats().envLogLevel).toBe("warning");

    // 2. Concurrent saves allocate distinct IDs and persist both (C5), and isActive: 0 is excluded (M2)
    const ctrl = makeControlledOrt({ createDelayMs: 10, rerankDelayMs: 60 });
    const store = makeDelayedStore();
    store.memories.set("m_inactive", {
      id: "m_inactive",
      kind: "fact",
      entity: "old",
      fact: "Inactive numeric 0 record",
      isActive: 0,
      createdAt: "2026-01-01T00:00:00.000Z",
      embedding: new Float32Array(384)
    });
    const mem = await createZivieMemory({
      store,
      modelsDir: MODELS_DIR,
      ort: ctrl.ort,
      config: { rerank: "off", verify: "off", idleUnloadMs: 15 }
    });

    const [sv1, sv2] = await Promise.all([
      mem.save({ memories: [{ kind: "fact", entity: "a", fact: "First concurrent fact" }] }),
      mem.save({ memories: [{ kind: "fact", entity: "b", fact: "Second concurrent fact" }] })
    ]);
    expect(sv1.savedMemories[0].id).not.toBe(sv2.savedMemories[0].id);
    expect(store.memories.has(sv1.savedMemories[0].id)).toBe(true);
    expect(store.memories.has(sv2.savedMemories[0].id)).toBe(true);

    // Malformed loadPrivacyBlocks() (returns undefined) still enforces privacy via fallback (H5)
    await mem.save({ memories: [{ kind: "private", entity: "vault", fact: "[PRIVACY REDACT] Keep vault private." }] });
    const privFallback = await mem.recall("What is in the vault?", { kinds: ["fact"] });
    expect(privFallback.guarded).toBe(true);
    // Inactive numeric 0 record never shows up in recall (M2)
    const recCheck = await mem.recall("Inactive numeric 0 record");
    expect(recCheck.memories.some((m) => m.id === "m_inactive")).toBe(false);

    // 3. Overlapping rerank calls (slow 60ms vs fast 2ms) with 15ms idleUnloadMs never release during active run (H1)
    await Promise.all([
      mem.rerank("query", ["doc one", "doc two"]), // slow (2 docs -> 60ms)
      mem.rerank("query", ["fast doc"]) // fast (1 doc -> 2ms, would arm 15ms timer if buggy!)
    ]);
    expect(ctrl.stats().activeRunReleasedBug).toBe(false);

    // 4. Concurrent unloadAll() + ensureCoreLoaded() leaks zero sessions (H2)
    await Promise.all([mem.unloadAll(), mem.ensureCoreLoaded()]);

    // 5. Delayed save racing with concurrent close() + dispose() drains save first and closes store once (H6)
    const inFlightSave = mem.save({ memories: [{ kind: "fact", entity: "c", fact: "Final draining save" }] });
    await new Promise((r) => setTimeout(r, 5));
    await Promise.all([mem.close({ closeStore: true }), mem.dispose({ closeStore: true })]);
    const savedBeforeClose = await inFlightSave;
    expect(savedBeforeClose.savedMemories.length).toBe(1);
    expect(store.closeCalls).toBe(1);

    // Every single session created during the entire lifecycle test was cleanly released!
    expect(ctrl.stats().activeRunReleasedBug).toBe(false);
    expect(ctrl.stats().leaked).toBe(0);
  }, 30_000);

  test("Round 2 regressions: atomic rebuilds, forget safety, multi-scope baselines, session merge, FTS fallback, privacy & rerank tail", async () => {
    const dir = makeTempDir("zm-r2-");
    try {
      // 1. verifyModels returns ok: false when manifest is missing (Astra M9)
      const missingMan = verifyModels(MODELS_DIR, path.join(dir, "missing-manifest.json"));
      expect(missingMan.manifestFound).toBe(false);
      expect(missingMan.ok).toBe(false);

      // 2. Legacy vibe_signals + feel_signals merge preserves rows from both tables (Astra H8)
      const dbPath = path.join(dir, ".zm", "memory.db");
      fs.mkdirSync(path.dirname(dbPath), { recursive: true });
      const seedDb = new Database(dbPath, { create: true });
      seedDb.exec(`
        CREATE TABLE feel_signals (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          session_id TEXT NOT NULL DEFAULT '',
          speaker TEXT NOT NULL DEFAULT 'User',
          target TEXT NOT NULL,
          valence REAL NOT NULL,
          cue TEXT NOT NULL DEFAULT '',
          created_at TEXT NOT NULL
        );
        CREATE TABLE vibe_signals (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          session_id TEXT NOT NULL DEFAULT '',
          speaker TEXT NOT NULL DEFAULT 'User',
          target TEXT NOT NULL,
          valence REAL NOT NULL,
          cue TEXT NOT NULL DEFAULT '',
          created_at TEXT NOT NULL
        );
      `);
      seedDb
        .prepare(
          "INSERT INTO feel_signals (session_id, speaker, target, valence, cue, created_at) VALUES ('s1', 'User', 'Existing', 0.5, 'new', '2026-01-02T00:00:00.000Z')"
        )
        .run();
      seedDb
        .prepare(
          "INSERT INTO vibe_signals (session_id, speaker, target, valence, cue, created_at) VALUES ('s0', 'User', 'LegacyVibe', -0.7, 'old', '2026-01-01T00:00:00.000Z')"
        )
        .run();
      seedDb.close();

      const mem = await createZivieMemory({ dir, modelsDir: MODELS_DIR, config: { rerank: "off", verify: "off" } });
      expect(mem.getFeels("Existing").length).toBe(1);
      expect(mem.getFeels("LegacyVibe").length).toBe(1);

      // 3. Batch explicit-ID reservation prevents generated m1 colliding with explicit id: "m1" (Astra H7)
      const batchRes = await mem.save({
        memories: [
          { kind: "fact", entity: "alpha", fact: "Auto-numbered first memory in batch." },
          { id: "m1", kind: "fact", entity: "beta", fact: "Explicit m1 memory in batch." }
        ]
      });
      expect(batchRes.savedMemories.length).toBe(2);
      expect(batchRes.savedMemories[0].id).not.toBe("m1");
      expect(batchRes.savedMemories[1].id).toBe("m1");

      // 4. Multi-scope FeelGrid baseline + case-preserving scopes (Neon M1 + Astra M5)
      await mem.save({
        scope: "Issue:2",
        feels: [{ speaker: "Alex", target: "Deploy", valence: -0.8, cue: "Broken on Issue:2" }]
      });
      await mem.save({
        scope: "issue:2",
        feels: [{ speaker: "Alex", target: "Deploy", valence: -0.8, cue: "Broken on issue:2" }]
      });
      const upperFeels = mem.getFeels("Deploy", { scope: "Issue:2" });
      const lowerFeels = mem.getFeels("Deploy", { scope: "issue:2" });
      expect(upperFeels.length).toBe(1);
      expect(lowerFeels.length).toBe(1);
      expect(upperFeels[0].scope).toBe("Issue:2");
      expect(lowerFeels[0].scope).toBe("issue:2");
      // Second scope MUST share the true pre-imprint baseline so valence is strongly negative (not ~0)
      expect(lowerFeels[0].baseline).toBe(upperFeels[0].baseline);
      expect(lowerFeels[0].valence).toBeLessThan(-0.15);

      // 5. upsertSession merges transcriptPath and createdAt instead of wiping PreCompact pointer (Fable M1)
      const fakeTranscript = path.join(dir, "precompact.jsonl");
      fs.writeFileSync(
        fakeTranscript,
        JSON.stringify({
          type: "user",
          message: { role: "user", content: "Keep this transcript path intact across saves." }
        }) + "\n"
      );
      await mem.recordPointer({ sessionId: "sess-merge", transcriptPath: fakeTranscript, scope: "issue:2" });
      const sessBefore = mem.store.loadSessions().find((s) => s.id === "sess-merge");
      await mem.save({
        session: "sess-merge",
        scope: "issue:2",
        memories: [{ kind: "decision", entity: "merge", fact: "Session save should preserve earlier transcriptPath." }]
      });
      const sessAfter = mem.store.loadSessions().find((s) => s.id === "sess-merge");
      expect(sessAfter.transcriptPath).toBe(fakeTranscript);
      expect(sessAfter.createdAt).toBe(sessBefore.createdAt);

      // 6. Privacy hardening: mid-fact marker, short entity word boundaries, scoped privacy symmetry, session id scrubbing (Neon H4/M2, Fable M6/M8)
      const pMid = await mem.save({
        memories: [
          { kind: "fact", entity: "secret-mid", fact: "Note: [PRIVACY REDACT] secret-mid details." },
          { kind: "private", entity: "hr", fact: "[PRIVACY REDACT] Keep hr reviews private." },
          { kind: "private", entity: "only-42", fact: "[PRIVACY REDACT] Private to issue 42.", scope: "issue:42" }
        ]
      });
      expect(mem.store.ftsSearchMemories("secret-mid").size).toBe(0);
      expect((await mem.recall("Tell me about secret-mid")).guarded).toBe(true);
      // Short entity "hr" must guard "hr" as a word, NOT "thread"
      expect((await mem.recall("What is the hr policy?")).guarded).toBe(true);
      expect((await mem.recall("How does the main thread work?")).guarded).toBe(false);
      // Scoped privacy block in issue:42 does NOT block unrelated scope issue:99 feels
      await mem.save({
        scope: "issue:99",
        feels: [{ speaker: "Sam", target: "only-42", valence: 0.7, cue: "Normal work in issue 99" }]
      });
      expect(mem.getFeels("only-42", { scope: "issue:99" }).length).toBe(1);
      // recordPointer with private entity in sessionId never leaks it
      const privPtr = await mem.recordPointer({
        sessionId: "hr-annual-review",
        summary: "Regular agenda",
        userTurns: ["Let's review the hr compensation table."]
      });
      expect(privPtr.sessionRecorded).toBe(false);
      expect(privPtr.sessionId).toBe("");

      // 7. forget() safety: double-forgetting m1 won't delete "item1"; topic forget won't delete privacy blocks; case-distinct IDs; speaker feels (Astra H6, Fable H1/H2, Neon H5)
      await mem.save({
        memories: [
          { id: "Case", kind: "fact", entity: "casing", fact: "Upper Case memory." },
          { id: "case", kind: "fact", entity: "casing", fact: "Lower case memory." },
          { kind: "fact", entity: "items", fact: "Keep item1 and m1 references safe." }
        ],
        feels: [{ speaker: "Alice", target: "Charts", valence: 0.8, cue: "Nice charts" }]
      });
      await mem.forget("case");
      expect(mem.store.loadMemories().some((m) => m.id === "Case")).toBe(true);
      expect(mem.store.loadMemories().some((m) => m.id === "case")).toBe(false);

      // Delete m1 twice: second call MUST NOT fall through to substring-delete "item1" / "m1 references"
      expect((await mem.forget("m1")).removedMemories).toBe(1);
      expect((await mem.forget("m1")).removedMemories).toBe(0);
      expect(mem.store.loadMemories().some((m) => m.fact.includes("item1"))).toBe(true);

      // Topic forget("privacy") MUST NOT delete privacy blocks!
      await mem.forget("privacy");
      expect((await mem.recall("What is the hr policy?")).guarded).toBe(true);
      // Exact ID forget DOES delete a privacy block
      const hrBlockId = pMid.savedMemories[1].id;
      expect((await mem.forget({ id: hrBlockId })).removedMemories).toBe(1);
      expect((await mem.recall("What is the hr policy?")).guarded).toBe(false);

      // Topic forget("Alice") deletes feel_signals where speaker === "Alice"
      const fgAlice = await mem.forget("Alice");
      expect(fgAlice.removedFeels).toBeGreaterThanOrEqual(1);
      expect(mem.getFeels().some((f) => f.speaker === "Alice")).toBe(false);

      // 8. Large-filter FTS zero-limit guard (Astra L2), FTS `since` filter (Astra M7), and in-process BM25 fallback (Astra H1)
      const manyScopes = Array.from({ length: 405 }, (_, i) => `s:${i}`);
      expect(mem.store.ftsSearchMemories("item1", 0, { scope: manyScopes }).size).toBe(0);
      await mem.save({
        memories: [
          {
            kind: "fact",
            entity: "timing",
            fact: "Special banana widget recent entry.",
            createdAt: "2026-12-15T00:00:00.000Z"
          }
        ]
      });
      const ftsRecent = mem.store.ftsSearchMemories("banana widget", 5, { since: "2026-12-01T00:00:00.000Z" });
      expect(ftsRecent.size).toBe(1);
      // Force fallback BM25 path (simulates custom SQLite builds without FTS5)
      mem.store.ftsAvailable = false;
      const bmFallback = mem.store.ftsSearchMemories("banana widget", 5, { since: "2026-12-01T00:00:00.000Z" });
      expect(bmFallback.size).toBe(1);
      mem.store.ftsAvailable = true;

      // 9. Concurrent refresh() + ensureCoreLoaded() after invalidateStates() does not double-apply signals (Astra H4, Fable H3, Neon H1)
      mem.invalidateStates();
      expect(mem.statesLoaded).toBe(false);
      await Promise.all([mem.refresh(), mem.ensureCoreLoaded()]);
      expect(mem.statesLoaded).toBe(true);
      expect(mem.getFeels("Deploy", { scope: "Issue:2" })[0].updates).toBe(1);

      // 10. Rerank preserves candidates past shortlist when limit > 12 (Fable M4, Neon M4)
      const distinctFacts = [
        ["auth", "OAuth tokens rotate every 15 minutes via PKCE."],
        ["billing", "Stripe webhooks verify signatures before crediting invoices."],
        ["cache", "Redis LRU cache expires dashboard queries after 90 seconds."],
        ["docker", "Production Docker images use distroless arm64 base layers."],
        ["email", "Transactional emails send through Postmark with DKIM enabled."],
        ["fonts", "Inter and JetBrains Mono preload from local static assets."],
        ["graphql", "Legacy GraphQL endpoint was deprecated in favor of REST."],
        ["health", "Kubernetes readiness probes hit /healthz every 5 seconds."],
        ["images", "Uploaded screenshots convert to WebP at quality 82."],
        ["jobs", "Nightly compaction runs at 03:00 UTC on worker queue B."],
        ["kafka", "Audit events stream through Kafka partitioned by workspace ID."],
        ["logging", "Structured JSON logs strip authorization headers before export."],
        ["metrics", "Prometheus scrapes latency histograms on port 9091."],
        ["notify", "Desktop push notifications debounce rapid status transitions."],
        ["search", "Full-text index tokenizes identifiers with porter stemming."]
      ];
      let savedInMany = 0;
      for (const [entity, fact] of distinctFacts) {
        const res = await mem.save({
          scope: "many",
          memories: [{ kind: "fact", entity, fact }]
        });
        savedInMany += res.savedMemories.length;
      }
      expect(savedInMany).toBe(15);
      const wideRec = await mem.recall("Summarize all system infrastructure choices", {
        scope: "many",
        limit: 15,
        rerank: "always"
      });
      expect(wideRec.reranked).toBe(true);
      expect(wideRec.memories.length).toBe(15);

      await mem.dispose();
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  }, 60_000);

  test("Round 2 concurrency: close drains queued saves, specialist unload retry, sync release throws, and failed rebuild marks stale", async () => {
    let created = 0;
    let released = 0;
    let throwSyncOnFirstRelease = true;

    class FakeTensor {
      constructor(type, data, dims) {
        this.type = type;
        this.data = data;
        this.dims = dims;
      }
    }

    const fakeOrt = {
      Tensor: FakeTensor,
      env: { logLevel: "info" },
      InferenceSession: {
        async create(modelPath) {
          created++;
          const isRerank = String(modelPath).includes("rerank");
          await new Promise((r) => setTimeout(r, isRerank ? 25 : 8));
          return {
            released: false,
            async run(feeds) {
              if (isRerank) {
                return { logits: { data: new Float32Array(feeds.input_ids.dims[0]).fill(0.42) } };
              }
              if (feeds.input_ids) {
                const bs = feeds.input_ids.dims[0];
                const seq = feeds.input_ids.dims[1];
                const ids = feeds.input_ids.data;
                const emb = new Float32Array(bs * 384);
                for (let i = 0; i < bs; i++) {
                  let h = 2166136261;
                  for (let j = 0; j < seq; j++) {
                    const tok = Number(ids[i * seq + j]);
                    if (tok !== 0) h = Math.imul(h ^ tok, 16777619) >>> 0;
                  }
                  emb[i * 384 + (h % 384)] = 1.0;
                }
                return {
                  emb: { data: emb },
                  valence: { data: new Float32Array(bs) },
                  write_sig: { data: new Float32Array(bs) },
                  log_halflife: { data: new Float32Array(bs).fill(4.0) },
                  lookup_prob: { data: new Float32Array(bs) },
                  widen_prob: { data: new Float32Array(bs) },
                  vibe_vec: { data: new Float32Array(bs * 64) }
                };
              }
              if (feeds.chunk) return { next_state: { data: new Float32Array(16 * 384) } };
              if (feeds.q_emb && feeds.state) return { q_assoc: { data: new Float32Array(384).fill(0.1) } };
              if (feeds.M_slow && feeds.ch_sem) {
                return {
                  next_M_slow: { data: new Float32Array(128) },
                  next_M_fast: { data: new Float32Array(128) },
                  next_y_slow: { data: new Float32Array(32) },
                  next_y_fast: { data: new Float32Array(32) },
                  next_n_eff: { data: new Float32Array([1]) }
                };
              }
              if (feeds.card_embs) return { need_lookup_prob: { data: new Float32Array([0.1]) } };
              if (feeds.sess_emb) return { episode_logits: { data: new Float32Array(feeds.sess_emb.dims[0]) } };
              return { taste_scores: { data: new Float32Array(1) } };
            },
            release() {
              if (!this.released) {
                this.released = true;
                released++;
                if (throwSyncOnFirstRelease) {
                  throwSyncOnFirstRelease = false;
                  throw new Error("Simulated synchronous release failure");
                }
              }
              return new Promise((r) => setTimeout(r, 15));
            }
          };
        }
      }
    };

    const memories = new Map();
    const feels = [
      {
        id: 1,
        sessionId: "",
        speaker: "User",
        target: "KeepMe",
        valence: 0.8,
        cue: "ok",
        scope: "",
        meta: {},
        createdAt: "2026-01-01T00:00:00.000Z"
      }
    ];
    let failLoadFeels = false;
    let closeCalls = 0;
    let idCounter = 0;

    const store = {
      async nextMemoryId() {
        await new Promise((r) => setTimeout(r, 10));
        return `m${++idCounter}`;
      },
      async upsertMemory(rec) {
        memories.set(rec.id, rec);
      },
      async loadMemories() {
        return [...memories.values()];
      },
      async ftsSearchMemories() {
        return new Map();
      },
      async forgetByIdOrTopic() {
        return { removedMemories: 0, removedFeels: 0, removedVibes: 0 };
      },
      async insertFeelSignal(s) {
        feels.push(s);
      },
      async loadFeelSignals() {
        if (failLoadFeels) throw new Error("Transient feel load error");
        return [...feels];
      },
      async upsertSession() {},
      async loadSessions() {
        return [];
      },
      async insertStyleTurn() {},
      async loadStyleTurns() {
        return [];
      },
      async counts() {
        return {
          activeMemories: memories.size,
          totalMemories: memories.size,
          feelSignals: feels.length,
          vibeSignals: feels.length,
          sessions: 0,
          styleTurns: 0
        };
      },
      async close() {
        closeCalls++;
      }
    };

    const mem = await createZivieMemory({
      store,
      modelsDir: MODELS_DIR,
      ort: fakeOrt,
      config: { rerank: "off", verify: "off", idleUnloadMs: 0 }
    });

    // 1. Failed refresh() keeps previous live state intact and marks statesLoaded = false (Astra H5, Neon H1)
    expect(mem.getFeels("KeepMe").length).toBe(1);
    failLoadFeels = true;
    await expect(mem.refresh()).rejects.toThrow(/Transient feel load error/);
    expect(mem.statesLoaded).toBe(false);
    expect(mem.getFeels("KeepMe").length).toBe(1); // atomic swap never wiped live impressions
    failLoadFeels = false;
    await mem.ensureCoreLoaded();
    expect(mem.statesLoaded).toBe(true);

    // 2. Specialist load aborted by concurrent unloadSpecialists() retries instead of returning [0, 0] (Neon H3, Fable M3)
    const rerankPromise = mem.rerank("query", ["passage a", "passage b"]);
    await new Promise((r) => setTimeout(r, 5));
    await mem.unloadSpecialists();
    const rerankScores = await rerankPromise;
    expect(rerankScores[0]).toBeCloseTo(0.42, 2);

    // 3. Two queued saves submitted before close() BOTH drain and succeed (Astra M2), and sync release throw does not block cleanup or store.close() (Astra L4 + H2)
    const s1 = mem.save({ memories: [{ kind: "fact", entity: "q1", fact: "Queued save one before close." }] });
    const s2 = mem.save({ memories: [{ kind: "fact", entity: "q2", fact: "Queued save two before close." }] });
    const closePromise = mem.close({ closeStore: true });
    // New calls after close starts must reject immediately
    await expect(
      mem.save({ memories: [{ kind: "fact", entity: "q3", fact: "Rejected after close" }] })
    ).rejects.toThrow(/disposed/i);
    const [r1, r2] = await Promise.all([s1, s2]);
    await closePromise;

    expect(r1.savedMemories.length).toBe(1);
    expect(r2.savedMemories.length).toBe(1);
    expect(mem.getLoadedModels().core).toBe(false);
    expect(mem.getLoadedModels().rerank).toBe(false);
    expect(closeCalls).toBe(1);
    expect(released).toBe(created);
  }, 30_000);

  test("Round 3 polish: forget scoping/case/unicode, session merge & embedding preservation, late privacy marker, invalidation race & stable feelGrid", async () => {
    const dir = makeTempDir("zm-r3-");
    try {
      const mem = await createZivieMemory({ dir, modelsDir: MODELS_DIR, config: { rerank: "off", verify: "off" } });
      const originalGridRef = mem.feelGrid;

      // 1. Single-object forget({ topic, scope }) and hybrid forget({ topic }, { scope }) both scope properly
      await mem.save({ scope: "A", memories: [{ id: "k-a", fact: "Use Keynote for pitch decks." }] });
      await mem.save({ scope: "B", memories: [{ id: "k-b", fact: "Keynote templates live in assets." }] });
      const fgHybrid = await mem.forget({ topic: "Keynote" }, { scope: "A" });
      expect(fgHybrid.removedMemories).toBe(1);
      expect(mem.store.loadMemories({ scope: "B" }).some((m) => m.id === "k-b")).toBe(true);
      const fgSingle = await mem.forget({ topic: "Keynote", scope: "B" });
      expect(fgSingle.removedMemories).toBe(1);

      // 2. Double forget({ id: "case" }) must NOT fall back to deleting "Case", and short topic "ci" must NOT delete "decision"
      await mem.save({
        memories: [
          { id: "Case", kind: "private", entity: "payroll", fact: "[PRIVACY REDACT] Keep payroll private." },
          { id: "case", kind: "fact", entity: "general", fact: "Public case note." },
          { kind: "decision", entity: "pricing", fact: "Specific decision on pricing tiers." },
          { kind: "fact", entity: "author", fact: "Met with Émile about the roadmap." }
        ]
      });
      expect((await mem.forget({ id: "case" })).removedMemories).toBe(1);
      expect((await mem.forget({ id: "case" })).removedMemories).toBe(0);
      expect(mem.store.loadPrivacyBlocks().some((b) => b.id === "Case")).toBe(true);

      // Word-boundary topic forget: "ci" does not wipe "decision"/"specific"/"pricing"; Unicode "Émile" matches cleanly
      expect((await mem.forget({ topic: "ci" })).removedMemories).toBe(0);
      expect(mem.store.loadMemories().some((m) => m.entity === "pricing")).toBe(true);
      expect((await mem.forget({ topic: "émile" })).removedMemories).toBe(1);

      // 3. Session merge preserves existing summary/embedding on empty pointer & isolates across scopes
      await mem.save({
        session: "sess-rich",
        scope: "A",
        summary: "Switched local persistence from Postgres to SQLite with Drizzle.",
        meta: { owner: "A" }
      });
      const beforeSess = mem.store.loadSessions({ scope: "A" }).find((s) => s.id === "sess-rich");
      await mem.recordPointer({ sessionId: "sess-rich", scope: "A", transcriptPath: "/tmp/rich.jsonl" });
      const mergedSess = mem.store.loadSessions({ scope: "A" }).find((s) => s.id === "sess-rich");
      expect(mergedSess.summary).toContain("Postgres to SQLite");
      expect(mergedSess.transcriptPath).toBe("/tmp/rich.jsonl");
      expect(Array.from(mergedSess.embedding)).toEqual(Array.from(beforeSess.embedding));

      // Reusing same session ID in a different scope does NOT leak scope A's transcriptPath or meta
      await mem.save({ session: "sess-rich", scope: "B", summary: "Unrelated scope B work." });
      const scopeBSess = mem.store.loadSessions({ scope: "B" }).find((s) => s.id === "sess-rich");
      expect(scopeBSess.transcriptPath).toBe("");
      expect(scopeBSess.meta).toEqual({});

      // 4. Late [PRIVACY REDACT] marker past char 500 in transcript JSONL is checked BEFORE truncation
      const longTurnFile = path.join(dir, "late-marker.jsonl");
      const longPrivateLine = "Confidential launch schedule " + "detail ".repeat(90) + "[PRIVACY REDACT]";
      fs.writeFileSync(
        longTurnFile,
        JSON.stringify({ type: "user", message: { role: "user", content: longPrivateLine } }) + "\n"
      );
      const latePtr = await mem.recordPointer({ sessionId: "sess-late", transcriptPath: longTurnFile });
      expect(latePtr.userTurnsIndexed).toBe(0);
      expect(latePtr.summary).toBe("");

      // 5. Hoisted explicit-ID check catches INACTIVE superseded IDs before partial batch commit
      await mem.save({ scope: "X", memories: [{ id: "old-id", fact: "Old version in scope X." }] });
      await mem.save({
        scope: "X",
        memories: [{ id: "new-id", supersedes: ["old-id"], fact: "New version in scope X." }]
      });
      await expect(
        mem.save({
          scope: "Y",
          memories: [
            { id: "y-first", fact: "Should not commit before inactive ID scope error." },
            { id: "old-id", fact: "Attempt to move inactive ID into scope Y." }
          ]
        })
      ).rejects.toThrow(/across scopes/i);
      expect(mem.store.loadMemories({ scope: "Y" }).some((m) => m.id === "y-first")).toBe(false);

      // 6. invalidateStates() + concurrent ensureCoreLoaded() during save() preserves the new feel and keeps mem.feelGrid identity
      const origInsertFeel = mem.store.insertFeelSignal.bind(mem.store);
      let releasePause;
      const hitInsert = new Promise((resolve) => {
        mem.store.insertFeelSignal = async (sig) => {
          resolve();
          await new Promise((r) => {
            releasePause = r;
          });
          origInsertFeel(sig);
        };
      });
      const racingSave = mem.save({ feels: [{ speaker: "Val", target: "DeployFlow", valence: 0.85, cue: "Fast" }] });
      await hitInsert;
      mem.invalidateStates();
      await mem.ensureCoreLoaded();
      releasePause();
      mem.store.insertFeelSignal = origInsertFeel;
      await racingSave;
      expect(mem.getFeels("DeployFlow").length).toBe(1);
      expect(mem.feelGrid).toBe(originalGridRef);

      await mem.dispose();
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  }, 60_000);

  test("Shared MemoryRuntime: multi-dir modelsDir, isolated multi-project instances, hot-attach rerank, and lifecycle", async () => {
    const coreDir = makeTempDir("zm-core-tier-");
    const rerankDir = makeTempDir("zm-rerank-tier-");
    const emptyDir = makeTempDir("zm-empty-tier-");
    const dirA = makeTempDir("zm-proj-a-");
    const dirB = makeTempDir("zm-proj-b-");
    try {
      const manifest = JSON.parse(fs.readFileSync(path.join(MODELS_DIR, "manifest.json"), "utf8"));
      for (const entry of manifest.files) {
        const src = path.join(MODELS_DIR, entry.file);
        if (!fs.existsSync(src)) continue;
        if (entry.tier === "core") {
          fs.symlinkSync(src, path.join(coreDir, entry.file));
        } else if (entry.tier === "rerank") {
          fs.symlinkSync(src, path.join(rerankDir, entry.file));
        }
      }

      // 1. Multi-dir model helpers & fail-fast validation
      expect(normalizeModelsDirs([coreDir, rerankDir, coreDir])).toEqual([
        path.resolve(coreDir),
        path.resolve(rerankDir)
      ]);
      expect(resolveModelsDir([coreDir, rerankDir])).toEqual([path.resolve(coreDir), path.resolve(rerankDir)]);
      expect(() => resolveModelsDir([])).toThrow(/empty/i);
      expect(() => resolveModelsDir([emptyDir])).toThrow(/does not contain/i);
      expect(() => new MemoryRuntime({ modelsDir: emptyDir })).toThrow(/zivie-sense-1\.onnx/i);
      expect(resolveModelFile([coreDir], "rerankModel")).toBeNull();
      expect(resolveModelFile([coreDir, rerankDir], "rerankModel")).toBe(
        path.join(path.resolve(rerankDir), "zivie-rerank-1.onnx")
      );

      const multiCheck = verifyModels([coreDir, rerankDir]);
      expect(multiCheck.ok).toBe(true);
      expect(multiCheck.tiers.core).toBe(true);
      expect(multiCheck.tiers.rerank).toBe(true);
      expect(multiCheck.modelsDirs).toEqual([path.resolve(coreDir), path.resolve(rerankDir)]);
      const rrEntry = multiCheck.files.find((f) => f.file === "zivie-rerank-1.onnx");
      expect(rrEntry?.status).toBe("ok");
      expect(rrEntry?.resolvedPath).toBe(path.join(path.resolve(rerankDir), "zivie-rerank-1.onnx"));

      // Tier-specific verification (Sol H6, Opus H5): rerank-only dir passes for tiers:["rerank"],
      // while core-only dir fails for tiers:["core", "rerank"].
      const rerankOnlyCheck = verifyModels(rerankDir, { tiers: ["rerank"] });
      expect(rerankOnlyCheck.ok).toBe(true);
      expect(rerankOnlyCheck.tiers.core).toBe(false);
      expect(rerankOnlyCheck.tiers.rerank).toBe(true);
      const coreMissingRerank = await verifyModelsAsync([coreDir], { tiers: ["core", "rerank"] });
      expect(coreMissingRerank.ok).toBe(false);
      expect(coreMissingRerank.tiers.core).toBe(true);
      expect(coreMissingRerank.tiers.rerank).toBe(false);
      expect(await sha256FileAsync(path.join(rerankDir, "zivie-rerank-1.tokenizer.json"))).toBe(
        manifest.files.find((f) => f.file === "zivie-rerank-1.tokenizer.json").sha256
      );

      // 2. Single shared runtime started with core-only directory
      const runtime = await createSharedRuntime({ modelsDir: [coreDir], config: { idleUnloadMs: 0 } });
      expect(runtime.modelsDirs).toEqual([path.resolve(coreDir)]);
      expect(runtime.getLoadedModels().core).toBe(true);
      expect(runtime.getLoadedModels().rerank).toBe(false);
      expect(runtime.clientCount).toBe(0);

      // Conflicting options alongside runtime throw TypeError
      await expect(createZivieMemory({ runtime, modelsDir: coreDir, dir: dirA })).rejects.toThrow(TypeError);
      await expect(createZivieMemory({ runtime, ortPath: "/tmp/nope.cjs", dir: dirA })).rejects.toThrow(TypeError);

      // 3. Attach two independent projects concurrently to the same runtime
      const [projA, projB] = await Promise.all([
        createZivieMemory({ runtime, dir: dirA, config: { rerank: "auto" } }),
        createZivieMemory({ runtime, dir: dirB, config: { rerank: "auto" } })
      ]);
      expect(runtime.clientCount).toBe(2);
      expect(projA.senseSess).toBe(projB.senseSess);
      expect(projA.feelGrid).not.toBe(projB.feelGrid);
      expect(projA.feelGrid.rS).toBe(projB.feelGrid.rS);

      await Promise.all([
        projA.save({
          memories: [
            { kind: "decision", entity: "alpha-db", fact: "Project Alpha uses SQLite WAL for local state." },
            { kind: "fact", entity: "alpha-ui", fact: "Project Alpha uses Svelte 5 runes for reactivity." }
          ],
          feels: [{ speaker: "Val", target: "AlphaBuild", valence: 0.85, cue: "Super fast build" }]
        }),
        projB.save({
          memories: [
            { kind: "decision", entity: "beta-db", fact: "Project Beta uses PlanetScale Postgres in the cloud." },
            { kind: "fact", entity: "beta-api", fact: "Project Beta serves JSON over HTTP/2." }
          ],
          feels: [{ speaker: "Val", target: "BetaDeploy", valence: -0.82, cue: "Timeout during rollout" }]
        })
      ]);

      // Zero cross-project bleed
      const recA = await projA.recall("Which database does the project use?", { rerank: "always" });
      const recB = await projB.recall("Which database does the project use?", { rerank: "always" });
      expect(recA.memories[0].fact).toContain("SQLite WAL");
      expect(recA.memories.some((m) => m.fact.includes("PlanetScale"))).toBe(false);
      expect(recA.reranked).toBe(false); // rerankDir not mounted yet
      expect(recB.memories[0].fact).toContain("PlanetScale");
      expect(recB.memories.some((m) => m.fact.includes("SQLite WAL"))).toBe(false);
      expect(projA.getFeels().map((f) => f.target)).toEqual(["AlphaBuild"]);
      expect(projB.getFeels().map((f) => f.target)).toEqual(["BetaDeploy"]);

      // 4. Hot-attach rerankDir via runtime.setModelsDir() without disturbing warm core sessions
      const warmSenseBefore = projA.senseSess;
      const swapRes = await runtime.setModelsDir([coreDir, rerankDir]);
      expect(swapRes.coreReloaded).toBe(false);
      expect(swapRes.specialistsChanged).toBe(true);
      expect(swapRes.specialistsReset).toBe(false); // rerank was not loaded yet
      expect(projA.senseSess).toBe(warmSenseBefore);
      expect(projA.modelsDirs).toEqual([path.resolve(coreDir), path.resolve(rerankDir)]);
      const fp = runtime.getModelFingerprint();
      expect(fp.senseSha256).toBe(manifest.files.find((f) => f.file === "zivie-sense-1.onnx").sha256);
      expect(fp.rerankSha256).toBe(manifest.files.find((f) => f.file === "zivie-rerank-1.onnx").sha256);

      const recAReranked = await projA.recall("Which database does the project use?", { rerank: "always" });
      expect(recAReranked.reranked).toBe(true);
      expect(recAReranked.memories[0].fact).toContain("SQLite WAL");
      expect(runtime.getLoadedModels().rerank).toBe(true);

      // 5. Closing projA detaches it cleanly without disposing the shared runtime or disturbing projB
      await projA.close();
      expect(runtime.clientCount).toBe(1);
      expect(runtime.disposed).toBe(false);
      expect(runtime.getLoadedModels().core).toBe(true);
      await expect(projA.recall("anything")).rejects.toThrow(/disposed/i);

      const recBAfter = await projB.recall("Which database does the project use?", { rerank: "always" });
      expect(recBAfter.reranked).toBe(true);
      expect(recBAfter.memories[0].fact).toContain("PlanetScale");

      // 6. Disposing shared runtime releases all ONNX sessions and rejects subsequent ops on attached clients
      await runtime.dispose();
      expect(runtime.disposed).toBe(true);
      expect(runtime.clientCount).toBe(0);
      expect(runtime.getLoadedModels().core).toBe(false);
      expect(runtime.getLoadedModels().rerank).toBe(false);
      await expect(projB.recall("anything")).rejects.toThrow(/disposed/i);
      expect(() => projB.getFeels()).toThrow(/disposed/i);
      await expect(createZivieMemory({ runtime, dir: dirB })).rejects.toThrow(/disposed/i);

      // Closing projB after runtime.dispose() succeeds cleanly and closes its owned store
      await projB.close();
    } finally {
      fs.rmSync(coreDir, { recursive: true, force: true });
      fs.rmSync(rerankDir, { recursive: true, force: true });
      fs.rmSync(emptyDir, { recursive: true, force: true });
      fs.rmSync(dirA, { recursive: true, force: true });
      fs.rmSync(dirB, { recursive: true, force: true });
    }
  }, 90_000);

  test("Shared MemoryRuntime concurrency: deadlock-free recall vs unloadAll, hot specialist/core swap, and independent close", async () => {
    const coreDir1 = makeTempDir("zm-fake-core1-");
    const coreDir2 = makeTempDir("zm-fake-core2-");
    const rerankDir1 = makeTempDir("zm-fake-rr1-");
    const rerankDir2 = makeTempDir("zm-fake-rr2-");
    const emptyDir = makeTempDir("zm-fake-empty-");
    try {
      const manifest = JSON.parse(fs.readFileSync(path.join(MODELS_DIR, "manifest.json"), "utf8"));
      for (const entry of manifest.files) {
        const src = path.join(MODELS_DIR, entry.file);
        if (!fs.existsSync(src)) continue;
        if (entry.tier === "core") {
          // Copy core files into two distinct real paths so canonicalPath detects a genuine core swap
          fs.copyFileSync(src, path.join(coreDir1, entry.file));
          fs.copyFileSync(src, path.join(coreDir2, entry.file));
        } else if (entry.tier === "rerank") {
          fs.copyFileSync(src, path.join(rerankDir1, entry.file));
          fs.copyFileSync(src, path.join(rerankDir2, entry.file));
        }
      }

      let created = 0;
      let released = 0;
      let embDimCursor = 0;
      let pauseSenseOnce = false;
      let releaseSense;
      let senseHitResolve;
      let senseHit = new Promise((r) => {
        senseHitResolve = r;
      });
      let pauseRerankOnce = false;
      let releaseRerank;
      let rerankHitResolve;
      let rerankHit = new Promise((r) => {
        rerankHitResolve = r;
      });
      const rerankPathsLoaded = [];

      const fakeOrt = {
        Tensor: class FakeTensor {
          constructor(type, data, dims) {
            this.type = type;
            this.data = data;
            this.dims = dims;
          }
        },
        InferenceSession: {
          async create(modelPath) {
            created++;
            const isRerank = String(modelPath).includes("rerank");
            const isSense = String(modelPath).includes("sense");
            if (isRerank) rerankPathsLoaded.push(modelPath);
            let isReleased = false;
            return {
              modelPath,
              async run(feeds) {
                if (isSense && pauseSenseOnce) {
                  pauseSenseOnce = false;
                  senseHitResolve();
                  await new Promise((r) => {
                    releaseSense = r;
                  });
                }
                if (isRerank && pauseRerankOnce) {
                  pauseRerankOnce = false;
                  rerankHitResolve();
                  await new Promise((r) => {
                    releaseRerank = r;
                  });
                }
                if (isRerank) {
                  const bs = feeds.input_ids.dims[0];
                  const val = String(modelPath).includes(path.basename(rerankDir2)) ? 0.91 : 0.33;
                  return { logits: { data: new Float32Array(bs).fill(val) } };
                }
                if (feeds.input_ids) {
                  const bs = feeds.input_ids.dims[0];
                  const emb = new Float32Array(bs * 384);
                  for (let i = 0; i < bs; i++) emb[i * 384 + (embDimCursor++ % 384)] = 1.0;
                  return {
                    emb: { data: emb },
                    valence: { data: new Float32Array(bs).fill(0.5) },
                    write_sig: { data: new Float32Array(bs).fill(0.8) },
                    log_halflife: { data: new Float32Array(bs).fill(4.0) },
                    lookup_prob: { data: new Float32Array(bs).fill(0.1) },
                    widen_prob: { data: new Float32Array(bs).fill(0.1) },
                    vibe_vec: { data: new Float32Array(bs * 64) }
                  };
                }
                if (feeds.state && feeds.chunk) return { next_state: { data: new Float32Array(16 * 384) } };
                if (feeds.query && feeds.state) return { expanded: { data: new Float32Array(384) } };
                if (feeds.M_slow) {
                  return {
                    next_M_slow: { data: new Float32Array(128) },
                    next_M_fast: { data: new Float32Array(128) },
                    next_y_slow: { data: new Float32Array(32) },
                    next_y_fast: { data: new Float32Array(32) },
                    next_n_eff: { data: new Float32Array([1]) },
                    taste_scores: { data: new Float32Array([0.5]) }
                  };
                }
                if (feeds.ev_stats) return { need_lookup_prob: { data: new Float32Array([0.1]) } };
                return { logits: { data: new Float32Array([0.1]) } };
              },
              async release() {
                if (!isReleased) {
                  isReleased = true;
                  released++;
                }
              }
            };
          }
        }
      };

      const makeMemStore = () => {
        const mems = new Map();
        const feels = [];
        let n = 0;
        return {
          async nextMemoryId() {
            return `m${++n}`;
          },
          async upsertMemory(r) {
            mems.set(r.id, r);
          },
          async loadMemories() {
            return [...mems.values()];
          },
          async ftsSearchMemories() {
            return new Map();
          },
          async forgetByIdOrTopic() {
            return { removedMemories: 0, removedFeels: 0, removedVibes: 0 };
          },
          async insertFeelSignal(s) {
            feels.push(s);
          },
          async loadFeelSignals() {
            return [...feels];
          },
          async upsertSession() {},
          async loadSessions() {
            return [];
          },
          async insertStyleTurn() {},
          async loadStyleTurns() {
            return [];
          },
          async counts() {
            return {
              activeMemories: mems.size,
              totalMemories: mems.size,
              feelSignals: feels.length,
              vibeSignals: feels.length,
              sessions: 0,
              styleTurns: 0
            };
          }
        };
      };

      const runtime = await createSharedRuntime({
        modelsDir: [coreDir1, rerankDir1],
        ort: fakeOrt,
        config: { idleUnloadMs: 0 }
      });
      const projA = await createZivieMemory({ runtime, store: makeMemStore(), config: { rerank: "always" } });
      const projB = await createZivieMemory({ runtime, store: makeMemStore(), config: { rerank: "always" } });

      await projA.save({
        memories: [
          { kind: "fact", entity: "a1", fact: "First memory in project A." },
          { kind: "fact", entity: "a2", fact: "Second memory in project A." }
        ],
        feels: [{ speaker: "User", target: "TopicA", valence: 0.7, cue: "Good" }]
      });
      await projB.save({
        memories: [
          { kind: "fact", entity: "b1", fact: "First memory in project B." },
          { kind: "fact", entity: "b2", fact: "Second memory in project B." }
        ],
        feels: [{ speaker: "User", target: "TopicB", valence: -0.7, cue: "Slow" }]
      });

      // 1. Deadlock-free proof: recall holding core lease reaches nested rerank while runtime.unloadAll() waits for core
      pauseSenseOnce = true;
      const racingRecall = projA.recall("First memory", { rerank: "always" });
      await senseHit;
      const unloadP = runtime.unloadAll();
      releaseSense();
      const [recOut] = await Promise.all([racingRecall, unloadP]);
      expect(recOut.memories.length).toBeGreaterThan(0);
      expect(recOut.reranked).toBe(false); // cleanly skipped optional nested rerank to unblock unloadAll
      expect(runtime.getLoadedModels().core).toBe(false);
      expect(released).toBe(created);

      // 2. Hot specialist upgrade while rerankV1 is actively running (core stays warm)
      await projA.ensureCoreLoaded();
      const coreSessBefore = projA.senseSess;
      pauseRerankOnce = true;
      const activeRr = projA.rerank("q", ["doc1", "doc2"]);
      await rerankHit;
      const swapSpecialistP = runtime.setModelsDir([coreDir1, rerankDir2]);
      releaseRerank();
      const [rr1Scores, swapSpecialistRes] = await Promise.all([activeRr, swapSpecialistP]);
      expect(rr1Scores[0]).toBeCloseTo(0.33, 2);
      expect(swapSpecialistRes.coreReloaded).toBe(false);
      expect(swapSpecialistRes.specialistsReset).toBe(true);
      expect(projA.senseSess).toBe(coreSessBefore);

      const rr2Scores = await projB.rerank("q", ["doc1", "doc2"]);
      expect(rr2Scores[0]).toBeCloseTo(0.91, 2);
      expect(rerankPathsLoaded.some((p) => p.includes(path.basename(rerankDir2)))).toBe(true);

      // 3. Invalid setModelsDir fails fast and leaves runtime intact
      await expect(runtime.setModelsDir(emptyDir)).rejects.toThrow(/zivie-sense-1\.onnx/i);
      expect(runtime.modelsDirs).toEqual([path.resolve(coreDir1), path.resolve(rerankDir2)]);
      expect(projA.senseSess).toBe(coreSessBefore);

      // 4. Hot core model swap preserves client feelGrid identity, invalidates states, and reloads new core
      const gridRefB = projB.feelGrid;
      const coreSwapRes = await runtime.setModelsDir([coreDir2, rerankDir2]);
      expect(coreSwapRes.coreReloaded).toBe(true);
      expect(projB.feelGrid).toBe(gridRefB);
      expect(projB.statesLoaded).toBe(false);
      const recBAfterSwap = await projB.recall("First memory", { rerank: "off" });
      expect(recBAfterSwap.memories.length).toBeGreaterThan(0);
      expect(projB.statesLoaded).toBe(true);
      expect(projB.getFeels("TopicB").length).toBe(1);
      expect(projB.senseSess.modelPath).toContain(path.basename(coreDir2));

      // 5. Closing projA drains projA's queued save while projB recalls concurrently on the same runtime
      const sA = projA.save({ memories: [{ kind: "fact", entity: "a3", fact: "Drained save on close." }] });
      const closeAP = projA.close();
      const recBConcurrent = projB.recall("Second memory", { rerank: "always" });
      const [savedA, recBOut] = await Promise.all([sA, recBConcurrent, closeAP]);
      expect(savedA.savedMemories.length).toBe(1);
      expect(recBOut.reranked).toBe(true);
      expect(runtime.clientCount).toBe(1);

      await runtime.dispose();
      await projB.close();
      expect(released).toBe(created);
    } finally {
      fs.rmSync(coreDir1, { recursive: true, force: true });
      fs.rmSync(coreDir2, { recursive: true, force: true });
      fs.rmSync(rerankDir1, { recursive: true, force: true });
      fs.rmSync(rerankDir2, { recursive: true, force: true });
      fs.rmSync(emptyDir, { recursive: true, force: true });
    }
  }, 30_000);

  test("v0.2.0 review regressions: resilient corrupt rerank, atomic core swap rollback, dispose draining & nested fallback, release-await race, private runtime guard", async () => {
    const coreDir1 = makeTempDir("zm-v02-core1-");
    const coreDirBad = makeTempDir("zm-v02-corebad-");
    const rerankDir1 = makeTempDir("zm-v02-rr1-");
    const rerankDir2 = makeTempDir("zm-v02-rr2-");
    const dirOwned = makeTempDir("zm-v02-owned-");
    try {
      const manifest = JSON.parse(fs.readFileSync(path.join(MODELS_DIR, "manifest.json"), "utf8"));
      for (const entry of manifest.files) {
        const src = path.join(MODELS_DIR, entry.file);
        if (!fs.existsSync(src)) continue;
        if (entry.tier === "core") {
          fs.copyFileSync(src, path.join(coreDir1, entry.file));
          fs.copyFileSync(src, path.join(coreDirBad, entry.file));
        } else if (entry.tier === "rerank") {
          fs.copyFileSync(src, path.join(rerankDir1, entry.file));
          fs.copyFileSync(src, path.join(rerankDir2, entry.file));
        }
      }

      let created = 0;
      let released = 0;
      let embDim = 0;
      let failRerankCreate = false;
      let rerankCreateCalls = 0;
      let holdRerankRelease = false;
      let releaseHeldRerank;
      let heldRerankHitResolve;
      let heldRerankHit = new Promise((r) => {
        heldRerankHitResolve = r;
      });

      const fakeOrt = {
        Tensor: class FakeTensor {
          constructor(type, data, dims) {
            this.type = type;
            this.data = data;
            this.dims = dims;
          }
        },
        InferenceSession: {
          async create(modelPath) {
            const p = String(modelPath);
            const isRerank = p.includes("rerank");
            if (p.includes(path.basename(coreDirBad)) && p.includes("sense")) {
              throw new Error("corrupt replacement sense onnx");
            }
            if (isRerank) {
              rerankCreateCalls++;
              if (failRerankCreate) {
                throw new Error("corrupt rerank onnx");
              }
            }
            created++;
            let isReleased = false;
            return {
              modelPath: p,
              async run(feeds) {
                if (isRerank) {
                  const bs = feeds.input_ids.dims[0];
                  const val = p.includes(path.basename(rerankDir2)) ? 0.88 : 0.22;
                  return { logits: { data: new Float32Array(bs).fill(val) } };
                }
                if (feeds.input_ids) {
                  const bs = feeds.input_ids.dims[0];
                  const emb = new Float32Array(bs * 384);
                  for (let i = 0; i < bs; i++) emb[i * 384 + (embDim++ % 384)] = 1.0;
                  return {
                    emb: { data: emb },
                    valence: { data: new Float32Array(bs).fill(0.5) },
                    write_sig: { data: new Float32Array(bs).fill(0.8) },
                    log_halflife: { data: new Float32Array(bs).fill(4.0) },
                    lookup_prob: { data: new Float32Array(bs).fill(0.1) },
                    widen_prob: { data: new Float32Array(bs).fill(0.1) },
                    vibe_vec: { data: new Float32Array(bs * 64) }
                  };
                }
                if (feeds.state && feeds.chunk) return { next_state: { data: new Float32Array(16 * 384) } };
                if (feeds.query && feeds.state) return { expanded: { data: new Float32Array(384) } };
                if (feeds.M_slow) {
                  return {
                    next_M_slow: { data: new Float32Array(128) },
                    next_M_fast: { data: new Float32Array(128) },
                    next_y_slow: { data: new Float32Array(32) },
                    next_y_fast: { data: new Float32Array(32) },
                    next_n_eff: { data: new Float32Array([1]) },
                    taste_scores: { data: new Float32Array([0.5]) }
                  };
                }
                if (feeds.ev_stats) return { need_lookup_prob: { data: new Float32Array([0.1]) } };
                return { logits: { data: new Float32Array([0.1]) } };
              },
              async release() {
                if (isRerank && holdRerankRelease) {
                  holdRerankRelease = false;
                  heldRerankHitResolve();
                  await new Promise((r) => {
                    releaseHeldRerank = r;
                  });
                }
                if (!isReleased) {
                  isReleased = true;
                  released++;
                }
              }
            };
          }
        }
      };

      const makeStore = (delayMs = 0) => {
        const mems = new Map();
        const feels = [];
        let n = 0;
        let closed = 0;
        return {
          get closedCount() {
            return closed;
          },
          async nextMemoryId() {
            if (delayMs > 0) await new Promise((r) => setTimeout(r, delayMs));
            return `m${++n}`;
          },
          async upsertMemory(r) {
            mems.set(r.id, r);
          },
          async loadMemories() {
            return [...mems.values()];
          },
          async ftsSearchMemories() {
            return new Map();
          },
          async forgetByIdOrTopic() {
            return { removedMemories: 0, removedFeels: 0, removedVibes: 0 };
          },
          async insertFeelSignal(s) {
            feels.push(s);
          },
          async loadFeelSignals() {
            return [...feels];
          },
          async upsertSession() {},
          async loadSessions() {
            return [];
          },
          async insertStyleTurn() {},
          async loadStyleTurns() {
            return [];
          },
          async counts() {
            return {
              activeMemories: mems.size,
              totalMemories: mems.size,
              feelSignals: feels.length,
              vibeSignals: feels.length,
              sessions: 0,
              styleTurns: 0
            };
          },
          async close() {
            closed++;
          }
        };
      };

      // 1. Standalone privately owned runtime cannot be attached to a second project (Sol M4)
      const standalone = await createZivieMemory({
        store: makeStore(),
        modelsDir: coreDir1,
        ort: fakeOrt,
        config: { rerank: "off", verify: "off" }
      });
      expect(() => new ZivieMemory({ store: makeStore(), runtime: standalone.runtime })).toThrow(TypeError);
      await standalone.close();

      // 2. Corrupt optional reranker never fails recall() and negatively caches (Opus H1)
      const runtime = await createSharedRuntime({
        modelsDir: [coreDir1, rerankDir1],
        ort: fakeOrt,
        config: { idleUnloadMs: 0 }
      });
      const storeA = makeStore(15);
      const projA = await createZivieMemory({ runtime, store: storeA, config: { rerank: "always" } });
      await projA.save({
        memories: [
          { kind: "fact", entity: "x1", fact: "First durable note." },
          { kind: "fact", entity: "x2", fact: "Second durable note." }
        ]
      });

      failRerankCreate = true;
      const rErr1 = await projA.recall("First durable", { rerank: "always" });
      expect(rErr1.memories.length).toBe(2);
      expect(rErr1.reranked).toBe(false);
      expect(rErr1.trace.stages.rerank.error).toMatch(/corrupt rerank onnx/i);
      const callsAfterFirst = rerankCreateCalls;
      const rErr2 = await projA.recall("Second durable", { rerank: "always" });
      expect(rErr2.reranked).toBe(false);
      expect(rerankCreateCalls).toBe(callsAfterFirst); // negative cache skipped repeated load
      failRerankCreate = false;

      // 3. Staged atomic core swap rollback: corrupt core leaves live sessions working (Sol H2, Opus H4)
      const liveSenseBefore = projA.senseSess;
      await expect(runtime.setModelsDir([coreDirBad, rerankDir1])).rejects.toThrow(/corrupt replacement sense onnx/i);
      expect(runtime.modelsDirs).toEqual([path.resolve(coreDir1), path.resolve(rerankDir1)]);
      expect(projA.senseSess).toBe(liveSenseBefore);
      const stillWorks = await projA.recall("First durable", { rerank: "off" });
      expect(stillWorks.memories.length).toBe(2);

      // 4. Release-await race: loader awaiting idle release cannot publish stale session after setModelsDir (Sol H1)
      await runtime.unloadSpecialists(); // clears negative cache
      expect(await runtime.ensureRerankerLoaded()).toBe(true);
      holdRerankRelease = true;
      const idleUnloadP = runtime._unloadReranker();
      await heldRerankHit;
      const racingEnsureP = runtime.ensureRerankerLoaded();
      const swapWhileReleasingP = runtime.setModelsDir([coreDir1, rerankDir2]);
      releaseHeldRerank();
      await Promise.all([idleUnloadP, racingEnsureP, swapWhileReleasingP]);
      expect(runtime.rerankSess === null || runtime.rerankSess.modelPath.includes(path.basename(rerankDir2))).toBe(
        true
      );
      const rrAfterRace = await projA.rerank("q", ["a", "b"]);
      expect(rrAfterRace[0]).toBeCloseTo(0.88, 2);

      // 5. runtime.dispose() during nested rerank lets admitted recall finish AND drains queued saves + closes owned stores (Sol M1, Opus H2, Opus M1)
      const projOwned = await createZivieMemory({ runtime, dir: dirOwned, config: { rerank: "always" } });
      await projOwned.save({
        memories: [
          { kind: "fact", entity: "o1", fact: "Owned project first note." },
          { kind: "fact", entity: "o2", fact: "Owned project second note." }
        ]
      });

      const queuedSave = projA.save({ memories: [{ kind: "fact", entity: "q1", fact: "Queued before dispose." }] });
      let disposeP;
      const recallDuringDispose = projOwned.recall("Owned project", {
        rerank: "always",
        onStage(ev) {
          if (ev.stage === "rerank" && ev.phase === "start" && !disposeP) {
            disposeP = runtime.dispose();
          }
        }
      });
      const [recDone, saveDone] = await Promise.all([recallDuringDispose, queuedSave]);
      await disposeP;

      expect(recDone.memories.length).toBe(2);
      expect(recDone.reranked).toBe(false); // graceful nested fallback instead of rejecting
      expect(saveDone.savedMemories.length).toBe(1); // queued write drained cleanly
      expect(runtime.disposed).toBe(true);
      expect(projOwned._storeClosed).toBe(true); // owned SQLite store closed by runtime.dispose()
      expect(storeA.closedCount).toBe(0); // host-provided store left open
      expect(released).toBe(created);
    } finally {
      fs.rmSync(coreDir1, { recursive: true, force: true });
      fs.rmSync(coreDirBad, { recursive: true, force: true });
      fs.rmSync(rerankDir1, { recursive: true, force: true });
      fs.rmSync(rerankDir2, { recursive: true, force: true });
      fs.rmSync(dirOwned, { recursive: true, force: true });
    }
  }, 30_000);
});
