import { describe, test, expect } from "bun:test";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  createZivieMemory,
  UnigramTokenizer,
  verifyModels,
  pullModels
} from "../src/index.js";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const MODELS_DIR = path.join(REPO_ROOT, "models");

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
          { kind: "pattern", entity: "pdf-worker", fact: "PDF worker runs out of memory every week; investigate buffer leak." }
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
      expect(mayaSettings.valence).toBeLessThan(-0.10);

      const beforeVal = mem.feelGrid.read(mem._entityEmbCache.get("Alex"), mem._entityEmbCache.get("Billing Portal")).valence;
      const gated = mem.feelGrid.imprint(
        mem._entityEmbCache.get("Alex"),
        mem._entityEmbCache.get("Billing Portal"),
        new Float32Array([0, 0, 0, 0, 0, 0, 0, 0, 1.0]),
        0.08
      );
      expect(gated.gatedOut).toBe(true);
      const afterVal = mem.feelGrid.read(mem._entityEmbCache.get("Alex"), mem._entityEmbCache.get("Billing Portal")).valence;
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
  });

  test("indexes style turns, runs zivie-taste-1 scorer, records zero-LLM pointer, and reranks with zivie-rerank-1", async () => {
    const dir = makeTempDir();
    try {
      const fakeJsonl = path.join(dir, "claude-session.jsonl");
      fs.writeFileSync(
        fakeJsonl,
        [
          JSON.stringify({ type: "user", message: { role: "user", content: "Keep answers short and direct. Show the fix first." } }),
          JSON.stringify({ type: "user", message: { role: "user", content: "The PDF worker crashed with exit code 137 on the billing job." } }),
          JSON.stringify({ type: "assistant", message: { role: "assistant", content: "Checking the memory limit now." } })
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
  }, 30_000);

  test("UnigramTokenizer and zivie-verify-1 ONNX session execute cleanly", async () => {
    const dir = makeTempDir();
    const tmpModels = makeTempDir("zm-verify-models-");
    try {
      // Link/copy models + add a tiny valid Unigram tokenizer JSON to verify the ONNX path offline
      for (const f of fs.readdirSync(MODELS_DIR)) {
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
});
