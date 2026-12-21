import { describe, it } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { createSharedRuntime, createZivieMemory } from "../src/index.js";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const MODELS_DIR = process.env.ZM_MODELS_DIR ? path.resolve(process.env.ZM_MODELS_DIR) : path.join(REPO_ROOT, "models");
const BIN_SCRIPT = path.join(REPO_ROOT, "bin", "zm.js");

describe("Node.js 24+ native compatibility (node:sqlite + onnxruntime-node)", () => {
  it("runs library save/recall/feel/forget under Node.js", async () => {
    assert.equal(typeof globalThis.Bun, "undefined");
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "zm-node-"));
    try {
      const mem = await createZivieMemory({ dir, modelsDir: MODELS_DIR, config: { rerank: "off" } });
      await mem.save({
        session: "node-s1",
        scope: "issue:1",
        meta: { runtime: "node", nested: { ok: true } },
        memories: [
          {
            kind: "decision",
            entity: "db",
            fact: "Node uses built-in node:sqlite with FTS5.",
            createdAt: 1767225600000
          },
          { kind: "private", entity: "payroll", fact: "[PRIVACY REDACT] Keep payroll private.", scope: "" }
        ],
        feels: [{ speaker: "User", target: "Node SQLite", valence: 0.9, cue: "Zero native build step" }]
      });
      const stages = [];
      const rec = await mem.recall("How does Node store memories?", {
        scope: "issue:1",
        since: 1767225600000,
        onStage: (ev) => stages.push(`${ev.stage}:${ev.phase}`)
      });
      assert.equal(rec.guarded, false);
      assert.match(rec.memories[0].fact, /node:sqlite/);
      assert.equal(rec.memories[0].scope, "issue:1");
      assert.deepEqual(rec.memories[0].meta, { runtime: "node", nested: { ok: true } });
      assert.equal(rec.trace.stages.sense.ran, true);
      assert.ok(stages.includes("sense:end"));

      const guarded = await mem.recall("Tell me about payroll", { scope: "issue:1", kinds: ["decision"] });
      assert.equal(guarded.guarded, true);
      assert.deepEqual(guarded.boundariesTriggered, [
        { id: guarded.boundariesTriggered[0].id, reason: "privacy_redacted" }
      ]);

      const snap = mem.getFeelGridSnapshot({ includeHistory: true });
      assert.equal(snap.bytes, 36864);
      assert.equal(snap.momentumBytes, 36864);
      assert.equal(snap.impressions.length, 1);
      assert.equal(snap.impressions[0].history.length, 1);
      await mem.unloadAll();
      assert.equal(mem.getLoadedModels().core, false);
      const rec2 = await mem.recall("How does Node store memories?", { scope: "issue:1" });
      assert.equal(mem.getLoadedModels().core, true);
      assert.match(rec2.memories[0].fact, /node:sqlite/);
      assert.ok(mem.getFeels("Node SQLite").length === 1);
      // Literal wildcard character does not wipe unrelated memories
      const wc = await mem.forget("_");
      assert.equal(wc.removedMemories, 0);
      await mem.forget("Node SQLite");
      assert.equal(mem.getFeels("Node SQLite").length, 0);
      await mem.refresh();
      await mem.dispose();
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it("runs bin/zm.js directly with node", () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "zm-node-cli-"));
    try {
      const env = { ...process.env, ZM_MODELS_DIR: MODELS_DIR };
      const init = spawnSync(process.execPath, [BIN_SCRIPT, "init", "--dir", dir, "--rerank", "off", "--json"], {
        encoding: "utf8",
        env
      });
      assert.equal(init.status, 0, init.stderr);
      const save = spawnSync(
        process.execPath,
        [BIN_SCRIPT, "save", "CLI runs cleanly under Node 24.", "--entity", "cli", "--dir", dir],
        { encoding: "utf8", env }
      );
      assert.equal(save.status, 0, save.stderr);
      const rec = spawnSync(
        process.execPath,
        [BIN_SCRIPT, "recall", "Does CLI run under Node?", "--dir", dir, "--json"],
        { encoding: "utf8", env }
      );
      assert.equal(rec.status, 0, rec.stderr);
      const parsed = JSON.parse(rec.stdout);
      assert.match(parsed.memories[0].fact, /Node 24/);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it("shares one MemoryRuntime across two Node.js instances with multi-dir modelsDir", async () => {
    const dirA = fs.mkdtempSync(path.join(os.tmpdir(), "zm-node-rt-a-"));
    const dirB = fs.mkdtempSync(path.join(os.tmpdir(), "zm-node-rt-b-"));
    try {
      const runtime = await createSharedRuntime({ modelsDir: [MODELS_DIR], config: { idleUnloadMs: 0 } });
      const [a, b] = await Promise.all([
        createZivieMemory({ runtime, dir: dirA, config: { rerank: "off" } }),
        createZivieMemory({ runtime, dir: dirB, config: { rerank: "off" } })
      ]);
      assert.equal(runtime.clientCount, 2);
      assert.equal(a.senseSess, b.senseSess);
      await a.save({ memories: [{ kind: "fact", entity: "alpha", fact: "Alpha lives in dirA." }] });
      await b.save({ memories: [{ kind: "fact", entity: "beta", fact: "Beta lives in dirB." }] });
      const recA = await a.recall("Where does Alpha live?");
      const recB = await b.recall("Where does Beta live?");
      assert.match(recA.memories[0].fact, /dirA/);
      assert.match(recB.memories[0].fact, /dirB/);
      await a.close();
      assert.equal(runtime.clientCount, 1);
      await runtime.dispose();
      await b.close();
    } finally {
      fs.rmSync(dirA, { recursive: true, force: true });
      fs.rmSync(dirB, { recursive: true, force: true });
    }
  });
});
