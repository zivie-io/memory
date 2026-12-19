import { describe, it } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { createZivieMemory } from "../src/index.js";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const MODELS_DIR = path.join(REPO_ROOT, "models");
const BIN_SCRIPT = path.join(REPO_ROOT, "bin", "zm.js");

describe("Node.js 22.5+ native compatibility (node:sqlite + onnxruntime-node)", () => {
  it("runs library save/recall/feel/forget under Node.js", async () => {
    assert.equal(typeof globalThis.Bun, "undefined");
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "zm-node-"));
    try {
      const mem = await createZivieMemory({ dir, modelsDir: MODELS_DIR, config: { rerank: "off" } });
      await mem.save({
        session: "node-s1",
        memories: [{ kind: "decision", entity: "db", fact: "Node uses built-in node:sqlite with FTS5." }],
        feels: [{ speaker: "User", target: "Node SQLite", valence: 0.9, cue: "Zero native build step" }]
      });
      const rec = await mem.recall("How does Node store memories?");
      assert.equal(rec.guarded, false);
      assert.match(rec.memories[0].fact, /node:sqlite/);
      assert.ok(mem.getFeels("Node SQLite").length === 1);
      await mem.forget("Node SQLite");
      assert.equal(mem.getFeels("Node SQLite").length, 0);
      await mem.close();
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
});
