import { describe, test, expect } from "bun:test";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawnSync, spawn } from "node:child_process";
import { fileURLToPath } from "node:url";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const BIN_SCRIPT = path.join(REPO_ROOT, "bin", "zm.js");
const DIST_BIN = path.join(REPO_ROOT, "dist", process.platform === "win32" ? "zm.exe" : "zm");
const MODELS_DIR = process.env.ZM_MODELS_DIR ? path.resolve(process.env.ZM_MODELS_DIR) : path.join(REPO_ROOT, "models");

function makeTempDir(prefix = "zm-cli-") {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

function runCmd(cmd, args, { cwd, input, env } = {}) {
  const res = spawnSync(cmd, args, {
    cwd,
    input,
    encoding: "utf8",
    env: { ...process.env, ZM_MODELS_DIR: MODELS_DIR, ...(env || {}) }
  });
  if (res.status !== 0) {
    throw new Error(
      `Command failed (${res.status}): ${cmd} ${args.join(" ")}\nSTDOUT: ${res.stdout}\nSTDERR: ${res.stderr}`
    );
  }
  return res.stdout;
}

describe("zm CLI & MCP server", () => {
  test("runs full CLI workflow (init, save, recall, feel, pointer PreCompact hook, setup, forget)", () => {
    const dir = makeTempDir();
    try {
      const initOut = JSON.parse(runCmd("bun", [BIN_SCRIPT, "init", "--dir", dir, "--rerank", "off", "--json"]));
      expect(initOut.initialized).toBe(path.join(dir, ".zm"));

      runCmd("bun", [
        BIN_SCRIPT,
        "save",
        "Use Apache-2.0 for zivie-mem-1.",
        "--kind",
        "decision",
        "--entity",
        "license",
        "--dir",
        dir
      ]);
      runCmd("bun", [
        BIN_SCRIPT,
        "save",
        "--feel",
        "Billing Portal",
        "--valence",
        "-0.85",
        "--cue",
        "Slow invoice export",
        "--speaker",
        "Alex",
        "--dir",
        dir
      ]);

      const rec = JSON.parse(
        runCmd("bun", [BIN_SCRIPT, "recall", "Which license did we pick?", "--dir", dir, "--json"])
      );
      expect(rec.memories[0].fact).toContain("Apache-2.0");

      const feels = JSON.parse(runCmd("bun", [BIN_SCRIPT, "feel", "--dir", dir, "--json"]));
      expect(feels.some((f) => f.target === "Billing Portal")).toBe(true);

      // Simulate Claude Code PreCompact hook JSON on stdin
      const transcript = path.join(dir, "session.jsonl");
      fs.writeFileSync(
        transcript,
        JSON.stringify({
          type: "user",
          message: { role: "user", content: "Shipped the Apache-2.0 build script for zm." }
        }) + "\n"
      );
      const ptr = JSON.parse(
        runCmd("bun", [BIN_SCRIPT, "pointer", "--dir", dir, "--json"], {
          input: JSON.stringify({ session_id: "cc-precompact-1", transcript_path: transcript })
        })
      );
      expect(ptr.sessionId).toBe("cc-precompact-1");
      expect(ptr.userTurnsIndexed).toBe(1);

      // Setup hook installation
      const setupRes = JSON.parse(
        runCmd("bun", [BIN_SCRIPT, "setup", "claude-code", "--write", "--dir", dir, "--json"])
      );
      expect(fs.existsSync(setupRes.updated)).toBe(true);
      const settings = JSON.parse(fs.readFileSync(setupRes.updated, "utf8"));
      expect(settings.hooks.PreCompact[0].hooks[0].command).toBe("zm pointer");

      const fg = JSON.parse(runCmd("bun", [BIN_SCRIPT, "forget", "Billing Portal", "--dir", dir, "--json"]));
      expect(fg.removedFeels).toBe(1);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  }, 60_000);

  test("serves MCP JSON-RPC 2.0 over stdio", async () => {
    const dir = makeTempDir("zm-mcp-");
    try {
      runCmd("bun", [BIN_SCRIPT, "init", "--dir", dir, "--rerank", "off"]);

      const child = spawn("bun", [BIN_SCRIPT, "mcp", "--dir", dir], {
        env: { ...process.env, ZM_MODELS_DIR: MODELS_DIR },
        stdio: ["pipe", "pipe", "pipe"]
      });

      const responses = [];
      let buf = "";
      child.stdout.on("data", (chunk) => {
        buf += chunk.toString("utf8");
        const lines = buf.split("\n");
        buf = lines.pop() || "";
        for (const l of lines) if (l.trim()) responses.push(JSON.parse(l));
      });

      const send = (obj) => child.stdin.write(JSON.stringify(obj) + "\n");
      const waitForId = async (id, timeoutMs = 15_000) => {
        const start = Date.now();
        while (Date.now() - start < timeoutMs) {
          const hit = responses.find((r) => r.id === id);
          if (hit) return hit;
          await new Promise((r) => setTimeout(r, 25));
        }
        throw new Error(`Timed out waiting for MCP response id=${id}`);
      };

      send({ jsonrpc: "2.0", id: 1, method: "initialize", params: {} });
      const initR = await waitForId(1);
      expect(initR.result.serverInfo.name).toBe("zm");

      send({ jsonrpc: "2.0", id: 10, method: "ping", params: {} });
      const pingR = await waitForId(10);
      expect(pingR.result).toEqual({});

      send({ jsonrpc: "2.0", id: 2, method: "tools/list", params: {} });
      const listR = await waitForId(2);
      const names = listR.result.tools.map((t) => t.name);
      expect(names).toContain("zm_recall");
      expect(names).toContain("zm_save");
      expect(names).toContain("zm_feel");
      expect(names).toContain("zm_verify");

      send({
        jsonrpc: "2.0",
        id: 3,
        method: "tools/call",
        params: {
          name: "zm_save",
          arguments: {
            memories: [{ kind: "decision", entity: "runtime", fact: "Support both Bun and Node 24+." }]
          }
        }
      });
      const saveR = await waitForId(3);
      expect(saveR.result.content[0].text).toContain("Support both Bun and Node 24+");

      send({
        jsonrpc: "2.0",
        id: 4,
        method: "tools/call",
        params: { name: "zm_recall", arguments: { question: "Which JS runtimes do we support?" } }
      });
      const recR = await waitForId(4);
      expect(recR.result.content[0].text).toContain("Support both Bun and Node 24+");

      child.stdin.end();
      await new Promise((r) => child.on("close", r));
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  }, 60_000);

  test("compiled standalone ./dist/zm binary works directly and via symlink when built", () => {
    if (!fs.existsSync(DIST_BIN)) return;
    const dir = makeTempDir("zm-dist-");
    const linkDir = makeTempDir("zm-link-");
    const linkPath = path.join(linkDir, "zm");
    fs.symlinkSync(DIST_BIN, linkPath);
    try {
      const help = runCmd(linkPath, ["--version"], { cwd: dir });
      expect(help).toContain("zivie-mem-1");

      runCmd(linkPath, ["init", "--dir", dir, "--rerank", "off"], { cwd: dir });
      runCmd(
        linkPath,
        ["save", "Built standalone zm binary from source.", "--kind", "fact", "--entity", "build", "--dir", dir],
        {
          cwd: dir
        }
      );
      const rec = JSON.parse(runCmd(linkPath, ["recall", "How was zm built?", "--dir", dir, "--json"], { cwd: dir }));
      expect(rec.memories[0].fact).toContain("standalone zm binary");
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
      fs.rmSync(linkDir, { recursive: true, force: true });
    }
  }, 60_000);
});
