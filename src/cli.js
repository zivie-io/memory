import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import pkg from "../package.json" with { type: "json" };
import { createZivieMemory } from "./engine.js";
import { runMcpServer } from "./mcp.js";
import { inspectModels, verifyModels, pullModels, resolveModelsDir } from "./models.js";

export const VERSION = pkg.version;

export function parseArgs(argv) {
  const flags = {};
  const positional = [];
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--") {
      positional.push(...argv.slice(i + 1));
      break;
    }
    if (a.startsWith("--")) {
      const eq = a.indexOf("=");
      if (eq > 0) {
        flags[a.slice(2, eq)] = a.slice(eq + 1);
      } else {
        const key = a.slice(2);
        const next = argv[i + 1];
        if (next !== undefined && !next.startsWith("--")) {
          flags[key] = next;
          i++;
        } else {
          flags[key] = true;
        }
      }
    } else if (a === "-h") {
      flags.help = true;
    } else if (a === "-v") {
      flags.version = true;
    } else {
      positional.push(a);
    }
  }
  return { command: positional[0] || "help", rest: positional.slice(1), flags };
}

function findRepoRoot(explicitDir) {
  if (explicitDir) return path.resolve(explicitDir);
  let cur = process.cwd();
  while (true) {
    if (fs.existsSync(path.join(cur, ".zm"))) return cur;
    const parent = path.dirname(cur);
    if (parent === cur) return process.cwd();
    cur = parent;
  }
}

async function readStdinText() {
  if (process.stdin.isTTY) return "";
  const chunks = [];
  for await (const chunk of process.stdin) {
    chunks.push(typeof chunk === "string" ? Buffer.from(chunk) : chunk);
  }
  return Buffer.concat(chunks).toString("utf8");
}

function formatMiB(bytes) {
  if (!bytes) return "0 B";
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`;
}

export function formatRecallText(res) {
  const lines = [];
  if (res.guarded) {
    const n = res.boundariesTriggered?.length ?? 0;
    return `Blocked by privacy redaction (${n} ${n === 1 ? "boundary" : "boundaries"} triggered).`;
  }

  if (res.memories.length > 0) {
    lines.push("Memories:");
    for (const m of res.memories) {
      const date = m.createdAt ? m.createdAt.slice(0, 10) : "";
      lines.push(`- (${m.id}) [${m.kind} | ${m.entity}${date ? ` | ${date}` : ""}] ${m.fact}`);
    }
  } else {
    lines.push("Memories: (none matched)");
  }

  const feels = res.feels || [];
  if (feels.length > 0) {
    lines.push("");
    lines.push("Feel:");
    for (const f of feels) {
      const sign = f.valence >= 0 ? "+" : "";
      lines.push(`- ${f.speaker} -> ${f.target}: ${sign}${f.valence.toFixed(2)}${f.cue ? ` ("${f.cue}")` : ""}`);
    }
  }

  if (res.style) {
    lines.push("");
    lines.push(`Style: ${res.style.summary} (concise ${res.style.concise}, direct ${res.style.direct})`);
  }

  if (res.sessionPointer) {
    lines.push("");
    const sp = res.sessionPointer;
    const hint = res.needsTranscriptLookup ? "Missing exact detail likely; check session:" : "Related session:";
    const loc = sp.transcriptPath ? ` (${sp.transcriptPath})` : "";
    lines.push(`${hint} ${sp.id}${loc}`);
    if (res.temporalWiden && res.neighborSessions?.length > 1) {
      lines.push(`Nearby sessions: ${res.neighborSessions.map((s) => s.id).join(", ")}`);
    }
  }

  const meta = [`${res.timingsMs.total} ms`];
  if (res.reranked) meta.push("reranked");
  if (res.verified && res.verification) {
    meta.push(`verify=${res.verification.maxEntailProb}`);
  }
  meta.push(`lookup=${res.missingDetailProb}`);

  lines.push("");
  lines.push(`[${meta.join(" · ")}]`);
  return lines.join("\n");
}

function printHelp() {
  console.log(`zm v${VERSION} (zivie-mem-1) - local memory engine for coding agents

Usage:
  zm init [--tone-guard] [--rerank auto|off|always] [--verify off|auto|always] [--loading lazy|eager] [--idle-unload-ms 120000]
  zm save "<fact>" [--kind decision|fact|preference|pattern|rule|boundary|private] [--entity <name>] [--supersedes m1,m2] [--session <id>]
  zm save --feel "<target>" --valence <-1..1> [--cue "<reason>"] [--speaker User]
  zm save [--file <path|->]                  Read structured JSON { memories, feels, session, summary }
  zm recall "<question>" [--limit 8] [--rerank auto|always|off] [--verify off|auto|always] [--json]
  zm feel [topic] [--json]                   Inspect tracked impressions in the 36 KiB feel grid
  zm forget <id|topic> [--json]              Delete memory/feel signals and rebuild state cleanly
  zm pointer [--session <id>] [--transcript <path>] [--summary "<text>"]
                                             Record a zero-LLM session pointer (also reads Claude Code hook stdin)
  zm rerank "<query>" [--file <path|->] [--json]
                                             Rank newline-separated passages with zivie-rerank-1 (149M)
  zm verify "<query>" [--file <path|->] [--json]
                                             Check evidence entailment with zivie-verify-1 (NLI)
  zm taste "<query>" [--file <path|->] [--json]
                                             Rank candidate replies with zivie-taste-1 (448 B state)
  zm models [status|verify|pull] [--core|--rerank|--verify|--all] [--from <dir>] [--target <dir>] [--json]
                                             Inspect, SHA-256 verify, or pull local ONNX model artifacts
  zm setup [claude-code|mcp] [--write]       Print (or install) Claude Code PreCompact hook or MCP config
  zm status [--json]                         Show repo .zm config, model dir, and memory counts
  zm mcp                                     Start stdio MCP server (keeps core models warm)

Global flags:
  --dir <path>         Target repo directory (defaults to nearest .zm/ or cwd)
  --models-dir <path>  Override ONNX models directory (or set ZM_MODELS_DIR)
  --json               Emit machine-readable JSON output
  --version, -v        Print version`);
}

function resolveModelsDirSoft(explicitDir, repoDir) {
  try {
    return resolveModelsDir(explicitDir, repoDir);
  } catch {
    return explicitDir
      ? path.resolve(explicitDir)
      : process.env.ZM_MODELS_DIR
        ? path.resolve(process.env.ZM_MODELS_DIR)
        : path.join(os.homedir(), ".zm", "models");
  }
}

async function handleModelsCommand(rest, flags, repoDir) {
  const sub = rest[0] || "status";
  if (sub === "pull") {
    const tiers = [];
    if (flags.all) tiers.push("all");
    if (flags.core) tiers.push("core");
    if (flags.rerank) tiers.push("rerank");
    if (flags.verify) tiers.push("verify");
    if (tiers.length === 0) tiers.push("core");
    const targetDir = flags.target || flags["models-dir"] || path.join(os.homedir(), ".zm", "models");
    const res = await pullModels({
      targetDir,
      tiers,
      baseUrl: flags["base-url"],
      fromDir: flags.from,
      onProgress: flags.json
        ? undefined
        : (ev) => {
            console.error(`  ${ev.action}: ${ev.file}${ev.url ? ` (${ev.url})` : ""}`);
          }
    });
    if (flags.json) {
      console.log(JSON.stringify(res, null, 2));
    } else {
      console.log(`Models ready in ${res.targetDir}:`);
      for (const f of res.files) {
        console.log(`  [${f.action}] ${f.file} (${formatMiB(f.bytes)})`);
      }
    }
    return;
  }

  const dir = resolveModelsDirSoft(flags["models-dir"], repoDir);
  if (sub === "verify") {
    const res = verifyModels(dir);
    if (flags.json) {
      console.log(JSON.stringify(res, null, 2));
    } else {
      console.log(`Models dir: ${res.modelsDir}`);
      for (const f of res.files) {
        const tag = f.status === "ok" ? "OK     " : f.status === "missing" ? "MISSING" : "MISMATCH";
        console.log(
          `  ${tag}  [${f.tier.padEnd(6)}] ${f.file.padEnd(32)} ${formatMiB(f.actualBytes || f.expectedBytes)}`
        );
      }
      console.log(res.ok ? "Core models verified." : "Core models incomplete or invalid.");
    }
    if (!res.ok) process.exitCode = 1;
    return;
  }

  if (sub === "status") {
    const info = inspectModels(dir);
    if (flags.json) {
      console.log(JSON.stringify(info, null, 2));
    } else {
      console.log(`Models dir: ${info.modelsDir}`);
      for (const f of info.files) {
        const tag = f.present ? "READY  " : "ABSENT ";
        console.log(
          `  ${tag}  [${f.tier.padEnd(6)}] ${f.file.padEnd(32)} ${formatMiB(f.actualBytes || f.expectedBytes)}`
        );
      }
    }
    return;
  }

  throw new Error(`Unknown models subcommand: ${sub}. Use status, verify, or pull.`);
}

function handleSetupCommand(rest, flags, repoDir) {
  const target = rest[0] || "claude-code";
  if (target === "claude-code") {
    const hookConfig = {
      hooks: {
        PreCompact: [
          {
            matcher: "",
            hooks: [{ type: "command", command: "zm pointer" }]
          }
        ]
      }
    };
    if (flags.write) {
      const settingsDir = path.join(repoDir, ".claude");
      const settingsPath = path.join(settingsDir, "settings.json");
      fs.mkdirSync(settingsDir, { recursive: true });
      let current = {};
      if (fs.existsSync(settingsPath)) {
        current = JSON.parse(fs.readFileSync(settingsPath, "utf8"));
      }
      current.hooks = current.hooks || {};
      const existing = Array.isArray(current.hooks.PreCompact) ? current.hooks.PreCompact : [];
      const already = existing.some(
        (entry) => Array.isArray(entry.hooks) && entry.hooks.some((h) => h.command === "zm pointer")
      );
      if (!already) {
        existing.push({ matcher: "", hooks: [{ type: "command", command: "zm pointer" }] });
      }
      current.hooks.PreCompact = existing;
      fs.writeFileSync(settingsPath, JSON.stringify(current, null, 2) + "\n");
      if (flags.json) console.log(JSON.stringify({ updated: settingsPath, alreadyInstalled: already }, null, 2));
      else console.log(`${already ? "Already configured" : "Installed PreCompact hook"} in ${settingsPath}`);
      return;
    }
    console.log(JSON.stringify(hookConfig, null, 2));
    return;
  }

  if (target === "mcp") {
    const mcpConfig = {
      mcpServers: {
        zivieMemory: {
          command: "zm",
          args: ["mcp", "--dir", repoDir]
        }
      }
    };
    console.log(JSON.stringify(mcpConfig, null, 2));
    return;
  }

  throw new Error(`Unknown setup target: ${target}. Use claude-code or mcp.`);
}

export async function runCli(argv = process.argv.slice(2)) {
  const { command, rest, flags } = parseArgs(argv);
  if (flags.version || command === "version") {
    console.log(`zm ${VERSION} (zivie-mem-1)`);
    return;
  }
  if (command === "help" || flags.help) {
    printHelp();
    return;
  }

  const repoDir = command === "init" ? path.resolve(flags.dir || process.cwd()) : findRepoRoot(flags.dir);

  // Fast commands that do not need ONNX Runtime booted
  if (command === "models") {
    await handleModelsCommand(rest, flags, repoDir);
    return;
  }
  if (command === "setup") {
    handleSetupCommand(rest, flags, repoDir);
    return;
  }

  const zmDir = path.join(repoDir, ".zm");
  const configPath = path.join(zmDir, "config.json");

  if (command === "init") {
    fs.mkdirSync(zmDir, { recursive: true });
    const cfg = {
      localToneGuard: Boolean(
        flags["tone-guard"] === true || flags["tone-guard"] === "true" || flags["tone-guard"] === "on"
      ),
      rerank: ["off", "auto", "always"].includes(flags.rerank) ? flags.rerank : "auto",
      verify: ["off", "auto", "always"].includes(flags.verify) ? flags.verify : "off",
      loading: flags.loading === "eager" ? "eager" : "lazy",
      idleUnloadMs: flags["idle-unload-ms"] !== undefined ? Number(flags["idle-unload-ms"]) : 120_000
    };
    fs.writeFileSync(configPath, JSON.stringify(cfg, null, 2) + "\n");
    fs.writeFileSync(path.join(zmDir, ".gitignore"), "*\n");
    const mem = await createZivieMemory({ dir: repoDir, modelsDir: flags["models-dir"], config: cfg });
    const counts = await mem.store.counts();
    const modelsDir = mem.modelsDir;
    await mem.close();
    if (flags.json) {
      console.log(JSON.stringify({ initialized: zmDir, config: cfg, modelsDir, counts }, null, 2));
    } else {
      console.log(`Initialized ${zmDir}`);
      console.log(`Models: ${modelsDir}`);
      console.log(
        `Config: localToneGuard=${cfg.localToneGuard} rerank=${cfg.rerank} verify=${cfg.verify} loading=${cfg.loading} idleUnloadMs=${cfg.idleUnloadMs}`
      );
    }
    return;
  }

  const configOverrides = {};
  if (flags["tone-guard"] !== undefined) {
    configOverrides.localToneGuard =
      flags["tone-guard"] === true || flags["tone-guard"] === "true" || flags["tone-guard"] === "on";
  }
  if (flags.rerank !== undefined) configOverrides.rerank = String(flags.rerank);
  if (flags.verify !== undefined) configOverrides.verify = String(flags.verify);
  if (flags.loading !== undefined) configOverrides.loading = String(flags.loading);

  const mem = await createZivieMemory({
    dir: repoDir,
    modelsDir: flags["models-dir"],
    config: configOverrides
  });

  try {
    if (command === "status") {
      const payload = {
        version: VERSION,
        runtime: typeof globalThis.Bun !== "undefined" ? `bun ${globalThis.Bun.version}` : `node ${process.version}`,
        repoDir,
        dbPath: mem.dbPath,
        modelsDir: mem.modelsDir,
        config: mem.config,
        counts: await mem.store.counts(),
        trackedFeels: mem.getFeels().length,
        coldStartMs: Number(mem.coldStartMs.toFixed(1))
      };
      if (flags.json) {
        console.log(JSON.stringify(payload, null, 2));
      } else {
        console.log(`Runtime: ${payload.runtime}`);
        console.log(`Repo: ${repoDir}`);
        console.log(`DB: ${mem.dbPath}`);
        console.log(`Models: ${mem.modelsDir}`);
        console.log(
          `Counts: ${payload.counts.activeMemories} active memories (${payload.counts.totalMemories} total) · ${payload.trackedFeels} feel signals · ${payload.counts.sessions} session pointers`
        );
        console.log(
          `Config: localToneGuard=${mem.config.localToneGuard} rerank=${mem.config.rerank} verify=${mem.config.verify} loading=${mem.config.loading} (${payload.coldStartMs} ms boot)`
        );
      }
      return;
    }

    if (command === "save") {
      let input = null;
      const feelTarget = flags.feel ?? flags.vibe;
      if (flags.file !== undefined) {
        const raw = flags.file === "-" ? await readStdinText() : fs.readFileSync(path.resolve(flags.file), "utf8");
        input = JSON.parse(raw);
      } else if (rest.length === 0 && !feelTarget) {
        const raw = (await readStdinText()).trim();
        if (!raw) throw new Error("Provide a fact string, --feel, or JSON on stdin / --file.");
        input = JSON.parse(raw);
      } else {
        input = {
          memories: rest.length
            ? [
                {
                  kind: flags.kind || "fact",
                  entity: flags.entity || "general",
                  fact: rest.join(" ").trim(),
                  supersedes: flags.supersedes
                    ? String(flags.supersedes)
                        .split(",")
                        .map((s) => s.trim())
                        .filter(Boolean)
                    : []
                }
              ]
            : [],
          feels: feelTarget
            ? [
                {
                  speaker: flags.speaker || "User",
                  target: String(feelTarget),
                  valence: Number(flags.valence ?? 0),
                  cue: flags.cue ? String(flags.cue) : ""
                }
              ]
            : [],
          session: flags.session ? String(flags.session) : "",
          summary: flags.summary ? String(flags.summary) : "",
          transcriptPath: flags.transcript ? String(flags.transcript) : ""
        };
      }

      const res = await mem.save({
        memories: input.memories || [],
        feels: input.feels || input.feel_signals || [],
        vibes: input.vibes || input.vibe_signals || [],
        session: input.session || input.session_id || "",
        summary: input.summary || input.session_summary || "",
        transcriptPath: input.transcriptPath || input.transcript_path || "",
        userTurns: input.userTurns || input.user_turns || [],
        scope: input.scope ?? "",
        meta: input.meta ?? {}
      });

      if (flags.json) {
        console.log(JSON.stringify(res, null, 2));
      } else {
        for (const m of res.savedMemories) {
          const rep = m.supersedes.length ? ` (replaces ${m.supersedes.join(", ")})` : "";
          console.log(`Saved ${m.id} [${m.kind} | ${m.entity}]${rep}: ${m.fact}`);
        }
        for (const f of res.savedFeels) {
          const sign = f.valence >= 0 ? "+" : "";
          console.log(`Feel ${f.speaker} -> ${f.target}: ${sign}${f.valence.toFixed(2)}`);
        }
        if (res.skippedDuplicates > 0) {
          console.log(`Skipped ${res.skippedDuplicates} duplicate(s).`);
        }
      }
      return;
    }

    if (command === "recall") {
      const q = rest.join(" ").trim();
      if (!q) throw new Error('Usage: zm recall "<question>"');
      const res = await mem.recall(q, {
        limit: flags.limit !== undefined ? Number(flags.limit) : undefined,
        rerank: flags.rerank ? String(flags.rerank) : undefined,
        verify: flags.verify ? String(flags.verify) : undefined
      });
      if (flags.json) console.log(JSON.stringify(res, null, 2));
      else console.log(formatRecallText(res));
      return;
    }

    if (command === "feel" || command === "vibes") {
      const topic = rest.join(" ").trim();
      const list = mem.getFeels(topic);
      if (flags.json) {
        console.log(JSON.stringify(list, null, 2));
      } else if (list.length === 0) {
        console.log("No tracked feel signals yet.");
      } else {
        for (const f of list) {
          const sign = f.valence >= 0 ? "+" : "";
          console.log(
            `${f.speaker} -> ${f.target}: ${sign}${f.valence.toFixed(2)} (${f.updates}x)${f.cue ? ` · "${f.cue}"` : ""}`
          );
        }
      }
      return;
    }

    if (command === "forget") {
      const target = rest.join(" ").trim();
      if (!target) throw new Error("Usage: zm forget <id|topic>");
      const res = await mem.forget(target);
      if (flags.json) console.log(JSON.stringify(res, null, 2));
      else
        console.log(
          `Removed ${res.removedMemories} memory(s) and ${res.removedFeels} feel signal(s). Rebuilt 36 KiB state.`
        );
      return;
    }

    if (command === "pointer") {
      let hookPayload = {};
      if (!flags.session && !flags.transcript && !flags.summary) {
        const raw = (await readStdinText()).trim();
        if (raw) {
          try {
            hookPayload = JSON.parse(raw);
          } catch {
            // Ignore non-JSON stdin on pointer hook.
          }
        }
      }
      const res = await mem.recordPointer({
        sessionId: flags.session || hookPayload.session_id || "",
        transcriptPath: flags.transcript || hookPayload.transcript_path || "",
        summary: flags.summary || rest.join(" ").trim() || ""
      });
      if (flags.json) console.log(JSON.stringify(res, null, 2));
      else console.log(`Recorded session pointer: ${res.sessionId} (${res.userTurnsIndexed} user turns indexed)`);
      return;
    }

    if (command === "rerank") {
      const q = rest.join(" ").trim();
      if (!q) throw new Error('Usage: zm rerank "<query>" [--file <path|->]');
      const raw =
        flags.file && flags.file !== "-" ? fs.readFileSync(path.resolve(flags.file), "utf8") : await readStdinText();
      const passages = raw
        .split(/\r?\n/)
        .map((s) => s.trim())
        .filter(Boolean);
      const scores = await mem.rerank(q, passages);
      const ranked = passages
        .map((p, i) => ({ index: i, score: Number(scores[i].toFixed(3)), passage: p }))
        .sort((a, b) => b.score - a.score);
      if (flags.json) {
        console.log(JSON.stringify(ranked, null, 2));
      } else {
        for (const r of ranked) {
          console.log(`[${r.score >= 0 ? "+" : ""}${r.score.toFixed(2)}] ${r.passage}`);
        }
      }
      return;
    }

    if (command === "verify") {
      const q = rest.join(" ").trim();
      if (!q) throw new Error('Usage: zm verify "<query>" [--file <path|->]');
      const raw =
        flags.file && flags.file !== "-" ? fs.readFileSync(path.resolve(flags.file), "utf8") : await readStdinText();
      const passages = raw
        .split(/\r?\n/)
        .map((s) => s.trim())
        .filter(Boolean);
      const res = await mem.verify(q, passages);
      if (flags.json) {
        console.log(JSON.stringify(res, null, 2));
      } else if (!res.available) {
        console.log("zivie-verify-1 is not installed yet. Run: zm models pull --verify");
      } else {
        console.log(`Sufficient: ${res.sufficient ? "yes" : "no"} (max entailment = ${res.maxEntailProb})`);
        for (const p of res.passages) {
          console.log(`[${p.entailProb.toFixed(3)} | logOdds=${p.logOdds}] ${p.text}`);
        }
      }
      return;
    }

    if (command === "taste") {
      const q = rest.join(" ").trim();
      if (!q) throw new Error('Usage: zm taste "<query>" [--file <path|->]');
      const raw =
        flags.file && flags.file !== "-" ? fs.readFileSync(path.resolve(flags.file), "utf8") : await readStdinText();
      const candidates = raw
        .split(/\r?\n/)
        .map((s) => s.trim())
        .filter(Boolean);
      const ranked = await mem.scoreTaste(q, candidates);
      if (flags.json) {
        console.log(JSON.stringify(ranked, null, 2));
      } else {
        for (const r of ranked) {
          console.log(`[${r.score >= 0 ? "+" : ""}${r.score.toFixed(3)}] ${r.text}`);
        }
      }
      return;
    }

    if (command === "mcp") {
      await runMcpServer(mem, formatRecallText, VERSION);
      return;
    }

    throw new Error(`Unknown command: ${command}. Run "zm help" for usage.`);
  } finally {
    await mem.close();
  }
}
