# `@zivie/mem` & `zm` CLI (`zivie-mem-1`)

Local-first memory engine, JavaScript library, MCP server, and `zm` CLI for coding agents. Runs fully offline on your machine using SQLite + FTS5 and INT8 ONNX models (~39 MiB core footprint).

Licensed under **Apache-2.0**.

## Works With

- **Bun 1.2+** (`bun:sqlite` built-in) and **Node 24+** (`node:sqlite` built-in with FTS5, plus an automatic BM25 fallback on custom SQLite builds without FTS5), with zero native SQLite compilation
- **Claude Code**, **Codex**, **Antigravity**, or any agent that can run CLI commands or speak MCP over stdio
- **Embedded in-process** via `import { createZivieMemory } from "@zivie/mem"`

## Build From Source

```bash
git clone https://github.com/zivie-io/memory.git
cd memory
bun install
```

### Option A: Compile a standalone `zm` binary (macOS / Linux / Windows)

```bash
bun run build
./dist/zm help

# Optional: symlink onto your PATH
ln -sf "$(pwd)/dist/zm" /usr/local/bin/zm
```

`bun run build` compiles `./dist/zm` and places only your platform's ONNX Runtime native binding in `dist/runtime/`, so `dist/` works from any directory (including through a symlink).

### Option B: Run directly with Bun or Node 24+

```bash
# With Bun
bun ./bin/zm.js help

# With Node 24+
node ./bin/zm.js help

# Or link globally
bun link    # or: npm link
```

## Models

Core models total ~39 MiB on disk. Heavy specialists (`zivie-rerank-1` and `zivie-verify-1`) are optional, lazy-loaded only when needed, and evicted automatically after `idleUnloadMs` (default 2 minutes).

| Model | Tier | Disk | Role |
|---|---|---|---|
| `zivie-sense-1` | core | 32.55 MiB | 384-d encoder + valence, write-gate, half-life, lookup, widen heads |
| `zivie-feel-1` | core | 1.38 MB | 36 KiB holographic feel grid (1,024 slots, zero-drift write gate) |
| `zivie-expand-1` | core | 4.17 MiB | Vague-query associative expansion |
| `zivie-episode-1` | core | 475 KB | Temporal session pointer |
| `zivie-lookup-1` | core | 168 KB | Missing-detail evidence gate |
| `zivie-taste-1` | core | 78 KB | 448-byte zero-bias response style state & scorer |
| `zivie-rerank-1` | rerank | 143.53 MiB | Lazy 149M 8K cross-encoder reranker |
| `zivie-verify-1` | verify | 83.06 MiB | Lazy DeBERTa-v3-xsmall NLI evidence verifier |

```bash
# Check installed models and verify SHA-256 hashes
zm models status
zm models verify

# Download core models (~39 MiB) into ~/.zm/models
zm models pull

# Download optional lazy specialists too
zm models pull --all

# Or import from a local directory
zm models pull --core --from ./models
```

Override the models path anytime with `--models-dir <path>` or `ZM_MODELS_DIR=<path>`.

## Quick Start

```bash
# Initialize .zm/ inside your project (automatically gitignored)
zm init

# Save durable decisions, facts, patterns, or rules
zm save "Use SQLite with Drizzle for v1 instead of Postgres" --kind decision --entity database
zm save --feel "Billing Portal" --valence -0.82 --cue "Invoice export timed out twice"

# Recall memories, feel impressions, style cues, and session pointers
zm recall "which database did we pick?"

# Inspect the 36 KiB feel grid
zm feel

# Delete a memory or topic and rebuild state deterministically
zm forget "Billing Portal"
```

## Structured Compaction Save (Agent-Driven)

When your coding agent compacts a session, pass structured JSON directly into `zm save`:

```bash
zm save <<'JSON'
{
  "session": "2026-12-18-memory-cli",
  "summary": "Shipped Apache-2.0 zm CLI on Bun and Node with INT8 ONNX.",
  "memories": [
    { "kind": "decision", "entity": "cli", "fact": "Store per-repo memories in .zm/memory.db (gitignored).", "supersedes": [] }
  ],
  "feels": [
    { "speaker": "User", "target": "ONNX", "valence": 0.85, "cue": "Runs custom multi-head encoders cleanly across platforms." }
  ]
}
JSON
```

## Claude Code Hook (Zero-LLM Session Pointer)

Install the `PreCompact` hook automatically in your repo's `.claude/settings.json`:

```bash
zm setup claude-code --write
```

Or print the snippet manually (`zm setup claude-code`):

```json
{
  "hooks": {
    "PreCompact": [
      {
        "matcher": "",
        "hooks": [{ "type": "command", "command": "zm pointer" }]
      }
    ]
  }
}
```

## MCP Server (Warm Core Models)

Print MCP config for Claude Code, Codex, or Antigravity:

```bash
zm setup mcp
```

Run `zm mcp` over stdio to keep the ~39 MiB core models warm while letting `zivie-rerank-1` and `zivie-verify-1` evict automatically when idle. Exposed tools: `zm_recall`, `zm_save`, `zm_feel`, `zm_forget`, `zm_rerank`, `zm_verify`, `zm_status`.

## JavaScript Library API

```js
import { createZivieMemory } from "@zivie/mem";

const mem = await createZivieMemory({
  dir: process.cwd(),
  config: {
    localToneGuard: false,
    rerank: "auto",
    verify: "off",
    loading: "lazy",
    idleUnloadMs: 120_000
  }
});

await mem.save({
  session: "sess-1",
  memories: [{ kind: "decision", entity: "database", fact: "Use SQLite with Drizzle for v1." }],
  feels: [{ speaker: "Alex", target: "Billing Portal", valence: -0.8, cue: "Timed out twice." }]
});

const result = await mem.recall("Which database did we pick?");
console.log(result.memories, result.feels, result.trace);

await mem.close();
```

### Embedding In A Host App

`@zivie/mem` supports embedding into larger desktop or server apps without changing the core engine:

- **Custom store adapter**: pass `{ store }` to `createZivieMemory()` or `new ZivieMemory()` implementing `STORE_REQUIRED_METHODS` (sync or async methods; TypeScript definitions in `src/index.d.ts`). Host-provided stores are left open on `close()` / `dispose()` unless `{ closeStore: true }` is passed. Call `invalidateStates()` or `await refresh()` if your host mutates store rows directly outside the engine.
- **Scopes, metadata, and filters**: tag `save()` and `recordPointer()` records with `scope` and plain-JSON `meta`, and filter `recall(q, { scope, kinds, since, filter })` or `getFeels("", { scope, since, filter, includeHistory: true })`. Session IDs are unique per store (prefix with scope when storing scoped sessions). Explicit `[PRIVACY REDACT]` / `kind: "private"` guards always run before host filters, never echo private content, and are only removable by exact ID.
- **Inspection & visualization**: every `recall()` returns a structured `trace` (stage timings, candidate counts, active models) and supports an optional live `onStage` callback. `getFeels("", { includeHistory: true })` exposes per-scope dial history, and `getFeelGridSnapshot()` returns a JSON-serializable snapshot of all 1,024 instance-wide feel-grid slots (36 KiB state + 36 KiB momentum).
- **Runtime & memory lifecycle**: pass `{ ort, ortPath, modelsDir }` explicitly (explicit `ortPath` and `modelsDir` fail fast without silent fallback; `modelsDir` accepts a single path or an ordered `string[]` for layered bundled/downloaded tiers), share one ONNX session pool across multiple concurrent projects via `createSharedRuntime()` (`MemoryRuntime`) + `{ runtime }`, call `runtime.setModelsDir(...)` to hot-attach background-downloaded specialists without interrupting warm core sessions, call `unloadSpecialists()` to drop `zivie-rerank-1` / `zivie-verify-1`, `unloadAll()` to release all ONNX sessions under memory pressure (waits for active ops and reloads transparently on the next call), or `dispose()` / `close()` for full teardown.

## Benchmarks & Audit Bundles

The `benchmarks/` folder contains the local ONNX reproduction runner (`reproduce_local_onnx.py`), saved memory stores (`memories/`), per-question verdict logs (`results/`), and `bundles/SHA256SUMS.txt` behind Zivie's memory benchmark series.

The six full `.zip` audit bundles (17.1 MB total) are hosted on GitHub Releases and verified against `benchmarks/bundles/SHA256SUMS.txt`. To prepare a release locally:

```bash
bun run release:models
bun run release:benchmarks
```

## Running Tests & Checks

On a fresh clone, pull the local ONNX models into `./models` first (or point `ZM_MODELS_DIR` at an existing models folder):

```bash
bun ./bin/zm.js models pull --all --target ./models
```

Then run Bun's built-in checks and test suites:

```bash
bun check            # Type check src/*.d.ts
bun lint             # Lint JS/TS sources and tests
bun fmt              # Format code (bun fmt --check in CI)
bun test             # Full Bun test suite + compiled CLI + MCP round-trip
bun run verify       # Run bun check + bun lint + bun fmt --check + bun test
bun run test:node    # Verify Node 24+ compatibility (node:sqlite + ONNX)
```

## License

Apache License 2.0 for Zivie's code, CLI, and trained model artifacts. Third-party model backbones and derived benchmark excerpts under `benchmarks/` retain their upstream licenses (see [LICENSE](./LICENSE) and [NOTICE](./NOTICE)).
