import readline from "node:readline";

/**
 * Zero-dependency MCP JSON-RPC 2.0 stdio server (`zm mcp`).
 * Keeps the ~38 MiB core models warm for the session while auto-evicting
 * lazy specialists (`zivie-rerank-1`, `zivie-verify-1`) after `idleUnloadMs`.
 */
export async function runMcpServer(mem, formatRecallText, version = "0.1.0") {
  const tools = [
    {
      name: "zm_recall",
      description:
        "Recall relevant distilled memories, tracked topic impressions (feel grid), style cues, and rough session pointers for a question.",
      inputSchema: {
        type: "object",
        properties: {
          question: { type: "string", description: "Question or topic to recall" },
          limit: { type: "integer", description: "Max memories to return (default 8)" },
          rerank: { type: "string", enum: ["auto", "always", "off"], description: "Override reranker mode" },
          verify: {
            type: "string",
            enum: ["off", "auto", "always"],
            description: "Override NLI evidence verifier mode"
          }
        },
        required: ["question"]
      }
    },
    {
      name: "zm_save",
      description:
        "Save one-idea memories (decisions, preferences, facts, patterns, rules, boundaries) and decoded topic feel signals at compaction or milestones.",
      inputSchema: {
        type: "object",
        properties: {
          memories: {
            type: "array",
            items: {
              type: "object",
              properties: {
                kind: {
                  type: "string",
                  description: "decision | preference | fact | pattern | rule | boundary | private"
                },
                entity: { type: "string" },
                fact: { type: "string" },
                supersedes: { type: "array", items: { type: "string" } }
              },
              required: ["fact"]
            }
          },
          feels: {
            type: "array",
            items: {
              type: "object",
              properties: {
                speaker: { type: "string" },
                target: { type: "string" },
                valence: { type: "number" },
                cue: { type: "string" }
              },
              required: ["target", "valence"]
            }
          },
          session: { type: "string", description: "Optional session identifier" },
          summary: { type: "string", description: "Optional short session summary" },
          transcriptPath: { type: "string", description: "Optional local transcript path pointer" }
        }
      }
    },
    {
      name: "zm_feel",
      description: "Inspect tracked person-topic impressions stored in the 36 KiB holographic feel grid.",
      inputSchema: {
        type: "object",
        properties: {
          topic: { type: "string", description: "Optional topic filter" }
        }
      }
    },
    {
      name: "zm_forget",
      description: "Delete a memory by ID or topic and deterministically rebuild the 36 KiB feel state.",
      inputSchema: {
        type: "object",
        properties: {
          target: { type: "string", description: "Memory ID (e.g. m12) or topic keyword" }
        },
        required: ["target"]
      }
    },
    {
      name: "zm_rerank",
      description: "Rank candidate passages against a query using zivie-rerank-1 (149M 8K cross-encoder).",
      inputSchema: {
        type: "object",
        properties: {
          query: { type: "string" },
          passages: { type: "array", items: { type: "string" } }
        },
        required: ["query", "passages"]
      }
    },
    {
      name: "zm_verify",
      description: "Verify whether candidate passages entail or support a query/claim using zivie-verify-1 (NLI).",
      inputSchema: {
        type: "object",
        properties: {
          query: { type: "string" },
          passages: { type: "array", items: { type: "string" } }
        },
        required: ["query", "passages"]
      }
    },
    {
      name: "zm_status",
      description: "Return active database path, model directory, config, and memory counts.",
      inputSchema: { type: "object", properties: {} }
    }
  ];

  const send = (msg) => {
    process.stdout.write(JSON.stringify(msg) + "\n");
  };

  const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
  for await (const line of rl) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    let req;
    try {
      req = JSON.parse(trimmed);
    } catch {
      continue;
    }
    const id = req.id;
    const method = req.method;
    if (method === "notifications/initialized" || id === undefined) continue;

    try {
      if (method === "initialize") {
        send({
          jsonrpc: "2.0",
          id,
          result: {
            protocolVersion: "2024-11-05",
            capabilities: { tools: {} },
            serverInfo: { name: "zm", version }
          }
        });
      } else if (method === "ping") {
        send({ jsonrpc: "2.0", id, result: {} });
      } else if (method === "tools/list") {
        send({ jsonrpc: "2.0", id, result: { tools } });
      } else if (method === "tools/call") {
        const name = req.params?.name;
        const args = req.params?.arguments || {};
        let text = "";
        if (name === "zm_recall") {
          const r = await mem.recall(String(args.question || ""), {
            limit: args.limit,
            rerank: args.rerank,
            verify: args.verify
          });
          text = formatRecallText(r);
        } else if (name === "zm_save") {
          const r = await mem.save(args);
          text = JSON.stringify(r, null, 2);
        } else if (name === "zm_feel" || name === "zm_vibes") {
          const r = mem.getFeels(args.topic || "");
          text = JSON.stringify(r, null, 2);
        } else if (name === "zm_forget") {
          const r = await mem.forget(String(args.target || ""));
          text = JSON.stringify(r, null, 2);
        } else if (name === "zm_rerank") {
          const passages = Array.isArray(args.passages) ? args.passages.map(String) : [];
          const scores = await mem.rerank(String(args.query || ""), passages);
          const ranked = passages
            .map((p, i) => ({ index: i, score: Number(scores[i].toFixed(3)), passage: p }))
            .sort((a, b) => b.score - a.score);
          text = JSON.stringify(ranked, null, 2);
        } else if (name === "zm_verify") {
          const passages = Array.isArray(args.passages) ? args.passages.map(String) : [];
          const r = await mem.verify(String(args.query || ""), passages);
          text = JSON.stringify(r, null, 2);
        } else if (name === "zm_status") {
          text = JSON.stringify(
            {
              dbPath: mem.dbPath,
              modelsDir: mem.modelsDir,
              config: mem.config,
              counts: await mem.store.counts(),
              trackedFeels: mem.getFeels().length
            },
            null,
            2
          );
        } else {
          throw new Error(`Unknown tool: ${name}`);
        }
        send({
          jsonrpc: "2.0",
          id,
          result: { content: [{ type: "text", text }] }
        });
      } else {
        send({
          jsonrpc: "2.0",
          id,
          error: { code: -32601, message: `Method not found: ${method}` }
        });
      }
    } catch (err) {
      send({
        jsonrpc: "2.0",
        id,
        error: { code: -32000, message: err?.message || String(err) }
      });
    }
  }
}
