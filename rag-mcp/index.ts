import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { z } from "zod";
import { chunkText } from "./src/chunk";
import { createDb } from "./src/db";
import { embedTexts } from "./src/embed";

// Load .env relative to this file so stdio clients can spawn us from any cwd.
function loadLocalEnv() {
  const envPath = resolve(import.meta.dir, ".env");
  try {
    const raw = readFileSync(envPath, "utf8");
    for (const line of raw.split(/\r?\n/)) {
      const trimmed = line.trim();
      if (!trimmed || trimmed.startsWith("#")) continue;
      const eq = trimmed.indexOf("=");
      if (eq === -1) continue;
      const key = trimmed.slice(0, eq).trim();
      const val = trimmed.slice(eq + 1).trim();
      if (process.env[key] === undefined) {
        process.env[key] = val;
      }
    }
  } catch {
    // Missing .env is fine if env vars are supplied by the MCP client config.
  }
}

loadLocalEnv();

const DATABASE_URL = process.env.DATABASE_URL;
if (!DATABASE_URL) {
  console.error("DATABASE_URL is required (set in ~/services/rag-mcp/.env or MCP client env).");
  process.exit(1);
}

const MLX_EMBED_URL = process.env.MLX_EMBED_URL ?? "http://127.0.0.1:8090";
const EMBED_DIM = Number(process.env.EMBED_DIM ?? 1024);
const CHUNK_SIZE = Number(process.env.CHUNK_SIZE ?? 1200);
const CHUNK_OVERLAP = Number(process.env.CHUNK_OVERLAP ?? 200);

const db = createDb(DATABASE_URL);

const server = new McpServer({
  name: "rag-mcp",
  version: "0.1.0",
});

server.tool(
  "memory_search",
  "Embed a query via local MLX and search stored chunks in pgvector using cosine similarity.",
  {
    query: z.string().min(1).describe("Semantic search query"),
    category: z.string().min(1).optional().describe("Optional category filter"),
    limit: z.number().int().min(1).max(50).default(5).describe("Max matches to return"),
  },
  async ({ query, category, limit }) => {
    try {
      const [queryEmbedding] = await embedTexts([query], MLX_EMBED_URL, EMBED_DIM);
      const results = await db.searchMemory({ queryEmbedding: queryEmbedding!, category, limit });
      return {
        content: [{ type: "text", text: JSON.stringify(results, null, 2) }],
      };
    } catch (err) {
      return {
        isError: true,
        content: [
          {
            type: "text",
            text: `memory_search failed: ${err instanceof Error ? err.message : String(err)}`,
          },
        ],
      };
    }
  },
);

server.tool(
  "memory_write",
  "Chunk text, embed each chunk via local MLX, and store source + chunks atomically in pgvector.",
  {
    title: z.string().min(1).describe("Short title for the stored note/document"),
    content: z.string().min(1).describe("Full text content to chunk and index"),
    category: z.string().min(1).describe("Category label (e.g. architecture, notes, debug)"),
    metadata: z.record(z.string(), z.unknown()).optional().describe("Optional JSON metadata"),
  },
  async ({ title, content, category, metadata }) => {
    try {
      const chunks = chunkText(content, CHUNK_SIZE, CHUNK_OVERLAP);
      if (chunks.length === 0) {
        return {
          isError: true,
          content: [{ type: "text", text: "content produced zero chunks after trimming" }],
        };
      }

      const embeddings = await embedTexts(chunks, MLX_EMBED_URL, EMBED_DIM);
      const result = await db.writeMemory({
        title,
        category,
        metadata: metadata ?? {},
        chunks,
        embeddings,
      });

      return {
        content: [{ type: "text", text: JSON.stringify(result, null, 2) }],
      };
    } catch (err) {
      return {
        isError: true,
        content: [
          {
            type: "text",
            text: `memory_write failed: ${err instanceof Error ? err.message : String(err)}`,
          },
        ],
      };
    }
  },
);

const transport = new StdioServerTransport();
await server.connect(transport);
console.error(`[rag-mcp] ready (stdio) | embed=${MLX_EMBED_URL} (dim=${EMBED_DIM})`);

const shutdown = async () => {
  await db.close().catch(() => {});
  process.exit(0);
};
process.on("SIGINT", shutdown);
process.on("SIGTERM", shutdown);
