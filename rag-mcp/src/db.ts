import { SQL } from "bun";

export interface SearchResult {
  chunkId: number;
  sourceId: number;
  title: string;
  category: string;
  content: string;
  similarity: number;
  metadata: Record<string, unknown>;
  createdAt: string;
}

function toVectorLiteral(vec: number[]): string {
  return `[${vec.join(",")}]`;
}

export function createDb(databaseUrl: string) {
  const sql = new SQL(databaseUrl);

  async function writeMemory(params: {
    title: string;
    category: string;
    sourceRef?: string;
    metadata: Record<string, unknown>;
    chunks: string[];
    embeddings: number[][];
  }): Promise<{ sourceId: number; chunkCount: number }> {
    const { title, category, sourceRef, metadata, chunks, embeddings } = params;
    if (chunks.length !== embeddings.length) {
      throw new Error(`Chunk count (${chunks.length}) != embedding count (${embeddings.length})`);
    }

    const metaJson = JSON.stringify(metadata);

    const sourceId = await sql.begin(async (tx) => {
      const [source] = await tx`
        INSERT INTO sources (category, title, source_ref, metadata)
        VALUES (${category}, ${title}, ${sourceRef ?? null}, ${metaJson}::jsonb)
        RETURNING id
      `;

      const sid = Number(source.id);

      for (let i = 0; i < chunks.length; i++) {
        const chunkMeta = JSON.stringify({
          ...metadata,
          chunk_index: i,
          chunk_total: chunks.length,
        });
        const vec = toVectorLiteral(embeddings[i]!);
        await tx`
          INSERT INTO chunks (source_id, category, metadata, content, embedding)
          VALUES (${sid}, ${category}, ${chunkMeta}::jsonb, ${chunks[i]!}, ${vec}::vector)
        `;
      }

      return sid;
    });

    return { sourceId, chunkCount: chunks.length };
  }

  async function searchMemory(params: {
    queryEmbedding: number[];
    category?: string;
    limit: number;
  }): Promise<SearchResult[]> {
    const vec = toVectorLiteral(params.queryEmbedding);

    const where = params.category
      ? sql`WHERE c.category = ${params.category}`
      : sql``;

    const rows = await sql`
      SELECT
        c.id AS chunk_id,
        c.source_id,
        s.title,
        c.category,
        c.content,
        1 - (c.embedding <=> ${vec}::vector) AS similarity,
        c.metadata,
        s.created_at
      FROM chunks c
      JOIN sources s ON s.id = c.source_id
      ${where}
      ORDER BY c.embedding <=> ${vec}::vector
      LIMIT ${params.limit}
    `;

    return rows.map((r: Record<string, unknown>) => ({
      chunkId: Number(r.chunk_id),
      sourceId: Number(r.source_id),
      title: String(r.title),
      category: String(r.category),
      content: String(r.content),
      similarity: Number(r.similarity),
      metadata:
        typeof r.metadata === "string"
          ? (JSON.parse(r.metadata) as Record<string, unknown>)
          : ((r.metadata as Record<string, unknown>) ?? {}),
      createdAt: String(r.created_at),
    }));
  }

  async function close() {
    await sql.close();
  }

  return { writeMemory, searchMemory, close };
}
