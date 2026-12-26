interface EmbedResponse {
  embeddings: number[][];
  dim: number;
  model: string;
}

export async function embedTexts(
  texts: string[],
  mlxEmbedUrl: string,
  expectedDim: number,
): Promise<number[][]> {
  if (texts.length === 0) return [];

  const res = await fetch(`${mlxEmbedUrl.replace(/\/$/, "")}/embed`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ texts }),
  });

  if (!res.ok) {
    const body = await res.text().catch(() => "");
    throw new Error(`mlx-embed returned HTTP ${res.status}: ${body || res.statusText}`);
  }

  const data = (await res.json()) as EmbedResponse;

  if (!Array.isArray(data.embeddings) || data.embeddings.length !== texts.length) {
    throw new Error(
      `mlx-embed returned ${data.embeddings?.length ?? 0} embeddings for ${texts.length} texts`,
    );
  }

  for (let i = 0; i < data.embeddings.length; i++) {
    const vec = data.embeddings[i];
    if (!Array.isArray(vec) || vec.length !== expectedDim) {
      throw new Error(
        `Embedding dim mismatch for ${data.model}: expected ${expectedDim}, got ${vec?.length ?? "invalid"} (check EMBED_DIM and pgvector column width)`,
      );
    }
  }

  return data.embeddings;
}
