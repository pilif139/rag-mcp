/**
 * Splits text into overlapping chunks while preferring paragraph and line
 * boundaries over cutting mid-word or mid-sentence.
 */
export function chunkText(
  text: string,
  chunkSize = 1200,
  chunkOverlap = 200,
): string[] {
  const normalized = text.replace(/\r\n/g, "\n").trim();
  if (!normalized) return [];
  if (normalized.length <= chunkSize) return [normalized];

  const overlap = Math.min(chunkOverlap, Math.floor(chunkSize / 2));
  const paragraphs = normalized.split(/\n{2,}/).filter((p) => p.trim().length > 0);
  const chunks: string[] = [];
  let current = "";

  const flush = () => {
    const trimmed = current.trim();
    if (trimmed) chunks.push(trimmed);
    const tail = overlap > 0 ? trimmed.slice(-overlap).trimStart() : "";
    current = tail;
  };

  for (const para of paragraphs) {
    const candidate = current ? `${current}\n\n${para}` : para;
    if (candidate.length <= chunkSize) {
      current = candidate;
      continue;
    }

    if (current) {
      flush();
    }

    // If the paragraph itself fits after carrying overlap, append it.
    if (para.length <= chunkSize) {
      current = current && current.length + para.length + 2 <= chunkSize
        ? `${current}\n\n${para}`
        : para;
      continue;
    }

    // Otherwise slice the oversized paragraph on line/word boundaries.
    let remaining = para;
    while (remaining.length > chunkSize) {
      const window = remaining.slice(0, chunkSize);
      const breakIdx = Math.max(window.lastIndexOf("\n"), window.lastIndexOf(" "));
      const cut = breakIdx > chunkSize * 0.5 ? breakIdx : chunkSize;
      const slice = remaining.slice(0, cut).trim();
      if (slice) chunks.push(slice);
      remaining = remaining.slice(Math.max(cut - overlap, 1)).trimStart();
    }

    current = remaining;
  }

  if (current.trim()) {
    chunks.push(current.trim());
  }

  return chunks;
}
