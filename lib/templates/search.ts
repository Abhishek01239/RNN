import type { Category } from "../categories";
import type { CatalogEntry } from "./registry";

export interface Query { q?: string; category?: string; integration?: string; target?: string; difficulty?: string; source?: string; sort?: string; page?: number }
export const PAGE_SIZE = 12;

const fold = (s: string) => s.normalize("NFKD").replace(/\p{M}/gu, "").toLowerCase();

/** Every word must match somewhere. A match in the name counts most. */
function score(t: CatalogEntry, words: string[], category: string): number {
  const fields: [string, number][] = [[fold(t.meta.name), 10], [fold(t.meta.tags.join(" ")), 6], [fold(category), 4], [fold(t.meta.summary), 3], [fold(t.meta.description), 1],
    [fold([...t.meta.integrations.required, ...t.meta.integrations.optional].join(" ").replaceAll("_", " ")), 4]];
  let total = 0;
  for (const word of words) {
    const best = Math.max(...fields.map(([text, weight]) => (text.includes(word) ? weight + (new RegExp(`(^|\\W)${word.replace(/\W/g, "\\$&")}`).test(text) ? 1 : 0) : 0)));
    if (!best) return 0;
    total += best;
  }
  return total;
}

export function searchTemplates(all: CatalogEntry[], categories: Category[], query: Query) {
  const words = fold(query.q ?? "").split(/\s+/).filter(Boolean).slice(0, 8);
  const names = new Map(categories.map((c) => [c.id, c.name]));
  const inCategory = new Set([query.category, ...categories.filter((c) => c.parent_id === query.category).map((c) => c.id)]);
  const scores = new Map(all.map((t) => [t.meta.id, words.length ? score(t, words, names.get(t.meta.category) ?? "") : 1]));
  const found = all.filter((t) => scores.get(t.meta.id)! > 0
    && (!query.category || inCategory.has(t.meta.category))
    && (!query.integration || [...t.meta.integrations.required, ...t.meta.integrations.optional].includes(query.integration))
    && (!query.target || t.meta.targets.includes(query.target as never))
    && (!query.difficulty || t.meta.difficulty === query.difficulty)
    && (!query.source || t.source === query.source));
  const byName = (a: CatalogEntry, b: CatalogEntry) => a.meta.name.localeCompare(b.meta.name);
  const orders: Record<string, (a: CatalogEntry, b: CatalogEntry) => number> = {
    popular: (a, b) => b.stats.deployments - a.stats.deployments || b.stats.favorites - a.stats.favorites,
    recent: (a, b) => b.addedAt.localeCompare(a.addedAt),
    rating: (a, b) => (b.stats.rating ?? 0) - (a.stats.rating ?? 0) || b.stats.ratings - a.stats.ratings,
    relevance: (a, b) => scores.get(b.meta.id)! - scores.get(a.meta.id)! || Number(b.featured) - Number(a.featured),
  };
  const order = orders[query.sort ?? "relevance"] ?? orders.relevance!;
  found.sort((a, b) => order(a, b) || byName(a, b));
  const pages = Math.max(1, Math.ceil(found.length / PAGE_SIZE));
  const page = Math.min(pages, Math.max(1, Math.floor(query.page ?? 1) || 1));
  return { total: found.length, pages, page, items: found.slice((page - 1) * PAGE_SIZE, page * PAGE_SIZE) };
}
