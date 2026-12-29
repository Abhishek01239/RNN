import { seedCategories } from "../../lib/categories";
import { data } from "./data";
export type { Catalog, CatalogEntry, Stats } from "../../lib/templates/registry";
const stats = { deployments: 0, favorites: 0, rating: null, ratings: 0 };
export const getCatalog = async () => ({ categories: seedCategories, templates: data.templates.map((t) => ({ ...t, featured: data.featured.includes(t.meta.id), stats, addedAt: t.meta.changelog.at(-1)!.date })) });
export const getTemplate = async (id: string) => (await getCatalog()).templates.find((t) => t.meta.id === id) ?? null;
export const readShared = async (names: readonly string[]) => Object.fromEntries(names.map((n) => [`${n}.py`, data.shared[n]!]));
export const readDocker = async (name: string) => data.docker[name]!;
