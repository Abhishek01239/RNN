import { createContext, useContext, type AnchorHTMLAttributes } from "react";

/** Pages have addresses such as #a-uptime-monitor. A search or filter stays in memory. */
export interface Place { path: string; query: Record<string, string> }
export const toHash = (path: string) => {
  const [, root, id, sub] = path.split("/");
  if (root === "automations") return `#${sub === "deploy" ? "setup" : sub === "source" ? "source" : "a"}-${id}`;
  if (root === "docs" && id) return `#docs-${id}`;
  return `#${root || "home"}`;
};
export const fromHash = (hash: string): string => {
  const h = hash.replace(/^#/, ""), m = /^(a|setup|source|docs)-(.+)$/.exec(h);
  if (m) return m[1] === "docs" ? `/docs/${m[2]}` : `/automations/${m[2]}${m[1] === "setup" ? "/deploy" : m[1] === "source" ? "/source" : ""}`;
  return h === "home" || !h ? "/" : `/${h}`;
};
export const Nav = createContext<{ place: Place; go(href: string): void }>({ place: { path: "/", query: {} }, go() {} });
export const useRouter = () => { const { go } = useContext(Nav); return { push: go, refresh() {} }; };
export const usePathname = () => useContext(Nav).place.path;
export class NotFound extends Error {}
export const notFound = (): never => { throw new NotFound(); };
export const redirect = notFound;

export default function Link({ href, ...rest }: AnchorHTMLAttributes<HTMLAnchorElement> & { href: string }) {
  const { place, go } = useContext(Nav), full = href.startsWith("?") ? place.path + href : href;
  return <a {...rest} href={toHash(full.split("?")[0]!)} onClick={(e) => { rest.onClick?.(e); if (e.metaKey || e.ctrlKey || e.shiftKey) return; e.preventDefault(); go(full); }} />;
}
