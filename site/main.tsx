/** The website as one page without a server: the same pages, forms and generators, with data from a file. */
import { useCallback, useEffect, useMemo, useState, type ReactNode } from "react";
import { createRoot } from "react-dom/client";
import Categories from "../app/categories/page";
import Deployment from "../app/deployment/page";
import Doc from "../app/docs/[slug]/page";
import Docs from "../app/docs/page";
import Explore from "../app/explore/page";
import Home from "../app/page";
import Pricing from "../app/pricing/page";
import Setup from "../app/automations/[id]/deploy/page";
import Detail from "../app/automations/[id]/page";
import Source from "../app/automations/[id]/source/page";
import { Header } from "../components/header";
import { Notice } from "../components/ui";
import { brand } from "../lib/brand";
import { messageOf, saveBlob, send } from "../lib/client";
import { data } from "./shims/data";
import Link, { fromHash, Nav, NotFound, toHash, type Place } from "./shims/navigation";

// The generators decode uploaded files with Node's Buffer
(globalThis as { Buffer?: unknown }).Buffer ??= { from: (text: string) => Uint8Array.from(atob(text), (c) => c.charCodeAt(0)) };

const props = <P extends object, Q>(params: P, searchParams: Q) => ({ params: Promise.resolve(params), searchParams: Promise.resolve(searchParams) });
async function render({ path, query }: Place): Promise<ReactNode> {
  const [, root, id = "", sub] = path.split("/");
  if (path === "/") return Home();
  if (root === "explore") return Explore(props({}, query));
  if (root === "categories") return Categories();
  if (root === "deployment") return <Deployment />;
  if (root === "pricing") return <Pricing />;
  if (root === "docs") return id ? Doc(props({ slug: id }, {})) : <Docs />;
  if (root === "automations") return sub === "deploy" ? Setup(props({ id }, {})) : sub === "source" ? Source(props({ id }, query)) : Detail(props({ id }, {}));
  throw new NotFound();
}
const missing = <div className="wrap py-24 text-center"><h1>This page does not exist</h1><Link href="/explore" className="btn btn-main mt-6">Explore automations</Link></div>;

function Site() {
  const [place, setPlace] = useState<Place>({ path: fromHash(location.hash), query: {} }), [page, setPage] = useState<{ key: string; view: ReactNode } | null>(null), [problem, setProblem] = useState("");
  const go = useCallback((href: string) => {
    const [path = "/", query = ""] = href.split("?"), next = { path, query: Object.fromEntries(new URLSearchParams(query)) };
    setPlace(next);
    if (location.hash !== toHash(path)) location.hash = toHash(path);
  }, []);
  useEffect(() => {
    const changed = () => setPlace((p) => (toHash(p.path) === (location.hash || "#home") ? p : { path: fromHash(location.hash), query: {} }));
    addEventListener("hashchange", changed);
    return () => removeEventListener("hashchange", changed);
  }, []);
  useEffect(() => {
    let current = true;
    render(place).catch((e) => { if (!(e instanceof NotFound)) console.error(e); return missing; }).then((view) => { if (current) { setPage({ key: JSON.stringify(place), view }); setProblem(""); if (!place.query.file) scrollTo(0, 0); } });
    return () => { current = false; };
  }, [place]);
  const nav = useMemo(() => ({ place, go }), [place, go]);
  // Links and forms that a server would answer
  const click = (e: React.MouseEvent) => {
    const a = (e.target as Element).closest("a"), href = a?.getAttribute("href") ?? "";
    if (e.defaultPrevented || !a) return;
    if (href.startsWith("/api/templates/")) { e.preventDefault(); const id = href.split("/")[3]!; setProblem(""); send<Blob>("GET", href).then((b) => saveBlob(b, `${id}.zip`)).catch((x) => setProblem(messageOf(x))); }
    else if (href.startsWith("/")) { e.preventDefault(); go(href); }
    else if (/^#(setup|main)$/.test(href)) { e.preventDefault(); document.querySelector(href)?.scrollIntoView(); }
  };
  const submit = (e: React.FormEvent) => {
    const form = e.target as HTMLFormElement;
    if (e.defaultPrevented || form.getAttribute("role") !== "search") return;
    e.preventDefault();
    go(`/explore?${new URLSearchParams([...new FormData(form)].filter(([, v]) => v) as [string, string][])}`);
  };
  return (
    <Nav.Provider value={nav}><div className="flex min-h-dvh flex-col" onClick={click} onSubmit={submit}>
      <Header user={null} />
      {problem && <div className="wrap pt-6"><Notice tone="bad">{problem}</Notice></div>}
      <main id="main" className="flex-1" key={page?.key}>{page?.view}</main>
      <footer className="mt-20 border-t border-rule bg-sunk"><div className="wrap flex flex-wrap justify-between gap-6 py-10"><div><p className="text-lg font-extrabold">{brand.name}</p><p className="mt-1 text-soft">{brand.tagline}.</p></div>
        <nav aria-label="Footer" className="flex flex-wrap gap-x-6 gap-y-2">{[["/explore", "Explore automations"], ["/docs/github-by-hand", "GitHub guide"], ["/docs/vps", "Server guide"], ["/pricing", "Pricing"]].map(([href, label]) => <Link key={href} href={href!} className="py-1.5 text-soft hover:underline">{label}</Link>)}</nav></div></footer>
    </div></Nav.Provider>
  );
}

const root = document.getElementById("root")!;
fetch("data.json").then((r) => { if (!r.ok) throw new Error(String(r.status)); return r.json(); })
  .then((d) => { Object.assign(data, d); createRoot(root).render(<Site />); }, () => { root.textContent = "The automations could not load. Reload the page."; });
