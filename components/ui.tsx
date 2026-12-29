import Link from "next/link";
import { CircleAlert, CircleCheck, Star } from "lucide-react";
import type { CatalogEntry } from "@/lib/templates/registry";
import { Icon } from "./icon";

export const DIFFICULTY = { beginner: "Beginner", intermediate: "Intermediate", advanced: "Advanced" };
export const TARGETS: Record<string, string> = { "github-actions": "GitHub Actions", docker: "VPS with Docker", local: "Your computer" };

/** A line with three stops: where data comes from, what happens to it, where it ends up. */
export function Line({ flow, large = false }: { flow: { icon: string; label: string }[]; large?: boolean }) {
  return (
    <ol className={`grid grid-cols-3 ${large ? "gap-0 py-2" : ""}`}>
      {flow.map((stop, i) => (
        <li key={i} className="relative flex flex-col items-center text-center">
          {i < 2 && <span aria-hidden className={`absolute left-1/2 w-full bg-sheet ${large ? "top-7 h-2" : "top-[1.1rem] h-1"}`} />}
          <span className={`relative grid place-items-center rounded-full border-ink bg-panel ${large ? "size-16 border-[3px]" : "size-10 border-2"}`}>
            <Icon name={stop.icon} className={large ? "size-7" : "size-[1.1rem]"} />
          </span>
          <span className={`mt-2 px-1 leading-tight text-balance ${large ? "font-semibold" : "text-xs text-soft"}`}>{stop.label}</span>
        </li>
      ))}
    </ol>
  );
}

export function Tag({ children, tone = "plain" }: { children: React.ReactNode; tone?: "plain" | "ok" | "bad" | "warn" | "blue" }) {
  const tones = { plain: "bg-sunk text-soft", ok: "bg-ok-wash text-ok", bad: "bg-bad-wash text-bad", warn: "bg-warn-wash text-warn", blue: "bg-blue-wash text-blue" };
  return <span className={`inline-flex items-center gap-1 rounded px-2 py-0.5 text-sm font-medium whitespace-nowrap ${tones[tone]}`}>{children}</span>;
}

export function TemplateCard({ t, category }: { t: CatalogEntry; category?: string }) {
  return (
    <Link href={`/automations/${t.meta.id}`} className="panel flex flex-col p-5 shadow-xs transition-shadow hover:border-control hover:shadow-md">
      <Line flow={t.meta.flow} />
      <h3 className="mt-5">{t.meta.name}</h3>
      <p className="mt-1 mb-4 text-soft">{t.meta.summary}</p>
      <div className="mt-auto flex flex-wrap items-center gap-2">
        <Tag tone="ok">Free</Tag>
        <Tag>{DIFFICULTY[t.meta.difficulty]}</Tag>
        {category && <Tag>{category}</Tag>}
        {t.source === "community" && <Tag tone="blue">By {t.authorName}</Tag>}
        {t.stats.rating !== null && <Tag><Star aria-hidden className="size-3.5" /> {t.stats.rating} ({t.stats.ratings})</Tag>}
        {t.stats.deployments > 0 && <Tag>{t.stats.deployments} running</Tag>}
      </div>
    </Link>
  );
}

export const Grid = ({ children }: { children: React.ReactNode }) => <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-3">{children}</div>;

export function Notice({ tone, title, children }: { tone: "ok" | "bad" | "warn" | "blue"; title?: string; children?: React.ReactNode }) {
  const tones = { ok: "bg-ok-wash text-ok", bad: "bg-bad-wash text-bad", warn: "bg-warn-wash text-warn", blue: "bg-blue-wash text-blue" };
  const Shape = tone === "ok" ? CircleCheck : CircleAlert;
  return (
    <div role={tone === "bad" ? "alert" : "status"} className={`flex gap-3 rounded-md p-4 ${tones[tone]}`}>
      <Shape aria-hidden className="mt-0.5 size-5 shrink-0" />
      <div className="min-w-0">{title && <p className="font-semibold">{title}</p>}<div className="text-ink [overflow-wrap:anywhere]">{children}</div></div>
    </div>
  );
}

export function Empty({ title, children }: { title: string; children: React.ReactNode }) {
  return <div className="rounded-lg border border-dashed border-control p-8 text-center"><h3>{title}</h3><div className="mt-2 text-soft">{children}</div></div>;
}

export function PageHead({ title, children }: { title: string; children?: React.ReactNode }) {
  return <header className="mb-8"><h1>{title}</h1>{children && <div className="mt-3 max-w-[65ch] text-lg text-soft">{children}</div>}</header>;
}

const STATUS: Record<string, [string, "plain" | "ok" | "bad" | "warn" | "blue"]> = {
  active: ["Active", "ok"], paused: ["Paused", "warn"], failed: ["Failed", "bad"], deploying: ["Deploying", "blue"], pending: ["Pending", "plain"], running: ["Running", "blue"],
  successful: ["Successful", "ok"], cancelled: ["Cancelled", "plain"], unknown: ["Unknown", "plain"], succeeded: ["Succeeded", "ok"], approved: ["Approved", "ok"], rejected: ["Changes needed", "bad"],
  published: ["Published", "ok"], unpublished: ["Unpublished", "warn"], draft: ["Draft", "plain"],
};
export const StatusTag = ({ status }: { status: string }) => { const [label, tone] = STATUS[status] ?? [status, "plain" as const]; return <Tag tone={tone}>{label}</Tag>; };
