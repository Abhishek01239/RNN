"use client";
import { useSyncExternalStore } from "react";

const never = () => () => {};
/** Shows a time in the reader's own time zone. The server renders UTC, so the page never jumps between two meanings. */
export function Time({ value, empty = "Not yet" }: { value: string | null | undefined; empty?: string }) {
  const local = useSyncExternalStore(never, () => true, () => false);
  if (!value) return <>{empty}</>;
  const text = new Intl.DateTimeFormat("en-GB", { dateStyle: "medium", timeStyle: "short", timeZone: local ? undefined : "UTC" }).format(new Date(value));
  return <time dateTime={value} className="whitespace-nowrap">{text}{local ? "" : " UTC"}</time>;
}
export function duration(start: string | null, end: string | null) {
  if (!start || !end) return "";
  const s = Math.max(0, Math.round((Date.parse(end) - Date.parse(start)) / 1000));
  return s < 60 ? `${s} s` : `${Math.floor(s / 60)} min ${s % 60} s`;
}
