import { CronExpressionParser } from "cron-parser";
import type { SCHEDULES } from "./templates/schema";

export type ScheduleName = (typeof SCHEDULES)[number];
export interface Schedule { every: ScheduleName; time?: string; weekday?: number; cron?: string; timezone: string }

export const SCHEDULE_LABELS: Record<ScheduleName, string> = {
  manual: "Only when I start it", "15_minutes": "Every 15 minutes", "30_minutes": "Every 30 minutes", hourly: "Every hour",
  "6_hours": "Every 6 hours", daily: "Every day", weekly: "Every week", custom: "Custom (cron)",
};
export const WEEKDAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];

export const validTimezone = (tz: string) => { try { new Intl.DateTimeFormat("en", { timeZone: tz }); return /^[A-Za-z_]+(\/[A-Za-z0-9_+-]+)*$/.test(tz); } catch { return false; } };

/** Browsers still report some zones by names that were replaced years ago. */
const RENAMED: Record<string, string> = { "Asia/Calcutta": "Asia/Kolkata", "Asia/Katmandu": "Asia/Kathmandu", "Asia/Rangoon": "Asia/Yangon", "Asia/Saigon": "Asia/Ho_Chi_Minh", "Europe/Kiev": "Europe/Kyiv", "America/Buenos_Aires": "America/Argentina/Buenos_Aires", "Atlantic/Faeroe": "Atlantic/Faroe", "America/Godthab": "America/Nuuk" };
export const currentZone = (tz: string) => RENAMED[tz] ?? tz;

/** `offset` spreads hourly jobs: GitHub delays runs that start at minute 0, when everyone else's do. */
export function toCron(s: Schedule, offset = 7): string | null {
  const m = 1 + (Math.abs(offset) % 13);
  const [hour, minute] = (s.time ?? "09:00").split(":").map(Number);
  switch (s.every) {
    case "manual": return null;
    case "15_minutes": return `${m},${m + 15},${m + 30},${m + 45} * * * *`;
    case "30_minutes": return `${m},${m + 30} * * * *`;
    case "hourly": return `${m} * * * *`;
    case "6_hours": return `${m} */6 * * *`;
    case "daily": return `${minute} ${hour} * * *`;
    case "weekly": return `${minute} ${hour} * * ${s.weekday ?? 1}`;
    case "custom": return (s.cron ?? "").trim().replace(/\s+/g, " ");
  }
}

/** Returns a problem to show, or null when the schedule can be used. */
export function scheduleProblem(s: Schedule): string | null {
  if (!validTimezone(s.timezone)) return "Choose a time zone from the list";
  if (s.time && !/^([01]\d|2[0-3]):[0-5]\d$/.test(s.time)) return "Choose a time";
  if (s.weekday !== undefined && !(Number.isInteger(s.weekday) && s.weekday >= 0 && s.weekday <= 6)) return "Choose a day";
  if (s.every !== "custom") return null;
  const cron = toCron(s)!;
  if (!/^[\d*/,\-\s]+$/.test(cron) || cron.split(" ").length !== 5) return "Write five parts, such as 30 9 * * 1-5";
  try {
    const it = CronExpressionParser.parse(cron, { tz: "UTC" });
    let last = it.next().getTime();
    for (let i = 0; i < 60; i++) {
      const next = it.next().getTime();
      if (next - last < 5 * 60_000) return "GitHub runs schedules at most every 5 minutes";
      last = next;
    }
  } catch { return "This is not a valid cron schedule"; }
  return null;
}

export function nextRun(cron: string | null, timezone: string): Date | null {
  if (!cron) return null;
  try { return CronExpressionParser.parse(cron, { tz: timezone }).next().toDate(); } catch { return null; }
}

/** GitHub bills each run in whole minutes, so this is runs multiplied by the template's estimate. */
export function minutesPerMonth(cron: string | null, minutesPerRun: number): number {
  if (!cron) return 0;
  try {
    const start = new Date("2027-01-01T00:00:00Z"), end = start.getTime() + 30 * 86_400_000;
    const it = CronExpressionParser.parse(cron, { tz: "UTC", currentDate: start });
    let runs = 0;
    while (runs < 10_000 && it.next().getTime() <= end) runs++;
    return runs * minutesPerRun;
  } catch { return 0; }
}

export function describeCron(cron: string | null, timezone: string): string {
  if (!cron) return "Manual";
  const [m = "", h = "", dom, mon, dow = ""] = cron.split(" ");
  const time = /^\d+$/.test(m) && /^\d+$/.test(h) ? `${h.padStart(2, "0")}:${m.padStart(2, "0")}` : "";
  if (dom === "*" && mon === "*") {
    if (time && dow === "*") return `Daily at ${time} (${timezone})`;
    if (time && /^[0-6]$/.test(dow)) return `${WEEKDAYS[Number(dow)]}s at ${time} (${timezone})`;
    if (dow === "*" && h === "*") {
      const n = m.split(",").length;
      if (/^[\d,]+$/.test(m) && [1, 2, 4].includes(n)) return n === 1 ? "Every hour" : `Every ${60 / n} minutes`;
    }
    if (dow === "*" && h === "*/6") return "Every 6 hours";
  }
  return `${cron} (${timezone})`;
}
