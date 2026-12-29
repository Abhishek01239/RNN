# Configuring schedules

Choose a ready-made schedule or write a custom one. Times use the time zone you select, including daylight saving time.

## Custom schedules

A cron schedule has five parts: minute, hour, day of the month, month and weekday.

| Schedule | Meaning |
| --- | --- |
| `30 9 * * *` | Every day at 09:30 |
| `0 18 * * 1-5` | Monday to Friday at 18:00 |
| `15 */4 * * *` | Every four hours, at 15 minutes past |
| `0 8 1 * *` | On the first of each month at 08:00 |

## Limits on GitHub

- The shortest interval is 5 minutes.
- Runs can start several minutes late, most often at the start of an hour. Our hourly schedules avoid that minute.
- When GitHub is very busy, it can skip a run.
- In a public repository, GitHub pauses schedules after 60 days without activity. Resume them there, under **Actions**.
- Private repositories use your monthly minutes. The deploy page shows an estimate.

For exact times, [use a server](/docs/vps).
