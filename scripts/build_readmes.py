"""Write each template's README.md from metadata.json and schema.json, so they cannot disagree."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "templates"


def bullets(items):
    return "\n".join(f"- {i}" for i in items)


def readme(meta, fields):
    rows = "\n".join(
        f"| `{f['key']}` | {f['label']} | {'secret' if f['type'] in ('secret', 'credentials') else f['type']} | "
        f"{('Yes, if shown' if f.get('show_if') else 'Yes') if f.get('required') else 'No'} |" for f in fields)
    names = [f["key"] for f in fields if f["type"] in ("secret", "credentials")]
    parts = [f"# {meta['name']}", meta["description"], "## What it does", bullets(meta["what_it_does"]),
             "## How it works", "\n".join(f"{n}. {s}" for n, s in enumerate(meta["how_it_works"], 1))]
    if meta["prerequisites"]:
        parts += ["## Before you start", bullets(meta["prerequisites"])]
    parts += ["## Settings", "| Key | Setting | Type | Required |\n| --- | --- | --- | --- |\n" + rows]
    if names:
        parts += ["Secrets are never written to `config.json`. The code reads them from environment variables: "
                  + ", ".join(f"`SECRET_{n.upper()}`" for n in names) + "."]
    parts += ["## Run it yourself", "```sh\npip install -r requirements.txt\npython main.py\n```",
              "Fill in `config.json` first and set the environment variables above."]
    for title, items in (("Permissions", meta["permissions"]), ("Security", meta["security_notes"])):
        if items:
            parts += [f"## {title}", bullets(items)]
    if meta["cost_notes"]:
        parts += ["## Costs", meta["cost_notes"]]
    if meta["troubleshooting"]:
        parts += ["## Troubleshooting", "\n\n".join(f"**{t['problem']}**\n\n{t['fix']}" for t in meta["troubleshooting"])]
    parts += ["## Versions", bullets(f"{c['version']} ({c['date']}): {c['notes']}" for c in meta["changelog"]),
              f"License: {meta['license']}"]
    return "\n\n".join(parts) + "\n"


stale = []
for path in sorted(ROOT.glob("*/*/metadata.json")):
    text = readme(json.loads(path.read_text("utf-8")), json.loads((path.parent / "schema.json").read_text("utf-8"))["fields"])
    target = path.parent / "README.md"
    if not target.exists() or target.read_text("utf-8") != text:
        stale.append(path.parent.name)
        if "--check" not in sys.argv:
            target.write_text(text, "utf-8")
if "--check" in sys.argv and stale:
    sys.exit(f"Run npm run templates:readme. Out of date: {', '.join(stale)}")
