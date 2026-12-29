# Creating custom templates

A template is a folder with five files:

```
my-automation/
  metadata.json      name, category, requirements and texts
  schema.json        the settings form
  main.py            the code
  requirements.txt   exact package versions
  README.md
```

The quickest start is to [download an existing one](/automations/uptime-monitor) and change it.

## schema.json

The form is built from this file. You write no interface code.

```json
{
  "fields": [
    { "key": "spreadsheet_id", "type": "text", "label": "Spreadsheet link", "required": true },
    { "key": "mode", "type": "select", "label": "Mode", "default": "all",
      "options": [{ "value": "all", "label": "Everything" }, { "value": "new", "label": "Only new rows" }] },
    { "key": "api_key", "type": "secret", "label": "API key", "required": true,
      "show_if": { "key": "mode", "equals": ["new"] } }
  ]
}
```

Types: `text`, `textarea`, `number`, `email`, `secret`, `select`, `multiselect`, `checkbox`, `radio`, `date`, `time`, `file`, `credentials`, `oauth`.

- `show_if` shows a field only for certain answers to an earlier one.
- `credentials` needs an `integration` and lets people use a saved connection.
- `min`, `max`, `max_length`, `pattern` and `pattern_help` add checks.

## main.py

```python
from runtime import AutomationError, config, need, run, secret, summary


def main():
    cfg = config()
    if not str(need(cfg, "spreadsheet_id")).strip():
        raise AutomationError("Enter a spreadsheet link")
    key = secret("api_key")
    summary("Done")


if __name__ == "__main__":
    run(main)
```

- `config()` reads settings, and `secret()` reads a secret.
- Raise `AutomationError` for problems the user can fix.
- `State()` remembers items between runs. Set `persist_state` to `true` in the metadata.
- `write_output()` saves a file. Set `outputs` to `artifact`.
- `request()` adds time limits, safe retries and errors without secrets.

List the helper files you use in `shared`: `runtime`, `notify`, `llm`, `sheets`, `mailbox_tools`, `youtube`, `feeds`.

## Sharing it

Submit it on the [Community](/community) page. An automatic check reads the code without running it. It refuses code that starts other programs, runs text as code, turns off certificate checks or contains a key. Then an administrator reviews it.

## Adding an official template

Put the folder in `templates/<category>/<id>/` and run `npm test`. The site finds it by itself after the next deployment of the website. No interface code changes.
