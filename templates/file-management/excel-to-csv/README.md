# Excel to CSV Converter

Converts an .xlsx workbook to one CSV per sheet. Needs no accounts or API keys.

## What it does

- Creates one CSV per sheet
- Keeps dates in a standard format
- Uses calculated values instead of formulas

## How it works

1. The workbook is read from your upload or link.
2. Each sheet is written as UTF-8 CSV.
3. The files are attached to the run for download.

## Settings

| Key | Setting | Type | Required |
| --- | --- | --- | --- |
| `excel_file` | Excel file | file | No |
| `excel_url` | Or a link to the file | text | No |
| `sheets` | Sheets to convert | textarea | No |
| `delimiter` | Separator | select | No |

## Run it yourself

```sh
pip install -r requirements.txt
python main.py
```

Fill in `config.json` first and set the environment variables above.

## Security

- An uploaded workbook is committed to your repository. Use a private repository for private data.

## Troubleshooting

**A formula column is empty**

The workbook was never calculated. Open it in Excel, save it and upload it again.

## Versions

- 1.0.0 (2026-12-29): First release.

License: MIT
