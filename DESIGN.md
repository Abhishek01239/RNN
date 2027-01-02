# Design guide

Start here if you work on how AutoFlow looks. You need no keys and no accounts.

## See the site on your computer

Install [Node.js](https://nodejs.org) 20.9 or newer, then:

```sh
npm install
npm run dev
```

Open http://localhost:3000. Pages update when you save a file. The dashboard, account and admin pages need a login, so ask for screenshots of those.

## Where to change what

| To change | Open |
| --- | --- |
| Colours, fonts, buttons, inputs, panels | `app/globals.css` |
| Top menu, footer and logo | `components/header.tsx`, `app/layout.tsx`, `app/icon.svg` |
| Cards, badges, messages and other shared parts | `components/ui.tsx` |
| Form fields | `components/fields.tsx` |
| The deploy form | `components/deploy-form.tsx` |
| Login and sign-up forms | `components/auth-form.tsx` |
| Icons | `components/icon.tsx` ([Lucide](https://lucide.dev/icons)) |

## Pages

| Page | File |
| --- | --- |
| Home | `app/page.tsx` |
| Explore | `app/explore/page.tsx` |
| Categories | `app/categories/page.tsx` |
| One automation | `app/automations/[id]/page.tsx` |
| Deploy an automation | `app/automations/[id]/deploy/page.tsx` |
| Integrations | `app/integrations/page.tsx` |
| Pricing | `app/pricing/page.tsx` |
| Login, sign-up | `app/login/page.tsx`, `app/signup/page.tsx` |
| Dashboard | `app/dashboard/page.tsx` |
| One deployed automation | `app/dashboard/automations/[id]/page.tsx` |
| Guides | `app/docs/`, with the text in `content/docs/` |

Styles are [Tailwind CSS](https://tailwindcss.com/docs) classes inside these files. Use the colour names from `app/globals.css`, such as `bg-panel` and `text-soft`, so that dark mode keeps working.

## Leave these alone

`lib/`, `app/api/`, `templates/`, `supabase/`, `tests/`, `scripts/` and `site/` are not design. They hold the code that runs the site and the automations.

## Before you send it

- Look at it on a phone width (about 380 pixels) and on a computer.
- Look at it in light and dark mode.
- Keep text easy to read, and keep the blue outline that shows when someone moves with the keyboard.
- Run `npm run typecheck`. It must show no errors.

## Send your change

1. Fork the repository on GitHub and make a branch in your fork.
2. Commit and push your change.
3. Open a pull request to `main`. Add a picture of before and after.

Small pull requests, one page at a time, are the easiest to check. Never put passwords or keys in a file.
