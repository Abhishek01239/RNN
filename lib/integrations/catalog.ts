export type Support = "connect" | "per-automation" | "soon";
export interface Integration {
  id: string; name: string; icon: string; description: string; auth: string; permissions: string[]; support: Support;
  help?: string; label?: string; multiline?: boolean;
}
/**
 * connect: we store an encrypted credential after a real test.
 * per-automation: templates use it, and its secret goes only into the user's own repository.
 * soon: not built yet, and shown that way.
 */
export const integrations: Integration[] = [
  { id: "github", name: "GitHub", icon: "code", description: "Creates and runs your automations in your own repositories.", auth: "OAuth 2.0", support: "connect",
    permissions: ["repo: read and write your repositories, Actions and secrets", "workflow: add workflow files"] },
  { id: "google_sheets", name: "Google Sheets", icon: "table", description: "Read and write spreadsheets.", auth: "Service account key", support: "connect", label: "JSON key file", multiline: true,
    permissions: ["With a login: your spreadsheets. With a key: only sheets you share with it"], help: "In Google Cloud, enable the Sheets API, create a service account and download a JSON key. Paste the whole file." },
  { id: "telegram", name: "Telegram", icon: "send", description: "Send messages from your own bot.", auth: "Bot token", support: "connect", label: "Bot token",
    permissions: ["Everything your bot can do in chats it has joined"], help: "Message @BotFather on Telegram, send /newbot and copy the token." },
  { id: "discord", name: "Discord", icon: "message", description: "Post messages to one channel.", auth: "Webhook URL", support: "connect", label: "Webhook URL",
    permissions: ["Post messages in the webhook's channel"], help: "In Discord, open Channel settings, Integrations, Webhooks, then Copy webhook URL." },
  { id: "notion", name: "Notion", icon: "file", description: "Test and store a connection. No official automation uses it yet.", auth: "Integration token", support: "connect", label: "Integration token",
    permissions: ["Only pages you share with the integration"], help: "Create an internal integration at notion.so/my-integrations and copy its secret." },
  { id: "airtable", name: "Airtable", icon: "database", description: "Test and store a connection. No official automation uses it yet.", auth: "Personal access token", support: "connect", label: "Personal access token",
    permissions: ["The bases and scopes you gave the token"], help: "Create a token at airtable.com/create/tokens with access to only the bases you need." },
  { id: "openai_compatible", name: "AI provider", icon: "sparkles", description: "Any OpenAI-compatible API, such as Gemini, Groq or OpenRouter.", auth: "API key", support: "per-automation", permissions: ["Send text to the model you choose"] },
  { id: "gmail", name: "Gmail and other email", icon: "mail", description: "Read or send email with an app password.", auth: "App password", support: "per-automation", permissions: ["Read or send mail, depending on the automation"] },
  { id: "slack", name: "Slack", icon: "message", description: "Post messages to one channel.", auth: "Webhook URL", support: "per-automation", permissions: ["Post messages in the webhook's channel"] },
  { id: "youtube", name: "YouTube", icon: "youtube", description: "Upload videos or read statistics.", auth: "OAuth client or API key", support: "per-automation", permissions: ["Upload videos, or read public statistics"] },
  { id: "twitch", name: "Twitch", icon: "scissors", description: "Download clips from your channel, or from channels where you are an Editor.", auth: "OAuth client", support: "per-automation", permissions: ["Manage clips on your channel and on channels where you are an Editor"] },
  { id: "pinterest", name: "Pinterest", icon: "image", description: "Publish pins to your boards.", auth: "OAuth client", support: "per-automation", permissions: ["Read boards and create pins"] },
  { id: "supabase", name: "Supabase and Postgres", icon: "database", description: "Read and write tables.", auth: "Connection string", support: "per-automation", permissions: ["What your database user is allowed to do"] },
  { id: "rest_api", name: "REST API", icon: "globe", description: "Read data from any JSON API.", auth: "Bearer token", support: "per-automation", permissions: ["What your API token is allowed to do"] },
  { id: "webhooks", name: "Webhooks", icon: "webhook", description: "Start an automation from your own server with a GitHub event.", auth: "GitHub token on your server", support: "per-automation", permissions: ["Start workflows in one repository"] },
  { id: "google_drive", name: "Google Drive", icon: "folder", description: "Use videos from a folder in your Drive.", auth: "OAuth client", support: "per-automation", permissions: ["See and download your Drive files. Automations open only the folder you enter."] },
  { id: "google_calendar", name: "Google Calendar", icon: "calendar", description: "Read and create events.", auth: "OAuth 2.0", support: "soon", permissions: [] },
  { id: "dropbox", name: "Dropbox", icon: "folder", description: "Work with files in Dropbox. No official automation uses it yet.", auth: "OAuth 2.0", support: "soon", permissions: ["Read and write files in the app's folder"] },
  { id: "wordpress", name: "WordPress", icon: "pen", description: "Create posts and drafts.", auth: "Application password", support: "soon", permissions: [] },
];
export const integrationById = (id: string) => integrations.find((i) => i.id === id);
