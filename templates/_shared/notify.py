"""Send a short text to Telegram, Discord or Slack."""
from __future__ import annotations

import os

from runtime import AutomationError, request, secret

LIMITS = {"telegram": 4000, "discord": 1900, "slack": 3500}


def send(channel: str, text: str, chat_id: str = "") -> None:
    text = text[: LIMITS.get(channel, 1900)]
    if channel == "telegram":
        if not chat_id:
            raise AutomationError("Enter the Telegram chat ID that should receive messages")
        base = os.environ.get("TELEGRAM_API", "https://api.telegram.org")
        request("POST", f"{base}/bot{secret('telegram_bot_token')}/sendMessage", what="Telegram",
                json={"chat_id": chat_id, "text": text, "disable_web_page_preview": False})
    elif channel == "discord":
        # allowed_mentions stops text from outside (an email subject) from pinging everyone
        request("POST", secret("discord_webhook_url"), what="Discord",
                json={"content": text, "allowed_mentions": {"parse": []}})
    elif channel == "slack":
        safe = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        request("POST", secret("slack_webhook_url"), what="Slack", json={"text": safe})
    else:
        raise AutomationError(f"Unknown notification channel: {channel}")
