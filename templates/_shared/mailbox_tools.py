"""Read mail over IMAP and send mail over SMTP, always encrypted."""
from __future__ import annotations

import email
import imaplib
import re
import smtplib
import ssl
from datetime import datetime, timedelta, timezone
from email import policy
from email.message import EmailMessage
from typing import Any, Iterator

from runtime import AutomationError, need, secret


class Inbox:
    """Opens a folder. Reading uses PEEK, so messages are never marked as read."""

    def __init__(self, cfg: dict[str, Any], readonly: bool = True) -> None:
        host = str(need(cfg, "imap_host"))
        try:
            self.imap = imaplib.IMAP4_SSL(host, int(cfg.get("imap_port") or 993), timeout=60,
                                          ssl_context=ssl.create_default_context())  # checks the certificate
        except (OSError, ssl.SSLError) as exc:
            raise AutomationError(f"Could not connect to {host}: {type(exc).__name__}") from exc
        try:
            self.imap.login(str(need(cfg, "email_address")), secret("email_password"))
        except imaplib.IMAP4.error as exc:
            raise AutomationError("The mail server refused the login. Gmail and Outlook need an app password.") from exc
        folder = str(cfg.get("folder") or "INBOX")
        status, _ = self.imap.select(self.quote(folder), readonly=readonly)
        if status != "OK":
            raise AutomationError(f"The mail folder '{folder}' does not exist")
        validity = self.imap.response("UIDVALIDITY")[1] or [b""]
        self.prefix = f"{folder}:{(validity[0] or b'').decode()}"

    @staticmethod
    def quote(value: str) -> str:
        if re.search(r"[\r\n]", value):
            raise AutomationError("Mail folder names and search words must be on one line")
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'

    def messages(self, *, days: int = 2, sender: str = "", subject: str = "", limit: int = 100,
                 skip: Any = None) -> Iterator[tuple[str, str, EmailMessage]]:
        """Yield (key, uid, message) from oldest to newest."""
        since = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%d-%b-%Y")
        terms = ["SINCE", since]
        for name, value in (("FROM", sender), ("SUBJECT", subject)):
            if value:
                terms += [name, self.quote(value)]
        if any(not t.isascii() for t in terms):
            raise AutomationError("Sender and subject filters support only basic Latin letters")
        status, data = self.imap.uid("SEARCH", *terms)
        if status != "OK":
            raise AutomationError("The mail server could not run the search")
        uids = [u.decode() for u in (data[0] or b"").split()]
        fresh = [u for u in uids if not (skip and skip(f"{self.prefix}:{u}"))]
        for uid in fresh[:limit]:
            status, parts = self.imap.uid("FETCH", uid, "(BODY.PEEK[])")
            raw = next((p[1] for p in parts or [] if isinstance(p, tuple)), None)
            if status == "OK" and raw:
                yield f"{self.prefix}:{uid}", uid, email.message_from_bytes(raw, policy=policy.default)

    def copy(self, uid: str, folder: str) -> None:
        self.imap.create(self.quote(folder))  # harmless when it already exists
        status, _ = self.imap.uid("COPY", uid, self.quote(folder))
        if status != "OK":
            raise AutomationError(f"Could not copy a message to '{folder}'")

    def close(self) -> None:
        try:
            self.imap.logout()
        except (OSError, imaplib.IMAP4.error):
            pass


def body_text(msg: EmailMessage) -> str:
    part = msg.get_body(preferencelist=("plain", "html"))
    if part is None:
        return ""
    try:
        text = part.get_content()
    except (LookupError, UnicodeDecodeError):
        text = (part.get_payload(decode=True) or b"").decode("utf-8", "replace")
    if part.get_content_type() == "text/html":
        text = re.sub(r"(?is)<(script|style).*?</\1>", " ", text)
        text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"[ \t]+", " ", text).strip()


def send_mail(cfg: dict[str, Any], to: list[str], subject: str, text: str, html: str = "",
              attachments: list[tuple[str, bytes]] | None = None) -> None:
    msg = EmailMessage()
    msg["From"] = str(need(cfg, "email_address"))
    msg["To"] = ", ".join(to)
    msg["Subject"] = re.sub(r"[\r\n]+", " ", subject)
    msg.set_content(text)
    if html:
        msg.add_alternative(html, subtype="html")
    for name, data in attachments or []:
        msg.add_attachment(data, maintype="application", subtype="octet-stream", filename=name)
    host, port = str(need(cfg, "smtp_host")), int(cfg.get("smtp_port") or 465)
    context = ssl.create_default_context()
    try:
        if port == 465:
            server: smtplib.SMTP = smtplib.SMTP_SSL(host, port, timeout=60, context=context)
        else:
            server = smtplib.SMTP(host, port, timeout=60)
            server.starttls(context=context)
        with server:
            server.login(str(cfg["email_address"]), secret("email_password"))
            server.send_message(msg)
    except smtplib.SMTPAuthenticationError as exc:
        raise AutomationError("The mail server refused the login. Gmail and Outlook need an app password.") from exc
    except (smtplib.SMTPException, OSError) as exc:
        raise AutomationError(f"The email could not be sent: {type(exc).__name__}") from exc
