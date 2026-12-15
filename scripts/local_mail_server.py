"""
Smart Park — Local mail server for demonstrating violation e-mails.

A small SMTP server (port 1025) that accepts every message without encryption
or login, stores it under demo/mailbox/, and an inbox web page (port 8025)
that lists the messages and shows each one with its evidence attachment.
Nothing leaves the machine: no real mailbox is contacted.

Uses only the Python standard library.

Usage:
    python scripts/local_mail_server.py
    then set in .env:   SMTP_HOST=localhost  SMTP_PORT=1025  SMTP_SECURITY=none
    open the inbox:     http://localhost:8025
"""
import asyncio
import email
import html
import threading
from datetime import datetime
from email import policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

BASE = Path(__file__).resolve().parent.parent
MAILBOX = BASE / "demo" / "mailbox"
SMTP_PORT, HTTP_PORT = 1025, 8025


# ── SMTP ──────────────────────────────────────────────────────────────

class SMTPSession:
    def __init__(self, reader, writer):
        self.r, self.w = reader, writer
        self.reset()

    def reset(self):
        self.mail_from, self.rcpt = None, []

    async def reply(self, line):
        self.w.write((line + "\r\n").encode())
        await self.w.drain()

    async def run(self):
        await self.reply("220 smartpark-local ESMTP ready")
        while True:
            raw = await self.r.readline()
            if not raw:
                return
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            cmd = line[:4].upper()
            if cmd in ("HELO", "EHLO"):
                if cmd == "EHLO":
                    await self.reply("250-smartpark-local")
                    await self.reply("250-8BITMIME")
                    await self.reply("250 SIZE 52428800")
                else:
                    await self.reply("250 smartpark-local")
            elif cmd == "MAIL":
                self.reset()
                self.mail_from = line.split(":", 1)[1].strip()
                await self.reply("250 OK")
            elif cmd == "RCPT":
                self.rcpt.append(line.split(":", 1)[1].strip())
                await self.reply("250 OK")
            elif cmd == "DATA":
                await self.reply("354 End data with <CR><LF>.<CR><LF>")
                chunks = []
                while True:
                    d = await self.r.readline()
                    if d in (b".\r\n", b".\n", b""):
                        break
                    if d.startswith(b".."):
                        d = d[1:]
                    chunks.append(d)
                path = save(b"".join(chunks))
                await self.reply(f"250 OK stored as {path.name}")
            elif cmd in ("RSET", "NOOP"):
                if cmd == "RSET":
                    self.reset()
                await self.reply("250 OK")
            elif cmd == "QUIT":
                await self.reply("221 Bye")
                self.w.close()
                return
            else:
                await self.reply("502 Command not implemented")


def save(data: bytes) -> Path:
    MAILBOX.mkdir(parents=True, exist_ok=True)
    path = MAILBOX / f"{datetime.now():%Y%m%d_%H%M%S_%f}.eml"
    path.write_bytes(data)
    msg = email.message_from_bytes(data, policy=policy.default)
    print(f"[mail] {datetime.now():%H:%M:%S}  to {msg['To']}  |  {msg['Subject']}", flush=True)
    return path


async def smtp_main():
    server = await asyncio.start_server(lambda r, w: SMTPSession(r, w).run(), "127.0.0.1", SMTP_PORT)
    print(f"SMTP server listening on localhost:{SMTP_PORT}", flush=True)
    async with server:
        await server.serve_forever()


# ── Inbox web page ────────────────────────────────────────────────────

STYLE = """<style>body{font-family:Segoe UI,Arial,sans-serif;margin:0;background:#f4f5f7;color:#222}
header{background:#1a1a2e;color:#fff;padding:16px 24px;font-size:18px}
main{padding:20px 24px;max-width:1000px}table{width:100%;border-collapse:collapse;background:#fff}
td,th{padding:10px 12px;border-bottom:1px solid #e5e7eb;text-align:left;font-size:14px}
th{background:#eef0f4}a{color:#2563eb;text-decoration:none}.meta{background:#fff;padding:14px;margin-bottom:12px}
img{max-width:100%;border:1px solid #ddd;margin-top:10px}</style>"""


def messages():
    MAILBOX.mkdir(parents=True, exist_ok=True)
    out = []
    for p in sorted(MAILBOX.glob("*.eml"), reverse=True):
        m = email.message_from_bytes(p.read_bytes(), policy=policy.default)
        out.append((p.name, m))
    return out


class Inbox(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, body, ctype="text/html; charset=utf-8", code=200):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = unquote(self.path)
        if path in ("/", "/index.html"):
            rows = "".join(
                f"<tr><td>{html.escape(str(m['Date'] or n[:15]))}</td><td>{html.escape(str(m['To']))}</td>"
                f"<td><a href='/m/{n}'>{html.escape(str(m['Subject']))}</a></td></tr>"
                for n, m in messages()) or "<tr><td colspan=3>No messages yet</td></tr>"
            self.send(f"<!doctype html><meta charset=utf-8><meta http-equiv=refresh content=5>"
                      f"<title>Smart Park Inbox</title>{STYLE}<header>Smart Park — local inbox "
                      f"(localhost:{SMTP_PORT})</header><main><table><tr><th>Received</th><th>To</th>"
                      f"<th>Subject</th></tr>{rows}</table></main>")
        elif path.startswith("/m/"):
            name = Path(path[3:]).name
            p = MAILBOX / name
            if not p.exists():
                return self.send("not found", "text/plain", 404)
            m = email.message_from_bytes(p.read_bytes(), policy=policy.default)
            body = m.get_body(preferencelist=("html", "plain"))
            content = body.get_content() if body else ""
            if body is not None and body.get_content_type() == "text/plain":
                content = f"<pre>{html.escape(content)}</pre>"
            atts = "".join(f"<p>Attachment: {html.escape(a.get_filename() or 'file')}</p>"
                           f"<img src='/a/{name}/{k}'>" for k, a in enumerate(m.iter_attachments()))
            self.send(f"<!doctype html><meta charset=utf-8><title>{html.escape(str(m['Subject']))}</title>"
                      f"{STYLE}<header><a style='color:#9ecbff' href='/'>&larr; Inbox</a></header><main>"
                      f"<div class=meta><b>From:</b> {html.escape(str(m['From']))}<br><b>To:</b> "
                      f"{html.escape(str(m['To']))}<br><b>Subject:</b> {html.escape(str(m['Subject']))}</div>"
                      f"{content}{atts}</main>")
        elif path.startswith("/a/"):
            _, _, name, k = path.split("/", 3)
            m = email.message_from_bytes((MAILBOX / Path(name).name).read_bytes(), policy=policy.default)
            a = list(m.iter_attachments())[int(k)]
            self.send(a.get_content(), a.get_content_type())
        else:
            self.send("not found", "text/plain", 404)


def main():
    httpd = ThreadingHTTPServer(("127.0.0.1", HTTP_PORT), Inbox)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    print(f"Inbox page: http://localhost:{HTTP_PORT}", flush=True)
    print(f"Messages are stored in {MAILBOX}", flush=True)
    try:
        asyncio.run(smtp_main())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
