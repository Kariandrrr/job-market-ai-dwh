import os

import httpx

from job_dwh.config import Settings, settings


def emit_github_warning(title: str, message: str) -> None:
    if os.getenv("GITHUB_ACTIONS") == "true":
        single_line = message.replace("\n", " | ")
        print(f"::warning title={title}::{single_line}")


def send_telegram_alert(message: str, cfg: Settings = settings) -> bool:
    if not cfg.telegram_bot_token or not cfg.telegram_chat_id:
        return False

    url = f"https://api.telegram.org/bot{settings.telegram_bot_token}/sendMessage"
    try:
        resp = httpx.post(
            url, json={"chat_id": settings.telegram_chat_id, "text": message}, timeout=10.0
        )
        return resp.is_success
    except httpx.HTTPError as exc:
        print(f" ! Telegram notification delivery failed ({type(exc).__name__}: {exc})")
        return False
