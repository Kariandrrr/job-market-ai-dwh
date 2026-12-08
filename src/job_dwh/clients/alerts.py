import httpx

from job_dwh.config import settings


def send_telegram_alert(message: str) -> bool:
    if not settings.telegram_bot_token or not settings.telegram_chat_id:
        return False

    url = f"https://api.telegram.org/bot{settings.telegram_bot_token}/sendMessage"
    resp = httpx.post(
        url,
        json={"chat_id": settings.telegram_chat_id, "text": message},
        timeout=10.0
    )
    return resp.is_success