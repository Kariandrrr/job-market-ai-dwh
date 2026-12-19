import argparse
import os
import sys

import httpx

from job_dwh.config import Settings, settings


def emit_github_warning(title: str, message: str) -> None:
    if os.getenv("GITHUB_ACTIONS") == "true":
        single_line = message.replace("\n", " | ")
        print(f"::warning title={title}::{single_line}")


def send_telegram_alert(message: str, cfg: Settings = settings) -> bool:
    if not cfg.telegram_bot_token.strip() or not cfg.telegram_chat_id.strip():
        print(
            "  ⚠ Telegram alert skipped: TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID is empty "
            "(check .env / GitHub Secrets / Cloud Function env vars)."
        )
        return False

    url = f"https://api.telegram.org/bot{settings.telegram_bot_token.strip()}/sendMessage"
    try:
        resp = httpx.post(
            url, json={"chat_id": settings.telegram_chat_id.strip(), "text": message}, timeout=10.0
        )
    except httpx.HTTPError as exc:
        print(
            f"  ⚠ Telegram unreachable from this network ({type(exc).__name__}: {exc}). "
            "Note: Russian cloud datacenters (Yandex Cloud) block egress to api.telegram.org; "
            "use the GitHub Actions S3 SLA monitor (`job_dwh.ingestion.sla_check`) for delivery."
        )
        return False

    if not resp.is_success:
        print(
            f"  ⚠ Telegram API rejected alert (HTTP {resp.status_code}): {resp.text} "
            "(401 = revoked/invalid token; 400 = wrong TELEGRAM_CHAT_ID or bot not started)."
        )
        return False

    print("  ✓ Telegram notification delivered.")
    return True


def _main() -> int:
    parser = argparse.ArgumentParser(description="Verify Telegram alert delivery")
    parser.add_argument(
        "--test",
        action="store_true",
        help="Send a diagnostic test message using current .env / environment settings",
    )
    args = parser.parse_args()
    if not args.test:
        parser.print_help()
        return 0

    ok = send_telegram_alert(
        "🔔 [job-market-dwh] Diagnostic test alert: Telegram integration is active!"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(_main())
