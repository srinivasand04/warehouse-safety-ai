"""Find your Telegram chat id: run this, then press Start in the chat with your bot.

python -m notify.setup [--env-file path/to/.env]     # needs TELEGRAM_BOT_TOKEN in .env
"""

from __future__ import annotations

import argparse
import asyncio
import time

from core.config import Settings
from notify.channels import ChannelError, TelegramChannel


async def find_chats(channel: TelegramChannel, wait_s: float) -> dict[str, str]:
    """{chat id: name} of everybody who writes to the bot; stops after the first news."""
    found: dict[str, str] = {}
    end = time.monotonic() + wait_s
    while not found and time.monotonic() < end:
        for u in await channel.updates(["message"]):
            chat = (u.get("message") or {}).get("chat") or {}
            if "id" in chat:
                found[str(chat["id"])] = str(chat.get("first_name") or chat.get("title") or "?")
    for chat_id in found:
        await channel.send(chat_id, f"Connected to Warehouse SafetyAI. Your chat id: {chat_id}")
    return found


async def _run(settings: Settings, wait_s: float) -> int:
    token = settings.telegram_bot_token.get_secret_value()
    if not token:
        print("TELEGRAM_BOT_TOKEN is empty in .env. Create a bot with @BotFather first.")
        return 1
    channel = TelegramChannel(token, settings.telegram_api_url)
    try:
        me = await channel.call("getMe")
        print(f"Open https://t.me/{me['username']} on your phone and press Start (or write hi).")
        found = await find_chats(channel, wait_s)
    except ChannelError as exc:
        print(f"Telegram says: {exc}")
        return 1
    finally:
        await channel.close()
    if not found:
        print("Nobody wrote to the bot. Run this again.")
        return 1
    print("\nAdd this line to .env (pick your own name):")
    for chat_id, name in found.items():
        print(f"TELEGRAM_SUPERVISOR_CHAT_ID={chat_id}     <- {name}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Find your Telegram chat id")
    parser.add_argument("--env-file", help="default: .env in the project folder")
    parser.add_argument("--wait", type=float, default=120, help="seconds")
    args = parser.parse_args()
    settings = Settings(_env_file=args.env_file) if args.env_file else Settings()
    return asyncio.run(_run(settings, args.wait))


if __name__ == "__main__":
    raise SystemExit(main())
