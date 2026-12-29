"""Where messages go. `Channel` is the only thing the service knows, so Teams, email or SMS can
be added without touching it.

TelegramChannel   Bot API over HTTPS. Answers are fetched by long polling, so the PC needs no
                  public web address.
LogChannel        nothing is sent, only logged: used until Telegram is set up.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

logger = logging.getLogger(__name__)

# httpx logs every URL, and Telegram URLs contain the bot key.
logging.getLogger("httpx").setLevel(logging.WARNING)

POLL_S = 25
CAPTION_LIMIT = 1024


class ChannelError(Exception):
    """A message was not delivered. The text never contains the bot key."""

    def __init__(self, message: str, retry_after_s: float = 5.0) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


@dataclass(frozen=True)
class Button:
    text: str
    data: str


@dataclass(frozen=True)
class Answer:
    """Somebody pressed a button."""

    id: str
    chat_id: str
    by: str
    data: str


class Channel(Protocol):
    name: str

    async def send(
        self, chat_id: str, text: str, button: Button | None = None, photo: bytes | None = None
    ) -> int: ...
    async def edit(self, chat_id: str, message_id: int, text: str, photo: bool) -> None: ...
    async def answers(self) -> list[Answer]: ...
    async def reply(self, answer: Answer, text: str) -> None: ...
    async def close(self) -> None: ...


class LogChannel:
    name = "log"

    async def send(
        self, chat_id: str, text: str, button: Button | None = None, photo: bytes | None = None
    ) -> int:
        logger.info("Telegram is not set up, message only logged: %s", text.replace("\n", " | "))
        return 0

    async def edit(self, chat_id: str, message_id: int, text: str, photo: bool) -> None:
        return None

    async def answers(self) -> list[Answer]:
        await asyncio.sleep(3600)  # nobody can answer a log line
        return []

    async def reply(self, answer: Answer, text: str) -> None:
        return None

    async def close(self) -> None:
        return None


class TelegramChannel:
    name = "telegram"

    def __init__(self, token: str, base_url: str = "https://api.telegram.org") -> None:
        self._http = httpx.AsyncClient(
            base_url=f"{base_url.rstrip('/')}/bot{token}/", timeout=httpx.Timeout(15.0)
        )
        self._offset = 0

    async def call(self, method: str, timeout: float = 15.0, **kw: Any) -> Any:
        try:
            r = await self._http.post(method, timeout=timeout, **kw)
            body = r.json()
        except (httpx.HTTPError, ValueError) as exc:
            # Not str(exc) and no chained cause: either may show the URL with the key.
            raise ChannelError(f"{method}: {type(exc).__name__}") from None
        if not isinstance(body, dict) or not body.get("ok"):
            info = body if isinstance(body, dict) else {}
            wait = (info.get("parameters") or {}).get("retry_after", 5)
            raise ChannelError(
                f"{method}: {info.get('description', f'HTTP {r.status_code}')}", float(wait)
            )
        return body["result"]

    async def send(
        self, chat_id: str, text: str, button: Button | None = None, photo: bytes | None = None
    ) -> int:
        data: dict[str, Any] = {"chat_id": chat_id}
        if button:
            keys = [[{"text": button.text, "callback_data": button.data}]]
            data["reply_markup"] = json.dumps({"inline_keyboard": keys})
        if photo:
            files = {"photo": ("floor.jpg", photo, "image/jpeg")}
            data["caption"] = text[:CAPTION_LIMIT]
            result = await self.call("sendPhoto", data=data, files=files)
        else:
            result = await self.call("sendMessage", data=data | {"text": text})
        return int(result["message_id"])

    async def edit(self, chat_id: str, message_id: int, text: str, photo: bool) -> None:
        """New text; the button goes away because no reply_markup is sent."""
        data: dict[str, Any] = {"chat_id": chat_id, "message_id": message_id}
        try:
            if photo:
                await self.call("editMessageCaption", data=data | {"caption": text[:CAPTION_LIMIT]})
            else:
                await self.call("editMessageText", data=data | {"text": text})
        except ChannelError as exc:
            if "not modified" not in str(exc):
                raise

    async def updates(self, kinds: list[str]) -> list[dict[str, Any]]:
        """Wait up to POLL_S for news. Asking with a higher offset confirms the older ones."""
        params = {"offset": self._offset, "timeout": POLL_S, "allowed_updates": json.dumps(kinds)}
        result = await self.call("getUpdates", timeout=POLL_S + 10, data=params)
        if result:
            self._offset = max(u["update_id"] for u in result) + 1
        return result

    async def answers(self) -> list[Answer]:
        out = []
        for u in await self.updates(["callback_query"]):
            q = u.get("callback_query") or {}
            chat = (q.get("message") or {}).get("chat") or {}
            if "id" in q and "id" in chat:
                name = str((q.get("from") or {}).get("first_name") or "Somebody")[:100]
                out.append(Answer(str(q["id"]), str(chat["id"]), name, str(q.get("data", ""))))
        return out

    async def reply(self, answer: Answer, text: str) -> None:
        await self.call("answerCallbackQuery", data={"callback_query_id": answer.id, "text": text})

    async def close(self) -> None:
        await self._http.aclose()
