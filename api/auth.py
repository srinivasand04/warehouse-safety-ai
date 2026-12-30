"""Optional login: one shared password (DASHBOARD_PASSWORD in .env). Empty = no login.

After login the browser holds a signed cookie that scripts cannot read. It carries only its expiry
time, so the server stores no sessions, and a new password logs everybody out.
"""

from __future__ import annotations

import hashlib
import hmac
import time
from collections import deque
from collections.abc import Callable, Collection
from http.cookies import CookieError, SimpleCookie

from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

COOKIE = "safefloor_session"
SESSION_S = 12 * 3600  # one shift
OPEN_PATHS = {"/health", "/login", "/logout", "/session"}
MAX_FAILURES, FAILURE_WINDOW_S = 5, 60.0
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


class TooManyAttempts(Exception):
    """Too many wrong passwords within a minute."""


class Auth:
    def __init__(self, password: str = "", clock: Callable[[], float] = time.time) -> None:
        self.required = bool(password)
        self._password = password.encode()
        self._clock = clock
        self._failures: deque[float] = deque()
        # scrypt is slow on purpose: a stolen cookie must not help to guess the password.
        self._key = (
            hashlib.scrypt(self._password, salt=b"safefloor-session", n=2**14, r=8, p=1)
            if password
            else b""
        )

    def _sign(self, expires: str) -> str:
        return hmac.new(self._key, expires.encode(), hashlib.sha256).hexdigest()

    def login(self, password: str) -> str | None:
        """A session token, or None for a wrong password."""
        now = self._clock()
        while self._failures and now - self._failures[0] > FAILURE_WINDOW_S:
            self._failures.popleft()
        if len(self._failures) >= MAX_FAILURES:
            raise TooManyAttempts
        if not self.required or not hmac.compare_digest(password.encode(), self._password):
            self._failures.append(now)
            return None
        expires = str(int(now + SESSION_S))
        return f"{expires}.{self._sign(expires)}"

    def valid(self, token: str | None) -> bool:
        if not self.required:
            return True
        expires, _, signature = (token or "").partition(".")
        if not hmac.compare_digest(signature.encode(), self._sign(expires).encode()):
            return False
        return expires.isdigit() and int(expires) > self._clock()


def session_token(cookie_header: str | None) -> str | None:
    try:
        morsel = SimpleCookie(cookie_header or "").get(COOKIE)
    except CookieError:
        return None
    return morsel.value if morsel else None


class AuthMiddleware:
    """Guards every path, the WebSocket included; only OPEN_PATHS work without a session."""

    def __init__(self, app: ASGIApp, auth: Auth, origins: Collection[str]) -> None:
        self.app, self.auth, self.origins = app, auth, set(origins)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket") or not self.auth.required:
            return await self.app(scope, receive, send)
        headers = Headers(scope=scope)
        ws = scope["type"] == "websocket"
        # A page of another site must not act with the user's cookie.
        origin = headers.get("origin")
        changes = ws or scope["method"] not in SAFE_METHODS
        own = origin is not None and origin.partition("://")[2] == headers.get("host")
        if changes and origin and not own and origin not in self.origins:
            return await self._refuse(ws, 403, "origin not allowed", scope, receive, send)
        if scope["path"] in OPEN_PATHS or self.auth.valid(session_token(headers.get("cookie"))):
            return await self.app(scope, receive, send)
        await self._refuse(ws, 401, "login needed", scope, receive, send)

    @staticmethod
    async def _refuse(
        ws: bool, status: int, detail: str, scope: Scope, receive: Receive, send: Send
    ) -> None:
        if ws:
            await receive()  # websocket.connect
            await send({"type": "websocket.close", "code": 1008, "reason": detail})
        else:
            await JSONResponse({"detail": detail}, status_code=status)(scope, receive, send)
