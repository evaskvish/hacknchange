"""In-process IP rate limiting and ASGI request-body limit.
Limits are per worker; deploy one uvicorn worker or use gateway-wide limits.
"""
import json
import time
from collections import defaultdict, deque
from threading import Lock


class RateLimiter:
    def __init__(self, limit: int, window_seconds: float = 60):
        self.limit = limit
        self.window = window_seconds
        self._buckets = defaultdict(deque)
        self._lock = Lock()
        self._next_cleanup = time.monotonic() + window_seconds

    def allow(self, key: str):
        now = time.monotonic()
        with self._lock:
            if now >= self._next_cleanup:
                for k in tuple(self._buckets):
                    q = self._buckets[k]
                    while q and q[0] <= now - self.window: q.popleft()
                    if not q: del self._buckets[k]
                self._next_cleanup = now + self.window
            q = self._buckets[key]
            while q and q[0] <= now - self.window: q.popleft()
            if len(q) >= self.limit:
                return False
            q.append(now)
            return True


class BodyLimitMiddleware:
    """Bound incoming HTTP request bytes, even if Content-Length is missing.

    The body is buffered only up to max_bytes before it reaches the application,
    so 413 is sent before response headers are started.
    """
    def __init__(self, app, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        headers = dict(scope.get('headers', []))
        try:
            claimed = int(headers.get(b'content-length', b'0'))
        except ValueError:
            claimed = 0
        if claimed > self.max_bytes:
            return await self._reject(scope, send)
        body = bytearray()
        more = True
        while more:
            chunk = await receive()
            if chunk['type'] == 'http.disconnect':
                return
            if chunk['type'] != 'http.request':
                continue
            body.extend(chunk.get('body', b''))
            if len(body) > self.max_bytes:
                return await self._reject(scope, send)
            more = chunk.get('more_body', False)
        delivered = False
        async def replay_receive():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {'type':'http.request','body':bytes(body),'more_body':False}
            return await receive()
        await self.app(scope, replay_receive, send)

    @staticmethod
    async def _reject(scope, send):
        body = json.dumps({'error': {'code': 'BODY_TOO_LARGE',
                                    'message': 'Превышен размер запроса',
                                    'requestId': scope['state']['request_id']}}).encode('utf-8')
        await send({'type':'http.response.start','status':413,'headers':[(b'content-type',b'application/json'),(b'content-length',str(len(body)).encode())]})
        await send({'type':'http.response.body','body':body})
