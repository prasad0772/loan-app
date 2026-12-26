"""Structured JSON logging with per-request correlation IDs."""

from __future__ import annotations

import json
import logging
import time
import uuid
from datetime import UTC, datetime

from flask import Flask, g, request

logger = logging.getLogger("credilens")


class JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key in ("correlation_id", "method", "path", "status", "duration_ms", "user_id"):
            val = getattr(record, key, None)
            if val is not None:
                payload[key] = val
        return json.dumps(payload)


def init_request_logging(app: Flask) -> None:
    """Attach structured JSON request/response logging and correlation ID headers."""
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLogFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False

    @app.before_request
    def _assign_correlation_id() -> None:
        incoming = request.headers.get("X-Correlation-ID", "").strip()
        g.correlation_id = incoming[:36] if incoming else f"req-{uuid.uuid4().hex[:12]}"
        g.request_start = time.perf_counter()

    @app.after_request
    def _log_response(response):
        cid = getattr(g, "correlation_id", "")
        if cid:
            response.headers["X-Correlation-ID"] = cid
        if not request.path.startswith("/static/"):
            start = getattr(g, "request_start", None)
            duration_ms = round((time.perf_counter() - start) * 1000.0, 2) if start else None
            logger.info(
                "http_request",
                extra={
                    "correlation_id": cid,
                    "method": request.method,
                    "path": request.path,
                    "status": response.status_code,
                    "duration_ms": duration_ms,
                },
            )
        return response
