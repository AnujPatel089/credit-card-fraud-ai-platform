"""Central logging configuration for the fraud platform."""

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any

_logging_configured = False


class StructuredFormatter(logging.Formatter):
    """Format application logs as one-line JSON records."""

    def format(self, record: logging.LogRecord) -> str:
        log_record: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        structured_fields = getattr(
            record,
            "structured_fields",
            None,
        )

        if isinstance(structured_fields, dict):
            log_record.update(structured_fields)

        if record.exc_info:
            log_record["exception"] = self.formatException(record.exc_info)

        return json.dumps(
            log_record,
            ensure_ascii=False,
            default=str,
        )


def configure_logging(
    level: int = logging.INFO,
) -> None:
    """Configure application logging once."""

    global _logging_configured

    if _logging_configured:
        return

    root_logger = logging.getLogger()

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(StructuredFormatter())

    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(level)

    _logging_configured = True


def log_event(
    logger: logging.Logger,
    level: int,
    message: str,
    **fields: Any,
) -> None:
    """Write a structured log event."""

    logger.log(
        level,
        message,
        extra={
            "structured_fields": fields,
        },
    )
