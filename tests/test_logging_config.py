import json
import logging
from io import StringIO

import fraud_platform.logging_config as logging_config
from fraud_platform.logging_config import (
    StructuredFormatter,
    configure_logging,
    log_event,
)


def test_structured_formatter_outputs_json() -> None:
    formatter = StructuredFormatter()
    record = logging.LogRecord(
        name="fraud-platform",
        level=logging.INFO,
        pathname=__file__,
        lineno=10,
        msg="Prediction completed",
        args=(),
        exc_info=None,
    )

    formatted = formatter.format(record)
    payload = json.loads(formatted)

    assert payload["level"] == "INFO"
    assert payload["logger"] == "fraud-platform"
    assert payload["message"] == "Prediction completed"
    assert "timestamp" in payload


def test_structured_formatter_includes_extra_fields() -> None:
    formatter = StructuredFormatter()
    record = logging.LogRecord(
        name="fraud-platform",
        level=logging.WARNING,
        pathname=__file__,
        lineno=20,
        msg="High-risk transaction",
        args=(),
        exc_info=None,
    )
    record.structured_fields = {
        "transaction_id": "txn-123",
        "risk_score": 0.92,
    }

    payload = json.loads(formatter.format(record))

    assert payload["transaction_id"] == "txn-123"
    assert payload["risk_score"] == 0.92


def test_structured_formatter_ignores_invalid_extra_fields() -> None:
    formatter = StructuredFormatter()
    record = logging.LogRecord(
        name="fraud-platform",
        level=logging.INFO,
        pathname=__file__,
        lineno=30,
        msg="Invalid extra fields",
        args=(),
        exc_info=None,
    )
    record.structured_fields = "not-a-dictionary"

    payload = json.loads(formatter.format(record))

    assert payload["message"] == "Invalid extra fields"
    assert "structured_fields" not in payload


def test_structured_formatter_includes_exception() -> None:
    formatter = StructuredFormatter()

    try:
        raise ValueError("Invalid transaction")
    except ValueError:
        record = logging.LogRecord(
            name="fraud-platform",
            level=logging.ERROR,
            pathname=__file__,
            lineno=40,
            msg="Prediction failed",
            args=(),
            exc_info=True,
        )
        record.exc_info = __import__("sys").exc_info()

    payload = json.loads(formatter.format(record))

    assert payload["message"] == "Prediction failed"
    assert "ValueError: Invalid transaction" in payload["exception"]


def test_configure_logging_configures_root_logger_once() -> None:
    root_logger = logging.getLogger()
    original_handlers = root_logger.handlers.copy()
    original_level = root_logger.level
    original_state = logging_config._logging_configured

    try:
        logging_config._logging_configured = False

        configure_logging(logging.DEBUG)

        assert logging_config._logging_configured is True
        assert root_logger.level == logging.DEBUG
        assert len(root_logger.handlers) == 1
        assert isinstance(root_logger.handlers[0], logging.StreamHandler)
        assert isinstance(
            root_logger.handlers[0].formatter,
            StructuredFormatter,
        )

        configured_handler = root_logger.handlers[0]

        configure_logging(logging.ERROR)

        assert root_logger.handlers[0] is configured_handler
        assert root_logger.level == logging.DEBUG
    finally:
        root_logger.handlers.clear()
        root_logger.handlers.extend(original_handlers)
        root_logger.setLevel(original_level)
        logging_config._logging_configured = original_state


def test_configure_logging_writes_structured_output() -> None:
    root_logger = logging.getLogger()
    original_handlers = root_logger.handlers.copy()
    original_level = root_logger.level
    original_state = logging_config._logging_configured
    stream = StringIO()

    try:
        logging_config._logging_configured = False
        configure_logging(logging.INFO)

        handler = root_logger.handlers[0]
        handler.setStream(stream)

        logging.getLogger("fraud-platform").info("Application started")

        payload = json.loads(stream.getvalue())

        assert payload["level"] == "INFO"
        assert payload["logger"] == "fraud-platform"
        assert payload["message"] == "Application started"
    finally:
        root_logger.handlers.clear()
        root_logger.handlers.extend(original_handlers)
        root_logger.setLevel(original_level)
        logging_config._logging_configured = original_state


def test_log_event_passes_structured_fields() -> None:
    logger = logging.getLogger("fraud-platform-test")
    stream = StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(StructuredFormatter())

    original_handlers = logger.handlers.copy()
    original_level = logger.level
    original_propagate = logger.propagate

    try:
        logger.handlers.clear()
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False

        log_event(
            logger,
            logging.INFO,
            "Transaction evaluated",
            transaction_id="txn-456",
            fraud_probability=0.87,
        )

        payload = json.loads(stream.getvalue())

        assert payload["message"] == "Transaction evaluated"
        assert payload["transaction_id"] == "txn-456"
        assert payload["fraud_probability"] == 0.87
    finally:
        logger.handlers.clear()
        logger.handlers.extend(original_handlers)
        logger.setLevel(original_level)
        logger.propagate = original_propagate
