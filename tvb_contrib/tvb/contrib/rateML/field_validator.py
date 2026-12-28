
"""Validation of RateML numeric template fields."""

import re

from .expression_validator import ExpressionValidationError


NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"

BOUND = rf"(?:{NUMBER}|[+-]?inf)"

RANGE_PATTERN = (
    rf"lo\s*=\s*{NUMBER}\s*,\s*"
    rf"hi\s*=\s*{NUMBER}\s*,\s*"
    rf"step\s*=\s*{NUMBER}"
)


def validate_dimension(value, element_type):
    """Validate dimensions according to their template context."""

    value = value.strip()

    if element_type == "Constant":
        if value in ("", "None"):
            return

        pattern = RANGE_PATTERN

    elif element_type == "StateVariable":
        pattern = rf"{NUMBER}\s*,\s*{NUMBER}"

    elif element_type == "Parameter":
        pattern = rf"{NUMBER}(?:\s*,\s*{NUMBER})?"

    else:
        raise ExpressionValidationError(
            f"Unsupported dimension type: {element_type}"
        )

    if not re.fullmatch(pattern, value):
        raise ExpressionValidationError(
            f"Invalid {element_type} dimension: {value!r}"
        )


def validate_exposure(value):
    """Validate state-variable exposure boundaries."""

    value = value.strip()

    if value in ("", "None", "none"):
        return

    if not re.fullmatch(rf"{BOUND}\s*,\s*{BOUND}", value):
        raise ExpressionValidationError(
            f"Invalid exposure boundary: {value!r}"
        )
