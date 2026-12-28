
"""Validation utilities for RateML mathematical expressions."""

import ast
import keyword
import re


class ExpressionValidationError(ValueError):
    """Raised when a RateML expression contains unsupported syntax."""


ALLOWED_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.Mod,
    ast.UAdd,
    ast.USub,
    ast.And,
    ast.Or,
    ast.Not,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
)


ALLOWED_FUNCTIONS = frozenset({
    "sin", "cos", "tan",
    "exp", "log", "log10",
    "sqrt", "abs", "pow",
    "sinh", "cosh", "tanh",
})


def normalize_expression(expression):
    """Normalize RateML syntax for AST validation."""

    expression = expression.strip()

    # Normalize CUDA floating-point suffixes.
    expression = re.sub(
        r"(?<![\w.])(\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)[fF]\b",
        r"\1",
        expression,
    )

    # Normalize RateML power expressions.
    expression = re.sub(
        r"\{([^{}^]+)\^([^{}^]+)\}",
        r"((\1)**(\2))",
        expression,
    )

    return expression


def parse_expression(expression):
    """Parse a mathematical expression without executing it."""

    if not isinstance(expression, str) or not expression.strip():
        raise ExpressionValidationError(
            "Expression cannot be empty"
        )

    if not re.fullmatch(
        r"[A-Za-z0-9_ \t.+*/%<>=!(),{}^-]+",
        expression,
    ):
        raise ExpressionValidationError(
            "Expression contains unsupported characters"
        )

    if any(token in expression for token in ("//", "/*", "*/")):
        raise ExpressionValidationError(
            "Unsupported operator or comment syntax"
        )

    try:
        return ast.parse(
            normalize_expression(expression),
            mode="eval",
        )
    except SyntaxError as exc:
        raise ExpressionValidationError(
            "Invalid RateML expression syntax"
        ) from exc


def validate_expression(expression, allowed_names):
    """Reject expressions outside the supported mathematical grammar."""

    tree = parse_expression(expression)

    for node in ast.walk(tree):

        if not isinstance(node, ALLOWED_NODES):
            raise ExpressionValidationError(
                f"Unsupported syntax: {type(node).__name__}"
            )

        if isinstance(node, ast.Constant):
            if type(node.value) not in (int, float, bool):
                raise ExpressionValidationError(
                    "Only numeric and boolean literals are allowed"
                )

        if isinstance(node, ast.Name):
            if (
                node.id not in allowed_names
                and node.id not in ALLOWED_FUNCTIONS
            ):
                raise ExpressionValidationError(
                    f"Unknown identifier: {node.id}"
                )

        if isinstance(node, ast.Call):
            if (
                not isinstance(node.func, ast.Name)
                or node.func.id not in ALLOWED_FUNCTIONS
                or node.keywords
            ):
                raise ExpressionValidationError(
                    "Unsupported function call"
                )


def validate_identifier(identifier):
    """Validate identifiers used in generated source code."""

    if (
        not isinstance(identifier, str)
        or not re.fullmatch(
            r"[A-Za-z_][A-Za-z0-9_]*", identifier
        )
        or keyword.iskeyword(identifier)
        or identifier.startswith("__")
    ):
        raise ExpressionValidationError(
            f"Invalid RateML identifier: {identifier!r}"
        )
