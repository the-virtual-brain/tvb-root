import pytest

from tvb.contrib.rateML.expression_validator import (
    validate_expression,
    ExpressionValidationError,
)


@pytest.mark.parametrize("expression", [
    "1 + 2",
    "sqrt(dt)",
    "{x1^2}",
    "1.0f / dt",
    "sin(x1) + exp(-dt)",
    "x1 < 0.0",
    "-1.6",
    "2.0 * 1e-5",
])
def test_valid_expressions(expression):
    validate_expression(expression, {"dt", "x1"})


@pytest.mark.parametrize("expression", [
    "unknown_variable",
    "unknown_function()",
    "x1.real",
    "lambda: 1",
    "'hello'",
    "1; 2",
    "[x for x in x1]",
    "(x1 := 2)",
])
def test_invalid_expressions(expression):
    with pytest.raises(ExpressionValidationError):
        validate_expression(expression, {"dt", "x1"})



from tvb.contrib.rateML.expression_validator import validate_identifier


@pytest.mark.parametrize("name", [
    "x1", "global_speed", "c_pop0",
    "_TF_e", "dV", "tau_E",
])
def test_valid_identifiers(name):
    validate_identifier(name)


@pytest.mark.parametrize("name", [
    "", "1abc", "a.b", "a-b",
    "class", "__name__", "a b",
])
def test_invalid_identifiers(name):
    with pytest.raises(ExpressionValidationError):
        validate_identifier(name)