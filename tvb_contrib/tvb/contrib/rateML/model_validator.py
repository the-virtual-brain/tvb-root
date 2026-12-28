
"""Validate parsed RateML models before source generation."""

from .expression_validator import (
    validate_expression,
    validate_identifier,
)
from .field_validator import (
    validate_dimension,
    validate_exposure,
)


BUILTIN_NAMES = frozenset({
    "dt", "pi", "PI", "inf", "INF",
    "n_node", "noise", "local_coupling",
})


def get_declarations(component):
    """Collect declarations used by RateML templates."""

    dynamics = component.dynamics

    return (
        list(component.constants)
        + list(component.parameters)
        + list(component.derived_parameters)
        + list(component.exposures)
        + list(dynamics.state_variables)
        + list(dynamics.derived_variables)
        + list(dynamics.conditional_derived_variables)
    )


def validate_model(model):
    """Validate declarations and mathematical expressions."""

    names = set(BUILTIN_NAMES)

    for component in model.component_types:
        validate_identifier(component.name)

        for declaration in get_declarations(component):
            validate_identifier(declaration.name)
            names.add(declaration.name)

    for component in model.component_types:
        dynamics = component.dynamics

        for constant in component.constants:
            validate_expression(constant.value, names)

            if constant.dimension is not None:
                validate_dimension(
                    constant.dimension, "Constant"
                )

        for parameter in component.parameters:
            validate_dimension(
                parameter.dimension, "Parameter"
            )

        for state in dynamics.state_variables:
            validate_dimension(
                state.dimension, "StateVariable"
            )

            if state.exposure is not None:
                validate_exposure(state.exposure)

        for item in (
            list(component.derived_parameters)
            + list(dynamics.derived_variables)
        ):
            if item.value not in (None, "", "None", "none"):
                validate_expression(item.value, names)

        for item in dynamics.conditional_derived_variables:
            for case in item.cases:
                if case.condition not in (None, "else"):
                    validate_expression(case.condition, names)

                validate_expression(case.value, names)

        for derivative in dynamics.time_derivatives:
            validate_identifier(derivative.variable)
            validate_expression(derivative.value, names)
