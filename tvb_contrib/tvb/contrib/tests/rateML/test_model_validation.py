
"""Regression tests for RateML model validation."""

from unittest.mock import patch

import pytest
from lems.base.errors import ParseError

from tvb.contrib.rateML.XML2model import RateML
from tvb.contrib.rateML.expression_validator import (
    ExpressionValidationError,
)


@pytest.mark.parametrize(
    "model_name",
    [
        "epileptor",
        "kuramoto",
        "montbrio",
        "oscillator",
        "rwongwang",
    ],
)
@pytest.mark.parametrize("language", ["python", "cuda"])
def test_valid_model_rendering(model_name, language):
    """Supported models must continue to render."""

    with patch.object(RateML, "write_model_file") as writer:
        with patch.object(RateML, "familiarize_TVB"):
            RateML(
                model_filename=model_name,
                language=language,
            )

        assert writer.called

        if language == "python":
            generated_source = writer.call_args_list[0].args[1]

            compile(
                generated_source,
                "<generated-model>",
                "exec",
            )


@pytest.mark.parametrize(
    "model_name",
    ["../model", "invalid-name", "class", "a.b"],
)
def test_invalid_model_name(model_name):
    """Invalid identifiers must be rejected before writing."""

    with patch.object(RateML, "write_model_file") as writer:
        with pytest.raises(ExpressionValidationError):
            RateML(
                model_filename=model_name,
                language="python",
            )

        writer.assert_not_called()


@pytest.mark.parametrize("language", ["python", "cuda"])
@pytest.mark.parametrize(
    "expression",
    [
        "unknown_function()",
        "unknown_variable",
        "x1.real",
        "1; 2",
    ],
)
def test_invalid_xml_expression(tmp_path, language, expression):
    """Invalid XML expressions must fail before source is written."""

    from pathlib import Path
    import xml.etree.ElementTree as ET

    original = (
        Path(RateML.default_XML_folder()) / "epileptor.xml"
    )

    tree = ET.parse(original)

    derivative = next(
        element
        for element in tree.getroot().iter()
        if element.tag.split("}")[-1] == "TimeDerivative"
    )

    derivative.set("value", expression)

    tree.write(
        tmp_path / "invalid_model.xml",
        encoding="utf-8",
        xml_declaration=True,
    )

    with patch.object(RateML, "write_model_file") as writer:
        with patch.object(RateML, "familiarize_TVB") as familiarize:
            with pytest.raises((ExpressionValidationError, ParseError)):
                RateML(
                    model_filename="invalid_model",
                    language=language,
                    XMLfolder=str(tmp_path),
                    GENfolder=str(tmp_path),
                )

            writer.assert_not_called()
            familiarize.assert_not_called()
