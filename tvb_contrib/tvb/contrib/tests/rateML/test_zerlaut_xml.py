"""Regression test for pointer arguments in the bundled Zerlaut model."""

from pathlib import Path
from unittest import TestCase
from xml.etree import ElementTree


class TestZerlautXML(TestCase):
    def test_preserves_pointer_arguments(self):
        contrib_dir = Path(__file__).resolve().parents[2]
        model = ElementTree.parse(contrib_dir / "rateML" / "XMLmodels" / "zerlaut.xml")

        for name in ("_dummyPointerVar1_", "_dummyPointerVar2_"):
            with self.subTest(variable=name):
                variable = model.find(f".//DerivedVariable[@name='{name}']")
                self.assertIsNotNone(variable)
                self.assertTrue(variable.attrib["value"].endswith("&mu_V, &sigma_V, &T_V)"))
