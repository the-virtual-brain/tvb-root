# -*- coding: utf-8 -*-
"""Structured, pretty-printable parameter catalog shared across fitting & SBI."""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional


class ParamsCatalog(dict):
    """Dict of parameter paths with grouped annotations and pretty-printing.

    Subclasses :class:`dict` so ``catalog['model']``, key membership, and dict
    unpacking yield plain parameter-path lists, while ``str(catalog)``,
    ``print(catalog)``, ``catalog.pretty()``, and Jupyter cell display render
    a grouped catalog with parenthetical notes.
    """

    def __init__(
        self,
        data: Mapping[str, List[str]],
        *,
        annotations: Optional[Mapping[str, str]] = None,
        section_notes: Optional[Mapping[str, str]] = None,
        title: str = "Available parameters",
    ):
        super().__init__({str(k): list(v) for k, v in data.items()})
        self._annotations: Dict[str, str] = dict(annotations or {})
        self._section_notes: Dict[str, str] = dict(section_notes or {})
        self._title: str = str(title)

    def pretty(self, *, width: int = 88, annotate: bool = True) -> str:
        """Render a multi-line human-readable parameter catalog."""
        label_w = 15
        indent = " " * (2 + label_w + 1)
        lines: List[str] = [f"{self._title}:"]
        max_w = max(40, int(width))

        for cat, paths in self.items():
            sec_note = self._section_notes.get(cat, "") if annotate else ""
            if not paths:
                empty_msg = sec_note if sec_note else "(none)"
                lines.append(f"  {cat:<{label_w}} {empty_msg}")
                continue

            tokens: List[str] = []
            for p in paths:
                ann = self._annotations.get(p) if annotate else None
                tokens.append(f"{p} ({ann})" if ann else p)

            cur = f"  {cat:<{label_w}} "
            for idx, tok in enumerate(tokens):
                sep = "," if idx < len(tokens) - 1 else ""
                item = tok + sep
                if idx == 0:
                    cur += item
                elif len(cur) + 1 + len(item) <= max_w:
                    cur += " " + item
                else:
                    lines.append(cur)
                    cur = indent + item
            lines.append(cur)
            if sec_note:
                lines.append(f"{indent}{sec_note}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.pretty()

    def _repr_pretty_(self, p, cycle: bool) -> None:
        p.text("{...}" if cycle else self.pretty())
