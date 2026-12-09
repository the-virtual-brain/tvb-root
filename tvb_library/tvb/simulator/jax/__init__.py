# -*- coding: utf-8 -*-
"""Optional JAX integration layer for TVB C++ autodiff (``tvb-library[jax]``).

All JAX imports inside this package are strictly lazy so core TVB, Mosaic, and
``tvb.simulator.fit`` never require or load JAX/XLA unless explicitly invoked.
"""

from __future__ import annotations

from .bridge import (
    is_jax_available,
    make_jax_loss,
    make_jax_model_dfun,
    make_jax_simulator,
)

__all__ = [
    "is_jax_available",
    "make_jax_loss",
    "make_jax_model_dfun",
    "make_jax_simulator",
]
