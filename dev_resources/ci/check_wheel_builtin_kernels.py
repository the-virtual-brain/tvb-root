#!/usr/bin/env python3
"""Verify wheel carries all 27 built-in generic kernels and runs without ExprVm."""

from __future__ import annotations

import argparse
import sys
import numpy as np
import tvb
from tvb.simulator.backend.cpp import _cpp, dfungen, expr_compiler
from tvb.simulator.backend.cpp.backend import CppBackend
from tvb.simulator.integrators import HeunDeterministic
from tvb.simulator.models.infinite_theta import CoombesByrne
from tvb.simulator.mosaic.network import NetworkSet
from tvb.simulator.mosaic.subnetwork import Subnetwork


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-venv-substr", default="wheel-venv")
    args = parser.parse_args(argv)

    print("tvb package:", tvb.__file__)
    print("extension:", _cpp.__file__)
    if args.expected_venv_substr:
        assert args.expected_venv_substr in tvb.__file__, tvb.__file__
    assert _cpp.__file__.endswith((".so", ".pyd")), _cpp.__file__

    table = _cpp.generic_model_table()
    assert table, "wheel extension carries no built-in generic model table"
    ids = sorted(int(m["mid"]) for m in table.values())
    print(f"built-in generic models: {len(table)}, ids {ids[0]}..{ids[-1]}")
    assert ids == list(range(100, 100 + len(ids))), ids
    assert len(table) == 27, f"expected 27 built-in models, got {len(table)}"

    discovered = dfungen.collect_models(only_supported=True)
    missing = sorted(set(discovered) - set(table))
    assert not missing, f"models with no built-in kernel: {missing}"

    def no_runtime_generation(*_args, **_kwargs):
        raise AssertionError(
            "wheel backend fell back to custom ExprVm compilation "
            "for a stock supported model"
        )

    expr_compiler.ensure_custom_expr_model = no_runtime_generation

    model = CoombesByrne()
    model.configure()
    subnet = Subnetwork(
        name="S",
        model=model,
        scheme=HeunDeterministic(dt=0.01),
        nnodes=3,
    )
    subnet.configure()
    net = NetworkSet(subnets=[subnet], projections=[])
    net.configure()
    data = np.asarray(CppBackend().run_network(net, 20)[0][1])
    assert data.shape == (20, 2, 3, 1), data.shape
    assert np.all(np.isfinite(data)) and np.any(data != 0.0)
    print("wheel generic model run OK:", data.shape)
    return 0


if __name__ == "__main__":
    sys.exit(main())
