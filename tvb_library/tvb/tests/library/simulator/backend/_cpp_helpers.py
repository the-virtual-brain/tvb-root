# -*- coding: utf-8 -*-
"""Shared synthetic fixtures and reference helpers for ``test_cpp_*.py``.

All TVB/SciPy/integrator imports inside builders are intentionally deferred to
function call time so importing this module introduces no top-level ``scipy``,
``h5py``, ``gdist``, ``tvb_data``, or compiled-extension import side effects.
"""

from __future__ import annotations

import numpy as np

DT_DEFAULT = 0.01

# Standard 3-node zero-diagonal asymmetric connectivity (max delay step = 3).
ASYM_WEIGHTS_3 = np.array(
    [
        [0.0, 0.45, 0.20],
        [0.30, 0.0, 0.35],
        [0.15, 0.40, 0.0],
    ],
    dtype=np.float64,
)

DELAY_STEPS_3 = np.array(
    [
        [0.0, 1.0, 3.0],
        [2.0, 0.0, 1.0],
        [3.0, 2.0, 0.0],
    ],
    dtype=np.float64,
)

# 3-node asymmetric connectivity with self-weights and max delay step = 6
# (horizon = 7 when configured at dt, matching slice/H5 ramp tests).
ASYM_WEIGHTS_3_DIAG = np.array(
    [
        [0.125, 0.75, 0.25],
        [0.5, 0.0625, 0.375],
        [0.875, 0.25, 0.1875],
    ],
    dtype=np.float64,
)

DELAY_STEPS_3_HORIZON6 = np.array(
    [
        [0.0, 1.0, 4.0],
        [3.0, 0.0, 6.0],
        [5.0, 2.0, 0.0],
    ],
    dtype=np.float64,
)

# 6-vertex dense asymmetric local-connectivity matrix and 3-ROI region mapping.
SURF_LOCAL_DENSE_6 = np.array(
    [
        [0.0, 0.35, 0.15, 0.0, 0.10, 0.0],
        [0.20, 0.0, 0.0, 0.40, 0.0, 0.12],
        [0.25, 0.10, 0.0, 0.30, 0.18, 0.0],
        [0.0, 0.15, 0.45, 0.0, 0.0, 0.22],
        [0.14, 0.0, 0.28, 0.0, 0.0, 0.36],
        [0.08, 0.30, 0.0, 0.16, 0.24, 0.0],
    ],
    dtype=np.float64,
)

SURF_VERTEX_RM_3 = np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)


def make_connectivity(
    weights: np.ndarray = ASYM_WEIGHTS_3,
    delay_steps: np.ndarray = DELAY_STEPS_3,
    dt: float = 0.1,
    speed: float = 1.0,
    *,
    cortical: bool = True,
    orientations: np.ndarray | None = None,
):
    """Build and configure an ``n``-node synthetic ``Connectivity``."""
    from tvb.datatypes.connectivity import Connectivity

    w = np.asarray(weights, dtype=np.float64).copy()
    d = np.asarray(delay_steps, dtype=np.float64).copy()
    n = int(w.shape[0])
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    centres = np.stack(
        [np.cos(angles), np.sin(angles), np.linspace(0.0, 1.0, n)], axis=1
    )
    kwargs = dict(
        weights=w,
        tract_lengths=d * float(speed) * float(dt),
        speed=np.array([float(speed)], dtype=np.float64),
        centres=centres,
        region_labels=np.array([f"r{i}" for i in range(n)]),
    )
    if cortical:
        kwargs["cortical"] = np.ones(n, dtype=bool)
    if orientations is not None:
        kwargs["orientations"] = np.asarray(orientations, dtype=np.float64).copy()
    conn = Connectivity(**kwargs)
    conn.configure()
    return conn


def make_n_node_connectivity(n_nodes: int, *, delays: bool = True):
    """Build a 2- or 3-node ``Connectivity`` with fixed speed=20.0 mm/ms."""
    from tvb.datatypes.connectivity import Connectivity

    if n_nodes == 2:
        weights = np.array([[0.0, 0.45], [0.35, 0.0]], dtype=np.float64)
        tracts = (
            np.array([[0.0, 2.0], [4.0, 0.0]], dtype=np.float64)
            if delays
            else np.zeros((2, 2), dtype=np.float64)
        )
    elif n_nodes == 3:
        weights = np.array(
            [
                [0.0, 0.40, 0.20],
                [0.50, 0.0, 0.30],
                [0.15, 0.55, 0.0],
            ],
            dtype=np.float64,
        )
        tracts = (
            np.array(
                [
                    [0.0, 2.0, 5.0],
                    [3.0, 0.0, 1.0],
                    [4.0, 2.0, 0.0],
                ],
                dtype=np.float64,
            )
            if delays
            else np.zeros((3, 3), dtype=np.float64)
        )
    else:
        raise ValueError(f"Unsupported n_nodes={n_nodes}")

    conn = Connectivity(
        weights=weights,
        tract_lengths=tracts,
        region_labels=np.array([f"R{i}" for i in range(n_nodes)]),
        centres=np.zeros((n_nodes, 3), dtype=np.float64),
        speed=np.array([20.0], dtype=np.float64),
    )
    conn.configure()
    return conn


def install_euclidean_geodesic_fallback(surf) -> None:
    """Attach a Euclidean geodesic fallback if ``gdist`` is unavailable."""
    try:
        import gdist as _gdist  # noqa: F401
    except ImportError:

        def _euclid_geodesic(sources, max_distance=None, targets=None):
            src_pts = surf.vertices[np.asarray(sources, dtype=np.intp)]
            dists = np.linalg.norm(
                surf.vertices[:, None, :] - src_pts[None, :, :], axis=2
            ).min(axis=1)
            if targets is not None:
                dists = dists[np.asarray(targets, dtype=np.intp)]
            return dists.astype(np.float64)

        surf.geodesic_distance = _euclid_geodesic


def make_manifold_surface_6():
    """Build a valid 6-vertex 2-manifold ``CorticalSurface`` (gdist-safe)."""
    from tvb.datatypes.surfaces import CorticalSurface

    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.1],
            [0.0, 2.0, 0.0],
            [1.0, 2.0, 0.15],
        ],
        dtype=np.float64,
    )
    triangles = np.array(
        [
            [0, 1, 2],
            [1, 3, 2],
            [2, 3, 4],
            [3, 5, 4],
        ],
        dtype=np.int32,
    )
    surf = CorticalSurface(vertices=vertices, triangles=triangles)
    surf.configure()
    install_euclidean_geodesic_fallback(surf)
    return surf


def make_synthetic_cortex(
    conn,
    coupling_strength: float = 0.8,
    vertex_rm: np.ndarray = SURF_VERTEX_RM_3,
    local_matrix: np.ndarray = SURF_LOCAL_DENSE_6,
):
    """Build a 6-vertex synthetic ``Cortex`` on ``conn`` (zero disk I/O)."""
    import scipy.sparse as sp
    from tvb.datatypes.cortex import Cortex
    from tvb.datatypes.local_connectivity import LocalConnectivity
    from tvb.datatypes.region_mapping import RegionMapping

    surf = make_manifold_surface_6()
    rm = RegionMapping(
        array_data=np.asarray(vertex_rm, dtype=np.int32).copy(),
        connectivity=conn,
        surface=surf,
    )
    lc = LocalConnectivity(
        surface=surf,
        matrix=sp.csr_matrix(np.asarray(local_matrix, dtype=np.float64).copy()),
    )
    return Cortex(
        region_mapping_data=rm,
        local_connectivity=lc,
        coupling_strength=np.array([float(coupling_strength)], dtype=np.float64),
    )


def assert_mt_state_equal(st_a, st_b, msg: str = "") -> None:
    """Assert two ``np.random.RandomState.get_state()`` 5-tuples match."""
    assert st_a[0] == st_b[0] == "MT19937", msg
    np.testing.assert_array_equal(st_a[1], st_b[1], err_msg=f"{msg} key mismatch")
    assert int(st_a[2]) == int(st_b[2]), (
        f"{msg} pos mismatch: {st_a[2]} != {st_b[2]}"
    )
    assert int(st_a[3]) == int(st_b[3]), (
        f"{msg} has_gauss mismatch: {st_a[3]} != {st_b[3]}"
    )
    assert float(st_a[4]) == float(st_b[4]), (
        f"{msg} cached_gauss mismatch: {st_a[4]!r} != {st_b[4]!r}"
    )


def mpr_subnetwork(name: str, n_nodes: int, integrator_cls=None, dt: float = DT_DEFAULT):
    """Build and configure a ``MontbrioPazoRoxin`` ``Subnetwork``."""
    from tvb.simulator.mosaic.subnetwork import Subnetwork
    from tvb.simulator.integrators import HeunDeterministic
    from tvb.simulator.models.infinite_theta import MontbrioPazoRoxin

    if integrator_cls is None:
        integrator_cls = HeunDeterministic
    model = MontbrioPazoRoxin()
    model.configure()
    scheme = integrator_cls(dt=dt)
    sn = Subnetwork(name=name, model=model, scheme=scheme, nnodes=n_nodes)
    sn.configure()
    return sn


def make_parity_projection(
    src,
    tgt,
    n_src: int,
    n_tgt: int,
    density: float = 0.5,
    seed: int = 42,
    scale: float = 1.5,
    dt: float = DT_DEFAULT,
):
    """Build a deterministic random sparse ``InterProjection`` between ``src`` and ``tgt``."""
    import scipy.sparse as sp
    from tvb.simulator.mosaic.coupling import Linear
    from tvb.simulator.mosaic.inter_projection import InterProjection

    rng = np.random.RandomState(seed)
    w = np.zeros((n_tgt, n_src), np.float32)  # rows = targets
    for i in range(n_tgt):
        for j in range(n_src):
            if i != j and rng.rand() < density:
                w[i, j] = rng.rand()
    lengths = w * 10.0
    return InterProjection(
        source=src,
        target=tgt,
        source_cvar=np.array([0], dtype=np.int_),
        target_cvar=np.array([0], dtype=np.int_),
        weights=sp.csr_matrix(w),
        lengths=sp.csr_matrix(lengths),
        cfun=Linear(),
        scale=scale,
        cv=1.0,
        dt=dt,
    )


def run_python_network(ns, nstep: int, initial_states=None):
    """Run pure-Python ``NetworkSet.step`` loop returning per-subnet ``(times, obs, c)``."""
    x = ns.zero_states(
        initial_states=[ic.copy() for ic in initial_states]
        if initial_states is not None
        else None
    )
    ns.init_projection_buffers(x)
    dt0 = float(ns.subnets[0].scheme.dt)
    times = np.arange(1, nstep + 1, dtype=np.float64) * dt0
    obs_lists = [[] for _ in ns.subnets]
    c_lists = [[] for _ in ns.subnets]
    for step in range(1, nstep + 1):
        cs = ns.cfun(step, x)
        for i, (sn, xi, ci) in enumerate(zip(ns.subnets, x, cs)):
            internal_c = sn.cfun(step, xi)
            for stim in sn.stimuli:
                internal_c[stim.target_cvar] += stim.get_coupling(step)
            c_lists[i].append((ci + internal_c).copy())
        x = ns.step(step, x)
        for i, (sn, xi) in enumerate(zip(ns.subnets, x)):
            obs_lists[i].append(
                sn.model.observe(np.asarray(xi)).sum(axis=-1)[..., None]
            )
    return [
        (times.copy(), np.stack(obs_lists[i], axis=0), np.stack(c_lists[i], axis=0))
        for i in range(len(ns.subnets))
    ]
