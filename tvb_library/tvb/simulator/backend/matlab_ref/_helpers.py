# -*- coding: utf-8 -*-
#
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package. See content of the
# documentation-folder for more details. See also http://www.thevirtualbrain.org
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
#
# This program is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software Foundation,
# either version 3 of the License, or (at your option) any later version.
# This program is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
# PARTICULAR PURPOSE.  See the GNU General Public License for more details.
# You should have received a copy of the GNU General Public License along with this
# program.  If not, see <http://www.gnu.org/licenses/>.
#
#
#   CITATION:
# When using The Virtual Brain for scientific publications, please cite it as explained here:
# https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications
#
#

"""Pure MATLAB/Octave helper templates emitted selectively into generated scripts."""

from __future__ import annotations

import textwrap
from typing import Dict


_GATHER_DELAY_CODE = """\
function xj = gather_delay(H, D, step, pad)
% Column-wise delayed gather from (pad + n_steps, n_src[, n_modes]) history ring.
    idx = (pad + step - 1 - D) + (0:size(H, 2) - 1) * size(H, 1);
    if ndims(H) == 3
        idx = idx + reshape((0:size(H, 3) - 1) * (size(H, 1) * size(H, 2)), 1, 1, size(H, 3));
    end
    xj = H(idx);
end"""


_GATHER_CROSS_DT_CODE = """\
function xj = gather_cross_dt(H, D, step, K, pad)
% Cross-dt inter-projection gather with linear interpolation over slow source.
    q = floor((step - 1) / K);
    rem_ = mod(step - 1, K);
    ii = pad + q + 1 - D;
    s1 = ii;
    s1(D == 0) = ii(D == 0) - 1;
    T = size(H, 1);
    col_off = (0:size(H, 2) - 1) * T;
    idx0 = (ii - 1) + col_off;
    idx1 = s1 + col_off;
    if ndims(H) == 3
        m_off = reshape((0:size(H, 3) - 1) * (T * size(H, 2)), 1, 1, size(H, 3));
        idx0 = idx0 + m_off;
        idx1 = idx1 + m_off;
    end
    b0 = H(idx0);
    b1 = H(idx1);
    alpha = repmat(rem_ / K, size(D));
    alpha(D == 0) = 0.0;
    xj = b0 + alpha .* (b1 - b0);
end"""


_GATHER_SUBSTEP_CODE = """\
function xj = gather_substep(H, L, cv, dt, step, pad, mode, stage2, xi, sv_idx, is_mm)
% Sub-step delay interpolation ('linear' or 'cubic_hermite', Catmull-Rom).
    if nargin < 8, stage2 = false; end
    if nargin < 9, xi = []; end
    if nargin < 10, sv_idx = 1; end
    if nargin < 11, is_mm = false; end
    tau = L / (cv * dt);
    k0 = floor(tau);
    a = tau - k0;
    T = size(H, 1);
    col_off = (0:size(H, 2) - 1) * T;
    m_off = 0;
    if ndims(H) == 3
        m_off = reshape((0:size(H, 3) - 1) * (T * size(H, 2)), 1, 1, size(H, 3));
    end
    function hv = tap(d)
        dc = max(d, 0);
        if stage2 && ~isempty(xi)
            hv = H((pad + step - dc) + col_off + m_off);
            if is_mm
                x_sl = xi(:, :, sv_idx);
                xv = repmat(reshape(x_sl, 1, size(x_sl, 1), size(x_sl, 2)), [size(L, 1), 1, 1]);
                mask = repmat(dc == 0, [1, 1, size(x_sl, 2)]);
            else
                x_sl = xi(:, sv_idx);
                xv = repmat(x_sl.', size(L, 1), 1);
                mask = (dc == 0);
            end
            hv(mask) = xv(mask);
        else
            hv = H((pad + step - 1 - dc) + col_off + m_off);
        end
    end
    if strcmp(mode, 'linear')
        xj = (1.0 - a) .* tap(k0) + a .* tap(k0 + 1);
        return;
    end
    ym1 = tap(k0 - 1); y0 = tap(k0); y1 = tap(k0 + 1); y2 = tap(k0 + 2);
    a2 = a .* a; a3 = a2 .* a;
    xj = (-0.5 * a + a2 - 0.5 * a3) .* ym1 + (1.0 - 2.5 * a2 + 1.5 * a3) .* y0 ...
       + (0.5 * a + 2.0 * a2 - 1.5 * a3) .* y1 + (-0.5 * a2 + 0.5 * a3) .* y2;
end"""


_GATHER_PER_STAGE_CODE = """\
function xj = gather_per_stage(H, D, step, xi, sv_idx, is_mm, stage2, pad)
% Delayed gather supporting per-stage Stage-2 zero-delay substitution.
    if stage2
        xj = gather_delay(H, D, step + 1, pad);
        if is_mm
            x_sl = xi(:, :, sv_idx);
            xv = repmat(reshape(x_sl, 1, size(x_sl, 1), size(x_sl, 2)), [size(D, 1), 1, 1]);
            mask = repmat(D == 0, [1, 1, size(x_sl, 2)]);
        else
            x_sl = xi(:, sv_idx);
            xv = repmat(x_sl.', size(D, 1), 1);
            mask = (D == 0);
        end
        xj(mask) = xv(mask);
    else
        xj = gather_delay(H, D, step, pad);
    end
end"""


_POOL_CODE = """\
function y = pool_to_rois(x, rm, n_rois)
% Average vertex/node values per 1-based ROI index matching surface_state_to_rois.
    sz = size(x);
    x2 = reshape(x, sz(1), []);
    y2 = zeros(n_rois, size(x2, 2));
    cnt = accumarray(rm(:), 1, [n_rois, 1]);
    for col = 1:size(x2, 2)
        y2(:, col) = accumarray(rm(:), x2(:, col), [n_rois, 1]);
    end
    sel = cnt > 0;
    y2(sel, :) = y2(sel, :) ./ cnt(sel);
    y = reshape(y2, [n_rois, sz(2:end)]);
end"""


_TVB_WHERE_CODE = """\
function y = tvb_where(cond, a, b)
% Element-wise ternary selection matching numpy.where (with broadcasting).
    if isscalar(cond)
        if cond, y = a; else, y = b; end
        return;
    end
    m = logical(cond);
    z = zeros(size(m));
    if ~isscalar(a), z = z + zeros(size(a)); end
    if ~isscalar(b), z = z + zeros(size(b)); end
    m = logical(m) & true(size(z));
    y = zeros(size(z));
    if isscalar(a), y(m) = a; else, a_b = a + zeros(size(z)); y(m) = a_b(m); end
    if isscalar(b), y(~m) = b; else, b_b = b + zeros(size(z)); y(~m) = b_b(~m); end
end"""


_MT_PRNG_CODE = """\
function st = mt_init(seed)
% NumPy MT19937 PRNG state initialization.
    mt = zeros(624, 1, 'uint32');
    mt(1) = uint32(mod(seed, 4294967296));
    MASK = uint64(4294967295);
    for idx = 2:624
        prev = uint64(mt(idx - 1));
        x = bitxor(prev, bitshift(prev, -30));
        mt(idx) = uint32(bitand(uint64(1812433253) .* x + uint64(idx - 1), MASK));
    end
    st = struct('mt', mt, 'pos', 625, 'has_gauss', false, 'gauss', 0.0);
end

function [st, y] = mt_u32(st)
    if st.pos > 624
        mt = st.mt;
        for idx = 1:624
            j_idx = mod(idx, 624) + 1;
            k_idx = mod(idx + 396, 624) + 1;
            y0 = bitor(bitand(mt(idx), uint32(2147483648)), bitand(mt(j_idx), uint32(2147483647)));
            v = bitxor(mt(k_idx), bitshift(y0, -1));
            if bitand(y0, uint32(1)) ~= 0
                v = bitxor(v, uint32(2567483615));
            end
            mt(idx) = v;
        end
        st.mt = mt; st.pos = 1;
    end
    y = st.mt(st.pos); st.pos = st.pos + 1;
    y = bitxor(y, bitshift(y, -11));
    y = bitxor(y, bitand(bitshift(y, 7), uint32(2636928640)));
    y = bitxor(y, bitand(bitshift(y, 15), uint32(4022730752)));
    y = bitxor(y, bitshift(y, -18));
end

function [st, Z] = mt_randn(st, n_rows, n_cols, n_d3)
% Standard normal draws shaped (n_rows, n_cols[, n_d3]) matching NumPy C-order layout.
    if nargin < 4, n_d3 = 1; end
    n = n_rows * n_cols * n_d3;
    g = zeros(1, n);
    for idx = 1:n
        if st.has_gauss
            g(idx) = st.gauss; st.has_gauss = false;
        else
            while true
                [st, a] = mt_u32(st); [st, b] = mt_u32(st);
                u1 = (double(bitshift(a, -5)) * 67108864.0 + double(bitshift(b, -6))) / 9007199254740992.0;
                [st, c] = mt_u32(st); [st, d] = mt_u32(st);
                u2 = (double(bitshift(c, -5)) * 67108864.0 + double(bitshift(d, -6))) / 9007199254740992.0;
                x1 = 2.0 * u1 - 1.0; x2 = 2.0 * u2 - 1.0; r2 = x1 * x1 + x2 * x2;
                if r2 < 1.0 && r2 ~= 0.0, break; end
            end
            f = sqrt(-2.0 * log(r2) / r2);
            st.gauss = f * x1; st.has_gauss = true;
            g(idx) = f * x2;
        end
    end
    if nargin < 4
        Z = reshape(g, n_rows, n_cols);
    else
        Z = permute(reshape(g, n_d3, n_rows, n_cols), [2, 1, 3]);
    end
end"""


_PHILOX_CODE = """\
function Z = philox_normal(seed, subnet, step, n_rows, n_cols, n_d3)
% Counter-based Philox4x32-10 + Box-Muller matching tvb_rng.hpp.
    if nargin < 6, n_d3 = 1; end
    n = n_rows * n_cols * n_d3;
    nq = ceil(n / 4);
    MASK = uint64(4294967295);
    seed_u = uint64(seed); step_u = uint64(step);
    k0 = uint32(bitand(seed_u, MASK));
    k1 = uint32(bitshift(seed_u, -32));
    c0 = repmat(uint32(bitand(step_u, MASK)), nq, 1);
    c1 = repmat(uint32(bitshift(step_u, -32)), nq, 1);
    c2 = uint32((0:nq - 1).');
    c3 = repmat(uint32(subnet), nq, 1);
    M0 = uint64(3528531795); M1 = uint64(3449720151);
    for r = 1:10
        p0 = M0 .* uint64(c0); p1 = M1 .* uint64(c2);
        nc0 = bitxor(bitxor(uint32(bitshift(p1, -32)), c1), k0);
        nc1 = uint32(bitand(p1, MASK));
        nc2 = bitxor(bitxor(uint32(bitshift(p0, -32)), c3), k1);
        nc3 = uint32(bitand(p0, MASK));
        c0 = nc0; c1 = nc1; c2 = nc2; c3 = nc3;
        if r < 10
            k0 = uint32(mod(double(k0) + 2654435769, 4294967296));
            k1 = uint32(mod(double(k1) + 3144134277, 4294967296));
        end
    end
    u = (double([c0, c1, c2, c3]) + 1.0) / 4294967296.0;
    r0 = sqrt(-2.0 * log(u(:, 1))); t0 = 2.0 * pi * u(:, 2);
    r1 = sqrt(-2.0 * log(u(:, 3))); t1 = 2.0 * pi * u(:, 4);
    g = reshape(double(single([r0 .* cos(t0), r0 .* sin(t0), r1 .* cos(t1), r1 .* sin(t1)].')), 1, []);
    if nargin < 6
        Z = reshape(g(1:n), n_rows, n_cols);
    else
        Z = permute(reshape(g(1:n), n_d3, n_rows, n_cols), [2, 1, 3]);
    end
end"""


_NN_ACTIVATIONS_MATLAB: Dict[str, str] = {
    "tanh": "y_act = tanh(z);",
    "silu": "e_act = exp(-abs(z)); y_act = z .* tvb_where(z >= 0, 1.0, e_act) ./ (1.0 + e_act);",
    "leaky_relu": "y_act = tvb_where(z > 0, z, {slope} * z);",
    "softplus": "y_act = tvb_where(z > 30, z, tvb_where(z < -30, exp(z), log1p(exp(min(max(z, -30), 30)))));",
    "elu": "y_act = tvb_where(z > 0, z, expm1(min(z, 0.0)));",
    "relu": "y_act = max(z, 0.0);",
}


def bw_step_template(fn_name: str, bp: Dict[str, float]) -> str:
    """Return local MATLAB/Octave 10 ms Balloon-Windkessel RK4 step function."""
    return textwrap.dedent(f"""\
        function [st, bold_acc] = {fn_name}(st, u)
        % Two 5 ms RK4 substeps of Balloon-Windkessel + Stephan et al. 2007 Eq. 12.
            tau_s = {bp['signal_decay_s']!r}; tau_f = {bp['flow_feedback_s2']!r}; tau_0 = {bp['transit_time_s']!r}; alpha = {bp['grubb_exponent']!r}; E0 = {bp['resting_extraction']!r};
            eps_bw = {bp['intravascular_ratio']!r}; nu0 = {bp['frequency_offset_hz']!r}; r0 = {bp['relaxation_rate_per_s']!r}; TE = {bp['echo_time_s']!r}; V0 = {bp['resting_blood_volume']!r};
            k1 = 4.3 * nu0 * E0 * TE; k2 = eps_bw * r0 * E0 * TE; k3 = 1.0 - eps_bw;
            function dy = rhs(y)
                s_ = y(:, 1); f_ = y(:, 2); v_ = y(:, 3); q_ = y(:, 4);
                fout = v_.^(1.0 / alpha);
                Ef = -expm1(log(1.0 - E0) ./ f_);
                dy = [u - s_ / tau_s - (f_ - 1.0) / tau_f, s_, (f_ - fout) / tau_0, (f_ .* Ef / E0 - fout .* q_ ./ v_) / tau_0];
            end
            bold_acc = zeros(size(u));
            h = 0.005;
            for rk_i = 1:2
                d1 = rhs(st); d2 = rhs(st + 0.5 * h * d1); d3 = rhs(st + 0.5 * h * d2); d4 = rhs(st + h * d3);
                st = st + (h / 6.0) * (d1 + 2.0 * d2 + 2.0 * d3 + d4);
                bold_acc = bold_acc + V0 * (k1 * (1.0 - st(:, 4)) + k2 * (1.0 - st(:, 4) ./ st(:, 3)) + k3 * (1.0 - st(:, 3)));
            end
        end""")
