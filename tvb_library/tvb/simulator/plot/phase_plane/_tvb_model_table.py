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
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software Foundation,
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

"""Static compiled-model metadata table for pure-Python from_tvb_model fallback.

Derived from ``cpp/models/catalog/stock_models.json`` when present on disk
(source checkout / sdist), with an identical compact embedded JSON fallback for
wheel installs where ``/cpp`` is excluded by ``pyproject.toml``, so environments
without the compiled C++ extension (e.g. Python < 3.11 or WASM-only installs)
pack parameters, coupling channels, and state variables identically to
``tvb_dyn_core.wasm`` for all 30 stock TVB models.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_FALLBACK_CATALOG_JSON = """[
{"id":12,"name":"CerebellarMF","n_svar":5,"n_parm":84,"n_modes":1,"n_cvar":2,"n_lc_channels":0,"derived_size":0,"is_handwritten":true,"svar_names":["GrC","GoC","MLI","PC","noise"],"parm_names":["g_L_grc","g_L_goc","g_L_mli","g_L_pc","E_L_grc","E_L_goc","E_L_mli","E_L_pc","C_m_grc","C_m_goc","C_m_mli","C_m_pc","E_e","E_i","Q_mf_grc","Q_mf_goc","Q_grc_goc","Q_grc_mli","Q_grc_pc","Q_goc_grc","Q_goc_goc","Q_mli_mli","Q_mli_pc","tau_mf_grc","tau_mf_goc","tau_grc_goc","tau_grc_mli","tau_grc_pc","tau_goc_grc","tau_goc_goc","tau_mli_mli","tau_mli_pc","K_mossy_grc","K_mossy_goc","K_grc_goc","K_grc_mli","K_grc_pc","K_goc_goc","K_mli_mli","K_mli_pc","N_grc","N_goc","N_mli","N_pc","N_mossy","alpha_grc","alpha_goc","alpha_mli","alpha_pc","T","tau_OU","weight_noise","external_input_ex_ex","external_input_ex_in","external_input_in_ex","frac_mossy","frac_parallel","mf_to_grc","mf_to_goc","pf_to_goc","pf_to_mli","pf_to_pc","P_grc:0","P_grc:1","P_grc:2","P_grc:3","P_grc:4","P_goc:0","P_goc:1","P_goc:2","P_goc:3","P_goc:4","P_mli:0","P_mli:1","P_mli:2","P_mli:3","P_mli:4","P_pc:0","P_pc:1","P_pc:2","P_pc:3","P_pc:4","use_legacy_goc_e_e","add_noise_mli_pc"]},
{"id":100,"name":"CoombesByrne","n_svar":4,"n_parm":5,"n_modes":1,"n_cvar":4,"n_lc_channels":0,"derived_size":0,"is_handwritten":false,"svar_names":["r","V","g","q"],"parm_names":["Delta","alpha","v_syn","k","eta"]},
{"id":101,"name":"CoombesByrne2D","n_svar":2,"n_parm":4,"n_modes":1,"n_cvar":2,"n_lc_channels":0,"derived_size":0,"is_handwritten":false,"svar_names":["r","V"],"parm_names":["Delta","k","v_syn","eta"]},
{"id":102,"name":"DecoBalancedExcInh","n_svar":2,"n_parm":20,"n_modes":1,"n_cvar":1,"n_lc_channels":1,"derived_size":0,"is_handwritten":false,"svar_names":["S_e","S_i"],"parm_names":["a_e","b_e","d_e","gamma_e","tau_e","w_p","W_e","J_N","a_i","b_i","d_i","gamma_i","tau_i","J_i","W_i","I_o","I_ext","G","lamda","M_i"]},
{"id":103,"name":"DumontGutkin","n_svar":8,"n_parm":14,"n_modes":1,"n_cvar":4,"n_lc_channels":0,"derived_size":0,"is_handwritten":false,"svar_names":["r_e","V_e","s_ee","s_ei","r_i","V_i","s_ie","s_ii"],"parm_names":["I_e","Delta_e","eta_e","tau_e","I_i","Delta_i","eta_i","tau_i","tau_s","J_ee","J_ei","J_ie","J_ii","Gamma"]},
{"id":104,"name":"Epileptor","n_svar":6,"n_parm":17,"n_modes":1,"n_cvar":2,"n_lc_channels":1,"derived_size":0,"is_handwritten":false,"svar_names":["x1","y1","z","x2","y2","g"],"parm_names":["a","b","c","d","r","x0","Iext","slope","Iext2","tau","aa","bb","Kvf","Kf","Ks","tt","modification"]},
{"id":105,"name":"Epileptor2D","n_svar":2,"n_parm":12,"n_modes":1,"n_cvar":1,"n_lc_channels":1,"derived_size":0,"is_handwritten":false,"svar_names":["x1","z"],"parm_names":["a","b","c","d","r","x0","Iext","slope","Kvf","Ks","tt","modification"]},
{"id":106,"name":"EpileptorCodim3","n_svar":3,"n_parm":13,"n_modes":1,"n_cvar":1,"n_lc_channels":0,"derived_size":0,"is_handwritten":false,"svar_names":["x","y","z"],"parm_names":["b","R","c","dstar","Ks","N","modification","E0","E1","E2","F0","F1","F2"]},
{"id":107,"name":"EpileptorCodim3SlowMod","n_svar":5,"n_parm":21,"n_modes":1,"n_cvar":1,"n_lc_channels":0,"derived_size":0,"is_handwritten":false,"svar_names":["x","y","z","uA","uB"],"parm_names":["b","R","c","cA","cB","dstar","Ks","N","modification","G0","G1","G2","H0","H1","H2","L0","L1","L2","M0","M1","M2"]},
{"id":108,"name":"EpileptorRestingState","n_svar":8,"n_parm":28,"n_modes":1,"n_cvar":3,"n_lc_channels":2,"derived_size":0,"is_handwritten":false,"svar_names":["x1","y1","z","x2","y2","g","x_rs","y_rs"],"parm_names":["x0","Iext","Iext2","a","b","slope","tt","Kvf","c","d","r","Ks","Kf","aa","bb","tau","tau_rs","I_rs","a_rs","b_rs","d_rs","e_rs","f_rs","alpha_rs","beta_rs","gamma_rs","K_rs","modification"]},
{"id":109,"name":"GastSchmidtKnosche_SD","n_svar":4,"n_parm":9,"n_modes":1,"n_cvar":4,"n_lc_channels":0,"derived_size":0,"is_handwritten":false,"svar_names":["r","V","A","B"],"parm_names":["tau","tau_A","alpha","I","Delta","J","eta","cr","cv"]},
{"id":110,"name":"GastSchmidtKnosche_SF","n_svar":4,"n_parm":9,"n_modes":1,"n_cvar":4,"n_lc_channels":0,"derived_size":0,"is_handwritten":false,"svar_names":["r","V","A","B"],"parm_names":["tau","tau_A","alpha","I","Delta","J","eta","cr","cv"]},
{"id":111,"name":"GastSollaKennedy","n_svar":8,"n_parm":28,"n_modes":1,"n_cvar":2,"n_lc_channels":0,"derived_size":0,"is_handwritten":false,"svar_names":["r","v","u","s","r_i","v_i","u_i","s_i"],"parm_names":["C","k","v_r","v_theta","b","tau_u","tau_s","kappa","Delta","I","C_i","k_i","v_r_i","v_theta_i","b_i","tau_u_i","tau_s_i","kappa_i","Delta_i","I_i","J_rr","J_rf","J_fr","J_ff","E_AMPA","E_GABA","cr","cv"]},
{"id":112,"name":"Generic2dOscillator","n_svar":2,"n_parm":12,"n_modes":1,"n_cvar":1,"n_lc_channels":1,"derived_size":0,"is_handwritten":false,"svar_names":["V","W"],"parm_names":["tau","I","a","b","c","d","e","f","g","alpha","beta","gamma"]},
{"id":113,"name":"Hopfield","n_svar":2,"n_parm":3,"n_modes":1,"n_cvar":2,"n_lc_channels":0,"derived_size":0,"is_handwritten":false,"svar_names":["x","theta"],"parm_names":["taux","tauT","dynamic"]},
{"id":114,"name":"JansenRit","n_svar":6,"n_parm":13,"n_modes":1,"n_cvar":2,"n_lc_channels":1,"derived_size":0,"is_handwritten":false,"svar_names":["y0","y1","y2","y3","y4","y5"],"parm_names":["A","B","a","b","v0","nu_max","r","J","a_1","a_2","a_3","a_4","mu"]},
{"id":115,"name":"KIonEx","n_svar":5,"n_parm":14,"n_modes":1,"n_cvar":1,"n_lc_channels":1,"derived_size":0,"is_handwritten":false,"svar_names":["x","V","n","DKi","Kg"],"parm_names":["E","K_bath","J","eta","Delta","c_minus","R_minus","c_plus","R_plus","Vstar","Cm","tau_n","gamma","epsilon"]},
{"id":116,"name":"Kuramoto","n_svar":1,"n_parm":1,"n_modes":1,"n_cvar":1,"n_lc_channels":1,"derived_size":0,"is_handwritten":false,"svar_names":["theta"],"parm_names":["omega"]},
{"id":117,"name":"LarterBreakspear","n_svar":3,"n_parm":32,"n_modes":1,"n_cvar":1,"n_lc_channels":1,"derived_size":0,"is_handwritten":false,"svar_names":["V","W","Z"],"parm_names":["gCa","gK","gL","phi","gNa","TK","TCa","TNa","VCa","VK","VL","VNa","d_K","d_Na","d_Ca","tau_K","aei","aie","b","C","ane","ani","aee","Iext","rNMDA","VT","d_V","ZT","d_Z","QV_max","QZ_max","t_scale"]},
{"id":118,"name":"Linear","n_svar":1,"n_parm":1,"n_modes":1,"n_cvar":1,"n_lc_channels":1,"derived_size":0,"is_handwritten":false,"svar_names":["x"],"parm_names":["gamma"]},
{"id":119,"name":"MontbrioPazoRoxin","n_svar":2,"n_parm":7,"n_modes":1,"n_cvar":2,"n_lc_channels":0,"derived_size":0,"is_handwritten":false,"svar_names":["r","V"],"parm_names":["tau","Delta","eta","J","I","cr","cv"]},
{"id":120,"name":"ReducedSetFitzHughNagumo","n_svar":4,"n_parm":8,"n_modes":3,"n_cvar":2,"n_lc_channels":1,"derived_size":45,"is_handwritten":false,"svar_names":["xi","eta","alpha","beta"],"parm_names":["tau","a","b","K11","K12","K21","sigma","mu"]},
{"id":121,"name":"ReducedSetHindmarshRose","n_svar":6,"n_parm":12,"n_modes":3,"n_cvar":2,"n_lc_channels":1,"derived_size":63,"is_handwritten":false,"svar_names":["xi","eta","tau","alpha","beta","gamma"],"parm_names":["r","a","b","c","d","s","xo","K11","K12","K21","sigma","mu"]},
{"id":122,"name":"ReducedWongWang","n_svar":1,"n_parm":8,"n_modes":1,"n_cvar":1,"n_lc_channels":1,"derived_size":0,"is_handwritten":false,"svar_names":["S"],"parm_names":["a","b","d","gamma","tau_s","w","J_N","I_o"]},
{"id":123,"name":"ReducedWongWangExcInh","n_svar":2,"n_parm":19,"n_modes":1,"n_cvar":1,"n_lc_channels":1,"derived_size":0,"is_handwritten":false,"svar_names":["S_e","S_i"],"parm_names":["a_e","b_e","d_e","gamma_e","tau_e","w_p","W_e","J_N","a_i","b_i","d_i","gamma_i","tau_i","J_i","W_i","I_o","I_ext","G","lamda"]},
{"id":124,"name":"SupHopf","n_svar":2,"n_parm":2,"n_modes":1,"n_cvar":2,"n_lc_channels":1,"derived_size":0,"is_handwritten":false,"svar_names":["x","y"],"parm_names":["a","omega"]},
{"id":125,"name":"WilsonCowan","n_svar":2,"n_parm":23,"n_modes":1,"n_cvar":2,"n_lc_channels":2,"derived_size":0,"is_handwritten":false,"svar_names":["E","I"],"parm_names":["c_ee","c_ei","c_ie","c_ii","tau_e","tau_i","a_e","b_e","c_e","theta_e","a_i","b_i","c_i","theta_i","r_e","r_i","k_e","k_i","P","Q","alpha_e","alpha_i","shift_sigmoid"]},
{"id":10,"name":"ZerlautAdaptationFirstOrder","n_svar":5,"n_parm":49,"n_modes":1,"n_cvar":1,"n_lc_channels":2,"derived_size":0,"is_handwritten":true,"svar_names":["E","I","W_e","W_i","ou_drift"],"parm_names":["g_L","E_L_e","E_L_i","C_m","b_e","a_e","b_i","a_i","tau_w_e","tau_w_i","E_e","E_i","Q_e","Q_i","tau_e","tau_i","N_tot","p_connect_e","p_connect_i","g","K_ext_e","K_ext_i","T","external_input_ex_ex","external_input_ex_in","external_input_in_ex","external_input_in_in","tau_OU","weight_noise","P_e:0","P_e:1","P_e:2","P_e:3","P_e:4","P_e:5","P_e:6","P_e:7","P_e:8","P_e:9","P_i:0","P_i:1","P_i:2","P_i:3","P_i:4","P_i:5","P_i:6","P_i:7","P_i:8","P_i:9"]},
{"id":11,"name":"ZerlautAdaptationSecondOrder","n_svar":8,"n_parm":50,"n_modes":1,"n_cvar":1,"n_lc_channels":2,"derived_size":0,"is_handwritten":true,"svar_names":["E","I","C_ee","C_ei","C_ii","W_e","W_i","ou_drift"],"parm_names":["g_L","E_L_e","E_L_i","C_m","b_e","a_e","b_i","a_i","tau_w_e","tau_w_i","E_e","E_i","Q_e","Q_i","tau_e","tau_i","N_tot","p_connect_e","p_connect_i","g","K_ext_e","K_ext_i","T","external_input_ex_ex","external_input_ex_in","external_input_in_ex","external_input_in_in","tau_OU","weight_noise","S_i","P_e:0","P_e:1","P_e:2","P_e:3","P_e:4","P_e:5","P_e:6","P_e:7","P_e:8","P_e:9","P_i:0","P_i:1","P_i:2","P_i:3","P_i:4","P_i:5","P_i:6","P_i:7","P_i:8","P_i:9"]},
{"id":126,"name":"ZetterbergJansen","n_svar":12,"n_parm":18,"n_modes":1,"n_cvar":1,"n_lc_channels":1,"derived_size":0,"is_handwritten":false,"svar_names":["v1","y1","v2","y2","v3","y3","v4","y4","v5","y5","v6","v7"],"parm_names":["He","Hi","ke","ki","e0","rho_1","rho_2","gamma_1","gamma_2","gamma_3","gamma_4","gamma_5","gamma_1T","gamma_2T","gamma_3T","P","U","Q"]}
]"""


def _find_catalog_path() -> Path | None:
    """Locate ``cpp/models/catalog/stock_models.json`` when present on disk."""
    parents = Path(__file__).resolve().parents
    if len(parents) <= 4:
        return None
    candidate = parents[4] / "cpp" / "models" / "catalog" / "stock_models.json"
    return candidate if candidate.is_file() else None


def _entry_from_row(row: dict[str, Any]) -> dict[str, Any]:
    """Normalize one catalog or fallback row into a ``TVB_MODEL_TABLE`` entry."""
    return {
        "id": int(row["id"]),
        "name": str(row["name"]),
        "n_svar": int(row["n_svar"]),
        "n_parm": int(row["n_parm"]),
        "n_modes": int(row["n_modes"]),
        "n_cvar": int(row["n_cvar"]),
        "n_lc_channels": int(row["n_lc_channels"]),
        "derived_size": int(row["derived_size"]),
        "is_handwritten": bool(row["is_handwritten"]),
        "svar_names": [str(s) for s in row["svar_names"]],
        "parm_names": [str(p) for p in row["parm_names"]],
    }


def _build_tvb_model_table(catalog_path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Build ``TVB_MODEL_TABLE`` from *catalog_path* or the embedded JSON fallback."""
    resolved = _find_catalog_path() if catalog_path is None else catalog_path
    if resolved is not None and resolved.is_file():
        rows = json.loads(resolved.read_text(encoding="utf-8"))["models"]
    else:
        rows = json.loads(_FALLBACK_CATALOG_JSON)
    table = {str(r["name"]): _entry_from_row(r) for r in rows}
    return {name: table[name] for name in sorted(table)}


TVB_MODEL_TABLE: dict[str, dict[str, Any]] = _build_tvb_model_table()

__all__ = ["TVB_MODEL_TABLE"]
