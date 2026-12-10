/**
 * TheVirtualBrain-Framework Package. This package holds all Data Management, and
 * Web-UI helpful to run brain-simulations. To use it, you also need to download
 * TheVirtualBrain-Scientific Package (for simulators). See content of the
 * documentation-folder for more details. See also http://www.thevirtualbrain.org
 *
 * (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
 *
 * This program is free software: you can redistribute it and/or modify it under the
 * terms of the GNU General Public License as published by the Free Software Foundation,
 * either version 3 of the License, or (at your option) any later version.
 * This program is distributed in the hope that it will be useful, but WITHOUT ANY
 * WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
 * PARTICULAR PURPOSE.  See the GNU General Public License for more details.
 * You should have received a copy of the GNU General Public License along with this
 * program.  If not, see <http://www.gnu.org/licenses/>.
 **/

/* global doAjaxCall, displayMessage, TVB_SBI_VIZ */

(function (global) {
    "use strict";

    let activePollTimer = null;

    const VIZ_ENDPOINTS = {
        loss: "/burst/inference/render_loss",
        calibration: "/burst/inference/render_calibration",
        pairplot: "/burst/inference/render_pairplot",
        subspace: "/burst/inference/render_subspace"
    };

    function _escapeHtml(text) {
        const div = document.createElement("div");
        div.textContent = text == null ? "" : String(text);
        return div.innerHTML;
    }

    function _parseJsonResponse(resp) {
        return typeof resp === "string" ? JSON.parse(resp) : resp;
    }

    function _collectStepFormData() {
        const form = document.getElementById("sbi-step-form");
        if (!form) {
            return {};
        }
        const payload = {};
        Array.prototype.forEach.call(form.elements, function (field) {
            if (!field.name) {
                return;
            }
            if (field.type === "checkbox") {
                payload[field.name] = field.checked ? "true" : "false";
            } else {
                payload[field.name] = field.value;
            }
        });
        return payload;
    }

    function _syncEstimatorControls(root) {
        const scope = root || document;
        const estSelect = scope.querySelector ? scope.querySelector("#sbi_s2_est") : document.getElementById("sbi_s2_est");
        const attnSelect = scope.querySelector ? scope.querySelector("#sbi_s2_attn") : document.getElementById("sbi_s2_attn");
        if (!estSelect || !attnSelect) {
            return;
        }
        const isAttn = estSelect.value === "AttnMAF";
        attnSelect.disabled = !isAttn;
        attnSelect.title = isAttn
            ? "Select attention mechanism for AttnMAF"
            : "Only applies when CDE Estimator is AttnMAF";
        if (!estSelect.dataset.sbiAttnBound) {
            estSelect.dataset.sbiAttnBound = "1";
            estSelect.addEventListener("change", function () {
                _syncEstimatorControls(document);
            });
        }
    }

    function _injectHtml(containerId, htmlText) {
        const host = document.getElementById(containerId);
        if (!host) {
            return;
        }
        const frag = document.createRange().createContextualFragment(htmlText);
        host.textContent = "";
        host.appendChild(frag);
        if (containerId === "sbi-viz-host" && global.TVB_SBI_VIZ) {
            global.TVB_SBI_VIZ.mountAll(host);
        }
        if (containerId === "inference-wizard-container") {
            _syncEstimatorControls(host);
        }
    }

    function _setStatusBar(text, isError) {
        const bar = document.getElementById("sbi-op-status-bar");
        if (!bar) {
            return;
        }
        if (!text) {
            bar.style.display = "none";
            bar.textContent = "";
            return;
        }
        bar.className = isError ? "sbi-inline-alert" : "sbi-inline-info";
        bar.textContent = text;
        bar.style.display = "block";
    }

    function _setActiveTabClass(tabName) {
        const list = document.getElementById("inference-viz-tabs");
        if (!list) {
            return;
        }
        list.querySelectorAll("li[data-viz-tab]").forEach(function (li) {
            if (li.getAttribute("data-viz-tab") === tabName) {
                li.classList.add("active");
            } else {
                li.classList.remove("active");
            }
        });
    }

    function refreshHistory(onDone) {
        doAjaxCall({
            type: "GET",
            url: "/burst/inference/get_history_fragment",
            cache: false,
            success: function (html) {
                _injectHtml("section-view-history", html);
                if (typeof onDone === "function") {
                    onDone();
                }
            },
            error: function () {
                displayMessage("Failed to refresh inference history.", "errorMessage");
                if (typeof onDone === "function") {
                    onDone();
                }
            }
        });
    }

    function switchVizTab(tabName, queryParams, onDone) {
        const endpoint = VIZ_ENDPOINTS[tabName] || VIZ_ENDPOINTS.loss;
        _setActiveTabClass(tabName);
        doAjaxCall({
            type: "GET",
            url: endpoint,
            data: queryParams || {},
            cache: false,
            success: function (html) {
                _injectHtml("sbi-viz-host", html);
                if (typeof onDone === "function") {
                    onDone();
                }
            },
            error: function () {
                displayMessage("Failed to render visualizer tab: " + _escapeHtml(tabName), "errorMessage");
                if (typeof onDone === "function") {
                    onDone();
                }
            }
        });
    }

    function selectStep(stepIndex, saveCurrent, onDone) {
        const form = document.getElementById("sbi-step-form");
        const data = saveCurrent && form ? _collectStepFormData() : {};
        if (saveCurrent && form && form.dataset.stepIndex) {
            data.save_step = form.dataset.stepIndex;
        }
        data.step_index = stepIndex;
        doAjaxCall({
            type: "POST",
            url: "/burst/inference/select_step",
            data: data,
            success: function (html) {
                _injectHtml("inference-wizard-container", html);
                if (typeof onDone === "function") {
                    onDone();
                }
            },
            error: function () {
                displayMessage("Could not load inference step " + _escapeHtml(stepIndex), "errorMessage");
                if (typeof onDone === "function") {
                    onDone();
                }
            }
        });
    }

    function resetConfiguration() {
        doAjaxCall({
            type: "POST",
            url: "/burst/inference/reset_configuration",
            success: function (html) {
                _injectHtml("inference-wizard-container", html);
                refreshHistory(function () {
                    switchVizTab("loss");
                });
                displayMessage("Inference configuration reset.");
            },
            error: function () {
                displayMessage("Could not reset inference configuration.", "errorMessage");
            }
        });
    }

    function _handleCompletedOperation(res) {
        const created = res.created || {};
        function afterStepOrDirect() {
            if (created.results && created.results.length > 0) {
                switchVizTab("pairplot", {result_gid: created.results[0].gid});
            } else if (created.calibrations && created.calibrations.length > 0) {
                switchVizTab("calibration", {report_gid: created.calibrations[0].gid});
            } else if (created.posteriors && created.posteriors.length > 0) {
                switchVizTab("loss", {posterior_gid: created.posteriors[0].gid});
            }
        }
        refreshHistory(function () {
            const form = document.getElementById("sbi-step-form");
            if (form && form.dataset.stepIndex) {
                selectStep(Number(form.dataset.stepIndex), false, afterStepOrDirect);
            } else {
                afterStepOrDirect();
            }
        });
    }

    function pollOperation(operationId) {
        if (activePollTimer !== null) {
            global.clearTimeout(activePollTimer);
            activePollTimer = null;
        }
        if (!operationId) {
            return;
        }
        doAjaxCall({
            type: "GET",
            url: "/burst/inference/get_operation_status/" + encodeURIComponent(String(operationId)),
            cache: false,
            success: function (raw) {
                const res = _parseJsonResponse(raw);
                if (res.status === "finished") {
                    _setStatusBar("Operation #" + operationId + " finished.", false);
                    displayMessage("SBI operation #" + _escapeHtml(operationId) + " completed.");
                    _handleCompletedOperation(res);
                } else if (res.status === "error") {
                    const msg = res.additional_info || res.error || "Operation failed.";
                    _setStatusBar("Operation #" + operationId + " error: " + msg, true);
                    displayMessage(_escapeHtml(msg), "errorMessage");
                    refreshHistory();
                } else {
                    _setStatusBar("Operation #" + operationId + " running (" + (res.operation_status || "started") + ")...", false);
                    activePollTimer = global.setTimeout(function () {
                        pollOperation(operationId);
                    }, 1200);
                }
            },
            error: function () {
                _setStatusBar("Failed to query SBI operation #" + operationId + " status.", true);
                displayMessage("Failed to query SBI operation status.", "errorMessage");
            }
        });
    }

    function checkLastOperation(operationId) {
        if (operationId) {
            doAjaxCall({
                type: "GET",
                url: "/burst/inference/get_operation_status/" + encodeURIComponent(String(operationId)),
                cache: false,
                success: function (raw) {
                    const res = _parseJsonResponse(raw);
                    if (res && !res.has_finished && res.status === "running") {
                        pollOperation(operationId);
                    }
                },
                error: function () {
                    displayMessage("Could not verify last SBI operation status.", "errorMessage");
                }
            });
        }
    }

    function _submitLaunch(url, data) {
        _setStatusBar("Submitting SBI operation...", false);
        doAjaxCall({
            type: "POST",
            url: url,
            data: data,
            success: function (raw) {
                const res = _parseJsonResponse(raw);
                if (res.status === "error" || res.error) {
                    const err = res.error || "SBI launch failed.";
                    _setStatusBar(err, true);
                    displayMessage(_escapeHtml(err), "errorMessage");
                    return;
                }
                if (res.status === "finished") {
                    _setStatusBar("Operation #" + res.operation_id + " finished.", false);
                    _handleCompletedOperation(res);
                } else if (res.operation_id) {
                    _setStatusBar("Operation #" + res.operation_id + " started...", false);
                    pollOperation(res.operation_id);
                }
            },
            error: function () {
                _setStatusBar("Failed to contact inference service.", true);
                displayMessage("Failed to contact inference service.", "errorMessage");
            }
        });
    }

    function launchStep(stepIndex, actionUrl) {
        const data = _collectStepFormData();
        data.step_index = stepIndex;
        _submitLaunch(actionUrl, data);
    }

    function _handleSelectionResponse(raw) {
        const res = _parseJsonResponse(raw);
        if (res && (res.status === "error" || res.error)) {
            displayMessage(_escapeHtml(res.error || "Selection failed."), "errorMessage");
            return false;
        }
        return true;
    }

    function selectBank(bankGid) {
        doAjaxCall({
            type: "POST",
            url: "/burst/inference/select_bank",
            data: {bank_gid: bankGid},
            success: function (raw) {
                if (!_handleSelectionResponse(raw)) {
                    return;
                }
                refreshHistory(function () {
                    selectStep(2, false);
                });
            },
            error: function () {
                displayMessage("Failed to select simulation bank.", "errorMessage");
            }
        });
    }

    function selectPosterior(posteriorGid) {
        doAjaxCall({
            type: "POST",
            url: "/burst/inference/select_posterior",
            data: {posterior_gid: posteriorGid},
            success: function (raw) {
                if (!_handleSelectionResponse(raw)) {
                    return;
                }
                refreshHistory(function () {
                    switchVizTab("loss", {posterior_gid: posteriorGid});
                });
            },
            error: function () {
                displayMessage("Failed to select posterior.", "errorMessage");
            }
        });
    }

    function selectCalibration(reportGid) {
        doAjaxCall({
            type: "POST",
            url: "/burst/inference/select_calibration",
            data: {report_gid: reportGid},
            success: function (raw) {
                if (!_handleSelectionResponse(raw)) {
                    return;
                }
                refreshHistory(function () {
                    switchVizTab("calibration", {report_gid: reportGid});
                });
            },
            error: function () {
                displayMessage("Failed to select calibration report.", "errorMessage");
            }
        });
    }

    function selectResult(resultGid) {
        doAjaxCall({
            type: "POST",
            url: "/burst/inference/select_result",
            data: {result_gid: resultGid},
            success: function (raw) {
                if (!_handleSelectionResponse(raw)) {
                    return;
                }
                refreshHistory(function () {
                    switchVizTab("pairplot", {result_gid: resultGid});
                });
            },
            error: function () {
                displayMessage("Failed to select posterior result.", "errorMessage");
            }
        });
    }

    function compareWithResult(compareGid, clearIfActive) {
        const nextGid = clearIfActive ? "" : (compareGid || "");
        const cmpSelect = document.getElementById("sbi_s4_compare");
        if (cmpSelect) {
            cmpSelect.value = nextGid;
        }
        switchVizTab("pairplot", {compare_result_gid: nextGid}, function () {
            refreshHistory();
        });
    }

    function quickCalibrate(posteriorGid) {
        _submitLaunch("/burst/inference/launch_calibrate", {posterior: posteriorGid});
    }

    function prepareReuse(posteriorGid) {
        doAjaxCall({
            type: "POST",
            url: "/burst/inference/select_posterior",
            data: {posterior_gid: posteriorGid},
            success: function (raw) {
                if (!_handleSelectionResponse(raw)) {
                    return;
                }
                refreshHistory(function () {
                    selectStep(4, false);
                });
            },
            error: function () {
                displayMessage("Failed to load posterior for reuse.", "errorMessage");
            }
        });
    }

    function reuseFromForm() {
        const data = _collectStepFormData();
        _submitLaunch("/burst/inference/reuse_posterior", {
            posterior_gid: data.posterior,
            observation_gid: data.observed_time_series,
            x_obs_json: data.x_obs_json,
            n_samples: data.n_samples,
            seed: data.seed,
            compute_active_subspace: data.compute_active_subspace,
            compare_result_gid: data.compare_result
        });
    }

    global.TVB_INFERENCE = {
        selectStep: selectStep,
        resetConfiguration: resetConfiguration,
        launchStep: launchStep,
        switchVizTab: switchVizTab,
        refreshHistory: refreshHistory,
        selectBank: selectBank,
        selectPosterior: selectPosterior,
        selectCalibration: selectCalibration,
        selectResult: selectResult,
        compareWithResult: compareWithResult,
        quickCalibrate: quickCalibrate,
        prepareReuse: prepareReuse,
        reuseFromForm: reuseFromForm,
        pollOperation: pollOperation,
        checkLastOperation: checkLastOperation,
        syncEstimatorControls: _syncEstimatorControls
    };

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", function () {
            _syncEstimatorControls(document);
        });
    } else {
        _syncEstimatorControls(document);
    }
})(window);
