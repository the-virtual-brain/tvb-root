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

/* globals doAjaxCall, renderWithMathjax, displayMessage, setupMenuEvents, updateTree, MathJax */

/**
 * The Mosaic Simulator wizard, following the classic Simulator Cockpit behaviour: pressing Next keeps
 * the step you just filled in on screen as a disabled, read-only form and appends the next one under
 * it, so the whole configuration stays visible while it is built up.
 *
 * The third column follows the step being configured. Each fragment names the configuration it wants
 * there through data-mosaic-context-url; a step naming none leaves the column empty and the Results
 * view visible. This is what replaced the separate, full width Subnetwork configuration page.
 */

const MOSAIC_FORMS_DIV = "mosaic-simulator-forms";
const MOSAIC_CONTEXT_DIV = "mosaic-context-column";
const MOSAIC_RESULTS_DIV = "mosaic-results-view";
const MOSAIC_SUBNETWORKS_STEP_URL = "/burst/mosaic/set_subnetworks";
const MOSAIC_DYNAMICS_STEP_URL = "/burst/mosaic/set_subnetwork_dynamics";
const MOSAIC_SUBNETWORK_EDITOR_URL = "/burst/mosaic/subnetwork_editor";
const MOSAIC_SAVE_DYNAMICS_URL = "/burst/mosaic/save_subnetwork_dynamics";
const MOSAIC_SUBNETWORK_EDITOR_ID = "mosaic-subnetwork-editor";
const MOSAIC_MONITORS_EDITOR_ID = "mosaic-monitors-editor";
// The cockpit steps, in wizard order, used to rebuild the stack when a step is no longer on screen.
//
// It deliberately stops at the Subnetwork dynamics. Rebuilding walks this list and renders every step
// on it, which for the Projections would mean regenerating the whole NetworkSet on any step back. A step
// that is not on the list - the Projections, the Monitors editor, the closing step - falls back to
// rebuilding up to the dynamics, which is where a user can reach all of them again.
const MOSAIC_WIZARD_STEPS = ["/burst/mosaic/set_connectivity", MOSAIC_SUBNETWORKS_STEP_URL,
    MOSAIC_DYNAMICS_STEP_URL];

function _mosaicFormsDiv() {
    return document.getElementById(MOSAIC_FORMS_DIV);
}

/** Every step of the wizard, in the order they are stacked. */
function _mosaicForms() {
    return Array.prototype.slice.call(_mosaicFormsDiv().querySelectorAll("form"));
}

/** The step currently being configured: the last one of the wizard stack. */
function _activeMosaicForm() {
    const forms = _mosaicForms();
    return forms.length === 0 ? null : forms[forms.length - 1];
}

function _asFragment(response) {
    // createContextualFragment keeps inline scripts executable, which the Subnetwork board needs
    return document.createRange().createContextualFragment(response);
}

function _afterMosaicRender() {
    if (typeof setupMenuEvents === "function") {
        setupMenuEvents();
    }
    _syncMosaicContextColumn();
    $("button.btn-next").last().focus();
}

// ---------------------------------------------------------------- contextual configuration column

function _setMosaicContextTitle(title) {
    const action = document.getElementById("mosaic-context-action");
    const subject = document.getElementById("title-visualizers");
    if (action === null || subject === null) {
        return;
    }
    action.textContent = title === "" ? "Visualize" : "Configure";
    subject.textContent = title === "" ? "Mosaic simulation" : title;
}

function _clearMosaicContextColumn() {
    const contextDiv = document.getElementById(MOSAIC_CONTEXT_DIV);
    if (contextDiv === null) {
        return;
    }
    contextDiv.innerHTML = "";
    contextDiv.style.display = "none";
    $("#" + MOSAIC_RESULTS_DIV).show();
    _setMosaicContextTitle("");
}

/**
 * Show in the third column whatever the step currently being configured asked for, or empty that
 * column and hand it back to the Results view when the step configures nothing there.
 */
function _syncMosaicContextColumn() {
    const contextDiv = document.getElementById(MOSAIC_CONTEXT_DIV);
    if (contextDiv === null) {
        return;
    }
    const form = _activeMosaicForm();
    const contextUrl = form === null ? "" : (form.dataset.mosaicContextUrl || "");

    if (contextUrl === "") {
        _clearMosaicContextColumn();
        return;
    }

    doAjaxCall({
        type: "GET",
        url: contextUrl,
        success: function (response) {
            $("#" + MOSAIC_RESULTS_DIV).hide();
            contextDiv.style.display = "";
            renderWithMathjax($(contextDiv), _asFragment(response), true);
            _setMosaicContextTitle(form.dataset.mosaicContextTitle || "");
        },
        error: function () {
            _clearMosaicContextColumn();
            displayMessage("The configuration of this step could not be loaded.", "errorMessage");
        }
    });
}

/**
 * Show the Set up region Model configuration in the third column. Unlike the configurations a step
 * declares through data-mosaic-context-url, this one is opened on demand by its button, so nothing
 * clears it until the user leaves the step - moving on re-syncs the column, which is what closes it.
 */
function mosaicConfigureRegionModel() {
    const contextDiv = document.getElementById(MOSAIC_CONTEXT_DIV);
    if (contextDiv === null) {
        return;
    }

    doAjaxCall({
        type: "GET",
        url: "/burst/mosaic/configure_region_model",
        success: function (response) {
            $("#" + MOSAIC_RESULTS_DIV).hide();
            contextDiv.style.display = "";
            renderWithMathjax($(contextDiv), _asFragment(response), true);
            _setMosaicContextTitle("Region Model");
        },
        error: function () {
            displayMessage("The region Model configuration could not be loaded.", "errorMessage");
        }
    });
}

/**
 * Replace one wizard step with a freshly rendered version of itself, leaving the third column as it is.
 *
 * Deliberately not _afterMosaicRender: that re-syncs the column, and the Set up region Model panel is
 * open in it while this is called, so it would close the panel the user is still working in.
 */
function mosaicReplaceStep(stepUrl, response) {
    const form = document.getElementById(stepUrl);
    if (form === null) {
        return false;
    }
    const fragment = _asFragment(response);
    const newForm = fragment.querySelector("form");
    if (newForm === null || newForm.id !== stepUrl) {
        return false;
    }
    const inEditor = form.closest("[data-mosaic-editor]") !== null;
    form.replaceWith(fragment);
    _typesetMosaic(document.getElementById(stepUrl));
    if (typeof setupMenuEvents === "function") {
        setupMenuEvents();
    }
    if (inEditor) {
        // what was put into the section changed the draft, which the selector describes
        _queueMosaicRequest(_refreshMosaicDynamicsStep);
    }
    return true;
}

/** The Results tree of this page. bursts.js, which owns the cockpit one, is not loaded here. */
// The Mosaic simulation whose results the third column is showing. Set when one is launched from this
// page; until then the tree has no burst to filter on.
let MOSAIC_RESULTS_BURST_ID = null;

function displayMosaicResultsTree(burstId) {
    if (burstId !== undefined && burstId !== null) {
        MOSAIC_RESULTS_BURST_ID = burstId;
    }
    const filterValue = MOSAIC_RESULTS_BURST_ID === null ? "0" : String(MOSAIC_RESULTS_BURST_ID);
    updateTree("#treeOverlay", null, JSON.stringify({'type': 'from_burst', 'value': filterValue}));
    $("#div-burst-tree").show();
}

/**
 * Launch the configured Mosaic simulation. The answer carries the new simulation's id, which is what
 * the history and the results tree are then pointed at - the simulation itself runs on the server.
 */
function mosaicLaunchSimulation(currentForm) {
    const launchButton = currentForm.elements.namedItem("launch_simulation");
    if (launchButton !== null) {
        launchButton.disabled = true;
    }

    displayMessage("Mosaic simulation submitted. Please wait for the preprocessing steps...", "warningMessage");

    doAjaxCall({
        type: "POST",
        url: "/burst/mosaic/launch_simulation/",
        data: $(currentForm).serialize(),
        traditional: true,
        success: function (response) {
            const result = $.parseJSON(response);
            if ('error' in result) {
                displayMessage(result.error, "errorMessage");
                if (launchButton !== null) {
                    launchButton.disabled = false;
                }
                return;
            }
            loadMosaicBurstHistory();
            if ('id' in result) {
                displayMosaicResultsTree(result.id);
            }
            displayMessage("Mosaic simulation launched.");
        },
        error: function () {
            displayMessage("The Mosaic simulation could not be launched.", "errorMessage");
            if (launchButton !== null) {
                launchButton.disabled = false;
            }
        }
    });
}

// ---------------------------------------------------------------- wizard stack

/**
 * Turn a form into the read-only record of a step that is already done: fields greyed out, buttons
 * hidden. This is what the classic cockpit does when you move on.
 */
function _staysEnabled(element) {
    // the Subnetwork selector keeps working on a finished step: switching Subnetwork is what rebuilds
    // the steps configuring it, so locking it away would strand the user on the first one picked
    return element.closest("[data-mosaic-keep-enabled]") !== null;
}

/**
 * The forms making up the step the given form belongs to: every section of the Subnetwork editor for
 * one of its forms, since the editor is locked and unlocked as a whole, and the form alone otherwise.
 */
function _mosaicStepForms(form) {
    const editor = form.closest("[data-mosaic-editor]");
    return editor === null ? [form] : Array.prototype.slice.call(editor.querySelectorAll("form"));
}

function _lockMosaicForm(form) {
    _mosaicStepForms(form).forEach(function (stepForm) {
        // for the styles telling a finished step apart, e.g. the Subnetwork tabs joining the editor
        stepForm.classList.add("is-locked");
        stepForm.querySelectorAll("button").forEach(function (button) {
            // Set up region Model included: it is only offered while its section can be edited
            if (!_staysEnabled(button)) {
                button.style.visibility = "hidden";
            }
        });
        stepForm.querySelectorAll("fieldset").forEach(function (fieldset) {
            fieldset.disabled = true;
        });
    });
}

function _unlockMosaicForm(form) {
    _mosaicStepForms(form).forEach(function (stepForm) {
        stepForm.classList.remove("is-locked");
        stepForm.querySelectorAll("button").forEach(function (button) {
            button.style.visibility = "visible";
        });
        stepForm.querySelectorAll("fieldset").forEach(function (fieldset) {
            fieldset.disabled = false;
        });
    });
}

/** Append one more step under the ones already on screen. */
function _appendMosaicFragment(fragment) {
    renderWithMathjax($(_mosaicFormsDiv()), fragment);
    _afterMosaicRender();
}

/** Replace everything on screen with a single fragment. */
function _replaceMosaicFragments(response) {
    renderWithMathjax($(_mosaicFormsDiv()), _asFragment(response), true);
    _afterMosaicRender();
}

/**
 * Rebuild the wizard stack from scratch, loading the given steps in order and leaving every step but
 * the last one read-only.
 */
function _renderMosaicStack(stepUrls) {
    const container = _mosaicFormsDiv();
    container.innerHTML = "";

    let index = 0;

    function loadNext() {
        if (index >= stepUrls.length) {
            _afterMosaicRender();
            return;
        }
        const isLastStep = index === stepUrls.length - 1;
        doAjaxCall({
            type: "GET",
            url: stepUrls[index],
            success: function (response) {
                const fragment = _asFragment(response);
                const form = fragment.querySelector("form");
                if (form !== null && form.id !== stepUrls[index]) {
                    // the server answered with another step, e.g. the Connectivity is no longer available,
                    // so that step is all there is left to configure
                    _replaceMosaicFragments(response);
                    return;
                }
                renderWithMathjax($(container), fragment);
                if (!isLastStep && form !== null) {
                    _lockMosaicForm(form);
                }
                index += 1;
                loadNext();
            },
            error: function () {
                displayMessage("Mosaic simulator parameters could not be loaded.", "errorMessage");
            }
        });
    }

    loadNext();
}

/**
 * The wizard step found in the given element: its url, the url answering with the step after it, and a
 * form of it to lock. An editor - the Subnetwork one or the Monitors one - is one step made of several
 * forms, named after its sections, so it is told apart by its marker instead, and names its own url.
 */
function _mosaicStepIn(element) {
    const editor = element.querySelector("[data-mosaic-editor]");
    if (editor !== null) {
        return {url: editor.dataset.mosaicStepUrl || MOSAIC_SUBNETWORK_EDITOR_URL,
            nextUrl: editor.dataset.mosaicNextUrl || "", form: editor.querySelector("form")};
    }
    const form = element.querySelector("form");
    if (form === null) {
        return null;
    }
    return {url: form.id, nextUrl: form.dataset.mosaicNextUrl || "", form: form};
}

/**
 * Bring back on screen, after a page reload, the wizard steps up to the one the user was configuring.
 * The page itself only renders the first step; each step names the one after it, which is followed
 * until the last one is reached, the way renderAllSimulatorForms does it for the classic Cockpit.
 */
function restoreMosaicWizard(lastStepUrl) {
    const container = _mosaicFormsDiv();

    function loadAfter(step) {
        if (step === null || step.url === lastStepUrl || step.nextUrl === "") {
            _afterMosaicRender();
            return;
        }
        doAjaxCall({
            type: "GET",
            url: step.nextUrl,
            success: function (response) {
                const fragment = _asFragment(response);
                const nextStep = _mosaicStepIn(fragment);
                // An answer naming a step already on screen is a refusal sending the user back there,
                // e.g. the Projections refused over unsaved dynamics: that is where the user carries on.
                const earlierForm = nextStep === null ? null : document.getElementById(nextStep.url);
                if (earlierForm !== null) {
                    _dropMosaicStepsAfter(earlierForm);
                    earlierForm.replaceWith(fragment);
                    _afterMosaicRender();
                    _showMosaicError(document.getElementById(nextStep.url));
                    return;
                }
                _lockMosaicForm(step.form);
                renderWithMathjax($(container), fragment);
                loadAfter(nextStep);
            },
            error: function () {
                displayMessage("Mosaic simulator parameters could not be loaded.", "errorMessage");
            }
        });
    }

    loadAfter(_mosaicStepIn(container));
}

function resetToNewMosaicSimulator() {
    doAjaxCall({
        type: "POST",
        url: "/burst/mosaic/reset_mosaic_simulator_configuration/",
        success: function (response) {
            _replaceMosaicFragments(response);
            displayMessage("New mosaic simulator configuration loaded!");
        },
        error: function () {
            displayMessage("Mosaic simulator configuration could not be reset.", "errorMessage");
        }
    });
}

function loadMosaicBurstHistory() {
    doAjaxCall({
        type: "POST",
        url: "/burst/mosaic/load_mosaic_history/",
        cache: false,
        success: function (response) {
            const historyElem = $("#section-view-history");
            renderWithMathjax(historyElem, response, true);
        },
        error: function () {
            displayMessage("Mosaic simulator history could not be loaded.", "errorMessage");
        }
    });
}

/**
 * Submit the current step and move to the next one, keeping the current step on screen as read-only.
 * When the server answers with the same step again the configuration was rejected, so that step is
 * replaced in place instead of being stacked on top of itself.
 */
function mosaicSubmit(currentForm) {
    mosaicSubmitTo(currentForm, $(currentForm).attr("action"));
}

/**
 * Submit the current step to the given url and move to the next one. A step whose own action url does
 * something other than moving on - the closing step of the Subnetwork configuration stores the dynamics
 * there - needs this to say where forward is.
 */
function mosaicSubmitTo(currentForm, url) {
    // the wizard buttons are type="button" so nothing would submit anyway, but keep the guard for
    // any caller that does arrive through a real event. window.event only exists during dispatch.
    if (typeof event !== "undefined" && event !== null) {
        event.preventDefault();
    }
    // A disabled fieldset is not serialized, and a read-only step is exactly that, so it is enabled for
    // the length of the call. The classic wizzard_submit does the same.
    const disabledFieldsets = Array.prototype.filter.call(
        currentForm.querySelectorAll("fieldset"), function (fieldset) {
            return fieldset.disabled;
        });
    disabledFieldsets.forEach(function (fieldset) {
        fieldset.disabled = false;
    });
    const formData = $(currentForm).serialize();
    disabledFieldsets.forEach(function (fieldset) {
        fieldset.disabled = true;
    });

    doAjaxCall({
        type: "POST",
        url: url,
        data: formData,
        traditional: true,
        success: function (response) {
            const fragment = _asFragment(response);
            const newForm = fragment.querySelector("form");

            if (newForm !== null && newForm.id === currentForm.id) {
                currentForm.replaceWith(fragment);
                _afterMosaicRender();
                return;
            }

            // An answer naming a step that is already on screen, above this one, is a refusal sending
            // the user back there. That step is replaced and everything under it dropped, rather than a
            // second copy of it being stacked at the bottom.
            const earlierForm = newForm === null ? null : document.getElementById(newForm.id);
            if (earlierForm !== null) {
                _dropMosaicStepsAfter(earlierForm);
                earlierForm.replaceWith(fragment);
                _afterMosaicRender();
                _showMosaicError(document.getElementById(newForm.id));
                return;
            }

            _lockMosaicForm(currentForm);
            _appendMosaicFragment(fragment);

            // The Subnetwork dynamics step only holds the Subnetwork tabs, so arriving on it from the
            // Subnetworks step goes straight on to the selected Subnetwork's editor, the way its own Next
            // would, instead of waiting for that click.
            const appended = document.getElementById(MOSAIC_DYNAMICS_STEP_URL);
            if (newForm !== null && newForm.id === MOSAIC_DYNAMICS_STEP_URL && appended !== null &&
                currentForm.id === MOSAIC_SUBNETWORKS_STEP_URL) {
                mosaicSubmitTo(appended, MOSAIC_DYNAMICS_STEP_URL);
            }
        },
        error: function () {
            displayMessage("Mosaic simulator parameters could not be submitted.", "errorMessage");
        }
    });
}

/**
 * Step back: drop the current step, and any step between it and the one it goes back to, and hand
 * control back to that one, which is already on screen. A form's id is its action url, which is how the
 * previous step is found.
 */
function mosaicPreviousStep(currentForm, previousUrl) {
    // stepping back requests nothing from the server, so tell it which step a page reload should show
    doAjaxCall({
        type: "POST",
        url: "/burst/mosaic/set_fragment_url/",
        data: {url: previousUrl}
    });
    const previousForm = document.getElementById(previousUrl);

    if (previousForm === null) {
        // the step above is not on screen, so rebuild the stack up to and including it
        const upTo = MOSAIC_WIZARD_STEPS.indexOf(previousUrl);
        _renderMosaicStack(MOSAIC_WIZARD_STEPS.slice(0, upTo === -1 ? undefined : upTo + 1));
        return;
    }

    // Everything under the step returned to goes: the current step - the Subnetwork editor as a whole,
    // it is one step made of several forms - and any step Previous skips on its way up.
    _dropMosaicStepsAfter(previousForm);
    _unlockMosaicForm(previousForm);
    _afterMosaicRender();
}

/**
 * Store the Subnetwork grouping edited in the third column. Only then does the wizard step listing the
 * Subnetworks change, which is why the answer replaces that step. Rendering it also reloads the board,
 * so the two always agree about what is configured.
 */
function mosaicSaveSubnetworks() {
    doAjaxCall({
        type: "POST",
        url: "/burst/mosaic/save_subnetworks/",
        success: function (response) {
            const currentForm = document.getElementById(MOSAIC_SUBNETWORKS_STEP_URL);
            const fragment = _asFragment(response);
            const newForm = fragment.querySelector("form");

            if (currentForm === null || newForm === null || newForm.id !== MOSAIC_SUBNETWORKS_STEP_URL) {
                // the configuration is no longer where we left it, e.g. the Connectivity went missing
                _replaceMosaicFragments(response);
                return;
            }

            currentForm.replaceWith(fragment);
            _afterMosaicRender();
            displayMessage("Subnetwork configuration saved.");
        },
        error: function () {
            displayMessage("The Subnetwork configuration could not be saved.", "errorMessage");
        }
    });
}

// ---------------------------------------------------------------- Subnetwork dynamics

/** Drop every step stacked under the given one. */
function _dropMosaicStepsAfter(form) {
    const forms = _mosaicForms();
    const from = forms.indexOf(form);
    if (from === -1) {
        return;
    }
    forms.slice(from + 1).forEach(function (later) {
        // a section of the Subnetwork editor goes together with the editor holding it
        const editor = later.closest("[data-mosaic-editor]");
        (editor !== null ? editor : later).remove();
    });
}

// ---------------------------------------------------------------- Subnetwork editor

/**
 * The requests touching the dynamics draft, run one at a time. Without this a click on a Subnetwork, or
 * on Save, could reach the server before the apply of the field that lost focus to that click, and the
 * edit would land on the wrong Subnetwork or miss the save.
 *
 * Each task receives a callback to call once its request is over, whichever way it ended.
 */
let MOSAIC_REQUEST_QUEUE = Promise.resolve();

function _queueMosaicRequest(task) {
    MOSAIC_REQUEST_QUEUE = MOSAIC_REQUEST_QUEUE.then(function () {
        return new Promise(function (resolve) {
            try {
                task(resolve);
            } catch (error) {
                resolve();
                throw error;
            }
        });
    });
}

function _typesetMosaic(element) {
    if (element !== null && typeof MathJax !== "undefined") {
        MathJax.Hub.Queue(["Typeset", MathJax.Hub, element]);
    }
}

/** Show the refusal a step answered with, when it carries one. */
function _showMosaicError(form) {
    const message = form === null ? "" : (form.dataset.mosaicError || "");
    if (message !== "") {
        displayMessage(message, "errorMessage");
    }
    return message !== "";
}

/**
 * Apply one section of the Subnetwork editor onto the draft. A refused section answers with itself and
 * its field errors, and replaces the one on screen; an accepted one answers with whatever follows it,
 * which the editor has no use for. A changed class also changes which sections there are, so the editor
 * is then rendered again from the draft.
 */
function _applyMosaicEditorSection(sectionUrl, classChanged, isModelChange) {
    _queueMosaicRequest(function (done) {
        // looked up now rather than when the change happened: an earlier task may have replaced it
        const section = document.getElementById(sectionUrl);
        const editor = section === null ? null : section.closest("[data-mosaic-editor]");
        if (editor === null) {
            done();
            return;
        }
        // Only the Subnetwork editor feeds the selector of the step above it. The Monitors editor carries
        // its tabs itself, so it is rendered again when what they describe changed: the Monitors chosen,
        // or a Monitor confirming its variables after its Model dropped some.
        const isSubnetworkEditor = editor.id === MOSAIC_SUBNETWORK_EDITOR_ID;
        const reloadsEditor = classChanged || section.querySelector(".mosaic-monitor-notice") !== null;
        const afterwards = isSubnetworkEditor ? _refreshMosaicDynamicsStep : function (finished) {
            finished();
        };

        doAjaxCall({
            type: "POST",
            url: sectionUrl,
            data: $(section).serialize(),
            traditional: true,
            success: function (response) {
                const fragment = _asFragment(response);

                // An accepted section of the Monitors editor answers with the whole editor. Its first form
                // is the selection section, so it must not be read as this section handed back: that
                // would put the editor inside itself. It replaces the editor on screen only when its
                // sections changed; otherwise what is on screen already shows what was applied, and
                // replacing it would take the focus away from the field the user moved on to.
                const answeredEditor = fragment.querySelector("[data-mosaic-editor]");
                if (answeredEditor !== null && answeredEditor.id === editor.id) {
                    const current = document.getElementById(editor.id);
                    if (reloadsEditor && current !== null) {
                        current.replaceWith(fragment);
                        _typesetMosaic(document.getElementById(editor.id));
                        if (typeof setupMenuEvents === "function") {
                            setupMenuEvents();
                        }
                    }
                    afterwards(done);
                    return;
                }

                const newForm = fragment.querySelector("form");
                if (newForm !== null && newForm.id === sectionUrl) {
                    section.replaceWith(fragment);
                    _typesetMosaic(document.getElementById(sectionUrl));
                    if (typeof setupMenuEvents === "function") {
                        setupMenuEvents();
                    }
                    done();
                    return;
                }

                if (reloadsEditor) {
                    _reloadMosaicEditor(editor.id, isModelChange, function () {
                        afterwards(done);
                    });
                    return;
                }
                afterwards(done);
            },
            error: function () {
                displayMessage(isSubnetworkEditor ? "This Subnetwork configuration could not be applied." :
                    "This Monitor configuration could not be applied.", "errorMessage");
                done();
            }
        });
    });
}

/**
 * Render an editor again, in place: the Subnetwork editor from the draft, the Monitors editor from the
 * configuration. After a Model change the Set up region Model panel is closed as well: it only offers
 * configurations of the Model it was opened for.
 */
function _reloadMosaicEditor(editorId, closeRegionModel, done) {
    const current = document.getElementById(editorId);
    if (current === null) {
        done();
        return;
    }
    doAjaxCall({
        type: "GET",
        url: current.dataset.mosaicEditorUrl || MOSAIC_SUBNETWORK_EDITOR_URL,
        success: function (response) {
            // looked up again: what is on screen may have been replaced while the request was out
            const editor = document.getElementById(editorId);
            const fragment = _asFragment(response);
            if (editor === null || fragment.querySelector("[data-mosaic-editor]") === null) {
                done();
                return;
            }
            editor.replaceWith(fragment);
            _typesetMosaic(document.getElementById(editorId));
            if (typeof setupMenuEvents === "function") {
                setupMenuEvents();
            }
            if (closeRegionModel) {
                _syncMosaicContextColumn();
            }
            done();
        },
        error: function () {
            displayMessage("This Subnetwork configuration could not be reloaded.", "errorMessage");
            done();
        }
    });
}

function _editorSectionOf(element) {
    const section = element.closest("form.mosaic-editor-section");
    return section !== null && section.closest("[data-mosaic-editor]") !== null ? section : null;
}

// The fields choosing the class of what a section configures, or which sections there are: the kind of
// Monitors recorded with, the Monitors a tab records with, and a BOLD Monitor's haemodynamic response
// Equation. Every other field is one of that class's parameters. They are told apart by name rather than
// by element: the Noise and the kind of Monitors are chosen with radio buttons, not with a select.
const MOSAIC_CLASS_FIELDS = ["model", "integrator", "noise", "equation", "monitor_kind", "monitors", "hrf_kernel"];

document.addEventListener("change", function (event) {
    const section = _editorSectionOf(event.target);
    if (section === null) {
        return;
    }
    const classChanged = MOSAIC_CLASS_FIELDS.indexOf(event.target.name) !== -1;
    const isModelChange = classChanged && section.id === "/burst/mosaic/set_subnetwork_model";
    _applyMosaicEditorSection(section.id, classChanged, isModelChange);
});

// Enter in a field would submit its section as a page of its own; it is applied like a change instead.
document.addEventListener("submit", function (event) {
    const section = _editorSectionOf(event.target);
    if (section !== null) {
        event.preventDefault();
        _applyMosaicEditorSection(section.id, false, false);
    }
});

/**
 * Put another Subnetwork's editor in place of the one on screen, locked like the finished step it
 * belongs to.
 */
function _showMosaicEditorReadOnly(editor, response) {
    const fragment = _asFragment(response);
    const newEditor = fragment.querySelector("[data-mosaic-editor]");
    if (newEditor === null) {
        // The Subnetwork could not be opened. The editor on screen stays: the Projections step goes
        // back to its row of actions.
        displayMessage("This Subnetwork could not be opened.", "errorMessage");
        return;
    }
    editor.replaceWith(fragment);
    const newForm = newEditor.querySelector("form");
    if (newForm !== null) {
        _lockMosaicForm(newForm);
    }
    _typesetMosaic(newEditor);
    if (typeof setupMenuEvents === "function") {
        setupMenuEvents();
    }
}

/**
 * Configure another Subnetwork. While the editor is the step being configured, whatever was stacked
 * under the Subnetwork dynamics step is dropped and the editor of the newly selected Subnetwork takes
 * its place. What was edited for the Subnetwork being left is kept: the server holds the draft of every
 * one. Once the user has moved on, the editor of the selected Subnetwork is only shown, locked.
 */
function mosaicSelectSubnetwork(subnetworkId) {
    _queueMosaicRequest(function (done) {
        const dynamicsForm = document.getElementById(MOSAIC_DYNAMICS_STEP_URL);
        if (dynamicsForm === null) {
            done();
            return;
        }
        // Once the user has moved on from the editor it only shows what each Subnetwork is configured
        // with: Previous back to it is the way to edit again, so the steps after it stay as they are.
        const editor = document.getElementById(MOSAIC_SUBNETWORK_EDITOR_ID);
        const isReadOnly = editor !== null && !editor.contains(_activeMosaicForm());

        doAjaxCall({
            type: "POST",
            url: "/burst/mosaic/select_subnetwork/",
            data: {subnetwork_id: subnetworkId},
            success: function (response) {
                if (isReadOnly) {
                    _showMosaicEditorReadOnly(editor, response);
                    _refreshMosaicDynamicsStep(done);
                    return;
                }
                _dropMosaicStepsAfter(dynamicsForm);
                _appendMosaicFragment(_asFragment(response));
                // the selector shows which Subnetwork is being configured, so it has to be redrawn too
                _refreshMosaicDynamicsStep(done);
            },
            error: function () {
                displayMessage("This Subnetwork could not be opened.", "errorMessage");
                done();
            }
        });
    });
}

/**
 * Reload the Subnetwork dynamics step in place, keeping the steps stacked under it. That step carries
 * the selector and what every Subnetwork is configured with, both of which change with the draft.
 */
function _refreshMosaicDynamicsStep(done) {
    const finished = typeof done === "function" ? done : function () {
    };
    const dynamicsForm = document.getElementById(MOSAIC_DYNAMICS_STEP_URL);
    if (dynamicsForm === null) {
        finished();
        return;
    }

    doAjaxCall({
        type: "GET",
        url: MOSAIC_DYNAMICS_STEP_URL,
        success: function (response) {
            const fragment = _asFragment(response);
            const newForm = fragment.querySelector("form");
            const currentForm = document.getElementById(MOSAIC_DYNAMICS_STEP_URL);
            if (currentForm !== null && newForm !== null && newForm.id === MOSAIC_DYNAMICS_STEP_URL) {
                const isLastStep = _activeMosaicForm() === currentForm;
                currentForm.replaceWith(fragment);
                if (!isLastStep) {
                    // steps are still stacked under it, so it stays the read-only record of a finished step
                    _lockMosaicForm(document.getElementById(MOSAIC_DYNAMICS_STEP_URL));
                }
            }
            finished();
        },
        error: finished
    });
}

/**
 * Store the dynamics configured for every Subnetwork, then, for Next, open the step the editor
 * continues to. The answer is the Subnetwork dynamics step, which replaces the one on screen; a
 * refused save carries its reason on it, and then nothing moves on.
 */
function mosaicSaveSubnetworkDynamics(continueUrl) {
    _queueMosaicRequest(function (done) {
        doAjaxCall({
            type: "POST",
            url: "/burst/mosaic/save_subnetwork_dynamics/",
            success: function (response) {
                const dynamicsForm = document.getElementById(MOSAIC_DYNAMICS_STEP_URL);
                const fragment = _asFragment(response);
                const newForm = fragment.querySelector("form");

                if (dynamicsForm === null || newForm === null || newForm.id !== MOSAIC_DYNAMICS_STEP_URL) {
                    // the configuration is no longer where we left it, e.g. the Connectivity went missing
                    _replaceMosaicFragments(response);
                    done();
                    return;
                }

                // the selector on that step changes, the editor under it stays as it is
                const isLastStep = _activeMosaicForm() === dynamicsForm;
                dynamicsForm.replaceWith(fragment);
                const savedForm = document.getElementById(MOSAIC_DYNAMICS_STEP_URL);
                if (!isLastStep) {
                    _lockMosaicForm(savedForm);
                }

                if (_showMosaicError(savedForm)) {
                    done();
                    return;
                }
                // a save can change more than the dynamics, e.g. the variables a Subnetwork Monitor records
                const notice = savedForm.dataset.mosaicNotice || "";
                if (notice !== "") {
                    displayMessage(notice, "warningMessage");
                } else {
                    displayMessage("Subnetwork dynamics saved.");
                }

                const actionsForm = document.getElementById(MOSAIC_SAVE_DYNAMICS_URL);
                if (continueUrl && actionsForm !== null) {
                    mosaicSubmitTo(actionsForm, continueUrl);
                }
                done();
            },
            error: function () {
                displayMessage("The Subnetwork dynamics could not be saved.", "errorMessage");
                done();
            }
        });
    });
}

// ---------------------------------------------------------------- Projections

const MOSAIC_PROJECTIONS_STEP_URL = "/burst/mosaic/set_projections";
const MOSAIC_PROJECTION_EDITOR_ID = "mosaic-projection-editor";

const MOSAIC_PROJECTIONS_CONFIG_ID = "mosaic-projections-config";

/**
 * Every Projection action answers with the Projections editor of the third column, which replaces the
 * one on screen. When the answer follows a change of the configuration, the list on the step is reloaded
 * as well. The field the user moved on to keeps the focus across the replacement; it is looked up inside
 * the new editor, since a Model parameter elsewhere on the page may carry the same id.
 */
function _replaceMosaicProjectionsEditor(response, focusedId, done) {
    const config = document.getElementById(MOSAIC_PROJECTIONS_CONFIG_ID);
    if (config === null) {
        done();
        return;
    }
    config.replaceWith(_asFragment(response));
    const newConfig = document.getElementById(MOSAIC_PROJECTIONS_CONFIG_ID);
    _typesetMosaic(newConfig);
    const editor = document.getElementById(MOSAIC_PROJECTION_EDITOR_ID);
    if (focusedId && editor !== null) {
        const field = editor.querySelector("#" + CSS.escape(focusedId));
        if (field !== null) {
            field.focus();
        }
    }
    if (newConfig === null || newConfig.dataset.mosaicChanged !== "true") {
        done();
        return;
    }
    doAjaxCall({
        type: "GET",
        url: MOSAIC_PROJECTIONS_STEP_URL,
        success: function (stepResponse) {
            mosaicReplaceStep(MOSAIC_PROJECTIONS_STEP_URL, stepResponse);
            done();
        },
        error: done
    });
}

function _postMosaicProjection(url, data, failure) {
    _queueMosaicRequest(function (done) {
        doAjaxCall({
            type: "POST",
            url: url,
            data: typeof data === "function" ? data() : data,
            traditional: true,
            success: function (response) {
                // read now rather than when the change fired: a change fires before the focus moves on
                const editor = document.getElementById(MOSAIC_PROJECTION_EDITOR_ID);
                const focused = document.activeElement;
                const focusedId = editor !== null && focused && editor.contains(focused) ? focused.id : null;
                _replaceMosaicProjectionsEditor(response, focusedId, done);
            },
            error: function () {
                displayMessage(failure, "errorMessage");
                done();
            }
        });
    });
}

/** Edit another Projection: its tab is selected, and its editor opens under it in the third column. */
function mosaicSelectProjection(projectionKey) {
    _postMosaicProjection("/burst/mosaic/select_projection/", {projection_key: projectionKey},
        "This Projection could not be opened.");
}

/**
 * Edit the InterProjection the Inter tab's From and To pickers point at. Changing the source alone
 * opens that source's first InterProjection, since the chosen target may not be connected from it.
 */
function mosaicSelectInterProjection() {
    const source = document.getElementById("mosaic-inter-source");
    const target = document.getElementById("mosaic-inter-target");
    if (source === null || target === null) {
        return;
    }
    _postMosaicProjection("/burst/mosaic/select_inter_projection/",
        {source_id: source.value, target_id: target.value}, "This Projection could not be opened.");
}

/**
 * Add a Projection to the simulation, or remove it. Only an added Projection is stored on the server, so
 * one being added carries the settings its editor shows: they were set up on screen only. They are read
 * when the request is sent, so an edit queued before it is included.
 */
function mosaicSetProjectionIncluded(projectionKey, included) {
    _postMosaicProjection("/burst/mosaic/set_projection_included/", function () {
        const action = $.param({projection_key: projectionKey, included: included});
        const editor = document.getElementById(MOSAIC_PROJECTION_EDITOR_ID);
        if (!included || editor === null || editor.dataset.projectionKey !== projectionKey) {
            return action;
        }
        return $(editor).find(":input").serialize() + "&" + action;
    }, "This Projection could not be changed.");
}

/**
 * Apply what was just edited in the Projection editor. Its fields are read when the request is sent,
 * not when it is queued, so a queued apply carries the latest values.
 */
function _applyMosaicProjection() {
    _postMosaicProjection("/burst/mosaic/set_projection/", function () {
        const editor = document.getElementById(MOSAIC_PROJECTION_EDITOR_ID);
        if (editor === null) {
            return "";
        }
        return $(editor).find(":input").serialize() + "&projection_key=" +
            encodeURIComponent(editor.dataset.projectionKey);
    }, "This Projection could not be changed.");
}

// The editor is not a form, so Enter would do nothing; it applies the field, the way a change does.
document.addEventListener("keydown", function (event) {
    if (event.key === "Enter" && event.target.tagName === "INPUT" &&
        event.target.closest("#" + MOSAIC_PROJECTION_EDITOR_ID) !== null) {
        event.preventDefault();
        _applyMosaicProjection();
    }
});

document.addEventListener("change", function (event) {
    const editor = event.target.closest("#" + MOSAIC_PROJECTION_EDITOR_ID);
    if (editor === null) {
        return;
    }
    _applyMosaicProjection();
});

// ---------------------------------------------------------------- Monitors

/**
 * Show another Subnetwork tab of the Monitors editor, offered while each Subnetwork records with its own
 * Monitors. While the editor is the step being configured the tab opens editable; once the user has moved
 * on it only shows what that tab is configured with, locked like the finished step it belongs to. Queued,
 * so a field applied on the way out of the previous tab reaches the server first.
 */
function mosaicSelectMonitorScope(scope) {
    _queueMosaicRequest(function (done) {
        const editor = document.getElementById(MOSAIC_MONITORS_EDITOR_ID);
        if (editor === null) {
            done();
            return;
        }
        const isReadOnly = !editor.contains(_activeMosaicForm());

        doAjaxCall({
            type: "POST",
            url: "/burst/mosaic/select_monitor_scope/",
            data: {scope: scope},
            success: function (response) {
                const current = document.getElementById(MOSAIC_MONITORS_EDITOR_ID);
                const fragment = _asFragment(response);
                const newEditor = fragment.querySelector("[data-mosaic-editor]");
                if (current === null || newEditor === null) {
                    displayMessage("These Monitors could not be opened.", "errorMessage");
                    done();
                    return;
                }
                current.replaceWith(fragment);
                if (isReadOnly) {
                    _lockMosaicForm(newEditor.querySelector("form"));
                }
                _typesetMosaic(newEditor);
                if (typeof setupMenuEvents === "function") {
                    setupMenuEvents();
                }
                done();
            },
            error: function () {
                displayMessage("These Monitors could not be opened.", "errorMessage");
                done();
            }
        });
    });
}

/**
 * Move on from the Monitors editor to the closing step. Every section is applied as soon as it changes,
 * so this waits for the ones still on their way: the closing step reports what they configured.
 */
function mosaicMonitorsNext(actionsForm, url) {
    const formId = actionsForm.id;
    _queueMosaicRequest(function (done) {
        const current = document.getElementById(formId);
        if (current !== null) {
            mosaicSubmitTo(current, url);
        }
        done();
    });
}
