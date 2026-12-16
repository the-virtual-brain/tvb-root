function mountEditor({ model, controller, document: doc }) {
  const scope = panelScope();
  const element = panelElement(doc, 'ppw-editor-component', `<button class="ppw-editor-toggle" aria-expanded="false">Custom model editor</button>\n      <div class="ppw-editor-panel">
        <div class="ppw-editor-section">
          <div class="ppw-editor-section-title">State Variables</div>
          <table class="ppw-editor-table ppw-editor-state-table">
            <thead><tr><th>Name</th><th>Min</th><th>Max</th></tr></thead>
            <tbody></tbody>
          </table>
        </div>
        <div class="ppw-editor-section">
          <div class="ppw-editor-section-title">Parameters</div>
          <table class="ppw-editor-table ppw-editor-param-table">
            <thead><tr><th>Name</th><th>Default</th><th>Min</th><th>Max</th><th>Step</th></tr></thead>
            <tbody></tbody>
          </table>
        </div>
        <div class="ppw-editor-section">
          <div class="ppw-editor-section-title">Equations</div>
          <div class="ppw-editor-equations"></div>
        </div>
        <div class="ppw-editor-actions">
          <button class="ppw-btn-apply ppw-editor-apply">Apply</button>
          <button class="ppw-btn-copy ppw-editor-copy">Copy Spec</button>
        </div>
        <div class="ppw-editor-error"></div>
        <div class="ppw-editor-status"></div>
      </div>
`);

  const editorToggle = element.querySelector('.ppw-editor-toggle');
  const editorPanel = element.querySelector('.ppw-editor-panel');
  const editorStateTable = editorPanel.querySelector('.ppw-editor-state-table tbody');
  const editorParamTable = editorPanel.querySelector('.ppw-editor-param-table tbody');
  const editorEquationsDiv = editorPanel.querySelector('.ppw-editor-equations');
  const editorApplyBtn = editorPanel.querySelector('.ppw-editor-apply');
  const editorCopyBtn = editorPanel.querySelector('.ppw-editor-copy');
  const editorError = editorPanel.querySelector('.ppw-editor-error');
  const editorStatus = editorPanel.querySelector('.ppw-editor-status');
  let _editorOpen = false;
  let _editorDebounceTimer = null;
  let _editorRequestId = 0;
  let _editorState = "IDLE"; // IDLE | TYPING | PARSING | VALID | ERROR
  const EDITOR_DEBOUNCE_MS = 500;

  function _setEditorStatus(text) {
    editorStatus.textContent = text;
  }

  function _setEditorState(state) {
    _editorState = state;
    if (state === "IDLE") _setEditorStatus("");
    if (state === "TYPING") _setEditorStatus("Typing...");
    if (state === "PARSING") _setEditorStatus("Parsing...");
    if (state === "VALID") _setEditorStatus("Valid ✓");
    if (state === "ERROR") _setEditorStatus("Error ✗");
  }

  function _clearPerFieldErrors() {
    editorEquationsDiv.querySelectorAll(".ppw-ed-expr").forEach((ta) => {
      ta.classList.remove("ppw-error");
    });
  }

  function _markEquationError(name) {
    for (const div of editorEquationsDiv.querySelectorAll(".ppw-editor-equation")) {
      if (div.dataset.name === name) {
        const ta = div.querySelector(".ppw-ed-expr");
        if (ta) ta.classList.add("ppw-error");
        break;
      }
    }
  }

  function toggleEditor() {
    _editorOpen = !_editorOpen;
    editorPanel.classList.toggle("open", _editorOpen);
    if (_editorOpen) populateEditor();
  }

  function populateEditor() {
    const modelName = model.get("model_name");
    let spec;
    const rawSpec = model.get("model_spec");
    if (rawSpec && (modelName === "custom" || rawSpec.tvb_model_id >= 0)) {
      spec = rawSpec;
    } else {
      const def = MODELS[modelName] || MODELS.wilson_cowan;
      const stateNames = def.stateNames || [];
      const paramKeys = Object.keys(def.defaultParams || {});
      const paramInfo = def.paramInfo || {};
      const defaultLims = def.defaultLims || stateNames.map(() => [-1, 1]);
      spec = {
        name: modelName,
        state_vars: {},
        parameters: {},
        equations: {},
        display: def.display || [0, 1],
      };
      stateNames.forEach((name, i) => {
        const [lo, hi] = defaultLims[i] || [-1, 1];
        spec.state_vars[name] = { default: (lo + hi) / 2, range: [lo, hi] };
      });
      paramKeys.forEach((k) => {
        const [lo, hi, defVal] = paramInfo[k] || [-1, 1, 0];
        spec.parameters[k] = { default: defVal, range: [lo, hi], step: (hi - lo) / 500 };
      });
      stateNames.forEach((name) => {
        spec.equations[name] = "/* built-in model — equations not editable */";
      });
    }

    const svRows = [];
    for (const [name, info] of Object.entries(spec.state_vars || {})) {
      const [lo, hi] = info.range || [-1, 1];
      const tr = doc.createElement("tr");
      tr.dataset.name = name;
      const tdName = doc.createElement("td");
      tdName.textContent = name;
      const tdMin = doc.createElement("td");
      const inMin = doc.createElement("input");
      inMin.type = "number";
      inMin.className = "ppw-ed-svmin";
      inMin.value = String(lo);
      tdMin.append(inMin);
      const tdMax = doc.createElement("td");
      const inMax = doc.createElement("input");
      inMax.type = "number";
      inMax.className = "ppw-ed-svmax";
      inMax.value = String(hi);
      tdMax.append(inMax);
      tr.append(tdName, tdMin, tdMax);
      svRows.push(tr);
    }
    editorStateTable.replaceChildren(...svRows);

    const pRows = [];
    for (const [name, info] of Object.entries(spec.parameters || {})) {
      const [lo, hi] = info.range || [-1, 1];
      const step = info.step || (hi - lo) / 500;
      const tr = doc.createElement("tr");
      tr.dataset.name = name;
      const tdName = doc.createElement("td");
      tdName.textContent = name;
      const makeNumCell = (cls, val) => {
        const td = doc.createElement("td");
        const inp = doc.createElement("input");
        inp.type = "number";
        inp.className = cls;
        inp.value = String(val);
        td.append(inp);
        return td;
      };
      tr.append(
        tdName,
        makeNumCell("ppw-ed-pdef", info.default),
        makeNumCell("ppw-ed-pmin", lo),
        makeNumCell("ppw-ed-pmax", hi),
        makeNumCell("ppw-ed-pstep", step),
      );
      pRows.push(tr);
    }
    editorParamTable.replaceChildren(...pRows);

    const eqNodes = [];
    const eqEntries = Object.entries(spec.equations || {});
    if (eqEntries.length === 0 && spec.tvb_model_id >= 0) {
      for (const name of Object.keys(spec.state_vars || {})) {
        const note = `/* TVB compiled WASM model (${spec.tvb_model_name || modelName}) */`;
        const div = doc.createElement("div");
        div.className = "ppw-editor-equation";
        div.dataset.name = name;
        const label = doc.createElement("label");
        label.textContent = `d${name}/dt =`;
        const ta = doc.createElement("textarea");
        ta.className = "ppw-ed-expr";
        ta.readOnly = true;
        ta.value = note;
        div.append(label, ta);
        eqNodes.push(div);
      }
    } else {
      for (const [name, expr] of eqEntries) {
        const exprText = String(expr ?? "");
        const div = doc.createElement("div");
        div.className = "ppw-editor-equation";
        div.dataset.name = name;
        const label = doc.createElement("label");
        label.textContent = `d${name}/dt =`;
        const ta = doc.createElement("textarea");
        ta.className = "ppw-ed-expr";
        if (exprText.startsWith("/*")) ta.readOnly = true;
        ta.value = exprText;
        div.append(label, ta);
        eqNodes.push(div);
      }
    }
    editorEquationsDiv.replaceChildren(...eqNodes);

    _clearPerFieldErrors();
    _setEditorState("IDLE");

    // Input handling is delegated to this panel's lifecycle scope.
  }

  function onEditorInput() {
    _clearPerFieldErrors();
    _setEditorState("TYPING");
    editorError.classList.remove("visible");
    editorError.textContent = "";

    if (_editorDebounceTimer) scope.cancel(_editorDebounceTimer);
    _editorDebounceTimer = scope.later(() => {
      const thisRequestId = ++_editorRequestId;
      _tryAutoApply(thisRequestId);
    }, EDITOR_DEBOUNCE_MS);
  }

  function _tryAutoApply(requestId) {
    if (requestId !== _editorRequestId) return; // stale result rejection

    _setEditorState("PARSING");

    const spec = buildModelSpec();
    const { errors, equationErrors } = validateSpec(spec);

    if (requestId !== _editorRequestId) return;

    if (errors.length > 0) {
      _setEditorState("ERROR");
      equationErrors.forEach((name) => _markEquationError(name));
      editorError.textContent = errors.join("\n");
      editorError.classList.add("visible");
      return;
    }

    try {
      const entry = compileModelSpec(spec);
      if (!entry || !entry.f) throw new Error("No executable function");
    } catch (e) {
      _setEditorState("ERROR");
      editorError.textContent = `Compilation error: ${e.message || e}`;
      editorError.classList.add("visible");
      return;
    }

    if (requestId !== _editorRequestId) return;

    controller.applySpec(spec);
    _setEditorState("VALID");
  }

  function buildModelSpec() {
    const state_vars = {};
    editorStateTable.querySelectorAll("tr").forEach((tr) => {
      const name = tr.dataset.name;
      const lo = Number.parseFloat(tr.querySelector(".ppw-ed-svmin").value);
      const hi = Number.parseFloat(tr.querySelector(".ppw-ed-svmax").value);
      state_vars[name] = { default: (lo + hi) / 2, range: [lo, hi] };
    });

    const parameters = {};
    editorParamTable.querySelectorAll("tr").forEach((tr) => {
      const name = tr.dataset.name;
      const defVal = Number.parseFloat(tr.querySelector(".ppw-ed-pdef").value);
      const lo = Number.parseFloat(tr.querySelector(".ppw-ed-pmin").value);
      const hi = Number.parseFloat(tr.querySelector(".ppw-ed-pmax").value);
      const step = Number.parseFloat(tr.querySelector(".ppw-ed-pstep").value);
      parameters[name] = { default: defVal, range: [lo, hi], step };
    });

    const equations = {};
    editorEquationsDiv.querySelectorAll(".ppw-editor-equation").forEach((div) => {
      const name = div.dataset.name;
      const expr = div.querySelector(".ppw-ed-expr").value.trim();
      if (!expr.startsWith("/*")) equations[name] = expr;
    });

    const stateNamesList = Object.keys(state_vars);
    return {
      name: "custom",
      state_vars,
      parameters,
      equations,
      display: model.get('display') || (stateNamesList.length > 1 ? [0, 1] : [0]),
      integrator: model.get("integrator") || "rk4",
      noise_per_var: model.get("noise_enable") ? model.get("noise_sigma") : null,
    };
  }

  function validateSpec(spec) {
    const errors = [];
    const equationErrors = [];
    if (!Object.keys(spec.equations).length) errors.push('No editable equations. Load a custom model to edit its equations.');
    for (const [name, info] of Object.entries(spec.state_vars)) {
      if (!isSafeIdentifier(name)) errors.push(`State '${name}': invalid identifier name`);
      if (!info.range.every(Number.isFinite) || info.range[0] >= info.range[1]) errors.push(`State '${name}': use increasing finite bounds`);
    }
    for (const [name, info] of Object.entries(spec.parameters)) {
      if (!isSafeIdentifier(name)) errors.push(`Parameter '${name}': invalid identifier name`);
      if (![...info.range, info.default, info.step].every(Number.isFinite) || info.range[0] >= info.range[1] || info.default < info.range[0] || info.default > info.range[1] || info.step <= 0) errors.push(`Parameter '${name}': check bounds, default and positive step`);
    }
    for (const [name, exprStr] of Object.entries(spec.equations)) {
      try {
        nerdamer(exprStr);
      } catch (e) {
        errors.push(`Equation '${name}': ${e.message || "parse error"}`);
        equationErrors.push(name);
      }
    }
    return { errors, equationErrors };
  }

  function applyEditor() {
    // Manual apply — force immediate application regardless of debounce
    if (_editorDebounceTimer) scope.cancel(_editorDebounceTimer);
    _editorRequestId++;
    _tryAutoApply(_editorRequestId);
  }

  function copySpec() {
    const spec = buildModelSpec();
    const json = JSON.stringify(spec, null, 2);
    navigator.clipboard.writeText(json).then(() => {
      _setEditorStatus("Spec copied to clipboard!");
      scope.later(() => { if (_editorState === "IDLE") _setEditorStatus(""); }, 2000);
    }).catch(() => {
      _setEditorStatus("Failed to copy — see browser console");
      console.log(json);
    });
  }


  scope.on(editorPanel, 'input', event => {
    if (event.target.matches('input, textarea') && !event.target.readOnly) onEditorInput();
  });
  scope.on(editorToggle, 'click', () => { toggleEditor(); editorToggle.setAttribute('aria-expanded', String(_editorOpen)); });
  scope.on(editorApplyBtn, 'click', applyEditor);
  scope.on(editorCopyBtn, 'click', copySpec);
  scope.cleanup(() => { clearTimeout(_editorDebounceTimer); _editorRequestId++; });
  return mountedPanel(element, scope);
}
