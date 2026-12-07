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

/* global d3 */

(function (global) {
    "use strict";

    const PALETTE = [
        "#2563eb", "#d97706", "#059669", "#dc2626",
        "#7c3aed", "#0891b2", "#db2777", "#65a30d",
        "#ea580c", "#4f46e5"
    ];

    function el(tag, className, textContent) {
        const node = document.createElement(tag);
        if (className) {
            node.className = className;
        }
        if (textContent !== undefined && textContent !== null) {
            node.textContent = String(textContent);
        }
        return node;
    }

    function fmt(val, digits) {
        if (val === null || val === undefined || !isFinite(val)) {
            return "N/A";
        }
        const d = digits === undefined ? 3 : digits;
        const absV = Math.abs(val);
        if (absV > 0 && (absV < 1e-3 || absV >= 1e4)) {
            return Number(val).toExponential(2);
        }
        return Number(val).toFixed(d);
    }

    function addBadge(row, label, value, statusClass) {
        const badge = el("span", "sbi-badge" + (statusClass ? " " + statusClass : ""));
        const strong = el("strong", null, label + ": ");
        badge.appendChild(strong);
        badge.appendChild(document.createTextNode(String(value)));
        row.appendChild(badge);
    }

    function createTooltip(parent) {
        const tip = el("div", "sbi-tooltip");
        parent.appendChild(tip);
        return tip;
    }

    function showTooltip(tip, parent, event, lines) {
        tip.textContent = "";
        lines.forEach(function (line, idx) {
            if (idx > 0) {
                tip.appendChild(document.createElement("br"));
            }
            tip.appendChild(document.createTextNode(String(line)));
        });
        const rect = parent.getBoundingClientRect();
        const x = (event.clientX - rect.left) + 10;
        const y = (event.clientY - rect.top) - 10;
        tip.style.left = Math.max(4, Math.min(rect.width - 140, x)) + "px";
        tip.style.top = Math.max(4, y) + "px";
        tip.style.display = "block";
    }

    function hideTooltip(tip) {
        tip.style.display = "none";
    }

    function renderEmpty(container, message) {
        container.textContent = "";
        container.appendChild(el("div", "sbi-empty-state", message || "No data available."));
    }

    function appendResponsiveSvg(stage, w, h) {
        return d3.select(stage).append("svg")
            .attr("viewBox", "0 0 " + w + " " + h)
            .attr("preserveAspectRatio", "xMidYMid meet")
            .style("width", "100%")
            .style("max-width", w + "px")
            .style("height", "auto")
            .style("display", "block");
    }

    // -------------------------------------------------------------------------
    // 1. CDE Training Loss Visualizer (D3 v4)
    // -------------------------------------------------------------------------

    function mountLoss(container, payload) {
        if (!payload || !payload.has_data) {
            renderEmpty(container, payload && payload.empty_message);
            return;
        }
        container.textContent = "";

        let showMembers = true;
        const header = el("div", "sbi-viz-header");
        header.appendChild(el("h4", "sbi-viz-title", "CDE Training & Validation NLL"));
        const controls = el("div", "sbi-viz-controls");
        const memberLbl = el("label");
        const memberCb = document.createElement("input");
        memberCb.type = "checkbox";
        memberCb.checked = true;
        memberLbl.appendChild(memberCb);
        memberLbl.appendChild(document.createTextNode("Show Ensemble Members"));
        controls.appendChild(memberLbl);
        header.appendChild(controls);
        container.appendChild(header);

        const badges = el("div", "sbi-badge-row");
        addBadge(badges, "CDE", payload.estimator_kind);
        addBadge(badges, "Latent Dim", payload.latent_dim);
        addBadge(badges, "Params", payload.param_dim);
        addBadge(badges, "Features", payload.feature_dim);
        addBadge(badges, "Ensemble", payload.ensemble_size);
        addBadge(badges, "Backend", payload.backend_kind);
        if (payload.n_train !== null && payload.n_train !== undefined) {
            addBadge(badges, "N_train", payload.n_train);
        }
        if (payload.runtime_sec !== null && payload.runtime_sec !== undefined) {
            addBadge(badges, "Runtime", fmt(payload.runtime_sec, 2) + " s");
        }
        if (payload.best_epoch !== null && payload.best_epoch !== undefined) {
            addBadge(badges, "Best Epoch", payload.best_epoch, payload.early_stopped ? "status-pass" : null);
        }
        if (payload.early_stopped) {
            addBadge(badges, "Early Stop", "Active", "status-pass");
        }
        container.appendChild(badges);

        if (payload.param_names && payload.param_names.length > 0) {
            const pRow = el("div", "sbi-badge-row");
            addBadge(pRow, "Parameters", payload.param_names.join(", "));
            container.appendChild(pRow);
        }

        const stage = el("div", "sbi-chart-stage");
        container.appendChild(stage);
        const tooltip = createTooltip(stage);

        function draw() {
            stage.querySelectorAll("svg").forEach(function (n) { n.remove(); });
            const width = Math.max(460, Math.min(720, container.clientWidth ? container.clientWidth - 28 : 560));
            const height = 280;
            const margin = {top: 18, right: 20, bottom: 38, left: 56};
            const innerW = width - margin.left - margin.right;
            const innerH = height - margin.top - margin.bottom;

            const svg = appendResponsiveSvg(stage, width, height);
            const g = svg.append("g").attr("transform", "translate(" + margin.left + "," + margin.top + ")");

            const epochs = payload.epochs || [];
            const valEpochs = payload.val_epochs || [];
            const maxEpoch = Math.max(1, epochs.length ? epochs[epochs.length - 1] : valEpochs.length);

            const allVals = [];
            (payload.mean_train_curve || []).forEach(function (v) { if (v !== null) { allVals.push(v); } });
            (payload.mean_val_curve || []).forEach(function (v) { if (v !== null) { allVals.push(v); } });
            if (showMembers) {
                (payload.train_curves || []).forEach(function (c) {
                    c.forEach(function (v) { if (v !== null) { allVals.push(v); } });
                });
                (payload.val_curves || []).forEach(function (c) {
                    c.forEach(function (v) { if (v !== null) { allVals.push(v); } });
                });
            }
            const yMin = allVals.length ? d3.min(allVals) : 0;
            const yMax = allVals.length ? d3.max(allVals) : 1;
            const yPad = (yMax - yMin) > 1e-9 ? 0.08 * (yMax - yMin) : 0.5;

            const x = d3.scaleLinear().domain([1, maxEpoch]).range([0, innerW]);
            const y = d3.scaleLinear().domain([yMin - yPad, yMax + yPad]).range([innerH, 0]);

            g.append("g")
                .attr("class", "sbi-axis")
                .attr("transform", "translate(0," + innerH + ")")
                .call(d3.axisBottom(x).ticks(Math.min(10, maxEpoch)).tickFormat(d3.format("d")));

            g.append("g")
                .attr("class", "sbi-axis")
                .call(d3.axisLeft(y).ticks(6));

            svg.append("text")
                .attr("x", margin.left + innerW / 2)
                .attr("y", height - 6)
                .attr("text-anchor", "middle")
                .attr("font-size", "11px")
                .attr("fill", "#334155")
                .text("Epoch");

            svg.append("text")
                .attr("transform", "rotate(-90)")
                .attr("x", -(margin.top + innerH / 2))
                .attr("y", 14)
                .attr("text-anchor", "middle")
                .attr("font-size", "11px")
                .attr("fill", "#334155")
                .text("Negative Log-Likelihood (NLL)");

            const lineGen = d3.line()
                .defined(function (d) { return d.y !== null && isFinite(d.y); })
                .x(function (d) { return x(d.x); })
                .y(function (d) { return y(d.y); });

            function pairs(xs, ys) {
                const out = [];
                for (let i = 0; i < ys.length; i += 1) {
                    const ex = i < xs.length ? xs[i] : (i + 1);
                    out.push({x: ex, y: ys[i]});
                }
                return out;
            }

            if (showMembers) {
                (payload.train_curves || []).forEach(function (c) {
                    g.append("path")
                        .datum(pairs(epochs, c))
                        .attr("fill", "none")
                        .attr("stroke", "#2563eb")
                        .attr("stroke-opacity", 0.25)
                        .attr("stroke-width", 1.2)
                        .attr("d", lineGen);
                });
                (payload.val_curves || []).forEach(function (c) {
                    g.append("path")
                        .datum(pairs(valEpochs, c))
                        .attr("fill", "none")
                        .attr("stroke", "#d97706")
                        .attr("stroke-opacity", 0.28)
                        .attr("stroke-width", 1.2)
                        .attr("stroke-dasharray", "3,2")
                        .attr("d", lineGen);
                });
            }

            if (payload.mean_train_curve && payload.mean_train_curve.length) {
                g.append("path")
                    .datum(pairs(epochs, payload.mean_train_curve))
                    .attr("fill", "none")
                    .attr("stroke", "#1d4ed8")
                    .attr("stroke-width", 2.4)
                    .attr("d", lineGen);
            }
            if (payload.mean_val_curve && payload.mean_val_curve.length) {
                g.append("path")
                    .datum(pairs(valEpochs, payload.mean_val_curve))
                    .attr("fill", "none")
                    .attr("stroke", "#b45309")
                    .attr("stroke-width", 2.4)
                    .attr("d", lineGen);
            }

            if (payload.best_epoch !== null && payload.best_epoch !== undefined) {
                const bx = x(payload.best_epoch);
                g.append("line")
                    .attr("x1", bx).attr("x2", bx)
                    .attr("y1", 0).attr("y2", innerH)
                    .attr("stroke", "#16a34a")
                    .attr("stroke-width", 1.4)
                    .attr("stroke-dasharray", "4,3");
                if (payload.best_val_loss !== null && payload.best_val_loss !== undefined) {
                    g.append("circle")
                        .attr("cx", bx)
                        .attr("cy", y(payload.best_val_loss))
                        .attr("r", 4.5)
                        .attr("fill", "#16a34a")
                        .attr("stroke", "#fff")
                        .attr("stroke-width", 1.2);
                }
            }

            // Legend
            const legend = g.append("g").attr("transform", "translate(" + Math.max(10, innerW - 145) + ",4)");
            [
                {label: "Mean Train NLL", color: "#1d4ed8", dash: null},
                {label: "Mean Val NLL", color: "#b45309", dash: null},
                {label: "Best Epoch", color: "#16a34a", dash: "4,3"}
            ].forEach(function (item, idx) {
                const row = legend.append("g").attr("transform", "translate(0," + (idx * 15) + ")");
                row.append("line").attr("x1", 0).attr("x2", 18).attr("y1", 5).attr("y2", 5)
                    .attr("stroke", item.color).attr("stroke-width", 2)
                    .attr("stroke-dasharray", item.dash || "");
                row.append("text").attr("x", 24).attr("y", 8).attr("font-size", "10px")
                    .attr("fill", "#334155").text(item.label);
            });

            // Hover crosshair
            const hoverLine = g.append("line")
                .attr("y1", 0).attr("y2", innerH)
                .attr("stroke", "#64748b").attr("stroke-width", 1)
                .style("display", "none");

            g.append("rect")
                .attr("width", innerW)
                .attr("height", innerH)
                .attr("fill", "transparent")
                .on("mousemove", function () {
                    const coords = d3.mouse(this);
                    const ep = Math.max(1, Math.min(maxEpoch, Math.round(x.invert(coords[0]))));
                    hoverLine.attr("x1", x(ep)).attr("x2", x(ep)).style("display", null);
                    const trVal = (payload.mean_train_curve || [])[ep - 1];
                    const valIdx = valEpochs.indexOf(ep);
                    const vlVal = valIdx >= 0 ? (payload.mean_val_curve || [])[valIdx] : null;
                    const lines = ["Epoch: " + ep, "Train NLL: " + fmt(trVal, 4)];
                    if (vlVal !== null && vlVal !== undefined) {
                        lines.push("Val NLL: " + fmt(vlVal, 4));
                    }
                    showTooltip(tooltip, stage, d3.event, lines);
                })
                .on("mouseleave", function () {
                    hoverLine.style("display", "none");
                    hideTooltip(tooltip);
                });
        }

        memberCb.addEventListener("change", function () {
            showMembers = memberCb.checked;
            draw();
        });
        draw();
    }

    // -------------------------------------------------------------------------
    // 2. Interactive Canvas + D3 Pairplot & Predictive Summary
    // -------------------------------------------------------------------------

    function drawMarchingContours(ctx, gridObj, level, mapX, mapY, strokeStyle, lineWidth) {
        if (!gridObj || !gridObj.grid || level <= 0) {
            return;
        }
        const g = gridObj.grid;
        const ny = g.length;
        const nx = ny > 0 ? g[0].length : 0;
        const xe = gridObj.x_edges;
        const ye = gridObj.y_edges;
        if (ny < 2 || nx < 2) {
            return;
        }
        ctx.save();
        ctx.strokeStyle = strokeStyle;
        ctx.lineWidth = lineWidth;
        ctx.beginPath();

        function interp(a, b, va, vb) {
            const denom = vb - va;
            if (Math.abs(denom) < 1e-12) {
                return 0.5 * (a + b);
            }
            const t = Math.max(0.0, Math.min(1.0, (level - va) / denom));
            return a + t * (b - a);
        }

        for (let iy = 0; iy < ny - 1; iy += 1) {
            const y0 = 0.5 * (ye[iy] + ye[iy + 1]);
            const y1 = 0.5 * (ye[iy + 1] + ye[iy + 2]);
            for (let ix = 0; ix < nx - 1; ix += 1) {
                const x0 = 0.5 * (xe[ix] + xe[ix + 1]);
                const x1 = 0.5 * (xe[ix + 1] + xe[ix + 2]);
                const v00 = g[iy][ix];
                const v10 = g[iy][ix + 1];
                const v11 = g[iy + 1][ix + 1];
                const v01 = g[iy + 1][ix];

                const pts = [];
                if ((v00 >= level) !== (v10 >= level)) { pts.push([interp(x0, x1, v00, v10), y0]); }
                if ((v10 >= level) !== (v11 >= level)) { pts.push([x1, interp(y0, y1, v10, v11)]); }
                if ((v11 >= level) !== (v01 >= level)) { pts.push([interp(x1, x0, v11, v01), y1]); }
                if ((v01 >= level) !== (v00 >= level)) { pts.push([x0, interp(y1, y0, v01, v00)]); }
                if (pts.length >= 2) {
                    ctx.moveTo(mapX(pts[0][0]), mapY(pts[0][1]));
                    ctx.lineTo(mapX(pts[1][0]), mapY(pts[1][1]));
                    if (pts.length === 4) {
                        ctx.moveTo(mapX(pts[2][0]), mapY(pts[2][1]));
                        ctx.lineTo(mapX(pts[3][0]), mapY(pts[3][1]));
                    }
                }
            }
        }
        ctx.stroke();
        ctx.restore();
    }

    function mountPredictiveSummary(parentEl, ps) {
        if (!ps || !ps.n_features) {
            return;
        }
        const wrap = el("div", "sbi-cal-panel");
        wrap.style.marginTop = "10px";
        wrap.appendChild(el("h5", "sbi-cal-panel-title", "Posterior Predictive Summary (50% / 90% Ribbon & Observed)"));
        const stage = el("div", "sbi-chart-stage");
        wrap.appendChild(stage);
        const tip = createTooltip(stage);
        parentEl.appendChild(wrap);

        const n = ps.n_features;
        const width = Math.max(420, Math.min(760, n * 48 + 90));
        const height = 220;
        const margin = {top: 14, right: 20, bottom: 48, left: 48};
        const innerW = width - margin.left - margin.right;
        const innerH = height - margin.top - margin.bottom;

        const svg = appendResponsiveSvg(stage, width, height);
        const g = svg.append("g").attr("transform", "translate(" + margin.left + "," + margin.top + ")");

        const allVals = [];
        ["q05", "q95", "observed"].forEach(function (k) {
            (ps[k] || []).forEach(function (v) { if (v !== null && isFinite(v)) { allVals.push(v); } });
        });
        const yMin = allVals.length ? d3.min(allVals) : 0;
        const yMax = allVals.length ? d3.max(allVals) : 1;
        const yPad = (yMax - yMin) > 1e-9 ? 0.1 * (yMax - yMin) : 0.5;

        const featKeys = (ps.feature_names || []).map(function (_, i) { return String(i); });
        const x = d3.scaleBand().domain(featKeys).range([0, innerW]).padding(0.35);
        const y = d3.scaleLinear().domain([yMin - yPad, yMax + yPad]).range([innerH, 0]);

        g.append("g").attr("class", "sbi-axis").attr("transform", "translate(0," + innerH + ")")
            .call(d3.axisBottom(x).tickFormat(function (k) { return ps.feature_names[Number(k)] || ""; }))
            .selectAll("text")
            .attr("transform", "rotate(-25)")
            .style("text-anchor", "end");
        g.append("g").attr("class", "sbi-axis").call(d3.axisLeft(y).ticks(5));

        const bw = Math.max(8, x.bandwidth());
        for (let i = 0; i < n; i += 1) {
            const fname = ps.feature_names[i];
            const fKey = String(i);
            const cx = x(fKey) + bw / 2;
            const q05 = ps.q05[i];
            const q25 = ps.q25[i];
            const q50 = ps.q50[i];
            const q75 = ps.q75[i];
            const q95 = ps.q95[i];
            const obs = ps.observed ? ps.observed[i] : null;

            if (q05 !== null && q95 !== null) {
                g.append("line").attr("x1", cx).attr("x2", cx)
                    .attr("y1", y(q05)).attr("y2", y(q95))
                    .attr("stroke", "#60a5fa").attr("stroke-width", 2.2);
            }
            if (q25 !== null && q75 !== null) {
                const topY = y(Math.max(q25, q75));
                const botY = y(Math.min(q25, q75));
                g.append("rect")
                    .attr("x", x(fKey))
                    .attr("y", topY)
                    .attr("width", bw)
                    .attr("height", Math.max(2, botY - topY))
                    .attr("fill", "#2563eb")
                    .attr("fill-opacity", 0.35)
                    .attr("stroke", "#1d4ed8");
            }
            if (q50 !== null) {
                g.append("line").attr("x1", x(fKey)).attr("x2", x(fKey) + bw)
                    .attr("y1", y(q50)).attr("y2", y(q50))
                    .attr("stroke", "#1e3a8a").attr("stroke-width", 2);
            }
            if (obs !== null && obs !== undefined) {
                g.append("circle")
                    .attr("cx", cx)
                    .attr("cy", y(obs))
                    .attr("r", 4)
                    .attr("fill", "#dc2626")
                    .attr("stroke", "#fff");
            }
            g.append("rect")
                .attr("x", x(fKey)).attr("y", 0).attr("width", bw).attr("height", innerH)
                .attr("fill", "transparent")
                .on("mousemove", function () {
                    const lines = [
                        fname,
                        "90%: [" + fmt(q05, 3) + ", " + fmt(q95, 3) + "]",
                        "50%: [" + fmt(q25, 3) + ", " + fmt(q75, 3) + "]",
                        "Median: " + fmt(q50, 3)
                    ];
                    if (obs !== null && obs !== undefined) {
                        lines.push("Observed: " + fmt(obs, 3));
                    }
                    showTooltip(tip, stage, d3.event, lines);
                })
                .on("mouseleave", function () { hideTooltip(tip); });
        }
    }

    function mountPairplot(container, payload) {
        if (!payload || !payload.has_data) {
            renderEmpty(container, payload && payload.empty_message);
            return;
        }
        container.textContent = "";

        const state = {
            contours: true,
            scatter: true,
            prior: true,
            compare: Boolean(payload.has_compare),
            crosshairs: true
        };

        const header = el("div", "sbi-viz-header");
        header.appendChild(el("h4", "sbi-viz-title", "Amortized Posterior Pairplot"));
        const controls = el("div", "sbi-viz-controls");

        function addToggle(labelText, key, disabled) {
            const lbl = el("label");
            const cb = document.createElement("input");
            cb.type = "checkbox";
            cb.checked = Boolean(state[key]);
            cb.disabled = Boolean(disabled);
            cb.addEventListener("change", function () {
                state[key] = cb.checked;
                renderMatrix();
            });
            lbl.appendChild(cb);
            lbl.appendChild(document.createTextNode(labelText));
            controls.appendChild(lbl);
        }

        addToggle("Scatter", "scatter", false);
        addToggle("50%/90% Contours", "contours", false);
        addToggle("MAP/Mean", "crosshairs", false);
        if (payload.has_prior) {
            addToggle("Prior", "prior", false);
        }
        if (payload.has_compare) {
            addToggle("Compare Overlay", "compare", false);
        }
        header.appendChild(controls);
        container.appendChild(header);

        const badges = el("div", "sbi-badge-row");
        addBadge(badges, "Samples", payload.n_samples_total + " (" + payload.n_samples_displayed + " plotted)");
        addBadge(badges, "Dim", payload.param_dim);
        if (payload.has_compare) {
            addBadge(badges, "Overlay", "Active (" + payload.n_compare_total + " samples)", "status-pass");
        }
        container.appendChild(badges);

        const readout = el("div", "sbi-pairplot-readout", "Hover over any cell to inspect parameter coordinates and credible intervals.");
        container.appendChild(readout);

        if (payload.compare_warning) {
            container.appendChild(el("div", "sbi-inline-alert", payload.compare_warning));
        }

        const matrixWrap = el("div", "sbi-chart-stage");
        container.appendChild(matrixWrap);

        function renderMatrix() {
            matrixWrap.textContent = "";
            const dim = payload.param_dim;
            const availW = container.clientWidth ? container.clientWidth - 34 : 560;
            const cellSize = Math.max(78, Math.min(148, Math.floor((availW - (dim - 1) * 4) / Math.max(1, dim))));
            const pad = 16;
            const grid = el("div", "sbi-pairplot-matrix");
            grid.style.gridTemplateColumns = "repeat(" + dim + ", " + cellSize + "px)";
            matrixWrap.appendChild(grid);

            for (let row = 0; row < dim; row += 1) {
                for (let col = 0; col < dim; col += 1) {
                    if (col > row) {
                        grid.appendChild(el("div", "sbi-pairplot-cell is-empty"));
                        continue;
                    }
                    const cell = el("div", "sbi-pairplot-cell");
                    cell.style.width = cellSize + "px";
                    cell.style.height = cellSize + "px";
                    const canvas = document.createElement("canvas");
                    canvas.width = cellSize;
                    canvas.height = cellSize;
                    cell.appendChild(canvas);
                    grid.appendChild(cell);

                    const ctx = canvas.getContext("2d");
                    if (row === col) {
                        drawDiagonal(ctx, row, cellSize, pad, canvas);
                    } else {
                        drawOffDiagonal(ctx, row, col, cellSize, pad, canvas);
                    }
                }
            }
        }

        function drawDiagonal(ctx, d, size, pad, canvas) {
            const marg = payload.marginals[d];
            const sum = payload.summary[d];
            const cmpSum = payload.compare_summary ? payload.compare_summary[d] : null;
            const dom = marg.domain;
            const mapX = function (v) {
                return pad + ((v - dom[0]) / Math.max(1e-12, dom[1] - dom[0])) * (size - 2 * pad);
            };
            const allDens = []
                .concat(marg.kde || [])
                .concat(marg.hist_density || [])
                .concat(state.compare && marg.compare_kde ? marg.compare_kde : [])
                .concat(state.prior && marg.prior_pdf ? marg.prior_pdf : []);
            const maxY = Math.max(1e-6, d3.max(allDens) || 1.0);
            const mapY = function (v) {
                return (size - pad) - (v / (1.08 * maxY)) * (size - 2 * pad);
            };

            function redrawDiag(hoverVal) {
                ctx.clearRect(0, 0, size, size);
                // HPD 90% & 50% shaded bands
                if (sum.hpd90 && sum.hpd90[0] !== null) {
                    const x0 = mapX(sum.hpd90[0]);
                    const x1 = mapX(sum.hpd90[1]);
                    ctx.fillStyle = "rgba(37, 99, 235, 0.12)";
                    ctx.fillRect(x0, pad, Math.max(1, x1 - x0), size - 2 * pad);
                }
                if (sum.hpd50 && sum.hpd50[0] !== null) {
                    const x0 = mapX(sum.hpd50[0]);
                    const x1 = mapX(sum.hpd50[1]);
                    ctx.fillStyle = "rgba(37, 99, 235, 0.22)";
                    ctx.fillRect(x0, pad, Math.max(1, x1 - x0), size - 2 * pad);
                }

                // Histogram bars
                const edges = marg.hist_edges;
                const hd = marg.hist_density;
                ctx.fillStyle = "rgba(37, 99, 235, 0.25)";
                for (let b = 0; b < hd.length; b += 1) {
                    const bx0 = mapX(edges[b]);
                    const bx1 = mapX(edges[b + 1]);
                    const by = mapY(hd[b]);
                    ctx.fillRect(bx0, by, Math.max(1, bx1 - bx0 - 0.5), (size - pad) - by);
                }

                // Primary KDE
                ctx.strokeStyle = "#1d4ed8";
                ctx.lineWidth = 1.8;
                ctx.beginPath();
                marg.grid.forEach(function (gx, idx) {
                    const px = mapX(gx);
                    const py = mapY(marg.kde[idx]);
                    if (idx === 0) { ctx.moveTo(px, py); } else { ctx.lineTo(px, py); }
                });
                ctx.stroke();

                // Prior curve
                if (state.prior && marg.prior_pdf) {
                    ctx.save();
                    ctx.strokeStyle = "#475569";
                    ctx.setLineDash([4, 3]);
                    ctx.lineWidth = 1.4;
                    ctx.beginPath();
                    marg.grid.forEach(function (gx, idx) {
                        const px = mapX(gx);
                        const py = mapY(marg.prior_pdf[idx]);
                        if (idx === 0) { ctx.moveTo(px, py); } else { ctx.lineTo(px, py); }
                    });
                    ctx.stroke();
                    ctx.restore();
                }

                // Compare KDE
                if (state.compare && marg.compare_kde) {
                    ctx.strokeStyle = "#d97706";
                    ctx.lineWidth = 1.7;
                    ctx.beginPath();
                    marg.grid.forEach(function (gx, idx) {
                        const px = mapX(gx);
                        const py = mapY(marg.compare_kde[idx]);
                        if (idx === 0) { ctx.moveTo(px, py); } else { ctx.lineTo(px, py); }
                    });
                    ctx.stroke();
                }

                // MAP & Mean vertical markers
                if (state.crosshairs) {
                    if (sum.mean !== null) {
                        ctx.save();
                        ctx.strokeStyle = "#059669";
                        ctx.setLineDash([2, 2]);
                        ctx.beginPath();
                        ctx.moveTo(mapX(sum.mean), pad);
                        ctx.lineTo(mapX(sum.mean), size - pad);
                        ctx.stroke();
                        ctx.restore();
                    }
                    if (sum.map !== null) {
                        ctx.strokeStyle = "#dc2626";
                        ctx.lineWidth = 1.4;
                        ctx.beginPath();
                        ctx.moveTo(mapX(sum.map), pad);
                        ctx.lineTo(mapX(sum.map), size - pad);
                        ctx.stroke();
                    }
                }

                // Axis border & label
                ctx.strokeStyle = "#cbd5e1";
                ctx.lineWidth = 1;
                ctx.strokeRect(pad, pad, size - 2 * pad, size - 2 * pad);
                ctx.fillStyle = "#0f172a";
                ctx.font = "bold 10px sans-serif";
                ctx.fillText(sum.name, pad + 3, pad + 10);

                if (hoverVal !== undefined) {
                    const hx = mapX(hoverVal);
                    ctx.strokeStyle = "#0f172a";
                    ctx.lineWidth = 1;
                    ctx.beginPath();
                    ctx.moveTo(hx, pad);
                    ctx.lineTo(hx, size - pad);
                    ctx.stroke();
                }
            }

            redrawDiag();
            canvas.addEventListener("mousemove", function (evt) {
                const r = canvas.getBoundingClientRect();
                const cx = evt.clientX - r.left;
                const val = dom[0] + ((cx - pad) / Math.max(1, size - 2 * pad)) * (dom[1] - dom[0]);
                redrawDiag(val);
                let msg = sum.name + " = " + fmt(val, 3) +
                    " | MAP: " + fmt(sum.map, 3) +
                    " | Mean: " + fmt(sum.mean, 3) +
                    " | 90% HPD: [" + fmt(sum.hpd90[0], 3) + ", " + fmt(sum.hpd90[1], 3) + "]";
                if (state.compare && cmpSum) {
                    msg += " | Compare Mean: " + fmt(cmpSum.mean, 3);
                }
                readout.textContent = msg;
            });
            canvas.addEventListener("mouseleave", function () { redrawDiag(); });
        }

        function drawOffDiagonal(ctx, row, col, size, pad, canvas) {
            const xDom = payload.marginals[col].domain;
            const yDom = payload.marginals[row].domain;
            const xSum = payload.summary[col];
            const ySum = payload.summary[row];
            const mapX = function (v) {
                return pad + ((v - xDom[0]) / Math.max(1e-12, xDom[1] - xDom[0])) * (size - 2 * pad);
            };
            const mapY = function (v) {
                return (size - pad) - ((v - yDom[0]) / Math.max(1e-12, yDom[1] - yDom[0])) * (size - 2 * pad);
            };
            const contourObj = payload.contours ? payload.contours[row + "_" + col] : null;

            function redrawOff(hx, hy) {
                ctx.clearRect(0, 0, size, size);
                if (state.scatter) {
                    ctx.fillStyle = "rgba(37, 99, 235, 0.28)";
                    payload.samples.forEach(function (s) {
                        ctx.fillRect(mapX(s[col]) - 1, mapY(s[row]) - 1, 2, 2);
                    });
                    if (state.compare && payload.compare_samples) {
                        ctx.fillStyle = "rgba(217, 119, 6, 0.26)";
                        payload.compare_samples.forEach(function (s) {
                            ctx.fillRect(mapX(s[col]) - 1, mapY(s[row]) - 1, 2, 2);
                        });
                    }
                }
                if (state.contours && contourObj) {
                    drawMarchingContours(ctx, contourObj, contourObj.level90, mapX, mapY, "#1e40af", 1.2);
                    drawMarchingContours(ctx, contourObj, contourObj.level50, mapX, mapY, "#1d4ed8", 1.8);
                    if (state.compare && contourObj.compare_grid) {
                        const cmpGrid = {
                            x_edges: contourObj.x_edges,
                            y_edges: contourObj.y_edges,
                            grid: contourObj.compare_grid
                        };
                        drawMarchingContours(ctx, cmpGrid, contourObj.compare_level90, mapX, mapY, "#b45309", 1.2);
                        drawMarchingContours(ctx, cmpGrid, contourObj.compare_level50, mapX, mapY, "#d97706", 1.8);
                    }
                }
                if (state.crosshairs && xSum.map !== null && ySum.map !== null) {
                    const mx = mapX(xSum.map);
                    const my = mapY(ySum.map);
                    ctx.strokeStyle = "rgba(220, 38, 38, 0.7)";
                    ctx.lineWidth = 1;
                    ctx.beginPath();
                    ctx.moveTo(mx, pad); ctx.lineTo(mx, size - pad);
                    ctx.moveTo(pad, my); ctx.lineTo(size - pad, my);
                    ctx.stroke();
                    ctx.fillStyle = "#dc2626";
                    ctx.beginPath();
                    ctx.arc(mx, my, 3, 0, 2 * Math.PI);
                    ctx.fill();
                }

                ctx.strokeStyle = "#cbd5e1";
                ctx.lineWidth = 1;
                ctx.strokeRect(pad, pad, size - 2 * pad, size - 2 * pad);
                if (row === payload.param_dim - 1) {
                    ctx.fillStyle = "#334155";
                    ctx.font = "10px sans-serif";
                    ctx.fillText(xSum.name, pad + 2, size - 3);
                }
                if (col === 0) {
                    ctx.fillStyle = "#334155";
                    ctx.font = "10px sans-serif";
                    ctx.fillText(ySum.name, 2, pad + 9);
                }

                if (hx !== undefined && hy !== undefined) {
                    ctx.strokeStyle = "rgba(15, 23, 42, 0.75)";
                    ctx.lineWidth = 1;
                    ctx.beginPath();
                    ctx.moveTo(mapX(hx), pad); ctx.lineTo(mapX(hx), size - pad);
                    ctx.moveTo(pad, mapY(hy)); ctx.lineTo(size - pad, mapY(hy));
                    ctx.stroke();
                }
            }

            redrawOff();
            canvas.addEventListener("mousemove", function (evt) {
                const r = canvas.getBoundingClientRect();
                const cx = evt.clientX - r.left;
                const cy = evt.clientY - r.top;
                const vx = xDom[0] + ((cx - pad) / Math.max(1, size - 2 * pad)) * (xDom[1] - xDom[0]);
                const vy = yDom[0] + (((size - pad) - cy) / Math.max(1, size - 2 * pad)) * (yDom[1] - yDom[0]);
                redrawOff(vx, vy);
                readout.textContent = xSum.name + " = " + fmt(vx, 3) + ", " + ySum.name + " = " + fmt(vy, 3) +
                    " | MAP (" + fmt(xSum.map, 3) + ", " + fmt(ySum.map, 3) + ")";
            });
            canvas.addEventListener("mouseleave", function () { redrawOff(); });
        }

        renderMatrix();

        // Parameter Summary Table
        const tbl = el("table", "sbi-stats-table");
        const thead = document.createElement("thead");
        const hrow = document.createElement("tr");
        ["Parameter", "MAP", "Mean", "Std", "50% HPD", "90% HPD"].forEach(function (h) {
            hrow.appendChild(el("th", null, h));
        });
        thead.appendChild(hrow);
        tbl.appendChild(thead);
        const tbody = document.createElement("tbody");
        payload.summary.forEach(function (s) {
            const tr = document.createElement("tr");
            tr.appendChild(el("td", null, s.name));
            tr.appendChild(el("td", null, fmt(s.map, 4)));
            tr.appendChild(el("td", null, fmt(s.mean, 4)));
            tr.appendChild(el("td", null, fmt(s.std, 4)));
            tr.appendChild(el("td", null, "[" + fmt(s.hpd50[0], 3) + ", " + fmt(s.hpd50[1], 3) + "]"));
            tr.appendChild(el("td", null, "[" + fmt(s.hpd90[0], 3) + ", " + fmt(s.hpd90[1], 3) + "]"));
            tbody.appendChild(tr);
        });
        tbl.appendChild(tbody);
        const tblWrap = el("div", "sbi-table-scroll");
        tblWrap.appendChild(tbl);
        container.appendChild(tblWrap);

        if (payload.has_predictive_summary && payload.predictive_summary) {
            mountPredictiveSummary(container, payload.predictive_summary);
        }
    }

    // -------------------------------------------------------------------------
    // 3. 4-Panel Posterior Calibration Trust Dashboard (D3 v4)
    // -------------------------------------------------------------------------

    function mountCalibration(container, payload) {
        if (!payload || !payload.has_data) {
            renderEmpty(container, payload && payload.empty_message);
            return;
        }
        container.textContent = "";

        let ecdfDiffMode = false;
        let panel3Mode = "bars";

        const header = el("div", "sbi-viz-header");
        header.appendChild(el("h4", "sbi-viz-title", "Posterior Calibration Trust Dashboard"));
        const controls = el("div", "sbi-viz-controls");

        const ecdfBtn = el("button", null, "Toggle ECDF Diff");
        const p3Btn = el("button", null, "Toggle Shrinkage vs |z|");
        controls.appendChild(ecdfBtn);
        controls.appendChild(p3Btn);
        header.appendChild(controls);
        container.appendChild(header);

        const cardsMeta = payload.summary_cards || {};
        const statusCls = cardsMeta.overall_status === "PASS" ? "status-pass"
            : (cardsMeta.overall_status === "FAIL" ? "status-fail" : "status-warn");
        const badges = el("div", "sbi-badge-row");
        addBadge(badges, "Trust Status", cardsMeta.overall_status || "WARN", statusCls);
        addBadge(badges, "Calibration Cases", payload.n_calibration);
        addBadge(badges, "Posterior Draws", payload.n_posterior_samples);
        addBadge(badges, "Params", payload.param_dim);
        container.appendChild(badges);

        const grid = el("div", "sbi-cal-grid");
        const p1 = el("div", "sbi-cal-panel");
        const p2 = el("div", "sbi-cal-panel");
        const p3 = el("div", "sbi-cal-panel");
        const p4 = el("div", "sbi-cal-panel");
        grid.appendChild(p1);
        grid.appendChild(p2);
        grid.appendChild(p3);
        grid.appendChild(p4);
        container.appendChild(grid);

        function drawPanel1() {
            p1.textContent = "";
            p1.appendChild(el("h5", "sbi-cal-panel-title",
                ecdfDiffMode ? "1. SBC Rank ECDF Difference (vs 95% KS Band)" : "1. SBC Rank ECDF (vs 95% KS Band)"));
            const stage = el("div", "sbi-chart-stage");
            p1.appendChild(stage);
            const tip = createTooltip(stage);
            const ecdf = payload.sbc_ecdf;
            const w = 310, h = 210, m = {top: 12, right: 14, bottom: 32, left: 42};
            const iw = w - m.left - m.right, ih = h - m.top - m.bottom;
            const svg = appendResponsiveSvg(stage, w, h);
            const g = svg.append("g").attr("transform", "translate(" + m.left + "," + m.top + ")");

            const tGrid = ecdf.t_grid || [];
            const eps = ecdf.ks_epsilon_95 || 0.1;
            const yDomain = ecdfDiffMode ? [-Math.max(0.25, eps * 1.8), Math.max(0.25, eps * 1.8)] : [0, 1];
            const x = d3.scaleLinear().domain([0, 1]).range([0, iw]);
            const y = d3.scaleLinear().domain(yDomain).range([ih, 0]);

            g.append("g").attr("class", "sbi-axis").attr("transform", "translate(0," + ih + ")").call(d3.axisBottom(x).ticks(5));
            g.append("g").attr("class", "sbi-axis").call(d3.axisLeft(y).ticks(5));

            const bandData = tGrid.map(function (t, i) {
                return {
                    t: t,
                    lo: ecdfDiffMode ? (ecdf.band_low[i] - t) : ecdf.band_low[i],
                    hi: ecdfDiffMode ? (ecdf.band_high[i] - t) : ecdf.band_high[i]
                };
            });
            const area = d3.area()
                .x(function (d) { return x(d.t); })
                .y0(function (d) { return y(d.lo); })
                .y1(function (d) { return y(d.hi); });
            g.append("path").datum(bandData).attr("fill", "#cbd5e1").attr("fill-opacity", 0.5).attr("d", area);

            g.append("line")
                .attr("x1", x(0)).attr("x2", x(1))
                .attr("y1", y(ecdfDiffMode ? 0 : 0)).attr("y2", y(ecdfDiffMode ? 0 : 1))
                .attr("stroke", "#475569").attr("stroke-dasharray", "4,3");

            (ecdf.curves || []).forEach(function (curve, idx) {
                const color = PALETTE[idx % PALETTE.length];
                const pts = tGrid.map(function (t, i) {
                    return {t: t, v: ecdfDiffMode ? (curve.ecdf[i] - t) : curve.ecdf[i]};
                });
                const line = d3.line().x(function (d) { return x(d.t); }).y(function (d) { return y(d.v); });
                g.append("path").datum(pts).attr("fill", "none").attr("stroke", color).attr("stroke-width", 1.8).attr("d", line)
                    .on("mousemove", function () {
                        showTooltip(tip, stage, d3.event, [curve.name, "KS p = " + fmt(curve.ks_p, 3)]);
                    })
                    .on("mouseleave", function () { hideTooltip(tip); });
            });
        }

        function drawPanel2() {
            p2.textContent = "";
            p2.appendChild(el("h5", "sbi-cal-panel-title", "2. Empirical Coverage & TARP vs Nominal Level"));
            const stage = el("div", "sbi-chart-stage");
            p2.appendChild(stage);
            const tip = createTooltip(stage);
            const cov = payload.coverage;
            const w = 310, h = 210, m = {top: 12, right: 14, bottom: 32, left: 42};
            const iw = w - m.left - m.right, ih = h - m.top - m.bottom;
            const svg = appendResponsiveSvg(stage, w, h);
            const g = svg.append("g").attr("transform", "translate(" + m.left + "," + m.top + ")");

            const x = d3.scaleLinear().domain([0, 1]).range([0, iw]);
            const y = d3.scaleLinear().domain([0, 1]).range([ih, 0]);
            g.append("g").attr("class", "sbi-axis").attr("transform", "translate(0," + ih + ")").call(d3.axisBottom(x).ticks(5));
            g.append("g").attr("class", "sbi-axis").call(d3.axisLeft(y).ticks(5));

            const nom = cov.nominal_grid || [];
            if (nom.length && cov.ci_low && cov.ci_high) {
                const band = nom.map(function (a, i) { return {a: a, lo: cov.ci_low[i], hi: cov.ci_high[i]}; });
                const area = d3.area().x(function (d) { return x(d.a); })
                    .y0(function (d) { return y(d.lo); }).y1(function (d) { return y(d.hi); });
                g.append("path").datum(band).attr("fill", "#cbd5e1").attr("fill-opacity", 0.45).attr("d", area);
            }
            g.append("line").attr("x1", x(0)).attr("x2", x(1)).attr("y1", y(0)).attr("y2", y(1))
                .attr("stroke", "#475569").attr("stroke-dasharray", "4,3");

            if (nom.length && cov.central_mean && cov.central_mean.length) {
                const pts = nom.map(function (a, i) { return {a: a, c: cov.central_mean[i]}; });
                const line = d3.line().x(function (d) { return x(d.a); }).y(function (d) { return y(d.c); });
                g.append("path").datum(pts).attr("fill", "none").attr("stroke", "#2563eb").attr("stroke-width", 2).attr("d", line);
            } else if (cov.stored_levels && cov.stored_levels.length && cov.stored_central_mean && cov.stored_central_mean.length) {
                const cPts = [];
                for (let i = 0; i < Math.min(cov.stored_levels.length, cov.stored_central_mean.length); i += 1) {
                    if (cov.stored_central_mean[i] !== null && isFinite(cov.stored_central_mean[i])) {
                        cPts.push({a: cov.stored_levels[i], c: cov.stored_central_mean[i]});
                    }
                }
                if (cPts.length) {
                    const cLine = d3.line().x(function (d) { return x(d.a); }).y(function (d) { return y(d.c); });
                    g.append("path").datum(cPts).attr("fill", "none").attr("stroke", "#2563eb").attr("stroke-width", 2).attr("d", cLine);
                }
            }

            if (cov.tarp_levels && cov.tarp_levels.length) {
                const tPts = [];
                for (let i = 0; i < cov.tarp_levels.length; i += 1) {
                    if (cov.tarp_coverage[i] !== null) {
                        tPts.push({a: cov.tarp_levels[i], c: cov.tarp_coverage[i]});
                    }
                }
                if (tPts.length) {
                    const tLine = d3.line().x(function (d) { return x(d.a); }).y(function (d) { return y(d.c); });
                    g.append("path").datum(tPts).attr("fill", "none").attr("stroke", "#dc2626").attr("stroke-width", 2).attr("d", tLine);
                    g.selectAll("circle.tarp-pt").data(tPts).enter().append("circle")
                        .attr("cx", function (d) { return x(d.a); })
                        .attr("cy", function (d) { return y(d.c); })
                        .attr("r", 4).attr("fill", "#dc2626").attr("stroke", "#fff")
                        .on("mousemove", function (d) {
                            showTooltip(tip, stage, d3.event, ["Joint HPD / TARP", "Nominal: " + fmt(d.a, 2), "Empirical: " + fmt(d.c, 3)]);
                        })
                        .on("mouseleave", function () { hideTooltip(tip); });
                }
            }

            const leg = g.append("g").attr("transform", "translate(8,6)");
            [{lbl: "Central Mean", c: "#2563eb"}, {lbl: "Joint HPD / TARP", c: "#dc2626"}].forEach(function (it, idx) {
                const r = leg.append("g").attr("transform", "translate(0," + (idx * 14) + ")");
                r.append("line").attr("x1", 0).attr("x2", 14).attr("y1", 5).attr("y2", 5).attr("stroke", it.c).attr("stroke-width", 2);
                r.append("text").attr("x", 18).attr("y", 8).attr("font-size", "10px").attr("fill", "#334155").text(it.lbl);
            });
        }

        function drawPanel3() {
            p3.textContent = "";
            p3.appendChild(el("h5", "sbi-cal-panel-title",
                panel3Mode === "bars" ? "3. Contraction (Shrinkage) & Recovery (R², NRMSE)" : "3. Shrinkage vs |Posterior z-score|"));
            const stage = el("div", "sbi-chart-stage");
            p3.appendChild(stage);
            const tip = createTooltip(stage);
            const cr = payload.contraction_recovery || {};
            const w = 310, h = 210, m = {top: 12, right: 14, bottom: 44, left: 42};
            const iw = w - m.left - m.right, ih = h - m.top - m.bottom;
            const svg = appendResponsiveSvg(stage, w, h);
            const g = svg.append("g").attr("transform", "translate(" + m.left + "," + m.top + ")");

            if (panel3Mode === "bars") {
                const rows = cr.per_param || [];
                const rowKeys = rows.map(function (_, i) { return String(i); });
                const x0 = d3.scaleBand().domain(rowKeys).range([0, iw]).padding(0.22);
                const metrics = ["mean_shrinkage", "r2", "nrmse"];
                const mLabels = {mean_shrinkage: "Shrinkage", r2: "R²", nrmse: "NRMSE"};
                const mColors = {mean_shrinkage: "#2563eb", r2: "#16a34a", nrmse: "#d97706"};
                const x1 = d3.scaleBand().domain(metrics).range([0, x0.bandwidth()]).padding(0.08);
                const yVals = [0, 1];
                rows.forEach(function (r) {
                    metrics.forEach(function (k) {
                        if (r[k] !== null && isFinite(r[k])) { yVals.push(r[k]); }
                    });
                });
                const y = d3.scaleLinear().domain([Math.min(0, d3.min(yVals)), Math.max(1.05, d3.max(yVals))]).range([ih, 0]);
                g.append("g").attr("class", "sbi-axis").attr("transform", "translate(0," + ih + ")")
                    .call(d3.axisBottom(x0).tickFormat(function (k) {
                        const row = rows[Number(k)];
                        return row ? row.name : "";
                    }))
                    .selectAll("text").attr("transform", "rotate(-20)").style("text-anchor", "end");
                g.append("g").attr("class", "sbi-axis").call(d3.axisLeft(y).ticks(5));

                rows.forEach(function (r, rIdx) {
                    const rowKey = String(rIdx);
                    metrics.forEach(function (k) {
                        const v = r[k];
                        if (v === null || !isFinite(v)) { return; }
                        const yTop = y(Math.max(0, v));
                        const yBot = y(Math.min(0, v));
                        g.append("rect")
                            .attr("x", x0(rowKey) + x1(k))
                            .attr("y", yTop)
                            .attr("width", Math.max(2, x1.bandwidth()))
                            .attr("height", Math.max(1, yBot - yTop))
                            .attr("fill", mColors[k])
                            .on("mousemove", function () {
                                showTooltip(tip, stage, d3.event, [r.name, mLabels[k] + ": " + fmt(v, 3)]);
                            })
                            .on("mouseleave", function () { hideTooltip(tip); });
                    });
                });
            } else {
                const pts = cr.scatter_points || [];
                const maxZ = Math.max(3.0, d3.max(pts, function (d) { return d.abs_z; }) || 3.0);
                const x = d3.scaleLinear().domain([Math.min(0, d3.min(pts, function (d) { return d.shrinkage; }) || 0), 1.05]).range([0, iw]);
                const y = d3.scaleLinear().domain([0, maxZ]).range([ih, 0]);
                g.append("g").attr("class", "sbi-axis").attr("transform", "translate(0," + ih + ")").call(d3.axisBottom(x).ticks(5));
                g.append("g").attr("class", "sbi-axis").call(d3.axisLeft(y).ticks(5));
                g.append("line").attr("x1", 0).attr("x2", iw).attr("y1", y(2.0)).attr("y2", y(2.0))
                    .attr("stroke", "#94a3b8").attr("stroke-dasharray", "3,3");
                g.selectAll("circle.sz-pt").data(pts).enter().append("circle")
                    .attr("cx", function (d) { return x(d.shrinkage); })
                    .attr("cy", function (d) { return y(d.abs_z); })
                    .attr("r", 2.8)
                    .attr("fill", function (d) { return PALETTE[d.param_idx % PALETTE.length]; })
                    .attr("fill-opacity", 0.65)
                    .on("mousemove", function (d) {
                        showTooltip(tip, stage, d3.event, [d.param_name, "Shrinkage: " + fmt(d.shrinkage, 3), "|z|: " + fmt(d.abs_z, 3)]);
                    })
                    .on("mouseleave", function () { hideTooltip(tip); });
            }
        }

        function drawPanel4() {
            p4.textContent = "";
            p4.appendChild(el("h5", "sbi-cal-panel-title", "4. Diagnostic Metric Summary & Thresholds"));
            const cardsWrap = el("div", "sbi-cards-grid");
            (cardsMeta.checks || []).forEach(function (chk) {
                const cls = chk.status === "pass" ? "is-pass" : (chk.status === "fail" ? "is-fail" : (chk.status === "warn" ? "is-warn" : ""));
                const card = el("div", "sbi-metric-card " + cls);
                card.appendChild(el("div", "sbi-metric-label", chk.label));
                card.appendChild(el("div", "sbi-metric-value", chk.value));
                card.appendChild(el("div", "sbi-metric-thresh", "Target: " + chk.threshold + " (" + String(chk.status).toUpperCase() + ")"));
                cardsWrap.appendChild(card);
            });
            p4.appendChild(cardsWrap);

            const tbl = el("table", "sbi-stats-table");
            const thead = document.createElement("thead");
            const hr = document.createElement("tr");
            ["Param", "Shrink", "|z| med", "R²", "NRMSE", "KS p"].forEach(function (h) { hr.appendChild(el("th", null, h)); });
            thead.appendChild(hr);
            tbl.appendChild(thead);
            const tb = document.createElement("tbody");
            ((payload.contraction_recovery || {}).per_param || []).forEach(function (row) {
                const tr = document.createElement("tr");
                tr.appendChild(el("td", null, row.name));
                tr.appendChild(el("td", null, fmt(row.mean_shrinkage, 2)));
                tr.appendChild(el("td", null, fmt(row.median_abs_z, 2)));
                tr.appendChild(el("td", null, fmt(row.r2, 2)));
                tr.appendChild(el("td", null, fmt(row.nrmse, 2)));
                tr.appendChild(el("td", null, fmt(row.ks_pvalue, 3)));
                tb.appendChild(tr);
            });
            tbl.appendChild(tb);
            const tblWrap = el("div", "sbi-table-scroll");
            tblWrap.appendChild(tbl);
            p4.appendChild(tblWrap);
        }

        ecdfBtn.addEventListener("click", function () {
            ecdfDiffMode = !ecdfDiffMode;
            drawPanel1();
        });
        p3Btn.addEventListener("click", function () {
            panel3Mode = panel3Mode === "bars" ? "scatter" : "bars";
            p3Btn.textContent = panel3Mode === "bars" ? "Toggle Shrinkage vs |z|" : "Toggle R² / NRMSE Bars";
            drawPanel3();
        });

        drawPanel1();
        drawPanel2();
        drawPanel3();
        drawPanel4();
    }

    // -------------------------------------------------------------------------
    // 4. Active Subspace Visualizer (D3 v4 Scree + Loading Heatmap)
    // -------------------------------------------------------------------------

    function mountSubspace(container, payload) {
        if (!payload || !payload.has_data) {
            renderEmpty(container, payload && payload.empty_message);
            return;
        }
        container.textContent = "";

        const header = el("div", "sbi-viz-header");
        header.appendChild(el("h4", "sbi-viz-title", "Active Subspace & Sensitivity Spectrum"));
        let logScale = false;
        const controls = el("div", "sbi-viz-controls");
        const scaleBtn = el("button", null, "Scale: Linear");
        controls.appendChild(scaleBtn);
        header.appendChild(controls);
        container.appendChild(header);

        if (!payload.has_active_subspace) {
            scaleBtn.disabled = true;
            if (payload.param_names && payload.param_names.length) {
                const b = el("div", "sbi-badge-row");
                addBadge(b, "Parameters", payload.param_names.join(", "));
                container.appendChild(b);
            }
            container.appendChild(el("div", "sbi-empty-state", payload.empty_message));
            return;
        }

        const badges = el("div", "sbi-badge-row");
        addBadge(badges, "Stiff Modes", payload.stiff_count, "status-pass");
        addBadge(badges, "Sloppy Modes", payload.sloppy_count);
        if (payload.condition_number !== null && payload.condition_number !== undefined) {
            addBadge(badges, "Cond. Number", fmt(payload.condition_number, 2));
        }
        if (payload.estimator_info) {
            addBadge(badges, "Estimator", payload.estimator_info.estimator_kind + " x" + payload.estimator_info.ensemble_size);
        }
        container.appendChild(badges);

        const grid = el("div", "sbi-subspace-grid");
        const leftPanel = el("div", "sbi-cal-panel");
        const rightPanel = el("div", "sbi-cal-panel");
        grid.appendChild(leftPanel);
        grid.appendChild(rightPanel);
        container.appendChild(grid);

        function drawSpectrum() {
            leftPanel.textContent = "";
            leftPanel.appendChild(el("h5", "sbi-cal-panel-title", "Eigenvalue Spectrum (Stiff vs Sloppy)"));
            const stage = el("div", "sbi-chart-stage");
            leftPanel.appendChild(stage);
            const tip = createTooltip(stage);

            const modes = payload.modes || [];
            const w = 310, h = 230, m = {top: 14, right: 38, bottom: 38, left: 50};
            const iw = w - m.left - m.right, ih = h - m.top - m.bottom;
            const svg = appendResponsiveSvg(stage, w, h);
            const g = svg.append("g").attr("transform", "translate(" + m.left + "," + m.top + ")");

            const x = d3.scaleBand().domain(modes.map(function (d) { return d.label; })).range([0, iw]).padding(0.25);
            const evs = modes.map(function (d) { return d.eigenvalue; });
            const maxEv = Math.max(1e-12, d3.max(evs) || 1.0);
            const posEvs = evs.filter(function (v) { return v > 0; });
            const minPos = posEvs.length ? Math.max(1e-12, d3.min(posEvs) * 0.5) : 1e-6;

            const y = logScale
                ? d3.scaleLog().domain([minPos, maxEv * 1.2]).range([ih, 0]).clamp(true)
                : d3.scaleLinear().domain([0, maxEv * 1.1]).range([ih, 0]);
            const yCum = d3.scaleLinear().domain([0, 1.05]).range([ih, 0]);

            g.append("g").attr("class", "sbi-axis").attr("transform", "translate(0," + ih + ")").call(d3.axisBottom(x));
            g.append("g").attr("class", "sbi-axis").call(d3.axisLeft(y).ticks(4));
            g.append("g").attr("class", "sbi-axis").attr("transform", "translate(" + iw + ",0)")
                .call(d3.axisRight(yCum).ticks(4).tickFormat(d3.format(".0%")));

            g.selectAll("rect.ev-bar").data(modes).enter().append("rect")
                .attr("x", function (d) { return x(d.label); })
                .attr("y", function (d) { return y(logScale ? Math.max(minPos, d.eigenvalue) : d.eigenvalue); })
                .attr("width", x.bandwidth())
                .attr("height", function (d) {
                    const yTop = y(logScale ? Math.max(minPos, d.eigenvalue) : d.eigenvalue);
                    return Math.max(1, ih - yTop);
                })
                .attr("fill", function (d) { return d.regime === "stiff" ? "#2563eb" : "#94a3b8"; })
                .on("mousemove", function (d) {
                    showTooltip(tip, stage, d3.event, [
                        d.label + " (" + d.regime + ")",
                        "Eigenvalue: " + fmt(d.eigenvalue, 4),
                        "Explained: " + fmt(d.variance_ratio * 100, 1) + "%"
                    ]);
                })
                .on("mouseleave", function () { hideTooltip(tip); });

            const cumLine = d3.line()
                .x(function (d) { return x(d.label) + x.bandwidth() / 2; })
                .y(function (d) { return yCum(d.cumulative_ratio); });
            g.append("path").datum(modes).attr("fill", "none").attr("stroke", "#dc2626").attr("stroke-width", 2).attr("d", cumLine);
        }

        function drawHeatmap() {
            rightPanel.textContent = "";
            rightPanel.appendChild(el("h5", "sbi-cal-panel-title", "Eigenvector Loadings & Parameter Activity"));
            const stage = el("div", "sbi-chart-stage");
            rightPanel.appendChild(stage);
            const tip = createTooltip(stage);

            const pnames = payload.param_names || [];
            const modes = payload.modes || [];
            const evecs = payload.eigenvectors || [];
            const act = payload.activity_scores || [];

            const maxLabelLen = pnames.reduce(function (best, name) {
                return Math.max(best, String(name || "").length);
            }, 6);
            const leftM = Math.min(180, Math.max(92, Math.ceil(maxLabelLen * 6.8 + 18)));
            const w = Math.max(320, leftM + 205), h = Math.max(210, pnames.length * 26 + 56);
            const m = {top: 14, right: 56, bottom: 32, left: leftM};
            const iw = w - m.left - m.right, ih = h - m.top - m.bottom;
            const svg = appendResponsiveSvg(stage, w, h);
            const g = svg.append("g").attr("transform", "translate(" + m.left + "," + m.top + ")");

            const heatW = Math.max(80, iw - 54);
            const pKeys = pnames.map(function (_, r) { return String(r); });
            const x = d3.scaleBand().domain(modes.map(function (d) { return d.label; })).range([0, heatW]).padding(0.05);
            const y = d3.scaleBand().domain(pKeys).range([0, ih]).padding(0.05);
            const color = d3.scaleLinear().domain([-1, 0, 1]).range(["#2563eb", "#f8fafc", "#dc2626"]);

            g.append("g").attr("class", "sbi-axis").attr("transform", "translate(0," + ih + ")").call(d3.axisBottom(x));
            g.append("g").attr("class", "sbi-axis")
                .call(d3.axisLeft(y).tickFormat(function (k) { return pnames[Number(k)] || ""; }));

            const cells = [];
            for (let r = 0; r < pnames.length; r += 1) {
                for (let c = 0; c < modes.length; c += 1) {
                    const val = (evecs[r] && evecs[r][c] !== undefined) ? evecs[r][c] : 0.0;
                    cells.push({paramIdx: r, param: pnames[r], mode: modes[c].label, loading: val, eigval: modes[c].eigenvalue});
                }
            }

            g.selectAll("rect.hm-cell").data(cells).enter().append("rect")
                .attr("x", function (d) { return x(d.mode); })
                .attr("y", function (d) { return y(String(d.paramIdx)); })
                .attr("width", x.bandwidth())
                .attr("height", y.bandwidth())
                .attr("fill", function (d) { return color(Math.max(-1, Math.min(1, d.loading))); })
                .attr("stroke", "#e2e8f0")
                .on("mousemove", function (d) {
                    showTooltip(tip, stage, d3.event, [d.param + " / " + d.mode, "Loading: " + fmt(d.loading, 3)]);
                })
                .on("mouseleave", function () { hideTooltip(tip); });

            // Activity score mini-bars on the right
            const actX = d3.scaleLinear().domain([0, Math.max(0.01, d3.max(act) || 1)]).range([0, 42]);
            pnames.forEach(function (_pname, idx) {
                const sc = act[idx] || 0;
                g.append("rect")
                    .attr("x", heatW + 10)
                    .attr("y", y(String(idx)) + y.bandwidth() * 0.2)
                    .attr("width", actX(sc))
                    .attr("height", y.bandwidth() * 0.6)
                    .attr("fill", "#059669");
            });
            g.append("text").attr("x", heatW + 10).attr("y", -2).attr("font-size", "9px").attr("fill", "#334155").text("Activity");
        }

        scaleBtn.addEventListener("click", function () {
            logScale = !logScale;
            scaleBtn.textContent = logScale ? "Scale: Log10" : "Scale: Linear";
            drawSpectrum();
        });

        drawSpectrum();
        drawHeatmap();
    }

    // -------------------------------------------------------------------------
    // Public registry
    // -------------------------------------------------------------------------

    function mountElement(container) {
        if (!container || container.getAttribute("data-sbi-mounted") === "1") {
            return;
        }
        const vizType = container.getAttribute("data-sbi-viz-type");
        const dataScript = document.getElementById(container.id + "-data");
        if (!vizType || !dataScript) {
            return;
        }
        let payload = null;
        try {
            payload = JSON.parse(dataScript.textContent || "{}");
        } catch (err) {
            renderEmpty(container, "Failed to parse visualizer payload: " + err.message);
            return;
        }
        container.setAttribute("data-sbi-mounted", "1");
        if (vizType === "loss") {
            mountLoss(container, payload);
        } else if (vizType === "pairplot") {
            mountPairplot(container, payload);
        } else if (vizType === "calibration") {
            mountCalibration(container, payload);
        } else if (vizType === "subspace") {
            mountSubspace(container, payload);
        }
    }

    function mountAll(root) {
        const scope = root || document;
        const nodes = scope.querySelectorAll ? scope.querySelectorAll(".sbi-viz-container[data-sbi-viz-type]") : [];
        nodes.forEach(mountElement);
    }

    global.TVB_SBI_VIZ = {
        mountAll: mountAll,
        mountElement: mountElement,
        mountLoss: mountLoss,
        mountPairplot: mountPairplot,
        mountCalibration: mountCalibration,
        mountSubspace: mountSubspace
    };
})(window);
