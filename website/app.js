"use strict";
const $ = (id) => document.getElementById(id);
const { models, systems } = JSON.parse($("data").textContent);
const publicSystems = systems.filter((s) => s.public);
const pressureCount = (items) => items.filter((s) => s.pressureEligible).length;
const selection = (scope) =>
  scope === "all" ? systems : scope === "public" ? publicSystems : systems.filter((s) => s.id === scope);
const docs = "https://github.com/mikolgawk/Finite-Temperature-MLIP-Benchmark/blob/main/docs/";
const labels = {
  combined: "Combined",
  rdf: "RDF",
  vdos: "VDOS",
  pressure: "Pressure",
  cost: "Cost",
  timed: "Timed",
  name: "Model",
  tier: "Tier",
};
const fullMetrics = ["combined", "rdf", "vdos", "pressure"];
const model = (id) => models.find((m) => m.id === id);
const systemName = (s) => `${s.label} · ${s.kelvin} K`;
const mean = (values) => (values.length ? values.reduce((a, b) => a + b, 0) / values.length : null);
const format = (n, dp = 2) =>
  n === null ? "—" : n.toLocaleString("en-US", { minimumFractionDigits: dp, maximumFractionDigits: dp });
const esc = (value) =>
  String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
const link = (m) => `<button class="model" data-model="${esc(m.id)}">${esc(m.name)}</button>`;
const selectOptions = (items) =>
  items.map(([id, name]) => `<option value="${esc(id)}">${esc(name)}</option>`).join("");
let sort = "combined",
  descending = false;
const tables = {};

// Use archived means at full coverage. For subsets, average only the selected systems.
function rowsFor(scope) {
  if (scope === "all") return models.map((m) => ({ ...m, total: systems.length }));
  const selected = selection(scope);
  return models.map((m) => {
    const runs = selected.map((s) => m.runs[s.id]);
    const costs = runs.map((r) => r.cost).filter((x) => x !== null);
    return {
      ...m,
      combined: null,
      pressure: null,
      rdf: mean(runs.map((r) => r.rdf)),
      vdos: mean(runs.map((r) => r.vdos)),
      cost: mean(costs),
      timed: costs.length,
      total: runs.length,
    };
  });
}

function drawRank() {
  const scope = $("scope").value;
  const full = scope === "all";
  const metrics = full ? fullMetrics : ["rdf", "vdos"];
  const columns = ["name", "tier", ...metrics, "cost", "timed"];
  if (!columns.includes(sort)) {
    sort = "rdf";
    descending = false;
  }
  const rankedBy = ["tier", "name"].includes(sort) ? metrics[0] : sort;
  $("mobile-metric").innerHTML = selectOptions([...metrics, "cost", "timed"].map((k) => [k, labels[k]]));
  $("mobile-metric").value = rankedBy;
  const rows = rowsFor(scope);
  for (const row of rows) {
    const value = row[rankedBy];
    row.rank =
      value === null
        ? null
        : 1 +
          rows.filter(
            (r) =>
              r[rankedBy] !== null && (rankedBy === "timed" ? r[rankedBy] > value : r[rankedBy] < value),
          ).length;
  }
  const query = $("query").value.toLowerCase().trim();
  const visible = rows.filter(
    (r) => (!$("tier").value || r.tier === Number($("tier").value)) && r.name.toLowerCase().includes(query),
  );
  visible.sort((a, b) => {
    const x = a[sort],
      y = b[sort];
    if (x === null || y === null) return Number(x === null) - Number(y === null);
    const diff = sort === "name" ? x.localeCompare(y) : x - y;
    return (descending ? -diff : diff) || a.name.localeCompare(b.name);
  });

  const single = systems.find((s) => s.id === scope);
  let message = "The combined error is the mean of the RDF, VDOS and pressure errors. Lower values are better.";
  if (!full) {
    const info = single
      ? `${single.group} · ${single.atoms} atoms · ${format(single.frames, 0)} reference frames. `
      : `${publicSystems.length} systems with reference trajectories on Zenodo. `;
    message = info + "Pressure and combined rankings require the full benchmark.";
    if (single && !single.public) message += " This system requires its original trajectory.";
    if (single && single.label === "Hydrogen") message += " An asterisk marks a 100% failure penalty.";
  }
  $("scope-note").textContent = message;
  const head = columns.map((k) => {
    const dir = sort === k ? ` aria-sort="${descending ? "descending" : "ascending"}"` : "";
    const arrow = sort === k ? `<span class="sort" aria-hidden="true">${descending ? "↓" : "↑"}</span>` : "";
    const unit = metrics.includes(k)
      ? "<small>(%)</small>"
      : k === "cost"
        ? "<small>µs/step/atom</small>"
        : k === "timed"
          ? "<small>systems</small>"
          : "";
    const align = k === "name" ? "left" : k === "tier" ? "center" : k === rankedBy ? "chosen" : "";
    return `<th scope="col" class="${align}"${dir}><button data-sort="${k}" title="Sort by ${labels[k]}">${labels[k]}${arrow}${unit}</button></th>`;
  });
  $("rank").tHead.innerHTML = `<tr><th class="rank" scope="col">Rank</th>${head.join("")}</tr>`;
  // Scale from zero across the cohort, even when a search hides some models.
  const maximum = Math.max(...rows.map((m) => m[rankedBy] ?? 0));
  $("rank").tBodies[0].innerHTML =
    visible
      .map((m) => {
        const width = maximum && m[rankedBy] !== null ? (100 * m[rankedBy]) / maximum : 0;
        const cells = [...metrics, "cost", "timed"].map((k) => {
          const value = k === "timed" ? `${m.timed}/${m.total}` : format(m[k], k === "cost" ? 1 : 2);
          const penalty = metrics.includes(k) && m.timed === 0 ? "*" : "";
          const bar = k === rankedBy ? ` class="chosen" style="--value:${width}%"` : "";
          return `<td${bar}>${value}${penalty}</td>`;
        });
        return `<tr><td class="rank">${m.rank ?? "—"}</td><th scope="row" class="left">${link(m)}</th>
      <td class="center"><span class="marker t${m.tier}">${m.tier}</span></td>${cells.join("")}</tr>`;
      })
      .join("") ||
    `<tr><td class="empty" colspan="${columns.length + 1}">No models match.<button class="text-btn" id="reset">Clear filters</button></td></tr>`;
  $("count").textContent =
    `${visible.length} of 17 models · Ranked by ${labels[rankedBy].toLowerCase()}${rankedBy === "timed" ? " systems" : rankedBy === "cost" ? "" : " error"}`;
  const names = { name: "model", cost: "us_per_step_per_atom", timed: "timed_systems", tier: "tier" };
  tables.rankings = [
    ["scope", "rank_by", "rank", ...columns.map((k) => names[k] || k + "_error_pct"), "selected_systems"],
    ...visible.map((m) => [scope, rankedBy, m.rank, ...columns.map((k) => m[k]), m.total]),
  ];
  $("download").disabled = visible.length === 0;
}

function drawSystems() {
  const a = model($("modelA").value),
    b = model($("modelB").value);
  const cols = ["rdf", "vdos", "cost"];
  $("pair-table").dataset.metric = $("pair-metric").value;
  tables.systems = [
    [
      "system",
      "temperature_K",
      "atoms",
      "reference_frames",
      "public",
      "model",
      "rdf_error_pct",
      "vdos_error_pct",
      "us_per_step_per_atom",
      "penalty",
    ],
  ];
  const body = systems.map((s) => {
    const x = a.runs[s.id],
      y = b.runs[s.id];
    for (const m of [a, b]) {
      const run = m.runs[s.id];
      tables.systems.push([
        s.id,
        s.kelvin,
        s.atoms,
        s.frames,
        s.public,
        m.name,
        run.rdf,
        run.vdos,
        run.cost,
        run.cost === null,
      ]);
    }
    function cell(r, other, k) {
      const best = r[k] !== null && other[k] !== null && r[k] < other[k];
      return `<td class="${k} ${best ? "best" : ""}">${format(r[k], k === "cost" ? 1 : 2)}${k !== "cost" && r.cost === null ? "*" : ""}</td>`;
    }
    return `<tr><th scope="row"><button class="model" data-system="${esc(s.id)}">${systemName(s)}</button><small>${s.group}</small><small class="mobile-meta">${s.atoms} atoms · ${s.public ? "Public" : "Original"}</small></th>
      <td>${s.atoms}</td><td>${s.public ? "Public" : "Original"}</td>${cols.map((k) => cell(x, y, k) + cell(y, x, k)).join("")}</tr>`;
  });
  $("pair-table").innerHTML =
    `<caption class="sr-only">Model A is ${esc(a.name)}. Model B is ${esc(b.name)}.</caption>
    <thead><tr><th rowspan="2">System</th><th rowspan="2">Atoms</th><th rowspan="2">Data</th>
    <th class="rdf" colspan="2">RDF (%)</th><th class="vdos" colspan="2">VDOS (%)</th><th class="cost" colspan="2">Cost (µs/step/atom)</th></tr>
    <tr>${cols.map((k) => `<th class="${k}" title="${esc(a.name)}">A</th><th class="${k}" title="${esc(b.name)}">B</th>`).join("")}</tr></thead>
    <tbody>${body.join("")}</tbody>`;
}

function explore(id) {
  if ($("modelB").value === id) $("modelB").value = $("modelA").value;
  $("modelA").value = id;
  drawSystems();
  $("systems").open = true;
  $("modelA").focus({ preventScroll: true });
  $("systems").scrollIntoView();
}

function showSystem(id) {
  $("tier").value = "";
  $("query").value = "";
  $("scope").value = id;
  sort = "rdf";
  descending = false;
  drawRank();
  $("scope").focus({ preventScroll: true });
  $("rankings").scrollIntoView();
}

// The frontier and the metric-specific timing populations come from the paper.
function drawGraph() {
  const k = $("metric").value,
    cost = k === "pressure" ? "pressureCost" : "cost";
  const ordered = [...models].sort((a, b) => a[cost] - b[cost]);
  const front = ordered.filter((m) => m.front[k]);
  const x = (v) => 70 + (Math.log(v / 90) / Math.log(3000 / 90)) * 635;
  const step = k === "pressure" ? 10 : k === "combined" ? 5 : k === "rdf" ? 4 : 5;
  const low = Math.floor((Math.min(...models.map((m) => m[k])) - 1) / step) * step;
  const high = Math.ceil((Math.max(...models.map((m) => m[k])) + 1) / step) * step;
  const y = (v) => 351 - ((v - low) / (high - low)) * 301;
  const grid = [];
  for (let t = low; t <= high; t += step) {
    grid.push(`<path d="M70 ${y(t)}H705"/><text x="58" y="${y(t) + 5}" text-anchor="end">${t}</text>`);
  }
  for (const t of [100, 200, 500, 1000, 2000, 3000]) {
    grid.push(
      `<path d="M${x(t)} 50V351"/><text x="${x(t)}" y="377" text-anchor="middle">${format(t, 0)}</text>`,
    );
  }
  const dots = ordered.map((m) => {
    const number = front.indexOf(m) + 1;
    const desc = `${esc(m.name)} · Tier ${m.tier} · ${format(m[k])}% · ${format(m[cost], 1)} µs/step/atom`;
    return `<g class="t${m.tier}" transform="translate(${x(m[cost])} ${y(m[k])})">
      <circle class="dot" tabindex="0" role="button" aria-label="${desc}" data-point="${esc(m.id)}" r="${number ? 10 : 7}"><title>${desc}</title></circle>
      ${number ? `<text y="4.5" text-anchor="middle" style="pointer-events:none" font-weight="700" font-size="13" fill="var(--tier-ink)">${number}</text>` : ""}</g>`;
  });
  const path = front
    .map((m, i) => (i ? `H${x(m[cost])}V${y(m[k])}` : `M${x(m[cost])} ${y(m[k])}`))
    .join("");
  $("graph").innerHTML =
    `<svg viewBox="0 0 758 436" role="group" aria-label="${labels[k]} error against cost. Select a model for system results." font-size="15">
    <text x="70" y="23" fill="var(--ink)" font-weight="600">${labels[k]} error (%)</text>
    <g fill="var(--secondary)">${grid.join("").replaceAll("<path ", '<path stroke="var(--line)" ')}</g>
    <path d="M70 50V351H705" stroke="var(--secondary)" fill="none"/>
    <text x="388" y="414" fill="var(--ink)" text-anchor="middle">Cost (µs/step/atom, log scale)</text>
    <path d="${path}" stroke="var(--accent)" stroke-width="1.7" stroke-dasharray="5 3" fill="none"/>${dots.join("")}</svg>`;
  $("frontier").innerHTML = front
    .map(
      (m, i) =>
        `<button class="model" data-model="${esc(m.id)}"><span class="marker t${m.tier}">${i + 1}</span><span class="model-name">${esc(m.name)}</span></button>`,
    )
    .join("");
  function highlight(id) {
    const m = model(id);
    $("hover").innerHTML =
      `<strong>${esc(m.name)} (Tier ${m.tier})</strong><br>${format(m[k])}% error<br>${format(m[cost], 1)} µs/step/atom`;
    for (const el of $("graph").querySelectorAll("[data-point]"))
      el.classList.toggle("active", id === el.dataset.point);
  }
  for (const el of document.querySelectorAll("[data-point],#frontier button")) {
    const id = el.dataset.point || el.dataset.model;
    el.onfocus = el.onpointerenter = () => highlight(id);
    if (el.dataset.point) {
      el.onclick = () => explore(id);
      el.onkeydown = (e) => {
        if (["Enter", " "].includes(e.key)) {
          e.preventDefault();
          explore(id);
        }
      };
    }
  }
  highlight(front.at(-1).id);
  $("chart-note").textContent =
    "Select a point to compare the model across systems. " +
    (k === "pressure"
      ? "Pressure errors cover 12 systems. Timing excludes Pt/water and includes successful CuAu runs."
      : "Cost averages completed, stable simulations only.");
  tables.plot = [
    ["model", "tier", k + "_error_pct", "us_per_step_per_atom", "pareto_front"],
    ...ordered.map((m) => [m.name, m.tier, m[k], m[cost], m.front[k]]),
  ];
}

function generateCommand() {
  const loaders = {
    ase: "my_model.py",
    torchsim: "my_torchsim.py --backend torchsim",
    mace: "mace --checkpoint trained.model --auto-env",
    chgnet: "chgnet --checkpoint trainer.pth.tar --auto-env",
    mattersim: "mattersim --checkpoint trained.pth --auto-env",
    demo: "chgnet --auto-env",
  };
  const loader = $("loader").value;
  const target = $("target").value;
  const selected = selection(target);
  const originals = selected.filter((s) => !s.public);
  const count = selected.length;
  const name = count === 1 ? "my-model" : "my-model-" + target;
  const custom = ["ase", "torchsim"].includes(loader);
  const setup = custom
    ? "Activate your model environment and install the benchmark dependencies. " +
      (loader === "ase"
        ? "Define make_calculator() in my_model.py."
        : "Define make_model() in my_torchsim.py.")
    : "Install uv and use Python 3.10 or later. " +
      (loader === "demo"
        ? "The example uses pretrained CHGNet weights."
        : "Replace the example filename with your checkpoint path." +
          (loader === "mace" ? " For multihead MACE, add --head NAME to both commands." : ""));
  $("setup").textContent = setup;
  const first = selected[0];
  const download = "The first download from Zenodo is 242 MB.";
  if (target === "all") {
    $("run-info").textContent =
      `For all ${count} systems, provide the original high-pressure hydrogen trajectory. The benchmark downloads the other ${publicSystems.length} systems automatically. ` + download;
  } else if (target === "public") {
    $("run-info").textContent =
      `The benchmark downloads all ${count} public systems automatically. Only high-pressure hydrogen is excluded. ` + download;
  } else {
    $("run-info").textContent =
      `${first.label} at ${first.kelvin} K has ${first.atoms} atoms and ${format(first.frames, 0)} reference frames. ` +
      (first.public ? download : "This system requires its original trajectory.");
  }

  // --download-data without explicit keys silently omits unavailable systems.
  // Both the first-frame check and the scored run must request exactly the same set.
  const keys = (items) => items.map((s) => s.cliKey).join(" ");
  $("originals").hidden = !originals.length;
  $("import-data").textContent = originals.length
    ? `python3 benchmark.py --download-data --data-source "/path/to/ref-trajs" --system ${keys(originals)}`
    : "";
  const command = `${custom ? "python" : "python3"} benchmark.py --model ${loaders[loader]} --name ${name} --download-data`;
  $("check-title").textContent = count === 1 ? "Check the first frame" : `Check the first frame of all ${count} systems`;
  $("check").textContent = `${command} --check --system ${keys(selected)}`;
  $("ready").textContent = `Proceed to MD when the check reports ${count}/${count} systems ready.`;
  $("run").textContent = `${command} --compare --system ${keys(selected)}`;
  $("report-path").textContent = `results/${name}/comparison/report.html`;
  $("report-info").textContent = target === "all"
    ? `for RDF and VDOS rankings across all ${count} systems. Pressure and combined rankings also require stress predictions on all ${pressureCount(systems)} eligible systems.`
    : target === "public"
      ? `for RDF and VDOS rankings across ${count} systems. With stress predictions, you can also compare pressure on ${pressureCount(selected)} of the ${pressureCount(systems)} eligible systems.`
      : "for RDF and VDOS rankings on the selected system.";
}

function save(name, contents, type) {
  const url = URL.createObjectURL(new Blob([contents], { type }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

function events() {
  document.querySelectorAll("[data-doc]").forEach((a) => (a.href = docs + a.dataset.doc));
  // Follow section links even when the browser reuses the current document.
  window.addEventListener("hashchange", () => {
    const section = $(location.hash.slice(1));
    if (section?.matches("details")) section.open = true;
  });
  for (const section of document.querySelectorAll("details[id]")) {
    const hash = "#" + section.id;
    if (location.hash === hash) section.open = true;
    for (const anchor of document.querySelectorAll(`a[href="${hash}"]`)) {
      anchor.addEventListener("click", () => { section.open = true; });
    }
  }
  $("rank").tHead.onclick = (e) => {
    const button = e.target.closest("[data-sort]");
    if (!button) return;
    const key = button.dataset.sort;
    descending = sort === key ? !descending : key === "timed";
    sort = key;
    drawRank();
    $("rank").querySelector("[aria-sort] button").focus({ preventScroll: true });
  };
  $("scope").onchange = () => {
    sort = $("scope").value === "all" ? "combined" : "rdf";
    descending = false;
    drawRank();
  };
  $("tier").onchange = $("query").oninput = drawRank;
  $("metric").onchange = drawGraph;
  $("mobile-metric").onchange = () => {
    sort = $("mobile-metric").value;
    descending = sort === "timed";
    drawRank();
  };
  $("results").addEventListener("click", (e) => {
    const btn = e.target.closest("button");
    if (!btn) return;
    if (btn.dataset.model) explore(btn.dataset.model);
    if (btn.dataset.system) showSystem(btn.dataset.system);
    if (btn.id === "reset") {
      $("query").value = "";
      $("tier").value = "";
      drawRank();
      $("query").focus();
    }
  });
  for (const [pick, other] of [
    ["modelA", "modelB"],
    ["modelB", "modelA"],
  ]) {
    $(pick).onchange = () => {
      if ($(pick).value === $(other).value) $(other).value = models.find((m) => m.id !== $(pick).value).id;
      drawSystems();
    };
  }
  $("pair-metric").onchange = drawSystems;
  $("target").onchange = $("loader").onchange = generateCommand;
  for (const button of document.querySelectorAll("[data-copy]")) {
    const original = button.innerHTML;
    button.onclick = async () => {
      const code = $(button.dataset.copy);
      try {
        await navigator.clipboard.writeText(code.textContent);
        button.textContent = "Copied";
      } catch {
        const range = document.createRange();
        range.selectNodeContents(code);
        const selection = window.getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
        button.textContent = "Selected for copying";
      }
      button.disabled = true;
      setTimeout(() => {
        button.innerHTML = original;
        button.disabled = false;
      }, 1800);
    };
  }
  function download(view) {
    const encode = (v) => '"' + String(v ?? "").replaceAll('"', '""') + '"';
    const csv = tables[view].map((row) => row.map(encode).join(",")).join("\r\n") + "\r\n";
    save(`dyna-mat-${view}.csv`, csv, "text/csv;charset=utf-8");
  }
  $("download").onclick = () => download("rankings");
  $("download-plot").onclick = () => download("plot");
  $("download-systems").onclick = () => download("systems");
  $("json").onclick = () => save("dyna-mat.json", $("data").textContent, "application/json");
}

function init() {
  const choices = systems.map((s) => [s.id, systemName(s)]);
  $("scope").innerHTML =
    selectOptions([
      ["all", `All ${systems.length} systems`],
      ["public", `Public subset (${publicSystems.length})`],
    ]) +
    '<optgroup label="Individual systems">' +
    selectOptions(choices) +
    "</optgroup>";
  $("target").innerHTML =
    selectOptions([["public", `All ${publicSystems.length} public systems`], ["all", `All ${systems.length} benchmark systems`]]) +
    '<optgroup label="Individual systems">' +
    selectOptions(systems.map((s) => [s.id, systemName(s) + (s.public ? "" : " (original required)")])) +
    "</optgroup>";
  $("modelA").innerHTML = $("modelB").innerHTML = selectOptions(models.map((m) => [m.id, m.name]));
  $("modelB").value = models[1].id;
  events();
  drawRank();
  generateCommand();
  drawGraph();
  drawSystems();
}

init();
