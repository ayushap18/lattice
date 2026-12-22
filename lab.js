// One selection across the diagram, neuron fan and numeric matrix.
let pinned = null,
  sample = null,
  sampleVersion = "",
  pinVersion = 0;
const projectionKey = (i, p) => "layers." + i + ".mlp." + p + "_proj.weight";
async function readWeights(key, bounds, edits) {
  return new Float32Array(
    await (await api("matrix", { key, bounds, edits })).arrayBuffer(),
  );
}
async function loadSample(i) {
  const version = JSON.stringify([i, active()]);
  if (version === sampleVersion) return;
  sampleVersion = version;
  sample = null;
  try {
    const edges = {};
    await Promise.all(
      ["gate", "up", "down"].map(async (p) => {
        const down = p === "down",
          cols = down ? 9 : 7;
        const values = await readWeights(
          projectionKey(i, p),
          down ? [10, 16, 22, 30] : [22, 30, 10, 16],
          edits,
        );
        edges[p] = Array.from({ length: values.length / cols }, (_, r) =>
          values.slice(r * cols, (r + 1) * cols),
        );
      }),
    );
    if (version !== sampleVersion) return;
    const channels = { ids: [10, 11, 12, 13, 14, 15, 16] };
    sample = {
      layer: i,
      inputs: channels,
      neurons: { ids: [22, 23, 24, 25, 26, 27, 28, 29, 30] },
      outputs: channels,
      edges,
    };
    draw();
  } catch (e) {
    if (version === sampleVersion) {
      sampleVersion = "";
      err(e);
    }
  }
}
function pinWeight(k, r, c) {
  if (k !== key) select(k, true);
  selection = [r, r, c, c];
  pinned = { key: k, r, c };
  refreshPin();
  draw();
}
async function refreshPin() {
  const p = pinned,
    seq = ++pinVersion;
  $("quick").hidden = !p;
  if (!p) return;
  const { r, c, key: k } = p;
  $("referenceWeight").hidden = true;
  const input = $("quickValue"),
    range = $("quickRange");
  $("quickExpand").textContent =
    name(group(k)) + " · " + short(k).slice(4) + " [" + r + ", " + c + "] ↗";
  input.disabled = range.disabled = $("quickApply").disabled = true;
  input.value = "";
  try {
    const bounds = [r, r, c, c];
    const [[v], [original]] = await Promise.all([
      readWeights(k, bounds, edits),
      active().some((e) => e.key === k) ? readWeights(k, bounds, []) : [],
    ]);
    if (seq !== pinVersion) return;
    p.value = v;
    const reference = $("referenceWeight");
    reference.hidden = original == null || original === v;
    if (!reference.hidden) {
      reference.textContent = "Original " + number(original);
      reference.title = String(original);
    }
    input.disabled = range.disabled = $("quickApply").disabled = false;
    input.value = String(v);
    input.title = "BF16 · " + v;
    range.max = Math.max(0.05, 2 * Math.abs(v));
    range.min = -range.max;
    range.value = v;
  } catch (e) {
    if (seq === pinVersion) err(e);
  }
}
function commitPin() {
  const input = $("quickValue"),
    v = input.valueAsNumber;
  if (!pinned || input.disabled) return;
  if (!Number.isFinite(v) || !input.checkValidity())
    return toast("Enter a weight between −1000 and 1000.");
  if (roundedWeight(v) === pinned.value) {
    input.value = pinned.value;
    return;
  }
  const { r, c, key } = pinned;
  change([
    ...edits,
    { key, bounds: [r, r, c, c], value: v, on: true, op: "set" },
  ]);
}
$("quickRange").oninput = (e) =>
  ($("quickValue").value = roundedWeight(+e.target.value));
$("quickRange").onchange = commitPin;
$("quickValue").oninput = (e) => ($("quickRange").value = e.target.value);
$("quickValue").onkeydown = (e) => {
  if (e.key === "Enter") {
    e.stopPropagation();
    commitPin();
  }
};
$("quickApply").onclick = commitPin;
$("quickExpand").onclick = () => openFan(pinned.key, pinned.r, pinned.c);
$("quickUndo").onclick = () => $("undo").click();
$("quickClose").onclick = () => {
  pinned = null;
  refreshPin();
  draw();
};
$("railMatrix").onclick = () => mode(!view);
$("railHistory").onclick = () => $("history").click();
$("crumbLayer").onclick = () => $("collapse").click();
$("home").onclick = () => {
  $("space").click();
  fit();
};
$("tryEdit").onclick = () => {
  if (edits.length) $("collapse").click();
  else $("demo").click();
};
document.addEventListener("pointerdown", (e) => {
  if (!e.target.closest("#sidebar,#collapse,#crumbLayer"))
    document.querySelector("main").classList.remove("hideTree");
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape")
    document.querySelector("main").classList.remove("hideTree");
});
function updateLab() {
  $("crumbLayer").textContent =
    layer >= 0 && layer < 24 ? "Layer " + layer : name(layer);
  $("crumbKind").textContent = isMLP(key)
    ? "MLP"
    : short(key).startsWith("attn.")
      ? "Attention"
      : short(key);
  $("quickUndo").disabled = !past.length;
  $("tryEdit").textContent = edits.length
    ? "Manage edits ↗"
    : "Try a layer 14 edit ↗";
  loadSample(traceLayer());
  if (pinned?.key !== key) pinned = null;
  refreshPin();
  $("lab").classList.toggle("stale", !!last && last.edits !== edits);
}
function showPanel(panel) {
  $("lab").dataset.panel = panel;
  if (
    panel === "chat" &&
    traceJob &&
    traceJob === last?.baseline &&
    !controller
  ) {
    const pos = indexT;
    finishTrace(last);
    seek(pos);
  }

  for (const b of document.querySelectorAll("button[data-panel]"))
    b.setAttribute("aria-pressed", String(b.dataset.panel === panel));
  $("messages").scrollTop = 0;
}
for (const b of document.querySelectorAll("button[data-panel]"))
  b.onclick = () => showPanel(b.dataset.panel);
$("inspectPanel").append(
  $("connections"),
  $("guide"),
  $("phase"),
  $("deltaRms"),
  $("focusToken"),
  $("follow"),
);
$("inspectPanel").append(
  el(
    "p",
    "Drag to orbit. Shift-drag to pan. Scroll over a layer to see its neurons, or click a colored wire to edit its weight.",
    "tip",
  ),
);
$("tryEdit").title =
  "Zero the entire layer 14 down projection or manage existing edits";
showPanel("chat");
$("prompt").addEventListener("input", () => {
  if ($("lab").dataset.panel === "compare") showPanel("chat");
});
function describeRun(job) {
  $("lab").classList.toggle("stale", !!job && job.edits !== edits);
  const list = job?.edits.filter((e) => e.on) || [],
    e = list[0];
  $("compareTitle").replaceChildren();
  const longPrefix = !!job?.baseline && firstChange(job) > 16;
  $("messages").classList.toggle("unfold", longPrefix);
  $("moreText").textContent = longPrefix
    ? "Show excerpts"
    : "Show full replies";
  if (!e) return;
  const i = group(e.key);
  const size = info.tensors[e.key];
  const whole =
    e.bounds[0] === 0 &&
    e.bounds[1] === size.r - 1 &&
    e.bounds[2] === 0 &&
    e.bounds[3] === size.c - 1;
  const label =
    whole && isDown(e.key) && e.op === "zero"
      ? "Down projection zeroed"
      : short(e.key) + " · " + e.op + (e.op === "zero" ? "" : " " + e.value);
  $("compareTitle").append(
    el("span", i >= 0 && i < 24 ? "Layer " + i : name(i)),
    el("div", label + (list.length > 1 ? " +" + (list.length - 1) : "")),
  );
  $("compareTitle").title = job.prompt;
}
$("moreText").onclick = () => {
  $("moreText").textContent = $("messages").classList.toggle("unfold")
    ? "Show excerpts"
    : "Show full replies";
};
$("changeAt").onclick = () => {
  if (last?.baseline && !controller && firstChange(last) >= 0)
    seek(Math.max(0, last.frames.length - last.n + firstChange(last) - 1));
};
let shownFrame, shownLayer, shownJob, shownCount;
function syncRunPanel() {
  const item = frameAt(),
    i = traceLayer();
  if (
    item === shownFrame &&
    shownLayer === i &&
    shownJob === last &&
    shownCount === traceJob?.frames.length
  )
    return;
  shownFrame = item;
  shownLayer = i;
  shownJob = last;
  shownCount = traceJob?.frames.length;
  $("measure").replaceChildren();

  $("original").setAttribute(
    "aria-pressed",
    String(!!traceJob && traceJob === last?.baseline),
  );
  $("edited").setAttribute(
    "aria-pressed",
    String(!!traceJob && traceJob === last),
  );
  $("timeline").replaceChildren();
  $("inspectPanel").classList.toggle("empty", !item);
  if (!item) return;
  const count = Math.max(
    2,
    Math.min(7, Math.floor((canvas.clientWidth - 265) / 92)),
  );
  const outputStart =
    item[2] === "output"
      ? traceJob.frames.findIndex((t) => t[2] === "output")
      : 0;
  const start = Math.max(outputStart, indexT - count + 1);
  traceJob.frames.slice(start, indexT + 1).forEach((t, j) => {
    const b = btn(
      t[1].trim() || piece(t[1]),
      () => seek(start + j),
      start + j === indexT ? "selected" : "",
    );
    b.title = "Position " + (start + j + 1) + " · " + t[2] + " · ID " + t[0];
    $("timeline").append(b);
  });
  if (item[2] === "output" && traceJob.frames[indexT + 1]) {
    const t = traceJob.frames[indexT + 1],
      pos = indexT + 1;
    const b = btn(t[1].trim() || piece(t[1]), () => seek(pos));
    b.title = "Next token · ID " + t[0];
    $("timeline").append(b);
  }
  const selected = $("timeline").querySelector(".selected");
  if (selected)
    $("timeline").scrollLeft = Math.max(
      0,
      selected.offsetLeft -
        $("timeline").offsetLeft -
        $("timeline").clientWidth / 2,
    );
  if (!last?.baseline || !(traceJob === last || traceJob === last.baseline))
    return;
  const a = last.baseline.frames[indexT],
    b = last.frames[indexT];
  const table = el("table"),
    head = table.insertRow();
  for (const name of ["", "Original", "Edited"]) head.append(el("th", name));
  ["Attention", "MLP", "Output"].forEach((label, j) => {
    const row = table.insertRow();
    row.insertCell().textContent = label;
    for (const t of [a, b]) {
      const cell = row.insertCell(),
        v = t?.[3][i * 4 + j + 1];
      cell.textContent = v?.toFixed(5) ?? "—";
      cell.title = String(v ?? "No token");
    }
  });
  $("measure").append(
    el("h3", "Layer measurements"),
    table,
    el(
      "small",
      "L" +
        i +
        " · RMS at position " +
        (indexT + 1) +
        (indexT >= diverged
          ? " · different input sequences"
          : " · shared input"),
    ),
  );
}
