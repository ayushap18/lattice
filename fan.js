// The expanded layer uses the same 3D canvas. Each MLP neuron owns two
// incoming rows (gate, up) and one outgoing column (down).
let fanView = null,
  selectingFan = false,
  fanFetch = 0,
  fanRequest,
  fanObjects = [],
  fanScene;
const isMLP = (k) => k.includes(".mlp.");
const isDown = (k) => k.endsWith("mlp.down_proj.weight");
const fanSize = (k) => info.tensors[k][isDown(k) ? "c" : "r"];
const wireSize = (k) => info.tensors[k][isDown(k) ? "r" : "c"];
const fanCoord = (k, n, c) => (isDown(k) ? [c, n] : [n, c]);
const fanKeys = (k) =>
  isMLP(k)
    ? ["gate", "up", "down"].map(
        (s) => "layers." + group(k) + ".mlp." + s + "_proj.weight",
      )
    : [k];
const fanUnit = (k) =>
  isMLP(k) ? "Neuron" : fanSize(k) === 1 ? "Vector" : "Row";
const fanLabel = (k) => (isMLP(k) ? short(k).slice(4, -5) : short(k));
function enterLayer() {
  if (!info) return;
  const k =
    layer >= 0 && layer < 24
      ? key
      : "layers." + traceLayer() + ".mlp.down_proj.weight";
  let n = 0,
    c = 0;
  if (graph?.layer === group(k) && isMLP(k)) {
    const largest = (part) =>
      part.ids[
        part.values.reduce(
          (b, v, i) => (Math.abs(v) > Math.abs(part.values[b]) ? i : b),
          0,
        )
      ];
    n = largest(graph.neurons);
    c = largest(isDown(k) ? graph.outputs : graph.inputs);
  }
  openFan(k, ...fanCoord(k, n, c));
}
function openFan(k, row = 0, col = 0) {
  if (!info || group(k) < 0 || group(k) > 23) return;
  if (!fanView && !live && frameAt()) seek(indexT);
  if (view) mode(false);
  const prior = fanView;
  if (!prior && !matchMedia("(prefers-reduced-motion: reduce)").matches)
    canvas.animate([{ opacity: 0.25 }, { opacity: 1 }], {
      duration: 165,
      easing: "ease-out",
    });
  const n = isDown(k) ? col : row,
    c = isDown(k) ? row : col;
  const keys = fanKeys(k);
  if (n < 0 || n >= fanSize(k) || c < 0 || c >= wireSize(k))
    return toast("Connection outside this tensor.");
  fanView = {
    keys,
    n,
    c,
    values: null,
    input:
      keys.includes(k) && !isDown(k)
        ? k
        : keys.includes(prior?.input)
          ? prior.input
          : keys[$("branch").value === "up" ? 1 : 0],
    detail: prior?.detail ?? false,
    preview: null,
    turn: prior?.turn ?? 0.32,
    pitch: prior?.pitch ?? 0.16,
    entered: performance.now(),
    error: "",
  };
  $("viewer").classList.add("neurons");
  $("fanTop").hidden = $("fanBottom").hidden = $("weightDock").hidden = false;
  hideTip();
  document.querySelector("main").classList.remove("hideTree");
  if (!$("fanLayer").options.length)
    $("fanLayer").replaceChildren(
      ...info.types.map((_, i) => new Option("L" + i, i)),
    );
  $("fanLayer").value = group(k);
  $("fanTensor").replaceChildren(
    ...tensors(group(k)).map((z) => new Option(short(z), z)),
  );
  chooseWire(k, c);
  refreshFan();
}
function closeFan(redraw = true) {
  if (!fanView) return;
  ++fanFetch;
  fanRequest?.abort();
  fanView = null;
  fanObjects = [];
  fanScene = null;
  $("viewer").classList.remove("neurons");
  $("fanTop").hidden = $("fanBottom").hidden = $("weightDock").hidden = true;
  hideTip();
  fit();
  if (redraw) {
    if (isMLP(key)) pinWeight(key, selection[0], selection[2]);
    reading();
    overlay();
  }
}
function jumpFanLayer(i) {
  const k =
    tensors(i).find((z) => short(z) === short(key)) ||
    "layers." + i + ".mlp.down_proj.weight";
  openFan(
    k,
    ...fanCoord(
      k,
      Math.min(fanView.n, fanSize(k) - 1),
      Math.min(fanView.c, wireSize(k) - 1),
    ),
  );
}
function chooseWire(k, c) {
  const f = fanView;
  if (!f || !f.keys.includes(k)) return;
  f.c = clamp(c, 0, wireSize(k) - 1);
  if (!isDown(k)) f.input = k;
  if (k !== key) {
    selectingFan = true;
    try {
      select(k, true);
    } finally {
      selectingFan = false;
    }
  }
  const [r, j] = fanCoord(k, f.n, f.c);
  selection = [r, r, j, j];
  f.preview = null;
  $("fanTensor").value = k;
  $("neuronID").value = f.n;
  $("neuronID").max = fanSize(k) - 1;
  $("channelID").value = f.c;
  $("channelID").max = wireSize(k) - 1;
  $("prevNeuron").disabled = !f.n;
  $("nextNeuron").disabled = f.n >= fanSize(k) - 1;
  $("prevChannel").disabled = !f.c;
  $("nextChannel").disabled = f.c >= wireSize(k) - 1;
  $("fanTop").querySelector("label").textContent = isMLP(k) ? "N" : "R";
  $("fanBottom").querySelector("label").textContent = isDown(k) ? "R" : "C";
  $("fanAll").classList.toggle("active", !f.detail);
  $("fanValues").classList.toggle("active", f.detail);
  $("fanIn").disabled = f.detail;
  $("fanHint").textContent = f.detail
    ? "Scroll for more values"
    : "Click a dot or line to edit";
  $("edgeTitle").textContent = short(k) + " [" + r + ", " + j + "]";
  $("edgeType").textContent = info.tensors[k].dtype;
  $("edgeMath").hidden = $("calc").hidden;
  hideTip();
  syncEditor();
  draw();
}
function chooseNeuron(n) {
  const f = fanView;
  n = clamp(n, 0, fanSize(key) - 1);
  if (n === f.n) {
    $("neuronID").value = n;
    return;
  }
  f.n = n;
  f.values = null;
  chooseWire(key, f.c);
  refreshFan();
}
async function refreshFan() {
  const f = fanView;
  if (!f) return;
  const id = ++fanFetch,
    k = key,
    n = f.n;
  fanRequest?.abort();
  const abort = (fanRequest = new AbortController());
  f.error = "";
  f.pending = true;
  syncEditor();
  try {
    const reply = await api("fan", { key: k, index: n, edits }, abort.signal);
    const raw = new Float32Array(await reply.arrayBuffer());
    if (id !== fanFetch || fanView !== f) return;
    const values = {};
    let offset = 0;
    for (const z of f.keys) {
      const count = wireSize(z);
      const original = raw.subarray(offset, offset + count);
      const edited = raw.subarray(offset + count, offset + count * 2);
      offset += count * 2;
      let ss = 0;
      for (const x of edited) ss += x * x;
      values[z] = { original, edited, rms: Math.sqrt(ss / count) };
    }
    if (raw.length !== offset) throw Error("Incomplete weights");
    f.values = values;
    f.preview = null;
  } catch (e) {
    if (id !== fanFetch || e.name === "AbortError") return;
    f.error = e.message;
    f.values = null;
  } finally {
    if (id === fanFetch && f === fanView) {
      f.pending = false;
      syncEditor();
      draw();
    }
  }
}
function syncEditor() {
  const f = fanView,
    v = f.values?.[key],
    disabled = !v || !!f.pending;
  $("edgeUndo").disabled = !past.length;
  $("edgeRedo").disabled = !future.length;
  for (const id of [
    "directWeight",
    "scrubWeight",
    "zeroWeight",
    "commitWeight",
    "resetWeight",
  ])
    $(id).disabled = disabled;
  $("edgeReadout").classList.remove("preview");
  if (!v) {
    $("directWeight").value = "";
    $("edgeReadout").textContent = f.error || "Reading weights…";
    return;
  }
  const orig = v.original[f.c],
    val = v.edited[f.c],
    limit = Math.min(
      1000,
      Math.max(0.01, 4 * v.rms, 1.6 * Math.abs(val), 1.6 * Math.abs(orig)),
    );
  $("directWeight").value = String(val);
  const range = $("scrubWeight");
  range.max = limit;
  range.min = -limit;
  range.value = val;
  $("resetWeight").disabled = disabled || orig === val;
  $("edgeReadout").textContent = "Original " + orig + "  ·  Δ " + (val - orig);
}
function roundedWeight(value) {
  // Match storage precision for the preview. The backend confirms every edit.
  const a = new Float32Array([value]),
    b = new Uint32Array(a.buffer);
  if (info.tensors[key].dtype === "BF16")
    b[0] = (b[0] + 0x7fff + ((b[0] >>> 16) & 1)) & 0xffff0000;
  return a[0];
}
function previewWeight(value, fromRange) {
  const f = fanView;
  if (!f?.values || f.pending) return;
  if (!Number.isFinite(value) || Math.abs(value) > 1000) {
    f.preview = null;
    $("edgeReadout").textContent = "Use a value from −1000 through 1000.";
    draw();
    return;
  }
  f.preview = roundedWeight(value);
  if (fromRange) $("directWeight").value = String(f.preview);
  else $("scrubWeight").value = f.preview;
  $("edgeReadout").classList.add("preview");
  $("edgeReadout").textContent =
    "Preview " +
    f.preview +
    " · Δ " +
    (f.preview - f.values[key].original[f.c]);
  draw();
}
function applyWeight(value) {
  const f = fanView;
  if (!f?.values || f.pending) return;
  if (!Number.isFinite(value) || Math.abs(value) > 1000)
    return toast("Use a value from −1000 through 1000.");
  if (roundedWeight(value) === f.values[key].edited[f.c]) {
    f.preview = null;
    syncEditor();
    draw();
    return;
  }
  const [r, c] = fanCoord(key, f.n, f.c);
  change([...edits, { key, op: "set", bounds: [r, r, c, c], value, on: true }]);
}
function detailFan(on) {
  const f = fanView;
  f.detail = on;
  f.entered = performance.now();
  chooseWire(key, f.c);
}
function resetFanCamera() {
  frontView(false);
  fanView.turn = 0.32;
  fanView.pitch = 0.16;
  detailFan(false);
}
function fanOrbit(a, b) {
  if (!drag.startTurn) drag.startTurn = [fanView.turn, fanView.pitch];
  fanView.turn = clamp(drag.startTurn[0] + a * 0.004, -0.82, 0.82);
  fanView.pitch = clamp(drag.startTurn[1] + b * 0.003, -0.45, 0.45);
  draw();
}
function fanWheel(e) {
  const f = fanView;
  if (!fanScene || !e.deltaY || performance.now() - f.entered < 250) return;
  if (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) return;
  const obj = fanHit(e.offsetX, e.offsetY);
  if (
    e.offsetY < fanScene.rackBottom &&
    e.deltaY < 0 &&
    !f.detail &&
    obj?.neuron != null
  )
    chooseNeuron(obj.neuron);
  if (!f.detail) {
    if (e.deltaY > 0) return closeFan();
    if (obj?.wire) chooseWire(obj.wire, obj.c);
    detailFan(true);
  } else if (
    e.deltaY > 0 &&
    (e.ctrlKey ||
      e.offsetY < fanScene.rackBottom ||
      Math.abs(e.offsetX - W / 2) < W * 0.11)
  )
    detailFan(false);
  else {
    f.scroll = (f.scroll || 0) + e.deltaY;
    const inc = Math.trunc(f.scroll / 32);
    if (inc) {
      f.scroll -= inc * 32;
      chooseWire(key, f.c + inc);
    }
  }
}
$("fanLayer").onchange = (e) => jumpFanLayer(+e.target.value);
$("fanTensor").onchange = (e) => {
  const k = e.target.value,
    f = fanView;
  if (f.keys.includes(k)) chooseWire(k, f.c);
  else
    openFan(
      k,
      ...fanCoord(
        k,
        Math.min(f.n, fanSize(k) - 1),
        Math.min(f.c, wireSize(k) - 1),
      ),
    );
};
$("backLayers").onclick = () => closeFan();
$("fanOut").onclick = () => (fanView.detail ? detailFan(false) : closeFan());
$("fanIn").onclick = $("fanValues").onclick = () => detailFan(true);
$("fanAll").onclick = () => detailFan(false);
$("prevNeuron").onclick = () => chooseNeuron(fanView.n - 1);
$("nextNeuron").onclick = () => chooseNeuron(fanView.n + 1);
$("prevChannel").onclick = () => chooseWire(key, fanView.c - 1);
$("nextChannel").onclick = () => chooseWire(key, fanView.c + 1);
for (const [id, go] of [
  ["neuronID", chooseNeuron],
  ["channelID", (v) => chooseWire(key, v)],
]) {
  const input = $(id);
  input.onchange = () => go(Math.round(+input.value));
  input.onkeydown = (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      e.stopPropagation();
      input.onchange();
      input.select();
    }
  };
}
$("scrubWeight").oninput = (e) => previewWeight(+e.target.value, true);
$("scrubWeight").onchange = (e) => applyWeight(+e.target.value);
$("directWeight").oninput = (e) => previewWeight(e.target.valueAsNumber, false);
$("directWeight").onkeydown = (e) => {
  if (e.key === "Enter") {
    e.preventDefault();
    e.stopPropagation();
    applyWeight(e.target.valueAsNumber);
  }
  if (e.key === "Escape") {
    e.stopPropagation();
    fanView.preview = null;
    syncEditor();
    draw();
  }
};
$("commitWeight").onclick = () => applyWeight($("directWeight").valueAsNumber);
$("zeroWeight").onclick = () => applyWeight(0);
$("resetWeight").onclick = () =>
  applyWeight(fanView.values[key].original[fanView.c]);
$("edgeUndo").onclick = () => $("undo").click();
$("edgeRedo").onclick = () => $("redo").click();
$("edgeMath").onclick = () => $("calc").click();
$("fanHelp").onclick = () =>
  modal(
    "Edit weights in 3D",
    el("b", "Pick a neuron"),
    el(
      "p",
      "Each point in the top array is one neuron or projection row. Click it or enter its index. Drag to orbit. The 3D fan draws every connection of this selection. Mint is positive, coral is negative and gray is zero.",
    ),
    el("b", "Choose a connection"),
    el(
      "p",
      "For an MLP neuron, gate and up each read 1,024 input channels. Down writes to 1,024 outputs. Select Gate or Up to label that input branch. Click a point, line or number, or use the channel field. Choose Values to enlarge a range. Scroll over the numbers to browse, or scroll out at the center to return.",
    ),
    el("b", "Change the weight"),
    el(
      "p",
      "The field shows the exact effective weight. Enter a number and press Enter, or release the slider to apply. The checkpoint precision determines rounding. Live edits regenerates the last reply. Calculation uses the selected reply’s recorded inputs.",
    ),
    el(
      "p",
      "Use Layers or Escape to return. The matrix stays available for editing rectangles.",
      "tip",
    ),
  );

// Projected neuron array and weight fans. Vertex indices are stored in channel
// order, so picking a dot addresses a real coordinate even at overview scale.
const fanColor = (v) => (v === 0 ? "#8594a5" : v > 0 ? posColor : negColor);
const fanText = (v) =>
  v === 0 ? "0" : (v > 0 ? "+" : "") + Number(v.toPrecision(4));
function fanBall(p, r, col) {
  const [x, y] = p;
  const shine = g.createRadialGradient(
    x - r * 0.35,
    y - r * 0.44,
    0,
    x,
    y,
    r * 1.22,
  );
  shine.addColorStop(0, "#fcffff");
  shine.addColorStop(0.26, col);
  shine.addColorStop(1, "#0a1626");
  circle(g, p, r * 1.43, alpha(col, 0.09));
  circle(g, p, r, shine, alpha(col, 0.95), 0.95);
}
function fanRack(f, bottom) {
  const size = fanSize(key),
    mlp = isMLP(key),
    unit = fanUnit(key);
  const counts = f.keys.reduce((s, z) => s + wireSize(z), 0);
  textAt(
    fmt(size) + " " + (mlp ? "neurons" : size === 1 ? "scale vector" : "rows"),
    15,
    65,
    white,
    12,
    "left",
    sans,
    550,
  );
  textAt(
    fmt(counts) +
      " " +
      (counts === 1 ? "weight" : "weights") +
      " / " +
      unit.toLowerCase(),
    W - 15,
    65,
    quiet,
    11,
    "right",
    mono,
  );
  const wide = front ? W - 44 : W * 0.9 - Math.min(85, W * 0.115),
    ht = bottom - 90;
  const cols = Math.min(size, Math.ceil(Math.sqrt((size * wide) / (ht * 1.4))));
  const rows = Math.ceil(size / cols);
  const slant = front ? 0 : Math.min(66, W * 0.09) * Math.sin(f.turn * 1.9);
  const slope = front ? 0 : Math.min(35, ht * 0.38) * Math.sin(f.pitch * 1.6);
  const point = (u, v) => {
    const z = v - 0.5;
    const scale = front ? 1 : 1 / (1 - 0.146 * z);
    return [
      W * 0.5 + ((u - 0.5) * wide + z * slant) * scale,
      (bottom + 78) * 0.5 +
        ((ht - Math.abs(slope) * 0.7) * z - (u - 0.5) * slope) * scale * 0.92,
    ];
  };
  const corners = [point(0, 0), point(1, 0), point(1, 1), point(0, 1)];
  const back = front
    ? corners
    : corners.map(([x, y]) => [x + slant * 0.15, y + 7]);
  poly([corners[3], corners[2], back[2], back[3]], "#253240", "#436081", 0.7);
  poly([corners[1], back[1], back[2], corners[2]], "#253356", "#52618c", 0.65);
  poly(corners, "#162230", "#466b96", 0.9);
  const r = clamp(Math.min(wide / cols, ht / rows) * 0.305, 0.55, 2.8);
  const marks = new Uint8Array(size);
  for (const edit of active()) {
    if (!f.keys.includes(edit.key)) continue;
    const k = isDown(edit.key) ? 2 : 0;
    marks.fill(1, edit.bounds[k], edit.bounds[k + 1] + 1);
  }
  let selected;
  for (let j = 0; j < size; j++) {
    const v = (Math.floor(j / cols) + 0.5) / rows,
      p = point(((j % cols) + 0.5) / cols, v);
    const dot = {
      id: "neuron" + j,
      neuron: j,
      p,
      r: Math.max(4, r * 1.7),
      tip:
        unit +
        " " +
        j +
        (marks[j] ? " · Edited" : "") +
        "\nSelect to inspect " +
        fmt(counts) +
        " weights",
      action: () => chooseNeuron(j),
    };
    fanObjects.push(dot);
    if (j === f.n) selected = p;

    g.fillStyle = marks[j]
      ? negColor
      : v < 0.33
        ? "#487aa8"
        : v < 0.67
          ? "#6097cb"
          : "#88b5e8";
    g.fillRect(p[0] - r, p[1] - r, r * 2, r * 2);
  }
  // Crosshairs pinpoint the active neuron even on high-density projections.
  const u = ((f.n % cols) + 0.5) / cols,
    v = (Math.floor(f.n / cols) + 0.5) / rows;
  poly([point(0, v), point(1, v)], null, alpha(gold, 0.48), 1);
  poly([point(u, 0), point(u, 1)], null, alpha(gold, 0.48), 1);
  circle(g, selected, 9, "#ffca6440", gold, 0.8);
  circle(g, selected, 4.2, gold, "#fff1d1", 1.25);

  return selected;
}
function renderFan() {
  const f = fanView;
  ctx.clearRect(0, 0, pulse.width, pulse.height);
  fanObjects = [];
  targets = [];
  routes = [];
  const mlp = isMLP(key),
    small = W < 485;
  const rackBottom = clamp(H * 0.305, 123, 230);
  const top = rackBottom + 48,
    base = H - 62,
    mid = (top + base) / 2,
    h = base - top;
  const signed = front ? 0 : clamp(Math.sin(f.turn) * 0.08, -0.045, 0.045);
  const spread = clamp(h * 0.155, 22, 56);
  const cx = W * (mlp ? 0.564 : 0.732) + W * signed;
  const center = [cx, mid + (front ? 0 : h * f.pitch * 0.09)];
  const root = [W * 0.424 + W * signed * 0.43, mid];
  const gate = [root[0], mid - spread],
    up = [root[0], mid + spread];
  const gap = Math.min(W * 0.24, 125),
    half = clamp(W * 0.034, 8, 26);
  const left = gap + half,
    right = W - left;
  const leftEdge = mlp ? left : W * 0.302;
  const selected = fanRack(f, rackBottom);
  fanScene = {
    rackBottom,
    top,
    base,
    mid,
    h,
    center,
    gate,
    up,
    curves: [],
    objects: [],
    labels: [],
  };
  const color = mlp ? purple : blue;
  poly(
    [
      selected,
      [selected[0], rackBottom + 15],
      [cx, rackBottom + 15],
      [cx, center[1]],
    ],
    null,
    "#dcb57666",
    0.9,
  );
  const titleX = clamp(cx, 75, W - 75);
  const name = (mlp ? "N" : "R") + f.n;
  rect(titleX - 34, rackBottom + 6, 68, 20, 5, "#282217", "#8e7345");
  textAt(name, titleX, rackBottom + 16, gold, 12, "center", mono, 600);
  if (!f.values) {
    textAt(
      f.error || "Loading connections…",
      W * 0.5,
      mid,
      white,
      12,
      "center",
      sans,
      500,
      W - 26,
    );
    return;
  }
  const visibleCount = clamp(Math.floor(h / (small ? 36 : 38)), 3, 14);
  const indexAt = (k, c) =>
    k === key && c === f.c && f.preview != null
      ? f.preview
      : f.values[k].edited[c];
  const wireId = (k, c) => "wire" + k + "/" + c;
  function wire(k, c, p, points, v) {
    const [r, j] = fanCoord(k, f.n, c);
    const id = wireId(k, c);
    const obj = {
      id,
      p,
      r: f.detail ? 10 : 4.3,
      pts: points,
      wire: k,
      c,
      v,
      tip: () =>
        short(k) +
        " [" +
        r +
        ", " +
        j +
        "]\nWeight " +
        v +
        (f.values[k].original[c] !== v
          ? "\nOriginal " + f.values[k].original[c]
          : "") +
        "\nClick to edit",
      action: () => chooseWire(k, c),
    };
    fanScene.curves.push(obj);
    if (f.input === k || isDown(k)) fanObjects.push(obj);
    return obj;
  }
  function drawSide(k, x, anchor, sign, foreground) {
    const channels = wireSize(k),
      rms = f.values[k].rms || 0.01;
    const cols = Math.max(1, Math.ceil(Math.sqrt((channels * half * 2) / h)));
    const rows = Math.ceil(channels / cols);
    const layerTilt = front ? 0 : Math.sin(f.turn) * half * 1.35;
    const point = (u, v) => {
      const z = (u - 0.5) * half * 2;
      const scale = front ? 1 : 1 / (1 - (u - 0.5) * 0.13);
      return [
        x + z + (v - 0.5) * layerTilt,
        mid + (v - 0.5) * h * scale + (front ? 0 : z * (f.pitch - 0.75)),
      ];
    };
    const points = [point(0, 0), point(1, 0), point(1, 1), point(0, 1)];
    if (foreground && !f.detail) {
      const facing = sign > 0 ? blue : purple,
        offset = front ? points : points.map(([a, b]) => [a - 8, b - 5]);
      poly(offset, alpha(facing, 0.045), alpha(facing, 0.3), 1);
      poly(
        [offset[0], offset[1], points[1], points[0]],
        alpha(facing, 0.29),
        alpha(facing, 0.53),
        0.7,
      );
      poly(
        [offset[0], offset[3], points[3], points[0]],
        alpha(facing, 0.17),
        alpha(facing, 0.39),
        0.65,
      );
      poly(points, alpha(facing, 0.095), alpha(facing, 0.53), 0.9);
    }
    const count = Math.min(channels, visibleCount),
      start = clamp(f.c - Math.floor(count / 2), 0, channels - count);
    const pins = [],
      bins = new Map(),
      beads = [];
    const first = f.detail ? start : 0,
      end = f.detail ? start + count : channels;
    for (let c = first; c < end; c++) {
      const v = indexAt(k, c),
        amp = clamp(Math.abs(v) / (rms * 2.5), 0, 1);
      const p = f.detail
        ? [
            x + ((c - start - (count - 1) / 2) * layerTilt) / count,
            top + ((c - start + 0.5) * h) / count,
          ]
        : point(((c % cols) + 0.5) / cols, (Math.floor(c / cols) + 0.5) / rows);
      const pts =
        sign > 0
          ? bend(p, anchor, (p[1] - mid) * 0.07)
          : bend(anchor, p, (p[1] - mid) * 0.07);
      const link = wire(k, c, p, pts, v);
      const shade = fanColor(v);
      if (f.detail) {
        path(
          pts,
          alpha(shade, (0.32 + 0.53 * amp) * (foreground ? 1 : 0.48)),
          0.85 + amp * 1.9,
        );
      } else {
        const level = Math.floor(amp * 5);
        const code = shade + level;
        if (!bins.has(code))
          bins.set(code, { lines: new Path2D(), col: shade, strength: level });
        const lines = bins.get(code).lines;
        lines.moveTo(...pts[0]);
        lines.bezierCurveTo(...pts[1], ...pts[2], ...pts[3]);
      }
      if (foreground) {
        beads.push([p, shade, amp]);
        const group = f.detail ? c - start : Math.floor((c * count) / channels);
        const b = pins[group];
        if (!b || c === f.c || (b.c !== f.c && Math.abs(v) > Math.abs(b.v)))
          pins[group] = link;
      }
    }
    for (const { lines, col, strength } of bins.values()) {
      g.strokeStyle = alpha(
        col,
        (0.048 + strength * 0.024) *
          Math.min(1, 1000 / channels) *
          (foreground ? 1 : 0.65),
      );
      g.lineWidth = 0.52 + strength * 0.065;
      g.stroke(lines);
    }
    if (!foreground) return;
    const r = clamp((half / cols) * 0.62, 0.64, 1.6);
    for (const [p, shade, amp] of beads) {
      if (f.detail) fanBall(p, 4, shade);
      else {
        g.fillStyle = alpha(shade, 0.44 + amp * 0.56);
        g.fillRect(p[0] - r, p[1] - r, r * 2, r * 2);
      }
    }
    for (let j = 0; j < pins.length; j++) {
      const obj = pins[j];
      const y = top + ((j + 0.5) * h) / count;
      const start = sign > 0 ? (mlp ? 10 : 24) : W - gap + 14;
      const width = mlp ? gap - 26 : x - half - 50;
      const x1 = sign > 0 ? start + width : start;
      obj.box = [
        start,
        y - Math.min(17, h / count / 2),
        width,
        Math.min(34, h / count),
      ];
      const selected = obj.wire === key && obj.c === f.c;
      const shade = fanColor(obj.v);
      path(
        bend([x1, y], obj.p),
        alpha(selected ? gold : shade, selected ? 0.92 : 0.46),
        1,
      );
      if (!f.detail) path(obj.pts, alpha(shade, selected ? 0.9 : 0.44), 0.96);
      if (selected) {
        rect(
          start - 4,
          obj.box[1] + 1,
          width + 8,
          obj.box[3] - 2,
          4,
          "#302719",
          gold,
        );
      }
      const tx = sign > 0 ? start + 3 : start + width - 3,
        align = sign > 0 ? "left" : "right";
      textAt(
        (isDown(k) ? "R" : "C") + obj.c,
        tx,
        y - 6,
        selected ? gold : quiet,
        small ? 9 : 10,
        align,
        mono,
        400,
        width - 6,
      );
      textAt(
        fanText(obj.v),
        tx,
        y + 7,
        shade,
        small ? 10 : 11,
        align,
        mono,
        500,
        width - 6,
      );
      circle(g, obj.p, f.detail ? 4 : 2.7, shade, "#09141b");
      fanScene.labels.push(obj);
    }
    const caption = mlp
      ? sign > 0
        ? "Input · " + (k === f.keys[0] ? "Gate" : "Up")
        : "Output · Down"
      : "Inputs";
    textAt(
      caption,
      sign > 0 ? 13 : W - 13,
      rackBottom + 24,
      white,
      small ? 10 : 11,
      sign > 0 ? "left" : "right",
      sans,
      550,
    );
  }
  if (mlp) {
    const [gk, uk, dk] = f.keys;
    const second = f.input === gk ? uk : gk;
    drawSide(second, left, second === gk ? gate : up, 1, false);
    drawSide(f.input, left, f.input === gk ? gate : up, 1, true);
    drawSide(dk, right, center, -1, true);
    for (const [idx, p] of [
      [0, gate],
      [1, up],
    ]) {
      const k = f.keys[idx],
        highlight = k === f.input;
      const pts = bend(p, center);
      path(pts, alpha(purple, 0.22), 5);
      path(pts, alpha(purple, 0.88), 1.4);
      if (!idx && W > 490 && h > 170) {
        const [x, y] = along(pts, 0.52);
        rect(x - 17, y - 9, 34, 18, 4, "#292333", alpha(purple, 0.55));
        textAt("SiLU", x, y, purple, 10);
      }
      const size = clamp(W * 0.012, 4, 9);
      fanBall(p, size, highlight ? blue : purple);
      const label = idx ? "Up" : "Gate";
      textAt(
        label,
        p[0],
        p[1] + (idx ? 1 : -1) * (size + 10),
        highlight ? white : quiet,
        11,
        "center",
        sans,
        600,
      );
      fanObjects.push({
        id: label,
        p,
        r: 18,
        tip: label + " projection\nClick to label incoming weights",
        action: () => chooseWire(k, f.c),
      });
    }
  } else {
    drawSide(key, leftEdge, center, 1, true);
    textAt(
      fanLabel(key),
      center[0],
      mid + 30,
      white,
      11,
      "center",
      mono,
      400,
      W * 0.4,
    );
  }
  const show = fanScene.curves.filter((o) => o.wire === key && o.c === f.c);
  for (const link of show) {
    const col = gold;
    path(link.pts, "#050b14bd", 4.6);
    path(link.pts, col, 1.8);
    circle(g, link.p, 5, col, "#0e1724", 1.5);
  }
  fanBall(center, clamp(W * 0.02, 8, 16), color);
  if (mlp) textAt("×", ...center, "#160e2b", 14, "center", sans, 700);
  if (f.pending) textAt("Updating…", W / 2, base - 5, quiet, 11);
}
// Hover on the overlay, leaving the thousands of projected weights intact.
function highlightWire(found) {
  if (!pixel) return;
  ctx.setTransform(pixel, 0, 0, pixel, 0, 0);
  ctx.clearRect(0, 0, W, H);
  if (!found?.p) return;
  if (found.pts) {
    path(found.pts, "#08121aaa", 4, ctx);
    path(found.pts, white, 1.6, ctx);
  }
  circle(ctx, found.p, 4.3, white, "#63dfef", 1);
}
function fanHit(x, y) {
  if (!fanScene) return;
  for (const o of fanScene.labels) {
    const [a, b, w, h] = o.box;
    if (x >= a && x <= a + w && y >= b && y <= b + h) return o;
  }
  let obj = null,
    d = Infinity;
  for (const o of fanObjects) {
    if ((o.neuron != null) !== y < fanScene.rackBottom) continue;
    const delta = Math.hypot(x - o.p[0], y - o.p[1]);
    if (delta <= o.r && delta < d) {
      obj = o;
      d = delta;
    }
  }
  if (obj || y <= fanScene.rackBottom) return obj;
  let distance = 4;
  // All fan paths are monotone in x. Search at the cursor's x rather than
  // performing a separate canvas stroke hit test for every weight.
  for (const link of fanScene.curves) {
    const [a, b, c, e] = link.pts;
    if (x < a[0] || x > e[0]) continue;
    let lo = 0,
      hi = 1;
    for (let i = 0; i < 11; i++) {
      const t = (lo + hi) * 0.5,
        u = 1 - t;
      const vx =
        u * u * u * a[0] +
        3 * u * u * t * b[0] +
        3 * u * t * t * c[0] +
        t * t * t * e[0];
      if (vx < x) lo = t;
      else hi = t;
    }
    const delta = Math.abs(along(link.pts, (lo + hi) / 2)[1] - y);
    if (delta < distance) {
      distance = delta;
      obj = link;
    }
  }
  return obj;
}
