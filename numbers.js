// The overview is a sample. At cell scale, one value is read per visible coordinate.
const heat = $("heat"),
  fields = ["a", "b", "x", "y"];
let version = "edited",
  panOn = false,
  panStart,
  refreshMatrix,
  chartDims,
  measured = 0;
function spec() {
  const t = info.tensors[key],
    k = short(key),
    layerCount = tensors(layer).reduce(
      (n, z) => n + info.tensors[z].r * info.tensors[z].c,
      0,
    );
  const rules = {
    "mlp.down_proj": [
      "residual channels",
      "neurons",
      "Δh = W↓ · (SiLU(Wg · z) ⊙ (W↑ · z))",
      "Each column writes one gated neuron into the residual stream.",
    ],
    "mlp.up_proj": [
      "neurons",
      "residual channels",
      "u = W↑ · z",
      "Each row reads the normalized state into one neuron.",
    ],
    "mlp.gate_proj": [
      "neurons",
      "residual channels",
      "g = SiLU(Wg · z)",
      "The gate controls how much of each neuron reaches the down projection.",
    ],
    "attn.in_proj_qkv": [
      "Q, K, V channels",
      "residual channels",
      "[q, k, v] = Wqkv · z",
      "Queries, keys and values are combined before the causal convolution.",
    ],
    "attn.in_proj_z": [
      "gate channels",
      "residual channels",
      "zₒ = Wz · z",
      "This signal gates the normalized linear-attention result.",
    ],
    "attn.in_proj_a": [
      "heads",
      "residual channels",
      "a = Wa · z",
      "Each row adjusts a memory decay rate.",
    ],
    "attn.in_proj_b": [
      "heads",
      "residual channels",
      "β = sigmoid(Wb · z)",
      "Each row controls the memory update for one head.",
    ],
    "attn.conv1d": [
      "channels",
      "kernel taps",
      "uₜ = SiLU(Σⱼ wⱼ · vₜ₋₃₊ⱼ)",
      "Each channel has its own four-tap causal filter.",
    ],
    "attn.q_proj": [
      "query and gate channels",
      "residual channels",
      "[q, g] = Wq · z",
      "Each of the 8 heads receives query features and an output gate.",
    ],
    "attn.k_proj": [
      "key channels",
      "residual channels",
      "k = Wk · z",
      "Two key heads share their features across eight query heads.",
    ],
    "attn.v_proj": [
      "value channels",
      "residual channels",
      "v = Wv · z",
      "Values carry information from the attended tokens.",
    ],
    "attn.o_proj": [
      "residual channels",
      "head channels",
      "Δh = Wo · (attention ⊙ sigmoid(g))",
      "Mixes the gated head outputs into the residual stream.",
    ],
    "attn.out_proj": [
      "residual channels",
      "head channels",
      "Δh = Wo · gated memory",
      "Mixes the normalized gated memory outputs.",
    ],
    "attn.norm": [
      "scale vector",
      "channels",
      "y = RMSNorm(x) ⊙ SiLU(zₒ)",
      "The linear attention heads share this scale before the output gate.",
    ],
    "attn.A_log": [
      "vector",
      "heads",
      "g = exp(−exp(A_log) · softplus(a + dt_bias))",
      "Learned decay controls for the recurrent state.",
    ],
    "attn.dt_bias": [
      "vector",
      "heads",
      "d = softplus(a + dt_bias)",
      "Positive time steps for the memory decay.",
    ],
    embed_tokens: [
      "token IDs",
      "residual channels",
      "h₀ = E[token ID]   ·   logits = E · hfinal",
      "The embedding table also scores the output vocabulary.",
    ],
  };
  const [rows, cols, eq, description] = rules[k] || [
    "scale vector",
    "channels",
    "y = w ⊙ x / √(mean(x²) + ε)",
    "Per-channel scale for RMS normalization.",
  ];
  $("mathName").textContent = name(layer) + " / " + k;
  $("mathCount").textContent =
    fmt(layerCount) +
    (layer >= 0 && layer < 24 ? " layer weights" : " weights");
  $("equation").textContent = eq;
  $("mathCaption").textContent = description;
  $("axesText").textContent =
    fmt(t.r) +
    " " +
    rows +
    " × " +
    fmt(t.c) +
    " " +
    cols +
    " · " +
    t.dtype +
    " · " +
    fmt(t.r * t.c) +
    " weights";
  $("calc").hidden = !/^(mlp\.|attn\.(in_proj_|[qkv]_proj))/.test(k);
}
function windowAt(midpoint, size, limit, fraction = 0.5) {
  const n = clamp(Math.round(size), 1, limit);
  const start = clamp(Math.round(midpoint - (n - 1) * fraction), 0, limit - n);
  return [start, start + n - 1];
}
function trackSelection(fx = 0.5, fy = 0.5) {
  const [a, b, x, y] = extent,
    [u, v, w, z] = selection;
  if (v < a || u > b || z < x || w > y) {
    const i = Math.round(a + (b - a) * fy),
      j = Math.round(x + (y - x) * fx);
    selection = [i, i, j, j];
  }
}
function zoomMatrix(factor, fx = 0.5, fy = 0.5, wheel = false) {
  const t = info.tensors[key],
    [a, b, x, y] = extent;
  const expand = factor > 1;
  if (expand && extent.join() === full().join()) {
    mode(false);
    fit();
    return;
  }
  const rows = Math.max(1, Math.floor(heat.clientHeight / 32)),
    cols = Math.max(1, Math.floor(heat.clientWidth / 105));
  const grid = wheel || b - a + 1 > rows || y - x + 1 > cols;
  const next = (first, end, anchor, max, readable) => {
    const length = end - first + 1;
    const lower = grid ? Math.min(length, readable) : 1;
    return windowAt(
      first + (length - 1) * anchor,
      expand
        ? Math.ceil(length * factor)
        : Math.max(lower, Math.floor(length * factor)),
      max,
      anchor,
    );
  };
  const bounds = [...next(a, b, fy, t.r, rows), ...next(x, y, fx, t.c, cols)];
  if (bounds.join() === extent.join()) return;
  extent = bounds;
  trackSelection(fx, fy);
  matrix();
}
function numeric(row, col) {
  const t = info.tensors[key],
    width = $("surface").clientWidth || 460,
    height = $("surface").clientHeight || 310;
  extent = [
    ...windowAt(row, Math.max(1, Math.floor(height / 34)), t.r),
    ...windowAt(col, Math.max(1, Math.floor(width / 105)), t.c),
  ];
  selection = [row, row, col, col];
  matrix();
}
function goto(s) {
  const m = s
    .toUpperCase()
    .trim()
    .match(
      /^(?:L(\d+)\s*)?(?:N(\d+)(?:\s*[-–]\s*(\d+))?|R(\d+)(?:\s*[-–]\s*(\d+))?\s*C(\d+)(?:\s*[-–]\s*(\d+))?)?$/,
    );
  if (!m || !m[0]) return toast("Try L14 N2000–3000 or L14 R12 C24");
  const idx = m[1] == null ? layer : +m[1];
  if (m[1] != null && idx >= 24) return toast("Choose L0 through L23");
  if (m[2] == null && m[4] == null) {
    if (fanView) return jumpFanLayer(idx);
    selectGroup(idx);
    mode(false);
    fit();
    return;
  }
  const choose =
    m[2] != null
      ? "layers." + idx + ".mlp.down_proj.weight"
      : idx === layer
        ? key
        : tensors(idx).find((k) => short(k) === short(key)) ||
          "layers." + idx + ".mlp.down_proj.weight";
  const t = info.tensors[choose];
  if (!t) return toast("Enter a decoder layer, for example L14 N42.");
  const a = +(m[4] ?? 0),
    b = +(m[5] ?? m[4] ?? t.r - 1),
    x = +(m[2] ?? m[6]),
    y = +(m[3] ?? m[7] ?? x);
  if (a > b || x > y || b >= t.r || y >= t.c)
    return toast(
      "Valid indices are 0–" +
        (t.r - 1) +
        " rows and 0–" +
        (t.c - 1) +
        " columns.",
    );
  $("filter").value = "";
  if (!view && idx >= 0 && idx < 24 && x === y && (a === b || m[2] != null))
    return openFan(choose, a, x);
  select(choose, true);
  mode(true);
  selection = [a, b, x, y];
  if (a === b && x === y) numeric(a, x);
  else {
    extent = selection.slice();
    matrix();
  }
}
$("goto").onkeydown = (e) => {
  if (e.key === "Enter") {
    e.preventDefault();
    e.stopPropagation();
    goto(e.target.value);
    e.target.select();
  }
};
$("digits").onclick = () => {
  const [a, b, x, y] = selection;
  numeric(Math.floor((a + b) / 2), Math.floor((x + y) / 2));
};
$("more").onclick = () => zoomMatrix(0.4);
$("less").onclick = () => zoomMatrix(2.5);
$("zoomSel").onclick = () => {
  extent = selection.slice();
  matrix();
};
$("all").onclick = () => {
  selection = full();
  showSelection();
};
$("pan").onclick = () => {
  panOn = !panOn;
  $("pan").classList.toggle("active", panOn);
  heat.style.cursor = panOn ? "grab" : "crosshair";
};
document.querySelectorAll("[data-version]").forEach(
  (btn) =>
    (btn.onclick = () => {
      version = btn.dataset.version;
      document
        .querySelectorAll("[data-version]")
        .forEach((b) => b.classList.toggle("active", btn === b));
      matrix();
    }),
);
function matrix() {
  clearTimeout(refreshMatrix);
  const id = ++request;
  $("outline").classList.add("off");
  tex = null;
  const [a, b, x, y] = extent,
    t = info.tensors[key];
  $("extent").textContent = "R " + a + "–" + b + "   C " + x + "–" + y;
  const ratio = Math.max(t.r / (b - a + 1), t.c / (y - x + 1));
  $("ratio").textContent =
    (ratio < 10 ? +ratio.toFixed(1) : Math.round(ratio)) + "×";
  $("surface").style.opacity = ".68";
  refreshMatrix = setTimeout(async () => {
    try {
      const data = await (
        await api("matrix", { key, bounds: extent, edits, variant: version })
      ).arrayBuffer();
      if (id !== request || !view) return;
      chartDims = {
        rows: Math.min(b - a + 1, 320),
        cols: Math.min(y - x + 1, 640),
      };
      tex = new Float32Array(data);
      paintMatrix();
      showSelection();
    } catch (e) {
      if (id === request) err(e);
    }
  }, 32);
}
const palette = [
  [54, 18, 78],
  [148, 44, 100],
  [214, 101, 76],
  [255, 163, 76],
  [255, 231, 167],
];
function rgb(k) {
  const value = clamp(k, 0, 1) * 4,
    i = Math.min(3, Math.floor(value));
  return palette[i].map((v, j) =>
    Math.round(v + (palette[i + 1][j] - v) * (value - i)),
  );
}
function paintMatrix() {
  if (!view || !tex || !heat.clientWidth) return;
  $("surface").style.opacity = "1";
  const { rows, cols } = chartDims,
    [a, b, x, y] = extent;
  const W = heat.clientWidth,
    H = heat.clientHeight,
    dpr = Math.min(2, devicePixelRatio);
  const dx = W / cols,
    dy = H / rows,
    numbers = dx >= 69 && dy >= 21;
  heat.width = Math.round(W * dpr);
  heat.height = Math.round(H * dpr);
  const g = heat.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  let ss = 0,
    peak = 0;
  for (const v of tex) {
    ss += v * v;
    peak = Math.max(peak, Math.abs(v));
  }
  const limit = Math.min(peak, 2.65 * Math.sqrt(ss / tex.length)) || 1;
  const tile = el("canvas");
  tile.width = cols;
  tile.height = rows;
  const c = tile.getContext("2d"),
    im = c.createImageData(cols, rows);
  const lookup = Array.from({ length: 256 }, (_, i) => rgb(i / 255));
  for (let j = 0; j < tex.length; j++) {
    const bin = clamp(Math.round(127.5 * (tex[j] / limit + 1)), 0, 255);
    const color = tex[j] === 0 ? [29, 28, 36] : lookup[bin];
    const p = j * 4;
    im.data[p] = color[0];
    im.data[p + 1] = color[1];
    im.data[p + 2] = color[2];
    im.data[p + 3] = 255;
  }
  c.putImageData(im, 0, 0);
  g.imageSmoothingEnabled = false;
  g.drawImage(tile, 0, 0, W, H);
  const sampled = b - a + 1 > rows || y - x + 1 > cols;
  if (sampled && version !== "original")
    for (const e of active().filter((e) => e.key === key)) {
      const [r, R, u, U] = e.bounds,
        xx = (W * (u - x)) / (y - x + 1),
        yy = (H * (r - a)) / (b - a + 1);
      g.strokeStyle = "#fffbd9b0";
      g.lineWidth = 0.85;
      g.strokeRect(
        xx,
        yy,
        Math.max(2, (W * (U - u + 1)) / (y - x + 1)),
        Math.max(2, (H * (R - r + 1)) / (b - a + 1)),
      );
    }
  if (numbers) {
    g.fillStyle = "#0c0c1285";
    g.fillRect(0, 0, W, H);
    g.textAlign = "center";
    g.textBaseline = "middle";
    g.fillStyle = "white";
    for (let i = 0; i < rows; i++)
      for (let j = 0; j < cols; j++) {
        const v = tex[i * cols + j],
          digits =
            dx > 138 ? String(v) : String(+v.toPrecision(dx > 94 ? 6 : 4));
        g.strokeStyle = "#ffffff42";
        g.strokeRect(j * dx, i * dy, dx, dy);
        g.font = (dx >= 102 ? 12 : 11) + "px Menlo,monospace";
        g.fillText(digits, (j + 0.5) * dx, (i + 0.5) * dy, dx - 6);
      }
  }
  const axes = $("axes"),
    ax = axes.getContext("2d");
  axes.width = Math.round(axes.clientWidth * dpr);
  axes.height = Math.round(axes.clientHeight * dpr);
  ax.setTransform(dpr, 0, 0, dpr, 0, 0);
  ax.fillStyle = "#bac2c7";
  ax.font = "10px Menlo,monospace";
  const step = (n, px, want) => {
    let raw = Math.max(1, (n * want) / px),
      scale = 10 ** Math.floor(Math.log10(raw));
    return [1, 2, 5, 10].find((z) => z * scale >= raw) * scale;
  };
  const sx = step(y - x + 1, W, 48),
    sy = step(b - a + 1, H, 21);
  ax.textAlign = "center";
  for (let j = Math.ceil(x / sx) * sx; j <= y; j += sx) {
    const X = 50 + ((j - x + 0.5) * W) / (y - x + 1);
    ax.fillText(String(j), Math.min(50 + W - 12, X), 12);
    ax.fillRect(X, 16, 1, 4);
  }
  ax.textAlign = "right";
  for (let i = Math.ceil(a / sy) * sy; i <= b; i += sy) {
    const Y = 21 + ((i - a + 0.5) * H) / (b - a + 1);
    ax.fillText(String(i), 40, Math.min(H + 20, Y + 3));
    ax.fillRect(44, Y, 5, 1);
  }
  $("low").textContent = "−" + limit.toPrecision(2);
  $("high").textContent = "+" + limit.toPrecision(2);
  $("pointer").textContent = sampled
    ? "Sampled · Scroll to zoom"
    : numbers
      ? "Numeric · Shift-drag to pan"
      : "Full resolution";
}
async function showSelection() {
  const [a, b, x, y] = selection,
    [A, B, X, Y] = extent;
  fields.forEach((f, i) => {
    $(f).value = selection[i];
    $(f).min = 0;
    $(f).max = full()[i < 2 ? 1 : 3];
  });
  $("nWeights").textContent =
    fmt((b - a + 1) * (y - x + 1)) +
    (a === b && x === y ? " weight" : " weights");
  const r = B - A + 1,
    c = Y - X + 1;
  $("outline").classList.toggle("off", b < A || a > B || y < X || x > Y);
  Object.assign($("outline").style, {
    top: (100 * (a - A)) / r + "%",
    left: (100 * (x - X)) / c + "%",
    width: "max(3px," + (100 * (y - x + 1)) / c + "%)",
    height: "max(3px," + (100 * (b - a + 1)) / r + "%)",
  });
  $("cell").textContent = "Drag to select · Shift-drag to pan · 123 for values";
  const id = ++measured;
  if (a === b && x === y && !dragStart) {
    try {
      const read = async (variant) =>
        new Float32Array(
          await (
            await api("matrix", { key, bounds: selection, edits, variant })
          ).arrayBuffer(),
        )[0];
      const [v, o] = await Promise.all([read("edited"), read("original")]);
      if (id === measured)
        $("cell").textContent =
          "Original " + o + "  ·  Edited " + v + "  ·  Δ " + (v - o);
    } catch (e) {
      err(e);
    }
  }
}
fields.forEach(
  (f, i) =>
    ($(f).onchange = () => {
      const value = clamp(Math.trunc(+$(f).value), 0, full()[i < 2 ? 1 : 3]);
      selection[i] = value;
      if (i % 2 === 0 ? selection[i + 1] < value : selection[i - 1] > value)
        selection[i ^ 1] = value;
      showSelection();
    }),
);
function cell(e) {
  const r = heat.getBoundingClientRect(),
    [a, b, x, y] = extent;
  const i = clamp(
    Math.floor(((e.clientY - r.top) * (b - a + 1)) / r.height),
    0,
    b - a,
  );
  const j = clamp(
    Math.floor(((e.clientX - r.left) * (y - x + 1)) / r.width),
    0,
    y - x,
  );
  return [
    a + i,
    x + j,
    tex && b - a < 320 && y - x < 640 ? tex[i * (y - x + 1) + j] : null,
  ];
}
heat.onwheel = (e) => {
  e.preventDefault();
  const r = heat.getBoundingClientRect();
  zoomMatrix(
    Math.exp(clamp(e.deltaY * 0.005, -1, 1)),
    (e.clientX - r.left) / r.width,
    (e.clientY - r.top) / r.height,
    true,
  );
};
heat.ondblclick = (e) => {
  const [r, c] = cell(e);
  numeric(r, c);
};
heat.onpointerdown = (e) => {
  heat.setPointerCapture(e.pointerId);
  if (e.shiftKey || panOn) {
    panStart = { x: e.clientX, y: e.clientY, bounds: extent.slice() };
    return;
  }
  dragStart = cell(e);
  heat.onpointermove(e);
};
heat.onpointermove = (e) => {
  if (panStart) {
    const {
        x: sx,
        y: sy,
        bounds: [a, b, x, y],
      } = panStart,
      m = info.tensors[key];
    const shiftX = Math.round(
        ((sx - e.clientX) * (y - x + 1)) / heat.clientWidth,
      ),
      shiftY = Math.round(((sy - e.clientY) * (b - a + 1)) / heat.clientHeight);
    const next = [
      ...windowAt(a + shiftY, b - a + 1, m.r, 0),
      ...windowAt(x + shiftX, y - x + 1, m.c, 0),
    ];
    if (next.join() !== extent.join()) {
      extent = next;
      trackSelection();
      matrix();
    }
    return;
  }
  const [r, c, v] = cell(e);
  $("pointer").textContent =
    "[" + r + ", " + c + "] " + (v == null ? "" : v.toPrecision(7));
  if (!dragStart) return;
  const [a, x] = dragStart;
  selection = [Math.min(a, r), Math.max(a, r), Math.min(x, c), Math.max(x, c)];
  showSelection();
};
heat.onpointerup = heat.onpointercancel = () => {
  dragStart = panStart = null;
  showSelection();
};
heat.onpointerleave = () => {
  if (tex && !dragStart) paintMatrix();
};
$("op").onchange = () => {
  $("factor").disabled = $("op").value === "zero";
};
$("apply").onclick = () => {
  const value = $("op").value === "zero" ? 0 : $("factor").valueAsNumber;
  if (!Number.isFinite(value) || Math.abs(value) > 1000)
    return toast("Use a value between −1000 and 1000.");
  if (version === "original")
    document.querySelector("[data-version=edited]").click();
  change([
    ...edits,
    { key, bounds: selection.slice(), op: $("op").value, value, on: true },
  ]);
  $("edits").scrollTop = $("edits").scrollHeight;
};
$("calc").onclick = async () => {
  if (!traceJob?.trace || controller)
    return toast("Finish a run before inspecting a projection.");
  seek(indexT);
  const [row, , col] = selection,
    job = traceJob,
    position = indexT;
  const chosen = key,
    T = frameAt();
  try {
    const d = await json("calculation", {
      trace: job.trace,
      position,
      layer,
      key: chosen,
      row,
      col,
    });
    const out = el("div", null, "calculation");
    const test = job.edits.some((e) => e.on) ? "Edited" : "Original";
    out.append(
      el("b", name(group(chosen)) + " / " + short(chosen)),
      el(
        "p",
        test +
          " run · " +
          piece(T[1]) +
          " · token ID " +
          T[0] +
          " · position " +
          (position + 1),
        "tip",
      ),
    );
    for (const [k, v] of [
      ["Weight W[" + row + ", " + col + "]", d.weight],
      ["Feature x[" + col + "]", d.feature],
      ["Product W × x", d.product],
      ["Row sum · FP32", d.total],
      ["Projection · BF16", d.native],
    ]) {
      const line = el("div", null, "row");
      line.append(el("span", k), el("div", null, "spacer"), el("code", v));
      out.append(line);
    }
    out.append(
      el(
        "p",
        "The first selected cell contributes one of " +
          fmt(d.count) +
          " terms to this row. The sum uses FP32. The model rounds the projection to BF16. This calculation uses the selected run’s weights and recorded input, including when a different matrix view is open.",
        "tip",
      ),
    );
    if (
      last?.baseline &&
      job === last &&
      position < last.baseline.frames.length
    ) {
      const reference = last.baseline;
      const same = position < diverged;
      const detail = el("div", null, "reference");
      detail.append(
        el("b", "Original projection"),
        el(
          "p",
          same
            ? "Same input token sequence through this position."
            : "The generated sequences have diverged. This position also reflects a different context.",
          "tip",
        ),
      );
      try {
        const original = await json("calculation", {
          trace: reference.trace,
          position,
          layer: group(chosen),
          key: chosen,
          row,
          col,
        });
        for (const [k, v] of [
          ["Original weight", original.weight],
          ["Original product", original.product],
          ["Original row · BF16", original.native],
          ["Change in row · BF16", d.native - original.native],
        ]) {
          const line = el("div", null, "row");
          line.append(el("span", k), el("div", null, "spacer"), el("code", v));
          detail.append(line);
        }
        out.append(detail);
      } catch (e) {
        out.append(el("p", e.message, "tip"));
      }
    }
    modal("Projection calculation", out);
  } catch (e) {
    err(e);
  }
};
$("layerMath").onclick = () => {
  const nodes = [
    el("b", $("mathName").textContent),
    el("code", $("equation").textContent, "formula"),
    el("p", $("mathCaption").textContent),
    el("p", $("axesText").textContent, "tip"),
  ];
  if (layer >= 0 && layer < 24) {
    nodes.push(
      el(
        "code",
        "h = x + Attention(RMSNorm(x))\ny = h + MLP(RMSNorm(h))",
        "formula",
      ),
    );
    if (frameAt()) {
      nodes.push(
        el(
          "b",
          "Trace · " +
            piece(frameAt()[1]) +
            " #" +
            frameAt()[0] +
            " · position " +
            (indexT + 1),
        ),
        el(
          "p",
          ["Input", "Attention", "MLP", "Output"]
            .map((n, i) => n + " " + number(unit(layer, i)))
            .join("  ·  ") + " RMS",
          "tip",
        ),
      );
    }
  }
  nodes.push(el("b", $("mathCount").textContent));
  for (const k of tensors(layer)) {
    const t = info.tensors[k];
    nodes.push(
      choice(
        short(k) + "   ·   " + shape(t),
        fmt(t.r * t.c) + " weights · " + t.dtype,
        () => {
          select(k, true);
          mode(true);
        },
      ),
    );
  }
  modal(name(layer) + " · Layer math", ...nodes);
};
