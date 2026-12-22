// Camera-facing labels and 3D tensor boxes share projected port coordinates.
// The overview stays in view when the local camera pans or zooms.
function setCamera() {
  band = Math.min(H * 0.26, Math.max(125, W * 0.23), 252);
  const bottom =
    H - (pinned ? $("quick").offsetHeight + Math.min(44, H * 0.05) : 24);
  const h = Math.max(112, bottom - band);
  scene = {
    mid: band + h * 0.65,
    height: Math.min(h * 0.5, Math.max(115, W * 0.21), 260),
    label: clamp(W * 0.016, W < 520 ? 8.5 : 10, 18),
  };
}
const between = (a, b, t) => a.map((x, i) => mix(x, b[i], t));
function line(a, b, c, w = 1) {
  poly([a, b], null, c, w);
}
function arrow(p, vertical = false, size = 5) {
  const [x, y] = p;
  poly(
    vertical
      ? [p, [x - size, y - size * 1.8], [x + size, y - size * 1.8]]
      : [p, [x - size * 1.8, y - size], [x - size * 1.8, y + size]],
    "#d5d8df",
  );
}
function glass(
  center,
  width,
  height,
  color,
  { flat = false, thin = false, tile = null, selected = false } = {},
) {
  const yaw = front ? 0 : angle,
    pitch = front ? 0 : tilt + (flat ? 0.16 : 0.06);
  const cy = Math.cos(yaw),
    sy = Math.sin(yaw),
    ct = Math.cos(pitch),
    st = Math.sin(pitch);
  const thick = thin ? 1.3 : clamp(W * 0.008, 3, 10) * zoom;
  // Coordinates in local camera space. The broad face lies in YZ or XZ.
  function project(u, v, d) {
    const aligned = front;
    const x = aligned || flat ? u * width : d * thick;
    const y = flat && !aligned ? -d * thick : v * height;
    const z = aligned ? d * thick : flat ? -v * height * 4.1 : u * width * 1.9;
    const X = x * cy + z * sy,
      Z = z * cy - x * sy,
      Y = y * ct - (flat ? z : Z) * st;
    const scale = 2600 / (2600 + Z * ct + y * st);
    return [center[0] + X * scale, center[1] + Y * scale];
  }
  const face = (d) =>
    [
      [-0.5, -0.5],
      [0.5, -0.5],
      [0.5, 0.5],
      [-0.5, 0.5],
    ].map(([u, v]) => project(u, v, d));
  const f = face(0.5),
    back = face(-0.5);
  const [a, b, c, d] = f;
  const fill = g.createLinearGradient(...a, ...c);
  fill.addColorStop(0, alpha(color, thin ? 0.42 : 0.62));
  fill.addColorStop(0.55, alpha(color, thin ? 0.22 : 0.32));
  fill.addColorStop(1, alpha(color, 0.5));
  const side = (i, j) =>
    poly([f[i], back[i], back[j], f[j]], alpha(color, 0.66), "#deedffbb", 0.8);
  if (!front) {
    if (flat) side(2, 3);
    else side(0, 1);
    if (!flat) side(0, 3);
  }
  poly(f, thin ? "#0d122078" : "#0c1422", null);
  poly(f, fill, alpha(color, 0.95), selected ? 2 : 1.1);
  if (tile) {
    g.save();
    g.globalAlpha = 0.17;
    g.transform(
      (b[0] - a[0]) / 32,
      (b[1] - a[1]) / 32,
      (d[0] - a[0]) / 128,
      (d[1] - a[1]) / 128,
      ...a,
    );
    g.drawImage(tile, 0, 0);
    g.restore();
  }
  const cols = flat ? 6 : thin ? 5 : 7,
    rows = clamp(Math.round(height / 12), 4, 16);
  for (let j = 1; j < cols; j++)
    line(
      between(a, b, j / cols),
      between(d, c, j / cols),
      alpha(color, 0.65),
      0.65,
    );
  for (let j = 1; j < rows; j++)
    line(
      between(a, d, j / rows),
      between(b, c, j / rows),
      alpha(color, 0.64),
      0.65,
    );
  line(a, b, "#e4f3ffbb", 0.9);
  return {
    left: (t) => between(a, d, t),
    right: (t) => between(b, c, t),
    center,
    top: Math.min(...f.map((v) => v[1])),
    bottom: Math.max(...f.map((v) => v[1])),
  };
}
function stack() {
  const step = W * 0.15,
    gap = step * 0.19,
    mid = band * 0.41,
    tall = band * 0.46;
  const pos = (i) =>
    W * 0.125 + Math.floor(i / 4) * step + ((i % 4) - 1.5) * gap;
  const changed = new Set(active().map((e) => group(e.key)));
  targets = [];
  routes = [];
  const sel = traceLayer(),
    x = pos(sel);
  const shade = g.createLinearGradient(0, mid, 0, band + 70);
  shade.addColorStop(0, alpha(gold, 0.13));
  shade.addColorStop(1, alpha(gold, 0));
  for (let side of [-1, 1]) {
    const points = [
      [x + side * 6, mid + tall * 0.5],
      [x + side * 24, band - 0.5],
      [side < 0 ? 8 : W - 8, band + Math.min(65, H * 0.09)],
    ];
    g.setLineDash([3, 3]);
    poly(points, null, alpha(gold, 0.8));
    g.setLineDash([]);
    poly([...points, [x, points[2][1]], [x, mid]], shade, null);
  }
  for (let i = 0; i < 24; i++) {
    const cx = pos(i),
      id = "layer" + i,
      selected = i === sel;
    const color = selected
      ? gold
      : hot?.id === id
        ? white
        : i % 4 < 2
          ? blue
          : purple;
    glass([cx, mid], gap * 1.65, tall, color, {
      thin: true,
      selected,
      tile: tiles[2 * i + Number(i % 4 >= 2)],
    });
    const base = band * 0.79;
    if (i % 4 === 0) {
      const left = cx - gap * 0.55,
        right = pos(i + 3) + gap * 0.55;
      poly(
        [
          [left, base + 5],
          [left, base],
          [right, base],
          [right, base - 5],
        ],
        null,
        "#a5afbeaa",
      );
    }
    if (changed.has(i)) circle(g, [cx, base], 3, negColor);
    const tick =
      (i % 4 === 0 || i === 23) &&
      ((!selected && Math.abs(cx - x) > 23) || selected);
    if (tick || selected)
      textAt(
        "L" + i,
        cx,
        base + Math.min(18, band * 0.13),
        selected ? gold : white,
        clamp(W * 0.014, 9, 15),
      );
    targets.push({
      id,
      i,
      center: [cx, mid],
      span: gap * 1.14,
      tip:
        "Layer " +
        i +
        " · " +
        info.types[i].split("_")[0] +
        " attention\nClick to inspect · Zoom to open neurons",
    });
  }
  // Route each position using its measured residual RMS. With no recording
  // only a neutral topology guide is shown.
  const count = frameAt() ? Math.min(5, indexT + 1) : 4;
  for (let lane = count - 1; lane >= 0; lane--) {
    const record = frameAt() ? traceJob.frames[indexT - lane] : null;
    const y = (i, j) =>
      mid +
      (lane - (count - 1) * 0.5) * band * 0.036 +
      (record
        ? Math.tanh(
            Math.log((record[3][4 * i + j] + 1e-8) / (record[3][4 * i] + 1e-8)),
          ) *
          band *
          0.055
        : 0);
    let start = [8, y(0, 0)];
    for (let i = 0; i < 24; i++) {
      const end = [i === 23 ? W - 8 : (pos(i) + pos(i + 1)) / 2, y(i, 3)];
      const middle = [
        pos(i),
        y(i, 1) + (record ? 0 : Math.sin(i * 1.22 + lane) * band * 0.04),
      ];
      const route = [bend(start, middle), bend(middle, end)];
      for (const curve of route)
        path(
          curve,
          lane === 0 ? "#c6e8ffbc" : "#afcfff55",
          lane === 0 ? 1.15 : 0.85,
        );
      if (!lane) routes.push(route);
      start = end;
    }
  }
}
function circuitScene(record) {
  const data = record || (!frameAt() && sample),
    i = traceLayer(),
    full = info.types[i] === "full_attention";
  const { mid, height, label } = scene,
    m = mid + dy,
    h = height * zoom;
  const X = (u) => W / 2 + dx + (u - 0.5) * W * zoom;
  const Y = (v) => m + h * v;
  const P = (u, v = 0) => [X(u), Y(v)];
  const tag = (s, x, y) => textAt(s, x, y, white, label, "center", sans, 550);
  const slab = (x, y, w, t, col, flat = false) =>
    glass(P(x, y), W * w * zoom, h * t, col, { flat });
  const r = clamp(W * 0.014, 7, 17),
    plus = P(0.37),
    product = P(0.69),
    out = P(0.91);
  const skip = Y(-0.9);
  function residual(a, b) {
    g.beginPath();
    g.moveTo(...a);
    g.arcTo(a[0], skip, b[0], skip, 16);
    g.arcTo(b[0], skip, b[0], b[1], 16);
    g.lineTo(b[0], b[1] - r - 3);
    g.strokeStyle = "#bfc4d0";
    g.lineWidth = 1.8;
    g.stroke();
    arrow([b[0], b[1] - r - 1], true, 4);
    arrow([mix(a[0], b[0], 0.72), skip], false, 4);
    textAt(
      "Residual",
      mix(a[0], b[0], 0.51),
      skip - 13,
      "#e3e7ed",
      label * 0.88,
      "center",
      sans,
      500,
    );
  }
  residual(P(0.09), plus);
  residual([plus[0] + r + 4, m], out);
  const at = record ? traceJob.frames[record.position] : frameAt();
  const token = at ? piece(at[1]).replace(/^▁/, "") || "▁" : "x";
  const tw = W * 0.05;
  rect(X(0.04) - tw / 2, m - 14, tw, 28, 5, "#212732", "#c3cad7");
  textAt(token, X(0.04), m, white, label, "center", sans, 600, tw - 5);
  for (const [a, b] of [
    [0.07, 0.095],
    [0.37, 0.403],
    [0.91, 0.977],
  ]) {
    line(P(a), P(b), white, 1.4);
    arrow(P(b), false, 4);
  }
  const input = slab(0.123, 0, 0.056, 1.06, blue);
  const norm = slab(0.43, 0, 0.05, 1, blue);
  const heads = Array.from({ length: 4 }, (_, j) =>
    slab(0.255, (j - 1.5) * 0.262, 0.075, 0.096, full ? aqua : blue, true),
  );
  const gate = slab(0.573, -0.265, 0.094, 0.37, purple),
    up = slab(0.573, 0.265, 0.094, 0.37, purple),
    down = slab(0.8, 0, 0.089, 0.72, purple);
  const pack = +$("headGroup").value,
    source = record?.groups[pack];
  const openHead = (j) => {
    focusHead = j;
    if (frameAt()) $("connections").click();
    else showPanel("inspect");
  };
  const clickBox = (id, x, y, w, t, tip, action) =>
    vertices.push({
      id,
      p: [x, y],
      r: 0,
      box: [x - w / 2, y - t / 2, w, t],
      tip,
      action,
    });
  function caption(labelText, box, below, fn, tip) {
    const x = box.center[0],
      y = below ? box.bottom + label : box.top - label;
    tag(labelText, x, y);
    clickBox(
      labelText,
      x,
      y,
      Math.max(35, labelText.length * label * 0.58),
      label * 1.6,
      tip,
      fn,
    );
  }
  caption(
    "RMSNorm",
    norm,
    false,
    () => openFan("layers." + i + ".post_attention_layernorm.weight"),
    "Open normalization weights",
  );
  caption(
    "attention",
    heads[0],
    false,
    () => showPanel("inspect"),
    "Choose an attention head group",
  );
  tag(full ? "Full" : "Linear", X(0.255), heads[0].top - label * 2.12);
  const ports = (n, fn) =>
    Array.from({ length: n }, (_, j) => fn((j + 1) / (n + 1)));
  const pins = [];
  const mark = (p) => pins.push(p);
  const src = ports(source?.ids.length || 5, input.right);
  const entry = heads.map((b) => b.left(0.5));
  if (source)
    source.ids.forEach((pos, j) => {
      const t = traceJob.frames[pos];
      clickBox(
        "source" + pos,
        ...src[j],
        12,
        12,
        "Position " +
          (pos + 1) +
          " · " +
          piece(t[1]) +
          "\nClick to trace this token",
        () => seek(pos),
      );
    });
  const join = (a, b) => path(bend(a, b), "#adbfd1bb", 1.1);
  const pinSize = clamp(W * 0.0032, 1.8, 4);
  let anchor = null;
  // Each curve is a distinct indexed coefficient or matrix entry. Neutral
  // joins indicate transformations, not measured contributions.
  function bundle(prefix, A, B, weights, inputs, describe) {
    const lines = [];
    B.forEach((b, row) =>
      A.forEach((a, col) => {
        const v = weights[row][col],
          value = inputs?.[col],
          strength = Math.abs(value == null ? v : v * value);
        const id = prefix + row + "-" + col;
        const meta = describe(row, col, v, value);
        const selected =
          meta.weight &&
          pinned &&
          meta.weight[0] === pinned.key &&
          meta.weight[1] === pinned.r &&
          meta.weight[2] === pinned.c;
        const pts = bend(a, b, prefix === "out" ? (col - 4) * h * 0.042 : 0);
        lines.push({ id, pts, v, strength, selected, ...meta });
      }),
    );
    lines.sort((a, b) => a.strength - b.strength);
    const max = lines.at(-1)?.strength || 1;
    for (const l of lines) {
      const { pts, v, strength, selected } = l,
        ratio = Math.sqrt(strength / max);
      const c = v > 0 ? posColor : v < 0 ? negColor : quiet;
      const bright = hot?.id === l.id || selected;
      const opacity =
        prefix === "att" ? 0.26 + 0.72 * ratio : 0.055 + 0.91 * ratio ** 2;
      if (!v) g.setLineDash([2, 4]);
      path(
        pts,
        bright ? gold : alpha(c, !v ? 0.34 : opacity),
        bright ? 2.2 : 0.5 + ratio * 0.84,
      );
      g.setLineDash([]);
      links.push(l);
      if (selected) anchor = pts[3];
      if (ratio > 0.63) particles.push({ pts, col: c });
    }
  }
  if (source)
    bundle("att", src, entry, source.weights, null, (j, k, v) => ({
      tip:
        "Position " +
        (source.ids[k] + 1) +
        " → Head " +
        (4 * pack + j) +
        "\n" +
        (full ? "Attention " : "Signed mixing ") +
        v +
        "\nClick for all sources",
      action: () => openHead(j),
    }));
  else
    for (const [j, p] of src.entries())
      for (const k of [j % 4, (j + 1) % 4]) join(p, entry[k]);
  pins.push(...src, ...entry);
  for (const [j, b] of heads.entries()) {
    const end = b.right(0.5);
    mark(end);
    join(end, plus);
    clickBox(
      "head" + j,
      ...b.center,
      W * 0.086 * zoom,
      h * 0.17,
      "Head " + (4 * pack + j) + " · View connections",
      () => openHead(j),
    );
  }
  const xs = ports(7, norm.right),
    ys = ports(7, down.left);
  const gs = ports(9, gate.left),
    us = ports(9, up.left);
  const ns = ports(9, (t) => [product[0], m + (t - 0.5) * r * 1.45]);
  pins.push(...xs, ...ys, ...gs, ...us);
  for (const [b, p] of [
    [gate, "gate"],
    [up, "up"],
    [down, "down"],
  ]) {
    const k = projectionKey(i, p);
    const labelText = p[0].toUpperCase() + p.slice(1);
    const expand = () =>
      pinned?.key === k ? openFan(k, pinned.r, pinned.c) : openFan(k);
    caption(
      labelText,
      b,
      p === "up",
      expand,
      "Expand " + p + "_proj · " + shape(info.tensors[k]),
    );
    clickBox(
      "plane" + p,
      ...b.center,
      W * 0.047 * zoom,
      (b.bottom - b.top) * 0.55,
      "Open all " + p + " weights",
      expand,
    );
    const ends = ports(p === "down" ? 7 : 3, b.right);
    for (const end of ends) {
      mark(end);
      join(end, p === "down" ? out : product);
    }
    if (!data) continue;
    const from = p === "down" ? data.neurons : data.inputs,
      to = p === "down" ? data.outputs : data.neurons;
    bundle(
      p === "gate" ? "mlp" : p === "up" ? "up" : "out",
      p === "down" ? ns : xs,
      p === "gate" ? gs : p === "up" ? us : ys,
      data.edges[p],
      from.values,
      (row, col, v, x) => {
        const a = to.ids[row],
          c = from.ids[col];
        return {
          weight: [k, a, c],
          tip:
            p +
            "_proj [" +
            a +
            ", " +
            c +
            "]\nWeight " +
            v +
            (x == null ? "" : "\n× " + number(x) + " = " + number(x * v)) +
            "\nClick to edit",
          action: () => pinWeight(k, a, c),
        };
      },
    );
  }
  tag("SiLU", X(0.67), Y(-0.4));
  line(P(0.67, -0.33), P(0.67, -0.15), white);
  arrow(P(0.67, -0.14), true, 3);
  for (const p of pins) circle(g, p, pinSize, "#e8edfa", "#111827", 0.8);
  for (const [p, s] of [
    [plus, "+"],
    [product, "×"],
    [out, "+"],
  ]) {
    circle(g, p, r, "#1d2330", "#e5e9f1", 1.6);
    textAt(s, ...p, white, r * 1.35, "center", sans, 600);
  }
  if (pinned) {
    const box = $("quick");
    const target = [box.offsetLeft + box.offsetWidth * 0.39, box.offsetTop];
    // An off-sample weight stays attached to its projection, never a different wire.
    const slab = isDown(pinned.key)
      ? down
      : pinned.key.includes("gate_proj")
        ? gate
        : up;
    const p = anchor || slab.left(1);
    path(bend(p, target), gold, 1.65);
    if (!anchor)
      box.title =
        "Pinned outside the current sample. The marker identifies the projection.";
    else box.title = "Selected connection";
    g.save();
    g.shadowBlur = 10;
    g.shadowColor = gold;
    circle(g, p, 4.5, white, gold, 1.6);
    g.restore();
  }
  if (frameAt() && (!record || record.position !== indexT))
    textAt(
      probeError ||
        (record
          ? "Sample · " + (record.position + 1)
          : live
            ? "Waiting for sample"
            : "Loading connections…"),
      12,
      H - 16,
      quiet,
      11,
      "left",
    );
}
