// 3D decoder overview and a sampled, token-specific block graph.
// The recording owns every value in the graph. The plate textures reflect current edits.
const canvas = $("canvas"),
  g = canvas.getContext("2d");
let angle = 0.43,
  tilt = 0.21,
  zoom = 1,
  dx = 0,
  dy = 0,
  drag,
  frame = 0,
  targets = [],
  tiles = [],
  tileVersion = 0,
  stamp = "",
  pictureToken,
  focusHead = 0;
let graph = null,
  requested = "",
  probeError = "",
  probePending = false,
  waitingProbe = null,
  probeTimer,
  latestSample;
const probeCache = new Map();
function storeProbe(job, data) {
  const id = job.trace + "/" + data.layer + "/" + data.position;
  probeCache.set(id, data);
  if (probeCache.size > 80) probeCache.delete(probeCache.keys().next().value);
  latestSample = { job, data };
}
function syncCircuit() {
  if (!info || view || fanView) return;
  const i = traceLayer(),
    job = traceJob;
  const id = frameAt() && job.trace ? job.trace + "/" + i + "/" + indexT : "";
  const modeID = id + "-" + live;
  if (requested === modeID) return;
  requested = modeID;
  graph = probeCache.get(id) || null;
  probeError = "";
  waitingProbe = null;
  clearTimeout(probeTimer);
  if (
    live &&
    latestSample?.job === job &&
    latestSample.data.layer === i &&
    following
  )
    graph = latestSample.data;
  if (playing && id && graph && !live) prefetchProbe(job, i, indexT + 1);
  if (!live && id && !graph) {
    waitingProbe = { id, modeID, job, i, position: indexT };
    probeTimer = setTimeout(fetchProbe, playing ? 8 : 42);
  }
  draw();
}
let prefetching = null;
function prefetchProbe(job, i, position) {
  const id = job.trace + "/" + i + "/" + position;
  if (
    prefetching ||
    probeCache.has(id) ||
    position >= job.frames.length ||
    document.hidden ||
    view
  )
    return;
  prefetching = id;
  json("circuit", { trace: job.trace, layer: i, position })
    .then((data) => {
      probeCache.set(id, data);
      if (probeCache.size > 80)
        probeCache.delete(probeCache.keys().next().value);
      if (requested === id + "-false") {
        graph = data;
        draw();
      }
    })
    .catch(() => {})
    .finally(() => {
      prefetching = null;
    });
}
async function fetchProbe() {
  if (probePending || !waitingProbe) return;
  const { modeID, job, i, position, id } = waitingProbe;
  waitingProbe = null;
  probePending = true;
  try {
    const data = await json("circuit", {
      trace: job.trace,
      layer: i,
      position,
    });
    probeCache.set(id, data);
    if (probeCache.size > 80) probeCache.delete(probeCache.keys().next().value);
    if (requested === modeID) {
      graph = data;
      draw();
      if (playing) prefetchProbe(job, i, position + 1);
    }
  } catch (e) {
    if (requested === modeID) {
      probeError = e.message;
      draw();
    }
  } finally {
    probePending = false;
    if (waitingProbe) fetchProbe();
  }
}
function draw() {
  if (!frame) frame = requestAnimationFrame(render);
}
function fit() {
  if (!fanView) frontView(false);
  angle = 0.43;
  tilt = 0.21;
  dx = dy = 0;
  zoom = 1;
  $("zoom").textContent = "100%";
  draw();
}
async function loadPlates() {
  const next = JSON.stringify(active());
  if (next === stamp) return;
  stamp = next;
  const job = ++tileVersion;
  try {
    const a = new Float32Array(
      await (await api("plates", { edits })).arrayBuffer(),
    );
    if (job !== tileVersion) return;
    tiles = Array.from({ length: 48 }, (_, k) => {
      const tile = el("canvas");
      tile.width = 32;
      tile.height = 128;
      const data = a.subarray(k * 4096, (k + 1) * 4096);
      const t = tile.getContext("2d"),
        im = t.createImageData(32, 128);
      const rms = Math.sqrt(data.reduce((s, v) => s + v * v, 0) / 4096) || 1;
      for (let j = 0; j < 4096; j++) {
        const v = clamp(data[j] / rms, -2, 2) / 2;
        const l = k % 2 ? 0.67 + v * 0.22 : 0.16 + v * 0.11;
        im.data.set([l * 190, l * 230, l * 252, 255], 4 * j);
      }
      t.putImageData(im, 0, 0);
      return tile;
    });
    draw();
  } catch (e) {
    stamp = "";
    err(e);
  }
}
const canvasTheme = getComputedStyle(document.documentElement);
const paint = (name) => canvasTheme.getPropertyValue("--" + name).trim();
const posColor = paint("positive"),
  negColor = paint("edit"),
  gold = paint("select"),
  blue = paint("linear"),
  aqua = paint("full"),
  purple = paint("mlp"),
  quiet = "#a8b1be",
  white = "#f1f5fb";
let front = false;
function frontView(on) {
  front = on;
  $("camera").setAttribute("aria-pressed", String(on));
  $("camera").title = on ? "Return to perspective" : "Align to front";
}
$("camera").onclick = () => {
  frontView(!front);
  hideTip();
  draw();
};
let W,
  H,
  pixel,
  band,
  scene,
  hot = null,
  links = [],
  vertices = [],
  routes = [],
  particles = [],
  geometryId = "";
const mix = (a, b, t) => a + (b - a) * t;
const alpha = (color, k) =>
  color +
  Math.round(clamp(k, 0, 1) * 255)
    .toString(16)
    .padStart(2, "0");
const mono = "Menlo,ui-monospace,monospace",
  sans = "-apple-system,BlinkMacSystemFont,Arial,sans-serif";
function textAt(
  s,
  x,
  y,
  c = quiet,
  size = 11,
  align = "center",
  face = mono,
  weight = 400,
  max = Infinity,
) {
  g.font = weight + " " + size + "px " + face;
  g.textAlign = align;
  g.textBaseline = "middle";
  g.fillStyle = c;
  g.fillText(s, x, y, Math.min(max, 2000));
}
function poly(points, fill, stroke, width = 1) {
  g.beginPath();
  g.moveTo(...points[0]);
  for (const p of points.slice(1)) g.lineTo(...p);
  if (fill) {
    g.closePath();
    g.fillStyle = fill;
    g.fill();
  }
  if (stroke) {
    g.strokeStyle = stroke;
    g.lineWidth = width;
    g.stroke();
  }
}
function circle(c, p, r, color, edge = null, w = 1) {
  c.beginPath();
  c.arc(...p, r, 0, Math.PI * 2);
  c.fillStyle = color;
  c.fill();
  if (edge) {
    c.strokeStyle = edge;
    c.lineWidth = w;
    c.stroke();
  }
}
function rect(x, y, w, h, r, fill, stroke) {
  g.beginPath();
  g.roundRect(x, y, w, h, r);
  g.fillStyle = fill;
  g.fill();
  if (stroke) {
    g.strokeStyle = stroke;
    g.lineWidth = 1;
    g.stroke();
  }
}
function path(points, color, width, context = g) {
  const [a, b, c, d] = points;
  context.beginPath();
  context.moveTo(...a);
  context.bezierCurveTo(...b, ...c, ...d);
  context.lineWidth = width;
  context.strokeStyle = color;
  context.stroke();
}
function along([a, b, c, d], t) {
  const u = 1 - t;
  return [0, 1].map(
    (k) =>
      u * u * u * a[k] +
      3 * u * u * t * b[k] +
      3 * u * t * t * c[k] +
      t * t * t * d[k],
  );
}
function bend(a, b, shift = 0) {
  return [
    a,
    [mix(a[0], b[0], 0.43), a[1] + shift],
    [mix(a[0], b[0], 0.57), b[1] + shift],
    b,
  ];
}
function setCamera() {
  const bandHeight = 42;
  band = clamp(H * 0.295, 98, 198);
  $("probeBar").style.top = band + "px";
  const top = band + bandHeight + 29,
    bottom = H - (H < 410 ? 70 : 84);
  scene = { top, bottom, mid: (top + bottom) * 0.5, h: bottom - top };
}
function project(x, y, z = 0) {
  // Perspective camera, with limited yaw to keep the direction of computation readable.
  const X = (x - 0.5) * W,
    Y = y * scene.h,
    Z = z * W;
  if (front) return [W * 0.5 + dx + zoom * X, scene.mid + dy + zoom * Y];
  const a = angle,
    b = tilt;
  const u = X * Math.cos(a) + Z * Math.sin(a),
    d = Z * Math.cos(a) - X * Math.sin(a);
  const v =
      Y * Math.cos(b) +
      Math.tanh((d * Math.sin(b)) / (scene.h * 0.115)) * scene.h * 0.115,
    dep = d * Math.cos(b) - Y * Math.sin(b);
  const mag = zoom / (1 - dep / (W * 4.8));
  return [W * 0.5 + dx + (mag * u) / Math.cos(a), scene.mid + dy + mag * v];
}
function plate(p, tall, width, col, texture = null, bright = false) {
  const [x, y] = p,
    slant = front ? 0 : width * (0.34 + tilt),
    depth = front ? 0 : Math.max(2, width * 0.32);
  const l = x - width / 2,
    r = x + width / 2,
    a = y - tall * 0.5,
    b = y + tall * 0.5;
  const side = [
    [l - depth, a + slant / 2 - depth * 0.5],
    [l, a + slant / 2],
    [l, b + slant / 2],
    [l - depth, b + slant / 2 - depth * 0.5],
  ];
  const face = [
    [l, a + slant / 2],
    [r, a - slant / 2],
    [r, b - slant / 2],
    [l, b + slant / 2],
  ];
  poly(side, alpha(col, 0.22), alpha(col, 0.58), 0.65);
  poly(
    [side[0], face[0], face[1], [r - depth, a - slant / 2 - depth * 0.5]],
    alpha(col, 0.54),
    alpha(col, 0.83),
    0.6,
  );
  const grad = g.createLinearGradient(l, a, r, b);
  grad.addColorStop(0, alpha(col, 0.49));
  grad.addColorStop(0.46, alpha(col, 0.13));
  grad.addColorStop(1, alpha(col, 0.36));
  poly(face, "#0b1721", null);
  poly(face, grad, alpha(col, bright ? 0.96 : 0.72), 0.8);
  if (texture) {
    g.save();
    g.clip();
    g.globalAlpha = 0.35;
    g.drawImage(texture, l, a - slant / 2, width, tall + slant);
    g.restore();
  }
}
// Two offset planes per block. Each lane is the same position in consecutive
// decoder states, running through the attention and feed-forward sublayers.
function stack() {
  targets = [];
  routes = [];
  const pad = Math.max(14, W * 0.039),
    extra = clamp(W * 0.094, 32, 115),
    step = (W - pad * 2 - extra) / 24;
  const focus = traceLayer(),
    height = band - 60,
    mid = 32 + height * 0.5;
  const editsNow = traceJob?.edits?.filter((e) => e.on) ?? active();
  // In a completed trace route the strongest earlier source positions from the
  // selected head group across the stack. Live frames use recent positions until
  // the matching head sample is available.
  const bundle =
    graph?.position === indexT && graph.layer === focus
      ? graph.groups[+$("headGroup").value]
      : null;
  const prior = bundle
    ? bundle.ids
        .map((pos, j) => {
          const coeff = bundle.weights.map((row) => row[j]);
          const v = coeff.reduce((a, b) =>
            Math.abs(a) >= Math.abs(b) ? a : b,
          );
          return { pos, v, head: 4 * +$("headGroup").value + coeff.indexOf(v) };
        })
        .filter((x) => x.pos < indexT)
        .sort((a, b) => Math.abs(b.v) - Math.abs(a.v))
        .slice(0, 4)
    : [];
  const lanes = bundle
    ? [{ pos: indexT }, ...prior]
    : Array.from(
        { length: frameAt() ? Math.min(5, indexT + 1) : 0 },
        (_, k) => ({ pos: indexT - k }),
      );
  const lastN = lanes.length;
  const gap = height * 0.125;
  const z = front ? 0 : clamp(angle * 0.88, -0.54, 0.54);
  // Keep every block pickable at narrow widths. Give each plate a projected
  // front, side and top, tapering planes with their camera-space depth.
  const perspective = (u) => 1 / (1 + (u - 12) * z * 0.026);
  const center = (u) => [
    pad + step * u + extra * clamp(u - focus, 0, 1),
    mid - (u - 12) * z * height * 0.019,
  ];
  const drift = (k, u, axis) => {
    const v = traceJob.frames[lanes[k].pos][3][u * 4 + axis];
    return Math.sqrt(v / (0.08 + v));
  };
  const lane = (i, s, k) => {
    const [x, y] = center(i + s);
    const base = (k - (lastN - 1) / 2) * gap * perspective(i + s);
    const elevation = drift(k, i, s < 0.5 ? 0 : 3);
    return [x, y + base + gap * (0.53 - elevation) * 0.75];
  };
  for (let i = 0; i < 24; i++) {
    const full = info.types[i] === "full_attention",
      sel = i === focus,
      marked = hot?.id === "layer" + i;
    const changed = editsNow.filter((e) => group(e.key) === i);
    const color = changed.length
      ? negColor
      : sel
        ? gold
        : marked
          ? white
          : "#526c8c";
    const p = center(i + 0.5),
      span = step + (sel ? extra : 0);
    targets.push({
      id: "layer" + i,
      i,
      center: p,
      span,
      tip:
        "L" +
        i +
        " · " +
        (full ? "Full" : "Linear") +
        " attention\nAttention " +
        number(unit(i, 1)) +
        " · MLP " +
        number(unit(i, 2)) +
        " RMS\nClick to focus · Double-click for neurons",
    });
    if (sel || marked || changed.length)
      rect(
        p[0] - span * 0.5,
        29,
        span,
        band - 32,
        4,
        alpha(color, 0.095),
        alpha(color, 0.54),
      );
    const pair = [];
    for (let k = 0; k < 2; k++) {
      const impacted = changed.some(
        (e) => Number(e.key.includes(".mlp.")) === k,
      );
      const col = impacted
        ? negColor
        : sel
          ? gold
          : k
            ? purple
            : full
              ? aqua
              : blue;
      const v = unit(i, k + 1),
        rel = v / (unit(i, 0) || 1);
      const boost = frameAt() ? Math.sqrt(rel / (0.42 + rel)) : 0.5;
      const h = height * (0.48 + boost * 0.26) * perspective(i);
      const x = p[0] + (k ? 1 : -1) * span * 0.21,
        y = p[1] + (k ? 1 : -1) * height * 0.066;
      const w = span * (0.308 + 0.13 * Math.abs(z));
      const slant = front
        ? 0
        : Math.min(height * 0.18, w * (0.73 + tilt * 0.5));
      const depth = front ? 0 : step * (0.075 + Math.abs(z) * 0.22);
      const a = [x - w / 2, y - h / 2 + slant / 2],
        b = [x + w / 2, y - h / 2 - slant / 2],
        c = [b[0], b[1] + h],
        d = [a[0], a[1] + h];
      const corners = [a, b, c, d];
      const back = corners.map(([X, Y]) => [X - depth, Y - depth * 0.55]);
      poly([a, b, back[1], back[0]], alpha(col, 0.82), alpha(col, 0.98), 0.65);
      poly([a, d, back[3], back[0]], alpha(col, 0.24), alpha(col, 0.62), 0.6);
      const grad = g.createLinearGradient(0, a[1], 0, d[1]);
      grad.addColorStop(0, alpha(col, k ? 0.24 : 0.69));
      grad.addColorStop(0.5, alpha(col, 0.115));
      grad.addColorStop(1, alpha(col, k ? 0.63 : 0.2));
      poly(corners, grad, alpha(col, sel ? 0.94 : 0.72), sel ? 1 : 0.7);
      if (tiles[i * 2 + k]) {
        g.save();
        g.clip();
        g.globalAlpha = impacted ? 0.04 : sel ? 0.32 : 0.16;
        g.transform(1, -slant / w, 0, 1, ...a);
        g.drawImage(tiles[i * 2 + k], 0, 0, w, h);
        g.restore();
      }
      if (sel || marked) {
        for (let row = 1; row < 9; row++) {
          const yy = (h * row) / 9;
          poly(
            [
              [a[0], a[1] + yy],
              [b[0], b[1] + yy],
            ],
            null,
            alpha(col, 0.28),
            0.6,
          );
        }
      }
      // Residual bypasses alternate above and below the two projections.
      const A = center(i + k * 0.5),
        B = center(i + (k + 1) * 0.5),
        rise = (k ? 1 : -1) * height * 0.49;
      const curve = [
        A,
        [A[0] - step * 0.17, y + rise],
        [B[0] + step * 0.17, y + rise],
        B,
      ];
      path(curve, alpha(col, 0.45), 0.88);
      pair.push(curve);
    }
    routes.push(pair);
    if (
      sel ||
      marked ||
      changed.length ||
      ((i % 4 === 0 || i === 23) && Math.abs(focus - i) > 1 && step > 17)
    ) {
      textAt(
        sel && W > 490 ? "L" + i + " · " + (full ? "Full" : "Linear") : "L" + i,
        p[0],
        band - 11,
        sel || marked || changed.length ? color : quiet,
        10,
      );
    } else if (step <= 17 && i % 4 === 0 && Math.abs(focus - i) > 1)
      textAt(i, p[0], band - 11, quiet, 9);
  }
  for (let k = lastN - 1; k >= 0; k--) {
    for (let i = 0; i < 24; i++) {
      const a = lane(i, 0, k),
        b = lane(i, 1, k);
      const strength = drift(k, i, 3),
        col = k ? "#78bded" : "#f4faff";
      const pts = bend(a, b, 0);
      path(
        pts,
        alpha(col, k ? 0.25 + 0.4 * strength : 0.91),
        k ? 0.6 + 0.65 * strength : 1.45,
      );
      circle(g, a, k ? 1.15 : 1.85, k ? "#a3d7ff" : white, "#0b141e", 0.65);
      if (i === 23) circle(g, b, k ? 1.5 : 2.3, col);
    }
  }
  if (prior.length) {
    const max = Math.max(...prior.map((s) => Math.abs(s.v))) || 1;
    const b = lane(focus, 1, 0);
    for (const [k, t] of prior.entries()) {
      if (!t.v) continue;
      const a = lane(focus, 0, k + 1),
        col = t.v < 0 ? negColor : posColor;
      const weight = Math.sqrt(Math.abs(t.v) / max);
      const pts = bend(a, b);
      path(pts, alpha(col, 0.12), 5 * weight);
      path(pts, alpha(col, 0.35 + 0.6 * weight), 0.65 + 1.6 * weight);
      circle(g, a, 2.4, col);
    }
    circle(g, b, 3, white);
    targets[focus].tip =
      "L" +
      focus +
      " · Strongest displayed head per source" +
      prior
        .map(
          (t) =>
            "\n" +
            piece(traceJob.frames[t.pos][1]).slice(0, 10) +
            " #" +
            (t.pos + 1) +
            "  H" +
            t.head +
            "  " +
            number(t.v),
        )
        .join("");
  }
  const l = targets[focus].center[0];
  poly(
    [
      [l - 4, band - 1],
      [l + 4, band - 1],
      [l, band - 5],
    ],
    gold,
  );
}
function groupOptions() {
  const i = traceLayer(),
    full = info.types[i] === "full_attention",
    field = $("headGroup");
  const total = full ? 2 : 4;
  if (field.options.length !== total) {
    const prior = +field.value || 0;
    field.replaceChildren(
      ...Array.from(
        { length: total },
        (_, j) => new Option("Heads " + 4 * j + "–" + (4 * j + 3), j),
      ),
    );
    field.value = String(Math.min(total - 1, prior));
  }
  const tag = [
    i,
    full,
    graph?.position,
    graph?.kind,
    probeError,
    live,
    traceJob?.trace,
  ].join("-");
  if (geometryId === tag) return;
  geometryId = tag;
  const n = $("probeName");
  n.replaceChildren(
    el("b", "L" + i),
    el("span", full ? "Full attention" : "Linear attention"),
  );
  if (graph) {
    const t = traceJob.frames[graph.position];
    n.append(
      el(
        "small",
        "·  " + piece(t[1]).slice(0, 8) + "  @" + (graph.position + 1),
      ),
    );
  }
}
function circuitScene(data) {
  const { top, bottom, h, mid } = scene,
    compact = W < 500,
    sz = compact ? 9 : 11;
  if (!data) {
    const msg =
      probeError ||
      (live && indexT >= 256
        ? "Long context · Inspect connections after generation"
        : live
          ? "Recording token connections…"
          : frameAt()
            ? "Reading connections…"
            : "Send a message to trace this layer.");
    textAt(msg, W / 2, mid, quiet, 12, "center", sans, 400, W - 28);
    return;
  }
  const pack = +$("headGroup").value,
    source = data.groups[pack],
    linear = data.kind === "linear";
  const family = $("branch").value,
    hidden = data.neurons,
    inputs = data.inputs,
    outputs = data.outputs;
  const graphScale = clamp(Math.min(h / 236, W / 625), 0.65, 1.35);
  const radius = clamp(graphScale * 4.7 * zoom, 2.9, 7);
  const place = (x, n, span, depth = 0) =>
    Array.from({ length: n }, (_, j) =>
      project(x, n === 1 ? 0 : span * (j / (n - 1) - 0.5), depth),
    );
  const tokenPts = place(0.164, source.ids.length, 0.56);
  const heads = place(0.293, 4, 0.52, -0.022);
  const xs = place(0.49, 7, 0.61);
  const ns = place(0.679, 9, 0.74, 0.027);
  const ys = place(0.864, 7, 0.61);
  const leftSum = project(0.393, 0),
    rightSum = project(0.955, 0);
  const port = (id, p, r, tip, action, extra = {}) =>
    vertices.push({ id, p, r, tip, action, ...extra });
  const sumColor = alpha(gold, 0.86);
  const skip = (a, b, y) => {
    const pts = [a, [a[0] + 6, y], [b[0] - 6, y], b];
    path(pts, sumColor, 1.35);
    const arrow = along(pts, 0.86);
    poly(
      [
        [arrow[0] - 5, arrow[1] - 1],
        [arrow[0] + 1, arrow[1] + 4],
        [arrow[0] + 2, arrow[1] - 4],
      ],
      gold,
    );
    particles.push({ pts, col: gold, strength: 0.62 });
  };
  // Residual paths carry x and h independently of both branch computations.
  const yRail = mid - h * 0.435 * zoom + dy;
  const a = project(0.08, 0),
    anchor = [a[0], yRail];
  poly([anchor, [leftSum[0] - 11, yRail]], null, sumColor, 1.2);
  path(
    [
      [leftSum[0] - 11, yRail],
      [leftSum[0], yRail],
      [leftSum[0], yRail],
      [leftSum[0], leftSum[1]],
    ],
    sumColor,
    1.2,
  );

  circle(g, anchor, 3, gold);
  textAt("x", anchor[0] - 9, yRail, gold, 11);
  skip(leftSum, rightSum, mid - h * 0.59 * zoom + dy);
  if (h > 205 && W > 525) {
    textAt("x + Attn", leftSum[0] - 29, yRail - 9, gold, 10);
    textAt("h + MLP", mix(leftSum[0], rightSum[0], 0.3), yRail - 9, gold, 10);
  }
  const tipEq = (k, i, j, v, feat) =>
    k +
    " [" +
    i +
    ", " +
    j +
    "]\nW " +
    number(v) +
    " × " +
    number(feat) +
    " = " +
    number(v * feat) +
    "\nClick to edit in 3D";
  function web(A, B, vals, prefix, sourceValues, explain, action) {
    const powers = vals.map((row) =>
      row.map((v, j) => Math.abs(v * (sourceValues?.[j] ?? 1))),
    );
    const maximum = Math.max(...powers.flat()) || 1;
    for (let i = 0; i < B.length; i++)
      for (let j = 0; j < A.length; j++) {
        const value = vals[i][j],
          product = value * (sourceValues?.[j] ?? 1);
        if (!product) continue;
        const id = prefix + i + "-" + j;
        const strength = Math.sqrt(powers[i][j] / maximum);
        const col = product > 0 ? posColor : negColor;
        const pts = bend(A[j], B[i], (i / (B.length - 1) - 0.5) * radius * 1.8);
        const focus = hot?.id === id;
        links.push({
          id,
          pts,
          col,
          strength,
          focus,
          a: A[j],
          b: B[i],
          tip: () => explain(i, j, value),
          action: () => action(i, j),
        });
      }
  }
  const openHead = (i) => {
    focusHead = i;
    $("connections").click();
  };
  web(
    tokenPts,
    heads,
    source.weights,
    "att",
    null,
    (i, j, v) =>
      "Position " +
      (source.ids[j] + 1) +
      " → Head " +
      (pack * 4 + i) +
      "\n" +
      (linear ? "Signed mixing " + number(v) : "Attention " + percent(v)) +
      "\nClick for all source positions",
    (i) => openHead(i),
  );
  const openWeight = (k, i, j) => {
    const t = "layers." + data.layer + ".mlp." + k + "_proj.weight";
    if (!live && !fanView) seek(data.position);
    openFan(t, i, j);
  };
  web(
    xs,
    ns,
    data.edges[family],
    "mlp",
    inputs.values,
    (i, j, v) =>
      tipEq(
        family + "_proj",
        hidden.ids[i],
        inputs.ids[j],
        v,
        inputs.values[j],
      ),
    (i, j) => openWeight(family, hidden.ids[i], inputs.ids[j]),
  );
  web(
    ns,
    ys,
    data.edges.down,
    "out",
    hidden.values,
    (i, j, v) =>
      tipEq("down_proj", outputs.ids[i], hidden.ids[j], v, hidden.values[j]),
    (i, j) => openWeight("down", outputs.ids[i], hidden.ids[j]),
  );
  // The neutral bundles are architectural connections, not per-head contributions.
  for (const [ports, dest, reverse, col] of [
    [heads, leftSum, false, blue],
    [xs, leftSum, true, blue],
    [ys, rightSum, false, purple],
  ]) {
    for (const p of ports) {
      const pts = reverse ? bend(dest, p) : bend(p, dest);
      path(pts, alpha(col, 0.46), 1.05);
    }
  }
  const hoveredLink = links.find((e) => e.id === hot?.id);
  const activeNodes = new Set([hoveredLink?.a, hoveredLink?.b]);
  links.sort((a, b) => a.strength - b.strength);
  for (const e of links) {
    const active = e.focus || nodeFocus(e, hot, tokenPts, heads, xs, ns, ys);
    if (active) {
      activeNodes.add(e.a);
      activeNodes.add(e.b);
    }
    const mute = hot && hot.id.slice(0, 5) !== "layer" && !active;
    const opacity = mute ? 0.08 : active ? 0.98 : 0.095 + 0.82 * e.strength;
    const width = active ? 2.5 : 0.55 + 1.95 * e.strength;
    if (e.strength > 0.64 && !mute) path(e.pts, alpha(e.col, 0.075), width + 4);
    path(e.pts, alpha(e.col, opacity), width);
  }
  for (const prefix of ["att", "mlp", "out"]) {
    const group = links.filter((l) => l.id.startsWith(prefix));
    particles.push(...group.slice(-4));
    if (!group.length) {
      const [p, q] =
        prefix === "out"
          ? [ns, ys]
          : prefix === "att"
            ? [tokenPts, heads]
            : [xs, ns];
      textAt("0 links", mix(p[0][0], q[0][0], 0.5), mid, negColor, sz);
    }
  }
  const titleY = top - 13;
  // The column labels are kept in screen space for legibility while orbiting.
  const header = (arr, title, detail, xOffset = 0) => {
    const x = arr[0][0] + xOffset;
    textAt(title, x, titleY, white, sz, "center", sans, 550);
    if (h >= 180)
      textAt(detail, arr.at(-1)[0] + xOffset, bottom - 3, quiet, sz - 1);
  };
  header(tokenPts, "Sources", linear ? "mix" : "softmax", -W * 0.058);
  header(heads, "Heads", "×" + (linear ? 16 : 8));
  header(xs, compact ? "Norm" : "RMSNorm", "1,024");
  header(ns, "SwiGLU", "3,584");
  header(ys, "Down", "1,024");
  for (let j = 0; j < tokenPts.length; j++) {
    const p = tokenPts[j],
      idx = source.ids[j],
      f = traceJob.frames[idx],
      id = "token" + j,
      active = activeNodes.has(p) || hot?.id === id,
      selected = idx === data.position;
    const x = p[0],
      y = p[1],
      w = clamp(W * 0.124, 39, 115) * zoom;
    const rh = Math.min(23, h * 0.112) * zoom;
    rect(
      x - w,
      y - rh / 2,
      w,
      rh,
      4,
      selected ? "#383123" : "#222a33",
      active ? white : selected ? gold : "#435567",
    );
    const t = piece(f[1]),
      chars = Math.max(3, Math.floor((w - 9) / (sz * 0.62)));
    textAt(
      t.length > chars ? t.slice(0, chars - 1) + "…" : t,
      x - w * 0.5,
      y + 0.5,
      selected ? gold : "#b6dbfa",
      sz,
      "center",
      mono,
      400,
      w - 8,
    );
    circle(g, p, active ? 4 : 2.5, active ? white : blue);
    port(
      id,
      p,
      9,
      "Position " +
        (idx + 1) +
        " · " +
        f[2] +
        "\n" +
        t +
        "  #" +
        f[0] +
        "\nClick to follow this token",
      () => seek(idx),
      { box: [x - w, y - rh / 2, w, rh] },
    );
  }
  for (let j = 0; j < heads.length; j++) {
    const p = heads[j],
      id = "head" + j,
      col = hot?.id === id || activeNodes.has(p) ? white : blue;
    const hw = clamp(W * 0.037, 16, 32) * zoom,
      hh = Math.min(24, h * 0.084) * zoom;
    plate(p, hh, hw, col, tiles[data.layer * 2]);
    rect(p[0] - hw * 0.54, p[1] - 7, hw * 1.07, 14, 3, "#0d2234", null);
    textAt("H" + (4 * pack + j), ...p, col, sz, "center", mono, 600, hw);
    port(
      id,
      p,
      Math.max(hw, hh) * 0.65,
      "Head " +
        (4 * pack + j) +
        " · " +
        (linear ? "Linear memory" : "Full attention") +
        "\nClick to inspect every source",
      () => openHead(j),
    );
  }
  for (const [p, v, tag, caption, col] of [
    [xs, inputs, "x", "Normalized channel", blue],
    [ns, hidden, "n", "Gated neuron", purple],
    [ys, outputs, "y", "Down projection", blue],
  ]) {
    const max = Math.max(...v.values.map(Math.abs)) || 1;
    const r = radius * 2.25;
    const shell = (x, y) =>
      p === ns
        ? project(0.679 + x, 0.74 * y, 0.027)
        : project((p === xs ? 0.49 : 0.864) + x, 0.61 * y);
    const a = (r / W) * 1.1;
    const corners = [
      shell(-a, -0.56),
      shell(a, -0.56),
      shell(a, 0.56),
      shell(-a, 0.56),
    ];
    const rear = front
      ? corners
      : corners.map(([x, y]) => [x - angle * 31, y - tilt * 37]);
    poly(rear, alpha(col, 0.06), alpha(col, 0.29), 0.65);
    for (let i = 0; i < 4; i++)
      poly([rear[i], corners[i]], null, alpha(col, 0.42), 0.8);
    poly(
      [rear[0], rear[1], corners[1], corners[0]],
      alpha(col, 0.38),
      alpha(col, 0.54),
      0.7,
    );
    poly(
      [rear[0], rear[3], corners[3], corners[0]],
      alpha(col, 0.17),
      alpha(col, 0.34),
      0.6,
    );
    poly(corners, alpha(col, 0.1), alpha(col, 0.6), 0.8);
    for (let j = 0; j < p.length; j++) {
      const c = p[j],
        id = tag + j,
        selected = activeNodes.has(c) || hot?.id === id;
      const strength = Math.sqrt(Math.abs(v.values[j]) / max);
      const size = radius * (0.64 + 0.5 * strength) + (selected ? 1 : 0);
      const color = selected ? white : !v.values[j] ? "#798691" : col;
      const shine = g.createRadialGradient(
        c[0] - size * 0.35,
        c[1] - size * 0.4,
        0,
        ...c,
        size * 1.3,
      );
      shine.addColorStop(0, white);
      shine.addColorStop(0.34, color);
      shine.addColorStop(1, "#121723");
      circle(g, c, size + 2, alpha(color, 0.13));
      circle(g, c, size, shine, color, 0.9);
      port(
        id,
        c,
        size + 4,
        caption +
          " " +
          v.ids[j] +
          "\nActivation " +
          v.values[j] +
          "\nClick to inspect " +
          (tag === "x" ? family : "down") +
          "_proj",
        () => {
          const neuron = tag === "n" ? v.ids[j] : hidden.ids[0];
          if (tag === "x") openWeight(family, neuron, v.ids[j]);
          else
            openWeight("down", tag === "y" ? v.ids[j] : outputs.ids[0], neuron);
        },
      );
    }
  }
  for (const [p, id, title] of [
    [leftSum, "sum1", "h = x + Attention(RMSNorm(x))"],
    [rightSum, "sum2", "y = h + MLP(RMSNorm(h))"],
  ]) {
    const r = Math.max(7, radius * 1.93);
    circle(g, p, r + 3, alpha(gold, 0.1));
    circle(g, p, r, "#261f18", gold, 1.2);
    textAt("+", ...p, gold, r * 1.52);
    port(id, p, r + 3, title + "\nClick for layer measurements", () =>
      openHead(0),
    );
  }
}
function nodeFocus(e, hit, ...cols) {
  if (!hit) return false;
  const m = /^(token|head|x|n|y)(\d+)$/.exec(hit.id);
  if (!m) return false;
  const p = cols[["token", "head", "x", "n", "y"].indexOf(m[1])][+m[2]];
  return p === e.a || p === e.b;
}
function render() {
  frame = 0;
  W = canvas.clientWidth;
  H = canvas.clientHeight;
  if (!W || !H || view || !info) return;
  syncCircuit();
  pixel = Math.min(devicePixelRatio, 2);
  for (const surface of [canvas, pulse]) {
    if (
      surface.width !== Math.round(W * pixel) ||
      surface.height !== Math.round(H * pixel)
    ) {
      surface.width = Math.round(W * pixel);
      surface.height = Math.round(H * pixel);
    }
  }
  g.setTransform(pixel, 0, 0, pixel, 0, 0);
  g.clearRect(0, 0, W, H);
  g.lineCap = "round";
  g.lineJoin = "round";
  if (frameAt() !== pictureToken) {
    pictureToken = frameAt();
    hideTip();
  }
  links = [];
  vertices = [];
  particles = [];
  if (fanView) {
    renderFan();
    return;
  }
  setCamera();
  groupOptions();
  stack();
  g.save();
  g.beginPath();
  g.rect(0, band + 42, W, H - band - 42 - (H < 410 ? 65 : 78));
  g.clip();
  circuitScene(graph);
  g.restore();
  animateGraph();
}

function animateGraph() {
  if (!W || view || fanView || document.hidden) return;
  ctx.setTransform(pixel, 0, 0, pixel, 0, 0);
  ctx.clearRect(0, 0, W, H);
  const t = performance.now(),
    running = (playing || (live && following)) && frameAt();
  const layerIdx = clamp(Math.floor(stage), 0, 23);
  const token = frameAt();
  const label = token
    ? (traceJob.edits.some((e) => e.on)
        ? "Edited · "
        : traceJob === last?.baseline
          ? "Original · "
          : "") +
      piece(token[1]).slice(0, 15) +
      " · " +
      (running ? "L" + layerIdx : "position " + (indexT + 1))
    : "";
  if ($("tracedPiece").textContent !== label)
    $("tracedPiece").textContent = label;
  if (running && routes.length) {
    const route = routes[layerIdx],
      phase = (stage - layerIdx) * 2;
    for (const pathData of route) path(pathData, "#f2fdff", 1.9, ctx);
    const marker = along(route[phase >= 1 ? 1 : 0], phase % 1);
    circle(ctx, marker, 9, "#6fdfff3b");
    circle(ctx, marker, 4, "#fbfeff", "#6acaff", 1.6);
  }
  if (
    !graph ||
    !running ||
    matchMedia("(prefers-reduced-motion: reduce)").matches
  )
    return;
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, band + 42, W, H - band - 42 - (H < 410 ? 65 : 78));
  ctx.clip();
  for (const [j, e] of particles.entries()) {
    const u = (t / 1950 + j * 0.209) % 1;
    const p = along(e.pts, u);
    circle(ctx, p, 4.4, alpha(e.col, 0.18));
    circle(ctx, p, 1.9, e.col);
  }
  ctx.restore();
}
function hitObject(x, y) {
  if (fanView) return fanHit(x, y);
  if (y >= 26 && y <= band) {
    return targets.find((t) => Math.abs(t.center[0] - x) <= t.span * 0.5);
  }
  if (y <= band + 42 || y >= H - 65) return;
  for (const v of vertices) {
    if (Math.hypot(v.p[0] - x, v.p[1] - y) <= v.r) return v;
    if (v.box) {
      const [a, b, w, h] = v.box;
      if (x >= a && x <= a + w && y >= b && y <= b + h) return v;
    }
  }
  // Find the nearest actual curved segment in screen space.
  let distance = 5,
    best;
  for (const l of links) {
    const p = l.pts;
    if (
      x < Math.min(p[0][0], p[3][0]) - 4 ||
      x > Math.max(p[0][0], p[3][0]) + 4
    )
      continue;
    let a = p[0];
    for (let j = 1; j <= 17; j++) {
      const b = along(p, j / 17),
        u = b[0] - a[0],
        v = b[1] - a[1];
      const f = clamp(
        ((x - a[0]) * u + (y - a[1]) * v) / (u * u + v * v || 1),
        0,
        1,
      );
      const d = Math.hypot(x - a[0] - u * f, y - a[1] - v * f);
      if (d < distance) {
        distance = d;
        best = l;
      }
      a = b;
    }
  }
  return best;
}
function hideTip() {
  if (fanView && hot) highlightWire(null);
  hot = null;
  $("graphTip").hidden = true;
  canvas.style.cursor = "grab";
}
function hoverGraph(x, y) {
  const found = hitObject(x, y);
  if (!found) {
    if (hot) {
      hideTip();
      if (!fanView) draw();
    }
    return;
  }
  const changed = hot?.id !== found.id;
  hot = found;
  canvas.style.cursor = "pointer";
  const tip = $("graphTip");
  if (changed) {
    tip.textContent = typeof hot.tip === "function" ? hot.tip() : hot.tip;
    tip.hidden = false;
    if (fanView) highlightWire(found);
    else draw();
  }
  const tw = tip.offsetWidth,
    th = tip.offsetHeight;
  tip.style.left =
    clamp(x + 15 + tw < W ? x + 15 : x - tw - 13, 5, W - tw - 5) + "px";
  tip.style.top =
    clamp(y > th + 20 ? y - th - 12 : y + 18, 4, H - th - 4) + "px";
}
function zoomTo(v, x = W / 2, y = scene?.mid || H / 2) {
  if (v >= 1.65) {
    const t = hitObject(x, y);
    if (t?.i != null && t.i !== layer) selectGroup(t.i);
    hideTip();
    if (t?.id.startsWith("out") || t?.id.startsWith("mlp")) t.action();
    else enterLayer();
    fit();
    return;
  }
  const next = clamp(v, 0.7, 1.79);
  if (y > band + 42) {
    dx += (x - W / 2 - dx) * (1 - next / zoom);
    dy += (y - scene.mid - dy) * (1 - next / zoom);
  }
  zoom = next;
  $("zoom").textContent = Math.round(zoom * 100) + "%";
  hideTip();
  draw();
}
canvas.onwheel = (e) => {
  e.preventDefault();
  if (fanView) return fanWheel(e);
  const target = hitObject(e.offsetX, e.offsetY);
  if (e.deltaY < 0 && target?.i != null && target.i !== layer)
    selectGroup(target.i);
  zoomTo(zoom * Math.exp(-e.deltaY * 0.0026), e.offsetX, e.offsetY);
};
$("minus").onclick = () => zoomTo(zoom / 1.28);
$("plus").onclick = () => zoomTo(zoom * 1.28);
canvas.onpointerdown = (e) => {
  canvas.setPointerCapture(e.pointerId);
  drag = {
    x: e.offsetX,
    y: e.offsetY,
    angle,
    tilt,
    dx,
    dy,
    pan: e.shiftKey,
    moved: false,
  };
};
canvas.onpointermove = (e) => {
  const x = e.offsetX,
    y = e.offsetY;
  if (!drag) {
    hoverGraph(x, y);
    return;
  }
  const a = x - drag.x,
    b = y - drag.y;
  if (Math.hypot(a, b) > 3) drag.moved = true;
  if (!drag.moved) return;
  if (front && !drag.pan) frontView(false);
  hideTip();
  canvas.style.cursor = "grabbing";
  if (fanView) {
    fanOrbit(a, b);
    return;
  }
  if (drag.pan) {
    dx = drag.dx + a;
    dy = drag.dy + b;
  } else {
    angle = clamp(drag.angle + a * 0.005, -0.95, 0.95);
    tilt = clamp(drag.tilt + b * 0.003, -0.48, 0.48);
  }
  draw();
};
canvas.onpointerup = (e) => {
  const click = drag && !drag.moved;
  drag = null;
  hideTip();
  draw();
  if (!click) return;
  const z = hitObject(e.offsetX, e.offsetY);
  if (z?.i != null) {
    selectGroup(z.i);
    return;
  }
  if (fanView) {
    z?.action?.();
    return;
  }
  if (z?.action) {
    if (live && !/^(mlp|out|[xny]\d)/.test(z.id)) {
      toast("Inspect individual connections when the run finishes.");
      return;
    }
    if (graph && z.i == null && !live) seek(graph.position);
    z.action();
  }
};
canvas.onpointerleave = () => {
  if (!drag) {
    hideTip();
    if (!fanView) draw();
  }
};
canvas.onpointercancel = () => {
  drag = null;
  hideTip();
  draw();
};
canvas.ondblclick = (e) => {
  const z = hitObject(e.offsetX, e.offsetY);
  if (!fanView && z?.i != null) enterLayer();
};
$("headGroup").onchange = () => {
  focusHead = 0;
  hideTip();
  draw();
};
$("branch").onchange = () => {
  hideTip();
  draw();
};
$("probeName").onclick = () => $("connections").click();
$("graphInfo").onclick = () =>
  modal(
    "Reading the connections",
    el("b", "Decoder overview"),
    el(
      "p",
      "Each layer adds attention to its input, then adds an MLP update. The brightest lane follows the chosen position. Up to four other lanes follow earlier sources. Colored links in the expanded layer show the strongest displayed head per source. During live playback, frames between samples show recent positions. Lane height within each track reflects state RMS. Plate heights scale with branch RMS relative to input. Blue marks linear attention, turquoise marks full attention and purple marks the MLP. Gold marks the selected layer and coral marks edits.",
    ),
    el("b", "Source positions → heads"),
    el(
      "p",
      "Each group shows up to five positions with the largest absolute mixing coefficient across the four heads. Full attention uses probabilities. Linear attention uses signed coefficients on post-convolution values. Select a head for its complete list.",
    ),
    el("b", "RMSNorm → SwiGLU → Down"),
    el(
      "p",
      "For this token, the graph selects the seven largest normalized inputs, nine gated neurons and seven down-projection outputs by absolute value. Switch between the gate and up projections. Hover to see the product of a weight and its input. Click to expand the neuron and edit its weight in 3D.",
    ),
    el("b", "Strength and sign"),
    el(
      "p",
      "Width scales with the square root of absolute strength within each bundle. Mint is positive and coral is negative. Zero links are omitted. Gold carries residuals. Blue and violet paths show structural joins across all heads or channels. A link alone cannot establish the cause of a prediction.",
    ),
    el(
      "p",
      "During generation the graph samples the initial layer through position 256. Replay and paused inspection use the recorded token and selected layer. The position beside the layer identifies the displayed sample.",
      "tip",
    ),
  );
