const $ = (id) => document.getElementById(id);
const paths = {
  matrix: "M3 3h18v18H3zM3 9h18M3 15h18M9 3v18M15 3v18",
  nodes:
    "M7 12a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0ZM22 5a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0ZM22 19a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0ZM7 11l10-5M7 13l10 5",
  chat: "M21 12a9 9 0 0 1-9 9 10 10 0 0 1-4-.9l-5 1 1-5A9 9 0 1 1 21 12Z",
  pen: "m15 5 4 4M4 20l5-1L21 7l-4-4L5 15z",
  send: "M12 20V4m-7 7 7-7 7 7",
  cube: "M12 2 2.7 7.3v10L12 22l9.3-4.7v-10L12 2Zm0 20V12L3 7.5M12 12l9-4.5",
  down: "m6 9 6 6 6-6",
  download: "M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
  history: "M3 11a9 9 0 1 1 2 7M3 5v6h6m3-4v6l4 2",
  reset: "M4 10a8.5 8.5 0 1 1 1 7M4 4v6h6",
  terminal: "m4 5 6 6-6 6m9 1h7",
  trash: "M4 6h16M9 6V3h6v3M6 6l1 15h10l1-15M10 10v7m4-7v7",
  sliders:
    "M4 7h9m4 0h3M4 17h3m4 0h9M17 7a2 2 0 1 0-4 0 2 2 0 1 0 4 0ZM11 17a2 2 0 1 0-4 0 2 2 0 1 0 4 0Z",
  tune: "M7 3v3m0 4v11M17 3v11m0 4v3M9 8a2 2 0 1 0-4 0 2 2 0 1 0 4 0Zm10 8a2 2 0 1 0-4 0 2 2 0 1 0 4 0Z",
  play: "M6 4 20 12 6 20Z",
  stop: "M5 5H19V19H5Z",
  expand: "M9 4H4v5m11-5h5v5M4 15v5h5m6 0h5v-5",
  help: "M22 12a10 10 0 1 0-20 0 10 10 0 1 0 20 0ZM9 9a3 3 0 1 1 4 3c-1 .5-1 1-1 2m0 3h.01",
  minus: "M5 12h14",
  plus: "M5 12h14M12 5v14",
  fit: "M3 8V5q0-2 2-2h3m8 0h3q2 0 2 2v3M3 16v3q0 2 2 2h3m8 0h3q2 0 2-2v-3M15 12a3 3 0 1 0-6 0 3 3 0 1 0 6 0Z",
  rotate: "M9 8 6 11 3 8m3 3C6 3 18 3 18 11M3 14c-5 7 23 7 18 0M14 16l3 3-3 3",
  output: "M3 5h18v14H3zM7 9l3 3-3 3m6 0h4",
  arrow: "M20 17H5V6m-4 4 4-4 4 4",
  copy: "M8 8h13v13H8zM4 16H3V3h13v1",
  layers: "m2 7 10-5 10 5-10 5L2 7Zm0 5 10 5 10-5M2 17l10 5 10-5",
  undo: "m8 5-5 5 5 5m-5-5h11a6 6 0 0 1 6 6v2",
  redo: "m16 5 5 5-5 5m5-5H10a6 6 0 0 0-6 6v2",
  cpu: "M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3M19 9h3m-3 6h3",
  x: "M6 6l12 12M6 18 18 6",
};
const icon = (id) =>
  '<svg viewBox="0 0 24 24" fill="' +
  (["play", "stop"].includes(id) ? "currentColor" : "none") +
  '" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="' +
  paths[id] +
  '"/></svg>';
document
  .querySelectorAll("[data-i]")
  .forEach((e) => (e.innerHTML = icon(e.dataset.i)));
const el = (type, content, cls) => {
  const e = document.createElement(type);
  if (content != null) e.textContent = content;
  if (cls) e.className = cls;
  return e;
};
function btn(text, fn, cls) {
  const b = el("button", text, cls);
  b.onclick = fn;
  return b;
}
const clamp = (n, a, b) => Math.max(a, Math.min(b, n));
const close = () => $("modal").close();
$("close").onclick = close;
$("modal").onclick = (e) => {
  if (
    (e.target === $("modal") &&
      e.clientX < $("modal").getBoundingClientRect().left) ||
    (e.target === $("modal") &&
      e.clientX > $("modal").getBoundingClientRect().right)
  )
    close();
};
function modal(title, ...nodes) {
  $("modalTitle").textContent = title;
  $("modalBody").replaceChildren(...nodes);
  $("modal").showModal();
  $("modal").scrollTop = 0;
}
function choice(title, info, fn) {
  let b = btn(
    "",
    () => {
      close();
      fn();
    },
    "choice",
  );
  b.append(el("b", title), el("span", info));
  return b;
}
let toastTimer;
function toast(s) {
  $("toast").textContent = s;
  $("toast").style.display = "block";
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => ($("toast").style.display = "none"), 3000);
}
