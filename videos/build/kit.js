// Drawing helpers. Every helper takes the steps in which the element is visible ("3" = from 3 on, "3-5", "4-4").
const root = document.getElementById("root");
const add = html => root.insertAdjacentHTML("beforeend", html);
const S = (show, delay) => `${show === undefined ? "" : `data-show="${show}"`} ${delay ? `data-delay="${delay}"` : ""}`;
const px = (x, y, w, h) => `left:${x}px;top:${y}px;` + (w ? `width:${w}px;` : "") + (h ? `height:${h}px;` : "");
// delay of the n-th "|" in the narration of a step (cues.py); a scene sets SCENE to its chapter id
const at = (step, n) => Math.max(0, ((typeof CUES !== "undefined" && CUES[SCENE]?.[step]?.[n - 1]) ?? n * 1500) - 250);
const ats = (step, n, from = 1) => Array.from({ length: n }, (_, i) => at(step, from + i));
const C1 = "var(--c1)", C2 = "var(--c2)", C3 = "var(--c3)";
const fmt = n => n.toLocaleString("en-US");

const chapter = t => add(`<div class="chapter">${t}</div>`);
// {0: "Title", 3: "Next title"}: each title stays until the next one starts
const heads = o => { const k = Object.keys(o).map(Number);
  k.forEach((s, i) => add(`<div class="head" data-show="${s}-${i + 1 < k.length ? k[i + 1] - 1 : 99}">${o[s]}</div>`)); };
const txt = (x, y, html, show, o = {}) => add(`<div class="abs ${o.cls || ""}" ${S(show, o.delay)} ${o.hl ? `data-hl="${o.hl}"` : ""}
  style="${px(x, y, o.w)}font-size:${o.size || 36}px;${o.bold ? "font-weight:700;" : ""}${o.color ? `color:${o.color};` : ""}${o.center ? "text-align:center;" : ""}${o.right ? "text-align:right;" : ""}">${html}</div>`);
const note = (html, show, o = {}) => txt(o.x || 100, o.y || 1000, html, show, { size: 28, color: "var(--muted)", w: 1720, ...o });
const card = (x, y, w, h, title, body, show, o = {}) => add(`<div class="card" ${S(show, o.delay)} ${o.hl ? `data-hl="${o.hl}"` : ""} ${o.dim ? `data-dim="${o.dim}"` : ""}
  style="${px(x, y, w, h)}${o.center ? "text-align:center;" : ""}${o.size ? `font-size:${o.size}px;` : ""}${title ? "" : `display:flex;align-items:center;padding-top:0;padding-bottom:0;${o.center ? "justify-content:center;" : ""}`}">${title ? `<b class="t ${o.c || ""}">${title}</b>${body || ""}` : `<div>${body}</div>`}</div>`);
const sp = t => t.replace(/^ /, '<span class="sp">␣</span>');
// tokens in a row; widths follow the text unless w is given
const toks = (list, x, y, show, o = {}) => { let cx = x; const h = o.h || 84, size = o.size || 42, pos = [];
  list.forEach((t, i) => { const w = o.w || Math.round(t.length * size * .6 + (o.pad ?? 48));
    add(`<div class="tk" ${S(show, (o.delay || 0) + (o.stagger || 0) * i)} ${o.hl && o.hl[i] ? `data-hl="${o.hl[i]}"` : ""} style="${px(cx, y, w, h)}font-size:${size}px">${sp(t)}</div>`);
    pos.push(cx + w / 2); cx += w + (o.gap ?? 14); }); return pos; };
// horizontal bars: rows [{l, v, t, c}]
const hbars = (rows, x, y, o) => { const lw = o.lw || 260, rh = o.rh || 74, bh = o.bh || 38, max = o.max || Math.max(...rows.map(r => r.v)), W = o.w;
  add(`<div class="abs" ${S(o.show, o.delay)} style="${px(x + lw - 2, y - 8, 2, rows.length * rh + 4)}background:var(--line)"></div>`);
  rows.forEach((r, i) => { const w = Math.max(3, r.v / max * W), d = (o.delay || 0) + i * 60, top = y + i * rh;
    txt(x, top - 3, r.l, o.show, { w: lw - 24, right: true, size: o.size || 34, cls: o.mono ? "mono" : "", delay: o.delay });
    add(`<div class="gx" ${S(o.show, d)} style="${px(x + lw, top + 2, w, bh)}background:${r.c || o.c || C1}"></div>`);
    txt(x + lw + w + 18, top - 3, r.t ?? fmt(r.v), o.show, { size: o.size || 34, delay: d + 300, bold: r.b }); }); };
// bars whose values change with the step: states {step: [values]}, labels fixed
const morph = (labels, x, y, o) => { const lw = o.lw || 260, rh = o.rh || 70, bh = o.bh || 36;
  add(`<div class="abs" ${S(o.show)} style="${px(x + lw - 2, y - 8, 2, labels.length * rh + 4)}background:var(--line)"></div>`);
  labels.forEach((l, i) => { const top = y + i * rh;
    txt(x, top - 4, l, o.show, { w: lw - 24, right: true, size: 34, cls: "mono" });
    add(`<div ${S(o.show)} class="abs"><div class="abs morph" data-m="${i}" style="${px(x + lw, top + 2, 3, bh)}background:${o.c || C1};border-radius:0 6px 6px 0"></div></div>`);
    Object.entries(o.states).filter(([range]) => parseInt(range) >= parseInt(o.show)).forEach(([range, v]) => txt(x + lw + Math.max(3, v[i] / o.max * o.w) + 18, top - 4, o.f(v[i]), range, { size: 34, delay: 450 })); });
  const prev = window.onStep; window.onStep = s => { prev && prev(s);
    for (const [range, v] of Object.entries(o.states)) { const [a, b] = range.split("-").map(Number);
      if (s >= a && s <= b) root.querySelectorAll("[data-m]").forEach(e => { e.style.width = Math.max(3, v[+e.dataset.m] / o.max * o.w) + "px"; }); } }; };
// line chart. series [{name, pts: [[x, y]], c, show}], ref {v, t}
const lines = (x, y, w, h, o) => { const X = v => (v - o.x0) / (o.x1 - o.x0) * w, Y = v => h - (v - (o.y0 || 0)) / (o.y1 - (o.y0 || 0)) * h;
  const lx = o.logx ? v => X(Math.log2(v)) : X; let s = `<svg class="chart" ${S(o.show)} style="${px(x, y, w, h)}" viewBox="0 0 ${w} ${h}">`;
  o.yt.forEach(([v, t]) => s += `<line class="${v === (o.y0 || 0) ? "axis" : "grid"}" x1="0" x2="${w}" y1="${Y(v)}" y2="${Y(v)}"/><text x="-18" y="${Y(v) + 10}" text-anchor="end">${t}</text>`);
  o.xt.forEach(([v, t]) => s += `<text x="${lx(v)}" y="${h + 44}" text-anchor="middle">${t}</text>`);
  s += `<text x="${w / 2}" y="${h + 92}" text-anchor="middle">${o.xl}</text><text x="0" y="-32">${o.yl}</text></svg>`;
  if (o.ref) s += `<svg class="chart" ${S(o.ref.show || o.show)} style="${px(x, y, w, h)}"><line x1="0" x2="${w}" y1="${Y(o.ref.v)}" y2="${Y(o.ref.v)}" stroke="var(--muted)" stroke-width="2.5" stroke-dasharray="12 8"/><text x="10" y="${Y(o.ref.v) - 14}">${o.ref.t}</text></svg>`;
  o.series.forEach((e, i) => { const p = e.pts.map(([a, b]) => [lx(a), Y(b)]), end = p[p.length - 1], sh = e.show || o.show;
    s += `<svg class="chart" style="${px(x, y, w, h)}"><path class="draw" pathLength="1" ${S(sh, 200 + i * 250)} d="M${p.map(q => q.map(n => n.toFixed(1)).join(",")).join("L")}" fill="none" stroke="${e.c || C1}" stroke-width="5" stroke-linejoin="round"/></svg>`;
    s += `<svg class="chart" ${S(sh, 700 + i * 250)} style="${px(x, y, w, h)}">${(e.dots ? p : [end]).map(q => `<circle cx="${q[0]}" cy="${q[1]}" r="9" fill="${e.c || C1}" stroke="var(--bg)" stroke-width="3"/>`).join("")}
      <text class="strong" x="${end[0] + (e.dx ?? 24)}" y="${end[1] + (e.dy ?? 10)}">${e.name || ""}</text></svg>`; });
  add(s); };
// boxes joined by arrows, left to right
const flow = (items, x, y, w, h, show, o = {}) => { const gap = o.gap ?? 60, bw = (w - gap * (items.length - 1)) / items.length;
  items.forEach(([t, b, hl], i) => { const L = x + i * (bw + gap), d = o.delays ? o.delays[i] : (o.delay || 0) + (o.stagger ?? 100) * i;
    card(L, y, bw, h, t, b, show, { delay: d, hl, center: true, size: o.size || 30 });
    if (i && !o.noArrow) txt(L - gap, y + h / 2 - 32, "→", show, { w: gap, center: true, size: 46, color: "var(--muted)", delay: d }); }); };
const code = (x, y, w, src, show, o = {}) => add(`<pre class="code" ${S(show, o.delay)} style="${px(x, y, w)}${o.size ? `font-size:${o.size}px` : ""}">${src}</pre>`);
// question for the viewer, shown while the narration pauses
const ask = (q, show, y = 300) => { add(`<div class="abs" ${S(show)} style="${px(100, y)}background:var(--query);color:#14171c;border-radius:10px;padding:10px 26px;font-size:34px;font-weight:700">Pause and think</div>`);
  txt(100, y + 90, q, show, { size: 52, bold: true, w: 1720, delay: 150 }); };
// one bar split into parts [{l, v, t, c, tc}]; parts too narrow for a label are named in a legend by the caller
const stack = (parts, x, y, w, h, show, o = {}) => { const sum = o.max || parts.reduce((a, p) => a + p.v, 0); let cx = x;
  parts.forEach((p, i) => { const pw = p.v / sum * w; add(`<div class="gx" ${S(p.show || show, (o.delay || 0) + i * 200)} style="${px(cx, y, pw - 4, h)}background:${p.c};border-radius:8px"></div>`);
    if (p.t) txt(cx, y + h / 2 - 25, p.t, p.show || show, { w: pw - 4, center: true, size: o.size || 36, bold: true, color: p.tc, delay: (o.delay || 0) + 400 + i * 200 }); cx += pw; }); };
const legend = (items, x, y, show, o = {}) => items.forEach(([c, t], i) => { const Y = y + i * (o.rh || 60); add(`<div class="abs" ${S(show, o.delay)} style="${px(x, Y + 8, 28, 28)}background:${c};border-radius:6px"></div>`); txt(x + 44, Y, t, show, { size: o.size || 32, delay: o.delay }); });
