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
// ---- Motion (used from lesson 7 on) ----
// Web Animations, so render.py can freeze them at any moment. An animation belongs to one step and starts o.delay ms
// into it. The element's own style is the last keyframe, so a finished animation can be removed without a jump.
const MOVES = [];
const anim = (el, step, kf, o) => { const last = kf[kf.length - 1];
  for (const [k, v] of Object.entries(last)) if (!["offset", "easing"].includes(k)) k.startsWith("--") ? el.style.setProperty(k, v) : el.style[k] = v;
  MOVES.push({ step, el, kf, t: { delay: 150 + Math.max(0, o.delay || 0), duration: o.dur || 500, easing: o.ease || "linear", fill: "both" } }); return el; };
const parseEl = html => { const t = document.createElement("template"); t.innerHTML = html.trim(); return t.content.firstElementChild; };
// adds html inside a wrapper that is visible in the steps `show`; returns the element
const wrap = (html, show, delay) => { add(`<div class="abs" ${S(show, delay)} style="left:0;top:0"></div>`); const el = parseEl(html); root.lastElementChild.append(el); return el; };
// html travels through pts [[x, y, ms], ...], where x, y is its centre. o.turn [ms, html] replaces it, o.gone (ms) fades it out
const travel = (step, html, pts, o = {}) => { const t0 = pts[0][2], T = Math.max(1, pts[pts.length - 1][2] - t0);
  const el = wrap(`<div class="abs" style="left:0;top:0;width:0;height:0"><div style="transform:translate(-50%,-50%);white-space:nowrap;width:max-content"><div>${html}</div></div></div>`, o.show || `${step}-${o.until ?? step}`, o.from ?? t0);
  anim(el, step, pts.map(([x, y, t]) => ({ transform: `translate(${x}px,${y}px)`, offset: (t - t0) / T, easing: o.ease || "ease-in-out" })), { delay: t0, dur: T });
  const box = el.firstElementChild;
  if (o.turn) { anim(box.firstElementChild, step, [{ opacity: 1 }, { opacity: 0 }], { delay: o.turn[0], dur: 200 }); const b = parseEl(`<div style="position:absolute;left:50%;top:50%;transform:translate(-50%,-50%)">${o.turn[1]}</div>`); box.append(b); anim(b, step, [{ opacity: 0 }, { opacity: 1 }], { delay: o.turn[0], dur: 200 }); }
  if (o.gone !== undefined) anim(box, step, [{ opacity: 1 }, { opacity: 0 }], { delay: o.gone, dur: 300 });
  return el; };
// html appears at x, y (centre) and grows to its size
const pop = (step, x, y, html, t, o = {}) => { const el = wrap(`<div class="abs" style="${px(x, y)}width:0;height:0"><div style="transform:translate(-50%,-50%);white-space:nowrap;width:max-content"><div>${html}</div></div></div>`, o.show || `${step}-${o.until ?? step}`, t);
  anim(el.firstElementChild.firstElementChild, step, [{ transform: "scale(.2)" }, { transform: "scale(1.2)", offset: .6 }, { transform: "scale(1)" }], { delay: t, dur: 450, ease: "ease-out" }); return el; };
// a frame around x, y, w, h that lights up once
const flash = (step, x, y, w, h, t, c = "var(--query)") => { const el = wrap(`<div class="abs" style="${px(x, y, w, h)}border:6px solid ${c};border-radius:18px"></div>`, `${step}-${step}`, t);
  anim(el, step, [{ opacity: 0, transform: "scale(1)" }, { opacity: 1, transform: "scale(1)", offset: .25 }, { opacity: 0, transform: "scale(1.09)" }], { delay: t, dur: 900 }); };
// a number that counts from a to b
const counter = (step, x, y, w, a, b, t, dur, o = {}) => { const el = wrap(`<div class="abs num" style="${px(x, y, w)}text-align:${o.align || "center"};font-size:${o.size || 90}px;font-weight:700;color:${o.color || "var(--text)"}"><span>${o.pre || ""}</span><i></i><span>${o.post || ""}</span></div>`, `${step}-${step}`, o.show ?? t);
  anim(el, step, [{ "--n": a }, { "--n": b }], { delay: t, dur, ease: "ease-out" }); };
// one line of text that is typed
const typed = (step, x, y, text, t, dur, o = {}) => { const el = wrap(`<div class="abs ${o.cls || ""}" style="${px(x, y)}white-space:pre;font-size:${o.size || 42}px;${o.color ? `color:${o.color};` : ""}${o.bold ? "font-weight:700;" : ""}">${text}</div>`, o.show || `${step}-${o.until ?? step}`, t);
  anim(el, step, [{ clipPath: "inset(-10% 100% -10% 0)", easing: `steps(${Math.max(2, el.textContent.length)})` }, { clipPath: "inset(-10% -5% -10% 0)", offset: .97 }, { clipPath: "inset(-10% -60px -10% 0)" }], { delay: t, dur }); };
// many small squares: [{pts, c, c1 (colour at the end), gone}]
const swarm = (step, list, size, o = {}) => list.forEach(p => { const el = wrap(`<div class="abs" style="${px(-size / 2, -size / 2, size, size)}background:${p.c};border-radius:${o.r ?? size / 4}px"></div>`, `${step}-${step}`, p.from ?? p.pts[0][2]), t0 = p.pts[0][2], T = Math.max(1, p.pts[p.pts.length - 1][2] - t0);
  anim(el, step, p.pts.map(([x, y, t]) => ({ transform: `translate(${x}px,${y}px)`, offset: (t - t0) / T, easing: "ease-in-out" })), { delay: t0, dur: T });
  if (p.c1) anim(el, step, [{ backgroundColor: p.c }, { backgroundColor: p.c1 }], { delay: p.pts[p.pts.length - 1][2] - 100, dur: 300 });
  if (p.gone !== undefined) anim(el, step, [{ opacity: 1 }, { opacity: 0 }], { delay: p.gone, dur: 300 }); });
{ const before = window.onStep; window.onStep = s => { before && before(s); MOVES.forEach(m => { if (m.a) { m.a.cancel(); m.a = null; } }); MOVES.forEach(m => { if (m.step === s) m.a = m.el.animate(m.kf, m.t); }); }; }
// line icons on a 24 x 24 grid
const ICONS = { mail: "M3 6h18v13H3zM3 7l9 7 9-7", user: "M12 12a4 4 0 1 0 0-8 4 4 0 0 0 0 8zM4 21c0-5 4-7 8-7s8 2 8 7", bot: "M5 9h14v10H5zM12 9V5M12 5a1 1 0 1 0 0-2 1 1 0 0 0 0 2zM9 13v2M15 13v2M2 13v3M22 13v3", doc: "M6 3h9l4 4v14H6zM15 3v4h4M9 12h7M9 16h7", db: "M4 6c0-4 16-4 16 0v12c0 4-16 4-16 0zM4 6c0 4 16 4 16 0M4 12c0 4 16 4 16 0", key: "M8 15a4 4 0 1 0 0-.1M11 12l9-9M16 7l3 3M18 5l2 2", lock: "M5 11h14v10H5zM8 11V7a4 4 0 0 1 8 0v4M12 15v3", globe: "M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18zM3 12h18M12 3c-5 5-5 13 0 18M12 3c5 5 5 13 0 18", tool: "M14 7a4 4 0 0 1 6-3l-3 3 1 2 2 0 2-2a4 4 0 0 1-6 4L8 19a2 2 0 0 1-3-3z", chat: "M3 5h18v12H10l-5 4v-4H3z", bell: "M6 17V11a6 6 0 0 1 12 0v6l2 2H4zM10 21h4", clock: "M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18zM12 7v5l4 2", shield: "M12 3l8 3v6c0 5-4 8-8 9-4-1-8-4-8-9V6z", image: "M3 5h18v14H3zM3 16l5-5 5 5 3-3 5 5M16 9h.1", card: "M3 6h18v12H3zM3 10h18M6 15h4", eye: "M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12zM12 15a3 3 0 1 0 0-6 3 3 0 0 0 0 6z", code: "M8 7l-5 5 5 5M16 7l5 5-5 5M14 4l-4 16", server: "M4 4h16v6H4zM4 14h16v6H4zM8 7h.1M8 17h.1", star: "M12 3l3 6 6 1-4.500 4.500 1 6.500-5.500-3-5.500 3 1-6.500L3 10l6-1z", calendar: "M4 6h16v15H4zM4 11h16M8 3v5M16 3v5", box: "M3 8l9-5 9 5v9l-9 5-9-5zM3 8l9 5 9-5M12 13v9", pen: "M4 20l1-5L16 4l4 4L9 19z", list: "M8 6h13M8 12h13M8 18h13M3 6h.1M3 12h.1M3 18h.1", warn: "M12 3l10 18H2zM12 10v5M12 18h.1", door: "M6 3h12v18H6zM14 12h.1", brain: "M12 5a4 4 0 0 0-7 3 4 4 0 0 0 0 7 4 4 0 0 0 7 4zM12 5a4 4 0 0 1 7 3 4 4 0 0 1 0 7 4 4 0 0 1-7 4z", chart: "M4 4v16h16M8 16v-4M12 16V8M16 16v-6", check: "M4 12l6 6L20 6", power: "M12 3v9M7 6a8 8 0 1 0 10 0" };
const ic = (name, size = 60, c = "var(--text)", w = 1.7) => `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="${c}" stroke-width="${w}" stroke-linecap="round" stroke-linejoin="round" style="display:block;overflow:visible">${`<path d="${ICONS[name]}"/>`}</svg>`;
// panel with an icon above its label
const node = (x, y, w, h, icon, label, show, delay, o = {}) => add(`<div class="abs" ${S(show, delay)} style="${px(x, y, w, h)}background:${o.bg || "var(--panel)"};border:3px ${o.dash ? "dashed" : "solid"} ${o.c || "var(--line)"};border-radius:16px;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:12px;text-align:center;font-size:${o.size || 36}px;font-weight:700;line-height:1.25">${icon ? ic(icon, o.icon || 74, o.ic || (o.c === "var(--line)" ? "" : o.c) || "var(--text)") : ""}<div>${label}</div>${o.sub ? `<div style="font-weight:400;font-size:${o.ssize || 32}px">${o.sub}</div>` : ""}</div>`);
// row of panels [icon, title, text, delay, colour] over the full width
const nodes = (items, show, y, h, o = {}) => { const n = items.length, g = o.gap ?? 40, w = ((o.w || 1720) - g * (n - 1)) / n; items.forEach(([i, t, b, d, c], k) => node((o.x || 100) + k * (w + g), y, w, h, i, t, show, d, { c, sub: b, icon: 90, size: 44, ssize: 36, ...o })); };
const chip = (t, c = "var(--warn)", size = 32) => `<div style="background:${c};color:#14171c;font-weight:700;border-radius:12px;padding:8px 20px;font-size:${size}px;line-height:1.3">${t}</div>`;
const cross = (size = 90) => `<div style="color:var(--warn);font-size:${size}px;line-height:1;font-weight:700">✗</div>`, tick = (size = 90) => `<div style="color:var(--value);font-size:${size}px;line-height:1;font-weight:700">✓</div>`;
