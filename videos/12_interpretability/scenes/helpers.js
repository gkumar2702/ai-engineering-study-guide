// Helpers that all scenes of this lesson share (they come from lessons 10 and 11). Load after kit.js; the scene defines SCENE first.
root.style.fontVariantNumeric = "tabular-nums";
const s1 = n => `${n}-${n}`, R = "var(--warn)", Q = "var(--query)", OK = "var(--value)", MU = "var(--muted)", KEY = "var(--key)";
// colours as numbers, for animations that change a colour
const hx = { b: "#3987e5", o: "#c98500", g: "#199e70", r: "#ff8a80", d: "#39414d", p: "#1e232b", q: "#ffb454", v: "#7fd99a" };
const mid = (t, y, sh, d, o = {}) => { txt(100, y, t, sh, { size: 46, bold: true, w: 1720, center: true, delay: d, ...o }); slideIn(parseInt(sh), d); };
const box = (x, y, w, h, t, sh, d, o = {}) => add(`<div class="abs" ${S(sh, d)} style="${px(x, y, w, h)}background:${o.bg || "var(--panel)"};border:3px ${o.dash ? "dashed" : "solid"} ${o.c || "var(--line)"};border-radius:${o.r ?? 14}px;display:flex;align-items:center;justify-content:center;text-align:center;font-size:${o.size || 34}px;font-weight:700;line-height:1.25;${o.tc ? `color:${o.tc};` : ""}"><div>${t}</div></div>`);
const rect = (x, y, w, h, c, sh, d, r = 6) => add(`<div class="abs" ${S(sh, d)} style="${px(x, y, w, h)}background:${c};border-radius:${r}px"></div>`);
// html appears around x, y (centre) without going beyond its size
const put = (step, x, y, html, t, o = {}) => { const el = wrap(`<div class="abs" style="${px(x, y)}width:0;height:0"><div style="transform:translate(-50%,-50%);white-space:nowrap;width:max-content"><div>${html}</div></div></div>`, o.show || s1(step), t); anim(el.firstElementChild.firstElementChild, step, [{ transform: "scale(.5)" }, { transform: "scale(1)" }], { delay: t, dur: o.dur || 350, ease: "ease-out" }); return el; };
// a bar that grows from share a to share b of its size
const grow = (step, x, y, w, h, c, a, b, t, dur, o = {}) => { const el = wrap(`<div class="abs" style="${px(x, y, w, h)}background:${c};border-radius:${o.r ?? 6}px;transform-origin:${o.up ? "bottom" : "left"};${o.css || ""}"></div>`, o.show || s1(step), o.from ?? t), k = o.up ? "scaleY" : "scaleX"; return anim(el, step, [{ transform: `${k}(${a})` }, { transform: `${k}(${b})` }], { delay: t, dur, ease: o.ease || "ease-out" }); };
// a rectangle that changes its colour at time t
const cell = (step, x, y, w, h, c0, c1, t, o = {}) => { const el = wrap(`<div class="abs" style="${px(x, y, w, h)}background:${c0};border-radius:${o.r ?? 6}px"></div>`, o.show || s1(step), o.from || 0); return anim(el, step, [{ backgroundColor: c0 }, { backgroundColor: c1 }], { delay: t, dur: o.dur || 300 }); };
// a rectangle that moves from one place and size [x, y, w, h] to another
const move = (step, a, b, css, html, t, dur, o = {}) => { const el = wrap(`<div class="abs" style="${css}">${html}</div>`, o.show || s1(step), o.from || 0), f = r => ({ left: r[0] + "px", top: r[1] + "px", width: r[2] + "px", height: r[3] + "px" }); return anim(el, step, [f(a), f(b)], { delay: t, dur, ease: "ease-in-out" }); };
// html that is visible from `from` on and disappears at t
const fade = (step, html, from, t, o = {}) => anim(wrap(`<div class="abs" style="left:0;top:0">${html}</div>`, o.show || s1(step), from), step, [{ opacity: 1 }, { opacity: 0 }], { delay: t, dur: o.dur || 300 });
const path = (step, d, t, dur, c = Q, w = 5, o = {}) => { const el = wrap(`<svg class="chart" style="${px(0, 0, 1920, 1080)}"><path pathLength="1" d="${d}" fill="none" stroke="${c}" stroke-width="${w}" stroke-linejoin="round" stroke-dasharray="1"/></svg>`, o.show || s1(step), t); return anim(el.firstElementChild, step, [{ strokeDashoffset: 1 }, { strokeDashoffset: 0 }], { delay: t, dur, ease: o.ease || "ease-out" }); };
// a line through screen points, drawn by a moving dot; returns the time at which each point is reached. o.ease "linear" for time axes
const trace = (step, pts, t, dur, c, o = {}) => { const e = o.ease || "cubic-bezier(.42,0,.58,1)", L = [0]; path(step, "M" + pts.map(p => p.map(n => n.toFixed(1)).join(",")).join("L"), t, dur, c, 6, { ...o, ease: e }); pts.forEach((p, i) => i && L.push(L[i - 1] + Math.hypot(p[0] - pts[i - 1][0], p[1] - pts[i - 1][1]))); const f = L.map(l => l / L[L.length - 1]);
  travel(step, dot(c, 26), pts.map((p, i) => [...p, t + f[i] * dur]), { ease: "linear", show: o.show }); MOVES[MOVES.length - 1].t.easing = e; return f.map(v => { if (e === "linear") return t + v * dur; let a = 0, b = 1; for (let i = 0; i < 20; i++) { const m = (a + b) / 2; m * m * (3 - 2 * m) < v ? a = m : b = m; } return t + a * dur; }); };
const dot = (c = hx.b, z = 36) => `<div style="width:${z}px;height:${z}px;border-radius:50%;background:${c}"></div>`;
const blk = (w, h, c, t = "", z = 32, o = "") => `<div style="width:${w}px;height:${h}px;border-radius:10px;background:${c};font:700 ${z}px/1 Inter;display:flex;align-items:center;justify-content:center;${o}">${t}</div>`;
// numbers with decimals or commas that change until the last one stays
const roll = (step, x, y, w, vals, t, dur, o = {}) => vals.forEach((v, i) => { const n = vals.length, el = wrap(`<div class="abs" style="${px(x, y, w)}text-align:${o.align || "center"};font-size:${o.size || 70}px;font-weight:700;white-space:nowrap;color:${o.color || "var(--text)"}">${v}</div>`, s1(step), t), a = i / n, b = (i + 1) / n; anim(el, step, [{ opacity: i ? 0 : 1, offset: 0 }, { opacity: i ? 0 : 1, offset: a }, { opacity: 1, offset: a }, ...(i < n - 1 ? [{ opacity: 1, offset: b }, { opacity: 0, offset: b }, { opacity: 0, offset: 1 }] : [{ opacity: 1, offset: 1 }])], { delay: t, dur }); });
const vals = (end, n, f, clock) => Array.from({ length: n + 1 }, (_, i) => f(end * (clock ? i / n : 1 - Math.pow(1 - i / n, 3))));
// a switch that is turned on (or off) at time t
const toggle = (step, x, y, t, on = true, from = 0) => { cell(step, x, y, 120, 60, on ? hx.d : hx.g, on ? hx.g : hx.d, t, { r: 30, from }); const k = wrap(`<div class="abs" style="${px(x + 6, y + 6, 48, 48)}background:#eef0f3;border-radius:50%"></div>`, s1(step), from); anim(k, step, [{ transform: `translateX(${on ? 0 : 60}px)` }, { transform: `translateX(${on ? 60 : 0}px)` }], { delay: t, dur: 300, ease: "ease-in-out" }); };
// a column of icons, words or boxes in the middle of a rectangle: used for labels under things
const lab = (x, y, w, t, sh, d, o = {}) => txt(x, y, t, sh, { w, center: true, size: 34, bold: true, delay: d, ...o });
const hatch = (c = "255,138,128") => `background:repeating-linear-gradient(45deg,rgba(${c},.28) 0 8px,transparent 8px 20px);border:3px dashed rgb(${c});`;
// an arrow from (x1, y1) to (x2, y2), drawn at time t
const arrow = (step, x1, y1, x2, y2, t, c = MU, o = {}) => { const a = Math.atan2(y2 - y1, x2 - x1), p = (d, s) => `${x2 - d * Math.cos(a + s)},${y2 - d * Math.sin(a + s)}`; path(step, `M${x1},${y1}L${x2},${y2}`, t, o.dur || 400, c, o.w || 5, o); path(step, `M${p(22, .45)}L${x2},${y2}L${p(22, -.45)}`, t + (o.dur || 400) - 100, 150, c, o.w || 5, o); };
// axes of a chart: x and y give the screen position of a value
const axes = (sh, X, Y, xs, ys, xl, yl, o = {}) => { const x0 = o.x0, x1 = o.x1, y0 = Y(ys[0][0]); ys.forEach(([v, t]) => { rect(x0, Y(v) - 1, x1 - x0, 2, v === ys[0][0] ? "var(--muted)" : "var(--line)", sh, o.delay || 0, 0); txt(x0 - 130, Y(v) - 20, t, sh, { w: 112, right: true, size: 30, color: MU, delay: o.delay }); }); xs.forEach(([v, t]) => txt(X(v) - 100, y0 + 14, t, sh, { w: 200, center: true, size: 30, color: MU, delay: o.delay })); txt(x0, y0 + 58, xl, sh, { w: x1 - x0, center: true, size: 32, color: MU, delay: o.delay }); txt(x0 - 100, Y(ys[ys.length - 1][0]) - 62, yl, sh, { size: 32, color: MU, delay: o.delay }); };
// a small repeatable random number (Math.random would change the picture in every render)
// length of the speech of a step in ms, about 1 s after the last cue if it is not known
const SPOKEN = s => at(s, (CUES[SCENE]?.[s] || [0]).length) + 400;
const rnd = seed => () => (seed = (seed * 16807) % 2147483647) / 2147483647;
// ---- lesson 10 ----
const pill = (t, c = hx.b, z = 32, tc = "#fff") => `<div style="background:${c};color:${tc};font:700 ${z}px/1.3 Inter;border-radius:12px;padding:8px 20px">${t}</div>`, dark = "#14171c";
const N = (st, x, y, w, h, i, l, d, o = {}) => { node(x, y, w, h, i, l, s1(st), d, { size: 36, icon: 70, ...o }); slideIn(st, d); };
const B = (st, x, y, w, h, t, d, o = {}) => { box(x, y, w, h, t, s1(st), d, o); slideIn(st, d); }, L = (st, x, y, w, t, d, o = {}) => { lab(x, y, w, t, s1(st), d, o); slideIn(st, d); }, T0 = (st, x, y, t, d, o = {}) => { txt(x, y, t, s1(st), { size: 38, bold: true, delay: d, ...o }); slideIn(st, d); };
// labels and boxes that appear during the speech slide to their place
const slideIn = (st, d, x = -46) => { if (d > 150) anim(root.lastElementChild, st, [{ transform: `translateX(${x}px)` }, { transform: "translateX(0px)" }], { delay: d - 100, dur: 650, ease: "ease-out" }); };
// a pill that travels: points [x, y, ms]
const go = (st, t, c, pts, o = {}) => travel(st, pill(t, c, o.z || 32, o.tc), pts, o);
// one row of a bar chart: label, bar of w pixels, value
const hb = (st, y, l, w, t, c, d, o = {}) => { const lw = o.lw ?? 420, h = o.h || 70, W = Math.max(5, w), D = o.dur || 900; txt(100, y + h / 2 - 28, l, s1(st), { w: lw, right: true, size: o.ls || 38, bold: true, delay: d }); grow(st, lw + 130, y, W, h, c, 0, 1, d + 100, D, { r: 6, ease: o.ease }); txt(lw + 150 + W, y + h / 2 - 33, t, s1(st), { size: o.vs || 46, bold: true, delay: d + D, color: o.tc }); };
const mono = (st, x, y, t, d, o = {}) => txt(x, y, t, s1(st), { size: 36, cls: "mono", delay: d, ...o });
// a stream of dots along points [x, y]: one every `ev` ms from t0 to t1, `leg` ms per part of the way
const stream = (st, pts, t0, t1, ev, c, o = {}) => { for (let t = t0; t < t1; t += ev) travel(st, dot(c, o.z || 26), pts.map(([x, y], i) => [x, y, t + i * (o.leg || 500)]), { gone: t + (pts.length - 1) * (o.leg || 500) }); };
// one set of curves for the whole lesson: things arrive with a soft landing, things that move on screen start and stop softly
{ const E = { "ease-out": "cubic-bezier(.33,1,.68,1)", "ease-in-out": "cubic-bezier(.65,0,.35,1)" }, before = window.onStep; let done = false;
  window.onStep = s => { if (!done) { done = true; MOVES.forEach(m => { m.t.easing = E[m.t.easing] || m.t.easing; m.kf.forEach(k => { if (E[k.easing]) k.easing = E[k.easing]; }); }); } before && before(s); }; }
// ---- from lesson 11 ----
const cursor = (st, x, w, h, pts) => travel(st, `<div style="width:${w}px;height:${h}px;border-left:10px solid ${hx.q};background:rgba(255,180,84,.16);border-radius:6px"></div>`, pts.map(([y, t]) => [x + w / 2, y, t]));
// ---- lesson 12 ----
// the 12 layers of GPT-2 as boxes, layer 1 at the bottom. o.lit {layer: [ms, colour]}. Returns the centre height of a layer
const tower = (st, x, y, w, h, d = 0, o = {}) => { const g = 8, bh = (h - 11 * g) / 12, Y = l => y + (12 - l) * (bh + g); for (let l = 1; l <= 12; l++) { const q = o.lit?.[l], dl = d + (o.stagger || 0) * (l - 1); rect(x, Y(l), w, bh, hx.d, s1(st), dl, 7); if (q) grow(st, x, Y(l), w, bh, q[1], 0, 1, q[0], q[2] || 350, { r: 7 }); if (o.label !== 0) L(st, x, Y(l) + bh / 2 - 20, w, o.only && !o.only.includes(l) ? "" : (l === 1 || !o.short ? "layer " : "") + l, Math.max(dl, q ? q[0] + 100 : 0), { size: o.size || 28 }); } return l => Y(l) + bh / 2; };
// 144 attention heads: 12 layers (bottom to top) x 12 heads. f(l, h) -> [colour, ms]; the grey grid is there from d
const headGrid = (st, x, y, c, f, d = 0, o = {}) => { const s = c + 6, Y = l => y + (11 - l) * s; for (let l = 0; l < 12; l++) for (let h = 0; h < 12; h++) { const q = f(l, h); q ? cell(st, x + h * s, Y(l), c, c, hx.d, q[0], q[1], { r: 5, from: d }) : rect(x + h * s, Y(l), c, c, hx.d, s1(st), d, 5); } if (!o.bare) { L(st, x, y + 12 * s + 4, 12 * s, "12 heads", d, { size: 30, color: MU }); T0(st, x - 142, Y(11), "layer 12", d, { size: 30, color: MU }); T0(st, x - 126, Y(0), "layer 1", d, { size: 30, color: MU }); } return (l, h) => [x + h * s + c / 2, Y(l) + c / 2]; };
// a list of numbers inside the model, drawn as a strip of coloured cells
const strip = (n, seed, w = 26, h = 44, cs = [hx.b, "#23517f", hx.d, "#6fa8ea"]) => { const r = rnd(seed); return `<div style="display:flex;gap:4px;background:#10141a;border-radius:8px;padding:6px">${Array.from({ length: n }, () => `<div style="width:${w}px;height:${h}px;border-radius:4px;background:${cs[Math.floor(r() * cs.length)]}"></div>`).join("")}</div>`; };
// words of a sentence as pills; returns the centres. o.c {index: colour}
const words = (st, list, x, y, d = 0, o = {}) => { let cx = x; const z = o.z || 40, P = []; list.forEach((w, i) => { const W = Math.round(w.length * z * .56 + (o.pad ?? 36)); B(st, cx, y, W, o.h || z * 1.9, w, d + (o.stagger || 0) * i, { size: z, c: o.c?.[i], r: 10, tc: o.tc?.[i] }); P.push(cx + W / 2); cx += W + (o.gap ?? 14); }); return P; };
// mix two colours, share from 0 to 1
const mix = (a, b, p) => { const c = s => [1, 3, 5].map(i => parseInt(s.slice(i, i + 2), 16)), A = c(a), Z = c(b), q = Math.min(1, Math.max(0, p)); return `rgb(${A.map((v, i) => Math.round(v + (Z[i] - v) * q)).join(",")})`; };
const face = (z = 60, c = "var(--text)") => ic("user", z, c);
