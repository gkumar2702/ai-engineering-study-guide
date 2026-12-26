// Shows a scene one step at a time.
//   data-show="3"    visible from step 3 on      data-show="3-5"  visible in steps 3 to 5
//   data-hl="4,6-7"  gets the class "hl" in those steps
//   data-dim="4"     gets the class "dim" in those steps
//   data-delay="200" starts its transition 200 ms late
const inRange = (spec, i, open) => spec.split(",").some(r => {
  const [a, b] = r.split("-").map(Number);
  return b === undefined ? (open ? i >= a : i === a) : i >= a && i <= b;
});
window.setStep = i => {
  document.querySelectorAll("[data-show]").forEach(e => {      // old content clears first, then new content enters
    const on = inRange(e.dataset.show, i, true);
    const enters = on && !e.classList.contains("on");
    e.style.transitionDelay = enters ? 150 + Number(e.dataset.delay || 0) + "ms" : "0ms";
    e.classList.toggle("leaving", !on);
    e.classList.toggle("on", on);
  });
  document.querySelectorAll("[data-hl]").forEach(e => e.classList.toggle("hl", inRange(e.dataset.hl, i, false)));
  document.querySelectorAll("[data-dim]").forEach(e => e.classList.toggle("dim", inRange(e.dataset.dim, i, false)));
  if (window.onStep) window.onStep(i);
};
// Freeze every running CSS transition at time t (ms). Returns the longest end time.
window.seek = t => {
  let end = 0;
  for (const a of document.getAnimations()) {
    a.pause();
    end = Math.max(end, a.effect.getComputedTiming().endTime);
    a.currentTime = t;
  }
  return end;
};
window.settle = () => document.getAnimations().forEach(a => a.finish());
// Text that doesn't fit its box or the screen, among the elements visible now.
window.overflow = () => [...document.querySelectorAll("body *")].filter(e => {
  if (["SCRIPT", "STYLE", "SUB", "SUP"].includes(e.tagName) || !e.textContent.trim()) return false;
  for (let p = e; p; p = p.parentElement) if (getComputedStyle(p).opacity === "0") return false;
  const r = e.getBoundingClientRect();
  if (!r.width || !r.height) return false;
  const cs = getComputedStyle(e), oneLine = e.classList.contains("cell") && e.scrollHeight > parseFloat(cs.lineHeight) + 2;
  return oneLine || r.right > 1920 || r.bottom > 1080 || r.left < 0 || r.top < 0
    || (cs.position === "absolute" && (e.scrollHeight > e.clientHeight + 6 || e.scrollWidth > e.clientWidth + 6));
}).map(e => `text doesn't fit: "${e.textContent.trim().slice(0, 50)}"`);
