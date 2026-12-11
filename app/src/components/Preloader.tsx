"use client";
// Tesseracq Labs preloader, ported and cut down from tesseracqlabs.com components/site/preloader:
// the TL mark traced and filled in lime, an odometer counter with %, mono stage labels, a hairline rule, then the
// door (T lifts, L drops, a band of light, the layer fades). Progress is REAL: lib/load-progress.ts is fed by the
// font load, regions.json and the splat download. Minimum display is short and there is a hard cap.
import { useEffect, useRef, useState } from "react";
import gsap from "gsap";
import { LABELS, openDoor, progress, report } from "@/lib/load-progress";
import { MARK_AR, MARK_L, MARK_SKEW, MARK_T, MARK_VIEWBOX } from "./LogoMark";
import "./preloader.css";

const TEN = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "0"];
const MIN_FIRST = 1300; // ms before 100 may show on a first visit
const MIN_RETURN = 500;
const MAX_MS = 4500; // the door opens by here whatever is still loading
const clamp01 = (v: number) => (v < 0 ? 0 : v > 1 ? 1 : v);

function Glyph({ d, cls }: { d: string; cls: string }) {
  return (
    <svg className={cls} viewBox={MARK_VIEWBOX} focusable="false" aria-hidden="true">
      <g transform={MARK_SKEW}>
        <path d={d} />
      </g>
    </svg>
  );
}
function Bar({ k, d }: { k: "t" | "l"; d: string }) {
  return (
    <div className={`pl-bar pl-${k}`} data-pl={`${k}bar`}>
      <Glyph d={d} cls="pl-track" />
      <div data-pl={`${k}lit`} className="pl-lit"><Glyph d={d} cls="pl-line" /></div>
      <i className="pl-scan" data-pl={`${k}scan`} />
      <div data-pl={`${k}fill`} className="pl-fill"><Glyph d={d} cls="pl-solid" /></div>
    </div>
  );
}
function Slot({ id, cells }: { id: string; cells: readonly string[] }) {
  return (
    <span className="pl-slot">
      <span className="pl-strip" data-pl={id}>
        {cells.map((c, i) => <span key={i} className="pl-cell">{c}</span>)}
      </span>
    </span>
  );
}

export default function Preloader() {
  const ref = useRef<HTMLDivElement>(null);
  const [gone, setGone] = useState(false);

  useEffect(() => {
    const root = ref.current;
    if (!root) return;
    const html = document.documentElement;
    const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduced) { // calm: no preloader at all, the page is there
      report("hydrate"); openDoor(); // CSS hides the layer
      return;
    }
    const q = (n: string) => root.querySelector<HTMLElement>(`[data-pl="${n}"]`)!;
    const el = {
      tlit: q("tlit"), llit: q("llit"), tscan: q("tscan"), lscan: q("lscan"), tfill: q("tfill"), lfill: q("lfill"),
      tbar: q("tbar"), lbar: q("lbar"), flood: q("flood"), hud: q("hud"), hund: q("hund"), tens: q("tens"), ones: q("ones"),
      rule: q("rule"), glow: q("glow"), labels: q("labels"),
    };
    let returning = false;
    try { returning = sessionStorage.getItem("t3d-seen") === "1"; sessionStorage.setItem("t3d-seen", "1"); } catch { /* private mode */ }
    const minMs = returning ? MIN_RETURN : MIN_FIRST;

    report("hydrate");
    let fontsDone = false;
    const fontsOk = () => { if (!fontsDone) { fontsDone = true; report("fonts"); } };
    const fontTimer = window.setTimeout(fontsOk, 2000);
    if (document.fonts?.ready) void document.fonts.ready.then(fontsOk); else fontsOk();

    // The door is closed: hold scroll (wheel and keys; touch is held by CSS touch-action) and hurry the load a little.
    let locked = true, hurryAt = 0;
    const hurry = () => { if (!hurryAt) hurryAt = performance.now() + 500; };
    const block = (e: Event) => { if (!locked || (e instanceof WheelEvent && e.ctrlKey)) return; if (e.cancelable) e.preventDefault(); hurry(); };
    const onKey = (e: KeyboardEvent) => {
      if (!locked || ![" ", "ArrowDown", "ArrowUp", "PageDown", "PageUp", "Home", "End"].includes(e.key)) return;
      if (e.target instanceof HTMLElement && /^(INPUT|TEXTAREA|BUTTON|A)$/.test(e.target.tagName)) return;
      block(e);
    };
    window.addEventListener("wheel", block, { passive: false, capture: true });
    window.addEventListener("keydown", onKey, true);
    root.addEventListener("touchmove", hurry, { passive: true });

    const born = performance.now();
    let last = born, display = 0, raf = 0, state: "loading" | "opening" = "loading", stopped = false;
    let labelNow = -1;
    const px = (n: number) => `${n.toFixed(2)}%`;

    function paint(v: number) {
      const o = clamp01(v / 100), s = clamp01(o / 0.72), sT = clamp01(s / 0.5), sL = clamp01((s - 0.5) / 0.5), f = clamp01((o - 0.5) / 0.5);
      el.tlit.style.clipPath = `inset(-4px ${px((1 - sT) * 100)} -4px -4px)`;
      el.llit.style.clipPath = `inset(-4px -4px -4px ${px((1 - sL) * 100)})`;
      el.tscan.style.transform = `translate3d(${px(-(1 - sT) * 100)},0,0)`;
      el.tscan.style.opacity = sT > 0 && sT < 1 ? "1" : "0";
      el.lscan.style.transform = `translate3d(${px((1 - sL) * 100)},0,0)`;
      el.lscan.style.opacity = sL > 0 && sL < 1 ? "1" : "0";
      const fc = `inset(${px((1 - f) * 100)} -4px -4px -4px)`;
      el.tfill.style.clipPath = fc;
      el.lfill.style.clipPath = fc;
      el.rule.style.transform = `scaleX(${o.toFixed(4)})`;
      el.glow.style.opacity = (0.15 + 0.4 * o).toFixed(3);
      // odometer: ones rolls continuously, tens turns as the ones pass 9, hundreds turns at 100
      const ones = v % 10, tens = Math.floor(v / 10) % 10 + clamp01(ones - 9);
      el.ones.style.transform = `translate3d(0,${px(-(ones / 11) * 100)},0)`;
      el.tens.style.transform = `translate3d(0,${px(-(Math.min(tens, 10) / 11) * 100)},0)`;
      el.hund.style.transform = `translate3d(0,${px(-clamp01(v - 99) * 50)},0)`;
    }
    paint(0);

    function openTheDoor() {
      state = "opening"; locked = false;
      root!.dataset.state = "opening";
      window.removeEventListener("wheel", block, true);
      window.removeEventListener("keydown", onKey, true);
      const part = (el.tbar.getBoundingClientRect().height || 200) * 0.2;
      gsap.timeline({ onComplete: () => { html.dataset.preload = "done"; setGone(true); } })
        .to(el.hud, { opacity: 0, duration: 0.25, ease: "power2.out" }, 0)
        .to(el.tbar, { y: -part, duration: 0.4, ease: "power3.inOut" }, 0.05)
        .to(el.lbar, { y: part, duration: 0.4, ease: "power3.inOut" }, 0.05)
        .fromTo(el.flood, { scaleX: 0, scaleY: 0.012, opacity: 1 }, { scaleX: 1, scaleY: 1, duration: 0.3, ease: "power3.out" }, 0.12)
        .call(openDoor, undefined, 0.3) // the hero reveal and the camera intro start as the layer leaves
        .to(el.flood, { opacity: 0, duration: 0.25, ease: "power2.out" }, 0.45)
        .to([el.tbar, el.lbar], { y: 0, duration: 0.35, ease: "power3.inOut" }, 0.42)
        .to(root, { opacity: 0, duration: 0.4, ease: "power2.out" }, 0.5);
    }

    function tick(now: number) {
      if (stopped || state !== "loading") return;
      const t = now - born, dt = Math.min(0.1, (now - last) / 1000);
      last = now;
      const forced = t > MAX_MS || (hurryAt > 0 && now > hurryAt && t > 600);
      const cap = 1 - Math.pow(1 - clamp01(t / (minMs * 0.88)), 3); // never 100 before ~minMs, so a fast machine does not flicker
      const { value, label } = progress();
      const target = forced ? 1 : Math.min(value, cap);
      display += (target * 100 - display) * (1 - Math.exp(-dt / (forced ? 0.08 : 0.16)));
      if (display > 99.5 && target >= 1) display = 100;
      paint(display);
      const li = forced ? 3 : label;
      if (li !== labelNow) { labelNow = li; el.labels.style.transform = `translate3d(0,${-li * 1.5}em,0)`; }
      if (display >= 100) { window.setTimeout(openTheDoor, 120); state = "opening"; return; }
      raf = requestAnimationFrame(tick);
    }
    raf = requestAnimationFrame(tick);

    return () => {
      stopped = true;
      cancelAnimationFrame(raf);
      clearTimeout(fontTimer);
      window.removeEventListener("wheel", block, true);
      window.removeEventListener("keydown", onKey, true);
    };
  }, []);

  if (gone) return null;
  return (
    <div ref={ref} className="pl" data-state="loading" aria-hidden="true" style={{ "--pl-ar": String(MARK_AR) } as React.CSSProperties}>
      <noscript><style>{".pl{display:none!important}"}</style></noscript>
      <div className="pl-ground" />
      <div className="pl-glow" data-pl="glow" />
      <div className="pl-datum" />
      <div className="pl-axis" />
      <div className="pl-grain" />
      <div className="pl-flood" data-pl="flood" />
      <div className="pl-stage">
        <div className="pl-mark">
          <Bar k="t" d={MARK_T} />
          <Bar k="l" d={MARK_L} />
        </div>
      </div>
      <div className="pl-hud" data-pl="hud">
        <div className="pl-top">
          <span>Tesseracq Labs</span>
          <span>SpaceQuery</span>
        </div>
        <div className="pl-bottom">
          <div className="pl-rule"><div className="pl-rulefill" data-pl="rule" /></div>
          <div className="pl-row">
            <div className="pl-status">
              <span className="pl-tick" />
              <div className="pl-labels">
                <span className="pl-labelstrip" data-pl="labels">
                  {LABELS.map((l) => <span key={l} className="pl-label">{l}</span>)}
                </span>
              </div>
            </div>
            <div className="pl-count">
              <Slot id="hund" cells={["", "1"]} />
              <Slot id="tens" cells={TEN} />
              <Slot id="ones" cells={TEN} />
              <span className="pl-pct">%</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
