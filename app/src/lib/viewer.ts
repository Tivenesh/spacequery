import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { SparkRenderer, SplatFileType, SplatMesh } from "@sparkjsdev/spark";
import gsap from "gsap";
import type { Hit } from "./api";

// Adapted from tesseracq3d/site/src/lib/viewer.ts: render-on-demand loop (idle scenes sleep), one shared transform for
// splat + overlays, GSAP camera fly-to. Differences: loads a PLY from the API, frames the scene from the indexed object
// bounds, and draws 3D boxes for search hits instead of a single pin sphere.
const LIME = 0xdfff00;
type V3 = [number, number, number];

export class SceneViewer {
  readonly renderer: THREE.WebGLRenderer;
  readonly scene = new THREE.Scene();
  readonly camera = new THREE.PerspectiveCamera(50, 1, 0.01, 500);
  readonly controls: OrbitControls;
  readonly world = new THREE.Group();     // COLMAP axes (y down): rotate 180 degrees about X so the scene is upright
  private boxes = new THREE.Group();
  private pin = new THREE.Mesh(new THREE.SphereGeometry(1, 16, 12), new THREE.MeshBasicMaterial({ color: LIME, depthTest: false }));
  private spark: SparkRenderer;
  private splat: SplatMesh;
  private raf = 0;
  private renderUntil = 0;
  private tween: gsap.core.Timeline | null = null;
  private radius = 3;
  private labelEl: HTMLElement | null;
  private pinned = false;
  private ro: ResizeObserver;
  private tmp = new THREE.Vector3();
  private disposed = false;
  ready: Promise<void>;

  constructor(private canvas: HTMLCanvasElement, splatUrl: string, labelEl: HTMLElement | null, onProgress?: (f: number) => void) {
    this.labelEl = labelEl;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: false, alpha: false, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
    this.renderer.setClearColor(0x0b0b0a, 1);
    this.spark = new SparkRenderer({ renderer: this.renderer, onDirty: () => this.invalidate() });
    this.scene.add(this.spark);
    this.world.quaternion.set(1, 0, 0, 0);
    this.scene.add(this.world);
    this.splat = new SplatMesh({ url: splatUrl, fileType: /\.spz(\?|$)/.test(splatUrl) ? SplatFileType.SPZ : SplatFileType.PLY, onProgress: (e) => e.total && onProgress?.(e.loaded / e.total) });
    this.world.add(this.splat);
    this.world.add(this.boxes);
    this.pin.visible = false;
    this.pin.renderOrder = 10;
    this.world.add(this.pin);

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.addEventListener("change", () => this.invalidate());
    this.controls.addEventListener("start", () => { this.tween?.kill(); this.tween = null; });
    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(canvas.parentElement ?? canvas);
    this.resize();
    this.ready = this.splat.initialized.then(() => this.invalidate(1500));
  }

  /** Put the camera in front of the scene, from PLY-space bounds (robust percentiles of the object centres). */
  frame(min: number[], max: number[], home?: { position: number[]; target: number[]; up: number[] } | null) {
    const c = new THREE.Vector3((min[0] + max[0]) / 2, (min[1] + max[1]) / 2, (min[2] + max[2]) / 2);
    const size = new THREE.Vector3(max[0] - min[0], max[1] - min[1], max[2] - min[2]);
    this.radius = Math.max(0.5, size.length() / 2);
    const t = this.world.localToWorld(c.clone());
    this.controls.target.copy(t);
    this.camera.position.copy(t).add(new THREE.Vector3(0.9, 0.55, 1.35).normalize().multiplyScalar(this.radius * 2.1));
    this.controls.minDistance = this.radius * 0.05;
    this.controls.maxDistance = this.radius * 8;
    this.camera.near = this.radius * 0.01; this.camera.far = this.radius * 40;
    this.camera.updateProjectionMatrix();
    if (home) {                      // a real capture camera, so the first view looks like the footage (PLY space -> world is the 180 degree flip)
      const f = (a: number[]) => new THREE.Vector3(a[0], -a[1], -a[2]);
      this.controls.target.copy(f(home.target));
      this.camera.position.copy(f(home.target)).add(f(home.position).sub(f(home.target)).multiplyScalar(1.7));   // step back for context
      this.camera.up.copy(f(home.up).normalize());
    }
    this.controls.update();
    this.invalidate(800);
  }

  /** Draw one box per hit (selected = lime, the rest dim) and fly to the selected one. */
  showHits(hits: Hit[], selected: number | null, label?: string) {
    this.boxes.clear();
    for (const h of hits) {
      const sel = h.obj_id === selected;
      const b = this.makeBox(h, sel);
      this.boxes.add(b);
    }
    const sel = hits.find((h) => h.obj_id === selected);
    if (sel) {
      const c = sel.center as V3, ext = sel.box_max.map((v, i) => v - sel.box_min[i]);
      const r = Math.max(0.02, Math.hypot(...ext) / 2);
      this.pin.position.set(...c);
      this.pin.scale.setScalar(Math.max(r * 0.07, this.radius * 0.004));
      this.pin.visible = true; this.pinned = true;
      if (this.labelEl && label) this.labelEl.textContent = label;
      this.flyTo(c, r);
    } else {
      this.pin.visible = false; this.pinned = false;
    }
    this.invalidate(600);
  }

  clear() { this.boxes.clear(); this.pin.visible = false; this.pinned = false; this.invalidate(300); }

  private makeBox(h: Hit, sel: boolean) {
    const sz = h.box_max.map((v, i) => v - h.box_min[i]);
    const g = new THREE.EdgesGeometry(new THREE.BoxGeometry(sz[0], sz[1], sz[2]));
    const m = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: sel ? LIME : 0xffffff, transparent: true, opacity: sel ? 1 : 0.28, depthTest: false }));
    m.position.set(...(h.center as V3));
    m.renderOrder = sel ? 9 : 8;
    m.userData.objId = h.obj_id;
    return m;
  }

  private flyTo(c: V3, r: number) {
    this.tween?.kill();
    const target = this.world.localToWorld(new THREE.Vector3(...c));
    const dir = this.camera.position.clone().sub(this.controls.target).normalize();
    const dist = THREE.MathUtils.clamp(r * 3.2, this.radius * 0.12, this.radius * 2.2);
    const pos = target.clone().addScaledVector(dir, dist);
    const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduce) { this.controls.target.copy(target); this.camera.position.copy(pos); this.invalidate(500); return; }
    this.tween = gsap.timeline({ defaults: { duration: 1.1, ease: "power3.inOut" } })
      .to(this.controls.target, { x: target.x, y: target.y, z: target.z }, 0)
      .to(this.camera.position, { x: pos.x, y: pos.y, z: pos.z }, 0);
    this.invalidate(1300);
  }

  private resize() {
    const p = this.canvas.parentElement ?? this.canvas;
    const w = Math.max(1, p.clientWidth), h = Math.max(1, p.clientHeight);
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.invalidate(400);
  }

  invalidate(extraMs = 0) {
    if (extraMs) this.renderUntil = Math.max(this.renderUntil, performance.now() + extraMs);
    if (!this.raf && !this.disposed && !document.hidden) this.raf = requestAnimationFrame(this.frameFn);
  }

  private frameFn = (t: number) => {
    this.raf = 0;
    if (this.disposed) return;
    const moved = this.controls.update();
    this.renderer.render(this.scene, this.camera);
    this.updateLabel();
    if ((moved || this.tween?.isActive() || t < this.renderUntil) && !this.raf) this.raf = requestAnimationFrame(this.frameFn);
  };

  private updateLabel() {
    const el = this.labelEl;
    if (!el) return;
    if (!this.pinned) { el.style.opacity = "0"; return; }
    const v = this.tmp.copy(this.pin.position);
    this.world.localToWorld(v);
    v.project(this.camera);
    const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
    el.style.transform = `translate3d(${((v.x * 0.5 + 0.5) * w).toFixed(1)}px, ${((-v.y * 0.5 + 0.5) * h).toFixed(1)}px, 0)`;
    el.style.opacity = v.z < 1 ? "1" : "0";
  }

  dispose() {
    this.disposed = true;
    this.tween?.kill();
    cancelAnimationFrame(this.raf);
    this.ro.disconnect();
    this.controls.dispose();
    this.splat.dispose();
    this.renderer.dispose();
  }
}
