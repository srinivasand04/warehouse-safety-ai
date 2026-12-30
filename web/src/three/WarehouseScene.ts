/**
 * The 3D warehouse. Plain three.js, no React: the component feeds it frames and options, and
 * the render loop glides the figures between the ~15 position updates per second.
 */
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { trackSeverity } from "../liveState";
import type { Alert, CameraMap, Severity, TrackFrame, TrackPoint } from "../types";
import { angleDelta, headingToRotation, toThree } from "./coords";
import { buildCctv, buildLabel, buildModel, disposeTree, KIND_COLOR, type ObjectKind } from "./models";

export type ViewName = "overview" | "top" | "floor" | "cctv";

export interface SceneOptions {
  forecast: boolean;
  trails: boolean;
  zones: boolean;
  labels: boolean;
}

export interface SceneFrame {
  frame: TrackFrame | null;
  recent: TrackFrame[]; // the last seconds, for the trails
  alerts: Alert[]; // open at this moment
}

type Bounds = [number, number, number, number];

interface Actor {
  root: THREE.Group;
  model: THREE.Group;
  kind: ObjectKind;
  ring: THREE.Mesh<THREE.RingGeometry, THREE.MeshBasicMaterial>;
  beam: THREE.Mesh<THREE.CylinderGeometry, THREE.MeshBasicMaterial>;
  label: THREE.Sprite;
  target: THREE.Vector3;
  heading: number | null;
  severity: Severity | null;
}

interface Link {
  line: THREE.Mesh<THREE.CylinderGeometry, THREE.MeshBasicMaterial>;
  label: THREE.Sprite;
  text: string;
  a: number;
  b: number;
}

const SEV_COLOR: Record<Severity, number> = { WARNING: 0xf5a300, CRITICAL: 0xff2d26 };
const GLIDE_S = 0.09; // time constant of the smoothing
const FLY_S = 0.8;
const JUMP_M = 3; // a bigger step is a new position, not a movement
const MAX_DOTS = 1500;
const UP = new THREE.Vector3(0, 1, 0);

export class WarehouseScene {
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene = new THREE.Scene();
  private readonly camera = new THREE.PerspectiveCamera(45, 1, 0.1, 300);
  private readonly controls: OrbitControls;
  private readonly sun = new THREE.DirectionalLight(0xfff3e0, 2.2);
  private readonly resizer: ResizeObserver;
  private readonly timer = new THREE.Timer();
  private readonly forecastDots: THREE.InstancedMesh;
  private readonly trailDots: THREE.InstancedMesh;
  private readonly calm = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;

  private hall = new THREE.Group(); // floor, zones, CCTV: rebuilt per camera
  private zones = new THREE.Group();
  private cctv = new THREE.Group();
  private actors = new Map<number, Actor>();
  private links = new Map<string, Link>();
  private info: CameraMap | null = null;
  private bounds: Bounds = [-10, 10, -10, 10];
  private data: SceneFrame = { frame: null, recent: [], alerts: [] };
  private options: SceneOptions = { forecast: true, trails: false, zones: true, labels: true };
  private selected: number | null = null;
  private following = false;
  private runId = "";
  private flight: { p0: THREE.Vector3; p1: THREE.Vector3; t0: THREE.Vector3; t1: THREE.Vector3; f0: number; f1: number; s: number } | null = null;
  private down: { x: number; y: number } | null = null;

  /** Throws when the browser has no WebGL. */
  constructor(
    private readonly host: HTMLElement,
    private readonly onSelect: (trackId: number | null) => void,
    private readonly onUserMove: () => void,
  ) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
    this.renderer.shadowMap.enabled = true;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    host.appendChild(this.renderer.domElement);

    this.scene.background = new THREE.Color(0x0b1016);
    this.scene.fog = new THREE.Fog(0x0b1016, 45, 95);
    this.scene.add(new THREE.HemisphereLight(0xdfe9f5, 0x2a3038, 1.6), this.sun, this.sun.target);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(1024, 1024);
    this.sun.shadow.bias = -0.0005;

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.maxPolarAngle = Math.PI * 0.49; // never below the floor
    this.controls.minDistance = 1.5;
    this.controls.maxDistance = 70;
    this.controls.addEventListener("start", this.handleUserMove);

    this.forecastDots = this.makeDots(0.09, 0.95);
    this.trailDots = this.makeDots(0.06, 0.45);
    this.scene.add(this.hall);

    const el = this.renderer.domElement;
    el.addEventListener("pointerdown", this.handleDown);
    el.addEventListener("pointerup", this.handleUp);
    this.resizer = new ResizeObserver(() => this.resize());
    this.resizer.observe(host);
    this.resize();
    this.renderer.setAnimationLoop((now) => this.tick(now));
  }

  // ------------------------------------------------------------------ input

  setCamera(info: CameraMap | null, bounds: Bounds, imageUrl: string | null): void {
    disposeTree(this.hall);
    this.info = info;
    this.bounds = bounds;
    this.hall = new THREE.Group();
    this.scene.add(this.hall);
    this.buildFloor(imageUrl);
    this.buildZones();
    this.buildCctvView();
    const [cx, cy] = this.center();
    this.sun.position.set(...toThree(cx - 12, cy - 8, 26));
    this.sun.target.position.set(...toThree(cx, cy));
    const half = Math.max(bounds[1] - bounds[0], bounds[3] - bounds[2]) / 2 + 3;
    Object.assign(this.sun.shadow.camera, { left: -half, right: half, top: half, bottom: -half, far: 70 });
    this.sun.shadow.camera.updateProjectionMatrix();
    this.setOptions(this.options);
  }

  setOptions(o: SceneOptions): void {
    this.options = o;
    this.zones.visible = o.zones;
    for (const a of this.actors.values()) a.label.visible = o.labels;
    this.drawDots();
  }

  setFrame(data: SceneFrame): void {
    this.data = data;
    const run = data.frame ? `${data.frame.camera_id}/${data.frame.run_id}` : "";
    if (run !== this.runId) {
      for (const id of [...this.actors.keys()]) this.removeActor(id);
      this.runId = run;
    }
    const severity = trackSeverity(data.alerts);
    const seen = new Set<number>();
    for (const o of data.frame?.objects ?? []) {
      seen.add(o.track_id);
      this.placeActor(o, severity.get(o.track_id) ?? null);
    }
    for (const id of [...this.actors.keys()]) if (!seen.has(id)) this.removeActor(id);
    this.updateLinks();
    this.drawDots();
  }

  select(trackId: number | null, follow: boolean): void {
    this.selected = trackId;
    this.following = follow && trackId !== null;
    if (this.following) this.flight = null;
  }

  setView(name: ViewName): void {
    const [x0, x1, y0, y1] = this.bounds;
    const [cx, cy] = this.center();
    const size = Math.max(x1 - x0, y1 - y0);
    const target = new THREE.Vector3(...toThree(cx, cy));
    const pose = this.info?.pose;
    if (name === "cctv" && pose) {
      const [px, py, pz] = pose.position_m;
      const reach = 8; // orbit around a point 8 m ahead
      const [fx, fy, fz] = pose.forward;
      this.flyTo(
        new THREE.Vector3(...toThree(px, py, pz)),
        new THREE.Vector3(...toThree(px + fx * reach, py + fy * reach, pz + fz * reach)),
        pose.vertical_fov_deg,
      );
    } else if (name === "top") {
      const tall = Math.max(y1 - y0, (x1 - x0) / this.camera.aspect) + 2;
      const h = tall / 2 / Math.tan((45 * Math.PI) / 360);
      this.flyTo(new THREE.Vector3(...toThree(cx, cy - 0.01, h)), target);
    } else if (name === "floor") {
      this.flyTo(new THREE.Vector3(...toThree(cx, y0 + 1, 1.7)), new THREE.Vector3(...toThree(cx, cy, 1.2)));
    } else {
      this.flyTo(new THREE.Vector3(...toThree(cx + size * 0.45, cy - size * 0.75, size * 0.6)), target);
    }
  }

  /** Fly to the given objects (the two of a collision alert, or the person in a zone). */
  focus(trackIds: number[]): void {
    const pts = trackIds.flatMap((id) => this.actors.get(id)?.target ?? []);
    if (pts.length === 0) return;
    const mid = pts.reduce((s, p) => s.add(p), new THREE.Vector3()).divideScalar(pts.length);
    const spread = Math.max(0, ...pts.map((p) => p.distanceTo(mid)));
    const dir = this.camera.position.clone().sub(this.controls.target).setY(0);
    if (dir.lengthSq() < 0.01) dir.set(0.5, 0, 1);
    dir.normalize().multiplyScalar(5.5 + spread * 1.6);
    this.flyTo(mid.clone().add(dir).setY(4.5 + spread), mid.setY(0.8));
  }

  dispose(): void {
    this.renderer.setAnimationLoop(null);
    this.resizer.disconnect();
    this.controls.removeEventListener("start", this.handleUserMove);
    this.controls.dispose();
    this.renderer.domElement.removeEventListener("pointerdown", this.handleDown);
    this.renderer.domElement.removeEventListener("pointerup", this.handleUp);
    disposeTree(this.scene);
    this.sun.shadow.map?.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }

  // ------------------------------------------------------------------ hall

  private center(): [number, number] {
    const [x0, x1, y0, y1] = this.bounds;
    return [(x0 + x1) / 2, (y0 + y1) / 2];
  }

  private buildFloor(imageUrl: string | null): void {
    const c = this.info;
    const [cx, cy] = this.center();
    const base = new THREE.Mesh(
      new THREE.PlaneGeometry(200, 200),
      new THREE.MeshStandardMaterial({ color: 0x10161d, roughness: 1 }),
    );
    base.rotation.x = -Math.PI / 2;
    base.position.set(...toThree(cx, cy, -0.03));
    this.hall.add(base);

    if (imageUrl && c?.scale_px_per_m && c.offset_m && c.image_width_px && c.image_height_px) {
      const [w, h] = [c.image_width_px / c.scale_px_per_m, c.image_height_px / c.scale_px_per_m];
      const mat = new THREE.MeshStandardMaterial({ color: 0x59626c, roughness: 0.9 });
      const plan = new THREE.Mesh(new THREE.PlaneGeometry(w, h), mat);
      plan.rotation.x = -Math.PI / 2;
      plan.position.set(...toThree(w / 2 - c.offset_m[0], h / 2 - c.offset_m[1]));
      plan.receiveShadow = true;
      this.hall.add(plan);
      new THREE.TextureLoader().setCrossOrigin("use-credentials").load(
        imageUrl,
        (tex) => {
          if (!plan.parent?.parent) return tex.dispose(); // the camera changed meanwhile
          tex.colorSpace = THREE.SRGBColorSpace;
          tex.anisotropy = Math.min(8, this.renderer.capabilities.getMaxAnisotropy());
          mat.map = tex;
          mat.color.set(0xffffff);
          mat.needsUpdate = true;
        },
        undefined,
        () => console.warn("floor plan image not loaded", imageUrl),
      );
    } else {
      base.receiveShadow = true;
      const grid = new THREE.GridHelper(60, 60, 0x33404f, 0x1f2935);
      grid.position.set(...toThree(Math.round(cx), Math.round(cy), 0));
      this.hall.add(grid);
    }
  }

  private buildZones(): void {
    this.zones = new THREE.Group();
    const material = (opacity: number) =>
      new THREE.MeshBasicMaterial({ color: 0xff2d26, transparent: true, opacity, side: THREE.DoubleSide, depthWrite: false });
    for (const z of this.info?.zones ?? []) {
      const area = new THREE.Mesh(
        new THREE.ShapeGeometry(new THREE.Shape(z.polygon_m.map(([x, y]) => new THREE.Vector2(x, y)))),
        material(0.2),
      );
      area.rotation.x = -Math.PI / 2;
      area.position.y = 0.015;
      this.zones.add(area);
      z.polygon_m.forEach(([ax, ay], i) => {
        const [bx, by] = z.polygon_m[(i + 1) % z.polygon_m.length];
        const wall = new THREE.Mesh(new THREE.PlaneGeometry(Math.hypot(bx - ax, by - ay), 0.7), material(0.16));
        wall.position.set(...toThree((ax + bx) / 2, (ay + by) / 2, 0.35));
        wall.rotation.y = Math.atan2(by - ay, bx - ax);
        this.zones.add(wall);
      });
      const n = z.polygon_m.length;
      const label = buildLabel(z.name.replace(/_/g, " "), "rgba(190,28,22,0.85)");
      label.position.set(
        ...toThree(z.polygon_m.reduce((s, p) => s + p[0], 0) / n, z.polygon_m.reduce((s, p) => s + p[1], 0) / n, 1.2),
      );
      this.zones.add(label);
    }
    this.hall.add(this.zones);
  }

  private buildCctvView(): void {
    this.cctv = new THREE.Group();
    const pose = this.info?.pose;
    if (pose) {
      const pos = new THREE.Vector3(...toThree(...pose.position_m));
      const eye = new THREE.PerspectiveCamera(
        pose.vertical_fov_deg,
        pose.frame_width_px / pose.frame_height_px,
      );
      eye.position.copy(pos);
      eye.lookAt(pos.clone().add(new THREE.Vector3(...toThree(...pose.forward))));
      eye.updateMatrixWorld();
      const body = buildCctv();
      body.position.copy(pos);
      body.quaternion.copy(eye.quaternion);
      const corner = (x: number, y: number) => {
        const dir = new THREE.Vector3(x, y, 0.5).unproject(eye).sub(pos).normalize();
        const toFloor = dir.y < 0 ? -pos.y / dir.y : Infinity;
        return pos.clone().addScaledVector(dir, Math.min(toFloor, 16));
      };
      const [a, b, c, d] = [corner(-1, -1), corner(1, -1), corner(1, 1), corner(-1, 1)];
      const rays = new THREE.LineSegments(
        new THREE.BufferGeometry().setFromPoints([pos, a, pos, b, pos, c, pos, d, a, b, b, c, c, d, d, a]),
        new THREE.LineBasicMaterial({ color: 0x4a9eff, transparent: true, opacity: 0.35 }),
      );
      const pole = new THREE.Mesh(
        new THREE.CylinderGeometry(0.03, 0.03, pos.y, 8),
        new THREE.MeshStandardMaterial({ color: 0x5b6673 }),
      );
      pole.position.set(pos.x, pos.y / 2, pos.z);
      const label = buildLabel("CCTV", "rgba(38,98,170,0.85)");
      label.position.copy(pos).add(new THREE.Vector3(0, 0.5, 0));
      this.cctv.add(body, rays, pole, label);
    }
    this.hall.add(this.cctv);
  }

  // ------------------------------------------------------------------ people and forklifts

  private placeActor(o: TrackPoint, severity: Severity | null): void {
    const kind: ObjectKind = o.operator ? "operator" : o.cls === "forklift" ? "forklift" : "person";
    let a = this.actors.get(o.track_id);
    const at = new THREE.Vector3(...toThree(o.x_m, o.y_m));
    if (a && a.kind !== kind) {
      const heading = a.heading;
      this.removeActor(o.track_id);
      a = this.addActor(o.track_id, kind, at);
      a.heading = heading;
      a.model.rotation.y = heading ?? 0;
    }
    a ??= this.addActor(o.track_id, kind, at);
    if (a.root.position.distanceTo(at) > JUMP_M) a.root.position.copy(at);
    a.target.copy(at);
    if (o.heading_deg !== null && (o.speed ?? 0) > 0.3) {
      const h = headingToRotation(o.heading_deg);
      if (a.heading === null) a.model.rotation.y = h;
      a.heading = h; // kept when the object stops
    }
    a.severity = severity;
  }

  private addActor(id: number, kind: ObjectKind, at: THREE.Vector3): Actor {
    const root = new THREE.Group();
    const model = buildModel(kind);
    model.traverse((m) => (m.userData.trackId = id));
    const r = kind === "forklift" ? 1.6 : 0.55;
    const ring = new THREE.Mesh(
      new THREE.RingGeometry(r, r + 0.14, 40),
      new THREE.MeshBasicMaterial({ color: KIND_COLOR[kind], transparent: true, side: THREE.DoubleSide }),
    );
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = 0.03;
    const beam = new THREE.Mesh(
      new THREE.CylinderGeometry(r, r, 4, 28, 1, true),
      new THREE.MeshBasicMaterial({ color: SEV_COLOR.CRITICAL, transparent: true, opacity: 0.16, side: THREE.DoubleSide, depthWrite: false }),
    );
    beam.position.y = 2;
    beam.visible = false;
    const label = buildLabel(kind === "operator" ? `driver #${id}` : `#${id}`);
    label.position.y = kind === "forklift" ? 2.65 : kind === "operator" ? 3.1 : 2.1;
    label.visible = this.options.labels;
    root.add(model, ring, beam, label);
    root.position.copy(at);
    this.scene.add(root);
    const actor: Actor = { root, model, kind, ring, beam, label, target: at.clone(), heading: null, severity: null };
    this.actors.set(id, actor);
    return actor;
  }

  private removeActor(id: number): void {
    const a = this.actors.get(id);
    if (!a) return;
    disposeTree(a.root);
    this.actors.delete(id);
  }

  /** A glowing bar with the distance, between the two sides of each open collision alert. */
  private updateLinks(): void {
    const wanted = new Map<string, Alert>();
    for (const al of this.data.alerts) {
      const [a, b] = al.track_ids;
      if (al.kind !== "collision" || !this.actors.has(a) || !this.actors.has(b)) continue;
      const key = `${a}-${b}`;
      if (wanted.get(key)?.severity !== "CRITICAL") wanted.set(key, al);
    }
    for (const [key, link] of this.links) {
      if (wanted.has(key)) continue;
      disposeTree(link.line);
      disposeTree(link.label);
      this.links.delete(key);
    }
    for (const [key, al] of wanted) {
      const [a, b] = al.track_ids;
      const meters = this.actors.get(a)!.target.distanceTo(this.actors.get(b)!.target);
      const text = `${meters.toFixed(1)} m`;
      let link = this.links.get(key);
      if (!link) {
        const line = new THREE.Mesh(
          new THREE.CylinderGeometry(0.05, 0.05, 1, 8),
          new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.9 }),
        );
        link = { line, label: buildLabel(text), text, a, b };
        this.scene.add(line, link.label);
        this.links.set(key, link);
      } else if (link.text !== text) {
        disposeTree(link.label);
        link.label = buildLabel(text);
        link.text = text;
        this.scene.add(link.label);
      }
      link.line.material.color.set(SEV_COLOR[al.severity]);
    }
  }

  private makeDots(radius: number, opacity: number): THREE.InstancedMesh {
    const m = new THREE.InstancedMesh(
      new THREE.CircleGeometry(radius, 10).rotateX(-Math.PI / 2),
      new THREE.MeshBasicMaterial({ transparent: true, opacity }),
      MAX_DOTS,
    );
    m.count = 0;
    m.frustumCulled = false;
    this.scene.add(m);
    return m;
  }

  private drawDots(): void {
    const put = (dots: THREE.InstancedMesh, list: { x: number; y: number; color: number }[]) => {
      const matrix = new THREE.Matrix4();
      const color = new THREE.Color();
      dots.count = Math.min(list.length, MAX_DOTS);
      list.slice(0, MAX_DOTS).forEach((d, i) => {
        dots.setMatrixAt(i, matrix.makeTranslation(...toThree(d.x, d.y, 0.04)));
        dots.setColorAt(i, color.set(d.color));
      });
      dots.instanceMatrix.needsUpdate = true;
      if (dots.instanceColor) dots.instanceColor.needsUpdate = true;
    };
    const colorOf = (id: number) => {
      const a = this.actors.get(id);
      return a?.severity ? SEV_COLOR[a.severity] : KIND_COLOR[a?.kind ?? "person"];
    };
    const moving = (this.data.frame?.objects ?? []).filter((o) => !o.operator && (o.speed ?? 0) > 0.3);
    put(
      this.forecastDots,
      this.options.forecast
        ? moving.flatMap((o) => (o.future ?? []).map(([x, y]) => ({ x, y, color: colorOf(o.track_id) })))
        : [],
    );
    put(
      this.trailDots,
      this.options.trails
        ? this.data.recent.flatMap((f) => f.objects.map((o) => ({ x: o.x_m, y: o.y_m, color: colorOf(o.track_id) })))
        : [],
    );
  }

  // ------------------------------------------------------------------ render loop

  private tick(now: number): void {
    this.timer.update(now);
    const dt = Math.min(0.1, this.timer.getDelta());
    const glide = 1 - Math.exp(-dt / GLIDE_S);
    const pulse = this.calm ? 1 : 0.65 + 0.35 * Math.sin(now / 130);
    const follow = this.following && this.selected !== null ? this.actors.get(this.selected) : undefined;
    const before = follow?.root.position.clone();

    for (const [id, a] of this.actors) {
      a.root.position.lerp(a.target, glide);
      if (a.heading !== null) a.model.rotation.y += angleDelta(a.model.rotation.y, a.heading) * glide;
      const chosen = id === this.selected;
      a.ring.material.color.set(a.severity ? SEV_COLOR[a.severity] : chosen ? 0xffffff : KIND_COLOR[a.kind]);
      a.ring.material.opacity = a.severity ? pulse : chosen ? 1 : 0.55;
      a.ring.scale.setScalar(a.severity ? 1 + 0.12 * pulse : 1);
      a.beam.visible = a.severity === "CRITICAL";
    }
    for (const l of this.links.values()) {
      const a = this.actors.get(l.a);
      const b = this.actors.get(l.b);
      if (!a || !b) continue;
      const along = b.root.position.clone().sub(a.root.position);
      l.line.position.copy(a.root.position).addScaledVector(along, 0.5).setY(0.9);
      l.line.scale.y = Math.max(0.01, along.length());
      l.line.quaternion.setFromUnitVectors(UP, along.lengthSq() > 1e-6 ? along.normalize() : UP);
      l.line.material.opacity = pulse;
      l.label.position.copy(l.line.position).setY(1.35);
    }
    if (follow && before) {
      const moved = follow.root.position.clone().sub(before);
      const drift = follow.root.position.clone().setY(1).sub(this.controls.target).multiplyScalar(glide * 0.4);
      this.camera.position.add(moved).add(drift);
      this.controls.target.add(moved).add(drift);
    }
    this.fly(dt);
    this.controls.update();
    const pose = this.info?.pose;
    // Inside the CCTV housing its own model would block the view.
    this.cctv.visible = !pose || this.camera.position.distanceTo(new THREE.Vector3(...toThree(...pose.position_m))) > 1.2;
    this.renderer.render(this.scene, this.camera);
  }

  private flyTo(position: THREE.Vector3, target: THREE.Vector3, fov = 45): void {
    this.following = false;
    this.flight = {
      p0: this.camera.position.clone(), p1: position,
      t0: this.controls.target.clone(), t1: target,
      f0: this.camera.fov, f1: fov,
      s: this.calm ? 1 : 0,
    };
  }

  private fly(dt: number): void {
    const f = this.flight;
    if (!f) return;
    f.s = Math.min(1, f.s + dt / FLY_S);
    const e = f.s * f.s * (3 - 2 * f.s);
    this.camera.position.lerpVectors(f.p0, f.p1, e);
    this.controls.target.lerpVectors(f.t0, f.t1, e);
    this.camera.fov = f.f0 + (f.f1 - f.f0) * e;
    this.camera.updateProjectionMatrix();
    if (f.s >= 1) this.flight = null;
  }

  private resize(): void {
    const { clientWidth: w, clientHeight: h } = this.host;
    if (!w || !h) return;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  // ------------------------------------------------------------------ mouse

  private readonly handleUserMove = (): void => {
    this.flight = null;
    this.onUserMove();
  };

  private readonly handleDown = (e: PointerEvent): void => {
    this.down = { x: e.clientX, y: e.clientY };
  };

  private readonly handleUp = (e: PointerEvent): void => {
    if (!this.down || Math.hypot(e.clientX - this.down.x, e.clientY - this.down.y) > 5) return; // a drag
    const r = this.renderer.domElement.getBoundingClientRect();
    const ray = new THREE.Raycaster();
    ray.setFromCamera(
      new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2),
      this.camera,
    );
    const hit = ray.intersectObjects([...this.actors.values()].flatMap((a) => [a.model, a.ring]))[0];
    const id = hit?.object.userData.trackId ?? [...this.actors].find(([, a]) => a.ring === hit?.object)?.[0];
    this.onSelect(id ?? null);
  };
}
