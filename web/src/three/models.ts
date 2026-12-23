// Simple figures built from primitives: no downloads, and light enough for a laptop GPU.
import * as THREE from "three";

export type ObjectKind = "person" | "forklift" | "operator";

export const KIND_COLOR: Record<ObjectKind, number> = {
  person: 0x2ecc71,
  forklift: 0xffb020,
  operator: 0x9aa3ad,
};

function mesh(geo: THREE.BufferGeometry, color: number, x: number, y: number, z: number): THREE.Mesh {
  const m = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color, roughness: 0.65 }));
  m.position.set(x, y, z);
  m.castShadow = true;
  return m;
}

const box = (w: number, h: number, d: number) => new THREE.BoxGeometry(w, h, d);

/** A 1.75 m worker facing +x, with a vest and a helmet. */
function buildPerson(kind: ObjectKind): THREE.Group {
  const g = new THREE.Group();
  const vest = KIND_COLOR[kind];
  for (const side of [-1, 1]) {
    g.add(mesh(new THREE.CylinderGeometry(0.08, 0.07, 0.8, 8), 0x2b3644, 0, 0.4, side * 0.11));
    g.add(mesh(new THREE.CylinderGeometry(0.055, 0.05, 0.6, 8), 0xd9dee4, 0, 1.12, side * 0.27));
  }
  g.add(mesh(new THREE.CylinderGeometry(0.21, 0.18, 0.62, 12), vest, 0, 1.12, 0));
  const stripe = mesh(new THREE.CylinderGeometry(0.212, 0.205, 0.07, 12), 0xf4f7fa, 0, 1.08, 0);
  g.add(stripe);
  g.add(mesh(new THREE.SphereGeometry(0.125, 14, 10), 0xd8a67f, 0, 1.56, 0));
  g.add(mesh(new THREE.SphereGeometry(0.15, 14, 8, 0, Math.PI * 2, 0, Math.PI / 2), 0xf5d442, 0, 1.59, 0));
  g.add(mesh(box(0.12, 0.02, 0.2), 0xf5d442, 0.16, 1.6, 0)); // helmet brim: shows where they face
  return g;
}

/** A 2.4 x 1.2 m forklift; forks point to +x. */
function buildForklift(): THREE.Group {
  const g = new THREE.Group();
  const [yellow, dark] = [KIND_COLOR.forklift, 0x20262e];
  g.add(mesh(box(1.5, 0.55, 1.1), yellow, -0.35, 0.6, 0));
  g.add(mesh(box(0.45, 0.5, 1.1), yellow, -0.95, 1.0, 0)); // counterweight
  g.add(mesh(box(0.45, 0.12, 0.5), dark, -0.45, 0.95, 0)); // seat
  g.add(mesh(box(0.1, 0.5, 0.5), dark, -0.68, 1.2, 0));
  for (const z of [-0.5, 0.5]) {
    g.add(mesh(box(0.06, 1.25, 0.06), dark, 0.3, 1.5, z)); // cage
    g.add(mesh(box(0.06, 1.0, 0.06), dark, -0.95, 1.65, z));
    g.add(mesh(box(0.09, 2.0, 0.09), dark, 0.5, 1.15, z * 0.7)); // mast
    g.add(mesh(box(1.05, 0.05, 0.13), 0x8c96a3, 1.1, 0.12, z * 0.5)); // fork
    for (const [x, r] of [[0.15, 0.32], [-0.85, 0.26]] as const) {
      const wheel = mesh(new THREE.CylinderGeometry(r, r, 0.22, 18), 0x11151a, x, r, z);
      wheel.rotation.x = Math.PI / 2;
      g.add(wheel);
    }
  }
  g.add(mesh(box(1.35, 0.06, 1.06), dark, -0.33, 2.13, 0)); // roof
  g.add(mesh(box(0.08, 0.5, 0.95), dark, 0.58, 0.5, 0)); // carriage
  return g;
}

export function buildModel(kind: ObjectKind): THREE.Group {
  return kind === "forklift" ? buildForklift() : buildPerson(kind);
}

/** A small CCTV housing looking along -z (three.js "lookAt" for cameras). */
export function buildCctv(): THREE.Group {
  const g = new THREE.Group();
  g.add(mesh(box(0.2, 0.2, 0.45), 0xe8edf2, 0, 0, 0));
  const lens = mesh(new THREE.CylinderGeometry(0.075, 0.075, 0.08, 14), 0x10151b, 0, 0, -0.25);
  lens.rotation.x = Math.PI / 2;
  g.add(lens);
  return g;
}

/** A text label that always faces the viewer. */
export function buildLabel(text: string, background = "rgba(11,16,22,0.8)"): THREE.Sprite {
  const canvas = document.createElement("canvas");
  canvas.width = 256;
  canvas.height = 64;
  const ctx = canvas.getContext("2d")!;
  ctx.font = "600 38px system-ui, 'Segoe UI', sans-serif";
  const w = Math.min(252, ctx.measureText(text).width + 30);
  ctx.fillStyle = background;
  ctx.beginPath();
  ctx.roundRect((256 - w) / 2, 4, w, 56, 12);
  ctx.fill();
  ctx.fillStyle = "#ffffff";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, 128, 34);
  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map, depthTest: false, transparent: true }));
  s.scale.set(1.8, 0.45, 1);
  s.renderOrder = 10;
  return s;
}

/** Free the GPU memory of everything below `root`. three.js does not do this by itself. */
export function disposeTree(root: THREE.Object3D): void {
  root.traverse((o) => {
    const m = o as THREE.Mesh;
    m.geometry?.dispose();
    for (const mat of [m.material ?? []].flat()) {
      (mat as THREE.MeshBasicMaterial).map?.dispose();
      mat.dispose();
    }
  });
  root.removeFromParent();
}
