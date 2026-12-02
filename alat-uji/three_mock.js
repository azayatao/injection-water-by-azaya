export const DoubleSide = 2;
export class Vector3 {
  constructor(x = 0, y = 0, z = 0) { this.x = x; this.y = y; this.z = z; }
  set(x, y, z) { this.x = x; this.y = y; this.z = z; return this; }
  copy(v) { return this.set(v.x, v.y, v.z); }
  clone() { return new Vector3(this.x, this.y, this.z); }
  add(v) { this.x += v.x; this.y += v.y; this.z += v.z; return this; }
  sub(v) { this.x -= v.x; this.y -= v.y; this.z -= v.z; return this; }
  multiplyScalar(s) { this.x *= s; this.y *= s; this.z *= s; return this; }
  length() { return Math.hypot(this.x, this.y, this.z); }
  setLength(l) { const n = this.length() || 1; return this.multiplyScalar(l / n); }
  distanceTo(v) { return Math.hypot(this.x - v.x, this.y - v.y, this.z - v.z); }
  lerpVectors(a, b, t) { return this.set(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t); }
  project() { this.x = 0; this.y = 0; this.z = 0.5; return this; }
}
export class Vector2 { constructor(x = 0, y = 0) { this.x = x; this.y = y; } set(x, y) { this.x = x; this.y = y; return this; } }
class Color { set() { return this; } }
export class BufferAttribute { constructor(array, itemSize) { this.array = array; this.itemSize = itemSize; this.count = array.length / itemSize; this.needsUpdate = false; } getX(i) { return this.array[i]; } }
export class BufferGeometry {
  constructor() { this.attributes = {}; this.index = null; this.drawRange = { start: 0, count: Infinity }; }
  setAttribute(n, a) { this.attributes[n] = a; return this; }
  getAttribute(n) { return this.attributes[n]; }
  setIndex(a) { this.index = a; return this; }
  setDrawRange(s, c) { this.drawRange = { start: s, count: c }; }
  computeVertexNormals() {}
  dispose() {}
}
export class CylinderGeometry extends BufferGeometry {}
class Mat { constructor(o = {}) { Object.assign(this, o); this.color = new Color(); } dispose() {} }
export class MeshLambertMaterial extends Mat {}
export class MeshBasicMaterial extends Mat {}
export class LineBasicMaterial extends Mat {}
class Obj { constructor() { this.position = new Vector3(); this.scale = new Vector3(1, 1, 1); this.rotation = new Vector3(); this.children = []; this.parent = null; this.visible = true; }
  add(...o) { for (const c of o) { c.parent = this; this.children.push(c); } return this; }
  remove(c) { this.children = this.children.filter(x => x !== c); }
  updateMatrixWorld() {} localToWorld(v) { return v; } lookAt() {} }
export class Group extends Obj {}
export class Scene extends Obj {}
export class Mesh extends Obj { constructor(g, m) { super(); this.geometry = g; this.material = m; this.isMesh = true; } }
export class LineSegments extends Obj { constructor(g, m) { super(); this.geometry = g; this.material = m; } }
export class AmbientLight extends Obj { constructor() { super(); } }
export class DirectionalLight extends Obj { constructor() { super(); } }
export class PerspectiveCamera extends Obj { constructor() { super(); this.aspect = 1; this.up = new Vector3(0, 1, 0); } updateProjectionMatrix() {} setViewOffset(fw, fh, x, y, w, h) { this.view = { enabled: true, x, y }; } clearViewOffset() { if (this.view) this.view.enabled = false; } }
export class WebGLRenderer {
  constructor() { this.domElement = document.createElement('canvas'); }
  setPixelRatio() {} setClearColor() {} setSize(w, h) { this.domElement.width = w; this.domElement.height = h; }
  render(scene) {
    const out = [];
    const walk = o => { for (const c of o.children) { if (c.isMesh && c.geometry.attributes.position) { const g = c.geometry, n = g.index ? g.index.count : g.attributes.position.count; out.push({ tris: Math.min(n, g.drawRange.count) / 3, indexed: !!g.index }); } walk(c); } };
    walk(scene); window.__draw = out; window.__renders = (window.__renders || 0) + 1;
  }
  dispose() {}
}
function wpos(mesh, a, i) { // posisi dunia dari atribut posisi lokal
  const p = mesh.geometry.attributes.position.array, g = mesh.parent;
  return [p[a * 3] * (g.scale.x) + g.position.x, p[a * 3 + 1] * g.scale.y + g.position.y, p[a * 3 + 2] * g.scale.z + g.position.z];
}
export class Raycaster {
  setFromCamera() { this.r = window.__ray || null; }
  intersectObjects(objs) {
    if (!this.r) return [];
    const [o, d] = [this.r.o, this.r.d], hits = [];
    for (const mesh of objs) {
      const g = mesh.geometry, idx = g.index, n = idx ? idx.count : g.attributes.position.count;
      const end = Math.min(n, g.drawRange.start + g.drawRange.count);
      for (let i = Math.max(0, g.drawRange.start); i < end; i += 3) {
        const [a, b, c] = idx ? [idx.getX(i), idx.getX(i + 1), idx.getX(i + 2)] : [i, i + 1, i + 2];
        const A = wpos(mesh, a), B = wpos(mesh, b), C = wpos(mesh, c);
        const e1 = B.map((v, k) => v - A[k]), e2 = C.map((v, k) => v - A[k]);
        const cr = (u, v) => [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]], dt = (u, v) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
        const h = cr(d, e2), det = dt(e1, h); if (Math.abs(det) < 1e-12) continue;
        const s = o.map((v, k) => v - A[k]), u = dt(s, h) / det; if (u < 0 || u > 1) continue;
        const q = cr(s, e1), v = dt(d, q) / det; if (v < 0 || u + v > 1) continue;
        const t = dt(e2, q) / det; if (t > 0) hits.push({ object: mesh, faceIndex: Math.floor(i / 3), distance: t });
      }
    }
    return hits.sort((x, y) => x.distance - y.distance);
  }
}
