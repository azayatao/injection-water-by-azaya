import { Vector3 } from 'three';
export class OrbitControls {
  constructor(cam, dom) { this.object = cam; this.target = new Vector3(); this.minDistance = 0; this.maxDistance = Infinity; this.enableDamping = false; this.autoRotate = false; }
  update() { const d = this.object.position.distanceTo(this.target); if (d > this.maxDistance) { const v = this.object.position.clone().sub(this.target).setLength(this.maxDistance); this.object.position.copy(this.target.clone().add(v)); } if (d < this.minDistance && d > 0) { const v = this.object.position.clone().sub(this.target).setLength(this.minDistance); this.object.position.copy(this.target.clone().add(v)); } }
  addEventListener() {} removeEventListener() {} dispose() {}
}
