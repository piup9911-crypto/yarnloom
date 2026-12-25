import * as THREE from "three";
import type { CollisionShell } from "./collision-shell";
import type { NeckScarfSolution, TwigArmSolution } from "./scarf-arms-physics";

interface DistLink {
  a: number;
  b: number;
  rest: number;
  alpha: number;
}

/**
 * Stateful 60 FPS XPBD live simulation for interactive scarf tugging (`揪线拉扯`).
 * Lets the user grab & lift any collar or draped tail node in real time, swings with
 * momentum & gravity on release, and collides cleanly against the host `CollisionShell`!
 */
export class LiveScarfTugSim {
  public readonly collarCount: number;
  public readonly tailACount: number;
  public readonly tailBCount: number;

  private readonly pos: THREE.Vector3[];
  private readonly prev: THREE.Vector3[];
  private readonly restHome: THREE.Vector3[];
  private readonly invMass: number[];
  private readonly links: DistLink[];
  private readonly lambdas: Float64Array;
  private readonly shell?: CollisionShell;
  private readonly clearance: number;
  private readonly scale: number;

  private grabbedIndex = -1;
  private grabTarget = new THREE.Vector3();
  private activeFrames = 0;

  constructor(
    initial: NeckScarfSolution,
    scale: number,
    clearance: number,
    shell?: CollisionShell
  ) {
    this.collarCount = initial.collar.length;
    this.tailACount = initial.tailA.length;
    this.tailBCount = initial.tailB.length;
    this.scale = Math.max(0.5, scale);
    this.clearance = Math.max(0.10, clearance);
    this.shell = shell;

    const total = this.collarCount + this.tailACount + this.tailBCount;
    this.pos = new Array(total);
    this.prev = new Array(total);
    this.restHome = new Array(total);
    this.invMass = new Array(total).fill(1.0);

    let idx = 0;
    for (const v of initial.collar) {
      this.pos[idx] = v.clone();
      this.prev[idx] = v.clone();
      this.restHome[idx] = v.clone();
      this.invMass[idx] = 0.72; // Collar hugs neck with higher wool friction mass
      idx++;
    }
    const tailAStart = idx;
    for (let i = 0; i < initial.tailA.length; i++) {
      const v = initial.tailA[i];
      this.pos[idx] = v.clone();
      this.prev[idx] = v.clone();
      this.restHome[idx] = v.clone();
      this.invMass[idx] = i === 0 ? 0.35 : 1.0; // Knot root coupled tightly to collar
      idx++;
    }
    const tailBStart = idx;
    for (let i = 0; i < initial.tailB.length; i++) {
      const v = initial.tailB[i];
      this.pos[idx] = v.clone();
      this.prev[idx] = v.clone();
      this.restHome[idx] = v.clone();
      this.invMass[idx] = i === 0 ? 0.35 : 1.0;
      idx++;
    }

    const links: DistLink[] = [];
    // Closed collar stretch + 2-hop bending
    for (let i = 0; i < this.collarCount; i++) {
      const n1 = (i + 1) % this.collarCount;
      const n2 = (i + 2) % this.collarCount;
      links.push({ a: i, b: n1, rest: this.restHome[i].distanceTo(this.restHome[n1]), alpha: 2.0e-4 });
      links.push({ a: i, b: n2, rest: this.restHome[i].distanceTo(this.restHome[n2]), alpha: 1.8e-3 });
    }
    // Knot links coupling collar[3] to both tail roots
    const knotCollarIdx = Math.min(3, Math.max(0, this.collarCount - 1));
    if (this.tailACount > 0) {
      links.push({
        a: knotCollarIdx,
        b: tailAStart,
        rest: this.restHome[knotCollarIdx].distanceTo(this.restHome[tailAStart]),
        alpha: 1.0e-4
      });
    }
    if (this.tailBCount > 0) {
      links.push({
        a: knotCollarIdx,
        b: tailBStart,
        rest: this.restHome[knotCollarIdx].distanceTo(this.restHome[tailBStart]),
        alpha: 1.0e-4
      });
    }

    const addChain = (start: number, count: number) => {
      for (let i = 0; i < count - 1; i++) {
        links.push({
          a: start + i,
          b: start + i + 1,
          rest: this.restHome[start + i].distanceTo(this.restHome[start + i + 1]),
          alpha: 4.0e-5
        });
      }
      for (let i = 0; i < count - 2; i++) {
        links.push({
          a: start + i,
          b: start + i + 2,
          rest: this.restHome[start + i].distanceTo(this.restHome[start + i + 2]),
          alpha: 1.2e-2
        });
      }
    };
    addChain(tailAStart, this.tailACount);
    addChain(tailBStart, this.tailBCount);

    this.links = links;
    this.lambdas = new Float64Array(links.length);
  }

  public getNodePositions(): readonly THREE.Vector3[] {
    return this.pos;
  }

  public startGrab(flatIndex: number, x: number, y: number, z: number): void {
    if (flatIndex < 0 || flatIndex >= this.pos.length) return;
    this.grabbedIndex = flatIndex;
    this.grabTarget.set(x, y, z);
    this.activeFrames = 90;
  }

  public moveGrab(x: number, y: number, z: number): void {
    this.grabTarget.set(x, y, z);
    this.activeFrames = 90;
  }

  public endGrab(): void {
    this.grabbedIndex = -1;
    this.activeFrames = 90;
  }

  public isActive(): boolean {
    return this.grabbedIndex >= 0 || this.activeFrames > 0;
  }

  public getGrabbedPosition(): THREE.Vector3 | null {
    if (this.grabbedIndex < 0 || this.grabbedIndex >= this.pos.length) return null;
    return this.pos[this.grabbedIndex];
  }

  public step(substeps = 3): boolean {
    if (!this.isActive()) return false;
    const total = this.pos.length;
    const tailAStart = this.collarCount;
    const tailBStart = this.collarCount + this.tailACount;
    const dt = 1 / 45;
    const dt2 = dt * dt;
    const gStep = -11.5 * dt2;
    const damping = 0.88;
    const pairMin = 0.65 * this.scale;

    let maxMove = 0;
    for (let s = 0; s < substeps; s++) {
      // 1. Symplectic Verlet + gravity + soft collar friction tether
      for (let i = 0; i < total; i++) {
        if (i === this.grabbedIndex) continue;
        const p = this.pos[i];
        const pr = this.prev[i];
        const isCollar = i < this.collarCount;
        const vx = (p.x - pr.x) * damping;
        const vy = (p.y - pr.y) * damping + (isCollar ? gStep * 0.22 : gStep);
        const vz = (p.z - pr.z) * damping;
        pr.copy(p);
        p.x += vx;
        p.y += vy;
        p.z += vz;

        // Gentle wool-on-wool collar seating memory so releasing a pulled scarf lets it settle back neatly
        const homePull = isCollar ? 0.045 : this.grabbedIndex < 0 ? 0.018 : 0.004;
        const home = this.restHome[i];
        p.x += (home.x - p.x) * homePull;
        p.y += (home.y - p.y) * homePull;
        p.z += (home.z - p.z) * homePull;
      }

      // 2. Active cursor grab with elastic pull (capped so user can't rip scarf across the room!)
      if (this.grabbedIndex >= 0) {
        const gp = this.pos[this.grabbedIndex];
        const gpr = this.prev[this.grabbedIndex];
        gpr.copy(gp);
        const home = this.restHome[this.grabbedIndex];
        const dx = this.grabTarget.x - home.x;
        const dy = this.grabTarget.y - home.y;
        const dz = this.grabTarget.z - home.z;
        const maxStretch = 4.2 * this.scale;
        const dLen = Math.hypot(dx, dy, dz);
        const clampedX = dLen > maxStretch ? home.x + (dx / dLen) * maxStretch : this.grabTarget.x;
        const clampedY = dLen > maxStretch ? home.y + (dy / dLen) * maxStretch : this.grabTarget.y;
        const clampedZ = dLen > maxStretch ? home.z + (dz / dLen) * maxStretch : this.grabTarget.z;
        gp.x += (clampedX - gp.x) * 0.65;
        gp.y += (clampedY - gp.y) * 0.65;
        gp.z += (clampedZ - gp.z) * 0.65;
      }

      // 3. XPBD stretch & bending constraints
      this.lambdas.fill(0);
      for (let iter = 0; iter < 5; iter++) {
        for (let cIdx = 0; cIdx < this.links.length; cIdx++) {
          const c = this.links[cIdx];
          const wA = c.a === this.grabbedIndex ? 0 : this.invMass[c.a];
          const wB = c.b === this.grabbedIndex ? 0 : this.invMass[c.b];
          const wSum = wA + wB;
          if (wSum <= 0) continue;
          const pA = this.pos[c.a];
          const pB = this.pos[c.b];
          const dx = pB.x - pA.x;
          const dy = pB.y - pA.y;
          const dz = pB.z - pA.z;
          const dist = Math.hypot(dx, dy, dz);
          if (dist < 1e-7) continue;
          const alphaTilde = c.alpha / dt2;
          const dLambda = -(dist - c.rest + alphaTilde * this.lambdas[cIdx]) / (wSum + alphaTilde);
          this.lambdas[cIdx] += dLambda;
          const corr = dLambda / dist;
          if (wA > 0) {
            pA.x -= wA * corr * dx;
            pA.y -= wA * corr * dy;
            pA.z -= wA * corr * dz;
          }
          if (wB > 0) {
            pB.x += wB * corr * dx;
            pB.y += wB * corr * dy;
            pB.z += wB * corr * dz;
          }
        }
      }

      // 4. Tail-vs-tail self-collision
      for (let i = 1; i < this.tailACount; i++) {
        for (let j = 1; j < this.tailBCount; j++) {
          const pA = this.pos[tailAStart + i];
          const pB = this.pos[tailBStart + j];
          const dx = pA.x - pB.x, dy = pA.y - pB.y, dz = pA.z - pB.z;
          const d = Math.hypot(dx, dy, dz);
          if (d < pairMin && d > 1e-5) {
            const push = (pairMin - d) * 0.45 / d;
            pA.x += dx * push; pA.y += dy * push; pA.z += dz * push;
            pB.x -= dx * push; pB.y -= dy * push; pB.z -= dz * push;
          }
        }
      }

      // 5. Host CollisionShell clearance so scarf NEVER pulls through belly or neck
      if (this.shell) {
        for (let i = 0; i < total; i++) {
          const proj = this.shell.projectOutside(this.pos[i], this.clearance, 0.02);
          if (proj && proj.penetrated) {
            this.pos[i].copy(proj.point);
            this.prev[i].lerp(this.pos[i], 0.25);
          }
        }
      }
    }

    for (let i = 0; i < total; i++) {
      const m = this.pos[i].distanceTo(this.prev[i]);
      if (m > maxMove) maxMove = m;
    }
    if (this.grabbedIndex < 0) {
      this.activeFrames = maxMove < 0.0025 ? Math.max(0, this.activeFrames - 8) : Math.max(0, this.activeFrames - 1);
    }
    return true;
  }

  public toSolution(): NeckScarfSolution {
    const tailAStart = this.collarCount;
    const tailBStart = this.collarCount + this.tailACount;
    return {
      collar: this.pos.slice(0, tailAStart).map((v) => v.clone()),
      tailA: this.pos.slice(tailAStart, tailBStart).map((v) => v.clone()),
      tailB: this.pos.slice(tailBStart).map((v) => v.clone())
    };
  }
}

/**
 * Stateful 60 FPS XPBD live simulation for interactive forked twig arm tugging (`揪线拉扯`).
 * Anchors shoulder root `stem[0]` onto the snowman body while letting the 3-prong branch bend
 * elastically toward the cursor and spring back cleanly on release!
 */
export class LiveTwigArmTugSim {
  public readonly side: -1 | 1;
  private readonly pos: THREE.Vector3[];
  private readonly prev: THREE.Vector3[];
  private readonly restHome: THREE.Vector3[];
  private readonly invMass: number[];
  private readonly links: DistLink[];
  private readonly lambdas: Float64Array;
  private readonly shell?: CollisionShell;
  private readonly clearance: number;

  private grabbedIndex = -1;
  private grabTarget = new THREE.Vector3();
  private activeFrames = 0;

  constructor(initial: TwigArmSolution, clearance: number, shell?: CollisionShell) {
    this.side = initial.side;
    this.clearance = Math.max(0.10, clearance);
    this.shell = shell;

    // 11-node forked twig tree:
    // 0..5 = stem[0..5], 6..8 = upper[1..3] (junction 3), 9..10 = lower[1..2] (junction 4)
    const nodes = [
      ...initial.stem,
      ...initial.upper.slice(1),
      ...initial.lower.slice(1)
    ];
    this.pos = nodes.map((v) => v.clone());
    this.prev = nodes.map((v) => v.clone());
    this.restHome = nodes.map((v) => v.clone());
    this.invMass = [0.0, 0.7, 0.85, 0.95, 1.0, 1.05, 1.05, 1.1, 1.15, 1.05, 1.15];

    const pairs: Array<[number, number, number]> = [
      [0, 1, 2e-5], [1, 2, 2e-5], [2, 3, 2e-5], [3, 4, 2e-5], [4, 5, 2e-5],
      [3, 6, 2e-5], [6, 7, 2e-5], [7, 8, 2e-5],
      [4, 9, 2e-5], [9, 10, 2e-5],
      // 2-hop rod bending chords
      [0, 2, 1.5e-3], [1, 3, 1.5e-3], [2, 4, 1.5e-3], [3, 5, 1.5e-3],
      [2, 6, 1.8e-3], [4, 6, 1.8e-3], [3, 7, 1.8e-3], [6, 8, 1.8e-3],
      [3, 9, 1.8e-3], [5, 9, 1.8e-3], [4, 10, 1.8e-3]
    ];
    this.links = pairs.map(([a, b, alpha]) => ({
      a,
      b,
      rest: this.restHome[a].distanceTo(this.restHome[b]),
      alpha
    }));
    this.lambdas = new Float64Array(this.links.length);
  }

  public getNodePositions(): readonly THREE.Vector3[] {
    return this.pos;
  }

  public startGrab(flatIndex: number, x: number, y: number, z: number): void {
    if (flatIndex <= 0 || flatIndex >= this.pos.length) return;
    this.grabbedIndex = flatIndex;
    this.grabTarget.set(x, y, z);
    this.activeFrames = 80;
  }

  public moveGrab(x: number, y: number, z: number): void {
    this.grabTarget.set(x, y, z);
    this.activeFrames = 80;
  }

  public endGrab(): void {
    this.grabbedIndex = -1;
    this.activeFrames = 80;
  }

  public isActive(): boolean {
    return this.grabbedIndex >= 0 || this.activeFrames > 0;
  }

  public getGrabbedPosition(): THREE.Vector3 | null {
    if (this.grabbedIndex < 0 || this.grabbedIndex >= this.pos.length) return null;
    return this.pos[this.grabbedIndex];
  }

  public step(substeps = 3): boolean {
    if (!this.isActive()) return false;
    const dt = 1 / 45;
    const dt2 = dt * dt;
    const damping = 0.82;

    for (let s = 0; s < substeps; s++) {
      for (let i = 1; i < this.pos.length; i++) {
        if (i === this.grabbedIndex) continue;
        const p = this.pos[i];
        const pr = this.prev[i];
        const vx = (p.x - pr.x) * damping;
        const vy = (p.y - pr.y) * damping;
        const vz = (p.z - pr.z) * damping;
        pr.copy(p);
        p.x += vx; p.y += vy; p.z += vz;
        // Springy crocheted twig elasticity pulls cleanly back toward rest pose on release!
        const restore = this.grabbedIndex < 0 ? 0.14 : 0.04;
        const home = this.restHome[i];
        p.x += (home.x - p.x) * restore;
        p.y += (home.y - p.y) * restore;
        p.z += (home.z - p.z) * restore;
      }

      if (this.grabbedIndex > 0) {
        const gp = this.pos[this.grabbedIndex];
        this.prev[this.grabbedIndex].copy(gp);
        const home = this.restHome[this.grabbedIndex];
        const dx = this.grabTarget.x - home.x;
        const dy = this.grabTarget.y - home.y;
        const dz = this.grabTarget.z - home.z;
        const dLen = Math.hypot(dx, dy, dz);
        const maxPull = 2.4;
        const tx = dLen > maxPull ? home.x + (dx / dLen) * maxPull : this.grabTarget.x;
        const ty = dLen > maxPull ? home.y + (dy / dLen) * maxPull : this.grabTarget.y;
        const tz = dLen > maxPull ? home.z + (dz / dLen) * maxPull : this.grabTarget.z;
        gp.x += (tx - gp.x) * 0.65;
        gp.y += (ty - gp.y) * 0.65;
        gp.z += (tz - gp.z) * 0.65;
      }

      this.lambdas.fill(0);
      for (let iter = 0; iter < 5; iter++) {
        for (let cIdx = 0; cIdx < this.links.length; cIdx++) {
          const c = this.links[cIdx];
          const wA = c.a === this.grabbedIndex ? 0 : this.invMass[c.a];
          const wB = c.b === this.grabbedIndex ? 0 : this.invMass[c.b];
          const wSum = wA + wB;
          if (wSum <= 0) continue;
          const pA = this.pos[c.a];
          const pB = this.pos[c.b];
          const dx = pB.x - pA.x, dy = pB.y - pA.y, dz = pB.z - pA.z;
          const dist = Math.hypot(dx, dy, dz);
          if (dist < 1e-7) continue;
          const alphaTilde = c.alpha / dt2;
          const dLambda = -(dist - c.rest + alphaTilde * this.lambdas[cIdx]) / (wSum + alphaTilde);
          this.lambdas[cIdx] += dLambda;
          const corr = dLambda / dist;
          if (wA > 0) {
            pA.x -= wA * corr * dx; pA.y -= wA * corr * dy; pA.z -= wA * corr * dz;
          }
          if (wB > 0) {
            pB.x += wB * corr * dx; pB.y += wB * corr * dy; pB.z += wB * corr * dz;
          }
        }
      }

      if (this.shell) {
        for (let i = 1; i < this.pos.length; i++) {
          const proj = this.shell.projectOutside(this.pos[i], this.clearance, 0.01);
          if (proj && proj.penetrated) this.pos[i].copy(proj.point);
        }
      }
    }

    let maxErr = 0;
    for (let i = 1; i < this.pos.length; i++) {
      const m = this.pos[i].distanceTo(this.prev[i]) + this.pos[i].distanceTo(this.restHome[i]) * 0.12;
      if (m > maxErr) maxErr = m;
    }
    if (this.grabbedIndex < 0) {
      this.activeFrames = maxErr < 0.004 ? Math.max(0, this.activeFrames - 8) : Math.max(0, this.activeFrames - 1);
    }
    return true;
  }

  public toSolution(): TwigArmSolution {
    return {
      side: this.side,
      stem: [this.pos[0], this.pos[1], this.pos[2], this.pos[3], this.pos[4], this.pos[5]].map((v) => v.clone()),
      upper: [this.pos[3], this.pos[6], this.pos[7], this.pos[8]].map((v) => v.clone()),
      lower: [this.pos[4], this.pos[9], this.pos[10]].map((v) => v.clone())
    };
  }
}
