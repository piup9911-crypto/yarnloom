import type { PartTransform, TopologyGraph } from "../core/types";

interface HoodEdge {
  a: number;
  b: number;
  rest: number;
  latOffset: number;
  kind: "course" | "post" | "shear" | "brace" | "strap";
  isCrown: boolean;
}

export interface HoodCouplingMetrics {
  active: boolean;
  meanClearance: number;
  minClearance: number;
  meanHoodStretch: number;
  headSqueezeImpulse: number;
}

/**
 * Real Open-Bonnet XPBD Cloth Physics + Two-Way Clearance Contact Coupling.
 *
 * Models a non-closed turned aviator hood (`R1..R5` closed back cap + `R6..R12` OPEN turned rows
 * with NO wrap-around edge across the face opening, plus a gentle `9ch` chin strap) interacting
 * two-way with a live stuffed amigurumi head:
 * - Enforces minimum physical yarn thickness clearance `dMin = 0.5 * (t_in + t_out)` (zero clipping!)
 * - Applies Newton's 3rd Law weighted contact impulses: outer hood stretches wider while inner stuffed
 *   head softly compresses inward (proportional to inner stuffing softness vs hood tension!)
 * - Open turned rows drape snugly along the real live curved head silhouette!
 */
export class CoupledOpenHoodCloth {
  public graph: TopologyGraph | null = null;
  public pos = new Float32Array(0);
  public prevPos = new Float32Array(0);
  public firstPartialRound = 0;

  private edges: HoodEdge[] = [];
  private nodeNeighbors: number[][] = [];
  private repelPairs: Int32Array = new Int32Array(0);
  private nearestHeadNode = new Int32Array(0);
  private headNodeIds: number[] = [];
  private headNeighbors: number[][] = [];
  private grabbedNode = -1;
  private grabTarget: [number, number, number] = [0, 0, 0];
  public lastMaxDelta = 0;
  private transform: PartTransform = { offsetX: 0, offsetY: 0, offsetZ: 0, pitchDeg: 0, scale: 1, openDeg: 0 };
  public lastMetrics: HoodCouplingMetrics = {
    active: false,
    meanClearance: 0,
    minClearance: 0,
    meanHoodStretch: 0,
    headSqueezeImpulse: 0
  };

  public clear(): void {
    this.graph = null;
    this.pos = new Float32Array(0);
    this.prevPos = new Float32Array(0);
    this.edges = [];
    this.nodeNeighbors = [];
    this.repelPairs = new Int32Array(0);
    this.nearestHeadNode = new Int32Array(0);
    this.headNodeIds = [];
    this.headNeighbors = [];
    this.grabbedNode = -1;
    this.lastMaxDelta = 0;
    this.lastMetrics.active = false;
  }

  public isActive(): boolean {
    return this.graph !== null && this.pos.length > 0 && this.headNodeIds.length > 0;
  }

  public startGrab(nodeId: number, x: number, y: number, z: number): void {
    if (!this.graph || nodeId < 0 || nodeId >= this.graph.nodes.length) return;
    this.grabbedNode = nodeId;
    this.grabTarget[0] = x;
    this.grabTarget[1] = y;
    this.grabTarget[2] = z;
  }

  public moveGrab(x: number, y: number, z: number): void {
    this.grabTarget[0] = x;
    this.grabTarget[1] = y;
    this.grabTarget[2] = z;
  }

  public endGrab(): void {
    this.grabbedNode = -1;
  }

  public isGrabbing(): boolean {
    return this.grabbedNode >= 0;
  }

  /**
   * Loads an open-front hood topology and seeds it directly onto the live inner head surface
   * at exact yarn clearance `dMin`.
   */
  public load(
    hoodGraph: TopologyGraph,
    bodyGraph: TopologyGraph,
    bodyPos: Float32Array,
    dMin: number,
    transform?: PartTransform
  ): void {
    const n = hoodGraph.nodes.length;
    const totalR = hoodGraph.roundRanges.length;
    if (n === 0 || totalR < 4 || bodyGraph.mode !== "round" || bodyGraph.roundRanges.length < 14) {
      this.clear();
      return;
    }

    this.graph = hoodGraph;
    this.transform = transform
      ? { ...transform }
      : { offsetX: 0, offsetY: 0, offsetZ: 0, pitchDeg: 0, scale: 1, openDeg: 0 };
    this.pos = new Float32Array(n * 3);
    this.prevPos = new Float32Array(n * 3);
    this.nearestHeadNode = new Int32Array(n);
    this.nearestHeadNode.fill(-1);
    this.edges = [];
    this.nodeNeighbors = [];
    this.repelPairs = new Int32Array(0);
    this.grabbedNode = -1;
    this.lastMaxDelta = 0;

    // Locate pinched neck round on body so we only couple against head rounds (R0..neckRound)
    const bodyR = bodyGraph.roundRanges.length;
    let neckIdx = Math.floor(bodyR * 0.42);
    let minCnt = Infinity;
    for (let r = Math.floor(bodyR * 0.25); r <= Math.floor(bodyR * 0.58); r++) {
      if (bodyGraph.roundRanges[r].count < minCnt) {
        minCnt = bodyGraph.roundRanges[r].count;
        neckIdx = r;
      }
    }

    // Collect inner head node indices & their fast ring/meridian neighbor lists for O(1) hill-climbing
    this.headNodeIds = [];
    const headSet = new Set<number>();
    for (let r = 0; r <= neckIdx; r++) {
      const rg = bodyGraph.roundRanges[r];
      for (let k = 0; k < rg.count; k++) {
        const id = rg.start + k;
        this.headNodeIds.push(id);
        headSet.add(id);
      }
    }

    const totalBodyN = bodyGraph.nodes.length;
    this.headNeighbors = Array.from({ length: totalBodyN }, () => []);
    for (let r = 0; r <= neckIdx; r++) {
      const rg = bodyGraph.roundRanges[r];
      for (let k = 0; k < rg.count; k++) {
        const id = rg.start + k;
        const prev = rg.start + ((k - 1 + rg.count) % rg.count);
        const next = rg.start + ((k + 1) % rg.count);
        this.headNeighbors[id].push(prev, next);
        for (const p of bodyGraph.nodes[id].parents) {
          if (headSet.has(p)) {
            this.headNeighbors[id].push(p);
            this.headNeighbors[p].push(id);
          }
        }
      }
    }

    // Detect first open turned partial round on hood (e.g. R6: 24x, 翻转片钩)
    let firstPartial = totalR;
    for (let r = 1; r < totalR; r++) {
      if (hoodGraph.rounds[r]?.isTurnedPartial || hoodGraph.roundRanges[r].count < hoodGraph.roundRanges[r - 1].count) {
        firstPartial = r;
        break;
      }
    }
    this.firstPartialRound = firstPartial;

    // Build REAL open-bonnet XPBD cloth edges:
    // - R0..R(firstPartial-1): closed cap rings (tight crown gauge + diagonal anti-skew shear!)
    // - R(firstPartial)..R(last): OPEN turned rows (NO wrap-around course edge across the open face!)
    const nodes = hoodGraph.nodes;
    const connected: Set<number>[] = Array.from({ length: n }, () => new Set<number>());
    const linkConnected = (u: number, v: number) => {
      connected[u].add(v);
      connected[v].add(u);
    };

    const mappedParentIdx = (r: number, k: number): number => {
      const rg = hoodGraph.roundRanges[r];
      const prevRg = hoodGraph.roundRanges[r - 1];
      // At the closed->open seam (`r === firstPartial`, e.g. R5:28x -> R6:24x 翻转片钩),
      // R6 works 1-to-1 onto R5[0..23] and leaves R5[24..27] unworked at the bottom chin/nape gap!
      if (r === firstPartial && rg.count <= prevRg.count) {
        return prevRg.start + k;
      }
      const mappedK = Math.min(
        prevRg.count - 1,
        Math.max(0, Math.round(((k + 0.5) / rg.count) * prevRg.count - 0.5))
      );
      return prevRg.start + mappedK;
    };

    for (let r = 0; r < totalR; r++) {
      const rg = hoodGraph.roundRanges[r];
      const isPartial = r >= firstPartial;
      const isCrown = r < firstPartial;
      for (let k = 0; k < rg.count; k++) {
        const a = rg.start + k;
        const ndA = nodes[a];
        const hasNext = isPartial ? k + 1 < rg.count : rg.count > 1;
        if (hasNext) {
          const b = isPartial ? a + 1 : rg.start + ((k + 1) % rg.count);
          const ndB = nodes[b];
          this.edges.push({
            a,
            b,
            rest: 0.5 * (ndA.widthFactor + ndB.widthFactor),
            latOffset: 0,
            kind: "course",
            isCrown
          });
          linkConnected(a, b);
        }

        if (r > 0) {
          if (!isPartial && ndA.parents.length > 0) {
            const pCount = ndA.parents.length;
            for (let pIdx = 0; pIdx < pCount; pIdx++) {
              const p = ndA.parents[pIdx];
              let latFactor = 0;
              if (ndA.siblingCount > 1) {
                latFactor = Math.abs(ndA.siblingIndex - (ndA.siblingCount - 1) * 0.5);
              } else if (pCount > 1) {
                latFactor = Math.abs(pIdx - (pCount - 1) * 0.5);
              }
              this.edges.push({
                a,
                b: p,
                rest: ndA.height,
                latOffset: latFactor * ndA.widthFactor,
                kind: "post",
                isCrown
              });
              linkConnected(a, p);
            }
          } else {
            // Smooth meridian connection for open turned bonnet rows (maps k evenly onto previous row)
            const p = mappedParentIdx(r, k);
            this.edges.push({
              a,
              b: p,
              rest: ndA.height,
              latOffset: 0,
              kind: "post",
              isCrown: false
            });
            linkConnected(a, p);
          }
        }
      }
    }

    // Yuksel 2012 anti-skew diagonal shear edges across closed-cap quads (R0..R(firstPartial-1))
    // AND open turned row quads (R(firstPartial)..R(last)) so crown rings stay concentric & untwisted!
    const shearAdded = new Set<number>();
    const addShear = (u: number, v: number, isCrown: boolean) => {
      if (u === v || connected[u].has(v)) return;
      const lo = u < v ? u : v;
      const hi = u < v ? v : u;
      const key = lo * n + hi;
      if (shearAdded.has(key)) return;
      shearAdded.add(key);
      const ndU = nodes[u];
      const ndV = nodes[v];
      this.edges.push({
        a: u,
        b: v,
        rest: Math.max(ndU.height, ndV.height),
        latOffset: 0.5 * (ndU.widthFactor + ndV.widthFactor),
        kind: "shear",
        isCrown
      });
    };

    for (let r = 1; r < totalR; r++) {
      const rg = hoodGraph.roundRanges[r];
      const prevRg = hoodGraph.roundRanges[r - 1];
      const isPartial = r >= firstPartial;
      const isCrown = r < firstPartial;
      const pairCount = isPartial ? rg.count - 1 : rg.count;

      for (let k = 0; k < pairCount; k++) {
        const a = rg.start + k;
        const aNext = isPartial ? a + 1 : rg.start + ((k + 1) % rg.count);

        const pA =
          !isPartial && nodes[a].parents.length > 0
            ? nodes[a].parents[0]
            : mappedParentIdx(r, k);
        const pB =
          !isPartial && nodes[aNext].parents.length > 0
            ? nodes[aNext].parents[0]
            : mappedParentIdx(r, isPartial ? k + 1 : (k + 1) % rg.count);

        if (pA !== pB) {
          addShear(a, pB, isCrown);
          addShear(aNext, pA, isCrown);
        } else if (!isPartial && prevRg.count >= 3) {
          // V-increase fan sharing one parent pA: brace outer siblings against neighboring parents
          const pk = pA - prevRg.start;
          const pPrev = prevRg.start + ((pk - 1 + prevRg.count) % prevRg.count);
          const pNext = prevRg.start + ((pk + 1) % prevRg.count);
          addShear(a, pPrev, isCrown);
          addShear(aNext, pNext, isCrown);
        }
      }
    }

    // Circular hoop bracing on closed crown rings (R1..R5):
    // 2-hop + diametric chords on every closed crown ring keep R1..R5 concentric, round (maxR/minR < 1.25), & unbuckled!
    for (let r = 0; r < firstPartial; r++) {
      const rg = hoodGraph.roundRanges[r];
      const cnt = rg.count;
      if (cnt < 6) continue;
      // Circumference-derived chord ratio for step `s`: sin(s*pi/cnt) / sin(pi/cnt)
      const sin1 = Math.sin(Math.PI / cnt);
      const twoHopRatio = Math.sin((2 * Math.PI) / cnt) / sin1;
      for (let k = 0; k < cnt; k++) {
        const a = rg.start + k;
        const b2 = rg.start + ((k + 2) % cnt);
        this.edges.push({
          a,
          b: b2,
          rest: 0.5 * (nodes[a].widthFactor + nodes[b2].widthFactor) * twoHopRatio,
          latOffset: r === 0 ? 0.30 : 0.20, // store brace stiffness directly in latOffset
          kind: "brace",
          isCrown: true
        });
      }
      // Diametric bracing keeps every closed crown ring circular even under asymmetric open-face tension!
      const half = Math.floor(cnt / 2);
      const diamRatio = Math.sin((half * Math.PI) / cnt) / sin1;
      const diamStiff = r === 0 ? 0.32 : 0.14;
      for (let k = 0; k < half; k++) {
        const a = rg.start + k;
        const bHalf = rg.start + ((k + half) % cnt);
        this.edges.push({
          a,
          b: bHalf,
          rest: 0.5 * (nodes[a].widthFactor + nodes[bHalf].widthFactor) * diamRatio,
          latOffset: diamStiff,
          kind: "brace",
          isCrown: true
        });
      }
    }

    this.nodeNeighbors = connected.map((s) => Array.from(s));

    // Precompute non-adjacent short-range repulsion pairs within same/adjacent rounds (plus 2-round crown guard)
    const repelList: number[] = [];
    for (let r = 0; r < totalR; r++) {
      const rgA = hoodGraph.roundRanges[r];
      // Same-round non-adjacent pairs
      for (let i = 0; i < rgA.count; i++) {
        const a = rgA.start + i;
        for (let j = i + 1; j < rgA.count; j++) {
          const b = rgA.start + j;
          if (!connected[a].has(b)) {
            repelList.push(a, b);
          }
        }
      }
      // Adjacent-round non-connected pairs (plus r+2 on tight closed crown R0..R4)
      const maxJump = r < firstPartial ? Math.min(totalR - 1, r + 2) : Math.min(totalR - 1, r + 1);
      for (let r2 = r + 1; r2 <= maxJump; r2++) {
        const rgB = hoodGraph.roundRanges[r2];
        for (let i = 0; i < rgA.count; i++) {
          const a = rgA.start + i;
          for (let j = 0; j < rgB.count; j++) {
            const b = rgB.start + j;
            if (!connected[a].has(b)) {
              repelList.push(a, b);
            }
          }
        }
      }
    }
    this.repelPairs = Int32Array.from(repelList);

    // Gentle `9ch` chin strap connecting the two lower cheeks of the last open hood round (loose, non-choking!)
    if (firstPartial < totalR) {
      const lastRg = hoodGraph.roundRanges[totalR - 1];
      if (lastRg.count >= 4) {
        this.edges.push({
          a: lastRg.start,
          b: lastRg.start + lastRg.count - 1,
          rest: 5.2,
          latOffset: 0,
          kind: "strap",
          isCrown: false
        });
      }
    }

    this.seedOnHead(bodyGraph, bodyPos, dMin);
  }

  private computeHeadCenter(bodyPos: Float32Array): [number, number, number] {
    let cx = 0, cy = 0, cz = 0;
    const m = this.headNodeIds.length;
    if (m === 0) return [0, 0, 0];
    for (let i = 0; i < m; i++) {
      const o = this.headNodeIds[i] * 3;
      cx += bodyPos[o]; cy += bodyPos[o + 1]; cz += bodyPos[o + 2];
    }
    return [cx / m, cy / m, cz / m];
  }

  private seedOnHead(bodyGraph: TopologyGraph, bodyPos: Float32Array, dMin: number): void {
    const hoodGraph = this.graph!;
    const totalR = hoodGraph.roundRanges.length;
    const [rawHcx, rawHcy, rawHcz] = this.computeHeadCenter(bodyPos);
    const tf = this.transform;
    const hcx = rawHcx + tf.offsetX;
    const hcy = rawHcy + tf.offsetY;
    const hcz = rawHcz + tf.offsetZ;

    // Measure actual live head radius along X/Z and Y
    let headRx = 0, headTopY = -1e9, headBotY = 1e9;
    for (const id of this.headNodeIds) {
      const o = id * 3;
      const r = Math.hypot(bodyPos[o] - rawHcx, bodyPos[o + 2] - rawHcz);
      if (r > headRx) headRx = r;
      if (bodyPos[o + 1] > headTopY) headTopY = bodyPos[o + 1];
      if (bodyPos[o + 1] < headBotY) headBotY = bodyPos[o + 1];
    }
    const sc = Math.max(0.7, Math.min(1.4, tf.scale || 1));
    const Rx = (headRx + dMin) * sc;
    const Ry = (Math.max(headRx * 0.78, (headTopY - headBotY) * 0.50) + dMin) * sc;
    const Rz = (headRx + dMin) * sc;

    // Natural aviator hood wraps snugly from back crown over the top forehead & both cheeks (`rimPhi ~ 2.18 = 125°`),
    // framing a neat circular white face window (~0.82R radius) so eyes, carrot nose, blush & smile stay 100% uncovered!
    // User pitchDeg tilts hood backward (-) or forward (+).
    const baseTiltRad = 0.08 + (tf.pitchDeg * Math.PI) / 180;
    const axBx = 0;
    const axBy = Math.sin(baseTiltRad);
    const axBz = -Math.cos(baseTiltRad);
    const axRx = 1, axRy = 0, axRz = 0;
    // axisUp = cross(axisRight, axisBack) = (0, -axBz, axBy)
    const axUx = 0, axUy = -axBz, axUz = axBy;

    const maxTurn = Math.max(1, totalR - this.firstPartialRound);
    // Default rimPhi = 2.18 (~125° from back crown -> hugs forehead & cheeks past the 90° equator so it locks in place
    // instead of snapping backward like a swim cap, while leaving a wide 0.82R round white face window!).
    // User `openDeg` opens face wider (+deg -> smaller rimPhi) or wraps tighter forward (-deg -> larger rimPhi).
    const openRad = ((tf.openDeg ?? 0) * Math.PI) / 180;
    const rimPhi = Math.max(1.62, Math.min(2.42, 2.18 - openRad));

    // Align closed crown rings (R1..R5) to the EXACT same azimuth origin as the first open turned row (R6),
    // so R5[0..23] map 1-to-1 to R6[0..23] and leave R5[24..27] cleanly unworked at the bottom (-90°) chin/nape gap!
    const capR = Math.max(1.5, 0.5 * (Rx + Ry));
    const prevClosedCount =
      this.firstPartialRound > 0
        ? hoodGraph.roundRanges[this.firstPartialRound - 1].count
        : hoodGraph.roundRanges[0].count;
    const firstOpenCount =
      this.firstPartialRound < totalR
        ? hoodGraph.roundRanges[this.firstPartialRound].count
        : prevClosedCount;
    const workedArc =
      this.firstPartialRound < totalR && firstOpenCount < prevClosedCount
        ? Math.PI * 2 * (firstOpenCount / Math.max(1, prevClosedCount))
        : Math.PI * 1.48;
    const closedStartAngle = Math.PI * 0.5 - workedArc * 0.5;
    const endArcSpan = Math.min(workedArc, Math.PI * 1.38);

    // Seed closed crown `phi` from realistic natural ring circumference (`r_target / capR`) so R1..R5 start round & unbuckled!
    const crownPhis = new Array<number>(this.firstPartialRound);
    let prevPhi = 0;
    for (let r = 0; r < this.firstPartialRound; r++) {
      const cnt = hoodGraph.roundRanges[r].count;
      const naturalR = (cnt * 0.86 * 0.96 * sc) / (Math.PI * 2);
      const natPhi = Math.asin(Math.max(0.16, Math.min(0.92, naturalR / capR)));
      const minStepPhi = r === 0 ? natPhi : prevPhi + 0.16;
      const maxCrownPhi = 1.24 - (this.firstPartialRound - 1 - r) * 0.12;
      const phi = Math.min(maxCrownPhi, Math.max(natPhi, minStepPhi));
      crownPhis[r] = phi;
      prevPhi = phi;
    }
    const openStartPhi = Math.max(1.18, (crownPhis[this.firstPartialRound - 1] ?? 1.0) + 0.16);

    for (let r = 0; r < totalR; r++) {
      const rg = hoodGraph.roundRanges[r];
      const isPartial = r >= this.firstPartialRound;
      const turnT = isPartial
        ? maxTurn > 1
          ? (r - this.firstPartialRound) / (maxTurn - 1)
          : 1
        : 0;
      const phi = !isPartial
        ? crownPhis[r]
        : openStartPhi + turnT * (rimPhi - openStartPhi);
      const arcSpan = isPartial ? workedArc + turnT * (endArcSpan - workedArc) : Math.PI * 2;
      const startAngle = isPartial ? Math.PI * 0.5 - arcSpan * 0.5 : closedStartAngle;
      const sinP = Math.sin(phi), cosP = Math.cos(phi);

      for (let k = 0; k < rg.count; k++) {
        const id = rg.start + k;
        const theta = isPartial
          ? rg.count > 1
            ? startAngle + (k / (rg.count - 1)) * arcSpan
            : Math.PI * 0.5
          : startAngle + (k / rg.count) * Math.PI * 2;
        const ct = Math.cos(theta), st = Math.sin(theta);

        const dx = axBx * cosP + axRx * sinP * ct + axUx * sinP * st;
        const dy = axBy * cosP + axRy * sinP * ct + axUy * sinP * st;
        const dz = axBz * cosP + axRz * sinP * ct + axUz * sinP * st;

        const x = hcx + dx * Rx;
        const y = hcy + dy * Ry;
        const z = hcz + dz * Rz;
        const o = id * 3;
        this.pos[o] = x; this.pos[o + 1] = y; this.pos[o + 2] = z;
        this.prevPos[o] = x; this.prevPos[o + 1] = y; this.prevPos[o + 2] = z;
      }
    }

    // Initialize nearest head node indices in one clean scan
    const n = hoodGraph.nodes.length;
    for (let i = 0; i < n; i++) {
      const o = i * 3;
      const hx = this.pos[o], hy = this.pos[o + 1], hz = this.pos[o + 2];
      let bestId = this.headNodeIds[0];
      let bestD2 = Infinity;
      for (let j = 0; j < this.headNodeIds.length; j++) {
        const bid = this.headNodeIds[j];
        const bo = bid * 3;
        const d2 = (hx - bodyPos[bo]) ** 2 + (hy - bodyPos[bo + 1]) ** 2 + (hz - bodyPos[bo + 2]) ** 2;
        if (d2 < bestD2) {
          bestD2 = d2;
          bestId = bid;
        }
      }
      this.nearestHeadNode[i] = bestId;
    }

    // Quick initial relaxation so hood settles snugly onto the real live head contour immediately
    for (let it = 0; it < 20; it++) {
      this.stepCoupled(bodyGraph, bodyPos, 0.86, 0.96, dMin, 0.80, 1.8, true);
    }
  }

  public shiftAll(dx: number, dy: number, dz: number): void {
    if (!this.isActive()) return;
    for (let i = 0; i < this.pos.length; i += 3) {
      this.pos[i] += dx;
      this.pos[i + 1] += dy;
      this.pos[i + 2] += dz;
      this.prevPos[i] += dx;
      this.prevPos[i + 1] += dy;
      this.prevPos[i + 2] += dz;
    }
  }

  /** Smoothly damps residual sub-millimeter contact tremor during final static settle */
  public dampMicroTremor(blend = 0.45): void {
    if (!this.isActive()) return;
    for (let i = 0; i < this.pos.length; i++) {
      this.prevPos[i] += (this.pos[i] - this.prevPos[i]) * blend;
    }
  }

  /**
   * Executes one coupled XPBD cloth + two-way `dMin` clearance contact substep between
   * the open-front aviator hood (`this.pos`) and the live stuffed snowman head (`bodyPos`).
   */
  public stepCoupled(
    bodyGraph: TopologyGraph,
    bodyPos: Float32Array,
    scWidthScale: number,
    heightScale: number,
    dMin: number,
    stuffing: number,
    courseAlpha0: number,
    fastInit: boolean
  ): void {
    if (!this.graph || !this.isActive()) return;
    const n = this.graph.nodes.length;
    const pos = this.pos;
    const prev = this.prevPos;
    const damp = fastInit ? 0.70 : 0.78;

    // 1. Verlet integration on outer open-front hood
    for (let i = 0; i < n; i++) {
      const o = i * 3;
      const vx = (pos[o] - prev[o]) * damp;
      const vy = (pos[o + 1] - prev[o + 1]) * damp;
      const vz = (pos[o + 2] - prev[o + 2]) * damp;
      prev[o] = pos[o]; prev[o + 1] = pos[o + 1]; prev[o + 2] = pos[o + 2];
      pos[o] += vx; pos[o + 1] += vy; pos[o + 2] += vz;
    }

    // 1b. Live interactive hood tug (`揪线拉扯`): pinch grabbed stitch & lift immediate yarn fold!
    const hasGrab = !fastInit && this.grabbedNode >= 0 && this.grabbedNode < n;
    if (hasGrab) {
      const go = this.grabbedNode * 3;
      const gdx = this.grabTarget[0] - pos[go];
      const gdy = this.grabTarget[1] - pos[go + 1];
      const gdz = this.grabTarget[2] - pos[go + 2];
      pos[go] += gdx * 0.72;
      pos[go + 1] += gdy * 0.72;
      pos[go + 2] += gdz * 0.72;
      const nbrs = this.nodeNeighbors[this.grabbedNode];
      if (nbrs) {
        for (let j = 0; j < nbrs.length; j++) {
          const no = nbrs[j] * 3;
          pos[no] += gdx * 0.22;
          pos[no + 1] += gdy * 0.22;
          pos[no + 2] += gdz * 0.22;
        }
      }
    }

    const sc = Math.max(0.7, Math.min(1.4, this.transform.scale || 1));
    const openFactor = Math.max(0.72, Math.min(1.22, 1 - (this.transform.openDeg ?? 0) * 0.010));
    // Closed crown rings (R1..R5) use taut `0.96 * sc` course gauge + balanced `0.92` crown post gauge
    // to eliminate excess-circumference buckling, relaxing gently to `1.08 * sc` / `1.02` on open rows (R6..R12)!
    const openPostGauge = 1.02 * sc * openFactor;
    const crownPostGauge = 0.92 * sc * openFactor;
    const crownCourseGauge = 0.96 * sc;
    const openCourseGauge = 1.08 * sc;

    // 2. Real XPBD Yarn Springs on Open Hood (closed R1..R5 back cap + OPEN R6..R12 turned rows + shear + hoop brace!)
    const fungBeta = 14.0;
    for (let pass = 0; pass < 2; pass++) {
      for (let eIdx = 0; eIdx < this.edges.length; eIdx++) {
        const e = this.edges[eIdx];
        const oa = e.a * 3, ob = e.b * 3;
        const dx = pos[ob] - pos[oa];
        const dy = pos[ob + 1] - pos[oa + 1];
        const dz = pos[ob + 2] - pos[oa + 2];
        const dist = Math.hypot(dx, dy, dz) + 1e-6;
        const courseGauge = e.isCrown ? crownCourseGauge : openCourseGauge;
        const postGauge = e.isCrown ? crownPostGauge : openPostGauge;

        let rest: number;
        let k: number;
        if (e.kind === "course") {
          rest = e.rest * scWidthScale * courseGauge;
          const eps = (dist - rest) / rest;
          if (eps > 0) {
            const alphaEff = courseAlpha0 / (1 + fungBeta * eps * eps);
            k = 1 / (2 + alphaEff);
          } else {
            k = 0.44;
          }
        } else if (e.kind === "post") {
          rest = e.latOffset > 0
            ? Math.hypot(e.rest * heightScale * postGauge, e.latOffset * scWidthScale * courseGauge)
            : e.rest * heightScale * postGauge;
          k = 0.44;
        } else if (e.kind === "shear") {
          rest = Math.hypot(
            e.rest * heightScale * postGauge,
            e.latOffset * scWidthScale * courseGauge
          );
          k = 0.16;
        } else if (e.kind === "brace") {
          rest = e.rest * scWidthScale * crownCourseGauge;
          k = e.latOffset; // circular hoop bracing stiffness (0.28..0.30 on R1, 0.14 on R2..R5)
        } else {
          // Loose 9ch chin strap: only pulls gently if chin opening spreads too wide!
          rest = e.rest * heightScale * openCourseGauge;
          if (dist <= rest) continue;
          k = 0.05;
        }

        const corr = ((dist - rest) / dist) * k;
        pos[oa] += dx * corr; pos[oa + 1] += dy * corr; pos[oa + 2] += dz * corr;
        pos[ob] -= dx * corr; pos[ob + 1] -= dy * corr; pos[ob + 2] -= dz * corr;
      }
    }

    // 2a. Tangent-plane short-range repulsion between non-adjacent hood stitches so crown & rows NEVER fold/overlap!
    const [rawHcx, rawHcy, rawHcz] = this.computeHeadCenter(bodyPos);
    const minRepel = 0.72 * scWidthScale * sc;
    const minRepelSq = minRepel * minRepel;
    const rp = this.repelPairs;
    for (let idx = 0; idx < rp.length; idx += 2) {
      const oa = rp[idx] * 3;
      const ob = rp[idx + 1] * 3;
      const dx = pos[ob] - pos[oa];
      const dy = pos[ob + 1] - pos[oa + 1];
      const dz = pos[ob + 2] - pos[oa + 2];
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 >= minRepelSq || d2 < 1e-10) continue;

      const d = Math.sqrt(d2);
      // Local outward normal from head center through pair midpoint -> keep separation purely tangential!
      let nx = 0.5 * (pos[oa] + pos[ob]) - rawHcx;
      let ny = 0.5 * (pos[oa + 1] + pos[ob + 1]) - rawHcy;
      let nz = 0.5 * (pos[oa + 2] + pos[ob + 2]) - rawHcz;
      const nLen = Math.hypot(nx, ny, nz);
      if (nLen > 1e-5) {
        nx /= nLen; ny /= nLen; nz /= nLen;
      } else {
        nx = 0; ny = 0; nz = -1;
      }
      const dotN = dx * nx + dy * ny + dz * nz;
      let tx = dx - dotN * nx;
      let ty = dy - dotN * ny;
      let tz = dz - dotN * nz;
      const tLen = Math.hypot(tx, ty, tz);
      if (tLen < 1e-5) continue;
      const push = ((minRepel - d) * 0.36) / tLen;
      tx *= push; ty *= push; tz *= push;
      pos[oa] -= tx; pos[oa + 1] -= ty; pos[oa + 2] -= tz;
      pos[ob] += tx; pos[ob + 1] += ty; pos[ob + 2] += tz;
    }

    // 2b. Gentle wool-on-wool seating friction on the back crown (R1..R2 together) + concentric R1-in-R2 centering
    // so the user's chosen hood tilt stays put WITHOUT dragging R1 off-center inside R2!
    const tf = this.transform;
    const baseTiltRad = 0.08 + (tf.pitchDeg * Math.PI) / 180;
    const axBx = 0, axBy = Math.sin(baseTiltRad), axBz = -Math.cos(baseTiltRad);
    let headMaxR = 3.5;
    for (let j = 0; j < this.headNodeIds.length; j++) {
      const bo = this.headNodeIds[j] * 3;
      const r = Math.hypot(bodyPos[bo] - rawHcx, bodyPos[bo + 2] - rawHcz);
      if (r > headMaxR) headMaxR = r;
    }
    const targetCrownX = rawHcx + tf.offsetX + axBx * (headMaxR + dMin) * sc;
    const targetCrownY = rawHcy + tf.offsetY + axBy * (headMaxR + dMin) * sc;
    const targetCrownZ = rawHcz + tf.offsetZ + axBz * (headMaxR + dMin) * sc;
    const hoodGraph = this.graph;
    const r0Rg = hoodGraph.roundRanges[0];
    const r1Rg = hoodGraph.roundRanges[1];
    if (!hasGrab && r0Rg && r0Rg.count > 0) {
      let c0x = 0, c0y = 0, c0z = 0;
      for (let k = 0; k < r0Rg.count; k++) {
        const o = (r0Rg.start + k) * 3;
        c0x += pos[o]; c0y += pos[o + 1]; c0z += pos[o + 2];
      }
      c0x /= r0Rg.count; c0y /= r0Rg.count; c0z /= r0Rg.count;

      // Concentric centering: keep R1 centered inside R2 along tangent plane so R2..R5 stay dead round around R1!
      if (r1Rg && r1Rg.count > 0) {
        let c1x = 0, c1y = 0, c1z = 0;
        for (let k = 0; k < r1Rg.count; k++) {
          const o = (r1Rg.start + k) * 3;
          c1x += pos[o]; c1y += pos[o + 1]; c1z += pos[o + 2];
        }
        c1x /= r1Rg.count; c1y /= r1Rg.count; c1z /= r1Rg.count;
        let dx01 = c1x - c0x, dy01 = c1y - c0y, dz01 = c1z - c0z;
        // Project onto tangent plane perpendicular to crown outward normal so R1 never sinks into head
        let cnx = c0x - rawHcx, cny = c0y - rawHcy, cnz = c0z - rawHcz;
        const cnLen = Math.hypot(cnx, cny, cnz) || 1;
        cnx /= cnLen; cny /= cnLen; cnz /= cnLen;
        const dot01 = dx01 * cnx + dy01 * cny + dz01 * cnz;
        dx01 -= dot01 * cnx; dy01 -= dot01 * cny; dz01 -= dot01 * cnz;
        const centerK = 0.22;
        for (let k = 0; k < r0Rg.count; k++) {
          const o = (r0Rg.start + k) * 3;
          pos[o] += dx01 * centerK;
          pos[o + 1] += dy01 * centerK;
          pos[o + 2] += dz01 * centerK;
        }
        c0x += dx01 * centerK; c0y += dy01 * centerK; c0z += dz01 * centerK;
      }

      // Apply gentle wool-seating anchor across R1..R3 together so tilt stays put without acting like a rigid helmet!
      const pullK = fastInit ? 0.10 : 0.02;
      const dxC = (targetCrownX - c0x) * pullK;
      const dyC = (targetCrownY - c0y) * pullK;
      const dzC = (targetCrownZ - c0z) * pullK;
      const anchorRounds = Math.min(this.firstPartialRound, 3);
      for (let rIdx = 0; rIdx < anchorRounds; rIdx++) {
        const anchorRg = hoodGraph.roundRanges[rIdx];
        const w = rIdx === 0 ? 1.0 : rIdx === 1 ? 0.72 : 0.42;
        for (let k = 0; k < anchorRg.count; k++) {
          const o = (anchorRg.start + k) * 3;
          pos[o] += dxC * w;
          pos[o + 1] += dyC * w;
          pos[o + 2] += dzC * w;
        }
      }
    }

    // 3. Two-Way Clearance Contact Coupling (`dMin` yarn thickness + Newton's 3rd Law squeeze/stretch!)
    const [hcx, hcy, hcz] = this.computeHeadCenter(bodyPos);

    // Inner head compliance scales inversely with stuffing firmness:
    // soft-stuffed head compresses more under hood; hard-stuffed head resists and stretches hood wider!
    const wIn = fastInit ? 0.0 : 0.44 / (0.35 + Math.max(0.05, stuffing));
    const wOut = 1.0;
    const shareIn = wIn / (wIn + wOut);
    const shareOut = wOut / (wIn + wOut);

    let sumClear = 0;
    let minClear = Infinity;
    let sumSqueeze = 0;
    const headN = bodyGraph.nodes.length;
    const grabX = hasGrab ? pos[this.grabbedNode * 3] : 0;
    const grabY = hasGrab ? pos[this.grabbedNode * 3 + 1] : 0;
    const grabZ = hasGrab ? pos[this.grabbedNode * 3 + 2] : 0;

    for (let i = 0; i < n; i++) {
      const o = i * 3;
      const hx = pos[o], hy = pos[o + 1], hz = pos[o + 2];

      // O(1) amortized hill-climbing to nearest inner head stitch
      let bestId = this.nearestHeadNode[i];
      if (bestId < 0 || bestId >= headN) bestId = this.headNodeIds[0];
      let bestD2 =
        (hx - bodyPos[bestId * 3]) ** 2 +
        (hy - bodyPos[bestId * 3 + 1]) ** 2 +
        (hz - bodyPos[bestId * 3 + 2]) ** 2;

      for (let hop = 0; hop < 3; hop++) {
        let improved = false;
        const nbrs = this.headNeighbors[bestId];
        for (let j = 0; j < nbrs.length; j++) {
          const nid = nbrs[j];
          const no = nid * 3;
          const d2 = (hx - bodyPos[no]) ** 2 + (hy - bodyPos[no + 1]) ** 2 + (hz - bodyPos[no + 2]) ** 2;
          if (d2 < bestD2) {
            bestD2 = d2;
            bestId = nid;
            improved = true;
          }
        }
        if (!improved) break;
      }
      this.nearestHeadNode[i] = bestId;

      // Smooth local inner surface point (blends nearest head stitch + its two ring neighbors)
      const nbrs = this.headNeighbors[bestId];
      let inX = bodyPos[bestId * 3] * 2;
      let inY = bodyPos[bestId * 3 + 1] * 2;
      let inZ = bodyPos[bestId * 3 + 2] * 2;
      let wSum = 2;
      const nCount = Math.min(2, nbrs.length);
      for (let j = 0; j < nCount; j++) {
        const no = nbrs[j] * 3;
        inX += bodyPos[no];
        inY += bodyPos[no + 1];
        inZ += bodyPos[no + 2];
        wSum += 1;
      }
      inX /= wSum; inY /= wSum; inZ /= wSum;

      // Local outward normal from head center through local surface
      let nx = inX - hcx, ny = inY - hcy, nz = inZ - hcz;
      const nLen = Math.hypot(nx, ny, nz) + 1e-6;
      nx /= nLen; ny /= nLen; nz /= nLen;

      // Signed radial clearance above inner head surface
      const actualDist = (hx - inX) * nx + (hy - inY) * ny + (hz - inZ) * nz;
      const gap = actualDist - dMin;

      if (gap < 0) {
        // PENETRATION: Newton's 3rd Law equal-and-opposite projection!
        // Inner stuffed head compresses softly inward; outer hood clears at least `dMin` (Red-Core separation law)!
        const pen = -gap;
        let inPush = 0;
        if (shareIn > 0.001) {
          inPush = Math.min(0.14, pen * shareIn * 0.42);
          sumSqueeze += inPush;
          // Distribute head compression smoothly across bestId (50%) and its 2 ring neighbors (25% each)
          const bo = bestId * 3;
          bodyPos[bo] -= nx * inPush * 0.5;
          bodyPos[bo + 1] -= ny * inPush * 0.5;
          bodyPos[bo + 2] -= nz * inPush * 0.5;
          for (let j = 0; j < nCount; j++) {
            const no = nbrs[j] * 3;
            bodyPos[no] -= nx * inPush * 0.25;
            bodyPos[no + 1] -= ny * inPush * 0.25;
            bodyPos[no + 2] -= nz * inPush * 0.25;
          }
        }
        // Blended local inner surface moves inward by ~0.375 * inPush; push hood outward so post-step clearance >= dMin!
        const innerShift = inPush * 0.375;
        const outPush = Math.max(pen * shareOut * 0.90, pen - innerShift);
        pos[o] += nx * outPush;
        pos[o + 1] += ny * outPush;
        pos[o + 2] += nz * outPush;

        const postClear = actualDist + outPush + innerShift;
        sumClear += postClear;
        if (postClear < minClear) minClear = postClear;
      } else {
        // OPEN-HOOD CONFORMING DRAPE (v2): zero floating air-gap deadzone — soft knitted hood
        // hugs smoothly down onto the curved stuffed head contour instead of hovering like a helmet!
        // While interactively tugging the hood, relax inward hug within radius 2.8 around the pinch
        // so the brim/crown lifts cleanly off the head and snaps back snugly upon release!
        if (gap > 0.015) {
          let hugScale = 1.0;
          if (hasGrab) {
            const dGrab = Math.hypot(hx - grabX, hy - grabY, hz - grabZ);
            if (dGrab < 2.8) {
              hugScale = Math.max(0, (dGrab - 2.2) / 1.4);
            }
          }
          if (hugScale > 1e-4) {
            const hug = (gap - 0.01) * (fastInit ? 0.42 : 0.26) * hugScale;
            pos[o] -= nx * hug;
            pos[o + 1] -= ny * hug;
            pos[o + 2] -= nz * hug;
          }
        }
        sumClear += actualDist;
        if (actualDist < minClear) minClear = actualDist;
      }
    }

    let hoodMaxD = 0;
    for (let i = 0; i < n; i++) {
      const o = i * 3;
      const d =
        Math.abs(pos[o] - prev[o]) +
        Math.abs(pos[o + 1] - prev[o + 1]) +
        Math.abs(pos[o + 2] - prev[o + 2]);
      if (d > hoodMaxD) hoodMaxD = d;
    }
    this.lastMaxDelta = hoodMaxD;

    // Measure live hood stretch for diagnostics/tests
    let sumEps = 0, cEdges = 0;
    for (let eIdx = 0; eIdx < this.edges.length; eIdx++) {
      const e = this.edges[eIdx];
      if (e.kind !== "course") continue;
      const oa = e.a * 3, ob = e.b * 3;
      const d = Math.hypot(pos[ob] - pos[oa], pos[ob + 1] - pos[oa + 1], pos[ob + 2] - pos[oa + 2]);
      const rest = e.rest * scWidthScale;
      sumEps += (d - rest) / rest;
      cEdges++;
    }

    this.lastMetrics = {
      active: true,
      meanClearance: n > 0 ? sumClear / n : 0,
      minClearance: Number.isFinite(minClear) ? minClear : 0,
      meanHoodStretch: cEdges > 0 ? sumEps / cEdges : 0,
      headSqueezeImpulse: n > 0 ? sumSqueeze / n : 0
    };
  }
}
