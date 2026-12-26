import type {
  PartTransform,
  PhysicsParams,
  ShapeDiagnosis,
  SolverTelemetry,
  StitchNode,
  TopologyGraph,
  YarnStyle
} from "../core/types";
import { buildLinkDerivedQuads, extractDefaultJoinLinks } from "../core/join-links";
import { computeLayerThicknessProfile } from "../render/knit-surface-mesh";
import { resolveYarnCapsuleCollisions, type YarnCapsule } from "./capsule-collision";
import { computeSoftLayerContact } from "./cloth-world";
import { CoupledOpenHoodCloth } from "./hood-coupling";

interface DistanceConstraint {
  a: number;
  b: number;
  rest: number;
  restH: number;
  latOffset: number;
  kind: "course" | "post" | "shear";
  compliance: number;
  styleWidthScale: boolean;
  isClosingRing?: boolean;
}

interface BendConstraint {
  a: number;
  b: number;
  rest: number;
  latOffset: number;
  isCourse: boolean;
  styleWidthScale: boolean;
  /** Two-way rest-curvature lock preserving non-circular star/oval corners & straight wall crispness */
  twoWay?: boolean;
}

interface BloHingeConstraint {
  child: number;
  parent: number;
  grandParent: number;
  sign: 1 | -1;
}

interface SurfaceQuad {
  a: number;
  b: number;
  c: number;
  d: number;
}

export function getStyleMechanics(style: YarnStyle): {
  widthRatio: number;
  stiffnessMult: number;
  yarnDiameterScale: number;
  courseCompliance: number;
  poissonRatio: number;
} {
  if (style === "yu") {
    return {
      widthRatio: 0.90,
      stiffnessMult: 1.35,
      yarnDiameterScale: 0.96,
      courseCompliance: 2.2,
      poissonRatio: 0.42
    };
  }
  return {
    widthRatio: 1.05,
    stiffnessMult: 0.78,
    yarnDiameterScale: 1.02,
    courseCompliance: 3.8,
    poissonRatio: 0.34
  };
}

const DEFAULT_PARAMS: PhysicsParams = {
  yarnStyle: "yu",
  tension: 1.0,
  yarnPlumpness: 1.06,
  stuffing: 0,
  drawstring: 0,
  bendingStiffness: 0.56,
  strandCoupling: 0.60,
  bloTorque: 0.72,
  yarnElasticity: 0.50
};

/**
 * Inter-Yarn Coupled XPBD + 1D Capsule Crochet Physics Solver.
 *
 * Supports:
 * 1. Exact SC YU (0.90) vs YO (1.05) flat/cup/ruffle emergence & independent DC (12F flat disc) gauge;
 * 2. Real 3D Waffle Post-Stitch Relief (FPDC outward ribs vs BPDC recessed pockets);
 * 3. Live Drawstring Cinching with 1D capsule-enforced 3D pleated gathers;
 * 4. BLO/FLO crease torque, continuous-strand tension coupling & strictly zero-drift equilibrium.
 */
export class YarnPhysicsSolver {
  public graph: TopologyGraph | null = null;
  public params: PhysicsParams = { ...DEFAULT_PARAMS };

  public pos = new Float32Array(0);
  public prevPos = new Float32Array(0);
  public strain = new Float32Array(0);
  public gapRisk = new Float32Array(0);
  public activeRoundLimit = 0;
  public hoodCloth = new CoupledOpenHoodCloth();

  private edges: DistanceConstraint[] = [];
  private capsules: YarnCapsule[] = [];
  private courseEdgesByNode: number[][] = [];
  private bendConstraints: BendConstraint[] = [];
  private smoothNeighbors: number[][] = [];
  private bloHinges: BloHingeConstraint[] = [];
  private surfaceQuads: SurfaceQuad[] = [];
  private seamLockPairs: Array<[number, number]> = [];
  private baseHeight = 1.0;

  private grabbedNode = -1;
  private grabbedPart: "body" | "hood" = "body";
  private grabTarget = [0, 0, 0];
  private targetVolume = 0;
  private naturalWallRadius = 5.0;
  private growDir: 1 | -1 = 1; // -1 for top-down dolls (head at R1, wide belly below), +1 for bottom-up bowls/discs
  private nodeCourseStrain: Float32Array = new Float32Array(0); // Smoothed live tensile course strain ε_w for real Poisson coupling
  private closedBottomRound = -1; // Final round cinched tight via Ultimate Finish (e.g. R26: 6a)
  public lastMaxDelta = 1;
  public lastMeanDelta = 1;

  public lastTelemetry: SolverTelemetry = {
    activeNodes: 0,
    peakStrain: 0,
    meanStrain: 0,
    gapRiskCount: 0,
    capsuleContacts: 0,
    iterationMs: 0,
    converged: true,
    shape: { verdict: "flat", cupDepth: 0, rimWaveAmp: 0, outerDiameter: 0 }
  };

  public loadTopology(graph: TopologyGraph, params?: Partial<PhysicsParams>): void {
    this.graph = graph;
    if (params) this.params = { ...this.params, ...params };

    const n = graph.nodes.length;
    this.pos = new Float32Array(n * 3);
    this.prevPos = new Float32Array(n * 3);
    this.strain = new Float32Array(n);
    this.gapRisk = new Float32Array(n);
    this.nodeCourseStrain = new Float32Array(n);

    this.edges = [];
    this.capsules = [];
    this.courseEdgesByNode = Array.from({ length: n }, () => []);
    this.bendConstraints = [];
    this.smoothNeighbors = Array.from({ length: n }, () => []);
    this.bloHinges = [];
    this.surfaceQuads = [];
    this.seamLockPairs = [];
    this.grabbedNode = -1;
    this.grabbedPart = "body";
    this.hoodCloth.clear();

    if (n === 0) {
      this.activeRoundLimit = 0;
      return;
    }

    if (graph.mode === "flat") {
      this.seedFlatTopology(graph);
    } else {
      this.seedRoundTopology(graph);
    }

    this.buildConstraints(graph);

    // Only engage gentle progressive pre-stuffing on dolls with an abrupt closing decrease
    // (e.g. `18A` shrinking 36 -> 18 in 1 round) so gentle dolls like Snowman stay bit-for-bit unchanged!
    const preCloseCnt =
      this.closedBottomRound >= 2 ? graph.roundRanges[this.closedBottomRound - 2]?.count ?? 0 : 0;
    const prePreCloseCnt =
      this.closedBottomRound >= 3
        ? graph.roundRanges[this.closedBottomRound - 3]?.count ?? preCloseCnt
        : preCloseCnt;
    const hasAbruptClosingDrop = prePreCloseCnt > 0 && preCloseCnt < prePreCloseCnt * 0.62;

    for (let r = 0; r < graph.roundRanges.length; r++) {
      if (r > 0 && graph.mode === "round") {
        this.reanchorRoundToLiveParents(graph, r);
      }
      this.activeRoundLimit = r + 1;
      const isClosingWithStuffing =
        hasAbruptClosingDrop &&
        this.closedBottomRound >= 0 &&
        this.params.stuffing > 0.1 &&
        r >= Math.max(4, this.closedBottomRound - 3);
      if (isClosingWithStuffing) {
        this.targetVolume = Math.max(this.targetVolume, this.computeSignedVolume());
      }
      for (let it = 0; it < 14; it++) {
        this.stepInternal(1, true, isClosingWithStuffing);
      }
    }

    this.activeRoundLimit = graph.roundRanges.length;
    this.targetVolume = Math.max(0, this.computeSignedVolume());
    for (let it = 0; it < 64; it++) {
      this.stepInternal(1, true, true);
    }
    this.recenter();
    this.computeDiagnostics(0, 0);
  }

  public updateParams(next: Partial<PhysicsParams>): void {
    const prevStyle = this.params.yarnStyle;
    this.params = { ...this.params, ...next };
    if (next.yarnStyle && next.yarnStyle !== prevStyle && this.graph) {
      for (let i = 0; i < this.graph.nodes.length; i++) {
        const nd = this.graph.nodes[i];
        if (nd.independentWidth) continue;
        const o = i * 3;
        const theta = nd.indexInRound * 0.7 + nd.round * 0.4;
        const rFrac = nd.round / Math.max(1, this.graph.roundRanges.length);
        this.pos[o + 1] += 0.04 * rFrac * (Math.sin(theta * 3) + 0.5);
      }
    }
  }

  public getHoodClearance(): number {
    // v2 Unified Soft-Wool-Nesting Separation Law:
    // Real knitted layers gently nest ~26% into each other's surface fuzz,
    // keeping zero visual clipping while eliminating bloated rigid-plastic air gaps!
    const profile = computeLayerThicknessProfile(this.params.yarnPlumpness);
    const contact = computeSoftLayerContact(profile.body, profile.hood, 0.26);
    const minSep = contact.minCenterDistance;
    const tensionScaled = minSep * Math.max(1.0, this.params.tension);
    return Math.max(minSep, Math.min(0.76, tensionScaled));
  }

  public setHoodOverlay(hoodGraph: TopologyGraph | null, transform?: PartTransform): void {
    if (!hoodGraph || !this.graph || this.pos.length === 0) {
      this.hoodCloth.clear();
      return;
    }
    this.hoodCloth.load(hoodGraph, this.graph, this.pos, this.getHoodClearance(), transform);
  }

  public setActiveRoundLimit(limit: number): void {
    if (!this.graph) return;
    this.activeRoundLimit = Math.max(1, Math.min(this.graph.roundRanges.length, Math.floor(limit)));
  }

  public startGrab(
    nodeId: number,
    x: number,
    y: number,
    z: number,
    partId: string = "body"
  ): void {
    if (partId === "hood" && this.hoodCloth.isActive()) {
      this.grabbedPart = "hood";
      this.grabbedNode = -1;
      this.hoodCloth.startGrab(nodeId, x, y, z);
      return;
    }
    this.grabbedPart = "body";
    this.hoodCloth.endGrab();
    this.grabbedNode = nodeId;
    this.grabTarget[0] = x;
    this.grabTarget[1] = y;
    this.grabTarget[2] = z;
  }

  public moveGrab(x: number, y: number, z: number): void {
    if (this.grabbedPart === "hood" && this.hoodCloth.isGrabbing()) {
      this.hoodCloth.moveGrab(x, y, z);
      return;
    }
    this.grabTarget[0] = x;
    this.grabTarget[1] = y;
    this.grabTarget[2] = z;
  }

  public endGrab(): void {
    this.grabbedNode = -1;
    this.grabbedPart = "body";
    this.hoodCloth.endGrab();
  }

  public step(substeps = 2): SolverTelemetry {
    const t0 = performance.now();
    const contacts = this.stepInternal(substeps, false);
    const ms = performance.now() - t0;
    this.computeDiagnostics(contacts, ms);
    return this.lastTelemetry;
  }

  private getEffectiveNodeWidth(nd: StitchNode, styleWidthRatio: number, tension: number): number {
    return nd.independentWidth
      ? this.baseHeight * nd.widthFactor * tension
      : this.baseHeight * nd.widthFactor * styleWidthRatio * tension;
  }

  private seedFlatTopology(graph: TopologyGraph): void {
    const mech = getStyleMechanics(this.params.yarnStyle);
    let curY = 0;

    for (let r = 0; r < graph.roundRanges.length; r++) {
      const { start, count } = graph.roundRanges[r];
      if (count === 0) continue;

      let avgH = 0;
      let avgW = 0;
      for (let k = 0; k < count; k++) {
        const nd = graph.nodes[start + k];
        avgH += nd.height;
        avgW += this.getEffectiveNodeWidth(nd, mech.widthRatio, this.params.tension);
      }
      avgH /= count;
      avgW /= count;
      if (r > 0) curY += avgH * this.baseHeight * this.params.tension;

      const rowWidth = (count - 1) * avgW;
      const dir = graph.nodes[start].rowDirection;

      for (let k = 0; k < count; k++) {
        const id = start + k;
        const xNorm = dir === 1 ? rowWidth * 0.5 - k * avgW : -rowWidth * 0.5 + k * avgW;
        const zSeed = Math.sin(k * 0.65 + r * 0.5) * 0.03;
        this.setNodePos(id, xNorm, curY, zSeed, true);
      }
    }
  }

  private seedRoundTopology(graph: TopologyGraph): void {
    const mech = getStyleMechanics(this.params.yarnStyle);
    const LhBase = this.baseHeight * this.params.tension;
    const totalR = graph.roundRanges.length;

    // Detect top-down closed multi-chamber doll (e.g. Snowman: R1 crown -> pinched neck -> wider belly -> closed R26 bottom!)
    // so it stands naturally HEAD UP, BELLY DOWN instead of upside-down!
    let maxCnt = 0;
    let maxIdx = 0;
    let lastMainRoundIdx = totalR - 1;
    for (let r = 0; r < totalR; r++) {
      if (graph.rounds[r]?.surfaceAttachRound !== undefined) continue;
      lastMainRoundIdx = r;
      if (graph.roundRanges[r].count > maxCnt) {
        maxCnt = graph.roundRanges[r].count;
        maxIdx = r;
      }
    }
    const lastCnt = graph.roundRanges[lastMainRoundIdx]?.count ?? 0;
    const isClosedDoll = totalR >= 8 && lastCnt <= 8 && lastCnt <= maxCnt * 0.35;
    this.closedBottomRound = isClosedDoll ? lastMainRoundIdx : -1;
    const isClosedTopDownDoll =
      totalR >= 12 &&
      lastCnt <= Math.max(10, maxCnt * 0.35) &&
      (maxIdx > totalR * 0.52 || Boolean(graph.hasBranchJoin));
    this.growDir = isClosedTopDownDoll ? -1 : 1;

    // Precompute symmetric spatial axes (cx, cz) for any parallel multi-tube branches before a join
    const branchAxes = new Map<string, { cx: number; cz: number }>();
    if (graph.hasBranchJoin && graph.branchJoinMap) {
      for (const srcRounds of Object.values(graph.branchJoinMap)) {
        const B = srcRounds.length;
        if (B < 2) continue;
        let maxRimR = 1.2;
        for (const sr of srcRounds) {
          const rg = graph.roundRanges[sr];
          if (!rg || rg.count === 0) continue;
          let avgW = 0;
          for (let k = 0; k < rg.count; k++) {
            avgW += this.getEffectiveNodeWidth(graph.nodes[rg.start + k], mech.widthRatio, this.params.tension);
          }
          avgW /= rg.count;
          const rRim = Math.max(0.5, (rg.count * avgW) / (2 * Math.PI));
          if (rRim > maxRimR) maxRimR = rRim;
        }
        for (let b = 0; b < B; b++) {
          const bId = graph.rounds[srcRounds[b]]?.branch?.branchId;
          if (!bId) continue;
          if (B === 2) {
            // Exact tangent circular spacing: two round tubes kissing cleanly at x = 0 (never flattened!)
            const sepHalf = maxRimR * 1.02;
            branchAxes.set(bId, { cx: b === 0 ? -sepHalf : sepHalf, cz: 0 });
          } else {
            const ringR = (maxRimR / Math.max(0.35, Math.sin(Math.PI / B))) * 1.06;
            const alpha = (b / B) * Math.PI * 2;
            branchAxes.set(bId, { cx: Math.cos(alpha) * ringR, cz: -Math.sin(alpha) * ringR });
          }
        }
      }
    }

    const branchState = new Map<string, { prevRadius: number; prevY: number; cx: number; cz: number }>();
    let prevRadius = 0;
    let prevY = 0;
    let maxWallR = 3.0;

    for (let r = 0; r < graph.roundRanges.length; r++) {
      const { start, count } = graph.roundRanges[r];
      if (count === 0) continue;
      const rdInfo = graph.rounds[r];
      const bInfo = rdInfo?.branch;
      const bId = bInfo?.branchId ?? "main";
      const isBranchStart = r === 0 || Boolean(bInfo?.isBranchStart);
      const joinSources = bInfo?.joinSourceRounds;
      const isJoinRound = Boolean(joinSources && joinSources.length >= 2);

      const axis = branchAxes.get(bId) ?? { cx: 0, cz: 0 };
      const stPrev = branchState.get(bId);
      if (!isBranchStart && !isJoinRound && stPrev) {
        prevRadius = stPrev.prevRadius;
        prevY = stPrev.prevY;
      }

      let avgH = 0;
      let avgW = 0;
      let bloCount = 0;
      // When a round mixes FPDC or BPDC with normal F (waffle rounds R6..R12), the whole round shares
      // the compact post-stitch vertical advance (~1.20) & snug waffle horizontal contraction (~0.86)!
      let hasPostInRound = false;
      for (let k = 0; k < count; k++) {
        if (graph.nodes[start + k].postOffset !== 0) {
          hasPostInRound = true;
          break;
        }
      }
      for (let k = 0; k < count; k++) {
        const nd = graph.nodes[start + k];
        avgH += hasPostInRound && nd.code === "F" ? 1.18 : nd.height;
        avgW += hasPostInRound && nd.code === "F"
          ? this.baseHeight * 0.86 * this.params.tension
          : this.getEffectiveNodeWidth(nd, mech.widthRatio, this.params.tension);
        if (nd.loopMod === "blo") bloCount++;
      }
      avgH /= count;
      avgW /= count;
      const isBloRound = bloCount > count * 0.5;

      const targetR = Math.max(0.45, (count * avgW) / (2 * Math.PI));
      const stepLen = avgH * LhBase;
      if (targetR > maxWallR) maxWallR = targetR;

      let curR = targetR;
      let curY = prevY;
      let waveAmp = 0;

      const dirY = this.growDir;

      // Secondary Surface Edge (Phase 3, e.g. `在R3留下的半针钩一圈引拔`):
      // Seed snugly around the outer edge of `surfaceAttachRound` without advancing the main wall cursor!
      if (rdInfo?.surfaceAttachRound !== undefined) {
        const attachRg = graph.roundRanges[rdInfo.surfaceAttachRound];
        let acx = 0, acz = 0;
        if (attachRg && attachRg.count > 0) {
          for (let k = 0; k < attachRg.count; k++) {
            const ao = (attachRg.start + k) * 3;
            acx += this.pos[ao];
            acz += this.pos[ao + 2];
          }
          acx /= attachRg.count;
          acz /= attachRg.count;
        }
        for (let k = 0; k < count; k++) {
          const id = start + k;
          const nd = graph.nodes[id];
          const pid = nd.parents[0] ?? (attachRg ? attachRg.start + (k % Math.max(1, attachRg.count)) : 0);
          const po = pid * 3;
          const dx = this.pos[po] - acx;
          const dz = this.pos[po + 2] - acz;
          const rad = Math.hypot(dx, dz) + 1e-6;
          const outOff = 0.38 * LhBase;
          this.setNodePos(
            id,
            this.pos[po] + (dx / rad) * outOff,
            this.pos[po + 1] - dirY * 0.10 * LhBase,
            this.pos[po + 2] + (dz / rad) * outOff,
            true
          );
        }
        continue;
      }

      if (isJoinRound && joinSources) {
        // Compute mean Y of all joined source tube rims, then step smoothly into the merged Pair-of-Pants ring!
        let sumY = 0;
        let maxAbsX = 0;
        let maxAbsZ = 0;
        let srcCnt = 0;
        for (const sr of joinSources) {
          const sRg = graph.roundRanges[sr];
          if (!sRg || sRg.count === 0) continue;
          for (let k = 0; k < sRg.count; k++) {
            const o = (sRg.start + k) * 3;
            sumY += this.pos[o + 1];
            if (Math.abs(this.pos[o]) > maxAbsX) maxAbsX = Math.abs(this.pos[o]);
            if (Math.abs(this.pos[o + 2]) > maxAbsZ) maxAbsZ = Math.abs(this.pos[o + 2]);
            srcCnt++;
          }
        }
        const joinY = srcCnt > 0 ? sumY / srcCnt : prevY;
        curY = joinY + dirY * stepLen * 0.90;
        curR = Math.max(targetR, 0.5 * (maxAbsX + maxAbsZ));

        // Seed the merged round (`24X`) as a smooth plump outer oval wrapping cleanly around
        // the two independent tangent round ears (matching real crochet: round ears inside, smooth round head outside!)
        const ellRx = Math.max(targetR * 1.04, maxAbsX * 1.02);
        const ellRz = Math.max(targetR * 0.86, maxAbsZ * 1.25);
        for (let k = 0; k < count; k++) {
          const id = start + k;
          const nd = graph.nodes[id];
          const theta = (k / count) * Math.PI * 2 + Math.PI * 0.5;
          const ex = Math.cos(theta) * ellRx;
          const ez = -Math.sin(theta) * ellRz;
          let px = ex, pz = ez;
          if (nd.parents.length > 0) {
            px = 0; pz = 0;
            for (const pid of nd.parents) {
              px += this.pos[pid * 3];
              pz += this.pos[pid * 3 + 2];
            }
            px /= nd.parents.length;
            pz /= nd.parents.length;
          }
          // Smoothly relax from the two tangent ear rims into the rounded outer head loop
          const x = px * 0.38 + ex * 0.62;
          const z = pz * 0.38 + ez * 0.62;
          this.setNodePos(id, x, curY, z, true);
        }

        branchState.set("main", { prevRadius: targetR, prevY: curY, cx: 0, cz: 0 });
        prevRadius = targetR;
        prevY = curY;
        continue;
      }

      if (isBranchStart) {
        // Oval Foundation Chain start (e.g. `5ch（回到倒数第二个单山钩）：V, 2X, [4X], 2X, V`):
        // Seed stitches evenly along a smooth stadium/oval perimeter instead of a circle!
        if (rdInfo?.ovalChainLength && rdInfo.ovalChainLength >= 3) {
          const straightLen = Math.max(1.0, rdInfo.ovalChainLength - 1) * avgW * 0.85;
          const halfS = straightLen * 0.5;
          const endR = Math.max(0.55, (count * avgW - 2 * straightLen) / (2 * Math.PI));
          const semiArc = Math.PI * endR;
          const totalPerim = 2 * straightLen + 2 * semiArc;
          for (let k = 0; k < count; k++) {
            const id = start + k;
            const s = (k / count) * totalPerim;
            let ox = 0;
            let oz = 0;
            if (s < straightLen) {
              ox = halfS - s;
              oz = -endR;
            } else if (s < straightLen + semiArc) {
              const a = Math.PI * 0.5 + ((s - straightLen) / semiArc) * Math.PI;
              ox = -halfS + Math.cos(a) * endR;
              oz = -Math.sin(a) * endR;
            } else if (s < 2 * straightLen + semiArc) {
              ox = -halfS + (s - straightLen - semiArc);
              oz = endR;
            } else {
              const a = -Math.PI * 0.5 + ((s - 2 * straightLen - semiArc) / semiArc) * Math.PI;
              ox = halfS + Math.cos(a) * endR;
              oz = -Math.sin(a) * endR;
            }
            this.setNodePos(id, axis.cx + ox, 0, axis.cz + oz, true);
          }
          const meanOvalR = 0.5 * (halfS + endR + endR);
          branchState.set(bId, { prevRadius: meanOvalR, prevY: 0, cx: axis.cx, cz: axis.cz });
          prevRadius = meanOvalR;
          prevY = 0;
          continue;
        }
        // Chain-Ring start (e.g. `8ch引拔成环，环内钩15F`): tightly packed yarns close the center snugly;
        // only very wide open lace rings (`>= 12ch`) reserve a wider inner hole!
        if (rdInfo?.chainRingSize && rdInfo.chainRingSize >= 12) {
          const ringHoleR = (rdInfo.chainRingSize * 0.55 * LhBase) / (2 * Math.PI);
          curR = Math.max(targetR, ringHoleR + stepLen * 0.82);
        } else {
          curR = Math.max(0.50, targetR);
        }
        curY = 0;
      } else {
        // Measure radial anisotropy of the previous round to detect non-circular star/oval bases!
        const prevRg = graph.roundRanges[r - 1];
        let pcx = axis.cx;
        let pcz = axis.cz;
        let prevMinR = Infinity;
        let prevMaxR = 0;
        if (prevRg && prevRg.count >= 3) {
          let sx = 0, sz = 0;
          for (let k = 0; k < prevRg.count; k++) {
            const po = (prevRg.start + k) * 3;
            sx += this.pos[po];
            sz += this.pos[po + 2];
          }
          pcx = sx / prevRg.count;
          pcz = sz / prevRg.count;
          for (let k = 0; k < prevRg.count; k++) {
            const po = (prevRg.start + k) * 3;
            const pr = Math.hypot(this.pos[po] - pcx, this.pos[po + 2] - pcz);
            if (pr < prevMinR) prevMinR = pr;
            if (pr > prevMaxR) prevMaxR = pr;
          }
        }
        const prevAnisotropy = prevMinR > 0.15 && prevMinR < Infinity ? prevMaxR / prevMinR : 1.0;

        let hasShellOrSkip = false;
        let minH = Infinity;
        let maxH = 0;
        for (const op of rdInfo.ops) {
          if (op.code === "K" || op.shellGroupId !== undefined) {
            hasShellOrSkip = true;
            break;
          }
        }
        for (let k = 0; k < count; k++) {
          const nd = graph.nodes[start + k];
          if (nd.code !== "CH") {
            if (nd.height < minH) minH = nd.height;
            if (nd.height > maxH) maxH = nd.height;
          }
        }
        const hasSharpHeightMix = minH < Infinity && maxH - minH > 0.55;

        // Case A: Non-circular vertical wall (e.g. BLO 90° fold on star base, or basket walls R5..R10 & oval walls):
        // Preserve the exact star/oval perimeter instead of crushing back into a plain cylinder!
        if (
          prevAnisotropy > 1.12 &&
          (isBloRound || (!hasShellOrSkip && !hasSharpHeightMix && count <= prevRg.count))
        ) {
          curY = prevY + dirY * stepLen * 0.96;
          const seeded = new Uint8Array(count);
          let sumRad = 0;
          for (let k = 0; k < count; k++) {
            const id = start + k;
            const nd = graph.nodes[id];
            if (nd.parents.length === 0) continue;
            let px = 0, pz = 0;
            for (const pid of nd.parents) {
              px += this.pos[pid * 3];
              pz += this.pos[pid * 3 + 2];
            }
            px /= nd.parents.length;
            pz /= nd.parents.length;
            this.setNodePos(id, px, curY, pz, true);
            seeded[k] = 1;
            sumRad += Math.hypot(px - pcx, pz - pcz);
          }
          for (let k = 0; k < count; k++) {
            if (seeded[k]) continue;
            let prevK = (k - 1 + count) % count;
            let nextK = (k + 1) % count;
            while (!seeded[prevK] && prevK !== k) prevK = (prevK - 1 + count) % count;
            while (!seeded[nextK] && nextK !== k) nextK = (nextK + 1) % count;
            const oP = (start + prevK) * 3;
            const oN = (start + nextK) * 3;
            const mx = 0.5 * (this.pos[oP] + this.pos[oN]);
            const mz = 0.5 * (this.pos[oP + 2] + this.pos[oN + 2]);
            this.setNodePos(start + k, mx, curY, mz, true);
            sumRad += Math.hypot(mx - pcx, mz - pcz);
          }
          const meanWallR = Math.max(0.5, sumRad / Math.max(1, count));
          branchState.set(bId, { prevRadius: meanWallR, prevY: curY, cx: pcx, cz: pcz });
          prevRadius = meanWallR;
          prevY = curY;
          continue;
        }

        // Case B: Non-circular flat radial expansion (Star shells `5【Fv, (F, 1ch, E, 1ch, F), Fv】`,
        // `锁针洞3F` + `k2` valleys, or oval base increases): seed every stitch outward from its exact parent
        // by its true stitch height so star points (`E`) & valleys (`k2`) emerge organically!
        if (!isBloRound && (hasShellOrSkip || (prevAnisotropy > 1.15 && count > prevRg.count))) {
          curY = prevY;
          const seeded = new Uint8Array(count);
          let sumRad = 0;
          for (let k = 0; k < count; k++) {
            const id = start + k;
            const nd = graph.nodes[id];
            if (nd.parents.length === 0) continue;
            let px = 0, pz = 0;
            for (const pid of nd.parents) {
              px += this.pos[pid * 3];
              pz += this.pos[pid * 3 + 2];
            }
            px /= nd.parents.length;
            pz /= nd.parents.length;
            const dx = px - pcx;
            const dz = pz - pcz;
            const pRad = Math.hypot(dx, dz) + 1e-6;
            const ux = dx / pRad;
            const uz = dz / pRad;
            const reach = nd.height * LhBase * 0.94;
            const sibFrac =
              nd.siblingCount > 1 ? nd.siblingIndex - (nd.siblingCount - 1) * 0.5 : 0;
            // Fan siblings smoothly counter-clockwise (matching negative-Z azimuth convention)
            const dAng =
              sibFrac * Math.min(0.20, (0.88 * LhBase) / Math.max(1.2, pRad + reach));
            const ca = Math.cos(dAng);
            const sa = Math.sin(dAng);
            // Rotate (ux, uz) by +dAng in CCW `(x, -z)` plane
            const rx = ux * ca + uz * sa;
            const rz = -ux * sa + uz * ca;
            const nx = px + rx * reach;
            const nz = pz + rz * reach;
            this.setNodePos(id, nx, curY, nz, true);
            seeded[k] = 1;
            sumRad += Math.hypot(nx - pcx, nz - pcz);
          }
          // Place inline `CH` arches cleanly between their flanking tall stitches
          for (let k = 0; k < count; k++) {
            if (seeded[k]) continue;
            let prevK = (k - 1 + count) % count;
            let nextK = (k + 1) % count;
            while (!seeded[prevK] && prevK !== k) prevK = (prevK - 1 + count) % count;
            while (!seeded[nextK] && nextK !== k) nextK = (nextK + 1) % count;
            const oP = (start + prevK) * 3;
            const oN = (start + nextK) * 3;
            let mx = 0.5 * (this.pos[oP] + this.pos[oN]);
            let mz = 0.5 * (this.pos[oP + 2] + this.pos[oN + 2]);
            const mdx = mx - pcx;
            const mdz = mz - pcz;
            const mRad = Math.hypot(mdx, mdz) + 1e-6;
            mx += (mdx / mRad) * 0.14 * LhBase;
            mz += (mdz / mRad) * 0.14 * LhBase;
            this.setNodePos(start + k, mx, curY, mz, true);
            sumRad += Math.hypot(mx - pcx, mz - pcz);
          }
          const meanFlatR = Math.max(0.5, sumRad / Math.max(1, count));
          if (meanFlatR > maxWallR) maxWallR = meanFlatR;
          branchState.set(bId, { prevRadius: meanFlatR, prevY: curY, cx: pcx, cz: pcz });
          prevRadius = meanFlatR;
          prevY = curY;
          continue;
        }

        const dr = targetR - prevRadius;
        // Small tubular crown dome (e.g. bunny ear tips `6X -> 6V -> 12X`):
        // give the 2nd round a soft spherical cap drop instead of a flat tin-can lid!
        const isSlenderCrownR2 =
          Boolean(bInfo && bInfo.localRoundIndex === 1 && count <= 14 && (prevRg?.count ?? 0) <= 8);
        if (isBloRound) {
          curR = prevRadius * 0.99;
          curY = prevY + dirY * stepLen * 0.96;
        } else if (isSlenderCrownR2) {
          curR = Math.min(targetR, prevRadius + stepLen * 0.78);
          const dRad = Math.max(0, curR - prevRadius);
          const dy = Math.sqrt(Math.max(0.08, stepLen * stepLen - dRad * dRad));
          curY = prevY + dirY * Math.max(dy, stepLen * 0.56);
        } else if (dr >= 0 && dr < stepLen * 0.955) {
          curR = targetR;
          const dy = Math.sqrt(Math.max(0, stepLen * stepLen - dr * dr));
          curY = prevY + dirY * dy;
        } else if (dr >= stepLen * 0.955 && dr <= stepLen * 1.045) {
          curR = prevRadius + stepLen;
          curY = prevY;
        } else if (dr > stepLen * 1.045) {
          curR = prevRadius + stepLen * 0.95;
          curY = prevY;
          const excess = dr - stepLen;
          waveAmp = Math.min(1.1, Math.sqrt(Math.max(0.01, excess * stepLen)) * 0.72);
        } else {
          // Steep decrease (e.g. `18A` shrinking 36 -> 18): pull smoothly closer to `targetR`
          // so the ring does NOT Euler-buckle inward into a two-lobed chin cleft!
          const steepDrop = Math.abs(dr) > stepLen * 1.15;
          const absDr = steepDrop
            ? Math.min(Math.abs(dr) * 0.78, stepLen * 1.12)
            : Math.min(stepLen * 0.92, Math.abs(dr));
          curR = Math.max(0.28, prevRadius - absDr);
          const dy = Math.sqrt(Math.max(0.10, stepLen * stepLen - Math.min(absDr, stepLen * 0.92) ** 2));
          curY = prevY + dirY * dy;
        }
      }

      // Ultimate Finish: pull final closing round of a closed doll (e.g. R26: 6a) tightly shut!
      if (r === this.closedBottomRound) {
        curR = 0.22;
        const absDr = Math.min(stepLen * 0.94, Math.abs(prevRadius - curR));
        const dy = Math.sqrt(Math.max(0.01, stepLen * stepLen - absDr * absDr));
        curY = prevY + dirY * dy * 0.45;
      }

      // Gently cinch drawstring round & cuff above it during seeding when drawstring > 0
      const ds = this.params.drawstring;
      const isDsZone = graph.drawstringRound >= 0 && r >= graph.drawstringRound;
      if (isDsZone && ds > 0.05) {
        curR = Math.max(1.4, curR * (1 - ds * 0.42));
      }

      // Compute exact zero-twist angular phase shift around this branch's own axis `(axis.cx, axis.cz)`!
      // For twin-tube branches, phaseShift = 0 aligns left[0] (theta=0) and right[half] (theta=pi)
      // squarely on the z = 0 midline for a zero-twist single-point slip-stitch kiss!
      let phaseShift = 0;
      if (!isBranchStart) {
        let sumSin = 0;
        let sumCos = 0;
        for (let k = 0; k < count; k++) {
          const nd = graph.nodes[start + k];
          if (nd.parents.length === 0) continue;
          let px = 0, pz = 0;
          for (const pid of nd.parents) {
            px += this.pos[pid * 3] - axis.cx;
            pz += this.pos[pid * 3 + 2] - axis.cz;
          }
          const parentTheta = Math.atan2(-pz, px);
          const rawTheta = (k / count) * Math.PI * 2;
          const diff = parentTheta - rawTheta;
          sumSin += Math.sin(diff);
          sumCos += Math.cos(diff);
        }
        if (sumSin * sumSin + sumCos * sumCos > 1e-6) {
          phaseShift = Math.atan2(sumSin, sumCos);
        }
      }

      const waveFreq = Math.max(3, Math.min(7, Math.round(count / 10)));
      for (let k = 0; k < count; k++) {
        const id = start + k;
        const nd = graph.nodes[id];
        const theta = (k / count) * Math.PI * 2 + phaseShift;
        // Apply waffle radial relief seed cleanly (+ outward for FPDC, - inward for BPDC)
        const postRelief = nd.postOffset * 0.42;
        const pleat = isDsZone && ds > 0.05 ? Math.cos(theta * 8) * (ds * 0.55) : 0;
        const radK = Math.max(0.16, curR + postRelief + pleat);
        const seedWave = waveAmp > 0 ? Math.sin(theta * waveFreq) * waveAmp : Math.sin(theta * 4) * 0.012;
        this.setNodePos(
          id,
          axis.cx + Math.cos(theta) * radK,
          curY + seedWave,
          axis.cz - Math.sin(theta) * radK,
          true
        );
      }

      branchState.set(bId, { prevRadius: curR, prevY: curY, cx: axis.cx, cz: axis.cz });
      prevRadius = curR;
      prevY = curY;
    }

    this.naturalWallRadius = maxWallR;
  }

  /**
   * During progressive round-by-round growth in `loadTopology`, re-anchors a non-circular /
   * BLO-wall / secondary-edge round onto the LIVE settled positions of its parents so that
   * expanding flat star/shell bases NEVER leave upper vertical walls stranded inside the base!
   */
  private reanchorRoundToLiveParents(graph: TopologyGraph, r: number): void {
    const rdInfo = graph.rounds[r];
    const rg = graph.roundRanges[r];
    if (!rdInfo || !rg || rg.count === 0) return;
    // Never interfere with pre-aligned multi-tube branch/join geometry, drawstring cinch zones, or waffle post-stitch ribs!
    if (graph.hasBranchJoin) return;
    if (graph.drawstringRound >= 0 && r >= graph.drawstringRound) return;
    if (rdInfo.branch?.isBranchStart || (rdInfo.branch?.joinSourceRounds?.length ?? 0) >= 2) return;
    for (let k = 0; k < rg.count; k++) {
      const code = graph.nodes[rg.start + k].code;
      if (code === "FPDC" || code === "BPDC") return;
    }

    const LhBase = this.baseHeight * this.params.tension;
    const dirY = this.growDir;
    const { start, count } = rg;

    // 1. Secondary Surface Edge (`在R3留下的半针钩一圈引拔`): hug LIVE settled `surfaceAttachRound`!
    if (rdInfo.surfaceAttachRound !== undefined) {
      const attachRg = graph.roundRanges[rdInfo.surfaceAttachRound];
      if (!attachRg || attachRg.count === 0) return;
      let acx = 0, acz = 0;
      for (let k = 0; k < attachRg.count; k++) {
        const ao = (attachRg.start + k) * 3;
        acx += this.pos[ao];
        acz += this.pos[ao + 2];
      }
      acx /= attachRg.count;
      acz /= attachRg.count;
      for (let k = 0; k < count; k++) {
        const id = start + k;
        const nd = graph.nodes[id];
        const pid = nd.parents[0] ?? attachRg.start + (k % attachRg.count);
        const po = pid * 3;
        const dx = this.pos[po] - acx;
        const dz = this.pos[po + 2] - acz;
        const rad = Math.hypot(dx, dz) + 1e-6;
        const outOff = 0.38 * LhBase;
        this.setNodePos(
          id,
          this.pos[po] + (dx / rad) * outOff,
          this.pos[po + 1] - dirY * 0.10 * LhBase,
          this.pos[po + 2] + (dz / rad) * outOff,
          true
        );
      }
      return;
    }

    const prevRg = graph.roundRanges[r - 1];
    if (!prevRg || prevRg.count < 3) return;

    let pcx = 0, pcy = 0, pcz = 0;
    for (let k = 0; k < prevRg.count; k++) {
      const po = (prevRg.start + k) * 3;
      pcx += this.pos[po];
      pcy += this.pos[po + 1];
      pcz += this.pos[po + 2];
    }
    pcx /= prevRg.count;
    pcy /= prevRg.count;
    pcz /= prevRg.count;

    let prevMinR = Infinity;
    let prevMaxR = 0;
    for (let k = 0; k < prevRg.count; k++) {
      const po = (prevRg.start + k) * 3;
      const pr = Math.hypot(this.pos[po] - pcx, this.pos[po + 2] - pcz);
      if (pr < prevMinR) prevMinR = pr;
      if (pr > prevMaxR) prevMaxR = pr;
    }
    const prevAnisotropy = prevMinR > 0.15 && prevMinR < Infinity ? prevMaxR / prevMinR : 1.0;

    let bloCount = 0;
    let avgH = 0;
    let hasShellOrSkip = false;
    for (const op of rdInfo.ops) {
      if (op.code === "K" || op.shellGroupId !== undefined) {
        hasShellOrSkip = true;
        break;
      }
    }
    for (let k = 0; k < count; k++) {
      const nd = graph.nodes[start + k];
      if (nd.loopMod === "blo") bloCount++;
      avgH += nd.height;
    }
    avgH /= count;
    const isBloRound = bloCount > count * 0.5;
    const stepLen = avgH * LhBase;

    // 2. Non-circular / BLO vertical wall (R4 BLO crease + R5..R10 star/oval basket walls):
    // Re-anchor every stitch cleanly vertically above its LIVE settled parent!
    if (isBloRound || (prevAnisotropy > 1.12 && !hasShellOrSkip && count <= prevRg.count)) {
      const curY = pcy + dirY * stepLen * 0.98;
      const seeded = new Uint8Array(count);
      for (let k = 0; k < count; k++) {
        const id = start + k;
        const nd = graph.nodes[id];
        if (nd.parents.length === 0) continue;
        let px = 0, pz = 0;
        for (const pid of nd.parents) {
          px += this.pos[pid * 3];
          pz += this.pos[pid * 3 + 2];
        }
        px /= nd.parents.length;
        pz /= nd.parents.length;
        this.setNodePos(id, px, curY, pz, true);
        seeded[k] = 1;
      }
      for (let k = 0; k < count; k++) {
        if (seeded[k]) continue;
        let prevK = (k - 1 + count) % count;
        let nextK = (k + 1) % count;
        while (!seeded[prevK] && prevK !== k) prevK = (prevK - 1 + count) % count;
        while (!seeded[nextK] && nextK !== k) nextK = (nextK + 1) % count;
        const oP = (start + prevK) * 3;
        const oN = (start + nextK) * 3;
        this.setNodePos(
          start + k,
          0.5 * (this.pos[oP] + this.pos[oN]),
          curY,
          0.5 * (this.pos[oP + 2] + this.pos[oN + 2]),
          true
        );
      }
      // Record two-way Rest-Curvature Shape-Lock Bends directly from the LIVE settled star/oval outline!
      // Keeps every flat star wall razor-straight & every star valley plump under user Fabric Firmness (`bendingStiffness`),
      // without ever prying sharp star corners open into a bland circle!
      if (prevAnisotropy > 1.12 && count >= 12) {
        const mech = getStyleMechanics(this.params.yarnStyle);
        const effW = mech.widthRatio * this.params.tension;
        const tensionVal = this.params.tension;
        for (let k = 0; k < count; k++) {
          const a = start + k;
          const c = start + ((k + 2) % count);
          const oa = a * 3;
          const oc = c * 3;
          const liveChord = Math.hypot(
            this.pos[oc] - this.pos[oa],
            this.pos[oc + 1] - this.pos[oa + 1],
            this.pos[oc + 2] - this.pos[oa + 2]
          );
          if (liveChord > 0.25) {
            const styleScale2 = !graph.nodes[a].independentWidth && !graph.nodes[c].independentWidth;
            const denom2 = styleScale2 ? effW : tensionVal;
            this.bendConstraints.push({
              a,
              b: c,
              rest: liveChord / Math.max(1e-4, denom2),
              latOffset: 0,
              isCourse: true,
              styleWidthScale: styleScale2,
              twoWay: true
            });
          }
          if (count >= 30) {
            const d = start + ((k + 3) % count);
            const od = d * 3;
            const liveChord3 = Math.hypot(
              this.pos[od] - this.pos[oa],
              this.pos[od + 1] - this.pos[oa + 1],
              this.pos[od + 2] - this.pos[oa + 2]
            );
            if (liveChord3 > 0.4) {
              const styleScale3 = !graph.nodes[a].independentWidth && !graph.nodes[d].independentWidth;
              const denom3 = styleScale3 ? effW : tensionVal;
              this.bendConstraints.push({
                a,
                b: d,
                rest: liveChord3 / Math.max(1e-4, denom3),
                latOffset: 0,
                isCourse: true,
                styleWidthScale: styleScale3,
                twoWay: true
              });
            }
          }
        }
      }
      return;
    }

    // 3. Non-circular flat shell/skip expansion (e.g. R3 star points on settled R2):
    if (hasShellOrSkip || (prevAnisotropy > 1.15 && count > prevRg.count)) {
      const seeded = new Uint8Array(count);
      for (let k = 0; k < count; k++) {
        const id = start + k;
        const nd = graph.nodes[id];
        if (nd.parents.length === 0) continue;
        let px = 0, pz = 0;
        for (const pid of nd.parents) {
          px += this.pos[pid * 3];
          pz += this.pos[pid * 3 + 2];
        }
        px /= nd.parents.length;
        pz /= nd.parents.length;
        const dx = px - pcx;
        const dz = pz - pcz;
        const pRad = Math.hypot(dx, dz) + 1e-6;
        const ux = dx / pRad;
        const uz = dz / pRad;
        const reach = nd.height * LhBase * 0.94;
        const sibFrac =
          nd.siblingCount > 1 ? nd.siblingIndex - (nd.siblingCount - 1) * 0.5 : 0;
        const dAng =
          sibFrac * Math.min(0.20, (0.86 * LhBase) / Math.max(1.2, pRad + reach));
        const ca = Math.cos(dAng);
        const sa = Math.sin(dAng);
        const rx = ux * ca + uz * sa;
        const rz = -ux * sa + uz * ca;
        this.setNodePos(id, px + rx * reach, pcy, pz + rz * reach, true);
        seeded[k] = 1;
      }
      for (let k = 0; k < count; k++) {
        if (seeded[k]) continue;
        let prevK = (k - 1 + count) % count;
        let nextK = (k + 1) % count;
        while (!seeded[prevK] && prevK !== k) prevK = (prevK - 1 + count) % count;
        while (!seeded[nextK] && nextK !== k) nextK = (nextK + 1) % count;
        const oP = (start + prevK) * 3;
        const oN = (start + nextK) * 3;
        let mx = 0.5 * (this.pos[oP] + this.pos[oN]);
        let mz = 0.5 * (this.pos[oP + 2] + this.pos[oN + 2]);
        const mdx = mx - pcx;
        const mdz = mz - pcz;
        const mRad = Math.hypot(mdx, mdz) + 1e-6;
        mx += (mdx / mRad) * 0.14 * LhBase;
        mz += (mdz / mRad) * 0.14 * LhBase;
        this.setNodePos(start + k, mx, pcy, mz, true);
      }
    }
  }

  private buildConstraints(graph: TopologyGraph): void {
    const nodes = graph.nodes;
    const isRound = graph.mode === "round";

    for (let r = 0; r < graph.roundRanges.length; r++) {
      const { start, count } = graph.roundRanges[r];
      if (count === 0) continue;
      const isSurfaceEdgeRound = graph.rounds[r]?.surfaceAttachRound !== undefined;

      // Measure seeded radial anisotropy of this round so non-circular star/oval walls
      // do NOT receive horizontal 2-hop straightening springs that pry concave star valleys into a circle!
      let roundAnisotropy = 1.0;
      if (isRound && count >= 12 && !isSurfaceEdgeRound) {
        let rcx = 0, rcz = 0;
        for (let k = 0; k < count; k++) {
          const ro = (start + k) * 3;
          rcx += this.pos[ro];
          rcz += this.pos[ro + 2];
        }
        rcx /= count;
        rcz /= count;
        let minRR = Infinity, maxRR = 0;
        for (let k = 0; k < count; k++) {
          const ro = (start + k) * 3;
          const rr = Math.hypot(this.pos[ro] - rcx, this.pos[ro + 2] - rcz);
          if (rr < minRR) minRR = rr;
          if (rr > maxRR) maxRR = rr;
        }
        if (minRR > 0.15 && minRR < Infinity) {
          roundAnisotropy = maxRR / minRR;
        }
      }

      // Preserve oval foundation chain elongation (e.g. `5ch（回到倒数第二个单山钩）`):
      // lock R0's seeded stadium rest-chords two-way so oval soles/paws never inflate into a circle!
      if (isRound && r === 0 && (graph.rounds[0]?.ovalChainLength ?? 0) >= 3 && count >= 8) {
        const mech0 = getStyleMechanics(this.params.yarnStyle);
        const effW0 = mech0.widthRatio * this.params.tension;
        for (let k = 0; k < count; k++) {
          const a0 = start + k;
          const c0 = start + ((k + 2) % count);
          const oa0 = a0 * 3;
          const oc0 = c0 * 3;
          const chord0 = Math.hypot(
            this.pos[oc0] - this.pos[oa0],
            this.pos[oc0 + 1] - this.pos[oa0 + 1],
            this.pos[oc0 + 2] - this.pos[oa0 + 2]
          );
          if (chord0 > 0.25) {
            const ss0 = !nodes[a0].independentWidth && !nodes[c0].independentWidth;
            this.bendConstraints.push({
              a: a0,
              b: c0,
              rest: chord0 / Math.max(1e-4, ss0 ? effW0 : this.params.tension),
              latOffset: 0,
              isCourse: true,
              styleWidthScale: ss0,
              twoWay: true
            });
          }
          // Cross-spine tie across the shared foundation chain (`5ch` spine connects front & back halves of an oval!)
          if (k < Math.floor(count / 2)) {
            const opp = start + count - 1 - k;
            if (opp !== a0 && opp !== c0) {
              const oOpp = opp * 3;
              const spineSpan = Math.hypot(
                this.pos[oOpp] - this.pos[oa0],
                this.pos[oOpp + 1] - this.pos[oa0 + 1],
                this.pos[oOpp + 2] - this.pos[oa0 + 2]
              );
              if (spineSpan > 0.25) {
                const ssOpp = !nodes[a0].independentWidth && !nodes[opp].independentWidth;
                this.bendConstraints.push({
                  a: a0,
                  b: opp,
                  rest: spineSpan / Math.max(1e-4, ssOpp ? effW0 : this.params.tension),
                  latOffset: 0,
                  isCourse: true,
                  styleWidthScale: ssOpp,
                  twoWay: true
                });
              }
            }
          }
        }
      }

      let roundHasPost = false;
      for (let k = 0; k < count; k++) {
        if (nodes[start + k].postOffset !== 0) {
          roundHasPost = true;
          break;
        }
      }

      for (let k = 0; k < count; k++) {
        const a = start + k;
        const ndA = nodes[a];
        const wA = roundHasPost && ndA.code === "F" ? 0.86 : ndA.widthFactor;

        const hasNext = isRound ? count > 1 : k + 1 < count;
        if (hasNext) {
          const b = isRound ? start + ((k + 1) % count) : a + 1;
          const ndB = nodes[b];
          const wB = roundHasPost && ndB.code === "F" ? 0.86 : ndB.widthFactor;
          const isClosingRing = isRound && r === this.closedBottomRound;
          const isPreCloseRing = isRound && this.closedBottomRound > 1 && r === this.closedBottomRound - 1;
          // Inside a dense Same-Stitch Shell Cluster (e.g. `(F, 1ch, E, 1ch, F)` or `锁针洞3F`),
          // yarn heads pack more compactly side-by-side (~0.76x) instead of blowing the base ring open!
          const inShellCluster = ndA.shellGroupId !== undefined || ndB.shellGroupId !== undefined;
          const shellWidthMult = inShellCluster ? 0.76 : 1.0;
          const courseRest = isClosingRing
            ? this.baseHeight * 0.16
            : isPreCloseRing
            ? this.baseHeight * 0.5 * (wA + wB) * 0.66
            : this.baseHeight * 0.5 * (wA + wB) * shellWidthMult;
          const styleScale = !isClosingRing && !ndA.independentWidth && !ndB.independentWidth;
          const eIdx = this.edges.length;
          this.edges.push({
            a,
            b,
            rest: courseRest,
            restH: 0,
            latOffset: 0,
            kind: "course",
            compliance: isClosingRing ? 0.001 : 0.004,
            styleWidthScale: styleScale,
            isClosingRing
          });
          this.courseEdgesByNode[a].push(eIdx);
          this.courseEdgesByNode[b].push(eIdx);
          this.smoothNeighbors[a].push(b);
          this.smoothNeighbors[b].push(a);

          if (!isClosingRing) {
            this.capsules.push({ a, b, round: r });
          }

          const hasNext2 = isRound ? count >= 6 && !isClosingRing : k + 2 < count;
          // On a multi-tube join round, do NOT apply straightening 2-hop course bending across the valley
          // between the two distinct tubes (otherwise it pries & flattens the two round ears sideways!)
          const crossesBranchValley =
            Boolean(graph.branchJoinMap?.[r]) &&
            ndA.parents.length > 0 &&
            nodes[start + ((k + 2) % count)].parents.length > 0 &&
            nodes[ndA.parents[0]].round !== nodes[nodes[start + ((k + 2) % count)].parents[0]].round;
          if (hasNext2 && !crossesBranchValley && !isSurfaceEdgeRound && roundAnisotropy <= 1.12) {
            const c = isRound ? start + ((k + 2) % count) : a + 2;
            const oa = a * 3;
            const oc = c * 3;
            const seededChord = Math.hypot(
              this.pos[oc] - this.pos[oa],
              this.pos[oc + 1] - this.pos[oa + 1],
              this.pos[oc + 2] - this.pos[oa + 2]
            );
            const effW = styleScale
              ? getStyleMechanics(this.params.yarnStyle).widthRatio * this.params.tension
              : this.params.tension;
            const straightChord = courseRest * 1.98 * effW;
            if (seededChord >= straightChord * 0.84) {
              this.bendConstraints.push({
                a,
                b: c,
                rest: courseRest * 1.98,
                latOffset: 0,
                isCourse: true,
                styleWidthScale: styleScale
              });
            }
          }

          if (
            !isSurfaceEdgeRound &&
            ndA.parents.length > 0 &&
            ndB.parents.length > 0 &&
            !isClosingRing
          ) {
            // For spike stitches (`下拉短针`), brace shear diagonally against the wrapped R-1 stitch
            // so spike-stitch basket walls stay fully X-braced like real woven fabric!
            const prevRgShear = r > 0 ? graph.roundRanges[r - 1] : null;
            const resolveShearParent = (nd: StitchNode, takeLast: boolean): number => {
              if (nd.isSpike && prevRgShear && prevRgShear.count > 0) {
                const mapped = Math.min(
                  prevRgShear.count - 1,
                  Math.floor((nd.indexInRound / Math.max(1, count)) * prevRgShear.count)
                );
                return prevRgShear.start + mapped;
              }
              return takeLast ? nd.parents[nd.parents.length - 1] : nd.parents[0];
            };
            const pA = resolveShearParent(ndA, true);
            const pB = resolveShearParent(ndB, false);
            const pARound = nodes[pA].round;
            const pBRound = nodes[pB].round;
            // On a multi-tube join round (`branchJoinMap[r]`), symmetric sibling branches share the SAME
            // logical round layer (e.g. both Left Ear R8 & Right Ear R8!) — NEVER drop the front/back saddle 4-sided quads!
            const joinSources = graph.branchJoinMap?.[r];
            const isJoinSaddleBridge = Boolean(
              joinSources &&
                pARound !== pBRound &&
                joinSources.includes(pARound) &&
                joinSources.includes(pBRound)
            );
            // Skip shear bridging across `k2` skipped-parent valleys (`cycParentGap > 1`) on single-tube rounds!
            const pRingCnt = graph.roundRanges[pARound]?.count ?? 1;
            const rawParentGap = Math.abs(nodes[pB].indexInRound - nodes[pA].indexInRound);
            const cycParentGap = Math.min(rawParentGap, pRingCnt - rawParentGap);
            if (pA !== pB && ((pARound === pBRound && cycParentGap <= 1) || isJoinSaddleBridge)) {
              const postH = 0.5 * (ndA.height + ndB.height) * this.baseHeight;
              // Compute true unfolded horizontal shift of `a` relative to `pA` and `b` relative to `pB`
              // so V increases (+/-0.5W) and A decreases (1.5W span) NEVER suffer phantom shear stretching!
              const offA =
                ndA.siblingCount > 1
                  ? ndA.siblingIndex - (ndA.siblingCount - 1) * 0.5
                  : ndA.parents.length > 1
                  ? -(ndA.parents.length - 1) * 0.5
                  : 0;
              const offB =
                ndB.siblingCount > 1
                  ? ndB.siblingIndex - (ndB.siblingCount - 1) * 0.5
                  : ndB.parents.length > 1
                  ? (ndB.parents.length - 1) * 0.5
                  : 0;
              const spanAB = Math.max(0.45, Math.abs(1.0 - offA));
              const spanBA = Math.max(0.45, Math.abs(1.0 + offB));
              const baseW = this.baseHeight * 0.5 * (wA + wB);
              this.edges.push({
                a,
                b: pB,
                rest: baseW * spanAB,
                restH: postH,
                latOffset: 0,
                kind: "shear",
                compliance: 0.28,
                styleWidthScale: styleScale
              });
              this.edges.push({
                a: b,
                b: pA,
                rest: baseW * spanBA,
                restH: postH,
                latOffset: 0,
                kind: "shear",
                compliance: 0.28,
                styleWidthScale: styleScale
              });
              this.surfaceQuads.push({ a: pA, b: pB, c: b, d: a });
            }
          }
        }

        const pCount = ndA.parents.length;
        for (let pIdx = 0; pIdx < pCount; pIdx++) {
          const p = ndA.parents[pIdx];
          const pNode = nodes[p];
          let effHeight = roundHasPost && ndA.code === "F" ? 1.18 : ndA.height;
          if (isSurfaceEdgeRound) {
            effHeight = 0.42;
          } else if (ndA.isSpike && pNode && ndA.round - pNode.round >= 2) {
            // Spike stitch (`下拉短针`): spans 2 wall rounds (R-2 -> R) cleanly!
            const midRg = graph.roundRanges[ndA.round - 1];
            const skippedH = midRg && midRg.count > 0 ? nodes[midRg.start].height : 1.0;
            effHeight = (ndA.height + skippedH) * 0.98;
          }
          const postRest = effHeight * this.baseHeight;
          const postComp = isSurfaceEdgeRound
            ? 0.004
            : 0.008 + (1 - ndA.postStiffness) * 0.035;
          // Exact Pythagorean lateral offset for V/W increases and A/M decreases:
          // guarantees every stitch in the round finishes at the EXACT same vertical height H
          // instead of pulling the course line into a sagging V-notch!
          let latFactor = 0;
          if (isRound && r === this.closedBottomRound) {
            latFactor = 0; // Ultimate Finish pulls closing stitches radially straight into the center point
          } else if (ndA.shellGroupId !== undefined) {
            // Fanning star/flower shell: siblings radiate outward from shared parent socket along their own height
            latFactor = 0;
          } else if (ndA.siblingCount > 1) {
            latFactor = Math.abs(ndA.siblingIndex - (ndA.siblingCount - 1) * 0.5);
          } else if (pCount > 1) {
            latFactor = Math.abs(pIdx - (pCount - 1) * 0.5);
          }
          const refW = pCount > 1 && pNode ? pNode.widthFactor : wA;
          const latOffset = latFactor * refW * this.baseHeight;
          const postWidthStyle = !ndA.independentWidth && !(pNode && pNode.independentWidth);

          this.edges.push({
            a,
            b: p,
            rest: postRest,
            restH: postRest,
            latOffset,
            kind: "post",
            compliance: postComp,
            styleWidthScale: postWidthStyle
          });
          // Spike stitch (`下拉短针`) physically hugs/wraps the skipped R-1 stitch right beneath it:
          // add a snug vertical coupling link to R-1[k] so the woven wall holds solid vertical cohesion!
          if (ndA.isSpike && r >= 1 && !isSurfaceEdgeRound) {
            const prevRgWrap = graph.roundRanges[r - 1];
            if (prevRgWrap && prevRgWrap.count > 0) {
              const wrapId =
                prevRgWrap.start +
                Math.min(
                  prevRgWrap.count - 1,
                  Math.floor((k / Math.max(1, count)) * prevRgWrap.count)
                );
              this.edges.push({
                a,
                b: wrapId,
                rest: ndA.height * this.baseHeight,
                restH: ndA.height * this.baseHeight,
                latOffset: 0,
                kind: "post",
                compliance: 0.012,
                styleWidthScale: postWidthStyle
              });
            }
          }
          // Never add a repelling 1D centerline capsule on a spike-stitch (`下拉短针`) post:
          // its yarn intentionally wraps directly OVER the R-1 course line (zero centerline distance!),
          // so a repelling capsule would blast R and R-1 apart radially!
          if (!(isRound && r === this.closedBottomRound) && !isSurfaceEdgeRound && !ndA.isSpike) {
            this.capsules.push({ a, b: p, round: r });
          }
          if (ndA.loopMod === "both" && ndA.postOffset === 0 && !ndA.isSpike && !isSurfaceEdgeRound) {
            this.smoothNeighbors[a].push(p);
            this.smoothNeighbors[p].push(a);
          }

          if (pNode && pNode.parents.length > 0 && !isSurfaceEdgeRound && !ndA.isSpike) {
            const gpCount = pNode.parents.length;
            if (ndA.loopMod === "blo") {
              for (const gp of pNode.parents) {
                this.bloHinges.push({ child: a, parent: p, grandParent: gp, sign: 1 });
              }
            } else if (ndA.loopMod === "flo") {
              for (const gp of pNode.parents) {
                this.bloHinges.push({ child: a, parent: p, grandParent: gp, sign: -1 });
              }
            } else {
              // Only relax 180° bending at a flat-base-to-vertical-wall bag corner (open bags/pouches),
              // NEVER on smooth closed amigurumi dolls (prevents unnatural sharp horizontal equator crease!)
              const prevCount = graph.roundRanges[pNode.round]?.count ?? count;
              const grandCount = graph.roundRanges[nodes[pNode.parents[0]].round]?.count ?? prevCount;
              const isBaseToWallCorner =
                isRound &&
                this.closedBottomRound < 0 &&
                prevCount > grandCount + 2 &&
                count <= prevCount;
              if (!isBaseToWallCorner) {
                const gpRest = (ndA.height + pNode.height) * this.baseHeight * 0.996;
                for (let gIdx = 0; gIdx < gpCount; gIdx++) {
                  const gp = pNode.parents[gIdx];
                  const gpLat =
                    gpCount > 1
                      ? Math.abs(gIdx - (gpCount - 1) * 0.5) * this.baseHeight
                      : latOffset;
                  this.bendConstraints.push({
                    a,
                    b: gp,
                    rest: gpRest,
                    latOffset: gpLat,
                    isCourse: false,
                    styleWidthScale: postWidthStyle
                  });
                }
              }
            }
          }
        }
      }
    }

    // Point-to-point Stitch Links (either user-confirmed C4D `customJoinLinks` OR clean mirror-symmetric defaults!):
    // Builds tight locked slip-stitch seams (`seam`), 4-sided bridge edges (`quad-bridge`),
    // AND diagonal shear bracing + watertight `surfaceQuads` for every 4-sided quad formed by those links!
    const effectiveJoinLinks =
      graph.customJoinLinks !== undefined
        ? graph.customJoinLinks
        : extractDefaultJoinLinks(graph);

    if (effectiveJoinLinks.length > 0) {
      for (const ln of effectiveJoinLinks) {
        const isSeam = ln.kind === "seam";
        const restFactor = ln.restFactor ?? (isSeam ? 0.34 : 0.88);
        if (isSeam) {
          this.seamLockPairs.push([ln.nodeA, ln.nodeB]);
        }
        this.edges.push({
          a: ln.nodeA,
          b: ln.nodeB,
          rest: this.baseHeight * restFactor,
          restH: 0,
          latOffset: 0,
          kind: "course",
          compliance: isSeam ? 0.001 : 0.006,
          styleWidthScale: !isSeam,
          isClosingRing: isSeam
        });
      }

      // Derive every 4-sided quad formed by adjacent link pairs or child-round saddle links
      // and reinforce with sign-invariant diagonal shear bracing (never push unoriented user quads into signed volume pressure!)
      const linkQuads = buildLinkDerivedQuads(graph, effectiveJoinLinks);
      for (const [q0, q1, q2, q3] of linkQuads) {
        this.edges.push({
          a: q0,
          b: q2,
          rest: this.baseHeight * 0.92,
          restH: this.baseHeight * 0.92,
          latOffset: 0,
          kind: "shear",
          compliance: 0.24,
          styleWidthScale: true
        });
        this.edges.push({
          a: q1,
          b: q3,
          rest: this.baseHeight * 0.92,
          restH: this.baseHeight * 0.92,
          latOffset: 0,
          kind: "shear",
          compliance: 0.24,
          styleWidthScale: true
        });
      }
    }
    // Gentle hoop roundness chords on slender branch tubes (e.g. 12X bunny ears) so each ear
    // stays plump & circular (`rx ≈ rz`) instead of being squashed flat by head tension!
    if (graph.hasBranchJoin) {
      for (let r = 1; r < graph.roundRanges.length; r++) {
        const bMeta = graph.rounds[r]?.branch;
        if (!bMeta || bMeta.branchId === "main") continue;
        const rg = graph.roundRanges[r];
        if (rg.count < 8) continue;
        const half = Math.floor(rg.count / 2);
        const diamRest = (rg.count * this.baseHeight) / Math.PI;
        for (let k = 0; k < half; k++) {
          this.bendConstraints.push({
            a: rg.start + k,
            b: rg.start + k + half,
            rest: diamRest * 0.94,
            latOffset: 0,
            isCourse: true,
            styleWidthScale: true
          });
        }
      }
    }
  }

  private setNodePos(id: number, x: number, y: number, z: number, syncPrev: boolean): void {
    const o = id * 3;
    this.pos[o] = x;
    this.pos[o + 1] = y;
    this.pos[o + 2] = z;
    if (syncPrev) {
      this.prevPos[o] = x;
      this.prevPos[o + 1] = y;
      this.prevPos[o + 2] = z;
    }
  }

  private computeSignedVolume(): number {
    if (!this.graph || this.graph.mode !== "round" || this.surfaceQuads.length === 0) return 0;
    const pos = this.pos;
    const nodes = this.graph.nodes;
    const limit = this.activeRoundLimit;

    let cx = 0, cy = 0, cz = 0, cnt = 0;
    for (let i = 0; i < nodes.length; i++) {
      if (nodes[i].round >= limit) continue;
      const o = i * 3;
      cx += pos[o]; cy += pos[o + 1]; cz += pos[o + 2]; cnt++;
    }
    if (cnt < 8) return 0;
    cx /= cnt; cy /= cnt; cz /= cnt;

    let vol6 = 0;
    const triVol = (ia: number, ib: number, ic: number) => {
      const ax = pos[ia * 3] - cx, ay = pos[ia * 3 + 1] - cy, az = pos[ia * 3 + 2] - cz;
      const bx = pos[ib * 3] - cx, by = pos[ib * 3 + 1] - cy, bz = pos[ib * 3 + 2] - cz;
      const cxp = pos[ic * 3] - cx, cyp = pos[ic * 3 + 1] - cy, czp = pos[ic * 3 + 2] - cz;
      return (
        ax * (by * czp - bz * cyp) +
        ay * (bz * cxp - bx * czp) +
        az * (bx * cyp - by * cxp)
      );
    };

    for (let q = 0; q < this.surfaceQuads.length; q++) {
      const quad = this.surfaceQuads[q];
      if (nodes[quad.d].round >= limit || nodes[quad.c].round >= limit) continue;
      vol6 += Math.abs(triVol(quad.a, quad.b, quad.c)) + Math.abs(triVol(quad.a, quad.c, quad.d));
    }
    return vol6 / 6;
  }

  private stepInternal(substeps: number, fastInit: boolean, allowStuffing = true): number {
    const graph = this.graph;
    if (!graph) return 0;
    const nodes = graph.nodes;
    const roundRanges = graph.roundRanges;
    const n = nodes.length;
    if (n === 0) return 0;

    const pos = this.pos;
    const prev = this.prevPos;
    const limit = this.activeRoundLimit;

    const mech = getStyleMechanics(this.params.yarnStyle);
    const tension = this.params.tension;
    const scWidthScale = mech.widthRatio * tension;
    const heightScale = tension;
    const capsuleDiameter = this.baseHeight * 0.58 * this.params.yarnPlumpness * mech.yarnDiameterScale * tension;
    const stuffing = allowStuffing ? this.params.stuffing : 0;
    const drawstring = Math.max(0, Math.min(1, this.params.drawstring || 0));
    const dsRound = graph.drawstringRound;
    const stiff = Math.min(1.0, this.params.bendingStiffness * mech.stiffnessMult);
    const strandCoupling = this.params.strandCoupling;
    const bloTorque = this.params.bloTorque;
    const damping = fastInit ? 0.76 : 0.85;

    // Real XPBD Orthotropic Yarn Compliance + Fung J-Curve Locking (rest length L0 is NEVER artificially mutated!):
    // Internal balloon pressure P battles real yarn tension T = (L - L0) / alpha(eps),
    // automatically obeying Young-Laplace equilibrium (P = T1/R1 + T2/R2) across every chamber & neck!
    const elasticitySlider = this.params.yarnElasticity ?? 0.50;
    const useElasticXpbd = graph.mode === "round" && stuffing > 0.02;
    // Maps slider 0..1 smoothly from stiff mercerized cotton (0.12x) -> standard milk cotton (1.0x) -> plush chenille (2.6x)
    const elastMult = 0.12 + 1.25 * elasticitySlider + 1.25 * elasticitySlider * elasticitySlider;
    const courseAlpha0 = useElasticXpbd ? mech.courseCompliance * elastMult : 0.04;
    const postAlpha0 = courseAlpha0 * 0.22; // YU/YO vertical posts are ~3x stiffer than horizontal chained courses
    const fungBeta = 46.0; // Non-linear J-curve fiber locking once yarn slack pulls taut (>14-20%)
    const isClosedStuffedDoll =
      graph.mode === "round" && this.closedBottomRound >= 0 && limit > this.closedBottomRound;

    let lastContacts = 0;

    for (let sub = 0; sub < substeps; sub++) {
      let cx = 0, cy = 0, cz = 0, activeCount = 0;
      for (let i = 0; i < n; i++) {
        if (nodes[i].round >= limit) continue;
        const o = i * 3;
        cx += pos[o]; cy += pos[o + 1]; cz += pos[o + 2];
        activeCount++;
      }
      if (activeCount === 0) return 0;
      cx /= activeCount; cy /= activeCount; cz /= activeCount;

      // 1. Verlet integration
      for (let i = 0; i < n; i++) {
        if (nodes[i].round >= limit) continue;
        const o = i * 3;
        const vx = (pos[o] - prev[o]) * damping;
        const vy = (pos[o + 1] - prev[o + 1]) * damping;
        const vz = (pos[o + 2] - prev[o + 2]) * damping;
        prev[o] = pos[o];
        prev[o + 1] = pos[o + 1];
        prev[o + 2] = pos[o + 2];
        pos[o] += vx;
        pos[o + 1] += vy;
        pos[o + 2] += vz;
      }

      // 2. Formula 1: Oriented Area-Weighted PBD Balloon Overpressure (Müller et al. 2007)
      // F_q = P * A_q * n_q using exact manifold-oriented vector area (100% isotropic, zero normal-flip heuristics!)
      if (stuffing > 0.01 && graph.mode === "round" && this.surfaceQuads.length > 0) {
        const curVol = this.computeSignedVolume();
        const refVol = Math.max(1e-3, this.targetVolume);
        const desiredVol = refVol * (1.0 + stuffing * 0.72);
        const overPressure = Math.max(0, (desiredVol - curVol) / refVol);
        const pressure = stuffing * (0.032 + 0.068 * Math.min(1.6, overPressure));

        if (pressure > 1e-5) {
          const pImp = new Float32Array(n * 3);
          let netFx = 0, netFy = 0, netFz = 0;
          const orientSign = this.growDir; // +1 for bottom-up, -1 for top-down: guarantees strictly outward area vector!

          for (let q = 0; q < this.surfaceQuads.length; q++) {
            const quad = this.surfaceQuads[q];
            const rdIdx = nodes[quad.d].round;
            if (rdIdx >= limit || nodes[quad.c].round >= limit) continue;
            if (dsRound >= 0 && drawstring > 0.1 && rdIdx >= dsRound) continue;

            const ia = quad.a * 3, ib = quad.b * 3, ic = quad.c * 3, id = quad.d * 3;
            // Exact oriented vector area of quad (a, b, c, d) = 0.5 * ((b-a)x(c-a) + (c-a)x(d-a))
            const abx = pos[ib] - pos[ia], aby = pos[ib + 1] - pos[ia + 1], abz = pos[ib + 2] - pos[ia + 2];
            const acx = pos[ic] - pos[ia], acy = pos[ic + 1] - pos[ia + 1], acz = pos[ic + 2] - pos[ia + 2];
            const adx = pos[id] - pos[ia], ady = pos[id + 1] - pos[ia + 1], adz = pos[id + 2] - pos[ia + 2];

            const ax =
              orientSign *
              0.5 *
              ((aby * acz - abz * acy) + (acy * adz - acz * ady));
            const ay =
              orientSign *
              0.5 *
              ((abz * acx - abx * acz) + (acz * adx - acx * adz));
            const az =
              orientSign *
              0.5 *
              ((abx * acy - aby * acx) + (acx * ady - acy * adx));

            // Clamp quad area gently to guard numerical stability on extreme drags
            const areaMag = Math.hypot(ax, ay, az);
            if (areaMag < 1e-5) continue;
            // Realistic hand-stuffing pressure zoning for multi-tube dolls:
            // - Slender branch tubes (ears / limbs) are plumply & roundly stuffed (~0.74x);
            // - Main joined chamber inflates ISOTROPICALLY in all 3 axes (plump round cheeks & smooth ear-to-head slope,
            //   never artificially squashed vertically into a flat shelf or double-lobed chin)!
            let zoneMult = 1.0;
            let xMult = 1.0, yMult = 1.0, zMult = 1.0;
            if (graph.hasBranchJoin) {
              const rdMeta = graph.rounds[rdIdx];
              const isBranchTube = Boolean(rdMeta?.branch && rdMeta.branch.branchId !== "main");
              const isJoinTransition = Boolean(rdMeta?.branch?.joinSourceRounds);
              if (isBranchTube) {
                zoneMult = 0.74;
              } else if (isJoinTransition) {
                zoneMult = 0.88;
              } else {
                xMult = 1.02;
                zMult = 1.04;
                yMult = 1.00;
              }
            }
            const baseScale = areaMag > 2.2 ? (pressure * 0.25 * 2.2) / areaMag : pressure * 0.25;
            const scale = baseScale * zoneMult;
            const fx = ax * scale * xMult, fy = ay * scale * yMult, fz = az * scale * zMult;

            pImp[ia] += fx; pImp[ia + 1] += fy; pImp[ia + 2] += fz;
            pImp[ib] += fx; pImp[ib + 1] += fy; pImp[ib + 2] += fz;
            pImp[ic] += fx; pImp[ic + 1] += fy; pImp[ic + 2] += fz;
            pImp[id] += fx; pImp[id + 1] += fy; pImp[id + 2] += fz;
            netFx += fx * 4; netFy += fy * 4; netFz += fz * 4;
          }

          // Watertight polar cap fans (R0 Magic Ring & R_last Ultimate Finish) so closed shells obey Divergence Theorem cleanly!
          const addCapPressure = (rIdx: number, capSign: number, mult = 1.0) => {
            const rg = roundRanges[rIdx];
            if (!rg || rg.count < 3) return;
            let pcx = 0, pcy = 0, pcz = 0;
            for (let k = 0; k < rg.count; k++) {
              const o = (rg.start + k) * 3;
              pcx += pos[o]; pcy += pos[o + 1]; pcz += pos[o + 2];
            }
            pcx /= rg.count; pcy /= rg.count; pcz /= rg.count;
            for (let k = 0; k < rg.count; k++) {
              const i0 = (rg.start + k) * 3;
              const i1 = (rg.start + ((k + 1) % rg.count)) * 3;
              const u0x = pos[i0] - pcx, u0y = pos[i0 + 1] - pcy, u0z = pos[i0 + 2] - pcz;
              const u1x = pos[i1] - pcx, u1y = pos[i1 + 1] - pcy, u1z = pos[i1 + 2] - pcz;
              const ax = capSign * 0.5 * (u0y * u1z - u0z * u1y);
              const ay = capSign * 0.5 * (u0z * u1x - u0x * u1z);
              const az = capSign * 0.5 * (u0x * u1y - u0y * u1x);
              const fx = ax * pressure * 0.5 * mult;
              const fy = ay * pressure * 0.5 * mult;
              const fz = az * pressure * 0.5 * mult;
              pImp[i0] += fx; pImp[i0 + 1] += fy; pImp[i0 + 2] += fz;
              pImp[i1] += fx; pImp[i1 + 1] += fy; pImp[i1 + 2] += fz;
              netFx += fx * 2; netFy += fy * 2; netFz += fz * 2;
            }
          };
          // Seal ALL Magic Ring top caps (R0 + every parallel branch start, plump & circular!)
          // Only skip sealing R0 for truly wide open lace rings (`>= 12ch`)!
          for (let rIdx = 0; rIdx < Math.min(limit, roundRanges.length); rIdx++) {
            if (rIdx === 0 || graph.rounds[rIdx]?.branch?.isBranchStart) {
              if ((graph.rounds[rIdx]?.chainRingSize ?? 0) >= 12) continue;
              const capMult = graph.hasBranchJoin && graph.rounds[rIdx]?.branch?.branchId !== "main" ? 0.92 : 1.0;
              addCapPressure(rIdx, -orientSign, capMult);
            }
          }
          if (isClosedStuffedDoll && this.closedBottomRound > 0) {
            addCapPressure(this.closedBottomRound, orientSign, 1.0);
          }

          const invAct = 1 / activeCount;
          const meanFx = netFx * invAct;
          const meanFy = netFy * invAct;
          const meanFz = netFz * invAct;
          for (let i = 0; i < n; i++) {
            if (nodes[i].round >= limit) continue;
            const o = i * 3;
            pos[o] += pImp[o] - meanFx;
            pos[o + 1] += pImp[o + 1] - meanFy;
            pos[o + 2] += pImp[o + 2] - meanFz;
          }
        }
      }

      // 2b. Waffle Post-Stitch Relief Force (FPDC +1 outward ribs, BPDC -1 recessed waffle pockets!)
      if (graph.mode === "round") {
        for (let r = 0; r < Math.min(limit, roundRanges.length); r++) {
          const range = roundRanges[r];
          const start = range.start;
          const count = range.count;
          if (count < 6) continue;
          let hasPostStitch = false;
          let rcx = 0, rcz = 0;
          for (let k = 0; k < count; k++) {
            const nd = nodes[start + k];
            if (nd.code === "FPDC" || nd.code === "BPDC") hasPostStitch = true;
            const o = (start + k) * 3;
            rcx += pos[o]; rcz += pos[o + 2];
          }
          if (!hasPostStitch) continue;
          rcx /= count; rcz /= count;

          // Compute mean radial wall radius of this waffle round
          let meanR = 0;
          for (let k = 0; k < count; k++) {
            const o = (start + k) * 3;
            meanR += Math.hypot(pos[o] - rcx, pos[o + 2] - rcz);
          }
          meanR /= count;

          // True Waffle Grid 3D Relief:
          // - Column k%3==0 (FPDC on even rounds + F stacked atop FPDC on odd rounds): UNBROKEN proud vertical rib (+0.48)!
          // - Columns k%3==1,2 (2F on even rounds + 2BPDC on odd rounds): RECESSED deep square waffle pocket (-0.36)!
          // Zero net radial shift across the round -> eliminates "Michelin tire horizontal rings"!
          for (let k = 0; k < count; k++) {
            const nd = nodes[start + k];
            let effectiveRelief = nd.postOffset;
            if (effectiveRelief === 0 && nd.parents.length > 0) {
              if (nodes[nd.parents[0]].postOffset > 0) {
                effectiveRelief = 1; // F stacked directly above FPDC continues the unbroken vertical rib
              } else {
                effectiveRelief = -1; // 2F sitting between FPDC ribs sits cleanly inside the waffle pocket
              }
            }
            const o = (start + k) * 3;
            const dx = pos[o] - rcx;
            const dz = pos[o + 2] - rcz;
            const rad = Math.hypot(dx, dz) + 1e-6;
            const targetR = meanR + (effectiveRelief > 0 ? 0.50 : -0.34);
            const delta = (targetR - rad) * 0.26;
            pos[o] += (dx / rad) * delta;
            pos[o + 2] += (dz / rad) * delta;
          }
        }
      }

      // 2c. Real Drawstring Cinch Physics (pulls drawstring round & rim inward -> pleated gathers!)
      if (graph.mode === "round" && dsRound >= 0 && dsRound < limit && drawstring > 0.01) {
        for (let r = dsRound; r < Math.min(limit, roundRanges.length); r++) {
          const range = roundRanges[r];
          const start = range.start;
          const count = range.count;
          if (count < 6) continue;
          let rcx = 0, rcz = 0;
          for (let k = 0; k < count; k++) {
            const o = (start + k) * 3;
            rcx += pos[o]; rcz += pos[o + 2];
          }
          rcx /= count; rcz /= count;

          const isTopCuff = r > dsRound;
          const baseCinchFrac = isTopCuff ? 0.56 : 0.62;
          const targetCenterR = Math.max(1.35, this.naturalWallRadius * (1 - drawstring * baseCinchFrac));
          const pleatCount = Math.max(6, Math.round(count / 6)); // 8 pleats around a 48-stitch pouch!
          const pleatAmp = drawstring * (isTopCuff ? 0.92 : 0.72);
          const cinchStrength = isTopCuff ? 0.14 : 0.22;

          for (let k = 0; k < count; k++) {
            const o = (start + k) * 3;
            const dx = pos[o] - rcx;
            const dz = pos[o + 2] - rcz;
            const rad = Math.hypot(dx, dz) + 1e-6;
            const angle = Math.atan2(-dz, dx);
            const targetR = Math.max(1.05, targetCenterR + Math.cos(angle * pleatCount) * pleatAmp);
            const corr = (targetR - rad) * cinchStrength;
            pos[o] += (dx / rad) * corr;
            pos[o + 2] += (dz / rad) * corr;
          }
        }
      }

      // 2d. Ultimate Finish Tight Bottom Close + Gentle Seated Bottom Flattening for Closed Dolls
      if (isClosedStuffedDoll && this.closedBottomRound >= 0 && this.closedBottomRound < limit) {
        const bRange = roundRanges[this.closedBottomRound];
        if (bRange && bRange.count >= 3) {
          let bcx = 0, bcy = 0, bcz = 0;
          for (let k = 0; k < bRange.count; k++) {
            const o = (bRange.start + k) * 3;
            bcx += pos[o]; bcy += pos[o + 1]; bcz += pos[o + 2];
          }
          bcx /= bRange.count; bcy /= bRange.count; bcz /= bRange.count;
          // Pull final closing stitches tightly toward bottom pole center (Ultimate Finish tail cinch!)
          for (let k = 0; k < bRange.count; k++) {
            const o = (bRange.start + k) * 3;
            const dx = pos[o] - bcx, dz = pos[o + 2] - bcz;
            const rad = Math.hypot(dx, dz) + 1e-6;
            const targetR = 0.16 * tension;
            if (rad > targetR) {
              const pull = (targetR - rad) * 0.78;
              pos[o] += (dx / rad) * pull;
              pos[o + 2] += (dz / rad) * pull;
            }
          }
          // Subtle natural bottom seating flattening ONLY for tall sitting dolls (skip abrupt-decrease round heads
          // like `18A` so a steep bottom closure never buckles inward into a double-lobed chin cleft!)
          const prevCloseCnt = roundRanges[Math.max(0, this.closedBottomRound - 2)]?.count ?? 0;
          const prevPrevCloseCnt = roundRanges[Math.max(0, this.closedBottomRound - 3)]?.count ?? prevCloseCnt;
          const hasSteepBottomDrop = prevPrevCloseCnt > 0 && prevCloseCnt < prevPrevCloseCnt * 0.62;
          if (stuffing > 0.2 && this.growDir === -1 && !hasSteepBottomDrop) {
            const seatStart = Math.max(0, this.closedBottomRound - 2);
            const seatRefRange = roundRanges[seatStart];
            if (seatRefRange && seatRefRange.count > 0) {
              let seatY = 0;
              for (let k = 0; k < seatRefRange.count; k++) seatY += pos[(seatRefRange.start + k) * 3 + 1];
              seatY /= seatRefRange.count;
              const floorY = seatY - 0.55 * tension;
              for (let r = seatStart; r <= this.closedBottomRound; r++) {
                const rg = roundRanges[r];
                for (let k = 0; k < rg.count; k++) {
                  const o = (rg.start + k) * 3;
                  if (pos[o + 1] < floorY) {
                    pos[o + 1] += (floorY - pos[o + 1]) * 0.22;
                  }
                }
              }
            }
          }
        }
      }

      // 3. Interactive Tug
      if (this.grabbedNode >= 0 && this.grabbedNode < n) {
        const go = this.grabbedNode * 3;
        pos[go] += (this.grabTarget[0] - pos[go]) * 0.64;
        pos[go + 1] += (this.grabTarget[1] - pos[go + 1]) * 0.64;
        pos[go + 2] += (this.grabTarget[2] - pos[go + 2]) * 0.64;
      }

      // 4. Formula 2 & 3: Real XPBD Orthotropic Yarn Compliance + Fung J-Curve Locking + Strain-Driven Poisson Coupling
      // Rest length L0 is NEVER artificially inflated; real stretch emerges strictly from Pressure P vs Yarn Tension T!
      const constraintPasses = useElasticXpbd ? 2 : 1;
      for (let pass = 0; pass < constraintPasses; pass++) {
        for (let eIdx = 0; eIdx < this.edges.length; eIdx++) {
          const e = this.edges[eIdx];
          if (nodes[e.a].round >= limit || nodes[e.b].round >= limit) continue;
          const oa = e.a * 3, ob = e.b * 3;
          const dx = pos[ob] - pos[oa];
          const dy = pos[ob + 1] - pos[oa + 1];
          const dz = pos[ob + 2] - pos[oa + 2];
          const dist = Math.hypot(dx, dy, dz) + 1e-6;

          const rA = nodes[e.a].round;
          const wScale = e.styleWidthScale ? scWidthScale : tension;
          // Formula 3: Poisson vertical shortening driven strictly by real measured tensile horizontal strain ε_w!
          const avgEpsW = useElasticXpbd
            ? Math.min(0.24, 0.5 * (this.nodeCourseStrain[e.a] + this.nodeCourseStrain[e.b]))
            : 0;
          const postPoisson = Math.max(0.84, 1 - mech.poissonRatio * avgEpsW);
          const hScale = heightScale * postPoisson;

          let rest: number;
          let k: number;
          if (e.kind === "course") {
            const inCinch = dsRound >= 0 && drawstring > 0.1 && rA >= dsRound;
            rest = e.rest * wScale * (inCinch ? 1 - drawstring * 0.22 : 1);
            const eps = (dist - rest) / rest;
            if (pass === 0 && !e.isClosingRing) {
              const posEps = Math.max(0, Math.min(0.32, eps));
              this.nodeCourseStrain[e.a] = this.nodeCourseStrain[e.a] * 0.78 + posEps * 0.22;
              this.nodeCourseStrain[e.b] = this.nodeCourseStrain[e.b] * 0.78 + posEps * 0.22;
            }
            if (e.isClosingRing) {
              k = 0.82;
            } else if (useElasticXpbd && eps > 0) {
              // XPBD compliance with Fung J-curve locking: soft initial loop borrow, stiff fiber lock at high strain!
              const alphaEff = courseAlpha0 / (1 + fungBeta * eps * eps);
              k = 1 / (2 + alphaEff);
            } else {
              k = 0.49;
            }
          } else if (e.kind === "post") {
            const latWScale = wScale * (1 + avgEpsW);
            rest = e.latOffset > 0
              ? Math.hypot(e.rest * hScale, e.latOffset * latWScale)
              : e.rest * hScale;
            const eps = (dist - rest) / rest;
            if (useElasticXpbd && eps > 0) {
              const alphaEff = (postAlpha0 + e.compliance * 4) / (1 + fungBeta * 1.4 * eps * eps);
              k = 1 / (2 + alphaEff);
            } else {
              k = 0.45 / (1 + e.compliance * 4);
            }
          } else {
            rest = Math.hypot(e.rest * wScale, e.restH * hScale);
            const eps = (dist - rest) / rest;
            k = useElasticXpbd && eps > 0 ? 0.14 / (1 + courseAlpha0 * 0.55) : 0.14;
          }

          const diff = (dist - rest) / dist;
          const corr = diff * k;
          pos[oa] += dx * corr; pos[oa + 1] += dy * corr; pos[oa + 2] += dz * corr;
          pos[ob] -= dx * corr; pos[ob + 1] -= dy * corr; pos[ob + 2] -= dz * corr;
        }
      }

      // 5. Continuous-Strand Inter-Yarn Tension Transfer
      if (strandCoupling > 0.01) {
        const transferK = strandCoupling * 0.19;
        for (let i = 0; i < n; i++) {
          if (nodes[i].round >= limit) continue;
          const adj = this.courseEdgesByNode[i];
          if (adj.length !== 2) continue;
          const eL = this.edges[adj[0]];
          const eR = this.edges[adj[1]];
          const leftId = eL.a === i ? eL.b : eL.a;
          const rightId = eR.a === i ? eR.b : eR.a;
          if (nodes[leftId].round >= limit || nodes[rightId].round >= limit) continue;

          const oi = i * 3, oL = leftId * 3, oR = rightId * 3;
          const dlx = pos[oL] - pos[oi], dly = pos[oL + 1] - pos[oi + 1], dlz = pos[oL + 2] - pos[oi + 2];
          const drx = pos[oR] - pos[oi], dry = pos[oR + 1] - pos[oi + 1], drz = pos[oR + 2] - pos[oi + 2];
          const lenL = Math.hypot(dlx, dly, dlz) + 1e-6;
          const lenR = Math.hypot(drx, dry, drz) + 1e-6;
          const restL = eL.rest * (eL.styleWidthScale ? scWidthScale : tension);
          const restR = eR.rest * (eR.styleWidthScale ? scWidthScale : tension);

          const strainDiff = (lenR - restR) / restR - (lenL - restL) / restL;
          if (Math.abs(strainDiff) > 0.004) {
            // Strictly Newton's 3rd Law balanced (+0.5 on center, -0.5 on pulled neighbor) so ZERO phantom spin torque is injected!
            const slip = Math.max(-0.18, Math.min(0.18, strainDiff * transferK)) * 0.5;
            if (slip > 0) {
              const ux = (drx / lenR) * slip, uy = (dry / lenR) * slip, uz = (drz / lenR) * slip;
              pos[oi] += ux; pos[oi + 1] += uy; pos[oi + 2] += uz;
              pos[oR] -= ux; pos[oR + 1] -= uy; pos[oR + 2] -= uz;
            } else {
              const sAbs = -slip;
              const ux = (dlx / lenL) * sAbs, uy = (dly / lenL) * sAbs, uz = (dlz / lenL) * sAbs;
              pos[oi] += ux; pos[oi + 1] += uy; pos[oi + 2] += uz;
              pos[oL] -= ux; pos[oL + 1] -= uy; pos[oL + 2] -= uz;
            }
          }
        }
      }

      // 6. BLO / FLO Off-Center Crease Hinge Torque (Newton's 3rd Law balanced)
      // - BLO (内半针, sign === 1): bends child sharply upright/inward from parent plane
      // - FLO (外半针, sign === -1): hinges child cleanly outward from parent round axis (shoulder flare / ruffle!)
      if (bloTorque > 0.02 && this.bloHinges.length > 0) {
        const hingeK = bloTorque * 0.22;
        for (let h = 0; h < this.bloHinges.length; h++) {
          const hg = this.bloHinges[h];
          if (nodes[hg.child].round >= limit) continue;
          const oc = hg.child * 3, op = hg.parent * 3, og = hg.grandParent * 3;
          const wx = pos[oc] - pos[op], wy = pos[oc + 1] - pos[op + 1], wz = pos[oc + 2] - pos[op + 2];
          const wLen = Math.hypot(wx, wy, wz) + 1e-6;

          if (hg.sign === -1 && graph.mode === "round") {
            const pRange = roundRanges[nodes[hg.parent].round];
            let pCx = 0, pCz = 0;
            if (pRange && pRange.count > 0) {
              for (let k = 0; k < pRange.count; k++) {
                const io = (pRange.start + k) * 3;
                pCx += pos[io]; pCz += pos[io + 2];
              }
              pCx /= pRange.count; pCz /= pRange.count;
            }
            const rdx = pos[op] - pCx;
            const rdz = pos[op + 2] - pCz;
            const rLen = Math.hypot(rdx, rdz) + 1e-6;
            const outX = rdx / rLen;
            const outZ = rdz / rLen;
            const curOut = (wx * outX + wz * outZ) / wLen;
            const targetOut = 0.72;
            const err = targetOut - curOut;
            if (err > 0.02) {
              const push = err * hingeK * wLen * 0.34;
              pos[oc] += outX * push;
              pos[oc + 2] += outZ * push;
              pos[op] -= outX * push;
              pos[op + 2] -= outZ * push;
            }
          } else {
            const fx = pos[op] - pos[og], fy = pos[op + 1] - pos[og + 1], fz = pos[op + 2] - pos[og + 2];
            const fLen = Math.hypot(fx, fy, fz) + 1e-6;
            const cosNow = (fx * wx + fy * wy + fz * wz) / (fLen * wLen);
            const targetCos = hg.sign === 1 ? 0.05 : 0.65;
            const err = cosNow - targetCos;

            if (Math.abs(err) > 0.02) {
              const radialPush = err * hingeK * wLen * 0.35;
              const liftPush = this.growDir * (hg.sign === 1 ? 1 : -0.25) * Math.abs(err) * hingeK * wLen * 0.24;
              pos[oc] -= (fx / fLen) * radialPush;
              pos[oc + 1] += liftPush;
              pos[oc + 2] -= (fz / fLen) * radialPush;
              pos[op] += (fx / fLen) * radialPush;
              pos[op + 1] -= liftPush;
              pos[op + 2] += (fz / fLen) * radialPush;
            }
          }
        }
      }

      // 7. Second-order Bending Elasticity + Rest-Curvature Fabric Firmness (`twoWay`) + Linear Smoothness
      const bendK = stiff * 0.15;
      const firmnessK = Math.pow(Math.max(0, Math.min(1, this.params.bendingStiffness)), 1.15) * 0.36;
      for (let bIdx = 0; bIdx < this.bendConstraints.length; bIdx++) {
        const bc = this.bendConstraints[bIdx];
        if (nodes[bc.a].round >= limit || nodes[bc.b].round >= limit) continue;
        const oa = bc.a * 3, ob = bc.b * 3;
        const dx = pos[ob] - pos[oa];
        const dy = pos[ob + 1] - pos[oa + 1];
        const dz = pos[ob + 2] - pos[oa + 2];
        const dist = Math.hypot(dx, dy, dz) + 1e-6;
        const avgEpsW = useElasticXpbd
          ? Math.min(0.24, 0.5 * (this.nodeCourseStrain[bc.a] + this.nodeCourseStrain[bc.b]))
          : 0;
        const wScale = bc.styleWidthScale ? scWidthScale : tension;
        const hScale = heightScale * Math.max(0.84, 1 - mech.poissonRatio * avgEpsW);
        const rest = bc.isCourse
          ? bc.rest * wScale * (1 + avgEpsW)
          : bc.latOffset > 0
          ? Math.hypot(bc.rest * hScale, bc.latOffset * wScale * (1 + avgEpsW))
          : bc.rest * hScale;
        if (bc.twoWay) {
          const corr = ((dist - rest) / dist) * firmnessK;
          pos[oa] += dx * corr; pos[oa + 1] += dy * corr; pos[oa + 2] += dz * corr;
          pos[ob] -= dx * corr; pos[ob + 1] -= dy * corr; pos[ob + 2] -= dz * corr;
        } else if (dist < rest) {
          const corr = ((dist - rest) / dist) * bendK;
          pos[oa] += dx * corr; pos[oa + 1] += dy * corr; pos[oa + 2] += dz * corr;
          pos[ob] -= dx * corr; pos[ob + 1] -= dy * corr; pos[ob + 2] -= dz * corr;
        }
      }

      const smoothK = stiff * 0.085;
      if (smoothK > 0.005) {
        for (let i = 0; i < n; i++) {
          const nd = nodes[i];
          if (nd.round >= limit || nd.loopMod !== "both" || nd.postOffset !== 0) continue;
          const nbrs = this.smoothNeighbors[i];
          if (nbrs.length < 3) continue;
          let my = 0, cnt = 0;
          for (let j = 0; j < nbrs.length; j++) {
            const nid = nbrs[j];
            if (nodes[nid].round >= limit) continue;
            my += pos[nid * 3 + 1];
            cnt++;
          }
          if (cnt >= 3) {
            const oi = i * 3;
            pos[oi + 1] += (my / cnt - pos[oi + 1]) * smoothK;
          }
        }
      }

      // 8. Zero-allocation 1D Segment-to-Segment Capsule Collision
      lastContacts = resolveYarnCapsuleCollisions(
        pos,
        this.capsules,
        limit,
        capsuleDiameter,
        0.26
      );

      // Re-lock multi-tube slip-stitch join seam pairs (`引拔相连`) after capsule repulsion
      // so interlocked seam stitches never get pried open into a gap between joined ears/legs!
      const activeSeamPairs = this.seamLockPairs;
      if (activeSeamPairs.length > 0) {
        const seamRest = this.baseHeight * 0.34 * tension;
        for (let sIdx = 0; sIdx < activeSeamPairs.length; sIdx++) {
          const seamU: number = activeSeamPairs[sIdx][0];
          const seamV: number = activeSeamPairs[sIdx][1];
          if (nodes[seamU].round >= limit || nodes[seamV].round >= limit) continue;
          const ou = seamU * 3;
          const ov = seamV * 3;
          const dx = pos[ov] - pos[ou];
          const dy = pos[ov + 1] - pos[ou + 1];
          const dz = pos[ov + 2] - pos[ou + 2];
          const d = Math.hypot(dx, dy, dz) + 1e-6;
          if (d > seamRest) {
            const corr = ((d - seamRest) / d) * 0.46;
            pos[ou] += dx * corr;
            pos[ou + 1] += dy * corr;
            pos[ou + 2] += dz * corr;
            pos[ov] -= dx * corr;
            pos[ov + 1] -= dy * corr;
            pos[ov + 2] -= dz * corr;
          }
        }
      }

      // 8b. Coupled Open-Bonnet Hood Cloth Physics + Two-Way d_min Clearance Contact (outer stretches, inner squeezes!)
      if (allowStuffing && this.hoodCloth.isActive() && limit >= roundRanges.length) {
        this.hoodCloth.stepCoupled(
          graph,
          pos,
          scWidthScale,
          heightScale,
          this.getHoodClearance(),
          stuffing,
          courseAlpha0,
          fastInit
        );
      }

      // 9. Exact zero-drift center-of-mass + zero-spin angular momentum pin when not dragged!
      const isAnyGrab = this.grabbedNode >= 0 || this.hoodCloth.isGrabbing();
      if (!fastInit && !isAnyGrab) {
        let ncx = 0, ncy = 0, ncz = 0;
        for (let i = 0; i < n; i++) {
          if (nodes[i].round >= limit) continue;
          const o = i * 3;
          ncx += pos[o]; ncy += pos[o + 1]; ncz += pos[o + 2];
        }
        ncx /= activeCount; ncy /= activeCount; ncz /= activeCount;
        for (let i = 0; i < n; i++) {
          if (nodes[i].round >= limit) continue;
          const o = i * 3;
          pos[o] -= ncx; pos[o + 1] -= ncy; pos[o + 2] -= ncz;
          prev[o] -= ncx; prev[o + 1] -= ncy; prev[o + 2] -= ncz;
        }
        this.hoodCloth.shiftAll(-ncx, -ncy, -ncz);

        // Remove any residual rigid-body net yaw rotation around Y axis so the doll NEVER spins on its own!
        let numYaw = 0;
        let denYaw = 0;
        for (let i = 0; i < n; i++) {
          if (nodes[i].round >= limit) continue;
          const o = i * 3;
          const px = prev[o], pz = prev[o + 2];
          const x = pos[o], z = pos[o + 2];
          numYaw += px * z - pz * x;
          denYaw += x * x + z * z;
        }
        if (denYaw > 1e-4) {
          const dTheta = Math.max(-0.08, Math.min(0.08, numYaw / denYaw));
          if (Math.abs(dTheta) > 1e-6) {
            const c = Math.cos(-dTheta);
            const s = Math.sin(-dTheta);
            // Rotate ONLY `pos` back (leaving `prev` fixed) to cleanly damp out rigid-body yaw angular velocity!
            for (let i = 0; i < n; i++) {
              if (nodes[i].round >= limit) continue;
              const o = i * 3;
              const x = pos[o], z = pos[o + 2];
              pos[o] = x * c - z * s;
              pos[o + 2] = x * s + z * c;
            }
          }
        }
      }
      // Track peak & mean per-step motion + viscous micro-tremor sleep for rock-solid stillness!
      let maxDelta = 0;
      let sumDelta = 0;
      for (let i = 0; i < n; i++) {
        if (nodes[i].round >= limit) continue;
        const o = i * 3;
        const d = Math.abs(pos[o] - prev[o]) + Math.abs(pos[o + 1] - prev[o + 1]) + Math.abs(pos[o + 2] - prev[o + 2]);
        if (d > maxDelta) maxDelta = d;
        sumDelta += d;
      }
      const meanDelta = activeCount > 0 ? sumDelta / activeCount : 0;
      const hoodQuiet = !this.hoodCloth.isActive() || this.hoodCloth.lastMaxDelta < 0.04;
      if (!fastInit && !isAnyGrab && maxDelta < 0.032 && meanDelta < 0.006 && hoodQuiet) {
        const settleBlend = 0.45;
        for (let i = 0; i < n; i++) {
          if (nodes[i].round >= limit) continue;
          const o = i * 3;
          prev[o] += (pos[o] - prev[o]) * settleBlend;
          prev[o + 1] += (pos[o + 1] - prev[o + 1]) * settleBlend;
          prev[o + 2] += (pos[o + 2] - prev[o + 2]) * settleBlend;
        }
        this.hoodCloth.dampMicroTremor(0.50);
      }
      this.lastMaxDelta = maxDelta;
      this.lastMeanDelta = meanDelta;
    }

    return lastContacts;
  }

  public recenter(): void {
    if (!this.graph) return;
    const nodes = this.graph.nodes;
    const n = nodes.length;
    const limit = this.activeRoundLimit;
    let cx = 0, cy = 0, cz = 0, cnt = 0;
    for (let i = 0; i < n; i++) {
      if (nodes[i].round >= limit) continue;
      const o = i * 3;
      cx += this.pos[o]; cy += this.pos[o + 1]; cz += this.pos[o + 2]; cnt++;
    }
    if (cnt === 0) return;
    cx /= cnt; cy /= cnt; cz /= cnt;
    for (let i = 0; i < n; i++) {
      const o = i * 3;
      this.pos[o] -= cx; this.pos[o + 1] -= cy; this.pos[o + 2] -= cz;
      this.prevPos[o] -= cx; this.prevPos[o + 1] -= cy; this.prevPos[o + 2] -= cz;
    }
    this.hoodCloth.shiftAll(-cx, -cy, -cz);
  }

  private diagnoseShape(): ShapeDiagnosis {
    if (!this.graph || this.activeRoundLimit === 0) {
      return { verdict: "flat", cupDepth: 0, rimWaveAmp: 0, outerDiameter: 0 };
    }
    if (this.graph.mode === "flat") {
      return { verdict: "swatch", cupDepth: 0, rimWaveAmp: 0, outerDiameter: 0 };
    }

    const pos = this.pos;
    const r0 = this.graph.roundRanges[0];
    const rLast = this.graph.roundRanges[this.activeRoundLimit - 1];
    if (!r0 || !rLast || r0.count === 0 || rLast.count === 0) {
      return { verdict: "flat", cupDepth: 0, rimWaveAmp: 0, outerDiameter: 0 };
    }

    let yCenter = 0;
    for (let k = 0; k < r0.count; k++) yCenter += pos[(r0.start + k) * 3 + 1];
    yCenter /= r0.count;

    let yRimMean = 0, cx = 0, cz = 0;
    for (let k = 0; k < rLast.count; k++) {
      const o = (rLast.start + k) * 3;
      cx += pos[o]; yRimMean += pos[o + 1]; cz += pos[o + 2];
    }
    cx /= rLast.count; yRimMean /= rLast.count; cz /= rLast.count;

    let maxYDev = 0, avgR = 0;
    for (let k = 0; k < rLast.count; k++) {
      const o = (rLast.start + k) * 3;
      const dev = Math.abs(pos[o + 1] - yRimMean);
      if (dev > maxYDev) maxYDev = dev;
      avgR += Math.hypot(pos[o] - cx, pos[o + 2] - cz);
    }
    avgR /= rLast.count;

    const cupDepth = Math.abs(yRimMean - yCenter);
    const rimWaveAmp = maxYDev;
    const outerDiameter = avgR * 2;

    if (
      this.graph.drawstringRound >= 0 &&
      this.activeRoundLimit > this.graph.drawstringRound &&
      this.params.drawstring > 0.15
    ) {
      return { verdict: "pouch", cupDepth, rimWaveAmp, outerDiameter };
    }

    let maxMidCount = 0;
    for (let r = 0; r < this.activeRoundLimit - 1; r++) {
      if (this.graph.roundRanges[r].count > maxMidCount) {
        maxMidCount = this.graph.roundRanges[r].count;
      }
    }
    if (maxMidCount > 0 && rLast.count < maxMidCount * 0.7) {
      return { verdict: "closed3d", cupDepth, rimWaveAmp, outerDiameter };
    }

    const ruffleThresh = Math.max(0.68, outerDiameter * 0.055);
    const cupThresh = Math.max(0.75, outerDiameter * 0.06);
    if (rimWaveAmp > ruffleThresh && rimWaveAmp >= cupDepth * 0.52) {
      return { verdict: "ruffling", cupDepth, rimWaveAmp, outerDiameter };
    }
    if (cupDepth > cupThresh) {
      return { verdict: "cupping", cupDepth, rimWaveAmp, outerDiameter };
    }
    return { verdict: "flat", cupDepth, rimWaveAmp, outerDiameter };
  }

  private computeDiagnostics(contacts: number, ms: number): void {
    if (!this.graph) return;
    const nodes = this.graph.nodes;
    const n = nodes.length;
    const limit = this.activeRoundLimit;
    const mech = getStyleMechanics(this.params.yarnStyle);
    const scWidthScale = mech.widthRatio * this.params.tension;
    const heightScale = this.params.tension;
    const pos = this.pos;

    this.strain.fill(0);
    this.gapRisk.fill(0);

    for (let eIdx = 0; eIdx < this.edges.length; eIdx++) {
      const e = this.edges[eIdx];
      if (e.kind === "shear" || e.isClosingRing) continue;
      if (nodes[e.a].round >= limit || nodes[e.b].round >= limit) continue;
      const oa = e.a * 3, ob = e.b * 3;
      const dist = Math.hypot(pos[ob] - pos[oa], pos[ob + 1] - pos[oa + 1], pos[ob + 2] - pos[oa + 2]);
      const wScale = e.styleWidthScale ? scWidthScale : this.params.tension;
      const rest =
        e.kind === "course"
          ? e.rest * wScale
          : e.latOffset > 0
          ? Math.hypot(e.rest * heightScale, e.latOffset * wScale)
          : e.rest * heightScale;
      const s = (dist - rest) / rest;
      if (Math.abs(s) > Math.abs(this.strain[e.a])) this.strain[e.a] = s;
      if (Math.abs(s) > Math.abs(this.strain[e.b])) this.strain[e.b] = s;

      const coverage = rest * Math.max(0.85, this.params.yarnPlumpness) * 1.16;
      if (dist > coverage) {
        const risk = Math.min(1, (dist - coverage) / (rest * 0.35));
        if (risk > this.gapRisk[e.a]) this.gapRisk[e.a] = risk;
        if (risk > this.gapRisk[e.b]) this.gapRisk[e.b] = risk;
      }
    }

    let activeNodes = 0, peakStrain = 0, sumAbs = 0, gapRiskCount = 0;
    for (let i = 0; i < n; i++) {
      if (nodes[i].round >= limit) continue;
      activeNodes++;
      const a = Math.abs(this.strain[i]);
      if (a > peakStrain) peakStrain = a;
      sumAbs += a;
      if (this.gapRisk[i] > 0.25) gapRiskCount++;
    }

    const hoodSettled =
      !this.hoodCloth.isActive() ||
      (!this.hoodCloth.isGrabbing() && this.hoodCloth.lastMaxDelta < 0.016);

    this.lastTelemetry = {
      activeNodes,
      peakStrain,
      meanStrain: activeNodes > 0 ? sumAbs / activeNodes : 0,
      gapRiskCount,
      capsuleContacts: contacts,
      iterationMs: ms,
      converged:
        hoodSettled &&
        (this.lastMaxDelta < 0.008 || (this.lastMeanDelta < 0.0018 && this.lastMaxDelta < 0.024)),
      shape: this.diagnoseShape()
    };
  }

  public getNodePosition(id: number): [number, number, number] {
    const o = id * 3;
    return [this.pos[o], this.pos[o + 1], this.pos[o + 2]];
  }

  public getNodeCount(): number {
    return this.graph ? this.graph.nodes.length : 0;
  }

  public getNode(id: number): StitchNode | undefined {
    return this.graph?.nodes[id];
  }
}
