import * as THREE from "three";
import type { TopologyGraph } from "../core/types";

export interface ShellLayerInput {
  label: string;
  graph: TopologyGraph;
  positions: Float32Array<ArrayBufferLike>;
  outerThickness: number;
  closedEndCaps?: boolean;
}

export interface ShellHit {
  point: THREE.Vector3;
  normal: THREE.Vector3;
  signedDist: number;
  distance: number;
  layerLabel: string;
}

export interface ShellProjectionResult {
  point: THREE.Vector3;
  normal: THREE.Vector3;
  penetrated: boolean;
  signedDist: number;
  layerLabel: string;
}

export interface RigidPartSeatResult {
  position: THREE.Vector3;
  normal: THREE.Vector3;
  layerLabel: string;
}

export interface CollisionShell {
  readonly triangleCount: number;
  readonly layers: string[];
  queryNearest(point: THREE.Vector3, filterLabels?: ReadonlySet<string>): ShellHit | null;
  projectOutside(
    point: THREE.Vector3,
    childInnerThickness: number,
    pressEps?: number,
    filterLabels?: ReadonlySet<string>
  ): ShellProjectionResult | null;
  seatRigidPart(
    approxPos: THREE.Vector3,
    childBackThickness: number,
    pressEps?: number,
    filterLabels?: ReadonlySet<string>
  ): RigidPartSeatResult | null;
}

export function computeContactClearance(
  parentOuterThickness: number,
  childInnerThickness: number,
  pressEps = 0.03
): number {
  return Math.max(0.02, parentOuterThickness + childInnerThickness - pressEps);
}

// Voronoi feature tags returned by Ericson closest-point-on-triangle test
const FEAT_FACE = 0;
const FEAT_V0 = 1;
const FEAT_V1 = 2;
const FEAT_V2 = 3;
const FEAT_E01 = 4;
const FEAT_E12 = 5;
const FEAT_E20 = 6;

const EPS_AREA_SQ = 1e-12;
const DEFAULT_SLICE_HEIGHT = 1.0;

interface InternalLayerHit {
  qx: number;
  qy: number;
  qz: number;
  nx: number;
  ny: number;
  nz: number;
  signedDist: number;
  distance: number;
  distSq: number;
  onOpenBoundary: boolean;
  layerIndex: number;
  layerLabel: string;
}

interface CompiledLayer {
  readonly label: string;
  readonly outerThickness: number;
  readonly isClosed: boolean;
  readonly triCount: number;
  // Packed vertex positions per triangle: 9 floats (ax,ay,az, bx,by,bz, cx,cy,cz)
  readonly triV: Float32Array;
  // Packed unit face normal per triangle: 3 floats (nx,ny,nz)
  readonly triN: Float32Array;
  // Packed smooth outward vertex normals per triangle: 9 floats (v0n, v1n, v2n)
  readonly triVN: Float32Array;
  // Packed triangle AABB: 6 floats (minX, maxX, minY, maxY, minZ, maxZ)
  readonly triBBox: Float32Array;
  // Bitmask per triangle: bits 0..2 = open boundary edges (E01, E12, E20); bits 3..5 = open boundary vertices (V0, V1, V2)
  readonly triBoundaryMask: Uint8Array;
  // Y-slice spatial acceleration index (CSR-style flat typed arrays)
  readonly minY: number;
  readonly sliceH: number;
  readonly invSliceH: number;
  readonly numSlices: number;
  readonly sliceOffsets: Int32Array;
  readonly sliceTris: Int32Array;
  // Reusable per-layer deduplication stamp buffer (zero allocation per query)
  readonly visitStamp: Uint32Array;
  stampCounter: number;
}

// Zero-allocation scratch result for Ericson point-to-triangle closest point
const PT_TRI = {
  qx: 0,
  qy: 0,
  qz: 0,
  distSq: 0,
  feature: FEAT_FACE
};

/**
 * Christer Ericson, Real-Time Collision Detection §5.1.5:
 * Exact closest point on triangle (A, B, C) to query point P.
 * Zero heap allocations; writes directly into module scratch PT_TRI.
 */
function closestPointOnTriangle(
  px: number, py: number, pz: number,
  ax: number, ay: number, az: number,
  bx: number, by: number, bz: number,
  cx: number, cy: number, cz: number
): void {
  const abx = bx - ax, aby = by - ay, abz = bz - az;
  const acx = cx - ax, acy = cy - ay, acz = cz - az;
  const apx = px - ax, apy = py - ay, apz = pz - az;

  const d1 = abx * apx + aby * apy + abz * apz;
  const d2 = acx * apx + acy * apy + acz * apz;
  if (d1 <= 0 && d2 <= 0) {
    PT_TRI.qx = ax; PT_TRI.qy = ay; PT_TRI.qz = az;
    const dx = px - ax, dy = py - ay, dz = pz - az;
    PT_TRI.distSq = dx * dx + dy * dy + dz * dz;
    PT_TRI.feature = FEAT_V0;
    return;
  }

  const bpx = px - bx, bpy = py - by, bpz = pz - bz;
  const d3 = abx * bpx + aby * bpy + abz * bpz;
  const d4 = acx * bpx + acy * bpy + acz * bpz;
  if (d3 >= 0 && d4 <= d3) {
    PT_TRI.qx = bx; PT_TRI.qy = by; PT_TRI.qz = bz;
    const dx = px - bx, dy = py - by, dz = pz - bz;
    PT_TRI.distSq = dx * dx + dy * dy + dz * dz;
    PT_TRI.feature = FEAT_V1;
    return;
  }

  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    const denom = d1 - d3;
    const v = denom > 1e-12 ? d1 / denom : 0;
    const qx = ax + v * abx;
    const qy = ay + v * aby;
    const qz = az + v * abz;
    PT_TRI.qx = qx; PT_TRI.qy = qy; PT_TRI.qz = qz;
    const dx = px - qx, dy = py - qy, dz = pz - qz;
    PT_TRI.distSq = dx * dx + dy * dy + dz * dz;
    PT_TRI.feature = FEAT_E01;
    return;
  }

  const cpx = px - cx, cpy = py - cy, cpz = pz - cz;
  const d5 = abx * cpx + aby * cpy + abz * cpz;
  const d6 = acx * cpx + acy * cpy + acz * cpz;
  if (d6 >= 0 && d5 <= d6) {
    PT_TRI.qx = cx; PT_TRI.qy = cy; PT_TRI.qz = cz;
    const dx = px - cx, dy = py - cy, dz = pz - cz;
    PT_TRI.distSq = dx * dx + dy * dy + dz * dz;
    PT_TRI.feature = FEAT_V2;
    return;
  }

  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
    const denom = d2 - d6;
    const w = denom > 1e-12 ? d2 / denom : 0;
    const qx = ax + w * acx;
    const qy = ay + w * acy;
    const qz = az + w * acz;
    PT_TRI.qx = qx; PT_TRI.qy = qy; PT_TRI.qz = qz;
    const dx = px - qx, dy = py - qy, dz = pz - qz;
    PT_TRI.distSq = dx * dx + dy * dy + dz * dz;
    PT_TRI.feature = FEAT_E20;
    return;
  }

  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
    const d43 = d4 - d3;
    const denom = d43 + (d5 - d6);
    const w = denom > 1e-12 ? d43 / denom : 0;
    const qx = bx + w * (cx - bx);
    const qy = by + w * (cy - by);
    const qz = bz + w * (cz - bz);
    PT_TRI.qx = qx; PT_TRI.qy = qy; PT_TRI.qz = qz;
    const dx = px - qx, dy = py - qy, dz = pz - qz;
    PT_TRI.distSq = dx * dx + dy * dy + dz * dz;
    PT_TRI.feature = FEAT_E12;
    return;
  }

  const sum = va + vb + vc;
  const invSum = sum > 1e-15 ? 1 / sum : 0;
  const v = vb * invSum;
  const w = vc * invSum;
  const qx = ax + abx * v + acx * w;
  const qy = ay + aby * v + acy * w;
  const qz = az + abz * v + acz * w;
  PT_TRI.qx = qx; PT_TRI.qy = qy; PT_TRI.qz = qz;
  const dx = px - qx, dy = py - qy, dz = pz - qz;
  PT_TRI.distSq = dx * dx + dy * dy + dz * dz;
  PT_TRI.feature = FEAT_FACE;
}

function distSq3(pos: Float32Array<ArrayBufferLike>, a: number, b: number): number {
  const oa = a * 3;
  const ob = b * 3;
  const dx = pos[oa] - pos[ob];
  const dy = pos[oa + 1] - pos[ob + 1];
  const dz = pos[oa + 2] - pos[ob + 2];
  return dx * dx + dy * dy + dz * dz;
}

function classifyRoundOpenness(
  graph: TopologyGraph,
  pos: Float32Array<ArrayBufferLike>
): boolean[] {
  const totalR = graph.roundRanges.length;
  const isOpen = new Array<boolean>(totalR).fill(false);

  if (graph.mode === "flat") {
    isOpen.fill(true);
    return isOpen;
  }

  let seenTurnedPartial = false;
  for (let r = 0; r < totalR; r++) {
    const rg = graph.roundRanges[r];
    if (graph.rounds[r]?.isTurnedPartial) {
      seenTurnedPartial = true;
    }
    if (seenTurnedPartial || rg.count < 3) {
      isOpen[r] = true;
      continue;
    }

    // Geometric safeguard: detect an open arc even if isTurnedPartial metadata was omitted
    if (rg.count >= 4) {
      const adjDists: number[] = [];
      for (let k = 0; k < rg.count - 1; k++) {
        adjDists.push(Math.sqrt(distSq3(pos, rg.start + k, rg.start + k + 1)));
      }
      adjDists.sort((a, b) => a - b);
      const medAdj = adjDists[Math.floor(adjDists.length * 0.5)];
      const wrapDist = Math.sqrt(distSq3(pos, rg.start + rg.count - 1, rg.start));
      if (medAdj > 1e-5 && wrapDist > medAdj * 2.4) {
        isOpen[r] = true;
      }
    }
  }

  return isOpen;
}

function findClosestIndexInList(
  pos: Float32Array<ArrayBufferLike>,
  targetId: number,
  candidates: number[]
): number {
  let bestIdx = 0;
  let bestD2 = Infinity;
  for (let i = 0; i < candidates.length; i++) {
    const d2 = distSq3(pos, targetId, candidates[i]);
    if (d2 < bestD2) {
      bestD2 = d2;
      bestIdx = i;
    }
  }
  return bestIdx;
}

/**
 * Zips two open ordered vertex chains aSeq[0..nA-1] and bSeq[0..nB-1] into a
 * manifold triangle strip with consistent winding:
 * - boundary on A runs forward (a[i] -> a[i+1])
 * - boundary on B runs backward (b[j+1] -> b[j])
 */
function emitOpenStrip(
  pos: Float32Array<ArrayBufferLike>,
  aSeq: number[],
  bSeq: number[],
  outTris: number[]
): void {
  const nA = aSeq.length;
  const nB = bSeq.length;
  if (nA === 0 || nB === 0) return;

  if (nA === 1 && nB >= 2) {
    for (let j = 0; j < nB - 1; j++) {
      outTris.push(aSeq[0], bSeq[j + 1], bSeq[j]);
    }
    return;
  }
  if (nB === 1 && nA >= 2) {
    for (let i = 0; i < nA - 1; i++) {
      outTris.push(aSeq[i], aSeq[i + 1], bSeq[0]);
    }
    return;
  }
  if (nA < 2 || nB < 2) return;

  const endA = nA - 1;
  const endB = nB - 1;
  const maxLag = Math.max(0.28, 2.2 / Math.max(1, Math.min(endA, endB)));

  let i = 0;
  let j = 0;
  while (i < endA || j < endB) {
    let advanceA: boolean;
    if (i >= endA) {
      advanceA = false;
    } else if (j >= endB) {
      advanceA = true;
    } else {
      const progA = i / endA;
      const progB = j / endB;
      if (progA - progB > maxLag) {
        advanceA = false;
      } else if (progB - progA > maxLag) {
        advanceA = true;
      } else {
        const dAdvA = distSq3(pos, aSeq[i + 1], bSeq[j]);
        const dAdvB = distSq3(pos, aSeq[i], bSeq[j + 1]);
        advanceA = dAdvA <= dAdvB;
      }
    }

    if (advanceA) {
      outTris.push(aSeq[i], aSeq[i + 1], bSeq[j]);
      i++;
    } else {
      outTris.push(aSeq[i], bSeq[j + 1], bSeq[j]);
      j++;
    }
  }
}

/**
 * Zips two closed cyclic vertex rings aRing[0..nA-1] and bRing[0..nB-1] into a
 * watertight manifold ring strip. Returns the canonical aligned ordering of ring B
 * so subsequent strips maintain 100% consistent manifold winding.
 */
function emitClosedRingStrip(
  pos: Float32Array<ArrayBufferLike>,
  aRing: number[],
  bRingRaw: number[],
  outTris: number[]
): number[] {
  const nA = aRing.length;
  const nB = bRingRaw.length;
  if (nA < 2 || nB < 2) return bRingRaw;

  const bStartRaw = findClosestIndexInList(pos, aRing[0], bRingRaw);

  // Check whether bRingRaw circulates in the same direction as aRing
  const samples = Math.min(6, nA, nB);
  let fwdScore = 0;
  let bwdScore = 0;
  for (let s = 1; s < samples; s++) {
    const aIdx = Math.floor((s * nA) / samples) % nA;
    const stepB = Math.floor((s * nB) / samples);
    const bFwd = (bStartRaw + stepB) % nB;
    const bBwd = (((bStartRaw - stepB) % nB) + nB) % nB;
    fwdScore += distSq3(pos, aRing[aIdx], bRingRaw[bFwd]);
    bwdScore += distSq3(pos, aRing[aIdx], bRingRaw[bBwd]);
  }

  const bRing = bwdScore < fwdScore * 0.85 ? [...bRingRaw].reverse() : bRingRaw;
  const bStart = findClosestIndexInList(pos, aRing[0], bRing);

  const aSeq = new Array<number>(nA + 1);
  for (let i = 0; i <= nA; i++) aSeq[i] = aRing[i % nA];

  const bSeq = new Array<number>(nB + 1);
  for (let j = 0; j <= nB; j++) bSeq[j] = bRing[(bStart + j) % nB];

  emitOpenStrip(pos, aSeq, bSeq, outTris);
  return bRing;
}

/**
 * Transitions from a closed ring A to an open partial row B covering a contiguous arc of A,
 * leaving the unworked open gap completely unbridged. Returns canonical ordering of B.
 */
function emitClosedToOpenStrip(
  pos: Float32Array<ArrayBufferLike>,
  aRing: number[],
  bOpenRaw: number[],
  outTris: number[]
): number[] {
  const nA = aRing.length;
  const nB = bOpenRaw.length;
  if (nA < 3 || nB < 2) return bOpenRaw;

  const aStart = findClosestIndexInList(pos, bOpenRaw[0], aRing);
  const aEnd = findClosestIndexInList(pos, bOpenRaw[nB - 1], aRing);

  let lenFwd = (aEnd - aStart + nA) % nA;
  let lenBwd = (aStart - aEnd + nA) % nA;

  if (lenFwd === 0) {
    // Open arc nearly wraps a full circle: inspect second vertex to decide direction
    const dNext = distSq3(pos, bOpenRaw[1], aRing[(aStart + 1) % nA]);
    const dPrev = distSq3(pos, bOpenRaw[1], aRing[(aStart - 1 + nA) % nA]);
    if (dNext <= dPrev) {
      lenFwd = nA - 1;
      lenBwd = 1;
    } else {
      lenFwd = 1;
      lenBwd = nA - 1;
    }
  }

  const probes = [0.25, 0.5, 0.75];
  let scoreFwd = 0;
  let scoreBwd = 0;
  for (const frac of probes) {
    const bId = bOpenRaw[Math.round(frac * (nB - 1))];
    const aFwdId = aRing[(aStart + Math.round(frac * lenFwd)) % nA];
    const aBwdId = aRing[(((aStart - Math.round(frac * lenBwd)) % nA) + nA) % nA];
    scoreFwd += distSq3(pos, bId, aFwdId);
    scoreBwd += distSq3(pos, bId, aBwdId);
  }

  if (scoreFwd <= scoreBwd) {
    const aSub = new Array<number>(lenFwd + 1);
    for (let t = 0; t <= lenFwd; t++) aSub[t] = aRing[(aStart + t) % nA];
    emitOpenStrip(pos, aSub, bOpenRaw, outTris);
    return bOpenRaw;
  } else {
    // Reverse B so the strip walks forward along A's canonical winding!
    const bAligned = [...bOpenRaw].reverse();
    const aSub = new Array<number>(lenBwd + 1);
    for (let t = 0; t <= lenBwd; t++) aSub[t] = aRing[(aEnd + t) % nA];
    emitOpenStrip(pos, aSub, bAligned, outTris);
    return bAligned;
  }
}

/**
 * Transitions from an open partial row A into a closed ring B.
 * Returns canonical ordering of B aligned with A's direction.
 */
function emitOpenToClosedStrip(
  pos: Float32Array<ArrayBufferLike>,
  aOpen: number[],
  bRingRaw: number[],
  outTris: number[]
): number[] {
  const nA = aOpen.length;
  const nB = bRingRaw.length;
  if (nA < 2 || nB < 3) return bRingRaw;

  const bStart = findClosestIndexInList(pos, aOpen[0], bRingRaw);
  const bEnd = findClosestIndexInList(pos, aOpen[nA - 1], bRingRaw);

  let lenFwd = (bEnd - bStart + nB) % nB;
  let lenBwd = (bStart - bEnd + nB) % nB;

  if (lenFwd === 0) {
    const dNext = distSq3(pos, aOpen[1], bRingRaw[(bStart + 1) % nB]);
    const dPrev = distSq3(pos, aOpen[1], bRingRaw[(bStart - 1 + nB) % nB]);
    if (dNext <= dPrev) {
      lenFwd = nB - 1;
      lenBwd = 1;
    } else {
      lenFwd = 1;
      lenBwd = nB - 1;
    }
  }

  const probes = [0.25, 0.5, 0.75];
  let scoreFwd = 0;
  let scoreBwd = 0;
  for (const frac of probes) {
    const aId = aOpen[Math.round(frac * (nA - 1))];
    const bFwdId = bRingRaw[(bStart + Math.round(frac * lenFwd)) % nB];
    const bBwdId = bRingRaw[(((bStart - Math.round(frac * lenBwd)) % nB) + nB) % nB];
    scoreFwd += distSq3(pos, aId, bFwdId);
    scoreBwd += distSq3(pos, aId, bBwdId);
  }

  if (scoreFwd <= scoreBwd) {
    const bSub = new Array<number>(lenFwd + 1);
    for (let t = 0; t <= lenFwd; t++) bSub[t] = bRingRaw[(bStart + t) % nB];
    emitOpenStrip(pos, aOpen, bSub, outTris);
    return bRingRaw;
  } else {
    const bAligned = [...bRingRaw].reverse();
    const bSub = new Array<number>(lenBwd + 1);
    for (let t = 0; t <= lenBwd; t++) {
      bSub[t] = bRingRaw[(((bStart - t) % nB) + nB) % nB];
    }
    emitOpenStrip(pos, aOpen, bSub, outTris);
    return bAligned;
  }
}

function compileLayer(input: ShellLayerInput): CompiledLayer | null {
  const { graph, positions, label } = input;
  const outerThickness = Math.max(0, input.outerThickness);
  const closedEndCaps = Boolean(input.closedEndCaps);
  const nodeCount = graph.nodes.length;

  if (nodeCount < 3 || positions.length < nodeCount * 3 || graph.roundRanges.length === 0) {
    return null;
  }

  const isOpenFlags = classifyRoundOpenness(graph, positions);

  // Collect non-empty main rounds (skip decorative secondary surface edge trim rounds!)
  const activeRounds: Array<{ roundIndex: number; verts: number[]; isOpen: boolean }> = [];
  for (let r = 0; r < graph.roundRanges.length; r++) {
    if (graph.rounds[r]?.surfaceAttachRound !== undefined) continue;
    const rg = graph.roundRanges[r];
    if (rg.count <= 0) continue;
    const verts = new Array<number>(rg.count);
    for (let k = 0; k < rg.count; k++) verts[k] = rg.start + k;
    activeRounds.push({ roundIndex: r, verts, isOpen: isOpenFlags[r] });
  }

  if (activeRounds.length === 0) return null;

  const rawTris: number[] = [];
  const alignedRounds: Array<{ roundIndex: number; verts: number[]; isOpen: boolean }> = [activeRounds[0]];

  for (let r = 0; r < activeRounds.length - 1; r++) {
    const prev = alignedRounds[r];
    const nextRaw = activeRounds[r + 1];

    if (graph.rounds[nextRaw.roundIndex]?.branch?.isBranchStart) {
      alignedRounds.push({ roundIndex: nextRaw.roundIndex, verts: nextRaw.verts, isOpen: nextRaw.isOpen });
      continue;
    }

    const joinParents = graph.joinOrderedParents?.[nextRaw.roundIndex];
    if (joinParents && joinParents.length >= 3 && !nextRaw.isOpen) {
      // joinOrderedParents is already in exact 1-to-1 topological parent order
      // matching nextRaw.verts; zip directly to prevent geometric reverse heuristics
      // from ever flipping winding on joined branch rims.
      const aSeq = [...joinParents, joinParents[0]];
      const bSeq = [...nextRaw.verts, nextRaw.verts[0]];
      emitOpenStrip(positions, aSeq, bSeq, rawTris);
      alignedRounds.push({ roundIndex: nextRaw.roundIndex, verts: nextRaw.verts, isOpen: false });
      continue;
    }

    if (!prev.isOpen && !nextRaw.isOpen) {
      const nextAligned = emitClosedRingStrip(positions, prev.verts, nextRaw.verts, rawTris);
      alignedRounds.push({ roundIndex: nextRaw.roundIndex, verts: nextAligned, isOpen: false });
    } else if (prev.isOpen && nextRaw.isOpen) {
      // Align open row direction to prevent bowties on alternating flat/turned rows
      const a = prev.verts;
      const b = nextRaw.verts;
      const sameDist =
        distSq3(positions, a[0], b[0]) +
        distSq3(positions, a[a.length - 1], b[b.length - 1]);
      const flipDist =
        distSq3(positions, a[0], b[b.length - 1]) +
        distSq3(positions, a[a.length - 1], b[0]);
      const bAligned = flipDist < sameDist ? [...b].reverse() : b;
      emitOpenStrip(positions, a, bAligned, rawTris);
      alignedRounds.push({ roundIndex: nextRaw.roundIndex, verts: bAligned, isOpen: true });
    } else if (!prev.isOpen && nextRaw.isOpen) {
      const bAligned = emitClosedToOpenStrip(positions, prev.verts, nextRaw.verts, rawTris);
      alignedRounds.push({ roundIndex: nextRaw.roundIndex, verts: bAligned, isOpen: true });
    } else {
      const bAligned = emitOpenToClosedStrip(positions, prev.verts, nextRaw.verts, rawTris);
      alignedRounds.push({ roundIndex: nextRaw.roundIndex, verts: bAligned, isOpen: false });
    }
  }

  // Optional polar end caps on closed start/end rings
  const extraVertCoords: number[] = [];
  const firstRound = alignedRounds[0];
  const lastRound = alignedRounds[alignedRounds.length - 1];
  const allRoundsClosed = alignedRounds.every((rd) => !rd.isOpen);

  const computeRingCentroid = (verts: number[]): [number, number, number] => {
    let cx = 0, cy = 0, cz = 0;
    for (let i = 0; i < verts.length; i++) {
      const o = verts[i] * 3;
      cx += positions[o];
      cy += positions[o + 1];
      cz += positions[o + 2];
    }
    const inv = 1 / Math.max(1, verts.length);
    return [cx * inv, cy * inv, cz * inv];
  };

  let maxRoundCount = 0;
  for (let r = 0; r < alignedRounds.length; r++) {
    if (alignedRounds[r].verts.length > maxRoundCount) {
      maxRoundCount = alignedRounds[r].verts.length;
    }
  }

  let startCapCenterIdx = -1;
  let endCapCenterIdx = -1;

  // Always cap closed start ring when closedEndCaps is true, OR when R0 is a closed
  // magic-ring origin (small closed starting ring radiating into wider rounds, e.g. caps/pouches/discs).
  const isMagicRingStart =
    alignedRounds.length > 1 &&
    !firstRound.isOpen &&
    (graph.rounds[firstRound.roundIndex]?.chainRingSize ?? 0) < 12 &&
    firstRound.verts.length >= 3 &&
    firstRound.verts.length <= 14 &&
    firstRound.verts.length <= maxRoundCount * 0.55;

  if (
    !firstRound.isOpen &&
    (graph.rounds[firstRound.roundIndex]?.chainRingSize ?? 0) < 12 &&
    firstRound.verts.length >= 3 &&
    (closedEndCaps || isMagicRingStart)
  ) {
    for (let idx = 0; idx < alignedRounds.length; idx++) {
      const rd = alignedRounds[idx];
      if (idx !== 0 && !graph.rounds[rd.roundIndex]?.branch?.isBranchStart) continue;
      if (rd.isOpen || rd.verts.length < 3) continue;
      const centerIdx = nodeCount + extraVertCoords.length / 3;
      if (idx === 0) startCapCenterIdx = centerIdx;
      const [cx, cy, cz] = computeRingCentroid(rd.verts);
      extraVertCoords.push(cx, cy, cz);
      const v = rd.verts;
      for (let k = 0; k < v.length; k++) {
        rawTris.push(centerIdx, v[(k + 1) % v.length], v[k]);
      }
    }
  }

  if (
    closedEndCaps &&
    alignedRounds.length > 1 &&
    !lastRound.isOpen &&
    lastRound.verts.length >= 3
  ) {
    endCapCenterIdx = nodeCount + extraVertCoords.length / 3;
    const [cx, cy, cz] = computeRingCentroid(lastRound.verts);
    extraVertCoords.push(cx, cy, cz);
    const v = lastRound.verts;
    for (let k = 0; k < v.length; k++) {
      rawTris.push(endCapCenterIdx, v[k], v[(k + 1) % v.length]);
    }
  }

  if (rawTris.length < 3) return null;

  const totalVerts = nodeCount + extraVertCoords.length / 3;
  const rawPos = new Float32Array(totalVerts * 3);
  rawPos.set(positions.subarray(0, nodeCount * 3), 0);
  for (let i = 0; i < extraVertCoords.length; i++) {
    rawPos[nodeCount * 3 + i] = extraVertCoords[i];
  }

  // Compute layer centroid and bounding radius over active vertices
  let meshCx = 0, meshCy = 0, meshCz = 0;
  for (let i = 0; i < nodeCount; i++) {
    const o = i * 3;
    meshCx += rawPos[o];
    meshCy += rawPos[o + 1];
    meshCz += rawPos[o + 2];
  }
  meshCx /= nodeCount;
  meshCy /= nodeCount;
  meshCz /= nodeCount;

  let boundRadSq = 0;
  for (let i = 0; i < nodeCount; i++) {
    const o = i * 3;
    const dx = rawPos[o] - meshCx;
    const dy = rawPos[o + 1] - meshCy;
    const dz = rawPos[o + 2] - meshCz;
    const d2 = dx * dx + dy * dy + dz * dz;
    if (d2 > boundRadSq) boundRadSq = d2;
  }
  const boundRad = Math.max(1e-3, Math.sqrt(boundRadSq));

  // Decide global consistent outward orientation sign (+1 keep, -1 flip all triangles)
  const rawTriCount = rawTris.length / 3;
  let flipWinding = false;

  if (allRoundsClosed && alignedRounds.length > 1) {
    // Exact Divergence Theorem signed volume (temporarily closing open ends if needed)
    let vol6 = 0;
    for (let t = 0; t < rawTriCount; t++) {
      const i0 = rawTris[t * 3] * 3;
      const i1 = rawTris[t * 3 + 1] * 3;
      const i2 = rawTris[t * 3 + 2] * 3;
      const x0 = rawPos[i0] - meshCx, y0 = rawPos[i0 + 1] - meshCy, z0 = rawPos[i0 + 2] - meshCz;
      const x1 = rawPos[i1] - meshCx, y1 = rawPos[i1 + 1] - meshCy, z1 = rawPos[i1 + 2] - meshCz;
      const x2 = rawPos[i2] - meshCx, y2 = rawPos[i2 + 1] - meshCy, z2 = rawPos[i2 + 2] - meshCz;
      vol6 +=
        x0 * (y1 * z2 - z1 * y2) +
        y0 * (z1 * x2 - x1 * z2) +
        z0 * (x1 * y2 - y1 * x2);
    }

    if (startCapCenterIdx < 0 && firstRound.verts.length >= 3) {
      const [cx, cy, cz] = computeRingCentroid(firstRound.verts);
      const x0 = cx - meshCx, y0 = cy - meshCy, z0 = cz - meshCz;
      const v = firstRound.verts;
      for (let k = 0; k < v.length; k++) {
        const i1 = v[(k + 1) % v.length] * 3;
        const i2 = v[k] * 3;
        const x1 = rawPos[i1] - meshCx, y1 = rawPos[i1 + 1] - meshCy, z1 = rawPos[i1 + 2] - meshCz;
        const x2 = rawPos[i2] - meshCx, y2 = rawPos[i2 + 1] - meshCy, z2 = rawPos[i2 + 2] - meshCz;
        vol6 +=
          x0 * (y1 * z2 - z1 * y2) +
          y0 * (z1 * x2 - x1 * z2) +
          z0 * (x1 * y2 - y1 * x2);
      }
    }
    if (endCapCenterIdx < 0 && lastRound.verts.length >= 3) {
      const [cx, cy, cz] = computeRingCentroid(lastRound.verts);
      const x0 = cx - meshCx, y0 = cy - meshCy, z0 = cz - meshCz;
      const v = lastRound.verts;
      for (let k = 0; k < v.length; k++) {
        const i1 = v[k] * 3;
        const i2 = v[(k + 1) % v.length] * 3;
        const x1 = rawPos[i1] - meshCx, y1 = rawPos[i1 + 1] - meshCy, z1 = rawPos[i1 + 2] - meshCz;
        const x2 = rawPos[i2] - meshCx, y2 = rawPos[i2 + 1] - meshCy, z2 = rawPos[i2 + 2] - meshCz;
        vol6 +=
          x0 * (y1 * z2 - z1 * y2) +
          y0 * (z1 * x2 - x1 * z2) +
          z0 * (x1 * y2 - y1 * x2);
      }
    }

    if (Math.abs(vol6) > 1e-4 * boundRad * boundRad * boundRad) {
      flipWinding = vol6 < 0;
    } else {
      // Degenerate volume (e.g. completely flat closed disc): orient toward dominant positive axis (+Y/+Z/+X)
      let anx = 0, any = 0, anz = 0;
      for (let t = 0; t < rawTriCount; t++) {
        const i0 = rawTris[t * 3] * 3;
        const i1 = rawTris[t * 3 + 1] * 3;
        const i2 = rawTris[t * 3 + 2] * 3;
        const e1x = rawPos[i1] - rawPos[i0], e1y = rawPos[i1 + 1] - rawPos[i0 + 1], e1z = rawPos[i1 + 2] - rawPos[i0 + 2];
        const e2x = rawPos[i2] - rawPos[i0], e2y = rawPos[i2 + 1] - rawPos[i0 + 1], e2z = rawPos[i2 + 2] - rawPos[i0 + 2];
        anx += e1y * e2z - e1z * e2y;
        any += e1z * e2x - e1x * e2z;
        anz += e1x * e2y - e1y * e2x;
      }
      const ax = Math.abs(anx), ay = Math.abs(any), az = Math.abs(anz);
      if (ay >= az && ay >= ax) flipWinding = any < 0;
      else if (az >= ax) flipWinding = anz < 0;
      else flipWinding = anx < 0;
    }
  } else {
    // Open curved shell (cap/dome/bowl) vs flat sheet
    let outwardScore = 0;
    let totalArea2 = 0;
    let anx = 0, any = 0, anz = 0;

    for (let t = 0; t < rawTriCount; t++) {
      const i0 = rawTris[t * 3] * 3;
      const i1 = rawTris[t * 3 + 1] * 3;
      const i2 = rawTris[t * 3 + 2] * 3;
      const x0 = rawPos[i0], y0 = rawPos[i0 + 1], z0 = rawPos[i0 + 2];
      const x1 = rawPos[i1], y1 = rawPos[i1 + 1], z1 = rawPos[i1 + 2];
      const x2 = rawPos[i2], y2 = rawPos[i2 + 1], z2 = rawPos[i2 + 2];
      const e1x = x1 - x0, e1y = y1 - y0, e1z = z1 - z0;
      const e2x = x2 - x0, e2y = y2 - y0, e2z = z2 - z0;
      const cx = e1y * e2z - e1z * e2y;
      const cy = e1z * e2x - e1x * e2z;
      const cz = e1x * e2y - e1y * e2x;
      const area2 = Math.hypot(cx, cy, cz);
      if (area2 < 1e-10) continue;

      anx += cx; any += cy; anz += cz;
      totalArea2 += area2;

      const tcx = (x0 + x1 + x2) / 3 - meshCx;
      const tcy = (y0 + y1 + y2) / 3 - meshCy;
      const tcz = (z0 + z1 + z2) / 3 - meshCz;
      outwardScore += cx * tcx + cy * tcy + cz * tcz;
    }

    if (totalArea2 > 1e-8 && Math.abs(outwardScore) > 0.015 * totalArea2 * boundRad) {
      flipWinding = outwardScore < 0;
    } else {
      const ax = Math.abs(anx), ay = Math.abs(any), az = Math.abs(anz);
      if (ay >= az && ay >= ax) flipWinding = any < 0;
      else if (az >= ax) flipWinding = anz < 0;
      else flipWinding = anx < 0;
    }
  }

  if (flipWinding) {
    for (let t = 0; t < rawTriCount; t++) {
      const idx = t * 3;
      const tmp = rawTris[idx + 1];
      rawTris[idx + 1] = rawTris[idx + 2];
      rawTris[idx + 2] = tmp;
    }
  }

  // Compute smooth angle-weighted outward vertex normals on the base centerline mesh
  const vNorm = new Float32Array(totalVerts * 3);
  const rawFaceN = new Float32Array(rawTriCount * 3);
  const rawFaceValid = new Uint8Array(rawTriCount);

  for (let t = 0; t < rawTriCount; t++) {
    const v0 = rawTris[t * 3];
    const v1 = rawTris[t * 3 + 1];
    const v2 = rawTris[t * 3 + 2];
    const o0 = v0 * 3, o1 = v1 * 3, o2 = v2 * 3;

    const e01x = rawPos[o1] - rawPos[o0], e01y = rawPos[o1 + 1] - rawPos[o0 + 1], e01z = rawPos[o1 + 2] - rawPos[o0 + 2];
    const e02x = rawPos[o2] - rawPos[o0], e02y = rawPos[o2 + 1] - rawPos[o0 + 1], e02z = rawPos[o2 + 2] - rawPos[o0 + 2];
    const e12x = rawPos[o2] - rawPos[o1], e12y = rawPos[o2 + 1] - rawPos[o1 + 1], e12z = rawPos[o2 + 2] - rawPos[o1 + 2];

    const nx = e01y * e02z - e01z * e02y;
    const ny = e01z * e02x - e01x * e02z;
    const nz = e01x * e02y - e01y * e02x;
    const nLenSq = nx * nx + ny * ny + nz * nz;
    if (nLenSq < EPS_AREA_SQ) continue;

    const invN = 1 / Math.sqrt(nLenSq);
    const ux = nx * invN, uy = ny * invN, uz = nz * invN;
    rawFaceN[t * 3] = ux;
    rawFaceN[t * 3 + 1] = uy;
    rawFaceN[t * 3 + 2] = uz;
    rawFaceValid[t] = 1;

    const l01 = Math.sqrt(e01x * e01x + e01y * e01y + e01z * e01z);
    const l02 = Math.sqrt(e02x * e02x + e02y * e02y + e02z * e02z);
    const l12 = Math.sqrt(e12x * e12x + e12y * e12y + e12z * e12z);

    if (l01 > 1e-8 && l02 > 1e-8 && l12 > 1e-8) {
      const c0 = Math.max(-1, Math.min(1, (e01x * e02x + e01y * e02y + e01z * e02z) / (l01 * l02)));
      const c1 = Math.max(-1, Math.min(1, (-e01x * e12x - e01y * e12y - e01z * e12z) / (l01 * l12)));
      const a0 = Math.acos(c0);
      const a1 = Math.acos(c1);
      const a2 = Math.max(0, Math.PI - a0 - a1);

      vNorm[o0] += ux * a0; vNorm[o0 + 1] += uy * a0; vNorm[o0 + 2] += uz * a0;
      vNorm[o1] += ux * a1; vNorm[o1 + 1] += uy * a1; vNorm[o1 + 2] += uz * a1;
      vNorm[o2] += ux * a2; vNorm[o2 + 1] += uy * a2; vNorm[o2 + 2] += uz * a2;
    }
  }

  for (let v = 0; v < totalVerts; v++) {
    const o = v * 3;
    const len = Math.hypot(vNorm[o], vNorm[o + 1], vNorm[o + 2]);
    if (len > 1e-8) {
      vNorm[o] /= len;
      vNorm[o + 1] /= len;
      vNorm[o + 2] /= len;
    } else {
      const dx = rawPos[o] - meshCx;
      const dy = rawPos[o + 1] - meshCy;
      const dz = rawPos[o + 2] - meshCz;
      const dLen = Math.hypot(dx, dy, dz);
      if (dLen > 1e-8) {
        vNorm[o] = dx / dLen;
        vNorm[o + 1] = dy / dLen;
        vNorm[o + 2] = dz / dLen;
      } else {
        vNorm[o] = 0;
        vNorm[o + 1] = 1;
        vNorm[o + 2] = 0;
      }
    }
  }

  // Displace every vertex outward along its smooth outward normal by outerThickness
  const dispPos = new Float32Array(totalVerts * 3);
  for (let v = 0; v < totalVerts; v++) {
    const o = v * 3;
    dispPos[o] = rawPos[o] + vNorm[o] * outerThickness;
    dispPos[o + 1] = rawPos[o + 1] + vNorm[o + 1] * outerThickness;
    dispPos[o + 2] = rawPos[o + 2] + vNorm[o + 2] * outerThickness;
  }

  // Filter to non-degenerate displaced triangles & detect open topological boundary edges/vertices
  const validTriIndices: number[] = [];
  const edgeCounts = new Map<number, number>();
  const stride = totalVerts + 1;
  const edgeKey = (a: number, b: number): number => (a < b ? a * stride + b : b * stride + a);

  for (let t = 0; t < rawTriCount; t++) {
    if (!rawFaceValid[t]) continue;
    const v0 = rawTris[t * 3];
    const v1 = rawTris[t * 3 + 1];
    const v2 = rawTris[t * 3 + 2];
    const o0 = v0 * 3, o1 = v1 * 3, o2 = v2 * 3;

    const e01x = dispPos[o1] - dispPos[o0], e01y = dispPos[o1 + 1] - dispPos[o0 + 1], e01z = dispPos[o1 + 2] - dispPos[o0 + 2];
    const e02x = dispPos[o2] - dispPos[o0], e02y = dispPos[o2 + 1] - dispPos[o0 + 1], e02z = dispPos[o2 + 2] - dispPos[o0 + 2];
    const nx = e01y * e02z - e01z * e02y;
    const ny = e01z * e02x - e01x * e02z;
    const nz = e01x * e02y - e01y * e02x;
    const nLenSq = nx * nx + ny * ny + nz * nz;
    if (nLenSq < EPS_AREA_SQ) continue;

    // Guard against degenerate inversion under extreme crease displacement
    const dotRaw = nx * rawFaceN[t * 3] + ny * rawFaceN[t * 3 + 1] + nz * rawFaceN[t * 3 + 2];
    if (dotRaw <= 0) continue;

    validTriIndices.push(t);
    const k01 = edgeKey(v0, v1);
    const k12 = edgeKey(v1, v2);
    const k20 = edgeKey(v2, v0);
    edgeCounts.set(k01, (edgeCounts.get(k01) ?? 0) + 1);
    edgeCounts.set(k12, (edgeCounts.get(k12) ?? 0) + 1);
    edgeCounts.set(k20, (edgeCounts.get(k20) ?? 0) + 1);
  }

  const triCount = validTriIndices.length;
  if (triCount === 0) return null;

  // Recompute smooth angle-weighted vertex normals directly on the displaced skin for exact vertex pseudonormals
  const dispVNorm = new Float32Array(totalVerts * 3);
  const boundaryVert = new Uint8Array(totalVerts);
  let openEdgeCount = 0;

  for (const [k, cnt] of edgeCounts.entries()) {
    if (cnt === 1) {
      openEdgeCount++;
      const a = Math.floor(k / stride);
      const b = k - a * stride;
      boundaryVert[a] = 1;
      boundaryVert[b] = 1;
    }
  }

  const triV = new Float32Array(triCount * 9);
  const triN = new Float32Array(triCount * 3);
  const triVN = new Float32Array(triCount * 9);
  const triBBox = new Float32Array(triCount * 6);
  const triBoundaryMask = new Uint8Array(triCount);

  let minY = Infinity;
  let maxY = -Infinity;

  for (let i = 0; i < triCount; i++) {
    const t = validTriIndices[i];
    const v0 = rawTris[t * 3];
    const v1 = rawTris[t * 3 + 1];
    const v2 = rawTris[t * 3 + 2];
    const o0 = v0 * 3, o1 = v1 * 3, o2 = v2 * 3;

    const ax = dispPos[o0], ay = dispPos[o0 + 1], az = dispPos[o0 + 2];
    const bx = dispPos[o1], by = dispPos[o1 + 1], bz = dispPos[o1 + 2];
    const cx = dispPos[o2], cy = dispPos[o2 + 1], cz = dispPos[o2 + 2];

    const tv = i * 9;
    triV[tv] = ax; triV[tv + 1] = ay; triV[tv + 2] = az;
    triV[tv + 3] = bx; triV[tv + 4] = by; triV[tv + 5] = bz;
    triV[tv + 6] = cx; triV[tv + 7] = cy; triV[tv + 8] = cz;

    const e01x = bx - ax, e01y = by - ay, e01z = bz - az;
    const e02x = cx - ax, e02y = cy - ay, e02z = cz - az;
    const e12x = cx - bx, e12y = cy - by, e12z = cz - bz;
    const nx = e01y * e02z - e01z * e02y;
    const ny = e01z * e02x - e01x * e02z;
    const nz = e01x * e02y - e01y * e02x;
    const invN = 1 / Math.sqrt(nx * nx + ny * ny + nz * nz);
    const ux = nx * invN, uy = ny * invN, uz = nz * invN;

    const tn = i * 3;
    triN[tn] = ux; triN[tn + 1] = uy; triN[tn + 2] = uz;

    const l01 = Math.sqrt(e01x * e01x + e01y * e01y + e01z * e01z);
    const l02 = Math.sqrt(e02x * e02x + e02y * e02y + e02z * e02z);
    const l12 = Math.sqrt(e12x * e12x + e12y * e12y + e12z * e12z);
    if (l01 > 1e-8 && l02 > 1e-8 && l12 > 1e-8) {
      const c0 = Math.max(-1, Math.min(1, (e01x * e02x + e01y * e02y + e01z * e02z) / (l01 * l02)));
      const c1 = Math.max(-1, Math.min(1, (-e01x * e12x - e01y * e12y - e01z * e12z) / (l01 * l12)));
      const a0 = Math.acos(c0);
      const a1 = Math.acos(c1);
      const a2 = Math.max(0, Math.PI - a0 - a1);
      dispVNorm[o0] += ux * a0; dispVNorm[o0 + 1] += uy * a0; dispVNorm[o0 + 2] += uz * a0;
      dispVNorm[o1] += ux * a1; dispVNorm[o1 + 1] += uy * a1; dispVNorm[o1 + 2] += uz * a1;
      dispVNorm[o2] += ux * a2; dispVNorm[o2 + 1] += uy * a2; dispVNorm[o2 + 2] += uz * a2;
    }

    const tMinX = Math.min(ax, bx, cx);
    const tMaxX = Math.max(ax, bx, cx);
    const tMinY = Math.min(ay, by, cy);
    const tMaxY = Math.max(ay, by, cy);
    const tMinZ = Math.min(az, bz, cz);
    const tMaxZ = Math.max(az, bz, cz);

    const tb = i * 6;
    triBBox[tb] = tMinX; triBBox[tb + 1] = tMaxX;
    triBBox[tb + 2] = tMinY; triBBox[tb + 3] = tMaxY;
    triBBox[tb + 4] = tMinZ; triBBox[tb + 5] = tMaxZ;

    if (tMinY < minY) minY = tMinY;
    if (tMaxY > maxY) maxY = tMaxY;

    let mask = 0;
    if ((edgeCounts.get(edgeKey(v0, v1)) ?? 0) === 1) mask |= 1;
    if ((edgeCounts.get(edgeKey(v1, v2)) ?? 0) === 1) mask |= 2;
    if ((edgeCounts.get(edgeKey(v2, v0)) ?? 0) === 1) mask |= 4;
    if (boundaryVert[v0]) mask |= 8;
    if (boundaryVert[v1]) mask |= 16;
    if (boundaryVert[v2]) mask |= 32;
    triBoundaryMask[i] = mask;
  }

  for (let v = 0; v < totalVerts; v++) {
    const o = v * 3;
    const len = Math.hypot(dispVNorm[o], dispVNorm[o + 1], dispVNorm[o + 2]);
    if (len > 1e-8) {
      dispVNorm[o] /= len;
      dispVNorm[o + 1] /= len;
      dispVNorm[o + 2] /= len;
    } else {
      dispVNorm[o] = vNorm[o];
      dispVNorm[o + 1] = vNorm[o + 1];
      dispVNorm[o + 2] = vNorm[o + 2];
    }
  }

  for (let i = 0; i < triCount; i++) {
    const t = validTriIndices[i];
    const o0 = rawTris[t * 3] * 3;
    const o1 = rawTris[t * 3 + 1] * 3;
    const o2 = rawTris[t * 3 + 2] * 3;
    const tvn = i * 9;
    triVN[tvn] = dispVNorm[o0]; triVN[tvn + 1] = dispVNorm[o0 + 1]; triVN[tvn + 2] = dispVNorm[o0 + 2];
    triVN[tvn + 3] = dispVNorm[o1]; triVN[tvn + 4] = dispVNorm[o1 + 1]; triVN[tvn + 5] = dispVNorm[o1 + 2];
    triVN[tvn + 6] = dispVNorm[o2]; triVN[tvn + 7] = dispVNorm[o2 + 1]; triVN[tvn + 8] = dispVNorm[o2 + 2];
  }

  // Build compact CSR Y-slice spatial acceleration index (slice height ~ 1.0 unit)
  const sliceH = DEFAULT_SLICE_HEIGHT;
  const invSliceH = 1 / sliceH;
  const spanY = Math.max(sliceH * 0.5, maxY - minY);
  const numSlices = Math.max(1, Math.min(256, Math.ceil(spanY * invSliceH)));
  const effSliceH = spanY > numSlices * sliceH ? spanY / numSlices : sliceH;
  const effInvSliceH = 1 / effSliceH;

  const counts = new Int32Array(numSlices);
  for (let i = 0; i < triCount; i++) {
    const tb = i * 6;
    const s0 = Math.max(0, Math.min(numSlices - 1, Math.floor((triBBox[tb + 2] - minY) * effInvSliceH)));
    const s1 = Math.max(0, Math.min(numSlices - 1, Math.floor((triBBox[tb + 3] - minY) * effInvSliceH)));
    for (let s = s0; s <= s1; s++) counts[s]++;
  }

  const sliceOffsets = new Int32Array(numSlices + 1);
  for (let s = 0; s < numSlices; s++) {
    sliceOffsets[s + 1] = sliceOffsets[s] + counts[s];
  }

  const sliceTris = new Int32Array(sliceOffsets[numSlices]);
  const writeCursor = sliceOffsets.slice(0, numSlices);
  for (let i = 0; i < triCount; i++) {
    const tb = i * 6;
    const s0 = Math.max(0, Math.min(numSlices - 1, Math.floor((triBBox[tb + 2] - minY) * effInvSliceH)));
    const s1 = Math.max(0, Math.min(numSlices - 1, Math.floor((triBBox[tb + 3] - minY) * effInvSliceH)));
    for (let s = s0; s <= s1; s++) {
      sliceTris[writeCursor[s]++] = i;
    }
  }

  return {
    label,
    outerThickness,
    isClosed: openEdgeCount === 0,
    triCount,
    triV,
    triN,
    triVN,
    triBBox,
    triBoundaryMask,
    minY,
    sliceH: effSliceH,
    invSliceH: effInvSliceH,
    numSlices,
    sliceOffsets,
    sliceTris,
    visitStamp: new Uint32Array(triCount),
    stampCounter: 0
  };
}

function isFeatureOnOpenBoundary(mask: number, feature: number): boolean {
  switch (feature) {
    case FEAT_FACE:
      return false;
    case FEAT_V0:
      return (mask & 8) !== 0;
    case FEAT_V1:
      return (mask & 16) !== 0;
    case FEAT_V2:
      return (mask & 32) !== 0;
    case FEAT_E01:
      return (mask & 1) !== 0;
    case FEAT_E12:
      return (mask & 2) !== 0;
    case FEAT_E20:
      return (mask & 4) !== 0;
    default:
      return false;
  }
}

const SCRATCH_HIT: InternalLayerHit = {
  qx: 0,
  qy: 0,
  qz: 0,
  nx: 0,
  ny: 1,
  nz: 0,
  signedDist: 0,
  distance: 0,
  distSq: Infinity,
  onOpenBoundary: false,
  layerIndex: -1,
  layerLabel: ""
};

const SCRATCH_BEST: InternalLayerHit = {
  qx: 0,
  qy: 0,
  qz: 0,
  nx: 0,
  ny: 1,
  nz: 0,
  signedDist: 0,
  distance: 0,
  distSq: Infinity,
  onOpenBoundary: false,
  layerIndex: -1,
  layerLabel: ""
};

const SCRATCH_OUTER: InternalLayerHit = {
  qx: 0,
  qy: 0,
  qz: 0,
  nx: 0,
  ny: 1,
  nz: 0,
  signedDist: 0,
  distance: 0,
  distSq: Infinity,
  onOpenBoundary: false,
  layerIndex: -1,
  layerLabel: ""
};

function copyLayerHit(src: InternalLayerHit, dst: InternalLayerHit): void {
  dst.qx = src.qx;
  dst.qy = src.qy;
  dst.qz = src.qz;
  dst.nx = src.nx;
  dst.ny = src.ny;
  dst.nz = src.nz;
  dst.signedDist = src.signedDist;
  dst.distance = src.distance;
  dst.distSq = src.distSq;
  dst.onOpenBoundary = src.onOpenBoundary;
  dst.layerIndex = src.layerIndex;
  dst.layerLabel = src.layerLabel;
}

function queryLayerNearest(
  layer: CompiledLayer,
  layerIndex: number,
  px: number,
  py: number,
  pz: number,
  out: InternalLayerHit
): boolean {
  if (layer.triCount === 0) return false;

  layer.stampCounter++;
  if (layer.stampCounter >= 0xfffffffe) {
    layer.visitStamp.fill(0);
    layer.stampCounter = 1;
  }
  const stamp = layer.stampCounter;

  const triV = layer.triV;
  const triN = layer.triN;
  const triVN = layer.triVN;
  const triBBox = layer.triBBox;
  const triBoundaryMask = layer.triBoundaryMask;
  const minY = layer.minY;
  const sliceH = layer.sliceH;
  const invSliceH = layer.invSliceH;
  const numSlices = layer.numSlices;
  const sliceOffsets = layer.sliceOffsets;
  const sliceTris = layer.sliceTris;
  const visitStamp = layer.visitStamp;

  let bestDistSq = Infinity;
  let bestTri = -1;
  let bestQx = 0, bestQy = 0, bestQz = 0;
  let bestFeature = FEAT_FACE;

  // Tie accumulator for exact shared-edge pseudonormal (Baerentzen & Aanaes)
  let tieNx = 0, tieNy = 0, tieNz = 0;
  let tieCount = 0;
  let bestOnOpenBoundary = false;

  const centerSlice = Math.max(0, Math.min(numSlices - 1, Math.floor((py - minY) * invSliceH)));
  const maxRad = Math.max(centerSlice, numSlices - 1 - centerSlice);

  // Zero-closure flat Y-slice expansion (rad 0, 1 first -> immediate slice-1..slice+1, then expand ONLY if needed)
  for (let rad = 0; rad <= maxRad; rad++) {
    let checkLow = false;
    let checkHigh = false;
    const sLow = centerSlice - rad;
    const sHigh = centerSlice + rad;

    if (rad <= 1) {
      checkLow = sLow >= 0;
      checkHigh = rad > 0 && sHigh < numSlices;
    } else {
      if (sLow >= 0) {
        const gapLow = py - (minY + (sLow + 1) * sliceH);
        if (bestTri < 0 || gapLow <= 0 || gapLow * gapLow <= bestDistSq + 1e-4) {
          checkLow = true;
        }
      }
      if (sHigh < numSlices) {
        const gapHigh = minY + sHigh * sliceH - py;
        if (bestTri < 0 || gapHigh <= 0 || gapHigh * gapHigh <= bestDistSq + 1e-4) {
          checkHigh = true;
        }
      }
      if (!checkLow && !checkHigh) break;
    }

    for (let pass = 0; pass < 2; pass++) {
      const s = pass === 0 ? (checkLow ? sLow : -1) : (checkHigh ? sHigh : -1);
      if (s < 0) continue;

      const start = sliceOffsets[s];
      const end = sliceOffsets[s + 1];
      for (let idx = start; idx < end; idx++) {
        const t = sliceTris[idx];
        if (visitStamp[t] === stamp) continue;
        visitStamp[t] = stamp;

        // Fast 3D AABB lower-bound rejection
        const tb = t * 6;
        const dx = px < triBBox[tb] ? triBBox[tb] - px : px > triBBox[tb + 1] ? px - triBBox[tb + 1] : 0;
        const dy = py < triBBox[tb + 2] ? triBBox[tb + 2] - py : py > triBBox[tb + 3] ? py - triBBox[tb + 3] : 0;
        const dz = pz < triBBox[tb + 4] ? triBBox[tb + 4] - pz : pz > triBBox[tb + 5] ? pz - triBBox[tb + 5] : 0;

        const boxDistSq = dx * dx + dy * dy + dz * dz;
        const tieEps = bestTri >= 0 ? 1e-6 * (bestDistSq > 1 ? bestDistSq : 1) : 0;
        if (boxDistSq > bestDistSq + tieEps) continue;

        const tv = t * 9;
        closestPointOnTriangle(
          px, py, pz,
          triV[tv], triV[tv + 1], triV[tv + 2],
          triV[tv + 3], triV[tv + 4], triV[tv + 5],
          triV[tv + 6], triV[tv + 7], triV[tv + 8]
        );

        const d2 = PT_TRI.distSq;
        const feat = PT_TRI.feature;
        const onOpen = isFeatureOnOpenBoundary(triBoundaryMask[t], feat);

        if (d2 < bestDistSq - tieEps) {
          bestDistSq = d2;
          bestTri = t;
          bestQx = PT_TRI.qx;
          bestQy = PT_TRI.qy;
          bestQz = PT_TRI.qz;
          bestFeature = feat;
          const tn = t * 3;
          tieNx = triN[tn];
          tieNy = triN[tn + 1];
          tieNz = triN[tn + 2];
          tieCount = 1;
          bestOnOpenBoundary = onOpen;
        } else if (d2 <= bestDistSq + tieEps) {
          const qdx = PT_TRI.qx - bestQx;
          const qdy = PT_TRI.qy - bestQy;
          const qdz = PT_TRI.qz - bestQz;
          if (qdx * qdx + qdy * qdy + qdz * qdz < 1e-5) {
            const tn = t * 3;
            tieNx += triN[tn];
            tieNy += triN[tn + 1];
            tieNz += triN[tn + 2];
            tieCount++;
            if (!onOpen) bestOnOpenBoundary = false;
          }
          if (d2 < bestDistSq) {
            bestDistSq = d2;
            bestTri = t;
            bestQx = PT_TRI.qx;
            bestQy = PT_TRI.qy;
            bestQz = PT_TRI.qz;
            bestFeature = feat;
          }
        }
      }
    }
  }

  if (bestTri < 0) return false;

  // Select exact outward surface pseudonormal for the winning Voronoi feature
  let nx: number;
  let ny: number;
  let nz: number;
  const tn = bestTri * 3;

  if (bestFeature === FEAT_FACE) {
    nx = triN[tn];
    ny = triN[tn + 1];
    nz = triN[tn + 2];
  } else if (bestFeature === FEAT_V0 || bestFeature === FEAT_V1 || bestFeature === FEAT_V2) {
    const vOff = bestTri * 9 + (bestFeature - FEAT_V0) * 3;
    nx = triVN[vOff];
    ny = triVN[vOff + 1];
    nz = triVN[vOff + 2];
  } else if (tieCount >= 2) {
    const tLen = Math.hypot(tieNx, tieNy, tieNz);
    if (tLen > 1e-8) {
      nx = tieNx / tLen;
      ny = tieNy / tLen;
      nz = tieNz / tLen;
    } else {
      nx = triN[tn];
      ny = triN[tn + 1];
      nz = triN[tn + 2];
    }
  } else {
    nx = triN[tn];
    ny = triN[tn + 1];
    nz = triN[tn + 2];
  }

  const distance = Math.sqrt(bestDistSq);
  const signedDist = (px - bestQx) * nx + (py - bestQy) * ny + (pz - bestQz) * nz;

  out.qx = bestQx;
  out.qy = bestQy;
  out.qz = bestQz;
  out.nx = nx;
  out.ny = ny;
  out.nz = nz;
  out.signedDist = signedDist;
  out.distance = distance;
  out.distSq = bestDistSq;
  out.onOpenBoundary = bestOnOpenBoundary;
  out.layerIndex = layerIndex;
  out.layerLabel = layer.label;
  return true;
}

function toShellHit(hit: InternalLayerHit): ShellHit {
  return {
    point: new THREE.Vector3(hit.qx, hit.qy, hit.qz),
    normal: new THREE.Vector3(hit.nx, hit.ny, hit.nz),
    signedDist: hit.signedDist,
    distance: hit.distance,
    layerLabel: hit.layerLabel
  };
}

/**
 * Checks whether an open (non-watertight) outer layer genuinely encloses/covers a point
 * rather than being a distant unrelated open shell or an unworked rim gap.
 */
function doesLayerPenetrate(
  layer: CompiledLayer,
  hit: InternalLayerHit,
  target: number,
  isOnlyOrNearestLayer: boolean
): boolean {
  if (hit.signedDist >= target) return false;
  if (layer.isClosed) return true;

  if (hit.onOpenBoundary) {
    // At an open boundary rim, the displaced skin already includes outerThickness,
    // so a child with clearance `target` collides within `target` of the rim
    // (or when directly behind an isolated open sheet's rim).
    if (hit.distance < Math.max(0.05, target)) return true;
    return isOnlyOrNearestLayer && hit.signedDist < 0 && -hit.signedDist > hit.distance * 0.75;
  }

  if (isOnlyOrNearestLayer) return true;

  // Interior point of an open overlay layer: guard against distant unrelated shells
  const maxOverlayDepth = Math.max(1.8, layer.outerThickness * 4.5 + target);
  return hit.distance <= maxOverlayDepth;
}

export function buildCollisionShell(layers: ShellLayerInput[]): CollisionShell {
  const compiledLayers: CompiledLayer[] = [];
  let totalTriangles = 0;

  for (let i = 0; i < layers.length; i++) {
    const compiled = compileLayer(layers[i]);
    if (compiled) {
      compiledLayers.push(compiled);
      totalTriangles += compiled.triCount;
    }
  }

  const layerNames = compiledLayers.map((l) => l.label);
  const allIndices = compiledLayers.map((_, i) => i);
  const filteredScratch: number[] = [];

  const getActiveIndices = (filterLabels?: ReadonlySet<string>): number[] => {
    if (!filterLabels) return allIndices;
    filteredScratch.length = 0;
    for (let i = 0; i < compiledLayers.length; i++) {
      if (filterLabels.has(compiledLayers[i].label)) {
        filteredScratch.push(i);
      }
    }
    return filteredScratch;
  };

  return {
    get triangleCount(): number {
      return totalTriangles;
    },

    get layers(): string[] {
      return [...layerNames];
    },

    queryNearest(point: THREE.Vector3, filterLabels?: ReadonlySet<string>): ShellHit | null {
      const active = getActiveIndices(filterLabels);
      const count = active.length;
      if (count === 0) return null;

      if (count === 1) {
        const idx = active[0];
        return queryLayerNearest(compiledLayers[idx], idx, point.x, point.y, point.z, SCRATCH_BEST)
          ? toShellHit(SCRATCH_BEST)
          : null;
      }

      let found = false;
      for (let k = 0; k < count; k++) {
        const idx = active[k];
        if (queryLayerNearest(compiledLayers[idx], idx, point.x, point.y, point.z, SCRATCH_HIT)) {
          if (!found || SCRATCH_HIT.distSq < SCRATCH_BEST.distSq) {
            copyLayerHit(SCRATCH_HIT, SCRATCH_BEST);
            found = true;
          }
        }
      }
      return found ? toShellHit(SCRATCH_BEST) : null;
    },

    projectOutside(
      point: THREE.Vector3,
      childInnerThickness: number,
      pressEps = 0.03,
      filterLabels?: ReadonlySet<string>
    ): ShellProjectionResult | null {
      const active = getActiveIndices(filterLabels);
      const count = active.length;
      if (count === 0) return null;

      const target = Math.max(0.0, childInnerThickness - pressEps);

      if (count === 1) {
        const idx = active[0];
        const layer = compiledLayers[idx];
        if (!queryLayerNearest(layer, idx, point.x, point.y, point.z, SCRATCH_BEST)) {
          return null;
        }

        if (doesLayerPenetrate(layer, SCRATCH_BEST, target, true)) {
          return {
            point: new THREE.Vector3(
              SCRATCH_BEST.qx + SCRATCH_BEST.nx * target,
              SCRATCH_BEST.qy + SCRATCH_BEST.ny * target,
              SCRATCH_BEST.qz + SCRATCH_BEST.nz * target
            ),
            normal: new THREE.Vector3(SCRATCH_BEST.nx, SCRATCH_BEST.ny, SCRATCH_BEST.nz),
            penetrated: true,
            signedDist: SCRATCH_BEST.signedDist,
            layerLabel: SCRATCH_BEST.layerLabel
          };
        }

        return {
          point: point.clone(),
          normal: new THREE.Vector3(SCRATCH_BEST.nx, SCRATCH_BEST.ny, SCRATCH_BEST.nz),
          penetrated: false,
          signedDist: SCRATCH_BEST.signedDist,
          layerLabel: SCRATCH_BEST.layerLabel
        };
      }

      // Multi-layer stack: resolve inner-to-outer so a point trapped beneath an outer
      // overlay layer is cleanly pushed outside the outermost covering yarn skin!
      let curX = point.x;
      let curY = point.y;
      let curZ = point.z;
      let penetrated = false;
      let hasNearest = false;
      let hasPush = false;

      for (let k = 0; k < count; k++) {
        const idx = active[k];
        if (queryLayerNearest(compiledLayers[idx], idx, curX, curY, curZ, SCRATCH_HIT)) {
          if (!hasNearest || SCRATCH_HIT.distSq < SCRATCH_BEST.distSq) {
            copyLayerHit(SCRATCH_HIT, SCRATCH_BEST);
            hasNearest = true;
          }
        }
      }
      if (!hasNearest) return null;

      const nearestLayerIdx = SCRATCH_BEST.layerIndex;
      for (let k = 0; k < count; k++) {
        const idx = active[k];
        const layer = compiledLayers[idx];
        if (!queryLayerNearest(layer, idx, curX, curY, curZ, SCRATCH_HIT)) continue;

        const isNearest = nearestLayerIdx === idx;
        if (doesLayerPenetrate(layer, SCRATCH_HIT, target, isNearest)) {
          curX = SCRATCH_HIT.qx + SCRATCH_HIT.nx * target;
          curY = SCRATCH_HIT.qy + SCRATCH_HIT.ny * target;
          curZ = SCRATCH_HIT.qz + SCRATCH_HIT.nz * target;
          penetrated = true;
          copyLayerHit(SCRATCH_HIT, SCRATCH_OUTER);
          hasPush = true;
        }
      }

      const finalHit = hasPush ? SCRATCH_OUTER : SCRATCH_BEST;
      return {
        point: penetrated ? new THREE.Vector3(curX, curY, curZ) : point.clone(),
        normal: new THREE.Vector3(finalHit.nx, finalHit.ny, finalHit.nz),
        penetrated,
        signedDist: finalHit.signedDist,
        layerLabel: finalHit.layerLabel
      };
    },

    seatRigidPart(
      approxPos: THREE.Vector3,
      childBackThickness: number,
      pressEps = 0.03,
      filterLabels?: ReadonlySet<string>
    ): RigidPartSeatResult | null {
      const active = getActiveIndices(filterLabels);
      const count = active.length;
      if (count === 0) return null;

      const target = Math.max(0.0, childBackThickness - pressEps);
      let hasNearest = false;
      let hasOutermost = false;

      for (let k = 0; k < count; k++) {
        const idx = active[k];
        const layer = compiledLayers[idx];
        if (!queryLayerNearest(layer, idx, approxPos.x, approxPos.y, approxPos.z, SCRATCH_HIT)) {
          continue;
        }

        if (!hasNearest || SCRATCH_HIT.distSq < SCRATCH_BEST.distSq) {
          copyLayerHit(SCRATCH_HIT, SCRATCH_BEST);
          hasNearest = true;
        }

        if (
          count > 1 &&
          !SCRATCH_HIT.onOpenBoundary &&
          SCRATCH_HIT.signedDist < target &&
          (layer.isClosed || SCRATCH_HIT.distance <= Math.max(1.8, layer.outerThickness * 4.5 + target))
        ) {
          copyLayerHit(SCRATCH_HIT, SCRATCH_OUTER);
          hasOutermost = true;
        }
      }

      if (!hasNearest) return null;
      const chosen =
        hasOutermost && SCRATCH_OUTER.layerIndex >= SCRATCH_BEST.layerIndex
          ? SCRATCH_OUTER
          : SCRATCH_BEST;

      return {
        position: new THREE.Vector3(
          chosen.qx + chosen.nx * target,
          chosen.qy + chosen.ny * target,
          chosen.qz + chosen.nz * target
        ),
        normal: new THREE.Vector3(chosen.nx, chosen.ny, chosen.nz),
        layerLabel: chosen.layerLabel
      };
    }
  };
}
