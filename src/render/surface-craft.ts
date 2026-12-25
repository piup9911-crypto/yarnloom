import * as THREE from "three";
import type { TopologyGraph } from "../core/types";

export interface StitchHoleRef {
  round: number;
  indexInRound: number;
}

export interface EmbroideryStroke {
  id: string;
  color: string;
  plies: 2 | 4;
  symmetric: boolean;
  points: StitchHoleRef[];
}

export interface BlushDab {
  id: string;
  anchor: StitchHoleRef;
  color: string;
  radius: number;
  opacity: number;
  symmetric: boolean;
}

export interface SurfaceCraftState {
  embroidery: EmbroideryStroke[];
  blushDabs: BlushDab[];
}

export interface BlushBrushPreview {
  hole: StitchHoleRef;
  radius: number;
  color: string;
  symmetric: boolean;
}

export interface SurfaceCraftBuildOptions {
  pendingPoints?: StitchHoleRef[];
  pendingColor?: string;
  pendingSymmetric?: boolean;
  hoverHole?: StitchHoleRef | null;
  brushPreview?: BlushBrushPreview | null;
  /** Live outer half-thickness of the host crochet layer so embroidery & blush hug dynamically */
  hostSlabRadius?: number;
}

export const EMBROIDERY_COLORS: Array<{ hex: string; nameZh: string; nameEn: string }> = [
  { hex: "#3d291e", nameZh: "深咖", nameEn: "Deep Cocoa" },
  { hex: "#25201c", nameZh: "炭黑", nameEn: "Charcoal" },
  { hex: "#ea9586", nameZh: "蜜桃", nameEn: "Peach" },
  { hex: "#faf6ef", nameZh: "奶白", nameEn: "Cream" },
  { hex: "#b85337", nameZh: "陶红", nameEn: "Terracotta" }
];

export const BLUSH_COLORS: Array<{ hex: string; nameZh: string; nameEn: string }> = [
  { hex: "#ee9686", nameZh: "蜜桃粉", nameEn: "Peach Pink" },
  { hex: "#f2a882", nameZh: "杏仁橘", nameEn: "Apricot" },
  { hex: "#e77d92", nameZh: "玫瑰粉", nameEn: "Rose Pink" },
  { hex: "#d3a186", nameZh: "暖拿铁", nameEn: "Warm Latte" }
];

const MAX_BLUSH_WEIGHT = 0.72;
const BLUSH_SIGMA_RATIO = 0.58;

let cachedBlushTexture: THREE.Texture | null = null;
let blushTextureUnavailable = false;

function hash2D(x: number, y: number): number {
  const s = Math.sin(x * 127.1 + y * 311.7) * 43758.5453123;
  return s - Math.floor(s);
}

/**
 * Lazily builds & caches a single reusable white powdery-alpha radial CanvasTexture.
 * Degrades cleanly to `null` in Node / headless test runtimes without DOM Canvas.
 */
function getSharedBlushPowderTexture(): THREE.Texture | null {
  if (cachedBlushTexture) return cachedBlushTexture;
  if (blushTextureUnavailable) return null;

  if (typeof document === "undefined" || typeof document.createElement !== "function") {
    return null;
  }

  let canvas: HTMLCanvasElement;
  try {
    canvas = document.createElement("canvas");
  } catch {
    blushTextureUnavailable = true;
    return null;
  }
  const size = 128;
  canvas.width = size;
  canvas.height = size;

  let ctx: CanvasRenderingContext2D | null = null;
  try {
    ctx = canvas.getContext("2d");
  } catch {
    blushTextureUnavailable = true;
    return null;
  }
  if (!ctx) {
    blushTextureUnavailable = true;
    return null;
  }

  const img = ctx.createImageData(size, size);
  const data = img.data;
  const half = size * 0.5;
  const invTwoSigmaSq = 1 / (2 * 0.36 * 0.36);

  for (let py = 0; py < size; py++) {
    const ny = (py + 0.5) / half - 1;
    for (let px = 0; px < size; px++) {
      const nx = (px + 0.5) / half - 1;
      const r2 = nx * nx + ny * ny;
      const idx = (py * size + px) * 4;

      if (r2 >= 1) {
        data[idx] = 255;
        data[idx + 1] = 255;
        data[idx + 2] = 255;
        data[idx + 3] = 0;
        continue;
      }

      const gauss = Math.exp(-r2 * invTwoSigmaSq);
      const edge = (1 - r2) * (1 - r2);
      // Soft blotchy powder cloud + delicate fine chalk micro-grain
      const coarse = hash2D(Math.floor(px / 3), Math.floor(py / 3));
      const fine = hash2D(px, py);
      const powderGrain = 0.80 + 0.12 * coarse + 0.08 * fine;
      const alpha = Math.max(0, Math.min(1, gauss * edge * powderGrain));

      data[idx] = 255;
      data[idx + 1] = 255;
      data[idx + 2] = 255;
      data[idx + 3] = Math.round(alpha * 255);
    }
  }

  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.needsUpdate = true;
  cachedBlushTexture = tex;
  return cachedBlushTexture;
}

function getRoundStats(
  graph: TopologyGraph,
  positions: Float32Array<ArrayBufferLike>,
  round: number
): { cx: number; cy: number; cz: number; rad: number; count: number; start: number } | null {
  if (!Number.isInteger(round) || round < 0 || round >= graph.roundRanges.length) return null;
  const rg = graph.roundRanges[round];
  if (!rg || rg.count <= 0 || positions.length < (rg.start + rg.count) * 3) return null;

  let cx = 0;
  let cy = 0;
  let cz = 0;
  for (let k = 0; k < rg.count; k++) {
    const o = (rg.start + k) * 3;
    cx += positions[o];
    cy += positions[o + 1];
    cz += positions[o + 2];
  }
  cx /= rg.count;
  cy /= rg.count;
  cz /= rg.count;

  let rad = 0;
  for (let k = 0; k < rg.count; k++) {
    const o = (rg.start + k) * 3;
    rad += Math.hypot(positions[o] - cx, positions[o + 2] - cz);
  }
  rad /= rg.count;

  return { cx, cy, cz, rad, count: rg.count, start: rg.start };
}

function isClosedDollGraph(graph: TopologyGraph): boolean {
  const totalR = graph.roundRanges.length;
  if (graph.mode !== "round" || totalR < 8) return false;
  let maxRoundCount = 0;
  for (let r = 0; r < totalR; r++) {
    if (graph.roundRanges[r].count > maxRoundCount) {
      maxRoundCount = graph.roundRanges[r].count;
    }
  }
  const lastRoundCount = graph.roundRanges[totalR - 1]?.count ?? 0;
  return lastRoundCount <= maxRoundCount * 0.65;
}

function computeGlobalCentroid(
  graph: TopologyGraph,
  positions: Float32Array<ArrayBufferLike>
): THREE.Vector3 {
  const n = graph.nodes.length;
  if (n === 0 || positions.length < n * 3) return new THREE.Vector3();
  let sx = 0;
  let sy = 0;
  let sz = 0;
  for (let i = 0; i < n; i++) {
    const o = i * 3;
    sx += positions[o];
    sy += positions[o + 1];
    sz += positions[o + 2];
  }
  return new THREE.Vector3(sx / n, sy / n, sz / n);
}

function wrapAngleDiff(a: number, b: number): number {
  let d = a - b;
  while (d > Math.PI) d -= Math.PI * 2;
  while (d < -Math.PI) d += Math.PI * 2;
  return d;
}

function holesEqual(a: StitchHoleRef, b: StitchHoleRef): boolean {
  return a.round === b.round && a.indexInRound === b.indexInRound;
}

function strokeSequencesEquivalent(a: StitchHoleRef[], b: StitchHoleRef[]): boolean {
  if (a.length !== b.length) return false;
  let sameForward = true;
  let sameReverse = true;
  for (let i = 0; i < a.length; i++) {
    if (!holesEqual(a[i], b[i])) sameForward = false;
    if (!holesEqual(a[i], b[b.length - 1 - i])) sameReverse = false;
  }
  return sameForward || sameReverse;
}

/**
 * Resolves a `(round, indexInRound)` stitch hole reference to its flat node ID in `graph.nodes`,
 * returning `-1` if out of bounds or invalid.
 */
export function getStitchNodeId(graph: TopologyGraph, hole: StitchHoleRef): number {
  if (
    !Number.isInteger(hole.round) ||
    !Number.isInteger(hole.indexInRound) ||
    hole.round < 0 ||
    hole.round >= graph.roundRanges.length
  ) {
    return -1;
  }
  const rg = graph.roundRanges[hole.round];
  if (!rg || hole.indexInRound < 0 || hole.indexInRound >= rg.count) {
    return -1;
  }
  const id = rg.start + hole.indexInRound;
  return id >= 0 && id < graph.nodes.length ? id : -1;
}

/**
 * Computes a clean unit outward surface normal at `nodeId`, oriented reliably away from the
 * round/head centerline on closed dolls and upward/+Z on flat discs & swatches.
 */
export function computeOutwardNormalForNode(
  graph: TopologyGraph,
  positions: Float32Array<ArrayBufferLike>,
  nodeId: number
): THREE.Vector3 {
  if (
    !Number.isInteger(nodeId) ||
    nodeId < 0 ||
    nodeId >= graph.nodes.length ||
    positions.length < graph.nodes.length * 3
  ) {
    return new THREE.Vector3(0, 0, 1);
  }

  const nd = graph.nodes[nodeId];
  const rg = graph.roundRanges[nd.round];
  if (!rg || rg.count <= 0) return new THREE.Vector3(0, 0, 1);

  const isRound = graph.mode === "round";
  const o = nodeId * 3;
  const p = new THREE.Vector3(positions[o], positions[o + 1], positions[o + 2]);

  // 1. Course tangent along the round/row
  const k = nd.indexInRound;
  const prevIdx = isRound
    ? rg.start + ((k - 1 + rg.count) % rg.count)
    : Math.max(rg.start, nodeId - 1);
  const nextIdx = isRound
    ? rg.start + ((k + 1) % rg.count)
    : Math.min(rg.start + rg.count - 1, nodeId + 1);

  const tangent = new THREE.Vector3(
    positions[nextIdx * 3] - positions[prevIdx * 3],
    positions[nextIdx * 3 + 1] - positions[prevIdx * 3 + 1],
    positions[nextIdx * 3 + 2] - positions[prevIdx * 3 + 2]
  );
  if (tangent.lengthSq() > 1e-10) {
    tangent.normalize();
  } else {
    tangent.set(1, 0, 0);
  }

  // 2. Meridian / wale direction using central difference (parent -> child) when available
  let parentPos: THREE.Vector3 | null = null;
  if (nd.parents.length > 0) {
    parentPos = new THREE.Vector3();
    for (const pid of nd.parents) {
      parentPos.x += positions[pid * 3];
      parentPos.y += positions[pid * 3 + 1];
      parentPos.z += positions[pid * 3 + 2];
    }
    parentPos.divideScalar(nd.parents.length);
  } else if (isRound && nd.round === 0) {
    const r0 = getRoundStats(graph, positions, 0);
    if (r0) parentPos = new THREE.Vector3(r0.cx, r0.cy, r0.cz);
  }

  let childPos: THREE.Vector3 | null = null;
  if (nd.round + 1 < graph.roundRanges.length) {
    const nextRg = graph.roundRanges[nd.round + 1];
    let cx = 0;
    let cy = 0;
    let cz = 0;
    let cCount = 0;
    for (let j = 0; j < nextRg.count; j++) {
      const cid = nextRg.start + j;
      if (graph.nodes[cid].parents.includes(nodeId)) {
        cx += positions[cid * 3];
        cy += positions[cid * 3 + 1];
        cz += positions[cid * 3 + 2];
        cCount++;
      }
    }
    if (cCount > 0) {
      childPos = new THREE.Vector3(cx / cCount, cy / cCount, cz / cCount);
    }
  }

  const meridian = new THREE.Vector3();
  if (parentPos && childPos) {
    meridian.subVectors(childPos, parentPos);
  } else if (parentPos) {
    meridian.subVectors(p, parentPos);
  } else if (childPos) {
    meridian.subVectors(childPos, p);
  } else {
    meridian.set(0, 1, 0);
  }

  if (meridian.lengthSq() > 1e-10) {
    meridian.normalize();
  } else {
    meridian.set(0, 1, 0);
  }

  const normal = new THREE.Vector3().crossVectors(tangent, meridian);
  const rStat = getRoundStats(graph, positions, nd.round);
  if (normal.lengthSq() < 1e-10) {
    if (isRound && rStat) {
      normal.set(p.x - rStat.cx, 0, p.z - rStat.cz);
    }
    if (normal.lengthSq() < 1e-10) {
      normal.set(0, 0, 1);
    } else {
      normal.normalize();
    }
  } else {
    normal.normalize();
  }

  // 3. Reliably orient normal outward
  if (isRound) {
    const isClosed = isClosedDollGraph(graph);
    if (isClosed && rStat) {
      const radX = p.x - rStat.cx;
      const radZ = p.z - rStat.cz;
      const radLen = Math.hypot(radX, radZ);
      if (Math.abs(normal.y) < 0.72 && radLen > 0.22) {
        const radDot = (normal.x * radX + normal.z * radZ) / radLen;
        if (radDot < 0) normal.negate();
      } else {
        const centroid = computeGlobalCentroid(graph, positions);
        const out = p.clone().sub(centroid);
        if (out.lengthSq() > 1e-8 && normal.dot(out) < 0) normal.negate();
      }
    } else {
      const mostlyFlat = Math.abs(meridian.y) < 0.45;
      if (mostlyFlat) {
        if (normal.y < 0) normal.negate();
      } else {
        const centroid = computeGlobalCentroid(graph, positions);
        const out = p.clone().sub(centroid);
        if (out.lengthSq() > 1e-8 && normal.dot(out) < 0) normal.negate();
      }
    }
  } else if (normal.z < 0) {
    normal.negate();
  }

  return normal.lengthSq() > 1e-10 ? normal.normalize() : new THREE.Vector3(0, 0, 1);
}

/**
 * Finds the front-center `indexInRound` in `round` with maximum `+Z` and smallest `|x - roundCx|`.
 * Returns `-1` if `round` is out of range.
 */
export function findFrontCenterStitchInRound(
  graph: TopologyGraph,
  positions: Float32Array<ArrayBufferLike>,
  round: number
): number {
  const st = getRoundStats(graph, positions, round);
  if (!st) return -1;

  let bestK = 0;
  let bestScore = -Infinity;
  let bestAbsDx = Infinity;

  for (let k = 0; k < st.count; k++) {
    const o = (st.start + k) * 3;
    const x = positions[o];
    const z = positions[o + 2];
    const absDx = Math.abs(x - st.cx);
    // Primary preference: forward-most +Z; tie-breaker & flat-row center preference: minimal |x - roundCx|
    const score = z - 0.14 * absDx;
    if (score > bestScore + 1e-6 || (Math.abs(score - bestScore) <= 1e-6 && absDx < bestAbsDx)) {
      bestScore = score;
      bestAbsDx = absDx;
      bestK = k;
    }
  }

  return bestK;
}

/**
 * Computes the symmetrical mirror stitch hole on the SAME round `hole.round` by mirroring `x`
 * across `roundCx` (`targetX = 2 * roundCx - x`, same `y, z`) and picking the nearest stitch in `hole.round`.
 */
export function mirrorStitchHole(
  graph: TopologyGraph,
  positions: Float32Array<ArrayBufferLike>,
  hole: StitchHoleRef
): StitchHoleRef {
  const id = getStitchNodeId(graph, hole);
  if (id < 0) return { round: hole.round, indexInRound: hole.indexInRound };
  const st = getRoundStats(graph, positions, hole.round);
  if (!st) return { round: hole.round, indexInRound: hole.indexInRound };

  const o = id * 3;
  const targetX = 2 * st.cx - positions[o];
  const targetY = positions[o + 1];
  const targetZ = positions[o + 2];

  let bestK = hole.indexInRound;
  let bestD2 = Infinity;

  for (let k = 0; k < st.count; k++) {
    const jo = (st.start + k) * 3;
    const dx = positions[jo] - targetX;
    const dy = positions[jo + 1] - targetY;
    const dz = positions[jo + 2] - targetZ;
    const d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < bestD2) {
      bestD2 = d2;
      bestK = k;
    }
  }

  return { round: hole.round, indexInRound: bestK };
}

function pickStitchAtFrontAzimuth(
  graph: TopologyGraph,
  positions: Float32Array<ArrayBufferLike>,
  round: number,
  targetAngleRad: number
): number {
  const st = getRoundStats(graph, positions, round);
  if (!st) return 0;

  let bestK = 0;
  let bestDiff = Infinity;
  for (let k = 0; k < st.count; k++) {
    const o = (st.start + k) * 3;
    const angle = Math.atan2(positions[o] - st.cx, positions[o + 2] - st.cz);
    const diff = Math.abs(wrapAngleDiff(angle, targetAngleRad));
    if (diff < bestDiff) {
      bestDiff = diff;
      bestK = k;
    }
  }
  return bestK;
}

function getStitchFrontAzimuth(
  graph: TopologyGraph,
  positions: Float32Array<ArrayBufferLike>,
  hole: StitchHoleRef
): number {
  const id = getStitchNodeId(graph, hole);
  const st = getRoundStats(graph, positions, hole.round);
  if (id < 0 || !st) return 0;
  return Math.atan2(positions[id * 3] - st.cx, positions[id * 3 + 2] - st.cz);
}

/**
 * Dynamically inspects a multi-tube joined bunny head (below the ear-join round) and creates
 * cute symmetrical embroidered eyes, signature little X-shaped bunny mouth, and soft cheek blush!
 */
export function createDefaultBunnyCraft(
  graph: TopologyGraph,
  positions: Float32Array<ArrayBufferLike>
): SurfaceCraftState {
  const totalR = graph.roundRanges.length;
  if (graph.mode !== "round" || totalR < 10 || positions.length < graph.nodes.length * 3) {
    return { embroidery: [], blushDabs: [] };
  }

  let headStartR = 0;
  if (graph.branchJoinMap) {
    const keys = Object.keys(graph.branchJoinMap).map((k) => parseInt(k, 10)).filter(Number.isFinite);
    if (keys.length > 0) headStartR = Math.max(...keys);
  }

  // Find widest equator round of the joined bunny head
  let eqR = Math.min(totalR - 4, headStartR + 4);
  let maxRad = 0;
  for (let r = headStartR; r < totalR - 2; r++) {
    const st = getRoundStats(graph, positions, r);
    if (st && st.rad > maxRad) {
      maxRad = st.rad;
      eqR = r;
    }
  }

  // Lower-mid baby-cute face proportions (large forehead & tall ears above crisp eyes + little × mouth!)
  const eyeTopR = Math.min(totalR - 4, Math.max(headStartR + 3, eqR));
  const eyeBotR = Math.min(totalR - 3, eyeTopR + 1);
  const mouthTopR = Math.min(totalR - 3, eyeTopR + 1);
  const mouthBotR = Math.min(totalR - 2, mouthTopR + 1);

  // Eyes spaced ~7 stitches apart (~+/-0.52 rad on 42-st head)
  const eyeTopIdx = pickStitchAtFrontAzimuth(graph, positions, eyeTopR, 0.50);
  const eyeTopHole: StitchHoleRef = { round: eyeTopR, indexInRound: eyeTopIdx };
  const eyeAngle = Math.max(0.36, getStitchFrontAzimuth(graph, positions, eyeTopHole));
  const eyeBotHole: StitchHoleRef = {
    round: eyeBotR,
    indexInRound: pickStitchAtFrontAzimuth(graph, positions, eyeBotR, eyeAngle)
  };

  // Classic crisp little cross-stitch bunny mouth (`×`) right on front centerline
  const mAngle = 0.13;
  const mouthTL: StitchHoleRef = {
    round: mouthTopR,
    indexInRound: pickStitchAtFrontAzimuth(graph, positions, mouthTopR, -mAngle)
  };
  const mouthTR: StitchHoleRef = {
    round: mouthTopR,
    indexInRound: pickStitchAtFrontAzimuth(graph, positions, mouthTopR, mAngle)
  };
  const mouthBL: StitchHoleRef = {
    round: mouthBotR,
    indexInRound: pickStitchAtFrontAzimuth(graph, positions, mouthBotR, -mAngle)
  };
  const mouthBR: StitchHoleRef = {
    round: mouthBotR,
    indexInRound: pickStitchAtFrontAzimuth(graph, positions, mouthBotR, mAngle)
  };

  const blushR = Math.min(totalR - 3, eyeBotR + 1);
  const blushHole: StitchHoleRef = {
    round: blushR,
    indexInRound: pickStitchAtFrontAzimuth(graph, positions, blushR, eyeAngle + 0.16)
  };

  return {
    embroidery: [
      {
        id: "bunny-default-eyes",
        color: "#25201c",
        plies: 4,
        symmetric: true,
        points: [eyeTopHole, eyeBotHole]
      },
      {
        id: "bunny-default-mouth-1",
        color: "#3d291e",
        plies: 2,
        symmetric: false,
        points: [mouthTL, mouthBR]
      },
      {
        id: "bunny-default-mouth-2",
        color: "#3d291e",
        plies: 2,
        symmetric: false,
        points: [mouthTR, mouthBL]
      }
    ],
    blushDabs: [
      {
        id: "bunny-default-blush",
        anchor: blushHole,
        color: BLUSH_COLORS[0].hex,
        radius: 1.35,
        opacity: 0.24,
        symmetric: true
      }
    ]
  };
}

/**
 * Dynamically inspects the snowman body's head rounds (above the pinched neck) and creates the
 * signature embroidered coffee eyes, cute 3-point curved smile, and soft rosy peach cheek blush.
 */
export function createDefaultSnowmanCraft(
  graph: TopologyGraph,
  positions: Float32Array<ArrayBufferLike>
): SurfaceCraftState {
  const totalR = graph.roundRanges.length;
  if (graph.mode !== "round" || totalR < 6 || positions.length < graph.nodes.length * 3) {
    return { embroidery: [], blushDabs: [] };
  }

  // Locate pinched neck (minimum stitch count in middle band for multi-chamber dolls)
  let neckIdx = totalR - 1;
  if (totalR >= 16) {
    let minNeckCnt = Infinity;
    const rMin = Math.floor(totalR * 0.25);
    const rMax = Math.floor(totalR * 0.58);
    for (let r = rMin; r <= rMax; r++) {
      if (graph.roundRanges[r].count < minNeckCnt) {
        minNeckCnt = graph.roundRanges[r].count;
        neckIdx = r;
      }
    }
  }

  const headMaxR = Math.max(3, neckIdx - 1);
  const roundStats: Array<{ r: number; cy: number; rad: number; count: number }> = [];
  let headRadius = 0;
  for (let r = 0; r <= headMaxR; r++) {
    const st = getRoundStats(graph, positions, r);
    if (!st) continue;
    roundStats.push({ r, cy: st.cy, rad: st.rad, count: st.count });
    if (r >= 1 && st.rad > headRadius) {
      headRadius = st.rad;
    }
  }

  const topStat = getRoundStats(graph, positions, 0);
  const neckStat = getRoundStats(graph, positions, neckIdx);
  if (!topStat || !neckStat || roundStats.length < 4) {
    return { embroidery: [], blushDabs: [] };
  }

  headRadius = Math.max(1.2, headRadius);
  const headCenterY = 0.5 * (topStat.cy + neckStat.cy) + 0.12 * headRadius;

  const pickRoundNearY = (targetY: number, minR: number, maxR: number): number => {
    const lo = Math.max(0, Math.min(minR, maxR));
    const hi = Math.min(headMaxR, Math.max(minR, maxR));
    let bestR = lo;
    let bestErr = Infinity;
    for (const s of roundStats) {
      if (s.r < lo || s.r > hi) continue;
      const err = Math.abs(s.cy - targetY);
      if (err < bestErr) {
        bestErr = err;
        bestR = s.r;
      }
    }
    return bestR;
  };

  // 1. Embroidered deep-cocoa eyes (vertical 1-round stitch on upper-mid face, ~+/-0.30 rad)
  const eyeTopR = pickRoundNearY(headCenterY + headRadius * 0.24, 2, Math.max(2, headMaxR - 3));
  const eyeBotR = Math.min(Math.max(eyeTopR + 1, 3), Math.max(eyeTopR + 1, headMaxR - 2));
  const eyeTopIdx = pickStitchAtFrontAzimuth(graph, positions, eyeTopR, 0.30);
  const eyeTopHole: StitchHoleRef = { round: eyeTopR, indexInRound: eyeTopIdx };
  const eyeActualAngle = Math.max(0.22, getStitchFrontAzimuth(graph, positions, eyeTopHole));
  const eyeBotIdx = pickStitchAtFrontAzimuth(graph, positions, eyeBotR, eyeActualAngle);
  const eyeBotHole: StitchHoleRef = { round: eyeBotR, indexInRound: eyeBotIdx };

  const embroidery: EmbroideryStroke[] = [
    {
      id: "default-eyes",
      color: "#3d291e",
      plies: 4,
      symmetric: true,
      points: [eyeTopHole, eyeBotHole]
    }
  ];

  // 2. Cute curved 3-point smile below carrot nose (R9 -> R10 -> R9 centered on front midline)
  const smileBotR = pickRoundNearY(
    headCenterY - headRadius * 0.44,
    Math.min(headMaxR, eyeBotR + 2),
    headMaxR
  );
  const smileCornerR = Math.max(eyeBotR + 1, smileBotR - 1);
  const smileCenterIdx = findFrontCenterStitchInRound(graph, positions, smileBotR);
  if (smileCenterIdx >= 0 && smileCornerR <= headMaxR) {
    const smileCenterHole: StitchHoleRef = { round: smileBotR, indexInRound: smileCenterIdx };
    let rightCornerIdx = pickStitchAtFrontAzimuth(graph, positions, smileCornerR, 0.20);
    let rightCorner: StitchHoleRef = { round: smileCornerR, indexInRound: rightCornerIdx };
    let leftCorner = mirrorStitchHole(graph, positions, rightCorner);
    if (holesEqual(leftCorner, rightCorner)) {
      rightCornerIdx = pickStitchAtFrontAzimuth(graph, positions, smileCornerR, 0.32);
      rightCorner = { round: smileCornerR, indexInRound: rightCornerIdx };
      leftCorner = mirrorStitchHole(graph, positions, rightCorner);
    }

    embroidery.push({
      id: "default-smile",
      color: "#3d291e",
      plies: 2,
      symmetric: false,
      points: [leftCorner, smileCenterHole, rightCorner]
    });
  }

  // 3. Soft rosy peach cheek blush below outer eye
  const blushR = pickRoundNearY(
    headCenterY - headRadius * 0.14,
    eyeBotR,
    Math.max(eyeBotR, headMaxR - 1)
  );
  const blushIdx = pickStitchAtFrontAzimuth(graph, positions, blushR, 0.45);
  const blushDabs: BlushDab[] = [
    {
      id: "default-cheeks",
      anchor: { round: blushR, indexInRound: blushIdx },
      color: "#ee9686",
      radius: 1.55,
      opacity: 0.52,
      symmetric: true
    }
  ];

  return { embroidery, blushDabs };
}

/**
 * Formats embroidery strokes into human-readable 1-indexed crochet sewing recipes, e.g.
 * `"R7#14 → R8#14 (对称)"` or `"R9#15 → R10#16 → R9#17"`.
 */
export function formatEmbroideryRecipe(strokes: EmbroideryStroke[], lang: "zh" | "en"): string[] {
  const symSuffix = lang === "zh" ? " (对称)" : " (symmetric)";
  const lines: string[] = [];

  for (const stroke of strokes) {
    if (!stroke.points || stroke.points.length === 0) continue;
    const path = stroke.points
      .map((pt) => `R${pt.round + 1}#${pt.indexInRound + 1}`)
      .join(" → ");
    lines.push(stroke.symmetric ? `${path}${symSuffix}` : path);
  }

  return lines;
}

/**
 * Computes per-stitch Gaussian yarn-fiber blush pigment tinting across all blush dabs (and their
 * symmetric mirror twins). Returns a flat `Float32Array(n * 4)` storing `(r, g, b, weight)` in
 * Three.js linear RGB with `weight` clamped to `[0, 0.72]`.
 */
export function computeBlushTintMap(
  graph: TopologyGraph,
  positions: Float32Array<ArrayBufferLike>,
  dabs: BlushDab[]
): Float32Array {
  const n = graph.nodes.length;
  const out = new Float32Array(n * 4);
  if (n === 0 || dabs.length === 0 || positions.length < n * 3) {
    return out;
  }

  interface ActiveDab {
    cx: number;
    cy: number;
    cz: number;
    r: number;
    g: number;
    b: number;
    opacity: number;
    invTwoSigmaSq: number;
    cutoffSq: number;
  }

  const active: ActiveDab[] = [];
  const tmpColor = new THREE.Color();

  for (const dab of dabs) {
    const opacity = Math.max(0, Math.min(1, dab.opacity));
    if (opacity <= 1e-4) continue;
    const anchorId = getStitchNodeId(graph, dab.anchor);
    if (anchorId < 0) continue;

    const radius = Math.max(0.15, dab.radius);
    const sigma = Math.max(0.08, radius * BLUSH_SIGMA_RATIO);
    const invTwoSigmaSq = 1 / (2 * sigma * sigma);
    const cutoff = radius * 2.4;
    const cutoffSq = cutoff * cutoff;
    tmpColor.set(dab.color);

    const nodeIds = [anchorId];
    if (dab.symmetric) {
      const mirrorHole = mirrorStitchHole(graph, positions, dab.anchor);
      const mirrorId = getStitchNodeId(graph, mirrorHole);
      if (mirrorId >= 0 && mirrorId !== anchorId) {
        nodeIds.push(mirrorId);
      }
    }

    for (const nid of nodeIds) {
      const o = nid * 3;
      active.push({
        cx: positions[o],
        cy: positions[o + 1],
        cz: positions[o + 2],
        r: tmpColor.r,
        g: tmpColor.g,
        b: tmpColor.b,
        opacity,
        invTwoSigmaSq,
        cutoffSq
      });
    }
  }

  if (active.length === 0) return out;

  for (let i = 0; i < n; i++) {
    const o = i * 3;
    const px = positions[o];
    const py = positions[o + 1];
    const pz = positions[o + 2];

    let sumR = 0;
    let sumG = 0;
    let sumB = 0;
    let sumW = 0;
    let invAlpha = 1;

    for (let d = 0; d < active.length; d++) {
      const dab = active[d];
      const dx = px - dab.cx;
      const dy = py - dab.cy;
      const dz = pz - dab.cz;
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 > dab.cutoffSq) continue;

      const w = dab.opacity * Math.exp(-d2 * dab.invTwoSigmaSq);
      if (w <= 1e-5) continue;

      sumR += dab.r * w;
      sumG += dab.g * w;
      sumB += dab.b * w;
      sumW += w;
      invAlpha *= 1 - w;
    }

    if (sumW > 1e-5) {
      const base = i * 4;
      const combinedW = Math.min(MAX_BLUSH_WEIGHT, 1 - invAlpha);
      out[base] = sumR / sumW;
      out[base + 1] = sumG / sumW;
      out[base + 2] = sumB / sumW;
      out[base + 3] = combinedW;
    }
  }

  return out;
}

function estimateLocalCurvature(
  graph: TopologyGraph,
  positions: Float32Array<ArrayBufferLike>,
  nodeId: number,
  origin: THREE.Vector3,
  normal: THREE.Vector3
): number {
  const nd = graph.nodes[nodeId];
  const minR = Math.max(0, nd.round - 2);
  const maxR = Math.min(graph.roundRanges.length - 1, nd.round + 2);

  let sumKappa = 0;
  let sumWeight = 0;
  for (let r = minR; r <= maxR; r++) {
    const rg = graph.roundRanges[r];
    for (let k = 0; k < rg.count; k++) {
      const j = rg.start + k;
      if (j === nodeId) continue;
      const jo = j * 3;
      const dx = positions[jo] - origin.x;
      const dy = positions[jo + 1] - origin.y;
      const dz = positions[jo + 2] - origin.z;
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < 0.16 || d2 > 6.25) continue;

      const sag = dx * normal.x + dy * normal.y + dz * normal.z;
      // Convex surface bends away from +normal (sag < 0 -> positive kappa = 1 / R)
      const kEst = (-2 * sag) / d2;
      const w = 1 / (0.25 + d2);
      sumKappa += kEst * w;
      sumWeight += w;
    }
  }

  if (sumWeight <= 1e-6) return 0;
  return Math.max(0, Math.min(0.42, sumKappa / sumWeight));
}

function buildLocalTangentBasis(normal: THREE.Vector3): {
  tangent: THREE.Vector3;
  bitangent: THREE.Vector3;
  matrix: THREE.Matrix4;
} {
  const upRef = Math.abs(normal.y) < 0.9 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0);
  const tangent = new THREE.Vector3().crossVectors(upRef, normal);
  if (tangent.lengthSq() < 1e-10) tangent.set(1, 0, 0);
  else tangent.normalize();
  const bitangent = new THREE.Vector3().crossVectors(normal, tangent).normalize();
  const matrix = new THREE.Matrix4().makeBasis(tangent, bitangent, normal);
  return { tangent, bitangent, matrix };
}

function buildCurvedConformalPlaneGeometry(
  diameter: number,
  curvature: number,
  segments = 10
): THREE.PlaneGeometry {
  const geom = new THREE.PlaneGeometry(diameter, diameter, segments, segments);
  if (curvature > 1e-4) {
    const attr = geom.getAttribute("position") as THREE.BufferAttribute;
    const maxSag = diameter * 0.42;
    for (let i = 0; i < attr.count; i++) {
      const u = attr.getX(i);
      const v = attr.getY(i);
      const sag = Math.min(maxSag, 0.5 * curvature * (u * u + v * v));
      attr.setZ(i, -sag);
    }
    attr.needsUpdate = true;
    geom.computeVertexNormals();
  }
  return geom;
}

function buildCurvedConformalRingGeometry(
  innerR: number,
  outerR: number,
  curvature: number,
  thetaSegments = 36
): THREE.RingGeometry {
  const geom = new THREE.RingGeometry(innerR, outerR, thetaSegments, 2);
  if (curvature > 1e-4) {
    const attr = geom.getAttribute("position") as THREE.BufferAttribute;
    const maxSag = outerR * 0.65;
    for (let i = 0; i < attr.count; i++) {
      const u = attr.getX(i);
      const v = attr.getY(i);
      const sag = Math.min(maxSag, 0.5 * curvature * (u * u + v * v));
      attr.setZ(i, -sag);
    }
    attr.needsUpdate = true;
    geom.computeVertexNormals();
  }
  return geom;
}

function buildEmbroideryCurvePoints(
  graph: TopologyGraph,
  positions: Float32Array<ArrayBufferLike>,
  holes: StitchHoleRef[],
  hostSlabRadius = 0.28,
  threadRadius = 0.14
): THREE.Vector3[] {
  const resolved: Array<{ pos: THREE.Vector3; normal: THREE.Vector3; id: number }> = [];
  for (const hole of holes) {
    const id = getStitchNodeId(graph, hole);
    if (id < 0) continue;
    if (resolved.length > 0 && resolved[resolved.length - 1].id === id) continue;
    const o = id * 3;
    resolved.push({
      id,
      pos: new THREE.Vector3(positions[o], positions[o + 1], positions[o + 2]),
      normal: computeOutwardNormalForNode(graph, positions, id)
    });
  }

  if (resolved.length < 2) return [];

  const curvePts: THREE.Vector3[] = [];
  const pushUnique = (pt: THREE.Vector3) => {
    if (curvePts.length === 0 || curvePts[curvePts.length - 1].distanceToSquared(pt) > 1e-6) {
      curvePts.push(pt);
    }
  };

  const count = resolved.length;
  for (let i = 0; i < count - 1; i++) {
    const a = resolved[i];
    const b = resolved[i + 1];
    const segLen = a.pos.distanceTo(b.pos);
    if (segLen < 1e-4) continue;

    // Dynamic yarn-thickness contact lift: entry/exit tuck snugly into host stitch holes,
    // mid-span rests flush on host outer wool fuzz (`hostSlabRadius + threadRadius * 0.28`) with zero wire arch!
    const holeTuck = Math.max(0.08, hostSlabRadius * 0.45);
    const proudSeat = hostSlabRadius + threadRadius * 0.24;
    const startLift = i === 0 ? holeTuck : proudSeat;
    const endLift = i === count - 2 ? holeTuck : proudSeat;

    // Exact spherical chord-sag compensation so stitches arching across curved faces stay flush
    const dotN = Math.max(-1, Math.min(1, a.normal.dot(b.normal)));
    const angle = Math.acos(dotN);
    const chordBulge = Math.min(0.65, 0.5 * segLen * Math.tan(0.25 * angle));

    const pStart = a.pos.clone().addScaledVector(a.normal, startLift);
    pushUnique(pStart);

    const nMid = a.normal.clone().add(b.normal);
    if (nMid.lengthSq() < 1e-8) nMid.copy(a.normal);
    else nMid.normalize();

    const nQ1 = a.normal.clone().lerp(nMid, 0.5).normalize();
    const nQ3 = nMid.clone().lerp(b.normal, 0.5).normalize();

    const liftQ1 = proudSeat * 0.96 + chordBulge * 0.68;
    const liftMid = proudSeat + 0.03 + chordBulge * 0.92;
    const liftQ3 = proudSeat * 0.96 + chordBulge * 0.68;

    pushUnique(a.pos.clone().lerp(b.pos, 0.25).addScaledVector(nQ1, liftQ1));
    pushUnique(a.pos.clone().lerp(b.pos, 0.50).addScaledVector(nMid, liftMid));
    pushUnique(a.pos.clone().lerp(b.pos, 0.75).addScaledVector(nQ3, liftQ3));

    if (i === count - 2) {
      pushUnique(b.pos.clone().addScaledVector(b.normal, endLift));
    }
  }

  return curvePts;
}

function createYarnTubeMesh(
  curvePts: THREE.Vector3[],
  radius: number,
  material: THREE.Material,
  castShadow = true
): THREE.Mesh | null {
  if (curvePts.length < 2) return null;
  const curve = new THREE.CatmullRomCurve3(curvePts, false, "centripetal", 0.5);
  const arcLen = Math.max(0.2, curve.getLength());
  const tubularSegs = Math.max(14, Math.min(72, Math.round(arcLen * 12)));
  const geom = new THREE.TubeGeometry(curve, tubularSegs, radius, 12, false);
  const uv = geom.getAttribute("uv") as THREE.BufferAttribute;
  for (let i = 0; i < uv.count; i++) {
    uv.setX(i, uv.getX(i) * arcLen * 0.95);
  }
  uv.needsUpdate = true;
  const mesh = new THREE.Mesh(geom, material);
  mesh.castShadow = castShadow;
  mesh.receiveShadow = castShadow;
  return mesh;
}

/**
 * Builds the complete Three.js scene group for anchor-bound stitch-hole embroidery strokes,
 * conformal powdery blush decals, and live interactive embroidery / blush cursor previews.
 */
export function buildSurfaceCraftSceneGroup(
  graph: TopologyGraph,
  positions: Float32Array<ArrayBufferLike>,
  state: SurfaceCraftState,
  yarnMaterial: THREE.MeshPhysicalMaterial,
  opts?: SurfaceCraftBuildOptions
): THREE.Group {
  const group = new THREE.Group();
  group.name = "surface-craft-group";

  if (graph.nodes.length === 0 || positions.length < graph.nodes.length * 3) {
    return group;
  }

  // Per-rebuild cloned yarn materials keyed by hex color (disposed cleanly by disposeSurfaceCraftGroup)
  const strokeMats = new Map<string, THREE.MeshPhysicalMaterial>();
  const getStrokeYarnMat = (hex: string): THREE.MeshPhysicalMaterial => {
    const key = hex.toLowerCase();
    let mat = strokeMats.get(key);
    if (!mat) {
      mat = yarnMaterial.clone();
      mat.color.set(hex);
      strokeMats.set(key, mat);
    }
    return mat;
  };

  const hostSlab = Math.max(0.14, opts?.hostSlabRadius ?? 0.28);

  // --- 1. Stitch-Hole Embroidery Strokes ---
  for (const stroke of state.embroidery) {
    if (!stroke.points || stroke.points.length < 2) continue;
    const radius = stroke.plies === 4 ? 0.16 : 0.105;
    const mat = getStrokeYarnMat(stroke.color);

    const primaryPts = buildEmbroideryCurvePoints(graph, positions, stroke.points, hostSlab, radius);
    const primaryMesh = createYarnTubeMesh(primaryPts, radius, mat, true);
    if (primaryMesh) {
      primaryMesh.userData.craftKind = "embroidery";
      primaryMesh.userData.strokeId = stroke.id;
      group.add(primaryMesh);
    }

    if (stroke.symmetric) {
      const mirroredHoles = stroke.points.map((pt) => mirrorStitchHole(graph, positions, pt));
      if (!strokeSequencesEquivalent(stroke.points, mirroredHoles)) {
        const mirrorPts = buildEmbroideryCurvePoints(graph, positions, mirroredHoles, hostSlab, radius);
        const mirrorMesh = createYarnTubeMesh(mirrorPts, radius, mat, true);
        if (mirrorMesh) {
          mirrorMesh.userData.craftKind = "embroidery";
          mirrorMesh.userData.strokeId = `${stroke.id}:mirror`;
          group.add(mirrorMesh);
        }
      }
    }
  }

  // --- 2. Conformal Powdery Radial Blush Decals ---
  if (state.blushDabs.length > 0) {
    const blushTex = getSharedBlushPowderTexture();

    const addBlushPatch = (hole: StitchHoleRef, dab: BlushDab, suffix: string) => {
      const id = getStitchNodeId(graph, hole);
      if (id < 0) return;
      const opacity = Math.max(0, Math.min(1, dab.opacity));
      if (opacity <= 1e-4) return;

      const o = id * 3;
      const origin = new THREE.Vector3(positions[o], positions[o + 1], positions[o + 2]);
      const normal = computeOutwardNormalForNode(graph, positions, id);
      const curvature = estimateLocalCurvature(graph, positions, id, origin, normal);
      const { matrix } = buildLocalTangentBasis(normal);

      const patchRadius = Math.max(0.45, dab.radius * 1.12);
      const geom = buildCurvedConformalPlaneGeometry(patchRadius * 2, curvature, 10);
      const mat = new THREE.MeshStandardMaterial({
        color: new THREE.Color(dab.color),
        map: blushTex,
        roughness: 0.98,
        metalness: 0.0,
        transparent: true,
        opacity: Math.max(0, Math.min(0.65, opacity * 0.38)),
        depthWrite: false,
        polygonOffset: true,
        polygonOffsetFactor: -2,
        polygonOffsetUnits: -2,
        side: THREE.DoubleSide
      });

      const patch = new THREE.Mesh(geom, mat);
      patch.position.copy(origin).addScaledVector(normal, hostSlab + 0.04);
      patch.quaternion.setFromRotationMatrix(matrix);
      patch.renderOrder = 2;
      patch.castShadow = false;
      patch.receiveShadow = false;
      patch.userData.craftKind = "blush-decal";
      patch.userData.dabId = `${dab.id}${suffix}`;
      group.add(patch);
    };

    for (const dab of state.blushDabs) {
      addBlushPatch(dab.anchor, dab, "");
      if (dab.symmetric) {
        const mirrorHole = mirrorStitchHole(graph, positions, dab.anchor);
        if (!holesEqual(dab.anchor, mirrorHole)) {
          addBlushPatch(mirrorHole, dab, ":mirror");
        }
      }
    }
  }

  // --- 3. Interactive Embroidery Hover & Pending Stroke Preview ---
  const pendingPoints = opts?.pendingPoints ?? [];
  const pendingColor = opts?.pendingColor ?? "#b85337";
  const pendingSymmetric = Boolean(opts?.pendingSymmetric);
  const hoverHole = opts?.hoverHole ?? null;

  const addPinMarker = (
    hole: StitchHoleRef,
    colorHex: string,
    radius: number,
    opacity: number,
    withRing: boolean
  ) => {
    const id = getStitchNodeId(graph, hole);
    if (id < 0) return;
    const o = id * 3;
    const origin = new THREE.Vector3(positions[o], positions[o + 1], positions[o + 2]);
    const normal = computeOutwardNormalForNode(graph, positions, id);

    const pinMat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(colorHex),
      transparent: opacity < 0.99,
      opacity,
      depthWrite: opacity >= 0.99
    });
    const pin = new THREE.Mesh(new THREE.SphereGeometry(radius, 12, 10), pinMat);
    pin.position.copy(origin).addScaledVector(normal, 0.48);
    pin.renderOrder = 4;
    pin.userData.craftKind = "preview-pin";
    group.add(pin);

    if (withRing) {
      const { matrix } = buildLocalTangentBasis(normal);
      const ringMat = new THREE.MeshBasicMaterial({
        color: new THREE.Color("#faf6ef"),
        transparent: true,
        opacity: Math.min(0.92, opacity),
        depthWrite: false,
        side: THREE.DoubleSide
      });
      const ring = new THREE.Mesh(new THREE.RingGeometry(radius * 1.35, radius * 1.95, 24), ringMat);
      ring.position.copy(origin).addScaledVector(normal, 0.44);
      ring.quaternion.setFromRotationMatrix(matrix);
      ring.renderOrder = 3;
      ring.userData.craftKind = "preview-ring";
      group.add(ring);
    }
  };

  if (hoverHole) {
    addPinMarker(hoverHole, "#b85337", 0.15, 0.95, true);
    if (pendingSymmetric) {
      const mirrorHover = mirrorStitchHole(graph, positions, hoverHole);
      if (!holesEqual(hoverHole, mirrorHover)) {
        addPinMarker(mirrorHover, "#d48a72", 0.13, 0.65, true);
      }
    }
  }

  for (const pt of pendingPoints) {
    addPinMarker(pt, pendingColor, 0.16, 1.0, false);
    if (pendingSymmetric) {
      const mirrorPt = mirrorStitchHole(graph, positions, pt);
      if (!holesEqual(pt, mirrorPt)) {
        addPinMarker(mirrorPt, pendingColor, 0.13, 0.68, false);
      }
    }
  }

  const addPreviewStroke = (holes: StitchHoleRef[], isDashed: boolean, opacity: number) => {
    const pts = buildEmbroideryCurvePoints(graph, positions, holes);
    if (pts.length < 2) return;
    if (isDashed) {
      const curve = new THREE.CatmullRomCurve3(pts, false, "centripetal", 0.5);
      const sampled = curve.getPoints(Math.max(12, pts.length * 4));
      const geom = new THREE.BufferGeometry().setFromPoints(sampled);
      const mat = new THREE.LineDashedMaterial({
        color: new THREE.Color(pendingColor),
        dashSize: 0.24,
        gapSize: 0.14,
        transparent: true,
        opacity,
        depthWrite: false
      });
      const line = new THREE.Line(geom, mat);
      line.computeLineDistances();
      line.renderOrder = 4;
      line.userData.craftKind = "preview-line";
      group.add(line);
    } else {
      const mat = new THREE.MeshBasicMaterial({
        color: new THREE.Color(pendingColor),
        transparent: true,
        opacity,
        depthWrite: false
      });
      const tube = createYarnTubeMesh(pts, 0.09, mat, false);
      if (tube) {
        tube.renderOrder = 4;
        tube.userData.craftKind = "preview-tube";
        group.add(tube);
      }
    }
  };

  if (pendingPoints.length >= 2) {
    addPreviewStroke(pendingPoints, false, 0.82);
    if (pendingSymmetric) {
      const mirrorPending = pendingPoints.map((pt) => mirrorStitchHole(graph, positions, pt));
      if (!strokeSequencesEquivalent(pendingPoints, mirrorPending)) {
        addPreviewStroke(mirrorPending, false, 0.52);
      }
    }
  }

  if (pendingPoints.length >= 1 && hoverHole) {
    const lastPt = pendingPoints[pendingPoints.length - 1];
    if (!holesEqual(lastPt, hoverHole)) {
      const seg = [lastPt, hoverHole];
      addPreviewStroke(seg, true, 0.90);
      if (pendingSymmetric) {
        const mirrorSeg = seg.map((pt) => mirrorStitchHole(graph, positions, pt));
        if (!strokeSequencesEquivalent(seg, mirrorSeg)) {
          addPreviewStroke(mirrorSeg, true, 0.56);
        }
      }
    }
  }

  // --- 4. Blush Brush Preview Ring ---
  const brush = opts?.brushPreview ?? null;
  if (brush) {
    const addBrushRing = (hole: StitchHoleRef, opacityScale: number) => {
      const id = getStitchNodeId(graph, hole);
      if (id < 0) return;
      const o = id * 3;
      const origin = new THREE.Vector3(positions[o], positions[o + 1], positions[o + 2]);
      const normal = computeOutwardNormalForNode(graph, positions, id);
      const curvature = estimateLocalCurvature(graph, positions, id, origin, normal);
      const { matrix } = buildLocalTangentBasis(normal);

      const outerR = Math.max(0.35, brush.radius);
      const innerR = Math.max(0.18, outerR - 0.14);
      const ringGeom = buildCurvedConformalRingGeometry(innerR, outerR, curvature, 36);
      const ringMat = new THREE.MeshBasicMaterial({
        color: new THREE.Color(brush.color),
        transparent: true,
        opacity: 0.72 * opacityScale,
        depthWrite: false,
        side: THREE.DoubleSide
      });
      const ringMesh = new THREE.Mesh(ringGeom, ringMat);
      ringMesh.position.copy(origin).addScaledVector(normal, 0.42);
      ringMesh.quaternion.setFromRotationMatrix(matrix);
      ringMesh.renderOrder = 4;
      ringMesh.userData.craftKind = "brush-preview-ring";
      group.add(ringMesh);

      const discGeom = buildCurvedConformalRingGeometry(0.01, innerR, curvature, 32);
      const discMat = new THREE.MeshBasicMaterial({
        color: new THREE.Color(brush.color),
        transparent: true,
        opacity: 0.18 * opacityScale,
        depthWrite: false,
        side: THREE.DoubleSide
      });
      const discMesh = new THREE.Mesh(discGeom, discMat);
      discMesh.position.copy(origin).addScaledVector(normal, 0.40);
      discMesh.quaternion.setFromRotationMatrix(matrix);
      discMesh.renderOrder = 3;
      discMesh.userData.craftKind = "brush-preview-disc";
      group.add(discMesh);
    };

    addBrushRing(brush.hole, 1.0);
    if (brush.symmetric) {
      const mirrorBrushHole = mirrorStitchHole(graph, positions, brush.hole);
      if (!holesEqual(brush.hole, mirrorBrushHole)) {
        addBrushRing(mirrorBrushHole, 0.68);
      }
    }
  }

  return group;
}

/**
 * Cleanly disposes all per-rebuild geometries and cloned materials inside a `SurfaceCraft` group
 * while keeping `sharedYarnMat` and the shared cached powdery blush `CanvasTexture` alive.
 */
export function disposeSurfaceCraftGroup(
  group: THREE.Group,
  sharedYarnMat: THREE.MeshPhysicalMaterial
): void {
  const disposedGeoms = new Set<THREE.BufferGeometry>();
  const disposedMats = new Set<THREE.Material>();

  group.traverse((obj) => {
    if (obj instanceof THREE.Mesh || obj instanceof THREE.Line || obj instanceof THREE.LineSegments) {
      const geom = obj.geometry as THREE.BufferGeometry | undefined;
      if (geom && !disposedGeoms.has(geom)) {
        disposedGeoms.add(geom);
        geom.dispose();
      }
      const mats = Array.isArray(obj.material)
        ? obj.material
        : obj.material
        ? [obj.material]
        : [];
      for (const mat of mats) {
        if (mat !== sharedYarnMat && !disposedMats.has(mat)) {
          disposedMats.add(mat);
          mat.dispose();
        }
      }
    }
  });

  group.clear();
}
