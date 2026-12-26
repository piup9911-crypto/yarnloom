import * as THREE from "three";
import type { TopologyGraph, YarnStyle } from "../core/types";

// ============================================================================
// 1. Shared Layer Thickness Registry (Red-Core / Yellow-Halo Envelope)
// ============================================================================

export interface LayerThicknessProfile {
  body: number;
  hood: number;
  scarf: number;
  earmuff: number;
  goggle: number;
  nose: number;
  arm: number;
}

export type LayerThicknessSpec = LayerThicknessProfile;

/**
 * Computes explicit uniform half-thicknesses (`R_slab`, the Yellow Halo radius around each
 * Red 1D centerline wire) for every crochet layer. Even thin 2-ply split yarns keep a clean
 * strictly positive `R_slab > 0`.
 */
export function computeLayerThicknessProfile(yarnPlumpness: number): LayerThicknessProfile {
  const raw = Number.isFinite(yarnPlumpness) ? yarnPlumpness : 1.0;
  const p = Math.max(0.75, Math.min(1.5, raw));
  return {
    body: 0.28 * p,
    hood: 0.24 * p,
    scarf: 0.22 * p,
    earmuff: 0.22 * p,
    goggle: 0.20 * p,
    nose: 0.16 * p,
    arm: 0.16 * p
  };
}

/**
 * Clamps the normal-axis scale of 3D instanced stitches so rendered yarn peaks stay strictly
 * within their own Yellow Halo envelope (`R_slab`) without collapsing into flat pancakes.
 */
export function clampStitchNormalScale(targetSlabRadius: number, measuredOuter: number): number {
  return Math.min(1.0, Math.max(0.28, targetSlabRadius / Math.max(0.1, measuredOuter)));
}

/**
 * Minimum allowed centerline-to-centerline distance between Layer A (`rA`) and Layer B (`rB`)
 * so Yellow Halo A kisses Yellow Halo B cleanly with mathematically zero inter-layer clipping.
 */
export function minLayerSeparation(rA: number, rB: number, pressEps = 0.02): number {
  return Math.max(0.05, rA + rB - pressEps);
}

// ============================================================================
// 2. Procedural 1-Stitch-Per-Tile High-Relief Knit Texture Set
// ============================================================================

export interface KnitStitchTextureSet {
  albedoMap: THREE.CanvasTexture;
  bumpMap: THREE.CanvasTexture;
  normalMap: THREE.CanvasTexture;
  roughnessMap: THREE.CanvasTexture;
  dispose: () => void;
}

interface StrandSpec {
  pts: ReadonlyArray<readonly [number, number]>;
  radius: number;
  baseHeight: number;
  peakHeight: number;
  twistFreq: number;
  taperEnds: boolean;
  wrapU: boolean;
  wrapV: boolean;
}

const KNIT_TEXTURE_SIZE = 256;
const knitTextureCache = new Map<YarnStyle, KnitStitchTextureSet>();
let knitTexturesUnavailable = false;

function clamp01(v: number): number {
  return v <= 0 ? 0 : v >= 1 ? 1 : v;
}

function hash2D(x: number, y: number): number {
  const n = Math.sin(x * 127.1 + y * 311.7) * 43758.5453123;
  return n - Math.floor(n);
}

/**
 * Evaluates closest distance, normalized arc-length `tAlong` in [0, 1], and signed
 * transverse coordinate `sCross` in [-1, 1] from `(u, v)` to a piecewise linear yarn strand.
 */
interface StrandEvalResult {
  distNorm: number;
  tAlong: number;
  sCross: number;
}

const STRAND_EVAL_SCRATCH: StrandEvalResult = {
  distNorm: 99,
  tAlong: 0,
  sCross: 0
};

function evalPolylineStrand(
  u: number,
  v: number,
  pts: ReadonlyArray<readonly [number, number]>,
  radius: number,
  out: StrandEvalResult
): void {
  const segCount = pts.length - 1;
  let bestD2 = Infinity;
  let bestT = 0;
  let bestCross = 0;

  for (let i = 0; i < segCount; i++) {
    const ax = pts[i][0];
    const ay = pts[i][1];
    const bx = pts[i + 1][0];
    const by = pts[i + 1][1];
    const abx = bx - ax;
    const aby = by - ay;
    const abLenSq = abx * abx + aby * aby;
    const apx = u - ax;
    const apy = v - ay;

    const localT = abLenSq > 1e-10 ? clamp01((apx * abx + apy * aby) / abLenSq) : 0;
    const qx = ax + abx * localT;
    const qy = ay + aby * localT;
    const dx = u - qx;
    const dy = v - qy;
    const d2 = dx * dx + dy * dy;

    if (d2 < bestD2) {
      bestD2 = d2;
      bestT = (i + localT) / segCount;
      const abLen = Math.sqrt(abLenSq) || 1;
      // Signed perpendicular offset normalized by strand radius
      bestCross = (abx * dy - aby * dx) / (abLen * radius);
    }
  }

  out.distNorm = Math.sqrt(bestD2) / radius;
  out.tAlong = bestT;
  out.sCross = bestCross;
}

function getStrandsForStyle(yarnStyle: YarnStyle): readonly StrandSpec[] {
  // Soft plump interlocking horizontal stitch collar (~96% full cotton coverage, NO hollow wicker gaps!)
  const topBraidBack: StrandSpec = {
    pts: [
      [-0.08, 0.95],
      [0.32, 0.98],
      [0.72, 0.95],
      [1.10, 0.93]
    ],
    radius: 0.155,
    baseHeight: 0.44,
    peakHeight: 0.76,
    twistFreq: 2.2,
    taperEnds: false,
    wrapU: true,
    wrapV: true
  };

  const topBraidFront: StrandSpec = {
    pts: [
      [-0.10, 0.87],
      [0.26, 0.92],
      [0.66, 0.91],
      [1.06, 0.86]
    ],
    radius: 0.165,
    baseHeight: 0.50,
    peakHeight: 0.84,
    twistFreq: 2.4,
    taperEnds: false,
    wrapU: true,
    wrapV: true
  };

  // Plush cotton side-tuck cushion bridging adjacent stitch columns smoothly (zero dark side chasms!)
  const sideCushion: StrandSpec = {
    pts: [
      [-0.04, 0.30],
      [0.02, 0.50],
      [-0.04, 0.70]
    ],
    radius: 0.21,
    baseHeight: 0.36,
    peakHeight: 0.64,
    twistFreq: 1.6,
    taperEnds: true,
    wrapU: true,
    wrapV: false
  };

  if (yarnStyle === "yu") {
    // 十字短针 (4-ply Milk-Cotton YU): fat, soft, tightly-packed pillowy X beads filling ~95% of cell!
    return [
      sideCushion,
      // Lower plush base pillow tucking into previous round
      {
        pts: [
          [0.08, 0.08],
          [0.50, 0.12],
          [0.92, 0.08]
        ],
        radius: 0.21,
        baseHeight: 0.40,
        peakHeight: 0.68,
        twistFreq: 1.8,
        taperEnds: true,
        wrapU: true,
        wrapV: false
      },
      topBraidBack,
      topBraidFront,
      // Fat soft under-leg (\): spans full stitch width snugly from bottom-left to top-right
      {
        pts: [
          [0.14, 0.08],
          [0.34, 0.34],
          [0.62, 0.58],
          [0.84, 0.80]
        ],
        radius: 0.255,
        baseHeight: 0.48,
        peakHeight: 0.86,
        twistFreq: 2.6,
        taperEnds: true,
        wrapU: false,
        wrapV: false
      },
      // Fat soft over-leg (/): crosses gently & plumply over the under-leg like real combed milk cotton!
      {
        pts: [
          [0.86, 0.08],
          [0.64, 0.35],
          [0.36, 0.59],
          [0.16, 0.80]
        ],
        radius: 0.265,
        baseHeight: 0.54,
        peakHeight: 0.98,
        twistFreq: 2.6,
        taperEnds: true,
        wrapU: false,
        wrapV: false
      }
    ];
  }

  // 普通短针 (4-ply Milk-Cotton YO): plump soft V-pillows with gentle readable center crease
  return [
    sideCushion,
    {
      pts: [
        [0.16, 0.08],
        [0.50, 0.14],
        [0.84, 0.08]
      ],
      radius: 0.21,
      baseHeight: 0.40,
      peakHeight: 0.70,
      twistFreq: 1.8,
      taperEnds: true,
      wrapU: true,
      wrapV: false
    },
    topBraidBack,
    topBraidFront,
    {
      pts: [
        [0.42, 0.08],
        [0.24, 0.36],
        [0.20, 0.60],
        [0.28, 0.82]
      ],
      radius: 0.255,
      baseHeight: 0.48,
      peakHeight: 0.94,
      twistFreq: 2.6,
      taperEnds: true,
      wrapU: false,
      wrapV: false
    },
    {
      pts: [
        [0.58, 0.08],
        [0.76, 0.36],
        [0.80, 0.60],
        [0.72, 0.82]
      ],
      radius: 0.255,
      baseHeight: 0.48,
      peakHeight: 0.92,
      twistFreq: 2.6,
      taperEnds: true,
      wrapU: false,
      wrapV: false
    }
  ];
}

/**
 * Generates and caches a 256×256 seamless 1-stitch-per-tile `CanvasTexture` set
 * (`albedoMap`, `bumpMap`, `normalMap`, `roughnessMap`) for `"yu"` (cross-stitch `X`) or
 * `"yo"` (classic `V`). Node-test-safe: returns `null` cleanly when DOM Canvas is absent.
 */
export function createKnitStitchTextures(yarnStyle: YarnStyle): KnitStitchTextureSet | null {
  const cached = knitTextureCache.get(yarnStyle);
  if (cached) return cached;
  if (knitTexturesUnavailable) return null;

  if (typeof document === "undefined" || typeof document.createElement !== "function") {
    return null;
  }

  const size = KNIT_TEXTURE_SIZE;

  const makeCanvas = (): { canvas: HTMLCanvasElement; ctx: CanvasRenderingContext2D } | null => {
    try {
      const canvas = document.createElement("canvas");
      canvas.width = size;
      canvas.height = size;
      const ctx = canvas.getContext("2d");
      if (!ctx) return null;
      return { canvas, ctx };
    } catch {
      return null;
    }
  };

  const aPair = makeCanvas();
  const bPair = makeCanvas();
  const nPair = makeCanvas();
  const rPair = makeCanvas();
  if (!aPair || !bPair || !nPair || !rPair) {
    knitTexturesUnavailable = true;
    return null;
  }

  const strands = getStrandsForStyle(yarnStyle);
  const pixelCount = size * size;
  const heightField = new Float32Array(pixelCount);
  const aoField = new Float32Array(pixelCount);
  const fiberField = new Float32Array(pixelCount);

  // Pass 1: Synthesize seamless 4-ply crochet heightfield & contact AO
  for (let py = 0; py < size; py++) {
    // Canvas y=0 maps to UV v=1 (top of stitch) when THREE.CanvasTexture flipY=true
    const v = 1.0 - (py + 0.5) / size;
    const rowOff = py * size;

    for (let px = 0; px < size; px++) {
      const u = (px + 0.5) / size;

      // Warm cushioned cotton under-bed: tiny soft pinprick dimples at 4-stitch corners, NEVER dark hollow holes!
      const cornerU = Math.sin(u * Math.PI);
      const cornerV = Math.sin(clamp01(v / 0.88) * Math.PI);
      let h = 0.26 + 0.24 * cornerU * cornerV;
      let ao = 0.24 + 0.30 * cornerU * cornerV;
      let fiberVal = 0.5;

      // For YO stitches, gently deepen the vertical central V-cleft so V legs separate cleanly
      if (yarnStyle === "yo" && v > 0.18 && v < 0.74) {
        const du = (u - 0.5) / 0.11;
        const cleft = Math.exp(-du * du);
        h -= 0.04 * cleft;
        ao -= 0.07 * cleft;
      }

      for (let sIdx = 0; sIdx < strands.length; sIdx++) {
        const st = strands[sIdx];
        let bestDist = 99;
        let bestT = 0;
        let bestCross = 0;

        const uShifts = st.wrapU ? [-1, 0, 1] : [0];
        const vShifts = st.wrapV ? [-1, 0] : [0];

        for (let vi = 0; vi < vShifts.length; vi++) {
          const sv = v - vShifts[vi];
          for (let ui = 0; ui < uShifts.length; ui++) {
            const su = u - uShifts[ui];
            evalPolylineStrand(su, sv, st.pts, st.radius, STRAND_EVAL_SCRATCH);
            if (STRAND_EVAL_SCRATCH.distNorm < bestDist) {
              bestDist = STRAND_EVAL_SCRATCH.distNorm;
              bestT = STRAND_EVAL_SCRATCH.tAlong;
              bestCross = STRAND_EVAL_SCRATCH.sCross;
            }
          }
        }

        if (bestDist < 1.0) {
          // Smooth cylindrical yarn cross-section + subtle end tuck taper
          const cyl = Math.sqrt(Math.max(0, 1 - bestDist * bestDist));
          const endTaper = st.taperEnds
            ? 0.78 + 0.22 * Math.sin(clamp01(bestT) * Math.PI)
            : 1.0;

          // Soft brushed 4-ply combed-cotton ply undulations + fine fuzzy fiber grain (NOT harsh hemp rope!)
          const plyPhase = (bestT * st.twistFreq + bestCross * 0.55) * Math.PI * 2;
          const plyWave = 0.5 + 0.5 * Math.sin(plyPhase);
          const plySoft = 0.5 + 0.5 * plyWave;

          const microPhase = (bestT * 28.0 + bestCross * 5.2) * Math.PI * 2;
          const micro = 0.5 + 0.5 * Math.sin(microPhase);
          const fuzz = hash2D(px * 0.7 + sIdx * 13, py * 0.7) - 0.5;

          const strandH =
            (st.baseHeight + (st.peakHeight - st.baseHeight) * Math.pow(cyl, 0.78)) *
            endTaper *
            (0.93 + 0.045 * plySoft + 0.022 * micro + fuzz * 0.025);

          const strandAo = clamp01(
            (0.36 + 0.64 * Math.pow(cyl, 0.58)) *
              (0.94 + 0.06 * endTaper) -
              (1 - plyWave) * 0.045 +
              (micro - 0.5) * 0.025 +
              fuzz * 0.035
          );

          if (strandH > h) {
            // Plush soft-edged fiber transition (zero razor-sharp CGI tube seams!)
            const blendEdge = clamp01((1.0 - bestDist) * 2.8);
            h = h * (1 - blendEdge) + strandH * blendEdge;
            ao = ao * (1 - blendEdge) + strandAo * blendEdge;
            fiberVal = micro;
          }
        } else if (bestDist < 1.32 && st.peakHeight > h + 0.08) {
          const penumbra = 1.0 - (bestDist - 1.0) / 0.32;
          ao *= 1.0 - 0.14 * penumbra * penumbra;
        }
      }

      // Authentic pinpoint stitch-hole dimple ONLY where 4 neighboring stitches intersect (tiny soft dot, NOT a hollow basket window!)
      const duCorner = Math.min(u, 1.0 - u);
      const dvCorner = Math.min(v, Math.abs(v - 0.84));
      const cornerPinD2 = duCorner * duCorner + dvCorner * dvCorner;
      const pinDimple = Math.exp(-cornerPinD2 / (0.11 * 0.11));
      h = Math.max(0.12, h - pinDimple * 0.34);
      ao = Math.max(0.18, ao * (1.0 - pinDimple * 0.62));

      const idx = rowOff + px;
      heightField[idx] = clamp01(h);
      aoField[idx] = clamp01(ao);
      fiberField[idx] = fiberVal;
    }
  }

  // Pass 2: Encode Albedo (AO-shaded cotton), Bump, Sobel Normal Map, and Matte Roughness
  const aImg = aPair.ctx.createImageData(size, size);
  const bImg = bPair.ctx.createImageData(size, size);
  const nImg = nPair.ctx.createImageData(size, size);
  const rImg = rPair.ctx.createImageData(size, size);

  const normalStrength = 2.35;

  const sampleH = (x: number, y: number): number => {
    const wx = ((x % size) + size) % size;
    const wy = ((y % size) + size) % size;
    return heightField[wy * size + wx];
  };

  for (let py = 0; py < size; py++) {
    const rowOff = py * size;
    for (let px = 0; px < size; px++) {
      const idx = rowOff + px;
      const p4 = idx * 4;

      const h = heightField[idx];
      const ao = aoField[idx];
      const grain = (hash2D(px, py) - 0.5) * 0.04;

      // Albedo: luminous combed milk-cotton crests (246..255), gentle warm valleys (198..224 — NO dark holes!)
      const lum = Math.max(
        180,
        Math.min(255, Math.round(182 + ao * 73 + (fiberField[idx] - 0.5) * 5 + grain * 20))
      );
      aImg.data[p4] = lum;
      aImg.data[p4 + 1] = lum;
      aImg.data[p4 + 2] = Math.max(165, lum - 2);
      aImg.data[p4 + 3] = 255;

      // Bump: high-contrast relief 0..255
      const bumpVal = Math.max(0, Math.min(255, Math.round(clamp01((h - 0.16) / 0.82 + grain * 0.4) * 255)));
      bImg.data[p4] = bumpVal;
      bImg.data[p4 + 1] = bumpVal;
      bImg.data[p4 + 2] = bumpVal;
      bImg.data[p4 + 3] = 255;

      // Normal: 3x3 periodic Sobel gradient on heightField (OpenGL tangent-space +X right, +Y up/+v)
      const tl = sampleH(px - 1, py - 1);
      const tc = sampleH(px, py - 1);
      const tr = sampleH(px + 1, py - 1);
      const ml = sampleH(px - 1, py);
      const mr = sampleH(px + 1, py);
      const bl = sampleH(px - 1, py + 1);
      const bc = sampleH(px, py + 1);
      const br = sampleH(px + 1, py + 1);

      const gx = -tl + tr - 2 * ml + 2 * mr - bl + br;
      const gy = -tl - 2 * tc - tr + bl + 2 * bc + br;

      let nx = -gx * normalStrength;
      let ny = gy * normalStrength;
      let nz = 1.0;
      const invLen = 1 / Math.hypot(nx, ny, nz);
      nx *= invLen;
      ny *= invLen;
      nz *= invLen;

      nImg.data[p4] = Math.max(0, Math.min(255, Math.round((nx * 0.5 + 0.5) * 255)));
      nImg.data[p4 + 1] = Math.max(0, Math.min(255, Math.round((ny * 0.5 + 0.5) * 255)));
      nImg.data[p4 + 2] = Math.max(0, Math.min(255, Math.round((nz * 0.5 + 0.5) * 255)));
      nImg.data[p4 + 3] = 255;

      // Roughness: fuzzy matte cotton 215..255
      const roughVal = Math.max(
        215,
        Math.min(255, Math.round(252 - h * 34 + grain * 20))
      );
      rImg.data[p4] = roughVal;
      rImg.data[p4 + 1] = roughVal;
      rImg.data[p4 + 2] = roughVal;
      rImg.data[p4 + 3] = 255;
    }
  }

  aPair.ctx.putImageData(aImg, 0, 0);
  bPair.ctx.putImageData(bImg, 0, 0);
  nPair.ctx.putImageData(nImg, 0, 0);
  rPair.ctx.putImageData(rImg, 0, 0);

  const setupTex = (canvas: HTMLCanvasElement, isColor: boolean): THREE.CanvasTexture => {
    const tex = new THREE.CanvasTexture(canvas);
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(1.0, 1.0);
    if (isColor) tex.colorSpace = THREE.SRGBColorSpace;
    tex.needsUpdate = true;
    return tex;
  };

  const albedoMap = setupTex(aPair.canvas, true);
  const bumpMap = setupTex(bPair.canvas, false);
  const normalMap = setupTex(nPair.canvas, false);
  const roughnessMap = setupTex(rPair.canvas, false);

  const set: KnitStitchTextureSet = {
    albedoMap,
    bumpMap,
    normalMap,
    roughnessMap,
    dispose: () => {
      if (knitTextureCache.get(yarnStyle) === set) {
        knitTextureCache.delete(yarnStyle);
      }
      albedoMap.dispose();
      bumpMap.dispose();
      normalMap.dispose();
      roughnessMap.dispose();
    }
  };

  knitTextureCache.set(yarnStyle, set);
  return set;
}

// ============================================================================
// 3. Shared Generic Topology-to-Manifold Shell Geometry Pipeline
// ============================================================================

interface AlignedRound {
  roundIndex: number;
  verts: number[];
  isOpen: boolean;
}

interface BandStripRecord {
  kind: "closed" | "open";
  aSeq: number[];
  bSeq: number[];
}

interface TopologyShellData {
  nodeCount: number;
  totalVerts: number;
  rawPos: Float32Array;
  vNorm: Float32Array;
  flipWinding: boolean;
  isFullyClosed: boolean;
  bands: BandStripRecord[];
  topCapCenterIdx: number;
  topCapRing: number[] | null;
  botCapCenterIdx: number;
  botCapRing: number[] | null;
  baseTris: number[];
}

function distSq3(pos: Float32Array<ArrayBufferLike>, a: number, b: number): number {
  const oa = a * 3;
  const ob = b * 3;
  const dx = pos[oa] - pos[ob];
  const dy = pos[oa + 1] - pos[ob + 1];
  const dz = pos[oa + 2] - pos[ob + 2];
  return dx * dx + dy * dy + dz * dz;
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

function classifyRoundOpenness(
  graph: TopologyGraph,
  pos: Float32Array<ArrayBufferLike>,
  activeCount: number,
  firstPartialRound?: number
): boolean[] {
  const isOpen = new Array<boolean>(activeCount).fill(false);

  if (graph.mode === "flat") {
    isOpen.fill(true);
    return isOpen;
  }

  let seenTurnedPartial = false;
  for (let r = 0; r < activeCount; r++) {
    const rg = graph.roundRanges[r];
    if (
      (firstPartialRound !== undefined && r >= firstPartialRound) ||
      Boolean(graph.rounds[r]?.isTurnedPartial)
    ) {
      seenTurnedPartial = true;
    }
    if (seenTurnedPartial || rg.count < 3) {
      isOpen[r] = true;
      continue;
    }

    // Geometric open-arc safeguard: detect open row even if metadata omitted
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

/**
 * Zips two ordered vertex chains into base triangles for smooth vertex-normal & winding estimation.
 */
function appendBaseStripTris(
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
  const maxLag = Math.max(0.09, 2.2 / Math.max(1, Math.min(endA, endB)));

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

function alignClosedToClosed(
  pos: Float32Array<ArrayBufferLike>,
  aRing: number[],
  bRingRaw: number[]
): { bAligned: number[]; aSeq: number[]; bSeq: number[] } {
  const nA = aRing.length;
  const nB = bRingRaw.length;
  const bStartRaw = findClosestIndexInList(pos, aRing[0], bRingRaw);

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

  const bAligned = bwdScore < fwdScore * 0.85 ? [...bRingRaw].reverse() : bRingRaw;
  const bStart = findClosestIndexInList(pos, aRing[0], bAligned);

  const aSeq = new Array<number>(nA + 1);
  for (let i = 0; i <= nA; i++) aSeq[i] = aRing[i % nA];

  const bSeq = new Array<number>(nB + 1);
  for (let j = 0; j <= nB; j++) bSeq[j] = bAligned[(bStart + j) % nB];

  return { bAligned, aSeq, bSeq };
}

function alignClosedToOpen(
  pos: Float32Array<ArrayBufferLike>,
  aRing: number[],
  bOpenRaw: number[]
): { bAligned: number[]; aSub: number[] } {
  const nA = aRing.length;
  const nB = bOpenRaw.length;
  if (nA < 3 || nB < 2) return { bAligned: bOpenRaw, aSub: aRing };

  const aStart = findClosestIndexInList(pos, bOpenRaw[0], aRing);
  const aEnd = findClosestIndexInList(pos, bOpenRaw[nB - 1], aRing);

  let lenFwd = (aEnd - aStart + nA) % nA;
  let lenBwd = (aStart - aEnd + nA) % nA;

  if (lenFwd === 0) {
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
    return { bAligned: bOpenRaw, aSub };
  }

  const bAligned = [...bOpenRaw].reverse();
  const aSub = new Array<number>(lenBwd + 1);
  for (let t = 0; t <= lenBwd; t++) aSub[t] = aRing[(aEnd + t) % nA];
  return { bAligned, aSub };
}

function alignOpenToClosed(
  pos: Float32Array<ArrayBufferLike>,
  aOpen: number[],
  bRingRaw: number[]
): { bAligned: number[]; bSub: number[] } {
  const nA = aOpen.length;
  const nB = bRingRaw.length;
  if (nA < 2 || nB < 3) return { bAligned: bRingRaw, bSub: bRingRaw };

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
    return { bAligned: bRingRaw, bSub };
  }

  const bAligned = [...bRingRaw].reverse();
  const bSub = new Array<number>(lenBwd + 1);
  for (let t = 0; t <= lenBwd; t++) {
    bSub[t] = bRingRaw[(((bStart - t) % nB) + nB) % nB];
  }
  return { bAligned, bSub };
}

function buildTopologyShellData(
  graph: TopologyGraph,
  positions: Float32Array<ArrayBufferLike>,
  opts: {
    activeRoundLimit?: number;
    firstPartialRound?: number;
    closeTopCap?: boolean;
    closeBottomCap?: boolean;
  }
): TopologyShellData | null {
  const nodeCount = graph.nodes.length;
  const totalR = graph.roundRanges.length;
  if (nodeCount === 0 || totalR === 0 || positions.length < nodeCount * 3) {
    return null;
  }

  const activeRoundCount =
    opts.activeRoundLimit !== undefined
      ? Math.max(0, Math.min(totalR, Math.floor(opts.activeRoundLimit)))
      : totalR;

  if (activeRoundCount === 0) return null;

  const isOpenFlags = classifyRoundOpenness(
    graph,
    positions,
    activeRoundCount,
    opts.firstPartialRound
  );

  const activeRounds: AlignedRound[] = [];
  for (let r = 0; r < activeRoundCount; r++) {
    // Secondary surface edges (e.g. R3 leftover FLO slip-stitch trim) are decorative rim trims,
    // NEVER bridged across open air from the top basket rim back down to the base!
    if (graph.rounds[r]?.surfaceAttachRound !== undefined) continue;
    const rg = graph.roundRanges[r];
    if (rg.count <= 0) continue;
    const verts = new Array<number>(rg.count);
    for (let k = 0; k < rg.count; k++) verts[k] = rg.start + k;
    activeRounds.push({ roundIndex: r, verts, isOpen: isOpenFlags[r] });
  }

  if (activeRounds.length === 0) return null;

  const bands: BandStripRecord[] = [];
  const baseTris: number[] = [];
  const alignedRounds: AlignedRound[] = [activeRounds[0]];

  for (let r = 0; r < activeRounds.length - 1; r++) {
    const prev = alignedRounds[r];
    const nextRaw = activeRounds[r + 1];

    // Never bridge an air-gap strip into a disjoint branch start (e.g. Ear 1 base -> Ear 2 tip)!
    if (graph.rounds[nextRaw.roundIndex]?.branch?.isBranchStart) {
      alignedRounds.push({ roundIndex: nextRaw.roundIndex, verts: nextRaw.verts, isOpen: nextRaw.isOpen });
      continue;
    }

    const joinParents = graph.joinOrderedParents?.[nextRaw.roundIndex];
    if (joinParents && joinParents.length >= 3 && !nextRaw.isOpen) {
      // `joinOrderedParents` is ALREADY in exact 1-to-1 topological order with `nextRaw.verts`!
      // Zipping directly in canonical order prevents geometric heuristics from ever reversing winding!
      const aSeq = [...joinParents, joinParents[0]];
      const bSeq = [...nextRaw.verts, nextRaw.verts[0]];
      bands.push({ kind: "closed", aSeq, bSeq });
      appendBaseStripTris(positions, aSeq, bSeq, baseTris);
      alignedRounds.push({ roundIndex: nextRaw.roundIndex, verts: nextRaw.verts, isOpen: false });
      continue;
    }

    if (!prev.isOpen && !nextRaw.isOpen) {
      const { bAligned, aSeq, bSeq } = alignClosedToClosed(positions, prev.verts, nextRaw.verts);
      bands.push({ kind: "closed", aSeq, bSeq });
      appendBaseStripTris(positions, aSeq, bSeq, baseTris);
      alignedRounds.push({ roundIndex: nextRaw.roundIndex, verts: bAligned, isOpen: false });
    } else if (prev.isOpen && nextRaw.isOpen) {
      const a = prev.verts;
      const b = nextRaw.verts;
      const sameDist =
        distSq3(positions, a[0], b[0]) +
        distSq3(positions, a[a.length - 1], b[b.length - 1]);
      const flipDist =
        distSq3(positions, a[0], b[b.length - 1]) +
        distSq3(positions, a[a.length - 1], b[0]);
      const bAligned = flipDist < sameDist ? [...b].reverse() : b;
      bands.push({ kind: "open", aSeq: a, bSeq: bAligned });
      appendBaseStripTris(positions, a, bAligned, baseTris);
      alignedRounds.push({ roundIndex: nextRaw.roundIndex, verts: bAligned, isOpen: true });
    } else if (!prev.isOpen && nextRaw.isOpen) {
      const { bAligned, aSub } = alignClosedToOpen(positions, prev.verts, nextRaw.verts);
      bands.push({ kind: "open", aSeq: aSub, bSeq: bAligned });
      appendBaseStripTris(positions, aSub, bAligned, baseTris);
      alignedRounds.push({ roundIndex: nextRaw.roundIndex, verts: bAligned, isOpen: true });
    } else {
      const { bAligned, bSub } = alignOpenToClosed(positions, prev.verts, nextRaw.verts);
      bands.push({ kind: "open", aSeq: prev.verts, bSeq: bSub });
      appendBaseStripTris(positions, prev.verts, bSub, baseTris);
      alignedRounds.push({ roundIndex: nextRaw.roundIndex, verts: bAligned, isOpen: false });
    }
  }

  const firstRound = alignedRounds[0];
  const lastRound = alignedRounds[alignedRounds.length - 1];
  const allRoundsClosed = alignedRounds.every((rd) => !rd.isOpen);

  let maxRoundCount = 0;
  for (let r = 0; r < alignedRounds.length; r++) {
    if (alignedRounds[r].verts.length > maxRoundCount) {
      maxRoundCount = alignedRounds[r].verts.length;
    }
  }

  const computeRingCentroid = (verts: number[]): [number, number, number] => {
    let cx = 0;
    let cy = 0;
    let cz = 0;
    for (let i = 0; i < verts.length; i++) {
      const o = verts[i] * 3;
      cx += positions[o];
      cy += positions[o + 1];
      cz += positions[o + 2];
    }
    const inv = 1 / Math.max(1, verts.length);
    return [cx * inv, cy * inv, cz * inv];
  };

  const autoTopCap =
    !firstRound.isOpen &&
    (graph.rounds[firstRound.roundIndex]?.chainRingSize ?? 0) < 12 &&
    firstRound.verts.length >= 3 &&
    (alignedRounds.length === 1 || firstRound.verts.length <= Math.max(12, maxRoundCount * 0.65));
  const shouldCloseTop =
    !firstRound.isOpen &&
    (graph.rounds[firstRound.roundIndex]?.chainRingSize ?? 0) < 12 &&
    firstRound.verts.length >= 3 &&
    (opts.closeTopCap !== undefined ? opts.closeTopCap : autoTopCap);

  const isFullPattern = activeRoundCount >= totalR;
  const autoBottomCap =
    isFullPattern &&
    !lastRound.isOpen &&
    alignedRounds.length >= 4 &&
    lastRound.verts.length >= 3 &&
    lastRound.verts.length <= maxRoundCount * 0.55;
  const shouldCloseBottom =
    !lastRound.isOpen &&
    alignedRounds.length > 1 &&
    lastRound.verts.length >= 3 &&
    (opts.closeBottomCap !== undefined ? opts.closeBottomCap : autoBottomCap);

  const extraVertCoords: number[] = [];
  let topCapCenterIdx = -1;
  let topCapRing: number[] | null = null;
  let botCapCenterIdx = -1;
  let botCapRing: number[] | null = null;

  if (shouldCloseTop) {
    // Seal R0 AND every parallel branch start (e.g. both twin bunny ear tips!)
    for (let idx = 0; idx < alignedRounds.length; idx++) {
      const rd = alignedRounds[idx];
      if (idx !== 0 && !graph.rounds[rd.roundIndex]?.branch?.isBranchStart) continue;
      if (rd.isOpen || rd.verts.length < 3) continue;
      const centerIdx = nodeCount + extraVertCoords.length / 3;
      if (idx === 0) {
        topCapCenterIdx = centerIdx;
        topCapRing = rd.verts;
      }
      const [cx, cy, cz] = computeRingCentroid(rd.verts);
      extraVertCoords.push(cx, cy, cz);
      for (let k = 0; k < rd.verts.length; k++) {
        baseTris.push(centerIdx, rd.verts[(k + 1) % rd.verts.length], rd.verts[k]);
      }
    }
  }

  if (shouldCloseBottom) {
    botCapCenterIdx = nodeCount + extraVertCoords.length / 3;
    botCapRing = lastRound.verts;
    const [cx, cy, cz] = computeRingCentroid(botCapRing);
    extraVertCoords.push(cx, cy, cz);
    for (let k = 0; k < botCapRing.length; k++) {
      baseTris.push(botCapCenterIdx, botCapRing[k], botCapRing[(k + 1) % botCapRing.length]);
    }
  }

  if (baseTris.length < 3) return null;

  const totalVerts = nodeCount + extraVertCoords.length / 3;
  const rawPos = new Float32Array(totalVerts * 3);
  rawPos.set(positions.subarray(0, nodeCount * 3), 0);
  for (let i = 0; i < extraVertCoords.length; i++) {
    rawPos[nodeCount * 3 + i] = extraVertCoords[i];
  }

  // Compute active mesh centroid & bounding radius for outward orientation
  let meshCx = 0;
  let meshCy = 0;
  let meshCz = 0;
  let activeVertCnt = 0;
  for (let r = 0; r < alignedRounds.length; r++) {
    const vs = alignedRounds[r].verts;
    for (let k = 0; k < vs.length; k++) {
      const o = vs[k] * 3;
      meshCx += rawPos[o];
      meshCy += rawPos[o + 1];
      meshCz += rawPos[o + 2];
      activeVertCnt++;
    }
  }
  const invCnt = 1 / Math.max(1, activeVertCnt);
  meshCx *= invCnt;
  meshCy *= invCnt;
  meshCz *= invCnt;

  let boundRadSq = 0;
  for (let r = 0; r < alignedRounds.length; r++) {
    const vs = alignedRounds[r].verts;
    for (let k = 0; k < vs.length; k++) {
      const o = vs[k] * 3;
      const dx = rawPos[o] - meshCx;
      const dy = rawPos[o + 1] - meshCy;
      const dz = rawPos[o + 2] - meshCz;
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 > boundRadSq) boundRadSq = d2;
    }
  }
  const boundRad = Math.max(1e-3, Math.sqrt(boundRadSq));

  // Decide global consistent outward winding sign
  const rawTriCount = baseTris.length / 3;
  let flipWinding = false;

  if (graph.mode === "flat") {
    // Flat swatch: consistently orient right-side face toward dominant positive axis (+Z or +Y)
    let anx = 0;
    let any = 0;
    let anz = 0;
    for (let t = 0; t < rawTriCount; t++) {
      const i0 = baseTris[t * 3] * 3;
      const i1 = baseTris[t * 3 + 1] * 3;
      const i2 = baseTris[t * 3 + 2] * 3;
      const e1x = rawPos[i1] - rawPos[i0];
      const e1y = rawPos[i1 + 1] - rawPos[i0 + 1];
      const e1z = rawPos[i1 + 2] - rawPos[i0 + 2];
      const e2x = rawPos[i2] - rawPos[i0];
      const e2y = rawPos[i2 + 1] - rawPos[i0 + 1];
      const e2z = rawPos[i2 + 2] - rawPos[i0 + 2];
      anx += e1y * e2z - e1z * e2y;
      any += e1z * e2x - e1x * e2z;
      anz += e1x * e2y - e1y * e2x;
    }
    const ax = Math.abs(anx);
    const ay = Math.abs(any);
    const az = Math.abs(anz);
    if (az >= ay && az >= ax) flipWinding = anz < 0;
    else if (ay >= ax) flipWinding = any < 0;
    else flipWinding = anx < 0;
  } else if (allRoundsClosed && alignedRounds.length > 1) {
    // Closed or ring-stacked round topology: exact Divergence Theorem signed volume
    let vol6 = 0;
    for (let t = 0; t < rawTriCount; t++) {
      const i0 = baseTris[t * 3] * 3;
      const i1 = baseTris[t * 3 + 1] * 3;
      const i2 = baseTris[t * 3 + 2] * 3;
      const x0 = rawPos[i0] - meshCx;
      const y0 = rawPos[i0 + 1] - meshCy;
      const z0 = rawPos[i0 + 2] - meshCz;
      const x1 = rawPos[i1] - meshCx;
      const y1 = rawPos[i1 + 1] - meshCy;
      const z1 = rawPos[i1 + 2] - meshCz;
      const x2 = rawPos[i2] - meshCx;
      const y2 = rawPos[i2 + 1] - meshCy;
      const z2 = rawPos[i2 + 2] - meshCz;
      vol6 +=
        x0 * (y1 * z2 - z1 * y2) +
        y0 * (z1 * x2 - x1 * z2) +
        z0 * (x1 * y2 - y1 * x2);
    }

    if (topCapCenterIdx < 0 && firstRound.verts.length >= 3) {
      const [cx, cy, cz] = computeRingCentroid(firstRound.verts);
      const x0 = cx - meshCx;
      const y0 = cy - meshCy;
      const z0 = cz - meshCz;
      const v = firstRound.verts;
      for (let k = 0; k < v.length; k++) {
        const i1 = v[(k + 1) % v.length] * 3;
        const i2 = v[k] * 3;
        const x1 = rawPos[i1] - meshCx;
        const y1 = rawPos[i1 + 1] - meshCy;
        const z1 = rawPos[i1 + 2] - meshCz;
        const x2 = rawPos[i2] - meshCx;
        const y2 = rawPos[i2 + 1] - meshCy;
        const z2 = rawPos[i2 + 2] - meshCz;
        vol6 +=
          x0 * (y1 * z2 - z1 * y2) +
          y0 * (z1 * x2 - x1 * z2) +
          z0 * (x1 * y2 - y1 * x2);
      }
    }
    if (botCapCenterIdx < 0 && lastRound.verts.length >= 3) {
      const [cx, cy, cz] = computeRingCentroid(lastRound.verts);
      const x0 = cx - meshCx;
      const y0 = cy - meshCy;
      const z0 = cz - meshCz;
      const v = lastRound.verts;
      for (let k = 0; k < v.length; k++) {
        const i1 = v[k] * 3;
        const i2 = v[(k + 1) % v.length] * 3;
        const x1 = rawPos[i1] - meshCx;
        const y1 = rawPos[i1 + 1] - meshCy;
        const z1 = rawPos[i1 + 2] - meshCz;
        const x2 = rawPos[i2] - meshCx;
        const y2 = rawPos[i2 + 1] - meshCy;
        const z2 = rawPos[i2 + 2] - meshCz;
        vol6 +=
          x0 * (y1 * z2 - z1 * y2) +
          y0 * (z1 * x2 - x1 * z2) +
          z0 * (x1 * y2 - y1 * x2);
      }
    }

    if (Math.abs(vol6) > 1e-4 * boundRad * boundRad * boundRad) {
      flipWinding = vol6 < 0;
    } else {
      // Flat closed disc (e.g. earmuffs / goggle lens): orient along dominant positive axis (+Y / +Z / +X)
      let anx = 0;
      let any = 0;
      let anz = 0;
      for (let t = 0; t < rawTriCount; t++) {
        const i0 = baseTris[t * 3] * 3;
        const i1 = baseTris[t * 3 + 1] * 3;
        const i2 = baseTris[t * 3 + 2] * 3;
        const e1x = rawPos[i1] - rawPos[i0];
        const e1y = rawPos[i1 + 1] - rawPos[i0 + 1];
        const e1z = rawPos[i1 + 2] - rawPos[i0 + 2];
        const e2x = rawPos[i2] - rawPos[i0];
        const e2y = rawPos[i2 + 1] - rawPos[i0 + 1];
        const e2z = rawPos[i2 + 2] - rawPos[i0 + 2];
        anx += e1y * e2z - e1z * e2y;
        any += e1z * e2x - e1x * e2z;
        anz += e1x * e2y - e1y * e2x;
      }
      const ax = Math.abs(anx);
      const ay = Math.abs(any);
      const az = Math.abs(anz);
      if (ay >= az && ay >= ax) flipWinding = any < 0;
      else if (az >= ax) flipWinding = anz < 0;
      else flipWinding = anx < 0;
    }
  } else {
    // Open curved dome/hood or 1-round ring
    let outwardScore = 0;
    let totalArea2 = 0;
    let anx = 0;
    let any = 0;
    let anz = 0;

    for (let t = 0; t < rawTriCount; t++) {
      const i0 = baseTris[t * 3] * 3;
      const i1 = baseTris[t * 3 + 1] * 3;
      const i2 = baseTris[t * 3 + 2] * 3;
      const x0 = rawPos[i0];
      const y0 = rawPos[i0 + 1];
      const z0 = rawPos[i0 + 2];
      const x1 = rawPos[i1];
      const y1 = rawPos[i1 + 1];
      const z1 = rawPos[i1 + 2];
      const x2 = rawPos[i2];
      const y2 = rawPos[i2 + 1];
      const z2 = rawPos[i2 + 2];

      const e1x = x1 - x0;
      const e1y = y1 - y0;
      const e1z = z1 - z0;
      const e2x = x2 - x0;
      const e2y = y2 - y0;
      const e2z = z2 - z0;
      const cx = e1y * e2z - e1z * e2y;
      const cy = e1z * e2x - e1x * e2z;
      const cz = e1x * e2y - e1y * e2x;
      const area2 = Math.hypot(cx, cy, cz);
      if (area2 < 1e-10) continue;

      anx += cx;
      any += cy;
      anz += cz;
      totalArea2 += area2;

      const tcx = (x0 + x1 + x2) / 3 - meshCx;
      const tcy = (y0 + y1 + y2) / 3 - meshCy;
      const tcz = (z0 + z1 + z2) / 3 - meshCz;
      outwardScore += cx * tcx + cy * tcy + cz * tcz;
    }

    if (totalArea2 > 1e-8 && Math.abs(outwardScore) > 0.015 * totalArea2 * boundRad) {
      flipWinding = outwardScore < 0;
    } else {
      const ax = Math.abs(anx);
      const ay = Math.abs(any);
      const az = Math.abs(anz);
      if (ay >= az && ay >= ax) flipWinding = any < 0;
      else if (az >= ax) flipWinding = anz < 0;
      else flipWinding = anx < 0;
    }
  }

  if (flipWinding) {
    for (let t = 0; t < rawTriCount; t++) {
      const idx = t * 3;
      const tmp = baseTris[idx + 1];
      baseTris[idx + 1] = baseTris[idx + 2];
      baseTris[idx + 2] = tmp;
    }
  }

  // Smooth angle-weighted outward vertex normals
  const vNorm = new Float32Array(totalVerts * 3);
  for (let t = 0; t < rawTriCount; t++) {
    const v0 = baseTris[t * 3];
    const v1 = baseTris[t * 3 + 1];
    const v2 = baseTris[t * 3 + 2];
    const o0 = v0 * 3;
    const o1 = v1 * 3;
    const o2 = v2 * 3;

    const e01x = rawPos[o1] - rawPos[o0];
    const e01y = rawPos[o1 + 1] - rawPos[o0 + 1];
    const e01z = rawPos[o1 + 2] - rawPos[o0 + 2];
    const e02x = rawPos[o2] - rawPos[o0];
    const e02y = rawPos[o2 + 1] - rawPos[o0 + 1];
    const e02z = rawPos[o2 + 2] - rawPos[o0 + 2];
    const e12x = rawPos[o2] - rawPos[o1];
    const e12y = rawPos[o2 + 1] - rawPos[o1 + 1];
    const e12z = rawPos[o2 + 2] - rawPos[o1 + 2];

    const nx = e01y * e02z - e01z * e02y;
    const ny = e01z * e02x - e01x * e02z;
    const nz = e01x * e02y - e01y * e02x;
    const nLenSq = nx * nx + ny * ny + nz * nz;
    if (nLenSq < 1e-12) continue;

    const invN = 1 / Math.sqrt(nLenSq);
    const ux = nx * invN;
    const uy = ny * invN;
    const uz = nz * invN;

    const l01 = Math.hypot(e01x, e01y, e01z);
    const l02 = Math.hypot(e02x, e02y, e02z);
    const l12 = Math.hypot(e12x, e12y, e12z);
    if (l01 > 1e-8 && l02 > 1e-8 && l12 > 1e-8) {
      const c0 = Math.max(-1, Math.min(1, (e01x * e02x + e01y * e02y + e01z * e02z) / (l01 * l02)));
      const c1 = Math.max(-1, Math.min(1, (-e01x * e12x - e01y * e12y - e01z * e12z) / (l01 * l12)));
      const a0 = Math.acos(c0);
      const a1 = Math.acos(c1);
      const a2 = Math.max(0, Math.PI - a0 - a1);

      vNorm[o0] += ux * a0;
      vNorm[o0 + 1] += uy * a0;
      vNorm[o0 + 2] += uz * a0;
      vNorm[o1] += ux * a1;
      vNorm[o1 + 1] += uy * a1;
      vNorm[o1 + 2] += uz * a1;
      vNorm[o2] += ux * a2;
      vNorm[o2 + 1] += uy * a2;
      vNorm[o2 + 2] += uz * a2;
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

  const isFullyClosed = allRoundsClosed && topCapCenterIdx >= 0 && botCapCenterIdx >= 0;

  return {
    nodeCount,
    totalVerts,
    rawPos,
    vNorm,
    flipWinding,
    isFullyClosed,
    bands,
    topCapCenterIdx,
    topCapRing,
    botCapCenterIdx,
    botCapRing,
    baseTris
  };
}

// ============================================================================
// 4. Mode A: Continuous 1-Stitch-Per-Tile Textured Knit Surface Mesh
// ============================================================================

export interface ContinuousKnitSurfaceOptions {
  graph: TopologyGraph;
  positions: Float32Array<ArrayBufferLike>;
  yarnStyle: YarnStyle;
  slabRadius: number;
  surfaceOffset?: number;
  activeRoundLimit?: number;
  firstPartialRound?: number;
  closeBottomCap?: boolean;
  closeTopCap?: boolean;
  colorOverride?: string;
  blushTintMap?: Float32Array;
  selectedRound?: number;
  selectedStitchIndex?: number;
  highlightNodes?: ReadonlySet<number>;
  strain?: Float32Array<ArrayBufferLike>;
  gapRisk?: Float32Array<ArrayBufferLike>;
  strainMode?: boolean;
  partId?: string;
  stitchPartId?: string;
}

const GOLD_HIGHLIGHT_COLOR = new THREE.Color("#ffcf54");
const ROUND_HI_COLOR = new THREE.Color("#dc6842");
const ROUND_DIM_COLOR = new THREE.Color("#e8e1d5");

function strainToColor(strain: number, gapRisk: number, out: THREE.Color): void {
  if (gapRisk > 0.35) {
    out.setRGB(0.84, 0.22, 0.18);
    return;
  }
  const t = Math.max(-1, Math.min(1, strain * 4.8));
  if (t >= 0) {
    out.setRGB(
      0.86 + (0.76 - 0.86) * t,
      0.81 + (0.24 - 0.81) * t,
      0.72 + (0.19 - 0.72) * t
    );
  } else {
    const u = -t;
    out.setRGB(
      0.86 + (0.24 - 0.86) * u,
      0.81 + (0.45 - 0.81) * u,
      0.72 + (0.66 - 0.72) * u
    );
  }
}

function createKnitSurfaceMaterial(
  yarnStyle: YarnStyle,
  isDoubleSide: boolean
): THREE.MeshPhysicalMaterial {
  const textures = createKnitStitchTextures(yarnStyle);
  return new THREE.MeshPhysicalMaterial({
    color: "#ffffff",
    vertexColors: true,
    map: textures?.albedoMap ?? null,
    normalMap: textures?.normalMap ?? null,
    normalScale: new THREE.Vector2(1.15, 1.15),
    bumpMap: textures?.bumpMap ?? null,
    bumpScale: 0.032,
    roughnessMap: textures?.roughnessMap ?? null,
    roughness: 0.94,
    metalness: 0.0,
    sheen: 0.72,
    sheenRoughness: 0.78,
    sheenColor: new THREE.Color("#fffaf2"),
    side: isDoubleSide ? THREE.DoubleSide : THREE.FrontSide
  });
}

interface SampledPoint {
  px: number;
  py: number;
  pz: number;
  nx: number;
  ny: number;
  nz: number;
  blushR: number;
  blushG: number;
  blushB: number;
  blushW: number;
}

function makeEmptySample(): SampledPoint {
  return { px: 0, py: 0, pz: 0, nx: 0, ny: 1, nz: 0, blushR: 0, blushG: 0, blushB: 0, blushW: 0 };
}

function samplePolylinePoint(
  seq: number[],
  param: number,
  dispPos: Float32Array,
  vNorm: Float32Array,
  blushTintMap: Float32Array | undefined,
  nodeCount: number,
  out: SampledPoint
): void {
  const maxSeg = seq.length - 1;
  const clamped = Math.max(0, Math.min(maxSeg, param));
  const i0 = Math.min(maxSeg, Math.floor(clamped));
  const i1 = Math.min(maxSeg, i0 + 1);
  const f = clamped - i0;

  const v0 = seq[i0];
  const v1 = seq[i1];
  const o0 = v0 * 3;
  const o1 = v1 * 3;

  out.px = dispPos[o0] + (dispPos[o1] - dispPos[o0]) * f;
  out.py = dispPos[o0 + 1] + (dispPos[o1 + 1] - dispPos[o0 + 1]) * f;
  out.pz = dispPos[o0 + 2] + (dispPos[o1 + 2] - dispPos[o0 + 2]) * f;

  let nx = vNorm[o0] + (vNorm[o1] - vNorm[o0]) * f;
  let ny = vNorm[o0 + 1] + (vNorm[o1 + 1] - vNorm[o0 + 1]) * f;
  let nz = vNorm[o0 + 2] + (vNorm[o1 + 2] - vNorm[o0 + 2]) * f;
  const nLen = Math.hypot(nx, ny, nz);
  if (nLen > 1e-8) {
    nx /= nLen;
    ny /= nLen;
    nz /= nLen;
  } else {
    nx = 0;
    ny = 1;
    nz = 0;
  }
  out.nx = nx;
  out.ny = ny;
  out.nz = nz;

  if (blushTintMap && blushTintMap.length >= nodeCount * 4 && v0 < nodeCount && v1 < nodeCount) {
    const b0 = v0 * 4;
    const b1 = v1 * 4;
    const w0 = blushTintMap[b0 + 3];
    const w1 = blushTintMap[b1 + 3];
    const w = w0 + (w1 - w0) * f;
    out.blushW = w;
    if (w > 1e-5) {
      const tw0 = w0 * (1 - f);
      const tw1 = w1 * f;
      const twSum = tw0 + tw1;
      if (twSum > 1e-6) {
        out.blushR = (blushTintMap[b0] * tw0 + blushTintMap[b1] * tw1) / twSum;
        out.blushG = (blushTintMap[b0 + 1] * tw0 + blushTintMap[b1 + 1] * tw1) / twSum;
        out.blushB = (blushTintMap[b0 + 2] * tw0 + blushTintMap[b1 + 2] * tw1) / twSum;
      } else {
        out.blushR = blushTintMap[b0];
        out.blushG = blushTintMap[b0 + 1];
        out.blushB = blushTintMap[b0 + 2];
      }
    } else {
      out.blushR = 0;
      out.blushG = 0;
      out.blushB = 0;
    }
  } else {
    out.blushR = 0;
    out.blushG = 0;
    out.blushB = 0;
    out.blushW = 0;
  }
}

function sampleSingleVertex(
  vertIdx: number,
  dispPos: Float32Array,
  vNorm: Float32Array,
  blushTintMap: Float32Array | undefined,
  nodeCount: number,
  out: SampledPoint
): void {
  const o = vertIdx * 3;
  out.px = dispPos[o];
  out.py = dispPos[o + 1];
  out.pz = dispPos[o + 2];
  out.nx = vNorm[o];
  out.ny = vNorm[o + 1];
  out.nz = vNorm[o + 2];

  if (blushTintMap && vertIdx < nodeCount && blushTintMap.length >= (vertIdx + 1) * 4) {
    const b = vertIdx * 4;
    out.blushR = blushTintMap[b];
    out.blushG = blushTintMap[b + 1];
    out.blushB = blushTintMap[b + 2];
    out.blushW = blushTintMap[b + 3];
  } else {
    out.blushR = 0;
    out.blushG = 0;
    out.blushB = 0;
    out.blushW = 0;
  }
}

function buildEmptyKnitMesh(opts: ContinuousKnitSurfaceOptions): THREE.Mesh {
  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(0), 3));
  geom.setAttribute("normal", new THREE.BufferAttribute(new Float32Array(0), 3));
  geom.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(0), 2));
  geom.setAttribute("color", new THREE.BufferAttribute(new Float32Array(0), 3));
  const mat = createKnitSurfaceMaterial(opts.yarnStyle, true);
  const mesh = new THREE.Mesh(geom, mat);
  mesh.userData.triToNodeId = new Int32Array(0);
  mesh.userData.slabRadius = opts.slabRadius;
  mesh.userData.surfaceOffset = opts.surfaceOffset ?? 0.55 * Math.max(0, opts.slabRadius);
  if (opts.partId !== undefined) mesh.userData.partId = opts.partId;
  if (opts.stitchPartId !== undefined) mesh.userData.stitchPartId = opts.stitchPartId;
  return mesh;
}

/**
 * Builds a 100% generic, watertight continuous quad knit-surface mesh from ANY `TopologyGraph`
 * + `positions` (closed dolls, open turned hoods, flat alternating swatches, flat discs,
 * cones, pouches) with exact per-stitch UV `[0, 1] x [0, 1]` tiling, outward `surfaceOffset`
 * displacement within `slabRadius`, per-stitch colorwork + smooth Gaussian blush tinting +
 * round/stitch highlight + strain heatmap, and `mesh.userData.triToNodeId` raycast picking.
 */
export function buildContinuousKnitSurface(opts: ContinuousKnitSurfaceOptions): THREE.Mesh {
  const shell = buildTopologyShellData(opts.graph, opts.positions, {
    activeRoundLimit: opts.activeRoundLimit,
    firstPartialRound: opts.firstPartialRound,
    closeTopCap: opts.closeTopCap,
    closeBottomCap: opts.closeBottomCap
  });

  if (!shell) {
    return buildEmptyKnitMesh(opts);
  }

  const { graph } = opts;
  const safeSlab = Math.max(0, Number.isFinite(opts.slabRadius) ? opts.slabRadius : 0);
  const surfaceOffset =
    opts.surfaceOffset !== undefined && Number.isFinite(opts.surfaceOffset)
      ? opts.surfaceOffset
      : 0.55 * safeSlab;

  const { totalVerts, nodeCount, rawPos, vNorm, flipWinding, isFullyClosed } = shell;
  const dispPos = new Float32Array(totalVerts * 3);
  for (let v = 0; v < totalVerts; v++) {
    const o = v * 3;
    dispPos[o] = rawPos[o] + vNorm[o] * surfaceOffset;
    dispPos[o + 1] = rawPos[o + 1] + vNorm[o + 1] * surfaceOffset;
    dispPos[o + 2] = rawPos[o + 2] + vNorm[o + 2] * surfaceOffset;
  }

  const outPos: number[] = [];
  const outNorm: number[] = [];
  const outUv: number[] = [];
  const outCol: number[] = [];
  const outTriNodeIds: number[] = [];

  const tmpBaseCol = new THREE.Color();
  const tmpVertCol = new THREE.Color();
  const tmpBlushCol = new THREE.Color();

  const selectedRound = opts.selectedRound !== undefined ? opts.selectedRound : -1;
  const selectedStitchIndex =
    opts.selectedStitchIndex !== undefined ? opts.selectedStitchIndex : -1;
  const highlightNodes = opts.highlightNodes;
  const hasHighlightSet = Boolean(highlightNodes && highlightNodes.size > 0);
  const useStrain = Boolean(opts.strainMode && opts.strain);

  const computeCellBaseColor = (cellNodeId: number, out: THREE.Color): void => {
    if (useStrain && opts.strain) {
      strainToColor(opts.strain[cellNodeId] || 0, opts.gapRisk?.[cellNodeId] || 0, out);
      return;
    }
    const nd = graph.nodes[cellNodeId];
    out.set(opts.colorOverride ?? nd?.color ?? "#f8f6f1");
  };

  const applySelectionOverlay = (cellNodeId: number, col: THREE.Color): void => {
    if (useStrain) return;
    const nd = graph.nodes[cellNodeId];
    if (selectedStitchIndex >= 0) {
      if (cellNodeId === selectedStitchIndex) {
        col.lerp(GOLD_HIGHLIGHT_COLOR, 0.88);
      } else if (highlightNodes?.has(cellNodeId)) {
        col.lerp(GOLD_HIGHLIGHT_COLOR, 0.56);
      } else if (selectedRound >= 0 && nd && nd.round === selectedRound) {
        col.lerp(GOLD_HIGHLIGHT_COLOR, 0.35);
      }
    } else if (hasHighlightSet) {
      if (highlightNodes!.has(cellNodeId)) {
        col.lerp(GOLD_HIGHLIGHT_COLOR, 0.72);
      }
    } else if (selectedRound >= 0 && nd) {
      if (nd.round === selectedRound) {
        col.lerp(ROUND_HI_COLOR, 0.52);
      } else {
        col.lerp(ROUND_DIM_COLOR, 0.34);
      }
    }
  };

  const pushVertex = (
    sp: SampledPoint,
    u: number,
    v: number,
    baseCol: THREE.Color,
    cellNodeId: number
  ): void => {
    outPos.push(sp.px, sp.py, sp.pz);
    outNorm.push(sp.nx, sp.ny, sp.nz);
    outUv.push(clamp01(u), clamp01(v));

    tmpVertCol.copy(baseCol);
    if (!useStrain && sp.blushW > 1e-4) {
      tmpBlushCol.setRGB(sp.blushR, sp.blushG, sp.blushB);
      tmpVertCol.lerp(tmpBlushCol, sp.blushW);
    }
    applySelectionOverlay(cellNodeId, tmpVertCol);
    outCol.push(tmpVertCol.r, tmpVertCol.g, tmpVertCol.b);
  };

  const emitTri = (
    p0: SampledPoint, u0: number, v0: number,
    p1: SampledPoint, u1: number, v1: number,
    p2: SampledPoint, u2: number, v2: number,
    cellNodeId: number
  ): void => {
    const safeNodeId = Math.max(0, Math.min(nodeCount - 1, cellNodeId));
    computeCellBaseColor(safeNodeId, tmpBaseCol);
    if (!flipWinding) {
      pushVertex(p0, u0, v0, tmpBaseCol, safeNodeId);
      pushVertex(p1, u1, v1, tmpBaseCol, safeNodeId);
      pushVertex(p2, u2, v2, tmpBaseCol, safeNodeId);
    } else {
      pushVertex(p0, u0, v0, tmpBaseCol, safeNodeId);
      pushVertex(p2, u2, v2, tmpBaseCol, safeNodeId);
      pushVertex(p1, u1, v1, tmpBaseCol, safeNodeId);
    }
    outTriNodeIds.push(safeNodeId);
  };

  const sA0 = makeEmptySample();
  const sA1 = makeEmptySample();
  const sB0 = makeEmptySample();
  const sB1 = makeEmptySample();
  const sCap = makeEmptySample();

  // Emit per-stitch-cell continuous quad bands with exact [0, 1] x [0, 1] UVs even across V/A!
  for (let bIdx = 0; bIdx < shell.bands.length; bIdx++) {
    const band = shell.bands[bIdx];
    const { aSeq, bSeq } = band;
    const segsA = aSeq.length - 1;
    const segsB = bSeq.length - 1;
    if (segsA <= 0 || segsB <= 0) continue;

    for (let j = 0; j < segsB; j++) {
      const aStart = (j * segsA) / segsB;
      const aEnd = ((j + 1) * segsA) / segsB;
      const aSpan = Math.max(1e-9, aEnd - aStart);

      // Split sub-quads at every integer vertex strictly inside (aStart, aEnd) so no corner is cut
      const breaks: number[] = [aStart];
      const firstInt = Math.floor(aStart) + 1;
      for (let kInt = firstInt; kInt < aEnd - 1e-6; kInt++) {
        breaks.push(kInt);
      }
      breaks.push(aEnd);

      const primaryNodeId = bSeq[j];
      const trailingNodeId =
        band.kind === "open" && j === segsB - 1 ? bSeq[j + 1] : primaryNodeId;

      for (let sub = 0; sub < breaks.length - 1; sub++) {
        const tA0 = breaks[sub];
        const tA1 = breaks[sub + 1];
        const u0 = (tA0 - aStart) / aSpan;
        const u1 = (tA1 - aStart) / aSpan;

        samplePolylinePoint(aSeq, tA0, dispPos, vNorm, opts.blushTintMap, nodeCount, sA0);
        samplePolylinePoint(aSeq, tA1, dispPos, vNorm, opts.blushTintMap, nodeCount, sA1);
        samplePolylinePoint(bSeq, j + u0, dispPos, vNorm, opts.blushTintMap, nodeCount, sB0);
        samplePolylinePoint(bSeq, j + u1, dispPos, vNorm, opts.blushTintMap, nodeCount, sB1);

        // Two triangles forming quad (A0 -> A1 -> B1 -> B0); winding matches appendBaseStripTris:
        // (A0, A1, B0) and (A1, B1, B0)
        emitTri(sA0, u0, 0, sA1, u1, 0, sB0, u0, 1, primaryNodeId);
        emitTri(
          sA1,
          u1,
          0,
          sB1,
          u1,
          1,
          sB0,
          u0,
          1,
          sub === breaks.length - 2 ? trailingNodeId : primaryNodeId
        );
      }
    }
  }

  // Emit R0 Magic Ring fan cap (1 stitch wedge = 1 UV tile radiating from magic ring center)
  if (shell.topCapCenterIdx >= 0 && shell.topCapRing) {
    const ring = shell.topCapRing;
    sampleSingleVertex(shell.topCapCenterIdx, dispPos, vNorm, opts.blushTintMap, nodeCount, sCap);
    // Average blush tint from R0 stitches onto the magic ring pole
    if (opts.blushTintMap && opts.blushTintMap.length >= nodeCount * 4) {
      let br = 0;
      let bg = 0;
      let bb = 0;
      let bw = 0;
      for (let k = 0; k < ring.length; k++) {
        const bOff = ring[k] * 4;
        const w = opts.blushTintMap[bOff + 3];
        if (w > 1e-5) {
          br += opts.blushTintMap[bOff] * w;
          bg += opts.blushTintMap[bOff + 1] * w;
          bb += opts.blushTintMap[bOff + 2] * w;
          bw += w;
        }
      }
      if (bw > 1e-5) {
        sCap.blushR = br / bw;
        sCap.blushG = bg / bw;
        sCap.blushB = bb / bw;
        sCap.blushW = Math.min(0.72, bw / ring.length);
      }
    }

    for (let k = 0; k < ring.length; k++) {
      const v0 = ring[k];
      const v1 = ring[(k + 1) % ring.length];
      sampleSingleVertex(v0, dispPos, vNorm, opts.blushTintMap, nodeCount, sB0);
      sampleSingleVertex(v1, dispPos, vNorm, opts.blushTintMap, nodeCount, sB1);
      // Matches baseTris: (topCapCenterIdx, ring[(k+1)%len], ring[k])
      emitTri(sCap, 0.5, 0, sB1, 1, 1, sB0, 0, 1, v0);
    }
  }

  // Emit closing bottom cap fan
  if (shell.botCapCenterIdx >= 0 && shell.botCapRing) {
    const ring = shell.botCapRing;
    sampleSingleVertex(shell.botCapCenterIdx, dispPos, vNorm, opts.blushTintMap, nodeCount, sCap);
    for (let k = 0; k < ring.length; k++) {
      const v0 = ring[k];
      const v1 = ring[(k + 1) % ring.length];
      sampleSingleVertex(v0, dispPos, vNorm, opts.blushTintMap, nodeCount, sA0);
      sampleSingleVertex(v1, dispPos, vNorm, opts.blushTintMap, nodeCount, sA1);
      // Matches baseTris: (botCapCenterIdx, ring[k], ring[(k+1)%len])
      emitTri(sCap, 0.5, 1, sA0, 0, 0, sA1, 1, 0, v0);
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(outPos), 3));
  geom.setAttribute("normal", new THREE.BufferAttribute(new Float32Array(outNorm), 3));
  geom.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(outUv), 2));
  geom.setAttribute("color", new THREE.BufferAttribute(new Float32Array(outCol), 3));
  geom.computeBoundingBox();
  geom.computeBoundingSphere();

  const mat = createKnitSurfaceMaterial(opts.yarnStyle, !isFullyClosed);
  const mesh = new THREE.Mesh(geom, mat);
  mesh.name = opts.partId ? `knit-surface-${opts.partId}` : "knit-surface";
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  mesh.userData.triToNodeId = Int32Array.from(outTriNodeIds);
  mesh.userData.slabRadius = safeSlab;
  mesh.userData.surfaceOffset = surfaceOffset;
  if (opts.partId !== undefined) mesh.userData.partId = opts.partId;
  if (opts.stitchPartId !== undefined) mesh.userData.stitchPartId = opts.stitchPartId;

  return mesh;
}

// ============================================================================
// 5. Mode C: Translucent Yellow Halo Thickness Shell (Red-Core Inspection)
// ============================================================================

/**
 * Builds a sleek translucent Yellow Halo thickness envelope (`#f2b824`, `opacity: 0.22`,
 * `depthWrite: false`, `side: THREE.DoubleSide`) displaced strictly outward by `+slabRadius`
 * along smooth vertex normals so the user can visually inspect Red-Core + Yellow-Halo
 * separation across Body, Hood, Scarf, and Earmuffs.
 */
export function buildYellowHaloShellMesh(
  graph: TopologyGraph,
  positions: Float32Array<ArrayBufferLike>,
  slabRadius: number,
  firstPartialRound?: number,
  colorHex = "#f2b824"
): THREE.Mesh {
  const safeSlab = Math.max(0, Number.isFinite(slabRadius) ? slabRadius : 0);
  const shell = buildTopologyShellData(graph, positions, {
    firstPartialRound
  });

  const mat = new THREE.MeshBasicMaterial({
    color: colorHex,
    transparent: true,
    opacity: 0.22,
    depthWrite: false,
    side: THREE.DoubleSide
  });

  if (!shell) {
    const emptyGeom = new THREE.BufferGeometry();
    emptyGeom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(0), 3));
    const emptyMesh = new THREE.Mesh(emptyGeom, mat);
    emptyMesh.name = "yellow-halo-shell";
    emptyMesh.renderOrder = 2;
    emptyMesh.userData.slabRadius = safeSlab;
    emptyMesh.userData.isYellowHalo = true;
    return emptyMesh;
  }

  const { totalVerts, rawPos, vNorm, baseTris } = shell;
  const dispPos = new Float32Array(totalVerts * 3);
  for (let v = 0; v < totalVerts; v++) {
    const o = v * 3;
    dispPos[o] = rawPos[o] + vNorm[o] * safeSlab;
    dispPos[o + 1] = rawPos[o + 1] + vNorm[o + 1] * safeSlab;
    dispPos[o + 2] = rawPos[o + 2] + vNorm[o + 2] * safeSlab;
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(dispPos, 3));
  geom.setAttribute("normal", new THREE.BufferAttribute(new Float32Array(vNorm), 3));
  geom.setIndex(baseTris);
  geom.computeBoundingBox();
  geom.computeBoundingSphere();

  const mesh = new THREE.Mesh(geom, mat);
  mesh.name = "yellow-halo-shell";
  mesh.castShadow = false;
  mesh.receiveShadow = false;
  mesh.renderOrder = 2;
  mesh.userData.slabRadius = safeSlab;
  mesh.userData.isYellowHalo = true;
  return mesh;
}

// ============================================================================
// 6. Mode A: Continuous Striped Knit Scarf Band Mesh (Zero Z-Fighting)
// ============================================================================

const SCARF_COFFEE_HEX = "#5c4033";
const SCARF_SNOW_HEX = "#f8f6f1";

/**
 * Builds a silky continuous 1-stitch-per-tile striped coffee & snow-white knitted scarf band
 * mesh for Mode A (`textured-knit`), staying strictly inside `[-slabRadius, +slabRadius]`
 * with watertight beveled thickness and zero overlapping-stitch Z-fighting.
 */
export function buildScarfKnitBandMesh(
  solution: { collar: THREE.Vector3[]; tailA: THREE.Vector3[]; tailB: THREE.Vector3[] },
  scale: number,
  yarnStyle: YarnStyle,
  slabRadius: number
): THREE.Mesh {
  const sc = Math.max(0.5, Math.min(2.0, Number.isFinite(scale) ? scale : 1.0));
  const safeSlab = Math.max(0.05, Number.isFinite(slabRadius) ? slabRadius : 0.22);

  const coffeeCol = new THREE.Color(SCARF_COFFEE_HEX);
  const snowCol = new THREE.Color(SCARF_SNOW_HEX);

  const outPos: number[] = [];
  const outNorm: number[] = [];
  const outUv: number[] = [];
  const outCol: number[] = [];

  const emitQuad = (
    p00: THREE.Vector3,
    p10: THREE.Vector3,
    p11: THREE.Vector3,
    p01: THREE.Vector3,
    n00: THREE.Vector3,
    n10: THREE.Vector3,
    n11: THREE.Vector3,
    n01: THREE.Vector3,
    color: THREE.Color
  ): void => {
    const pushV = (p: THREE.Vector3, n: THREE.Vector3, u: number, v: number) => {
      outPos.push(p.x, p.y, p.z);
      outNorm.push(n.x, n.y, n.z);
      outUv.push(u, v);
      outCol.push(color.r, color.g, color.b);
    };
    // Tri 1: p00 -> p10 -> p11
    pushV(p00, n00, 0, 0);
    pushV(p10, n10, 1, 0);
    pushV(p11, n11, 1, 1);
    // Tri 2: p00 -> p11 -> p01
    pushV(p00, n00, 0, 0);
    pushV(p11, n11, 1, 1);
    pushV(p01, n01, 0, 1);
  };

  // Compute collar axis center
  const collar = solution.collar;
  const collarN = collar.length;
  const center = new THREE.Vector3();
  if (collarN > 0) {
    for (let i = 0; i < collarN; i++) center.add(collar[i]);
    center.divideScalar(collarN);
  }

  // --- 1. Closed 2-Row Striped Collar Band ---
  if (collarN >= 3) {
    const ringFrames: Array<{
      pos: THREE.Vector3;
      up: THREE.Vector3;
      norm: THREE.Vector3;
    }> = [];

    for (let i = 0; i < collarN; i++) {
      const pPrev = collar[(i - 1 + collarN) % collarN];
      const pCur = collar[i];
      const pNext = collar[(i + 1) % collarN];

      const tan = new THREE.Vector3().subVectors(pNext, pPrev);
      if (tan.lengthSq() < 1e-8) tan.set(1, 0, 0);
      else tan.normalize();

      const norm = new THREE.Vector3(pCur.x - center.x, 0, pCur.z - center.z);
      norm.addScaledVector(tan, -norm.dot(tan));
      if (norm.lengthSq() < 1e-8) norm.set(0, 0, 1);
      else norm.normalize();

      const up = new THREE.Vector3().crossVectors(norm, tan);
      if (up.y < 0) up.negate();
      if (up.lengthSq() < 1e-8) up.set(0, 1, 0);
      else up.normalize();

      norm.crossVectors(tan, up).normalize();
      if (norm.x * (pCur.x - center.x) + norm.z * (pCur.z - center.z) < 0) {
        norm.negate();
      }

      ringFrames.push({ pos: pCur, up, norm });
    }

    const halfH = 0.42 * sc;
    const halfT = Math.max(0.05, Math.min(safeSlab * 0.78, 0.24 * sc));

    const ptOnCollar = (f: { pos: THREE.Vector3; up: THREE.Vector3; norm: THREE.Vector3 }, yOff: number, nOff: number) =>
      f.pos.clone().addScaledVector(f.up, yOff).addScaledVector(f.norm, nOff);

    for (let i = 0; i < collarN; i++) {
      const fA = ringFrames[i];
      const fB = ringFrames[(i + 1) % collarN];
      const stripeCol = Math.floor(i / 2) % 2 === 0 ? coffeeCol : snowCol;

      const negNA = fA.norm.clone().negate();
      const negNB = fB.norm.clone().negate();
      const negUA = fA.up.clone().negate();
      const negUB = fB.up.clone().negate();

      // Front lower row & upper row (2 crisp knitted rows per collar segment!)
      const fBotA = ptOnCollar(fA, -halfH, halfT);
      const fMidA = ptOnCollar(fA, 0, halfT * 1.04);
      const fTopA = ptOnCollar(fA, halfH, halfT);
      const fBotB = ptOnCollar(fB, -halfH, halfT);
      const fMidB = ptOnCollar(fB, 0, halfT * 1.04);
      const fTopB = ptOnCollar(fB, halfH, halfT);

      emitQuad(fBotA, fBotB, fMidB, fMidA, fA.norm, fB.norm, fB.norm, fA.norm, stripeCol);
      emitQuad(fMidA, fMidB, fTopB, fTopA, fA.norm, fB.norm, fB.norm, fA.norm, stripeCol);

      // Back lower row & upper row
      const bBotA = ptOnCollar(fA, -halfH, -halfT);
      const bMidA = ptOnCollar(fA, 0, -halfT);
      const bTopA = ptOnCollar(fA, halfH, -halfT);
      const bBotB = ptOnCollar(fB, -halfH, -halfT);
      const bMidB = ptOnCollar(fB, 0, -halfT);
      const bTopB = ptOnCollar(fB, halfH, -halfT);

      emitQuad(bBotB, bBotA, bMidA, bMidB, negNB, negNA, negNA, negNB, stripeCol);
      emitQuad(bMidB, bMidA, bTopA, bTopB, negNB, negNA, negNA, negNB, stripeCol);

      // Upper & lower knitted selvedge rims closing the collar thickness
      emitQuad(fTopA, fTopB, bTopB, bTopA, fA.up, fB.up, fB.up, fA.up, stripeCol);
      emitQuad(bBotA, bBotB, fBotB, fBotA, negUA, negUB, negUB, negUA, stripeCol);
    }
  }

  // --- 2. Compact Striped Knot Wrap Sleeve (zero coplanar overlap with collar) ---
  if (collarN > 3 && solution.tailA.length > 0 && solution.tailB.length > 0) {
    const tailMid = solution.tailA[0].clone().lerp(solution.tailB[0], 0.5);
    const knotCenter = collar[3].clone().lerp(tailMid, 0.52);
    const knotNorm = new THREE.Vector3(knotCenter.x - center.x, 0.06, knotCenter.z - center.z);
    if (knotNorm.lengthSq() < 1e-8) knotNorm.set(0, 0, 1);
    else knotNorm.normalize();
    const knotRight = new THREE.Vector3().crossVectors(new THREE.Vector3(0, 1, 0), knotNorm);
    if (knotRight.lengthSq() < 1e-8) knotRight.set(1, 0, 0);
    else knotRight.normalize();
    const knotUp = new THREE.Vector3().crossVectors(knotNorm, knotRight).normalize();

    const knotRad = Math.min(safeSlab * 1.15, 0.30 * sc) + 0.08 * sc;
    const knotHalfH = 0.34 * sc;
    const knotSegs = 6;
    const arcHalf = Math.PI * 0.62;

    for (let k = 0; k < knotSegs; k++) {
      const a0 = -arcHalf + (k / knotSegs) * arcHalf * 2;
      const a1 = -arcHalf + ((k + 1) / knotSegs) * arcHalf * 2;
      const d0 = knotNorm.clone().multiplyScalar(Math.cos(a0)).addScaledVector(knotRight, Math.sin(a0)).normalize();
      const d1 = knotNorm.clone().multiplyScalar(Math.cos(a1)).addScaledVector(knotRight, Math.sin(a1)).normalize();

      const pBot0 = knotCenter.clone().addScaledVector(d0, knotRad).addScaledVector(knotUp, -knotHalfH);
      const pMid0 = knotCenter.clone().addScaledVector(d0, knotRad * 1.04);
      const pTop0 = knotCenter.clone().addScaledVector(d0, knotRad).addScaledVector(knotUp, knotHalfH);

      const pBot1 = knotCenter.clone().addScaledVector(d1, knotRad).addScaledVector(knotUp, -knotHalfH);
      const pMid1 = knotCenter.clone().addScaledVector(d1, knotRad * 1.04);
      const pTop1 = knotCenter.clone().addScaledVector(d1, knotRad).addScaledVector(knotUp, knotHalfH);

      emitQuad(pBot0, pBot1, pMid1, pMid0, d0, d1, d1, d0, coffeeCol);
      emitQuad(pMid0, pMid1, pTop1, pTop0, d0, d1, d1, d0, snowCol);
    }
  }

  // --- 3. Two Gravity-Draped 2-Column Striped Knit Tails ---
  const emitTailBand = (pts: THREE.Vector3[], colorPhase: number, radialLayerShift: number) => {
    const m = pts.length;
    if (m < 2) return;

    const frames: Array<{
      pos: THREE.Vector3;
      across: THREE.Vector3;
      down: THREE.Vector3;
      norm: THREE.Vector3;
      halfW: number;
    }> = [];

    for (let s = 0; s < m; s++) {
      const pPrev = pts[Math.max(0, s - 1)];
      const pNext = pts[Math.min(m - 1, s + 1)];
      const down = new THREE.Vector3().subVectors(pNext, pPrev);
      if (down.lengthSq() < 1e-8) down.set(0, -1, 0);
      else down.normalize();

      const norm = new THREE.Vector3(pts[s].x - center.x, 0.10, pts[s].z - center.z);
      norm.addScaledVector(down, -norm.dot(down));
      if (norm.lengthSq() < 1e-8) norm.set(0, 0, 1);
      else norm.normalize();

      const across = new THREE.Vector3().crossVectors(norm, down);
      if (across.lengthSq() < 1e-8) across.set(1, 0, 0);
      else across.normalize();

      norm.crossVectors(down, across).normalize();
      if (norm.x * (pts[s].x - center.x) + norm.z * (pts[s].z - center.z) < 0) {
        norm.negate();
        across.negate();
      }

      const flare = 1.0 + (s / Math.max(1, m - 1)) * 0.16;
      const halfW = 0.48 * sc * flare;
      const shiftedPos = pts[s].clone().addScaledVector(norm, radialLayerShift);
      frames.push({ pos: shiftedPos, across, down, norm, halfW });
    }

    const halfT = Math.max(0.045, Math.min(safeSlab * 0.72, 0.20 * sc));

    const ptOnTail = (
      f: { pos: THREE.Vector3; across: THREE.Vector3; norm: THREE.Vector3 },
      xOff: number,
      nOff: number
    ) => f.pos.clone().addScaledVector(f.across, xOff).addScaledVector(f.norm, nOff);

    for (let s = 0; s < m - 1; s++) {
      const fA = frames[s];
      const fB = frames[s + 1];
      const rowCol = (s + colorPhase) % 2 === 0 ? coffeeCol : snowCol;

      const negNA = fA.norm.clone().negate();
      const negNB = fB.norm.clone().negate();
      const negAcA = fA.across.clone().negate();
      const negAcB = fB.across.clone().negate();

      // Front 2 knitted columns (left [-halfW, 0] and right [0, +halfW], outward +norm)
      const fLA = ptOnTail(fA, -fA.halfW, halfT);
      const fMA = ptOnTail(fA, 0, halfT * 1.05);
      const fRA = ptOnTail(fA, fA.halfW, halfT);

      const fLB = ptOnTail(fB, -fB.halfW, halfT);
      const fMB = ptOnTail(fB, 0, halfT * 1.05);
      const fRB = ptOnTail(fB, fB.halfW, halfT);

      emitQuad(fLB, fMB, fMA, fLA, fB.norm, fB.norm, fA.norm, fA.norm, rowCol);
      emitQuad(fMB, fRB, fRA, fMA, fB.norm, fB.norm, fA.norm, fA.norm, rowCol);

      // Back 2 knitted columns (outward -norm)
      const bLA = ptOnTail(fA, -fA.halfW, -halfT);
      const bMA = ptOnTail(fA, 0, -halfT);
      const bRA = ptOnTail(fA, fA.halfW, -halfT);

      const bLB = ptOnTail(fB, -fB.halfW, -halfT);
      const bMB = ptOnTail(fB, 0, -halfT);
      const bRB = ptOnTail(fB, fB.halfW, -halfT);

      emitQuad(bMB, bLB, bLA, bMA, negNB, negNB, negNA, negNA, rowCol);
      emitQuad(bRB, bMB, bMA, bRA, negNB, negNB, negNA, negNA, rowCol);

      // Left & right side edges sealing the knitted ribbon
      emitQuad(bLB, fLB, fLA, bLA, negAcB, negAcB, negAcA, negAcA, rowCol);
      emitQuad(fRB, bRB, bRA, fRA, fB.across, fB.across, fA.across, fA.across, rowCol);
    }

    // Close start & hem end caps so the draped ribbon is watertight
    const fStart = frames[0];
    const startCol = colorPhase % 2 === 0 ? coffeeCol : snowCol;
    const upCapN = fStart.down.clone().negate();
    emitQuad(
      ptOnTail(fStart, -fStart.halfW, halfT),
      ptOnTail(fStart, fStart.halfW, halfT),
      ptOnTail(fStart, fStart.halfW, -halfT),
      ptOnTail(fStart, -fStart.halfW, -halfT),
      upCapN,
      upCapN,
      upCapN,
      upCapN,
      startCol
    );

    const fEnd = frames[m - 1];
    const endCol = (m - 2 + colorPhase) % 2 === 0 ? coffeeCol : snowCol;
    emitQuad(
      ptOnTail(fEnd, -fEnd.halfW, -halfT),
      ptOnTail(fEnd, fEnd.halfW, -halfT),
      ptOnTail(fEnd, fEnd.halfW, halfT),
      ptOnTail(fEnd, -fEnd.halfW, halfT),
      fEnd.down,
      fEnd.down,
      fEnd.down,
      fEnd.down,
      endCol
    );
  };

  emitTailBand(solution.tailA, 0, 0.03 * safeSlab);
  emitTailBand(solution.tailB, 1, -0.01 * safeSlab);

  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(outPos), 3));
  geom.setAttribute("normal", new THREE.BufferAttribute(new Float32Array(outNorm), 3));
  geom.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(outUv), 2));
  geom.setAttribute("color", new THREE.BufferAttribute(new Float32Array(outCol), 3));
  geom.computeBoundingBox();
  geom.computeBoundingSphere();

  const mat = createKnitSurfaceMaterial(yarnStyle, true);
  const mesh = new THREE.Mesh(geom, mat);
  mesh.name = "scarf-knit-band";
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  mesh.userData.slabRadius = safeSlab;
  return mesh;
}
