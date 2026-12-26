import * as THREE from "three";
import type { TopologyGraph, YarnStyle } from "../core/types";
import { computeSmoothOutwardNormals } from "../physics/cloth-world";
import { createKnitStitchTextures } from "./knit-surface-mesh";

/**
 * ============================================================================
 * YarnLoom v2 — Solid Double-Sided Thick Knit Cloth Renderer (100% Generic)
 *
 * Bridges tactile plush cloth doll aesthetics with authentic crochet anatomy:
 *   1. True Double-Sided Thick Fabric Slab (`+r_outer` outer face, `-r_inner`
 *      inner backing, and rounded plush bevel walls sealing every open rim —
 *      zero paper-thin edges, zero pinholes, zero fake inner white spheres!).
 *   2. 2x2 Per-Stitch Subdivided Geometric Relief: every stitch cell domes
 *      outward into a genuine 3D pillowy crochet bead with analytical smooth
 *      normals (scalloped real-yarn silhouettes + zero flat-faceted edges).
 *   3. Exact 1-Stitch-Per-Tile `[0,1]x[0,1]` 4-ply cotton Albedo/Normal/Bump/
 *      Roughness PBR material + soft combed-cotton microfiber sheen.
 *   4. Full `triToNodeId` raycast stitch pinpointing, Gaussian blush tinting,
 *      round focus, and strain heatmap support!
 * ============================================================================
 */

export interface SolidKnitClothOptions {
  graph: TopologyGraph;
  positions: Float32Array<ArrayBufferLike>;
  yarnStyle: YarnStyle;
  slabRadius: number;
  /** True for open pieces (hood, flat earmuffs, goggles, flat swatches) to generate inner face + rounded thick rim */
  doubleSidedSolid?: boolean;
  /** Optional first open turned round index (e.g. R6 on aviator hood); auto-detected if omitted */
  firstPartialRound?: number;
  activeRoundLimit?: number;
  closeTopCap?: boolean;
  closeBottomCap?: boolean;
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

const TMP_COL = new THREE.Color();
const TMP_BLUSH = new THREE.Color();
const GOLD_HI = new THREE.Color("#ffcf54");
const ROUND_HI = new THREE.Color("#dc6842");
const ROUND_DIM = new THREE.Color("#e8e1d5");

function evalStrainColor(strain: number, gapRisk: number, out: THREE.Color): void {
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

function createSolidKnitMaterial(yarnStyle: YarnStyle): THREE.MeshPhysicalMaterial {
  const tex = createKnitStitchTextures(yarnStyle);
  const mat = new THREE.MeshPhysicalMaterial({
    color: "#ffffff",
    vertexColors: true,
    roughness: 0.94,
    metalness: 0.0,
    sheen: 0.88,
    sheenRoughness: 0.66,
    sheenColor: new THREE.Color("#fff8ee"),
    side: THREE.FrontSide
  });
  if (tex) {
    mat.map = tex.albedoMap;
    mat.bumpMap = tex.bumpMap;
    mat.bumpScale = 0.075;
    mat.normalMap = tex.normalMap;
    mat.normalScale = new THREE.Vector2(0.92, 0.92);
    mat.roughnessMap = tex.roughnessMap;
  }
  return mat;
}

function detectFirstPartialRound(graph: TopologyGraph): number {
  if (graph.mode === "flat") return 0;
  const totalR = graph.roundRanges.length;
  for (let r = 1; r < totalR; r++) {
    if (graph.rounds[r]?.isTurnedPartial) return r;
  }
  return totalR;
}

function computeNodeColor(
  nodeId: number,
  opts: SolidKnitClothOptions,
  out: THREE.Color
): void {
  const nd = opts.graph.nodes[nodeId];
  if (opts.strainMode) {
    evalStrainColor(opts.strain?.[nodeId] ?? 0, opts.gapRisk?.[nodeId] ?? 0, out);
    return;
  }
  out.set(opts.colorOverride || nd.color || "#f7f3ec");
  if (opts.blushTintMap && opts.blushTintMap.length >= (nodeId + 1) * 4) {
    const b = nodeId * 4;
    const w = opts.blushTintMap[b + 3];
    if (w > 1e-4) {
      TMP_BLUSH.setRGB(opts.blushTintMap[b], opts.blushTintMap[b + 1], opts.blushTintMap[b + 2]);
      out.lerp(TMP_BLUSH, w);
    }
  }
  if (opts.selectedStitchIndex !== undefined && opts.selectedStitchIndex === nodeId) {
    out.lerp(GOLD_HI, 0.88);
  } else if (opts.highlightNodes && opts.highlightNodes.has(nodeId)) {
    out.lerp(GOLD_HI, 0.56);
  } else if (opts.selectedRound !== undefined && opts.selectedRound >= 0) {
    if (nd.round === opts.selectedRound) out.lerp(ROUND_HI, 0.48);
    else out.lerp(ROUND_DIM, 0.28);
  }
}

interface MeshAccumulator {
  pos: number[];
  norm: number[];
  uv: number[];
  col: number[];
  triNode: number[];
}

function pushTri(
  acc: MeshAccumulator,
  ax: number, ay: number, az: number, anx: number, any: number, anz: number, au: number, av: number, acr: number, acg: number, acb: number,
  bx: number, by: number, bz: number, bnx: number, bny: number, bnz: number, bu: number, bv: number, bcr: number, bcg: number, bcb: number,
  cx: number, cy: number, cz: number, cnx: number, cny: number, cnz: number, cu: number, cv: number, ccr: number, ccg: number, ccb: number,
  nodeId: number
): void {
  acc.pos.push(ax, ay, az, bx, by, bz, cx, cy, cz);
  acc.norm.push(anx, any, anz, bnx, bny, bnz, cnx, cny, cnz);
  acc.uv.push(au, av, bu, bv, cu, cv);
  acc.col.push(acr, acg, acb, bcr, bcg, bcb, ccr, ccg, ccb);
  acc.triNode.push(nodeId);
}

/**
 * Evaluates a watertight 2x2 subdivided stitch quad with smooth pillowed 3D crochet relief
 * (`h(u,v) = sin(pi*u)*sin(pi*v)` -> 0 on all 4 shared boundaries, plump dome at (0.5,0.5))
 * and analytical smooth displaced vertex normals!
 */
function emitPillowedStitchQuad(
  acc: MeshAccumulator,
  p00x: number, p00y: number, p00z: number, n00x: number, n00y: number, n00z: number, c00r: number, c00g: number, c00b: number,
  p10x: number, p10y: number, p10z: number, n10x: number, n10y: number, n10z: number, c10r: number, c10g: number, c10b: number,
  p11x: number, p11y: number, p11z: number, n11x: number, n11y: number, n11z: number, c11r: number, c11g: number, c11b: number,
  p01x: number, p01y: number, p01z: number, n01x: number, n01y: number, n01z: number, c01r: number, c01g: number, c01b: number,
  baseOffset: number,
  reliefAmp: number,
  nodeId: number
): void {
  const e1x = p10x - p00x, e1y = p10y - p00y, e1z = p10z - p00z;
  const e2x = p01x - p00x, e2y = p01y - p00y, e2z = p01z - p00z;
  const fnx = e1y * e2z - e1z * e2y;
  const fny = e1z * e2x - e1x * e2z;
  const fnz = e1x * e2y - e1y * e2x;
  const avgNx = n00x + n10x + n11x + n01x;
  const avgNy = n00y + n10y + n11y + n01y;
  const avgNz = n00z + n10z + n11z + n01z;
  const flipWinding = fnx * avgNx + fny * avgNy + fnz * avgNz < 0;

  const cellW = Math.max(0.25, Math.hypot(e1x, e1y, e1z));
  const cellH = Math.max(0.25, Math.hypot(e2x, e2y, e2z));
  const tux = e1x / cellW, tuy = e1y / cellW, tuz = e1z / cellW;
  const tvx = e2x / cellH, tvy = e2y / cellH, tvz = e2z / cellH;

  const gx = new Float32Array(9);
  const gy = new Float32Array(9);
  const gz = new Float32Array(9);
  const gnx = new Float32Array(9);
  const gny = new Float32Array(9);
  const gnz = new Float32Array(9);
  const gu = new Float32Array(9);
  const gv = new Float32Array(9);
  const gcr = new Float32Array(9);
  const gcg = new Float32Array(9);
  const gcb = new Float32Array(9);

  for (let iv = 0; iv < 3; iv++) {
    const v = iv * 0.5;
    const sv = Math.sin(Math.PI * v);
    const cv = Math.cos(Math.PI * v);
    for (let iu = 0; iu < 3; iu++) {
      const u = iu * 0.5;
      const su = Math.sin(Math.PI * u);
      const cu = Math.cos(Math.PI * u);
      const idx = iv * 3 + iu;

      const w00 = (1 - u) * (1 - v);
      const w10 = u * (1 - v);
      const w11 = u * v;
      const w01 = (1 - u) * v;

      let nx = n00x * w00 + n10x * w10 + n11x * w11 + n01x * w01;
      let ny = n00y * w00 + n10y * w10 + n11y * w11 + n01y * w01;
      let nz = n00z * w00 + n10z * w10 + n11z * w11 + n01z * w01;
      const nl = Math.hypot(nx, ny, nz) || 1;
      nx /= nl; ny /= nl; nz /= nl;

      const beadDome = su * sv;
      const edgeBraid = 0.20 * (su * (1 - sv) + sv * (1 - su));
      const h = beadDome + edgeBraid;
      const disp = baseOffset + (h - 0.24) * reliefAmp;

      gx[idx] = p00x * w00 + p10x * w10 + p11x * w11 + p01x * w01 + nx * disp;
      gy[idx] = p00y * w00 + p10y * w10 + p11y * w11 + p01y * w01 + ny * disp;
      gz[idx] = p00z * w00 + p10z * w10 + p11z * w11 + p01z * w01 + nz * disp;

      const dhdu = Math.PI * cu * (sv + 0.20 * (1 - sv));
      const dhdv = Math.PI * cv * (su + 0.20 * (1 - su));
      const slopeU = (reliefAmp * 0.65 / cellW) * dhdu;
      const slopeV = (reliefAmp * 0.65 / cellH) * dhdv;
      let dnx = nx - tux * slopeU - tvx * slopeV;
      let dny = ny - tuy * slopeU - tvy * slopeV;
      let dnz = nz - tuz * slopeU - tvz * slopeV;
      const dnl = Math.hypot(dnx, dny, dnz) || 1;
      gnx[idx] = dnx / dnl;
      gny[idx] = dny / dnl;
      gnz[idx] = dnz / dnl;

      gu[idx] = u;
      gv[idx] = v;

      const ao = 0.95 + 0.06 * h;
      gcr[idx] = Math.min(1, (c00r * w00 + c10r * w10 + c11r * w11 + c01r * w01) * ao);
      gcg[idx] = Math.min(1, (c00g * w00 + c10g * w10 + c11g * w11 + c01g * w01) * ao);
      gcb[idx] = Math.min(1, (c00b * w00 + c10b * w10 + c11b * w11 + c01b * w01) * ao);
    }
  }

  for (let iv = 0; iv < 2; iv++) {
    for (let iu = 0; iu < 2; iu++) {
      const a = iv * 3 + iu;
      const b = iv * 3 + (iu + 1);
      const c = (iv + 1) * 3 + (iu + 1);
      const d = (iv + 1) * 3 + iu;
      if (!flipWinding) {
        pushTri(
          acc,
          gx[a], gy[a], gz[a], gnx[a], gny[a], gnz[a], gu[a], gv[a], gcr[a], gcg[a], gcb[a],
          gx[b], gy[b], gz[b], gnx[b], gny[b], gnz[b], gu[b], gv[b], gcr[b], gcg[b], gcb[b],
          gx[c], gy[c], gz[c], gnx[c], gny[c], gnz[c], gu[c], gv[c], gcr[c], gcg[c], gcb[c],
          nodeId
        );
        pushTri(
          acc,
          gx[a], gy[a], gz[a], gnx[a], gny[a], gnz[a], gu[a], gv[a], gcr[a], gcg[a], gcb[a],
          gx[c], gy[c], gz[c], gnx[c], gny[c], gnz[c], gu[c], gv[c], gcr[c], gcg[c], gcb[c],
          gx[d], gy[d], gz[d], gnx[d], gny[d], gnz[d], gu[d], gv[d], gcr[d], gcg[d], gcb[d],
          nodeId
        );
      } else {
        pushTri(
          acc,
          gx[a], gy[a], gz[a], gnx[a], gny[a], gnz[a], gu[a], gv[a], gcr[a], gcg[a], gcb[a],
          gx[c], gy[c], gz[c], gnx[c], gny[c], gnz[c], gu[c], gv[c], gcr[c], gcg[c], gcb[c],
          gx[b], gy[b], gz[b], gnx[b], gny[b], gnz[b], gu[b], gv[b], gcr[b], gcg[b], gcb[b],
          nodeId
        );
        pushTri(
          acc,
          gx[a], gy[a], gz[a], gnx[a], gny[a], gnz[a], gu[a], gv[a], gcr[a], gcg[a], gcb[a],
          gx[d], gy[d], gz[d], gnx[d], gny[d], gnz[d], gu[d], gv[d], gcr[d], gcg[d], gcb[d],
          gx[c], gy[c], gz[c], gnx[c], gny[c], gnz[c], gu[c], gv[c], gcr[c], gcg[c], gcb[c],
          nodeId
        );
      }
    }
  }
}

/**
 * Emits a smooth reverse-wound inner backing quad (`-innerOffset`) for open solid knitted fabrics
 * (hood inside, earmuff back, flat swatch wrong side).
 */
function emitInnerBackingQuad(
  acc: MeshAccumulator,
  p00x: number, p00y: number, p00z: number, n00x: number, n00y: number, n00z: number, c00r: number, c00g: number, c00b: number,
  p10x: number, p10y: number, p10z: number, n10x: number, n10y: number, n10z: number, c10r: number, c10g: number, c10b: number,
  p11x: number, p11y: number, p11z: number, n11x: number, n11y: number, n11z: number, c11r: number, c11g: number, c11b: number,
  p01x: number, p01y: number, p01z: number, n01x: number, n01y: number, n01z: number, c01r: number, c01g: number, c01b: number,
  innerOffset: number,
  nodeId: number
): void {
  const ax = p00x - n00x * innerOffset, ay = p00y - n00y * innerOffset, az = p00z - n00z * innerOffset;
  const bx = p10x - n10x * innerOffset, by = p10y - n10y * innerOffset, bz = p10z - n10z * innerOffset;
  const cx = p11x - n11x * innerOffset, cy = p11y - n11y * innerOffset, cz = p11z - n11z * innerOffset;
  const dx = p01x - n01x * innerOffset, dy = p01y - n01y * innerOffset, dz = p01z - n01z * innerOffset;

  const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
  const e2x = dx - ax, e2y = dy - ay, e2z = dz - az;
  const fnx = e1y * e2z - e1z * e2y;
  const fny = e1z * e2x - e1x * e2z;
  const fnz = e1x * e2y - e1y * e2x;
  const inNx = -(n00x + n10x + n11x + n01x);
  const inNy = -(n00y + n10y + n11y + n01y);
  const inNz = -(n00z + n10z + n11z + n01z);
  const flip = fnx * inNx + fny * inNy + fnz * inNz < 0;

  const shade = 0.88;
  if (!flip) {
    pushTri(
      acc,
      ax, ay, az, -n00x, -n00y, -n00z, 0, 0, c00r * shade, c00g * shade, c00b * shade,
      bx, by, bz, -n10x, -n10y, -n10z, 1, 0, c10r * shade, c10g * shade, c10b * shade,
      cx, cy, cz, -n11x, -n11y, -n11z, 1, 1, c11r * shade, c11g * shade, c11b * shade,
      nodeId
    );
    pushTri(
      acc,
      ax, ay, az, -n00x, -n00y, -n00z, 0, 0, c00r * shade, c00g * shade, c00b * shade,
      cx, cy, cz, -n11x, -n11y, -n11z, 1, 1, c11r * shade, c11g * shade, c11b * shade,
      dx, dy, dz, -n01x, -n01y, -n01z, 0, 1, c01r * shade, c01g * shade, c01b * shade,
      nodeId
    );
  } else {
    pushTri(
      acc,
      ax, ay, az, -n00x, -n00y, -n00z, 0, 0, c00r * shade, c00g * shade, c00b * shade,
      cx, cy, cz, -n11x, -n11y, -n11z, 1, 1, c11r * shade, c11g * shade, c11b * shade,
      bx, by, bz, -n10x, -n10y, -n10z, 1, 0, c10r * shade, c10g * shade, c10b * shade,
      nodeId
    );
    pushTri(
      acc,
      ax, ay, az, -n00x, -n00y, -n00z, 0, 0, c00r * shade, c00g * shade, c00b * shade,
      dx, dy, dz, -n01x, -n01y, -n01z, 0, 1, c01r * shade, c01g * shade, c01b * shade,
      cx, cy, cz, -n11x, -n11y, -n11z, 1, 1, c11r * shade, c11g * shade, c11b * shade,
      nodeId
    );
  }
}

/**
 * Emits a plush rounded 2-strip knitted bevel edge wall sealing an open boundary edge `(a -> b)`
 * between the outer surface (`+outerOff`) and inner backing (`-innerOff`).
 */
function emitRoundedRimEdge(
  acc: MeshAccumulator,
  ax: number, ay: number, az: number, anx: number, any: number, anz: number, acr: number, acg: number, acb: number,
  bx: number, by: number, bz: number, bnx: number, bny: number, bnz: number, bcr: number, bcg: number, bcb: number,
  outDirX: number, outDirY: number, outDirZ: number,
  outerOff: number,
  innerOff: number,
  bevelBulge: number,
  nodeId: number
): void {
  const oAx = ax + anx * outerOff, oAy = ay + any * outerOff, oAz = az + anz * outerOff;
  const oBx = bx + bnx * outerOff, oBy = by + bny * outerOff, oBz = bz + bnz * outerOff;
  const iAx = ax - anx * innerOff, iAy = ay - any * innerOff, iAz = az - anz * innerOff;
  const iBx = bx - bnx * innerOff, iBy = by - bny * innerOff, iBz = bz - bnz * innerOff;

  const mAx = 0.5 * (oAx + iAx) + outDirX * bevelBulge;
  const mAy = 0.5 * (oAy + iAy) + outDirY * bevelBulge;
  const mAz = 0.5 * (oAz + iAz) + outDirZ * bevelBulge;
  const mBx = 0.5 * (oBx + iBx) + outDirX * bevelBulge;
  const mBy = 0.5 * (oBy + iBy) + outDirY * bevelBulge;
  const mBz = 0.5 * (oBz + iBz) + outDirZ * bevelBulge;

  const emitBand = (
    p0x: number, p0y: number, p0z: number, n0x: number, n0y: number, n0z: number,
    p1x: number, p1y: number, p1z: number, n1x: number, n1y: number, n1z: number,
    p2x: number, p2y: number, p2z: number, n2x: number, n2y: number, n2z: number,
    p3x: number, p3y: number, p3z: number, n3x: number, n3y: number, n3z: number,
    v0: number, v1: number
  ) => {
    const ex1 = p1x - p0x, ey1 = p1y - p0y, ez1 = p1z - p0z;
    const ex2 = p3x - p0x, ey2 = p3y - p0y, ez2 = p3z - p0z;
    const fx = ey1 * ez2 - ez1 * ey2;
    const fy = ez1 * ex2 - ex1 * ez2;
    const fz = ex1 * ey2 - ey1 * ex2;
    const refDot = fx * outDirX + fy * outDirY + fz * outDirZ;
    if (refDot >= 0) {
      pushTri(
        acc,
        p0x, p0y, p0z, n0x, n0y, n0z, 0, v0, acr, acg, acb,
        p1x, p1y, p1z, n1x, n1y, n1z, 1, v0, bcr, bcg, bcb,
        p2x, p2y, p2z, n2x, n2y, n2z, 1, v1, bcr, bcg, bcb,
        nodeId
      );
      pushTri(
        acc,
        p0x, p0y, p0z, n0x, n0y, n0z, 0, v0, acr, acg, acb,
        p2x, p2y, p2z, n2x, n2y, n2z, 1, v1, bcr, bcg, bcb,
        p3x, p3y, p3z, n3x, n3y, n3z, 0, v1, acr, acg, acb,
        nodeId
      );
    } else {
      pushTri(
        acc,
        p0x, p0y, p0z, n0x, n0y, n0z, 0, v0, acr, acg, acb,
        p2x, p2y, p2z, n2x, n2y, n2z, 1, v1, bcr, bcg, bcb,
        p1x, p1y, p1z, n1x, n1y, n1z, 1, v0, bcr, bcg, bcb,
        nodeId
      );
      pushTri(
        acc,
        p0x, p0y, p0z, n0x, n0y, n0z, 0, v0, acr, acg, acb,
        p3x, p3y, p3z, n3x, n3y, n3z, 0, v1, acr, acg, acb,
        p2x, p2y, p2z, n2x, n2y, n2z, 1, v1, bcr, bcg, bcb,
        nodeId
      );
    }
  };

  // Map edge bevel UVs cleanly onto the solid cotton top-braid band (v in 0.84..0.96, zero zebra hole smearing!)
  emitBand(
    oAx, oAy, oAz, anx, any, anz,
    oBx, oBy, oBz, bnx, bny, bnz,
    mBx, mBy, mBz, outDirX, outDirY, outDirZ,
    mAx, mAy, mAz, outDirX, outDirY, outDirZ,
    0.84, 0.91
  );
  emitBand(
    mAx, mAy, mAz, outDirX, outDirY, outDirZ,
    mBx, mBy, mBz, outDirX, outDirY, outDirZ,
    iBx, iBy, iBz, -bnx, -bny, -bnz,
    iAx, iAy, iAz, -anx, -any, -anz,
    0.91, 0.97
  );
}

/**
 * Builds a watertight, thick, pillowed 3D crochet cloth mesh directly from ANY
 * `TopologyGraph` + `positions`. Works universally for closed dolls, open turned hoods,
 * flat 2-round discs/earmuffs, goggles, carrot cones, pouches, and flat swatches!
 */
export function buildSolidKnitClothMesh(opts: SolidKnitClothOptions): THREE.Mesh {
  const { graph, positions, yarnStyle, slabRadius } = opts;
  const nodes = graph.nodes;
  const n = nodes.length;
  const totalR = graph.roundRanges.length;
  const limitR = Math.min(totalR, Math.max(0, opts.activeRoundLimit ?? totalR));

  const acc: MeshAccumulator = { pos: [], norm: [], uv: [], col: [], triNode: [] };
  if (n === 0 || limitR === 0 || positions.length < n * 3) {
    const empty = new THREE.Mesh(new THREE.BufferGeometry(), createSolidKnitMaterial(yarnStyle));
    empty.userData.triToNodeId = new Int32Array(0);
    if (opts.partId) empty.userData.partId = opts.partId;
    if (opts.stitchPartId) empty.userData.stitchPartId = opts.stitchPartId;
    return empty;
  }

  const normals = computeSmoothOutwardNormals(graph, positions);
  const firstPartial = opts.firstPartialRound ?? detectFirstPartialRound(graph);
  const isRoundMode = graph.mode === "round";
  const doubleSided =
    opts.doubleSidedSolid ?? (!isRoundMode || firstPartial < limitR || !(opts.closeBottomCap ?? false));

  const outerBaseOff = 0.66 * slabRadius;
  const reliefAmp = 0.30 * slabRadius;
  const innerOff = 0.68 * slabRadius;
  const rimOuterOff = outerBaseOff - 0.24 * reliefAmp;
  const rimBevelBulge = 0.34 * slabRadius;

  const nodeR = new Float32Array(n);
  const nodeG = new Float32Array(n);
  const nodeB = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    computeNodeColor(i, opts, TMP_COL);
    nodeR[i] = TMP_COL.r;
    nodeG[i] = TMP_COL.g;
    nodeB[i] = TMP_COL.b;
  }

  const sampleRing = (
    rIdx: number,
    u: number,
    closed: boolean,
    out: Float32Array
  ): number => {
    const rg = graph.roundRanges[rIdx];
    const cnt = rg.count;
    if (cnt === 1) {
      const id = rg.start;
      const o = id * 3;
      out[0] = positions[o]; out[1] = positions[o + 1]; out[2] = positions[o + 2];
      out[3] = normals[o]; out[4] = normals[o + 1]; out[5] = normals[o + 2];
      out[6] = nodeR[id]; out[7] = nodeG[id]; out[8] = nodeB[id];
      return id;
    }
    let k0: number, k1: number, f: number;
    if (closed) {
      let wrapped = u % cnt;
      if (wrapped < 0) wrapped += cnt;
      k0 = Math.floor(wrapped) % cnt;
      k1 = (k0 + 1) % cnt;
      f = wrapped - Math.floor(wrapped);
    } else {
      const clamped = Math.max(0, Math.min(cnt - 1, u));
      k0 = Math.min(cnt - 2, Math.floor(clamped));
      k1 = k0 + 1;
      f = clamped - k0;
    }
    const id0 = rg.start + k0;
    const id1 = rg.start + k1;
    const o0 = id0 * 3, o1 = id1 * 3;
    const om = 1 - f;
    out[0] = positions[o0] * om + positions[o1] * f;
    out[1] = positions[o0 + 1] * om + positions[o1 + 1] * f;
    out[2] = positions[o0 + 2] * om + positions[o1 + 2] * f;
    let nx = normals[o0] * om + normals[o1] * f;
    let ny = normals[o0 + 1] * om + normals[o1 + 1] * f;
    let nz = normals[o0 + 2] * om + normals[o1 + 2] * f;
    const nl = Math.hypot(nx, ny, nz) || 1;
    out[3] = nx / nl; out[4] = ny / nl; out[5] = nz / nl;
    out[6] = nodeR[id0] * om + nodeR[id1] * f;
    out[7] = nodeG[id0] * om + nodeG[id1] * f;
    out[8] = nodeB[id0] * om + nodeB[id1] * f;
    return f < 0.5 ? id0 : id1;
  };

  const s00 = new Float32Array(9);
  const s10 = new Float32Array(9);
  const s11 = new Float32Array(9);
  const s01 = new Float32Array(9);

  // 1. Magic-Ring Top Caps (R0 + every parallel branch start, e.g. twin bunny ear tips!)
  // Only skip closing R0 for truly wide open lace chain rings (`>= 12ch`); packed rings pull tight!
  if (isRoundMode && limitR >= 1 && (opts.closeTopCap ?? true)) {
    for (let capR = 0; capR < limitR; capR++) {
      if (capR !== 0 && !graph.rounds[capR]?.branch?.isBranchStart) continue;
      if ((graph.rounds[capR]?.chainRingSize ?? 0) >= 12) continue;
      const r0 = graph.roundRanges[capR];
      if (!r0 || r0.count < 3) continue;
      let cx = 0, cy = 0, cz = 0, cnx = 0, cny = 0, cnz = 0, cr = 0, cg = 0, cb = 0;
      for (let k = 0; k < r0.count; k++) {
        const id = r0.start + k;
        const o = id * 3;
        cx += positions[o]; cy += positions[o + 1]; cz += positions[o + 2];
        cnx += normals[o]; cny += normals[o + 1]; cnz += normals[o + 2];
        cr += nodeR[id]; cg += nodeG[id]; cb += nodeB[id];
      }
      const inv = 1 / r0.count;
      cx *= inv; cy *= inv; cz *= inv;
      const cnl = Math.hypot(cnx, cny, cnz) || 1;
      cnx /= cnl; cny /= cnl; cnz /= cnl;
      cr *= inv; cg *= inv; cb *= inv;

      for (let k = 0; k < r0.count; k++) {
        const idA = r0.start + k;
        const idB = r0.start + ((k + 1) % r0.count);
        const oA = idA * 3, oB = idB * 3;
        const midX = 0.5 * (cx + positions[oA]);
        const midY = 0.5 * (cy + positions[oA + 1]);
        const midZ = 0.5 * (cz + positions[oA + 2]);
        const midBx = 0.5 * (cx + positions[oB]);
        const midBy = 0.5 * (cy + positions[oB + 1]);
        const midBz = 0.5 * (cz + positions[oB + 2]);
        emitPillowedStitchQuad(
          acc,
          midX, midY, midZ, cnx, cny, cnz, cr, cg, cb,
          midBx, midBy, midBz, cnx, cny, cnz, cr, cg, cb,
          positions[oB], positions[oB + 1], positions[oB + 2], normals[oB], normals[oB + 1], normals[oB + 2], nodeR[idB], nodeG[idB], nodeB[idB],
          positions[oA], positions[oA + 1], positions[oA + 2], normals[oA], normals[oA + 1], normals[oA + 2], nodeR[idA], nodeG[idA], nodeB[idA],
          outerBaseOff,
          reliefAmp * 0.85,
          idA
        );
        const e1x = midBx - cx, e1y = midBy - cy, e1z = midBz - cz;
        const e2x = midX - cx, e2y = midY - cy, e2z = midZ - cz;
        const dot = (e1y * e2z - e1z * e2y) * cnx + (e1z * e2x - e1x * e2z) * cny + (e1x * e2y - e1y * e2x) * cnz;
        const poleOff = rimOuterOff;
        const pcx = cx + cnx * poleOff, pcy = cy + cny * poleOff, pcz = cz + cnz * poleOff;
        const pmAx = midX + cnx * poleOff, pmAy = midY + cny * poleOff, pmAz = midZ + cnz * poleOff;
        const pmBx = midBx + cnx * poleOff, pmBy = midBy + cny * poleOff, pmBz = midBz + cnz * poleOff;
        if (dot >= 0) {
          pushTri(acc, pcx, pcy, pcz, cnx, cny, cnz, 0.5, 0, cr, cg, cb, pmBx, pmBy, pmBz, cnx, cny, cnz, 1, 0.5, cr, cg, cb, pmAx, pmAy, pmAz, cnx, cny, cnz, 0, 0.5, cr, cg, cb, idA);
        } else {
          pushTri(acc, pcx, pcy, pcz, cnx, cny, cnz, 0.5, 0, cr, cg, cb, pmAx, pmAy, pmAz, cnx, cny, cnz, 0, 0.5, cr, cg, cb, pmBx, pmBy, pmBz, cnx, cny, cnz, 1, 0.5, cr, cg, cb, idA);
        }

        if (doubleSided) {
          emitInnerBackingQuad(
            acc,
            cx, cy, cz, cnx, cny, cnz, cr, cg, cb,
            cx, cy, cz, cnx, cny, cnz, cr, cg, cb,
            positions[oB], positions[oB + 1], positions[oB + 2], normals[oB], normals[oB + 1], normals[oB + 2], nodeR[idB], nodeG[idB], nodeB[idB],
            positions[oA], positions[oA + 1], positions[oA + 2], normals[oA], normals[oA + 1], normals[oA + 2], nodeR[idA], nodeG[idA], nodeB[idA],
            innerOff,
            idA
          );
        }
      }
    }
  }

  // 2. Round-to-Round Continuous 1-Stitch-Per-Tile Bands
  for (let r = 1; r < limitR; r++) {
    // Skip disjoint branch start (already capped independently above!) and secondary surface edges (e.g. R3 rim trim!)
    if (
      graph.rounds[r]?.branch?.isBranchStart ||
      graph.rounds[r]?.surfaceAttachRound !== undefined ||
      graph.rounds[r - 1]?.surfaceAttachRound !== undefined
    ) {
      continue;
    }

    const curRg = graph.roundRanges[r];
    const joinParents = graph.joinOrderedParents?.[r];
    const prevRg = graph.roundRanges[r - 1];
    if (curRg.count < 2 || (!joinParents && prevRg.count < 2)) continue;

    const curOpen = !isRoundMode || r >= firstPartial;
    const prevOpen = !isRoundMode || (r - 1) >= firstPartial;
    const isSeamTransition = isRoundMode && !joinParents && r === firstPartial && curRg.count <= prevRg.count;

    // Watertight two-pointer vertex-merged band: visits EVERY vertex on BOTH prev ring (or joined multi-tube rim!)
    // and curRg so decrease/increase & multi-tube join rounds NEVER leave T-junction cracks!
    const useZipper =
      Boolean(joinParents && joinParents.length >= 2) ||
      (!isSeamTransition && !curOpen && !prevOpen && curRg.count !== prevRg.count);
    if (useZipper) {
      const mPrev = joinParents ? joinParents.length : prevRg.count;
      const mCur = curRg.count;
      let iP = 0;
      let iC = 0;
      const prevIdAt = (idx: number): number =>
        joinParents ? joinParents[idx % mPrev] : prevRg.start + (idx % mPrev);
      const pushZipTri = (aId: number, bId: number, cId: number, nodeId: number, uA: number, vA: number, uB: number, vB: number, uC: number, vC: number) => {
        const oa = aId * 3, ob = bId * 3, oc = cId * 3;
        const ax = positions[oa] + normals[oa] * rimOuterOff, ay = positions[oa + 1] + normals[oa + 1] * rimOuterOff, az = positions[oa + 2] + normals[oa + 2] * rimOuterOff;
        const bx = positions[ob] + normals[ob] * rimOuterOff, by = positions[ob + 1] + normals[ob + 1] * rimOuterOff, bz = positions[ob + 2] + normals[ob + 2] * rimOuterOff;
        const cx = positions[oc] + normals[oc] * rimOuterOff, cy = positions[oc + 1] + normals[oc + 1] * rimOuterOff, cz = positions[oc + 2] + normals[oc + 2] * rimOuterOff;
        const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
        const e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
        const fnx = e1y * e2z - e1z * e2y, fny = e1z * e2x - e1x * e2z, fnz = e1x * e2y - e1y * e2x;
        const dot = fnx * (normals[oa] + normals[ob] + normals[oc]) + fny * (normals[oa + 1] + normals[ob + 1] + normals[oc + 1]) + fnz * (normals[oa + 2] + normals[ob + 2] + normals[oc + 2]);
        if (dot >= 0) {
          pushTri(acc, ax, ay, az, normals[oa], normals[oa + 1], normals[oa + 2], uA, vA, nodeR[aId], nodeG[aId], nodeB[aId], bx, by, bz, normals[ob], normals[ob + 1], normals[ob + 2], uB, vB, nodeR[bId], nodeG[bId], nodeB[bId], cx, cy, cz, normals[oc], normals[oc + 1], normals[oc + 2], uC, vC, nodeR[cId], nodeG[cId], nodeB[cId], nodeId);
        } else {
          pushTri(acc, ax, ay, az, normals[oa], normals[oa + 1], normals[oa + 2], uA, vA, nodeR[aId], nodeG[aId], nodeB[aId], cx, cy, cz, normals[oc], normals[oc + 1], normals[oc + 2], uC, vC, nodeR[cId], nodeG[cId], nodeB[cId], bx, by, bz, normals[ob], normals[ob + 1], normals[ob + 2], uB, vB, nodeR[bId], nodeG[bId], nodeB[bId], nodeId);
        }
        if (doubleSided) {
          const iax = positions[oa] - normals[oa] * innerOff, iay = positions[oa + 1] - normals[oa + 1] * innerOff, iaz = positions[oa + 2] - normals[oa + 2] * innerOff;
          const ibx = positions[ob] - normals[ob] * innerOff, iby = positions[ob + 1] - normals[ob + 1] * innerOff, ibz = positions[ob + 2] - normals[ob + 2] * innerOff;
          const icx = positions[oc] - normals[oc] * innerOff, icy = positions[oc + 1] - normals[oc + 1] * innerOff, icz = positions[oc + 2] - normals[oc + 2] * innerOff;
          const sh = 0.88;
          if (dot >= 0) {
            pushTri(acc, iax, iay, iaz, -normals[oa], -normals[oa + 1], -normals[oa + 2], uA, vA, nodeR[aId] * sh, nodeG[aId] * sh, nodeB[aId] * sh, icx, icy, icz, -normals[oc], -normals[oc + 1], -normals[oc + 2], uC, vC, nodeR[cId] * sh, nodeG[cId] * sh, nodeB[cId] * sh, ibx, iby, ibz, -normals[ob], -normals[ob + 1], -normals[ob + 2], uB, vB, nodeR[bId] * sh, nodeG[bId] * sh, nodeB[bId] * sh, nodeId);
          } else {
            pushTri(acc, iax, iay, iaz, -normals[oa], -normals[oa + 1], -normals[oa + 2], uA, vA, nodeR[aId] * sh, nodeG[aId] * sh, nodeB[aId] * sh, ibx, iby, ibz, -normals[ob], -normals[ob + 1], -normals[ob + 2], uB, vB, nodeR[bId] * sh, nodeG[bId] * sh, nodeB[bId] * sh, icx, icy, icz, -normals[oc], -normals[oc + 1], -normals[oc + 2], uC, vC, nodeR[cId] * sh, nodeG[cId] * sh, nodeB[cId] * sh, nodeId);
          }
        }
      };

      while (iP < mPrev || iC < mCur) {
        const p0 = prevIdAt(iP);
        const c0 = curRg.start + (iC % mCur);
        const nextPFrac = (iP + 1) / mPrev;
        const nextCFrac = (iC + 1) / mCur;
        if (iP < mPrev && (iC >= mCur || nextPFrac <= nextCFrac)) {
          const p1 = prevIdAt(iP + 1);
          pushZipTri(p0, p1, c0, c0, 0, 0, 1, 0, 0.5, 1);
          iP++;
        } else {
          const c1 = curRg.start + ((iC + 1) % mCur);
          pushZipTri(p0, c1, c0, c0, 0.5, 0, 1, 1, 0, 1);
          iC++;
        }
      }
    } else {
      const segCount = curOpen ? curRg.count - 1 : curRg.count;
      for (let k = 0; k < segCount; k++) {
        const idCur0 = curRg.start + k;
        const idCur1 = curOpen ? idCur0 + 1 : curRg.start + ((k + 1) % curRg.count);
        const oC0 = idCur0 * 3, oC1 = idCur1 * 3;

        let uPrev0: number, uPrev1: number;
        if (isSeamTransition) {
          uPrev0 = k;
          uPrev1 = k + 1;
        } else if (curOpen) {
          const denom = Math.max(1, curRg.count - 1);
          const span = prevOpen ? Math.max(1, prevRg.count - 1) : prevRg.count;
          uPrev0 = (k / denom) * span;
          uPrev1 = ((k + 1) / denom) * span;
        } else {
          uPrev0 = (k / curRg.count) * prevRg.count;
          uPrev1 = ((k + 1) / curRg.count) * prevRg.count;
        }

        sampleRing(r - 1, uPrev0, !prevOpen, s00);
        sampleRing(r - 1, uPrev1, !prevOpen, s10);
        s01[0] = positions[oC0]; s01[1] = positions[oC0 + 1]; s01[2] = positions[oC0 + 2];
        s01[3] = normals[oC0]; s01[4] = normals[oC0 + 1]; s01[5] = normals[oC0 + 2];
        s01[6] = nodeR[idCur0]; s01[7] = nodeG[idCur0]; s01[8] = nodeB[idCur0];
        s11[0] = positions[oC1]; s11[1] = positions[oC1 + 1]; s11[2] = positions[oC1 + 2];
        s11[3] = normals[oC1]; s11[4] = normals[oC1 + 1]; s11[5] = normals[oC1 + 2];
        s11[6] = nodeR[idCur1]; s11[7] = nodeG[idCur1]; s11[8] = nodeB[idCur1];

        emitPillowedStitchQuad(
          acc,
          s00[0], s00[1], s00[2], s00[3], s00[4], s00[5], s00[6], s00[7], s00[8],
          s10[0], s10[1], s10[2], s10[3], s10[4], s10[5], s10[6], s10[7], s10[8],
          s11[0], s11[1], s11[2], s11[3], s11[4], s11[5], s11[6], s11[7], s11[8],
          s01[0], s01[1], s01[2], s01[3], s01[4], s01[5], s01[6], s01[7], s01[8],
          outerBaseOff,
          reliefAmp,
          idCur0
        );

        if (doubleSided) {
          emitInnerBackingQuad(
            acc,
            s00[0], s00[1], s00[2], s00[3], s00[4], s00[5], s00[6], s00[7], s00[8],
            s10[0], s10[1], s10[2], s10[3], s10[4], s10[5], s10[6], s10[7], s10[8],
            s11[0], s11[1], s11[2], s11[3], s11[4], s11[5], s11[6], s11[7], s11[8],
            s01[0], s01[1], s01[2], s01[3], s01[4], s01[5], s01[6], s01[7], s01[8],
            innerOff,
            idCur0
          );
        }
      }
    }

    if (doubleSided && curOpen) {
      const emitSideEdge = (prevU: number, curId: number, sign: number) => {
        sampleRing(r - 1, prevU, !prevOpen, s00);
        const oC = curId * 3;
        const innerNbr = sign < 0 ? Math.min(curRg.start + curRg.count - 1, curId + 1) : Math.max(curRg.start, curId - 1);
        const oIn = innerNbr * 3;
        let ox = positions[oC] - positions[oIn];
        let oy = positions[oC + 1] - positions[oIn + 1];
        let oz = positions[oC + 2] - positions[oIn + 2];
        const ol = Math.hypot(ox, oy, oz) || 1;
        ox /= ol; oy /= ol; oz /= ol;
        emitRoundedRimEdge(
          acc,
          s00[0], s00[1], s00[2], s00[3], s00[4], s00[5], s00[6], s00[7], s00[8],
          positions[oC], positions[oC + 1], positions[oC + 2], normals[oC], normals[oC + 1], normals[oC + 2], nodeR[curId], nodeG[curId], nodeB[curId],
          ox, oy, oz,
          rimOuterOff,
          innerOff,
          rimBevelBulge,
          curId
        );
      };
      emitSideEdge(0, curRg.start, -1);
      const rightPrevU = isSeamTransition ? curRg.count - 1 : prevOpen ? prevRg.count - 1 : prevRg.count;
      emitSideEdge(rightPrevU, curRg.start + curRg.count - 1, 1);
    }
  }

  // 3. Seal Last Main Round (skip trailing secondary surface edge trim rounds!)
  let lastR = limitR - 1;
  while (lastR > 0 && graph.rounds[lastR]?.surfaceAttachRound !== undefined) {
    lastR--;
  }
  const lastRg = graph.roundRanges[lastR];
  const lastIsOpen = !isRoundMode || lastR >= firstPartial;

  if (isRoundMode && !lastIsOpen && (opts.closeBottomCap ?? false) && lastRg.count >= 3) {
    let cx = 0, cy = 0, cz = 0, cnx = 0, cny = 0, cnz = 0, cr = 0, cg = 0, cb = 0;
    for (let k = 0; k < lastRg.count; k++) {
      const id = lastRg.start + k;
      const o = id * 3;
      cx += positions[o]; cy += positions[o + 1]; cz += positions[o + 2];
      cnx += normals[o]; cny += normals[o + 1]; cnz += normals[o + 2];
      cr += nodeR[id]; cg += nodeG[id]; cb += nodeB[id];
    }
    const inv = 1 / lastRg.count;
    cx *= inv; cy *= inv; cz *= inv;
    const cnl = Math.hypot(cnx, cny, cnz) || 1;
    cnx /= cnl; cny /= cnl; cnz /= cnl;
    cr *= inv; cg *= inv; cb *= inv;
    const poleOff = rimOuterOff;
    const pcx = cx + cnx * poleOff, pcy = cy + cny * poleOff, pcz = cz + cnz * poleOff;

    for (let k = 0; k < lastRg.count; k++) {
      const idA = lastRg.start + k;
      const idB = lastRg.start + ((k + 1) % lastRg.count);
      const oA = idA * 3, oB = idB * 3;
      const ax = positions[oA] + normals[oA] * poleOff;
      const ay = positions[oA + 1] + normals[oA + 1] * poleOff;
      const az = positions[oA + 2] + normals[oA + 2] * poleOff;
      const bx = positions[oB] + normals[oB] * poleOff;
      const by = positions[oB + 1] + normals[oB + 1] * poleOff;
      const bz = positions[oB + 2] + normals[oB + 2] * poleOff;
      const e1x = bx - pcx, e1y = by - pcy, e1z = bz - pcz;
      const e2x = ax - pcx, e2y = ay - pcy, e2z = az - pcz;
      const dot = (e1y * e2z - e1z * e2y) * cnx + (e1z * e2x - e1x * e2z) * cny + (e1x * e2y - e1y * e2x) * cnz;
      if (dot >= 0) {
        pushTri(acc, pcx, pcy, pcz, cnx, cny, cnz, 0.5, 1, cr, cg, cb, bx, by, bz, normals[oB], normals[oB + 1], normals[oB + 2], 1, 0, nodeR[idB], nodeG[idB], nodeB[idB], ax, ay, az, normals[oA], normals[oA + 1], normals[oA + 2], 0, 0, nodeR[idA], nodeG[idA], nodeB[idA], idA);
      } else {
        pushTri(acc, pcx, pcy, pcz, cnx, cny, cnz, 0.5, 1, cr, cg, cb, ax, ay, az, normals[oA], normals[oA + 1], normals[oA + 2], 0, 0, nodeR[idA], nodeG[idA], nodeB[idA], bx, by, bz, normals[oB], normals[oB + 1], normals[oB + 2], 1, 0, nodeR[idB], nodeG[idB], nodeB[idB], idA);
      }
    }
  } else if (doubleSided && lastRg.count >= 2 && lastR >= 1) {
    const prevRg = graph.roundRanges[lastR - 1];
    const rimSegs = lastIsOpen ? lastRg.count - 1 : lastRg.count;
    for (let k = 0; k < rimSegs; k++) {
      const idA = lastRg.start + k;
      const idB = lastIsOpen ? idA + 1 : lastRg.start + ((k + 1) % lastRg.count);
      const oA = idA * 3, oB = idB * 3;
      const prevIdx = prevRg.start + Math.min(prevRg.count - 1, Math.floor((k / Math.max(1, lastRg.count)) * prevRg.count));
      const oP = prevIdx * 3;
      let ox = 0.5 * (positions[oA] + positions[oB]) - positions[oP];
      let oy = 0.5 * (positions[oA + 1] + positions[oB + 1]) - positions[oP + 1];
      let oz = 0.5 * (positions[oA + 2] + positions[oB + 2]) - positions[oP + 2];
      const ol = Math.hypot(ox, oy, oz) || 1;
      ox /= ol; oy /= ol; oz /= ol;
      emitRoundedRimEdge(
        acc,
        positions[oA], positions[oA + 1], positions[oA + 2], normals[oA], normals[oA + 1], normals[oA + 2], nodeR[idA], nodeG[idA], nodeB[idA],
        positions[oB], positions[oB + 1], positions[oB + 2], normals[oB], normals[oB + 1], normals[oB + 2], nodeR[idB], nodeG[idB], nodeB[idB],
        ox, oy, oz,
        rimOuterOff,
        innerOff,
        rimBevelBulge,
        idA
      );
    }

    if (isRoundMode && firstPartial > 0 && firstPartial < limitR) {
      const seamPrev = graph.roundRanges[firstPartial - 1];
      const seamCur = graph.roundRanges[firstPartial];
      if (seamCur.count < seamPrev.count && firstPartial >= 2) {
        const prevPrev = graph.roundRanges[firstPartial - 2];
        for (let k = seamCur.count - 1; k < seamPrev.count; k++) {
          const idA = seamPrev.start + k;
          const idB = seamPrev.start + ((k + 1) % seamPrev.count);
          const oA = idA * 3, oB = idB * 3;
          const pIdx = prevPrev.start + Math.min(prevPrev.count - 1, Math.floor((k / seamPrev.count) * prevPrev.count));
          const oP = pIdx * 3;
          let ox = 0.5 * (positions[oA] + positions[oB]) - positions[oP];
          let oy = 0.5 * (positions[oA + 1] + positions[oB + 1]) - positions[oP + 1];
          let oz = 0.5 * (positions[oA + 2] + positions[oB + 2]) - positions[oP + 2];
          const ol = Math.hypot(ox, oy, oz) || 1;
          ox /= ol; oy /= ol; oz /= ol;
          emitRoundedRimEdge(
            acc,
            positions[oA], positions[oA + 1], positions[oA + 2], normals[oA], normals[oA + 1], normals[oA + 2], nodeR[idA], nodeG[idA], nodeB[idA],
            positions[oB], positions[oB + 1], positions[oB + 2], normals[oB], normals[oB + 1], normals[oB + 2], nodeR[idB], nodeG[idB], nodeB[idB],
            ox, oy, oz,
            rimOuterOff,
            innerOff,
            rimBevelBulge,
            idA
          );
        }
      }
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.Float32BufferAttribute(acc.pos, 3));
  geom.setAttribute("normal", new THREE.Float32BufferAttribute(acc.norm, 3));
  geom.setAttribute("uv", new THREE.Float32BufferAttribute(acc.uv, 2));
  geom.setAttribute("color", new THREE.Float32BufferAttribute(acc.col, 3));
  geom.computeBoundingSphere();

  const mesh = new THREE.Mesh(geom, createSolidKnitMaterial(yarnStyle));
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  mesh.userData.triToNodeId = Int32Array.from(acc.triNode);
  mesh.userData.slabRadius = slabRadius;
  mesh.userData.doubleSidedSolid = doubleSided;
  if (opts.partId) mesh.userData.partId = opts.partId;
  if (opts.stitchPartId) mesh.userData.stitchPartId = opts.stitchPartId;
  return mesh;
}
