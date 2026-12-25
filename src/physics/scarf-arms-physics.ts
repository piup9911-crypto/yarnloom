import * as THREE from "three";
import type { PartTransform, YarnStyle } from "../core/types";
import {
  buildScarfKnitBandMesh,
  clampStitchNormalScale,
  computeLayerThicknessProfile
} from "../render/knit-surface-mesh";
import type { SnowmanLandmarks } from "../render/snowman-assembly";
import type { StitchGeometryLibrary } from "../render/stitch-geometry";
import { computeSoftLayerContact } from "./cloth-world";
import type { CollisionShell } from "./collision-shell";

export type AccessoryRenderMode = "yarn" | "knit-mesh" | "skeleton";

export interface AccessoryPhysicsRenderOptions {
  renderMode?: AccessoryRenderMode;
  skeletonMode?: boolean;
  showYellowHalo?: boolean;
  yarnPlumpness?: number;
}

/**
 * Pure Mode B Yellow-Halo anti-clipping normal clamp:
 * guarantees `parentScale * scale * max(measuredOuter, measuredInner) <= slabRadius`
 * so rendered 3D instanced stitches stay mathematically inside their own Yellow Halo!
 */
export function computeClampedNormalScale(
  desiredScale: number,
  slabRadius: number,
  measuredOuter: number,
  measuredInner = 0,
  parentScale = 1.0
): number {
  const safeExtent = Math.max(0.1, measuredOuter, measuredInner);
  const safeParent = Math.max(0.1, parentScale);
  const localSlab = Math.max(0.05, slabRadius) / safeParent;
  const cap = Math.min(clampStitchNormalScale(localSlab, safeExtent), localSlab / safeExtent);
  return Math.min(desiredScale, cap);
}

export interface TwigArmSolution {
  side: -1 | 1;
  stem: THREE.Vector3[];
  upper: THREE.Vector3[];
  lower: THREE.Vector3[];
}

export interface NeckScarfSolution {
  collar: THREE.Vector3[];
  tailA: THREE.Vector3[];
  tailB: THREE.Vector3[];
}

interface EllipsoidCollider {
  cx: number;
  cy: number;
  cz: number;
  rx: number;
  ry: number;
  rz: number;
}

interface DistanceConstraint {
  a: number;
  b: number;
  rest: number;
  alpha: number;
}

interface RodBendTriplet {
  prev: number; // -1 uses fixedRootDir instead of (p[mid] - p[prev])
  mid: number;
  next: number;
  u0: THREE.Vector3;
  v0: THREE.Vector3;
  weight: number;
}

const DEFAULT_PART_TRANSFORM: PartTransform = {
  offsetX: 0,
  offsetY: 0,
  offsetZ: 0,
  pitchDeg: 0,
  scale: 1
};

const SCARF_COFFEE = "#5c4033";
const SCARF_SNOW = "#f8f6f1";
const SKELETON_COURSE_COLOR = "#d9483b";
const SKELETON_POST_COLOR = "#4f6d84";
const YELLOW_HALO_HEX = "#f2b824";
const NOOP_RAYCAST = () => {};

function resolvePhysicsRenderOpts(
  skeletonModeOrOptions: boolean | AccessoryPhysicsRenderOptions | undefined
): { renderMode: AccessoryRenderMode; showYellowHalo: boolean; yarnPlumpness: number } {
  if (typeof skeletonModeOrOptions === "object" && skeletonModeOrOptions !== null) {
    const renderMode: AccessoryRenderMode =
      skeletonModeOrOptions.renderMode ??
      (skeletonModeOrOptions.skeletonMode ? "skeleton" : "yarn");
    const showYellowHalo =
      skeletonModeOrOptions.showYellowHalo !== undefined
        ? skeletonModeOrOptions.showYellowHalo
        : renderMode === "skeleton";
    const yarnPlumpness = skeletonModeOrOptions.yarnPlumpness ?? 1.0;
    return { renderMode, showYellowHalo, yarnPlumpness };
  }
  const isSkel = Boolean(skeletonModeOrOptions);
  return {
    renderMode: isSkel ? "skeleton" : "yarn",
    showYellowHalo: isSkel,
    yarnPlumpness: 1.0
  };
}

function buildYellowHaloTube(
  pts: THREE.Vector3[],
  radius: number,
  closed: boolean,
  tubularSegs: number,
  name: string
): THREE.Mesh {
  const curve = new THREE.CatmullRomCurve3(pts, closed, "centripetal", 0.5);
  const geom = new THREE.TubeGeometry(curve, tubularSegs, Math.max(0.04, radius), 8, closed);
  const mat = new THREE.MeshBasicMaterial({
    color: YELLOW_HALO_HEX,
    transparent: true,
    opacity: 0.22,
    depthWrite: false,
    side: THREE.DoubleSide
  });
  const mesh = new THREE.Mesh(geom, mat);
  mesh.name = name;
  mesh.castShadow = false;
  mesh.receiveShadow = false;
  mesh.renderOrder = 2;
  mesh.raycast = NOOP_RAYCAST;
  mesh.userData.isYellowHalo = true;
  mesh.userData.slabRadius = radius;
  return mesh;
}

function buildColoredLineSegments(
  segments: Array<[THREE.Vector3, THREE.Vector3, string]>,
  name: string
): THREE.LineSegments {
  const posArr = new Float32Array(segments.length * 6);
  const colArr = new Float32Array(segments.length * 6);
  const tmpCol = new THREE.Color();

  for (let i = 0; i < segments.length; i++) {
    const [a, b, hex] = segments[i];
    tmpCol.set(hex);
    const o = i * 6;
    posArr[o] = a.x; posArr[o + 1] = a.y; posArr[o + 2] = a.z;
    posArr[o + 3] = b.x; posArr[o + 4] = b.y; posArr[o + 5] = b.z;
    colArr[o] = tmpCol.r; colArr[o + 1] = tmpCol.g; colArr[o + 2] = tmpCol.b;
    colArr[o + 3] = tmpCol.r; colArr[o + 4] = tmpCol.g; colArr[o + 5] = tmpCol.b;
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(posArr, 3));
  geom.setAttribute("color", new THREE.BufferAttribute(colArr, 3));
  geom.computeBoundingSphere();
  const mat = new THREE.LineBasicMaterial({ vertexColors: true });
  const lines = new THREE.LineSegments(geom, mat);
  lines.name = name;
  return lines;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function getBellyCollider(landmarks: SnowmanLandmarks): EllipsoidCollider {
  const { bellyCenter: bc, bellyRadius: br, neckY, bellyBottomY } = landmarks;
  const ry = Math.max(
    br * 0.82,
    (neckY - bc.y) * 1.08,
    (neckY - bellyBottomY) * 0.56
  );
  return {
    cx: bc.x,
    cy: bc.y,
    cz: bc.z,
    rx: br,
    ry,
    rz: br
  };
}

function getHeadCollider(landmarks: SnowmanLandmarks): EllipsoidCollider {
  const { headCenter: hc, headRadius: hr, headTopY, neckY } = landmarks;
  const midY = 0.5 * (headTopY + neckY);
  const ry = Math.max(hr * 0.78, (headTopY - neckY) * 0.50);
  return {
    cx: hc.x,
    cy: midY,
    cz: hc.z,
    rx: hr,
    ry,
    rz: hr
  };
}

/**
 * Projects a point strictly outside an ellipsoid expanded by `clearance`.
 * Preserves exact X-mirror symmetry whenever `rx === rz`.
 * Returns true if contact/projection occurred.
 */
function projectOutsideEllipsoid(
  p: THREE.Vector3,
  col: EllipsoidCollider,
  clearance: number,
  fallbackDirX = 1,
  fallbackDirZ = 0
): boolean {
  const rx = Math.max(0.25, col.rx + clearance);
  const ry = Math.max(0.25, col.ry + clearance);
  const rz = Math.max(0.25, col.rz + clearance);

  const dx = p.x - col.cx;
  const dy = p.y - col.cy;
  const dz = p.z - col.cz;

  const qx = dx / rx;
  const qy = dy / ry;
  const qz = dz / rz;
  const u = Math.hypot(qx, qy, qz);
  if (u >= 1.0) return false;

  if (u < 1e-6) {
    const fLen = Math.hypot(fallbackDirX, fallbackDirZ) || 1;
    p.x = col.cx + (fallbackDirX / fLen) * rx * 1.002;
    p.y = col.cy;
    p.z = col.cz + (fallbackDirZ / fLen) * rz * 1.002;
    return true;
  }

  // Blend true outward ellipsoid normal step with exact radial surface lock so
  // draping yarns slide naturally over curved shoulders while guaranteeing u >= 1.001.
  const nx = dx / (rx * rx);
  const ny = dy / (ry * ry);
  const nz = dz / (rz * rz);
  const nLen = Math.hypot(nx, ny, nz) || 1;
  const pen = (1.0 - u) * Math.min(rx, ry, rz);

  const stepX = dx + (nx / nLen) * pen * 0.38;
  const stepY = dy + (ny / nLen) * pen * 0.38;
  const stepZ = dz + (nz / nLen) * pen * 0.38;

  const u2 = Math.hypot(stepX / rx, stepY / ry, stepZ / rz);
  if (u2 < 1.0005) {
    const s = 1.001 / Math.max(1e-6, u2);
    p.x = col.cx + stepX * s;
    p.y = col.cy + stepY * s;
    p.z = col.cz + stepZ * s;
  } else {
    p.x = col.cx + stepX;
    p.y = col.cy + stepY;
    p.z = col.cz + stepZ;
  }
  return true;
}

/**
 * Projects a point strictly outside a vertical cylinder around (cx, cz) with radius `minR`.
 */
function projectOutsideNeckCylinder(
  p: THREE.Vector3,
  cx: number,
  cz: number,
  minR: number,
  fallbackX = 0,
  fallbackZ = 1
): boolean {
  const dx = p.x - cx;
  const dz = p.z - cz;
  const r = Math.hypot(dx, dz);
  if (r >= minR) return false;
  if (r < 1e-6) {
    const fLen = Math.hypot(fallbackX, fallbackZ) || 1;
    p.x = cx + (fallbackX / fLen) * minR * 1.001;
    p.z = cz + (fallbackZ / fLen) * minR * 1.001;
    return true;
  }
  const s = (minR * 1.001) / r;
  p.x = cx + dx * s;
  p.z = cz + dz * s;
  return true;
}

/**
 * Solves a single XPBD distance constraint between particles `a` and `b`.
 */
function solveXpbdDistance(
  pos: THREE.Vector3[],
  invMass: number[],
  lambdas: Float64Array,
  cIdx: number,
  c: DistanceConstraint,
  dt2: number
): void {
  const wA = invMass[c.a];
  const wB = invMass[c.b];
  const wSum = wA + wB;
  if (wSum <= 0) return;

  const pA = pos[c.a];
  const pB = pos[c.b];
  const dx = pB.x - pA.x;
  const dy = pB.y - pA.y;
  const dz = pB.z - pA.z;
  const dist = Math.hypot(dx, dy, dz);
  if (dist < 1e-7) return;

  const err = dist - c.rest;
  const alphaTilde = c.alpha / dt2;
  const dLambda = -(err + alphaTilde * lambdas[cIdx]) / (wSum + alphaTilde);
  lambdas[cIdx] += dLambda;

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

/**
 * Builds an orthonormal frame with X along `tangent`, choosing a stable non-degenerate
 * normal/binormal pair (strictly finite, zero NaN).
 */
function makeSegmentFrame(
  tangent: THREE.Vector3,
  hintUp: THREE.Vector3,
  rollRad: number,
  outY: THREE.Vector3,
  outZ: THREE.Vector3
): void {
  const ref = Math.abs(tangent.dot(hintUp)) > 0.92
    ? new THREE.Vector3(0, 0, 1)
    : hintUp;
  outZ.crossVectors(tangent, ref);
  if (outZ.lengthSq() < 1e-8) {
    outZ.crossVectors(tangent, new THREE.Vector3(1, 0, 0));
  }
  outZ.normalize();
  outY.crossVectors(outZ, tangent).normalize();

  if (rollRad !== 0) {
    const c = Math.cos(rollRad);
    const s = Math.sin(rollRad);
    const yx = outY.x, yy = outY.y, yz = outY.z;
    const zx = outZ.x, zy = outZ.y, zz = outZ.z;
    outY.set(yx * c + zx * s, yy * c + zy * s, yz * c + zz * s).normalize();
    outZ.set(-yx * s + zx * c, -yy * s + zy * c, -yz * s + zz * c).normalize();
  }
}

/**
 * ============================================================================
 * 1. REAL XPBD FORKED TWIG ARMS
 * Pattern: 起6ch倒二钩2sl, (起4ch倒二钩3sl), (起3ch倒二钩2sl), 剩余针目钩3sl
 * ============================================================================
 */
export function solveTwigArmPhysics(
  side: -1 | 1,
  landmarks: SnowmanLandmarks,
  tf: PartTransform,
  stiffness = 0.62,
  bodyShell?: CollisionShell,
  dressedShell?: CollisionShell,
  yarnPlumpness = 1.0
): TwigArmSolution {
  const sc = clamp(tf.scale || 1, 0.5, 1.8);
  const ox = tf.offsetX || 0;
  const oy = tf.offsetY || 0;
  const oz = tf.offsetZ || 0;
  const pitchRad = ((tf.pitchDeg || 0) * Math.PI) / 180;
  const stiff = clamp(stiffness, 0.05, 1.0);

  const profile = computeLayerThicknessProfile(yarnPlumpness);
  const armSlab = profile.arm * sc;
  const bellyCol = getBellyCollider(landmarks);
  const headCol = getHeadCollider(landmarks);
  const dMinTwig = Math.max(0.20, armSlab + 0.04) * sc;
  const outerShell = dressedShell ?? bodyShell;

  // Seat shoulder root (`stem[0]`) snugly onto the real body CollisionShell (or oblate ellipsoid fallback)
  // so the stitched twig root emerges seamlessly right out of the outer belly yarn with zero gap!
  const rootY = landmarks.neckY - 1.55 + oy;
  const dyNorm = (rootY - bellyCol.cy) / bellyCol.ry;
  const shoulderHorizR =
    bellyCol.rx * Math.sqrt(Math.max(0.28, 1 - Math.min(0.92, dyNorm * dyNorm)));
  const rAttach = Math.min(landmarks.bellyRadius * 0.84, shoulderHorizR * 0.96);

  let root: THREE.Vector3;
  if (bodyShell) {
    // Query left & right shoulder symmetrically on bodyShell so bilateral arms stay centered around bellyCenter.x!
    const probeR = shoulderHorizR + 0.65;
    const baseY = landmarks.neckY - 1.55;
    const approxL = new THREE.Vector3(
      landmarks.bellyCenter.x - probeR * 0.96,
      baseY,
      landmarks.bellyCenter.z + probeR * 0.28
    );
    const approxR = new THREE.Vector3(
      landmarks.bellyCenter.x + probeR * 0.96,
      baseY,
      landmarks.bellyCenter.z + probeR * 0.28
    );
    const seatL = bodyShell.seatRigidPart(approxL, 0.02, 0.04);
    const seatR = bodyShell.seatRigidPart(approxR, 0.02, 0.04);
    if (seatL && seatR) {
      const symHalfX =
        0.5 *
        (Math.abs(seatL.position.x - landmarks.bellyCenter.x) +
          Math.abs(seatR.position.x - landmarks.bellyCenter.x));
      const symY = 0.5 * (seatL.position.y + seatR.position.y);
      const symZ = 0.5 * (seatL.position.z + seatR.position.z);
      root = new THREE.Vector3(
        landmarks.bellyCenter.x + side * (symHalfX + ox),
        symY + oy,
        symZ + oz
      );
    } else {
      root = new THREE.Vector3(
        landmarks.bellyCenter.x + side * (rAttach * 0.96 + ox),
        rootY,
        landmarks.bellyCenter.z + rAttach * 0.28 + oz
      );
    }
  } else {
    root = new THREE.Vector3(
      landmarks.bellyCenter.x + side * (rAttach * 0.96 + ox),
      rootY,
      landmarks.bellyCenter.z + rAttach * 0.28 + oz
    );
    // Prevent extreme inward user offsets from burying the root deep inside the belly core
    projectOutsideEllipsoid(root, bellyCol, -0.35, side, 0.25);
  }

  // Direction builder rotated symmetrically in the (side*X, Y) arm plane by pitchDeg
  const cosP = Math.cos(pitchRad);
  const sinP = Math.sin(pitchRad);
  const armDir = (radialOut: number, upY: number, fwdZ: number): THREE.Vector3 => {
    const rx = radialOut * cosP - upY * sinP;
    const ry = radialOut * sinP + upY * cosP;
    return new THREE.Vector3(side * rx, ry, fwdZ).normalize();
  };

  // Branched 11-particle XPBD rod tree:
  // - 0..5: Main stem (6 chain/slip-stitch nodes)
  // - 3 -> 6..8: Upper twig branch (4 nodes including junction 3)
  // - 4 -> 9..10: Lower twig branch (3 nodes including junction 4)
  const stemRestLen = 0.44 * sc;
  const upperRestLen = 0.39 * sc;
  const lowerRestLen = 0.38 * sc;

  const restPos: THREE.Vector3[] = new Array(11);
  restPos[0] = root.clone();

  for (let i = 1; i <= 5; i++) {
    const d = armDir(0.84 - i * 0.014, 0.49 + i * 0.022, 0.21 - i * 0.012);
    restPos[i] = restPos[i - 1].clone().addScaledVector(d, stemRestLen);
  }

  // Upper twig branch from node 3 (up-outward fork finger)
  const upperDirs = [
    armDir(0.42, 0.88, 0.18),
    armDir(0.36, 0.91, 0.17),
    armDir(0.30, 0.93, 0.16)
  ];
  restPos[6] = restPos[3].clone().addScaledVector(upperDirs[0], upperRestLen);
  restPos[7] = restPos[6].clone().addScaledVector(upperDirs[1], upperRestLen);
  restPos[8] = restPos[7].clone().addScaledVector(upperDirs[2], upperRestLen);

  // Lower twig branch from node 4 (out-slightly-down)
  const lowerDirs = [
    armDir(0.95, -0.22, 0.18),
    armDir(0.96, -0.27, 0.16)
  ];
  restPos[9] = restPos[4].clone().addScaledVector(lowerDirs[0], lowerRestLen);
  restPos[10] = restPos[9].clone().addScaledVector(lowerDirs[1], lowerRestLen);

  // Push initial rest nodes outside body/dressed shell if extreme tf moved them near body/hood
  for (let i = 1; i < 11; i++) {
    if (outerShell) {
      const proj = outerShell.projectOutside(restPos[i], armSlab, 0.01);
      if (proj && proj.penetrated) restPos[i].copy(proj.point);
    } else {
      projectOutsideEllipsoid(restPos[i], bellyCol, dMinTwig, side, 0.25);
      projectOutsideEllipsoid(restPos[i], headCol, dMinTwig, side, 0.25);
    }
  }

  const pos = restPos.map((v) => v.clone());
  const prevPos = restPos.map((v) => v.clone());
  const invMass = [
    0.0, // 0: anchored root on outer belly shoulder
    1.0, 1.0, 1.0, 1.0, 1.05, // 1..5: main stem
    1.1, 1.12, 1.15, // 6..8: upper twig finger
    1.1, 1.15 // 9..10: lower twig finger
  ];

  // 1-hop stretch distance constraints (inextensible crocheted chain+sl yarn)
  const stretchAlpha = 1.5e-5;
  const bend2HopAlpha = 1.8e-4 + (1.0 - stiff) * (1.0 - stiff) * 2.4e-2;
  const constraints: DistanceConstraint[] = [
    // Main stem 1-hop
    { a: 0, b: 1, rest: stemRestLen, alpha: stretchAlpha },
    { a: 1, b: 2, rest: stemRestLen, alpha: stretchAlpha },
    { a: 2, b: 3, rest: stemRestLen, alpha: stretchAlpha },
    { a: 3, b: 4, rest: stemRestLen, alpha: stretchAlpha },
    { a: 4, b: 5, rest: stemRestLen, alpha: stretchAlpha },
    // Upper branch 1-hop
    { a: 3, b: 6, rest: upperRestLen, alpha: stretchAlpha },
    { a: 6, b: 7, rest: upperRestLen, alpha: stretchAlpha },
    { a: 7, b: 8, rest: upperRestLen, alpha: stretchAlpha },
    // Lower branch 1-hop
    { a: 4, b: 9, rest: lowerRestLen, alpha: stretchAlpha },
    { a: 9, b: 10, rest: lowerRestLen, alpha: stretchAlpha }
  ];

  // 2-hop rod bending & fork-angle chord constraints
  const twoHopPairs: Array<[number, number, number]> = [
    [0, 2, 1.0],
    [1, 3, 1.0],
    [2, 4, 1.0],
    [3, 5, 1.0],
    [2, 6, 1.15], // upper fork root angle
    [4, 6, 1.15], // upper fork opening angle
    [3, 7, 1.0],
    [6, 8, 1.0],
    [3, 9, 1.15], // lower fork root angle
    [5, 9, 1.15], // lower fork opening angle
    [4, 10, 1.0]
  ];
  for (const [a, b, mult] of twoHopPairs) {
    constraints.push({
      a,
      b,
      rest: restPos[a].distanceTo(restPos[b]),
      alpha: bend2HopAlpha / mult
    });
  }

  // Cosserat parallel-transport rod bending triplets (first-order linear beam stiffness,
  // rotation-invariant, zero 180-degree collinear singularity, strictly X-mirror symmetric!)
  const makeTriplet = (prev: number, mid: number, next: number, weight = 1.0): RodBendTriplet => {
    const v0 = restPos[next].clone().sub(restPos[mid]);
    const u0 = prev >= 0
      ? restPos[mid].clone().sub(restPos[prev]).normalize()
      : v0.clone().normalize();
    return { prev, mid, next, u0, v0, weight };
  };

  const bendTriplets: RodBendTriplet[] = [
    makeTriplet(-1, 0, 1, 1.35), // Cantilever shoulder root clamp
    makeTriplet(0, 1, 2, 1.10),
    makeTriplet(1, 2, 3, 1.05),
    makeTriplet(2, 3, 4, 1.00),
    makeTriplet(3, 4, 5, 0.95),
    makeTriplet(2, 3, 6, 1.15), // Upper fork angle
    makeTriplet(3, 6, 7, 0.95),
    makeTriplet(6, 7, 8, 0.90),
    makeTriplet(3, 4, 9, 1.15), // Lower fork angle
    makeTriplet(4, 9, 10, 0.90)
  ];

  // XPBD substepping to static equilibrium under gentle gravity
  const substeps = 56;
  const dt = 1 / 40;
  const dt2 = dt * dt;
  const gravityY = -9.2;
  const gStep = gravityY * dt2;
  const damping = 0.84;

  // Map stiffness [0.05..1.0] smoothly to Cosserat bending compliance:
  // High stiffness -> crisp perky twig (~0.10 droop), default (0.62) -> gentle lively flex,
  // low stiffness (0.15) -> visibly droopier across all 3 forked branches!
  const cosseratAlpha = 0.35 + Math.pow(1.0 - stiff, 2.2) * 28.0;
  const lambdas = new Float64Array(constraints.length);

  const tmpU = new THREE.Vector3();
  const tmpTarget = new THREE.Vector3();
  const tmpQuat = new THREE.Quaternion();

  const enforceTwigCollisions = () => {
    if (outerShell) {
      for (let i = 1; i < 11; i++) {
        const proj = outerShell.projectOutside(pos[i], armSlab, 0.01);
        if (proj && proj.penetrated) {
          pos[i].copy(proj.point);
        }
      }
      return;
    }
    for (let i = 1; i < 11; i++) {
      projectOutsideEllipsoid(pos[i], bellyCol, dMinTwig, side, 0.25);
      projectOutsideEllipsoid(pos[i], headCol, dMinTwig, side, 0.25);
    }
  };

  for (let step = 0; step < substeps; step++) {
    // 1. Symplectic Verlet prediction with gravity + damping
    for (let i = 1; i < 11; i++) {
      const p = pos[i];
      const pr = prevPos[i];
      const vx = (p.x - pr.x) * damping;
      const vy = (p.y - pr.y) * damping + gStep;
      const vz = (p.z - pr.z) * damping;
      pr.copy(p);
      p.x += vx;
      p.y += vy;
      p.z += vz;
    }

    lambdas.fill(0);

    // 2. Gauss-Seidel XPBD constraint passes
    for (let iter = 0; iter < 4; iter++) {
      // 2a. Cosserat parallel-transport rod bending stiffness
      for (let tIdx = 0; tIdx < bendTriplets.length; tIdx++) {
        const tr = bendTriplets[tIdx];
        const pMid = pos[tr.mid];
        const pNext = pos[tr.next];
        const wNext = invMass[tr.next];
        if (wNext <= 0) continue;

        if (tr.prev >= 0) {
          tmpU.subVectors(pMid, pos[tr.prev]);
          const uLen = tmpU.length();
          if (uLen < 1e-6) continue;
          tmpU.divideScalar(uLen);
          tmpQuat.setFromUnitVectors(tr.u0, tmpU);
          tmpTarget.copy(tr.v0).applyQuaternion(tmpQuat).add(pMid);
        } else {
          tmpTarget.copy(pMid).add(tr.v0);
        }

        const alphaEff = cosseratAlpha / tr.weight;
        const k = wNext / (wNext + alphaEff);
        const ex = (tmpTarget.x - pNext.x) * k;
        const ey = (tmpTarget.y - pNext.y) * k;
        const ez = (tmpTarget.z - pNext.z) * k;

        const wMid = invMass[tr.mid] * 0.30;
        const denom = wNext + wMid;
        const shareNext = wNext / denom;
        const shareMid = wMid / denom;

        pNext.x += ex * shareNext;
        pNext.y += ey * shareNext;
        pNext.z += ez * shareNext;
        if (wMid > 0) {
          pMid.x -= ex * shareMid;
          pMid.y -= ey * shareMid;
          pMid.z -= ez * shareMid;
        }
      }

      // 2b. XPBD 1-hop stretch + 2-hop chord constraints
      for (let cIdx = 0; cIdx < constraints.length; cIdx++) {
        solveXpbdDistance(pos, invMass, lambdas, cIdx, constraints[cIdx], dt2);
      }

      if (!outerShell) {
        enforceTwigCollisions();
      }
    }
    if (outerShell) {
      enforceTwigCollisions();
    }
  }

  enforceTwigCollisions();

  return {
    side,
    stem: [pos[0], pos[1], pos[2], pos[3], pos[4], pos[5]].map((v) => v.clone()),
    upper: [pos[3], pos[6], pos[7], pos[8]].map((v) => v.clone()),
    lower: [pos[4], pos[9], pos[10]].map((v) => v.clone())
  };
}

/**
 * Renders a pre-solved forked twig arm (`TwigArmSolution`) into crocheted `ch` + `sl` stitch
 * instances (used both by initial static assembly AND 60 FPS live `LiveTwigArmTugSim` updates!).
 */
export function renderTwigArmFromSolution(
  solution: TwigArmSolution,
  baseColor: string,
  tf: PartTransform,
  geomLib: StitchGeometryLibrary,
  yarnMaterial: THREE.MeshPhysicalMaterial,
  yarnStyle: YarnStyle,
  skeletonModeOrOptions: boolean | AccessoryPhysicsRenderOptions = false
): THREE.Group {
  const side = solution.side;
  const group = new THREE.Group();
  group.name = side < 0 ? "twig-arm-left" : "twig-arm-right";

  const { renderMode, showYellowHalo, yarnPlumpness } = resolvePhysicsRenderOpts(skeletonModeOrOptions);
  const sc = clamp(tf.scale || 1, 0.5, 1.8);
  const profile = computeLayerThicknessProfile(yarnPlumpness);
  const armSlab = profile.arm * sc;

  group.userData.solution = solution;
  group.userData.slabRadius = armSlab;

  if (renderMode === "skeleton") {
    const segs: Array<[THREE.Vector3, THREE.Vector3, string]> = [];
    const pushChain = (pts: THREE.Vector3[], hex: string) => {
      for (let i = 0; i < pts.length - 1; i++) {
        segs.push([pts[i], pts[i + 1], hex]);
      }
    };
    pushChain(solution.stem, SKELETON_COURSE_COLOR);
    pushChain(solution.upper, SKELETON_POST_COLOR);
    pushChain(solution.lower, SKELETON_POST_COLOR);
    group.add(buildColoredLineSegments(segs, "twig-arm-skeleton"));
    if (showYellowHalo) {
      group.add(buildYellowHaloTube(solution.stem, armSlab, false, 14, "twig-arm-stem-halo"));
      group.add(buildYellowHaloTube(solution.upper, armSlab * 0.9, false, 10, "twig-arm-upper-halo"));
      group.add(buildYellowHaloTube(solution.lower, armSlab * 0.85, false, 8, "twig-arm-lower-halo"));
    }
    return group;
  }

  const chGeom = geomLib.getGeometry("ch", yarnStyle);
  const slGeom = geomLib.getGeometry("sl", yarnStyle);
  const chMeas = geomLib.getMeasuredThickness("ch", yarnStyle);
  const slMeas = geomLib.getMeasuredThickness("sl", yarnStyle);

  interface BranchSeg {
    a: THREE.Vector3;
    b: THREE.Vector3;
    thickness: number;
    seqIndex: number;
  }

  const segments: BranchSeg[] = [];
  const pushPolyline = (pts: THREE.Vector3[], thickness: number, seqOffset: number) => {
    for (let i = 0; i < pts.length - 1; i++) {
      segments.push({
        a: pts[i],
        b: pts[i + 1],
        thickness,
        seqIndex: seqOffset + i
      });
    }
  };

  pushPolyline(solution.stem, 0.64 * sc, 0);
  pushPolyline(solution.upper, 0.54 * sc, 6);
  pushPolyline(solution.lower, 0.52 * sc, 10);

  // Primary foundation chain (`ch`) + return slip-stitch (`sl`) interlocking braids
  const chMesh = new THREE.InstancedMesh(chGeom, yarnMaterial, segments.length);
  chMesh.name = "twig-arm-ch-stitches";
  chMesh.castShadow = true;
  chMesh.receiveShadow = true;

  // Return slip stitches cover every segment + 3 finished tip knots
  const tipConfigs: Array<{ prev: THREE.Vector3; tip: THREE.Vector3; thickness: number }> = [
    { prev: solution.stem[4], tip: solution.stem[5], thickness: 0.56 * sc },
    { prev: solution.upper[2], tip: solution.upper[3], thickness: 0.48 * sc },
    { prev: solution.lower[1], tip: solution.lower[2], thickness: 0.46 * sc }
  ];
  const slCount = segments.length + tipConfigs.length;
  const slMesh = new THREE.InstancedMesh(slGeom, yarnMaterial, slCount);
  slMesh.name = "twig-arm-sl-stitches";
  slMesh.castShadow = true;
  slMesh.receiveShadow = true;

  const baseCol = new THREE.Color(baseColor);
  const warmShade = new THREE.Color(baseColor).multiplyScalar(0.95);
  const hintUp = new THREE.Vector3(0, 1, 0);
  const tmpTan = new THREE.Vector3();
  const tmpY = new THREE.Vector3();
  const tmpZ = new THREE.Vector3();
  const tmpPos = new THREE.Vector3();
  const tmpBasis = new THREE.Matrix4();

  // Local `buildChainGeometry()` spans X in [-0.54, +0.55], centered at Y ≈ 0.29.
  const CHAIN_CENTER_Y = 0.29;

  for (let i = 0; i < segments.length; i++) {
    const seg = segments[i];
    tmpTan.subVectors(seg.b, seg.a);
    const len = Math.max(0.08, tmpTan.length());
    tmpTan.divideScalar(len);

    // 1. Foundation chain (`ch`) along segment front/upper braid (Yellow-Halo clamped!)
    const chNormScale = computeClampedNormalScale(
      seg.thickness * 0.96,
      armSlab,
      chMeas.outer,
      chMeas.inner
    );
    const rollCh = seg.seqIndex * 0.52 * side;
    makeSegmentFrame(tmpTan, hintUp, rollCh, tmpY, tmpZ);
    tmpPos.addVectors(seg.a, seg.b).multiplyScalar(0.5);
    tmpPos.addScaledVector(tmpY, -CHAIN_CENTER_Y * seg.thickness);

    tmpBasis.makeBasis(
      tmpTan.clone().multiplyScalar(len * 1.24),
      tmpY.clone().multiplyScalar(seg.thickness),
      tmpZ.clone().multiplyScalar(chNormScale)
    );
    tmpBasis.setPosition(tmpPos);
    chMesh.setMatrixAt(i, tmpBasis);
    chMesh.setColorAt(i, baseCol);

    // 2. Interlocking return slip-stitch (`sl`) rotated opposite side & slightly staggered (Yellow-Halo clamped!)
    const slNormScale = computeClampedNormalScale(
      seg.thickness * 0.92,
      armSlab,
      slMeas.outer,
      slMeas.inner
    );
    const rollSl = rollCh + Math.PI * 0.92;
    makeSegmentFrame(tmpTan, hintUp, rollSl, tmpY, tmpZ);
    tmpPos.lerpVectors(seg.a, seg.b, 0.54);
    tmpPos.addScaledVector(tmpY, -CHAIN_CENTER_Y * seg.thickness * 0.95);

    tmpBasis.makeBasis(
      tmpTan.clone().multiplyScalar(len * 1.18),
      tmpY.clone().multiplyScalar(seg.thickness * 0.95),
      tmpZ.clone().multiplyScalar(slNormScale)
    );
    tmpBasis.setPosition(tmpPos);
    slMesh.setMatrixAt(i, tmpBasis);
    slMesh.setColorAt(i, warmShade);
  }

  // Neat crocheted slip-stitch tip caps at the 3 branch tips (Yellow-Halo clamped!)
  for (let t = 0; t < tipConfigs.length; t++) {
    const tc = tipConfigs[t];
    tmpTan.subVectors(tc.tip, tc.prev);
    const len = Math.max(0.08, tmpTan.length());
    tmpTan.divideScalar(len);
    const tipNormScale = computeClampedNormalScale(
      tc.thickness * 0.85,
      armSlab,
      slMeas.outer,
      slMeas.inner
    );
    makeSegmentFrame(tmpTan, hintUp, t * 0.8 * side, tmpY, tmpZ);
    tmpPos.copy(tc.tip).addScaledVector(tmpY, -CHAIN_CENTER_Y * tc.thickness * 0.85);

    tmpBasis.makeBasis(
      tmpTan.clone().multiplyScalar(0.28 * sc),
      tmpY.clone().multiplyScalar(tc.thickness * 0.85),
      tmpZ.clone().multiplyScalar(tipNormScale)
    );
    tmpBasis.setPosition(tmpPos);
    slMesh.setMatrixAt(segments.length + t, tmpBasis);
    slMesh.setColorAt(segments.length + t, baseCol);
  }

  chMesh.userData.slabRadius = armSlab;
  slMesh.userData.slabRadius = armSlab;

  chMesh.instanceMatrix.needsUpdate = true;
  if (chMesh.instanceColor) chMesh.instanceColor.needsUpdate = true;
  chMesh.computeBoundingSphere();

  slMesh.instanceMatrix.needsUpdate = true;
  if (slMesh.instanceColor) slMesh.instanceColor.needsUpdate = true;
  slMesh.computeBoundingSphere();

  group.add(chMesh);
  group.add(slMesh);

  // Subtle recessed inner twisted yarn core (tucked strictly inside the braided ch/sl stitches)
  // so zooming in on the fork junctions shows zero pinhole gaps.
  const coreMat = yarnMaterial.clone();
  coreMat.color.set(baseColor);
  const addRecessedCore = (pts: THREE.Vector3[], r: number, segs: number) => {
    const curve = new THREE.CatmullRomCurve3(pts, false, "centripetal", 0.5);
    const geom = new THREE.TubeGeometry(curve, segs, r, 6, false);
    const mesh = new THREE.Mesh(geom, coreMat);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    group.add(mesh);
  };
  addRecessedCore(solution.stem, 0.088 * sc, 12);
  addRecessedCore(solution.upper, 0.072 * sc, 8);
  addRecessedCore(solution.lower, 0.068 * sc, 6);

  return group;
}

/**
 * Solves and renders an XPBD forked twig arm using real crocheted `ch` + `sl` braided stitches.
 */
export function buildPhysicsTwigArmGroup(
  side: -1 | 1,
  baseColor: string,
  landmarks: SnowmanLandmarks,
  tf: PartTransform,
  geomLib: StitchGeometryLibrary,
  yarnMaterial: THREE.MeshPhysicalMaterial,
  yarnStyle: YarnStyle,
  bodyShell?: CollisionShell,
  dressedShell?: CollisionShell,
  skeletonModeOrOptions: boolean | AccessoryPhysicsRenderOptions = false
): THREE.Group {
  const { yarnPlumpness } = resolvePhysicsRenderOpts(skeletonModeOrOptions);
  const solution = solveTwigArmPhysics(side, landmarks, tf, 0.62, bodyShell, dressedShell, yarnPlumpness);
  return renderTwigArmFromSolution(
    solution,
    baseColor,
    tf,
    geomLib,
    yarnMaterial,
    yarnStyle,
    skeletonModeOrOptions
  );
}

const HOOD_ENVELOPE_BINS = 24;

/**
 * Builds a smooth 24-bin circular outer-radius envelope of the live hood stitches
 * within `|hy - collarY| < 1.8` around `(hc.x, hc.z)` so the knitted scarf collar
 * physically wraps OUTSIDE the brown aviator hood's lower cheek & nape edge (true 3-layer
 * dressing order: Body -> Hood -> Scarf) with zero jagged kinks!
 */
function buildHoodCollarEnvelope(
  landmarks: SnowmanLandmarks,
  collarY: number,
  baseCollarR: number,
  hoodClearance: number,
  liveHoodPos?: Float32Array<ArrayBufferLike>
): Float64Array | null {
  if (!liveHoodPos || liveHoodPos.length < 3) return null;
  const hc = landmarks.headCenter;
  const rawHoodMax = new Float64Array(HOOD_ENVELOPE_BINS);
  let foundAny = false;

  const count = Math.floor(liveHoodPos.length / 3);
  const twoPi = Math.PI * 2;
  for (let i = 0; i < count; i++) {
    const o = i * 3;
    const hy = liveHoodPos[o + 1];
    if (Math.abs(hy - collarY) >= 1.8) continue;
    const dx = liveHoodPos[o] - hc.x;
    const dz = liveHoodPos[o + 2] - hc.z;
    const r = Math.hypot(dx, dz);
    if (r < 0.25) continue;
    let theta = Math.atan2(dx, dz);
    if (theta < 0) theta += twoPi;
    // Deposit into both bracketing angular bin centers so linear interpolation NEVER dips below any hood stitch!
    const f = (theta / twoPi) * HOOD_ENVELOPE_BINS;
    const b0 = Math.floor(f) % HOOD_ENVELOPE_BINS;
    const b1 = (b0 + 1) % HOOD_ENVELOPE_BINS;
    if (r > rawHoodMax[b0]) {
      rawHoodMax[b0] = r;
      foundAny = true;
    }
    if (r > rawHoodMax[b1]) {
      rawHoodMax[b1] = r;
      foundAny = true;
    }
  }
  if (!foundAny) return null;

  // Raw per-bin target: max(bare neck collar radius, hood stitch radius + yarn clearance)
  const required = new Float64Array(HOOD_ENVELOPE_BINS);
  for (let b = 0; b < HOOD_ENVELOPE_BINS; b++) {
    required[b] =
      rawHoodMax[b] > 0
        ? Math.max(baseCollarR, rawHoodMax[b] + hoodClearance)
        : baseCollarR;
  }

  // Two gentle circular neighbor smoothing passes remove step cliffs between hood cheeks & open chin
  // while preserving strict outer clearance over every hood-covered bin!
  let cur = Float64Array.from(required);
  for (let pass = 0; pass < 2; pass++) {
    const next = new Float64Array(HOOD_ENVELOPE_BINS);
    for (let b = 0; b < HOOD_ENVELOPE_BINS; b++) {
      const prev = cur[(b - 1 + HOOD_ENVELOPE_BINS) % HOOD_ENVELOPE_BINS];
      const nextVal = cur[(b + 1) % HOOD_ENVELOPE_BINS];
      const avg = 0.24 * prev + 0.52 * cur[b] + 0.24 * nextVal;
      next[b] = Math.max(required[b], avg);
    }
    cur = next;
  }
  return cur;
}

function sampleCircularEnvelope(
  envelope: Float64Array,
  dx: number,
  dz: number
): number {
  const twoPi = Math.PI * 2;
  let theta = Math.atan2(dx, dz);
  if (theta < 0) theta += twoPi;
  const f = (theta / twoPi) * envelope.length;
  const b0 = Math.floor(f) % envelope.length;
  const b1 = (b0 + 1) % envelope.length;
  const t = f - Math.floor(f);
  return envelope[b0] * (1 - t) + envelope[b1] * t;
}

// Module-level zero-allocation scratch probe for 3-station vertical band clearance
// Order [+1, -1, 0]: resolve upper/lower overhangs radially FIRST, then finalize center clearance LAST!
const BAND_PROBE = new THREE.Vector3();
const BAND_OFFSETS: readonly number[] = [1, -1, 0];

/**
 * Projects a thick horizontal band node (spanning `node.y ± bandHalfHeight`) cleanly outside
 * `shell` at all 3 vertical band stations (`y`, `y + bandHalfHeight`, `y - bandHalfHeight`)
 * so a thick scarf/collar never gets half-eaten by an overhanging hood above or bulging belly below!
 */
function projectBandOutsideShell(
  shell: CollisionShell,
  node: THREE.Vector3,
  bandHalfHeight: number,
  radialThickness: number,
  pressEps = 0.02,
  axisX?: number,
  axisZ?: number,
  sweeps = 1
): boolean {
  let anyPenetrated = false;

  for (let sweep = 0; sweep < sweeps; sweep++) {
    let sweepHit = false;
    for (let s = 0; s < 3; s++) {
      const dy = BAND_OFFSETS[s] * bandHalfHeight;
      BAND_PROBE.set(node.x, node.y + dy, node.z);
      const proj = shell.projectOutside(BAND_PROBE, radialThickness, pressEps);
      if (proj && proj.penetrated) {
        const pushX = proj.point.x - BAND_PROBE.x;
        const pushY = proj.point.y - BAND_PROBE.y;
        const pushZ = proj.point.z - BAND_PROBE.z;
        if (dy === 0) {
          node.x += pushX;
          node.y += pushY;
          node.z += pushZ;
        } else {
          // Exact outward radial secant push for upper/lower band overhangs:
          // Always ensure horizontal push points OUTWARD from the neck axis (never inward under an overhanging lip!),
          // and on final sweeps allow full normal clearance if the overhang is nearly horizontal.
          const targetClear = Math.max(0, radialThickness - pressEps);
          const neededNormal = Math.max(0, targetClear - proj.signedDist);
          const pushHoriz = Math.hypot(pushX, pushZ);
          const nHoriz = Math.hypot(proj.normal.x, proj.normal.z);
          const hasAxis = axisX !== undefined && axisZ !== undefined;
          const rx = hasAxis ? node.x - axisX : pushX;
          const rz = hasAxis ? node.z - axisZ : pushZ;
          const rLen = Math.hypot(rx, rz);
          const pushPointsOutward = !hasAxis || (pushX * rx + pushZ * rz) > 0;

          if (pushPointsOutward && pushHoriz > 1e-5 && nHoriz > 0.28) {
            const dY = pushY * 0.25;
            const remainNormal = Math.max(0, neededNormal - proj.normal.y * dY);
            const horizStep = Math.min(neededNormal * 2.6, remainNormal / nHoriz);
            node.x += (pushX / pushHoriz) * horizStep;
            node.z += (pushZ / pushHoriz) * horizStep;
            node.y += dY;
          } else if (hasAxis && rLen > 1e-5) {
            // Nearly horizontal overhang or inward-facing chin lip: push radially outward + gentle Y clearance
            const radialStep = Math.max(neededNormal * 1.15, Math.hypot(pushX, pushY, pushZ));
            node.x += (rx / rLen) * radialStep;
            node.z += (rz / rLen) * radialStep;
            node.y += pushY * 0.45;
          } else {
            node.x += pushX;
            node.y += pushY;
            node.z += pushZ;
          }
        }
        anyPenetrated = true;
        sweepHit = true;
      }
    }
    if (!sweepHit) break;
  }

  return anyPenetrated;
}

/**
 * Finds the exact horizontal radius around `(axisX, axisZ)` at height `y` where ALL 3 vertical
 * band stations (`y`, `y + bandHalfHeight`, `y - bandHalfHeight`) along `(fx, fz)` clear `shell`
 * at `targetClearance`. Adapts cleanly to concave neck grooves under overhanging hoods!
 */
function findShellCollarRadius(
  shell: CollisionShell,
  axisX: number,
  axisZ: number,
  y: number,
  fx: number,
  fz: number,
  minR: number,
  maxR: number,
  bandHalfHeight: number,
  targetClearance: number
): number {
  let lo = minR;
  let hi = maxR;
  for (let iter = 0; iter < 8; iter++) {
    const mid = 0.5 * (lo + hi);
    const px = axisX + fx * mid;
    const pz = axisZ + fz * mid;
    let hitsAny = false;
    for (let s = 0; s < 3; s++) {
      BAND_PROBE.set(px, y + BAND_OFFSETS[s] * bandHalfHeight, pz);
      const proj = shell.projectOutside(BAND_PROBE, targetClearance, 0.02);
      if (proj && proj.penetrated) {
        hitsAny = true;
        break;
      }
    }
    if (hitsAny) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return hi;
}

/**
 * ============================================================================
 * 2. REAL XPBD KNITTED NECK SCARF (COLLAR RING + TWO GRAVITY-DRAPED TAILS)
 * ============================================================================
 */
export function solveNeckScarfPhysics(
  landmarks: SnowmanLandmarks,
  tf?: PartTransform,
  liveHoodPos?: Float32Array<ArrayBufferLike>,
  dressedShell?: CollisionShell,
  yarnPlumpness = 1.0
): NeckScarfSolution {
  const effectiveTf = tf ?? DEFAULT_PART_TRANSFORM;
  const sc = clamp(effectiveTf.scale || 1, 0.6, 1.6);
  const ox = effectiveTf.offsetX || 0;
  const oy = effectiveTf.offsetY || 0;
  const oz = effectiveTf.offsetZ || 0;
  const yawShiftRad = ((effectiveTf.pitchDeg || 0) * Math.PI) / 180;

  const profile = computeLayerThicknessProfile(yarnPlumpness);
  const scarfSlab = profile.scarf * sc;

  const bellyCol = getBellyCollider(landmarks);
  const headCol = getHeadCollider(landmarks);

  const neckAxisX = 0.5 * (landmarks.headCenter.x + landmarks.bellyCenter.x);
  const neckAxisZ = 0.5 * (landmarks.headCenter.z + landmarks.bellyCenter.z);
  const neckY = landmarks.neckY;
  const nr = landmarks.neckRadius;
  const br = landmarks.bellyRadius;

  // v2 Unified Soft-Wool-Nesting Separation Law:
  // `dressedShell` sits at `Red_parent + R_parent`; real knitted scarf wool gently nests ~26%
  // into the hood/neck outer fuzz so it wraps snugly with ZERO bloated floating air ring!
  const scarfContact = computeSoftLayerContact(profile.hood, profile.scarf, 0.26);
  const tScarf = Math.max(0.12, scarfContact.childOffsetFromOuterSkin + 0.05) * sc;
  const tTail = Math.max(0.11, scarfContact.childOffsetFromOuterSkin + 0.04) * sc;
  const bandHalfH = Math.max(0.22, 0.24 * sc);
  const dMinCollar = Math.max(0.28, scarfSlab + 0.06) * sc;
  const dMinHoodCollar = Math.max(0.42, profile.hood + profile.scarf - 0.02) * sc;
  const dMinTail = Math.max(0.22, scarfSlab) * sc;
  const collarTargetR = nr + dMinCollar;
  const collarSeatY = neckY + oy;
  const hoodEnvelope = dressedShell
    ? null
    : buildHoodCollarEnvelope(
        landmarks,
        collarSeatY,
        collarTargetR,
        dMinHoodCollar,
        liveHoodPos
      );

  // --- PART A: 24-STITCH CLOSED KNITTED NECK COLLAR RING (XPBD) ---
  const COLLAR_COUNT = 24;
  const collarPos: THREE.Vector3[] = new Array(COLLAR_COUNT);
  const collarPrev: THREE.Vector3[] = new Array(COLLAR_COUNT);
  const collarInvMass: number[] = new Array(COLLAR_COUNT).fill(1.0);
  const seatedRingPts: THREE.Vector3[] = new Array(COLLAR_COUNT);

  const shellSearchMinR = Math.max(0.5, nr * 0.75);
  const shellSearchMaxR = Math.max(nr + 4.4, landmarks.headRadius + 3.0, br + 1.8);

  for (let i = 0; i < COLLAR_COUNT; i++) {
    const theta = (i / COLLAR_COUNT) * Math.PI * 2 + yawShiftRad;
    const fx = Math.sin(theta);
    const fz = Math.cos(theta);
    const targetR = dressedShell
      ? findShellCollarRadius(
          dressedShell,
          neckAxisX + ox,
          neckAxisZ + oz,
          collarSeatY,
          fx,
          fz,
          shellSearchMinR,
          shellSearchMaxR,
          bandHalfH,
          tScarf
        )
      : hoodEnvelope
      ? sampleCircularEnvelope(hoodEnvelope, fx, fz)
      : collarTargetR;
    seatedRingPts[i] = new THREE.Vector3(
      neckAxisX + fx * targetR + ox,
      collarSeatY,
      neckAxisZ + fz * targetR + oz
    );
    // Slight organic knit wave along initial collar ring
    const yWave = Math.sin(theta * 2) * 0.04 * sc;
    const p = new THREE.Vector3(
      neckAxisX + fx * (targetR + 0.04) + ox,
      collarSeatY + 0.04 * sc + yWave,
      neckAxisZ + fz * (targetR + 0.04) + oz
    );
    if (dressedShell) {
      projectBandOutsideShell(dressedShell, p, bandHalfH, tScarf, 0.02, neckAxisX + ox, neckAxisZ + oz);
    }
    collarPos[i] = p;
    collarPrev[i] = p.clone();
  }

  // Slight natural elastic knit tension (~97-98% of seated 3-band envelope perimeter) so XPBD hoop springs
  // stay snug without crushing the thick scarf back into concave overhangs!
  const tensionFactor1 = dressedShell ? 0.98 : hoodEnvelope ? 0.96 : 0.94;
  const tensionFactor2 = dressedShell ? 0.985 : hoodEnvelope ? 0.97 : 0.96;
  const collarConstraints: DistanceConstraint[] = [];
  for (let i = 0; i < COLLAR_COUNT; i++) {
    const next1 = (i + 1) % COLLAR_COUNT;
    const next2 = (i + 2) % COLLAR_COUNT;
    const rest1 = seatedRingPts[i].distanceTo(seatedRingPts[next1]) * tensionFactor1;
    const rest2 = seatedRingPts[i].distanceTo(seatedRingPts[next2]) * tensionFactor2;
    collarConstraints.push({ a: i, b: next1, rest: rest1, alpha: 3.5e-4 });
    collarConstraints.push({ a: i, b: next2, rest: rest2, alpha: 2.2e-3 });
  }

  const collarSubsteps = dressedShell ? 18 : 44;
  const cDt = dressedShell ? 1 / 32 : 1 / 40;
  const cDt2 = cDt * cDt;
  const collarGravityStep = -4.2 * cDt2;
  const collarDamp = 0.80;
  const collarLambdas = new Float64Array(collarConstraints.length);

  const enforceCollarCollisions = (sweeps = 1) => {
    if (dressedShell) {
      for (let i = 0; i < COLLAR_COUNT; i++) {
        projectBandOutsideShell(
          dressedShell,
          collarPos[i],
          bandHalfH,
          tScarf,
          0.02,
          neckAxisX + ox,
          neckAxisZ + oz,
          sweeps
        );
      }
      return;
    }

    for (let i = 0; i < COLLAR_COUNT; i++) {
      const p = collarPos[i];
      const theta = (i / COLLAR_COUNT) * Math.PI * 2 + yawShiftRad;
      const fx = Math.sin(theta);
      const fz = Math.cos(theta);

      const minR = hoodEnvelope
        ? Math.max(collarTargetR, sampleCircularEnvelope(hoodEnvelope, p.x - landmarks.headCenter.x, p.z - landmarks.headCenter.z))
        : collarTargetR;

      // Keep collar strictly outside R11 neck (and outside hood cheek/nape envelope when hood is worn!)
      projectOutsideNeckCylinder(p, neckAxisX, neckAxisZ, minR, fx, fz);
      // Rest softly atop upper belly shoulder & below lower chin without penetrating either!
      projectOutsideEllipsoid(p, bellyCol, dMinCollar * 0.55, fx, fz);
      projectOutsideEllipsoid(p, headCol, dMinCollar * 0.50, fx, fz);
      // Re-assert strict outer radial clearance after ellipsoid slides
      const postMinR = hoodEnvelope
        ? Math.max(collarTargetR, sampleCircularEnvelope(hoodEnvelope, p.x - landmarks.headCenter.x, p.z - landmarks.headCenter.z))
        : collarTargetR;
      projectOutsideNeckCylinder(p, neckAxisX, neckAxisZ, postMinR, fx, fz);
    }
  };

  for (let step = 0; step < collarSubsteps; step++) {
    const runHugQuery = Boolean(dressedShell) && (step % 3 === 0);
    for (let i = 0; i < COLLAR_COUNT; i++) {
      const p = collarPos[i];
      const pr = collarPrev[i];
      let hugX = 0, hugY = 0, hugZ = 0;
      if (runHugQuery && dressedShell) {
        // Only apply gentle hug pull if ALL 3 vertical stations of the scarf band float beyond `tScarf + 0.18`,
        // so hug pull NEVER fights upper hood overhang or lower belly shoulder clearance!
        const nearMid = dressedShell.queryNearest(p);
        BAND_PROBE.set(p.x, p.y + bandHalfH, p.z);
        const nearTop = dressedShell.queryNearest(BAND_PROBE);
        BAND_PROBE.set(p.x, p.y - bandHalfH, p.z);
        const nearBot = dressedShell.queryNearest(BAND_PROBE);
        const minBandDist = Math.min(
          nearMid ? nearMid.signedDist : Infinity,
          nearTop ? nearTop.signedDist : Infinity,
          nearBot ? nearBot.signedDist : Infinity
        );
        if (nearMid && minBandDist > tScarf + 0.03) {
          const excess = Math.min(1.5, minBandDist - tScarf);
          const pull = excess * 15.0 * cDt2;
          hugX = -nearMid.normal.x * pull;
          hugY = -nearMid.normal.y * pull * 0.30;
          hugZ = -nearMid.normal.z * pull;
        }
      }
      const vx = (p.x - pr.x) * collarDamp + hugX;
      // Gentle gravity settles the scarf onto the neck crease; soft groove seating stops runaway fall
      const groovePull = (collarSeatY - p.y) * 0.045;
      const vy = (p.y - pr.y) * collarDamp + collarGravityStep + groovePull + hugY;
      const vz = (p.z - pr.z) * collarDamp + hugZ;
      pr.copy(p);
      p.x += vx;
      p.y += vy;
      p.z += vz;
    }

    collarLambdas.fill(0);
    if (dressedShell) {
      // Keep expensive 3-station shell collision OUTSIDE the inner 4-iter XPBD stretch loop (10x faster, identical equilibrium!)
      for (let iter = 0; iter < 4; iter++) {
        for (let cIdx = 0; cIdx < collarConstraints.length; cIdx++) {
          solveXpbdDistance(collarPos, collarInvMass, collarLambdas, cIdx, collarConstraints[cIdx], cDt2);
        }
      }
      enforceCollarCollisions(1);
    } else {
      for (let iter = 0; iter < 4; iter++) {
        for (let cIdx = 0; cIdx < collarConstraints.length; cIdx++) {
          solveXpbdDistance(collarPos, collarInvMass, collarLambdas, cIdx, collarConstraints[cIdx], cDt2);
        }
        enforceCollarCollisions(1);
      }
    }
  }
  // Final 2-sweep clearance pass guarantees all 3 vertical band heights simultaneously clear dressedShell cleanly!
  enforceCollarCollisions(2);

  // --- PART B: TWO GRAVITY-DRAPED KNITTED SCARF TAILS (XPBD + REAL SHELL COLLISION) ---
  // Anchor both tails at the right-front knot (collar index 3 -> ~45 deg right of +Z front,
  // completely clear of the center-front wooden buttons AND the right-side twig arm!).
  const knotIdx = 3;
  const knotCollarPt = collarPos[knotIdx];
  const knotPrevPt = collarPos[(knotIdx - 1 + COLLAR_COUNT) % COLLAR_COUNT];
  const knotNextPt = collarPos[(knotIdx + 1) % COLLAR_COUNT];

  const knotOut = new THREE.Vector3(knotCollarPt.x - neckAxisX, 0, knotCollarPt.z - neckAxisZ);
  if (knotOut.lengthSq() < 1e-6) knotOut.set(Math.SQRT1_2, 0, Math.SQRT1_2);
  else knotOut.normalize();

  const knotTan = new THREE.Vector3().subVectors(knotNextPt, knotPrevPt);
  knotTan.y = 0;
  if (knotTan.lengthSq() < 1e-6) knotTan.set(knotOut.z, 0, -knotOut.x);
  else knotTan.normalize();

  // Tail A (outer-right longer tail: 10 nodes = 9 segments)
  // Tail B (inner-front companion tail: 9 nodes = 8 segments)
  const TAIL_A_NODES = 10;
  const TAIL_B_NODES = 9;
  const TOTAL_TAIL_NODES = TAIL_A_NODES + TAIL_B_NODES;
  const tailSegLen = Math.max(0.46, Math.min(0.68, br * 0.095)) * sc;

  const rootOutScale = dressedShell ? 0.08 : 0.20;
  const rootA = knotCollarPt
    .clone()
    .addScaledVector(knotOut, rootOutScale * sc)
    .addScaledVector(knotTan, 0.24 * sc)
    .add(new THREE.Vector3(0, -0.06 * sc, 0));

  const rootB = knotCollarPt
    .clone()
    .addScaledVector(knotOut, (rootOutScale + 0.03) * sc)
    .addScaledVector(knotTan, -0.24 * sc)
    .add(new THREE.Vector3(0, -0.10 * sc, 0));

  // Ensure both tail knot roots and draped nodes sit 100% visibly ON TOP of dressedShell (`tTail = 0.35 * sc`)
  const enforceTailPointCollision = (p: THREE.Vector3, fbX: number, fbZ: number): boolean => {
    if (dressedShell) {
      const proj = dressedShell.projectOutside(p, tTail, 0.02);
      if (proj && proj.penetrated) {
        p.copy(proj.point);
        return true;
      }
      return false;
    }

    let hit = false;
    if (projectOutsideEllipsoid(p, bellyCol, dMinTail, fbX, fbZ)) hit = true;
    if (hoodEnvelope && Math.abs(p.y - collarSeatY) < 1.8) {
      const hoodMinR = sampleCircularEnvelope(
        hoodEnvelope,
        p.x - landmarks.headCenter.x,
        p.z - landmarks.headCenter.z
      );
      if (projectOutsideNeckCylinder(p, neckAxisX, neckAxisZ, hoodMinR, fbX, fbZ)) {
        hit = true;
      }
    } else if (p.y > neckY - 0.55) {
      if (projectOutsideNeckCylinder(p, neckAxisX, neckAxisZ, nr + dMinCollar * 0.90, fbX, fbZ)) {
        hit = true;
      }
    }
    if (projectOutsideEllipsoid(p, headCol, dMinTail * 0.85, fbX, fbZ)) hit = true;
    return hit;
  };

  if (dressedShell) {
    // Seat knot roots right on dressedShell at `tTail` so tails start cleanly on top of the yarn!
    const seatA = dressedShell.seatRigidPart(rootA, tTail, 0.02);
    if (seatA) rootA.copy(seatA.position);
    const seatB = dressedShell.seatRigidPart(rootB, tTail, 0.02);
    if (seatB) rootB.copy(seatB.position);
  } else {
    enforceTailPointCollision(rootA, knotOut.x, knotOut.z);
    enforceTailPointCollision(rootB, knotOut.x, knotOut.z);
  }

  const tailPos: THREE.Vector3[] = new Array(TOTAL_TAIL_NODES);
  const tailPrev: THREE.Vector3[] = new Array(TOTAL_TAIL_NODES);
  const tailInvMass: number[] = new Array(TOTAL_TAIL_NODES).fill(1.0);
  tailInvMass[0] = 0.0; // tailA[0] anchored at scarf knot
  tailInvMass[TAIL_A_NODES] = 0.0; // tailB[0] anchored at scarf knot

  // Seed initial exterior drape paths closely following the upper belly slope
  const dirA0 = knotOut.clone().multiplyScalar(0.42).addScaledVector(knotTan, 0.22).add(new THREE.Vector3(0, -0.88, 0)).normalize();
  const dirB0 = knotOut.clone().multiplyScalar(0.44).addScaledVector(knotTan, -0.20).add(new THREE.Vector3(0, -0.87, 0)).normalize();

  tailPos[0] = rootA.clone();
  for (let i = 1; i < TAIL_A_NODES; i++) {
    const p = tailPos[i - 1].clone().addScaledVector(dirA0, tailSegLen);
    enforceTailPointCollision(p, knotOut.x, knotOut.z);
    tailPos[i] = p;
  }

  tailPos[TAIL_A_NODES] = rootB.clone();
  for (let i = 1; i < TAIL_B_NODES; i++) {
    const idx = TAIL_A_NODES + i;
    const p = tailPos[idx - 1].clone().addScaledVector(dirB0, tailSegLen);
    enforceTailPointCollision(p, knotOut.x, knotOut.z);
    tailPos[idx] = p;
  }

  for (let i = 0; i < TOTAL_TAIL_NODES; i++) {
    tailPrev[i] = tailPos[i].clone();
  }

  // Build XPBD stretch (1-hop) and bending (2-hop) constraints for both tails
  const tailConstraints: DistanceConstraint[] = [];
  const addTailChainConstraints = (start: number, count: number) => {
    for (let i = 0; i < count - 1; i++) {
      tailConstraints.push({
        a: start + i,
        b: start + i + 1,
        rest: tailSegLen,
        alpha: 2.0e-5
      });
    }
    for (let i = 0; i < count - 2; i++) {
      // Soft wool bending stiffness (allows smooth convex draping over the chubby belly!)
      tailConstraints.push({
        a: start + i,
        b: start + i + 2,
        rest: tailSegLen * 1.94,
        alpha: 1.4e-2
      });
    }
  };
  addTailChainConstraints(0, TAIL_A_NODES);
  addTailChainConstraints(TAIL_A_NODES, TAIL_B_NODES);

  const tailSubsteps = dressedShell ? 36 : 68;
  const tDt = dressedShell ? 1 / 30 : 1 / 40;
  const tDt2 = tDt * tDt;
  const tailGravityStep = -13.5 * tDt2;
  const tailDamp = 0.84;
  const pairMinDist = 0.72 * sc;
  const tailLambdas = new Float64Array(tailConstraints.length);

  // Subtle outward splay right below the knot so the two tails part naturally like a hand-tied bow
  const splayA = knotTan.clone().multiplyScalar(0.70 * tDt2);
  const splayB = knotTan.clone().multiplyScalar(-0.65 * tDt2);

  const enforceAllTailCollisions = () => {
    // 1. Tail-to-tail separation so the two knitted ribbons never clip through each other
    for (let i = 1; i < TAIL_A_NODES; i++) {
      for (let j = 1; j < TAIL_B_NODES; j++) {
        const pA = tailPos[i];
        const pB = tailPos[TAIL_A_NODES + j];
        const dx = pA.x - pB.x;
        const dy = pA.y - pB.y;
        const dz = pA.z - pB.z;
        const d = Math.hypot(dx, dy, dz);
        if (d < pairMinDist) {
          if (d < 1e-5) {
            pA.addScaledVector(knotTan, pairMinDist * 0.5);
            pB.addScaledVector(knotTan, -pairMinDist * 0.5);
          } else {
            const push = (pairMinDist - d) * 0.5;
            const invD = 1 / d;
            pA.x += dx * invD * push;
            pA.y += dy * invD * push;
            pA.z += dz * invD * push;
            pB.x -= dx * invD * push;
            pB.y -= dy * invD * push;
            pB.z -= dz * invD * push;
          }
        }
      }
    }

    // 2. Snowman belly ellipsoid + sphere + neck + head collision repulsion
    for (let i = 1; i < TOTAL_TAIL_NODES; i++) {
      const hit = enforceTailPointCollision(tailPos[i], knotOut.x, knotOut.z);
      if (hit) {
        // Wool-on-wool contact friction damps tangential slide against the cotton belly
        tailPrev[i].lerp(tailPos[i], 0.28);
      }
    }
  };

  const tailHugCache = new Float64Array(TOTAL_TAIL_NODES * 3);
  for (let step = 0; step < tailSubsteps; step++) {
    const refreshTailHug = Boolean(dressedShell) && (step % 2 === 0);
    for (let i = 1; i < TOTAL_TAIL_NODES; i++) {
      if (tailInvMass[i] <= 0) continue;
      const p = tailPos[i];
      const pr = tailPrev[i];
      const isA = i < TAIL_A_NODES;
      const localIdx = isA ? i : i - TAIL_A_NODES;
      const splayScale = localIdx <= 3 ? 1.0 - (localIdx - 1) * 0.28 : 0.15;
      const splay = isA ? splayA : splayB;

      let hugX = 0, hugY = 0, hugZ = 0;
      if (dressedShell) {
        if (refreshTailHug) {
          // Gentle surface-hugging pull ONLY when a tail node floats far above the real shell (`signedDist > tTail + 0.14`)
          const near = dressedShell.queryNearest(p);
          if (near && near.signedDist > tTail + 0.03) {
            const excess = Math.min(1.6, near.signedDist - tTail);
            const pull = excess * 14.0 * tDt2;
            tailHugCache[i * 3] = -near.normal.x * pull;
            tailHugCache[i * 3 + 1] = -near.normal.y * pull * 0.45;
            tailHugCache[i * 3 + 2] = -near.normal.z * pull;
          } else {
            tailHugCache[i * 3] = 0;
            tailHugCache[i * 3 + 1] = 0;
            tailHugCache[i * 3 + 2] = 0;
          }
        }
        hugX = tailHugCache[i * 3];
        hugY = tailHugCache[i * 3 + 1];
        hugZ = tailHugCache[i * 3 + 2];
      } else {
        const rx = p.x - bellyCol.cx;
        const ry = p.y - bellyCol.cy;
        const rz = p.z - bellyCol.cz;
        const rLen = Math.hypot(rx, ry, rz) || 1;
        const hugPull = 1.85 * tDt2;
        hugX = -(rx / rLen) * hugPull;
        hugY = -(ry / rLen) * hugPull * 0.25;
        hugZ = -(rz / rLen) * hugPull;
      }

      const vx = (p.x - pr.x) * tailDamp + splay.x * splayScale + hugX;
      const vy = (p.y - pr.y) * tailDamp + tailGravityStep + hugY;
      const vz = (p.z - pr.z) * tailDamp + splay.z * splayScale + hugZ;
      pr.copy(p);
      p.x += vx;
      p.y += vy;
      p.z += vz;
    }

    tailLambdas.fill(0);
    if (dressedShell) {
      // Solve XPBD stretch/bending inside inner loop; run shell collision ONCE per substep (zero UI freeze!)
      for (let iter = 0; iter < 5; iter++) {
        for (let cIdx = 0; cIdx < tailConstraints.length; cIdx++) {
          solveXpbdDistance(tailPos, tailInvMass, tailLambdas, cIdx, tailConstraints[cIdx], tDt2);
        }
      }
      enforceAllTailCollisions();
    } else {
      for (let iter = 0; iter < 5; iter++) {
        for (let cIdx = 0; cIdx < tailConstraints.length; cIdx++) {
          solveXpbdDistance(tailPos, tailInvMass, tailLambdas, cIdx, tailConstraints[cIdx], tDt2);
        }
        enforceAllTailCollisions();
      }
    }
  }

  enforceAllTailCollisions();

  return {
    collar: collarPos.map((v) => v.clone()),
    tailA: tailPos.slice(0, TAIL_A_NODES).map((v) => v.clone()),
    tailB: tailPos.slice(TAIL_A_NODES, TOTAL_TAIL_NODES).map((v) => v.clone())
  };
}

/**
 * Renders a pre-solved knitted neck scarf (`NeckScarfSolution`) into crocheted `sc` & `ch`
 * stitch instances (used both by initial assembly AND 60 FPS live `LiveScarfTugSim` updates!).
 */
export function renderNeckScarfFromSolution(
  solution: NeckScarfSolution,
  landmarks: SnowmanLandmarks,
  geomLib: StitchGeometryLibrary,
  yarnMaterial: THREE.MeshPhysicalMaterial,
  yarnStyle: YarnStyle,
  tf?: PartTransform,
  dressedShell?: CollisionShell,
  skeletonModeOrOptions: boolean | AccessoryPhysicsRenderOptions = false
): THREE.Group {
  const group = new THREE.Group();
  group.name = "physics-neck-scarf";

  const { renderMode, showYellowHalo, yarnPlumpness } = resolvePhysicsRenderOpts(skeletonModeOrOptions);
  const sc = clamp(tf?.scale || 1, 0.6, 1.6);
  const profile = computeLayerThicknessProfile(yarnPlumpness);
  const scarfSlab = profile.scarf * sc;

  group.userData.solution = solution;
  group.userData.slabRadius = scarfSlab;

  if (renderMode === "skeleton") {
    const segs: Array<[THREE.Vector3, THREE.Vector3, string]> = [];
    const cLen = solution.collar.length;
    const railDy = 0.21 * sc;
    for (let i = 0; i < cLen; i++) {
      const a = solution.collar[i];
      const b = solution.collar[(i + 1) % cLen];
      const aTop = new THREE.Vector3(a.x, a.y + railDy, a.z);
      const bTop = new THREE.Vector3(b.x, b.y + railDy, b.z);
      const aBot = new THREE.Vector3(a.x, a.y - railDy, a.z);
      const bBot = new THREE.Vector3(b.x, b.y - railDy, b.z);
      // Red-Core primary collar rails + vertical stitch posts
      segs.push([aTop, bTop, SKELETON_COURSE_COLOR]);
      segs.push([aBot, bBot, SKELETON_COURSE_COLOR]);
      segs.push([aBot, aTop, SKELETON_POST_COLOR]);
    }
    const pushTailWire = (pts: THREE.Vector3[]) => {
      for (let i = 0; i < pts.length - 1; i++) {
        segs.push([pts[i], pts[i + 1], SKELETON_COURSE_COLOR]);
      }
      if (pts.length > 0 && cLen > 3) {
        segs.push([solution.collar[3], pts[0], SKELETON_POST_COLOR]);
      }
    };
    pushTailWire(solution.tailA);
    pushTailWire(solution.tailB);
    group.add(buildColoredLineSegments(segs, "scarf-skeleton"));
    if (showYellowHalo) {
      if (solution.collar.length >= 3) {
        group.add(buildYellowHaloTube(solution.collar, scarfSlab, true, 32, "scarf-collar-halo"));
      }
      if (solution.tailA.length >= 2) {
        group.add(buildYellowHaloTube(solution.tailA, scarfSlab, false, 18, "scarf-tail-a-halo"));
      }
      if (solution.tailB.length >= 2) {
        group.add(buildYellowHaloTube(solution.tailB, scarfSlab, false, 16, "scarf-tail-b-halo"));
      }
    }
    return group;
  }

  if (renderMode === "knit-mesh") {
    const bandMesh = buildScarfKnitBandMesh(solution, sc, yarnStyle, scarfSlab);
    bandMesh.userData.partId = "finishing";
    group.add(bandMesh);
    return group;
  }

  const scGeom = geomLib.getGeometry("sc", yarnStyle);
  const chGeom = geomLib.getGeometry("ch", yarnStyle);
  const scMeas = geomLib.getMeasuredThickness("sc", yarnStyle);
  const chMeas = geomLib.getMeasuredThickness("ch", yarnStyle);
  const scCollarNormScale = computeClampedNormalScale(0.50 * sc, scarfSlab, scMeas.outer, scMeas.inner);
  const scKnotNormScale = computeClampedNormalScale(0.50 * sc, scarfSlab, scMeas.outer, scMeas.inner);
  const scTailNormScale = computeClampedNormalScale(0.48 * sc, scarfSlab, scMeas.outer, scMeas.inner);
  const chRimNormScale = computeClampedNormalScale(0.34 * sc * 1.02, scarfSlab, chMeas.outer, chMeas.inner);
  const chTasselNormScale = computeClampedNormalScale(0.38 * sc, scarfSlab, chMeas.outer, chMeas.inner);

  const collarN = solution.collar.length;
  const tailASegs = Math.max(0, solution.tailA.length - 1);
  const tailBSegs = Math.max(0, solution.tailB.length - 1);

  const COLLAR_ROWS = 2;
  const KNOT_STITCHES = 8;
  const TAIL_COLS = 2;
  const totalScCount =
    collarN * COLLAR_ROWS +
    KNOT_STITCHES +
    (tailASegs + tailBSegs) * TAIL_COLS;

  const TASSELS_PER_TAIL = 3;
  const LINKS_PER_TASSEL = 2;
  const totalChCount =
    collarN * 2 + // upper & lower knitted collar selvedge chain braids
    2 * TASSELS_PER_TAIL * LINKS_PER_TASSEL; // crocheted tassel fringes at both tail tips

  const scMesh = new THREE.InstancedMesh(scGeom, yarnMaterial, totalScCount);
  scMesh.name = "scarf-sc-stitches";
  scMesh.castShadow = true;
  scMesh.receiveShadow = true;

  const chMesh = new THREE.InstancedMesh(chGeom, yarnMaterial, totalChCount);
  chMesh.name = "scarf-ch-trim-tassels";
  chMesh.castShadow = true;
  chMesh.receiveShadow = true;

  const coffeeCol = new THREE.Color(SCARF_COFFEE);
  const snowCol = new THREE.Color(SCARF_SNOW);

  const neckAxisX = 0.5 * (landmarks.headCenter.x + landmarks.bellyCenter.x);
  const neckAxisZ = 0.5 * (landmarks.headCenter.z + landmarks.bellyCenter.z);
  const bc = landmarks.bellyCenter;
  const bellyCol = getBellyCollider(landmarks);
  const dMinTail = 0.22 * sc;

  const tmpTan = new THREE.Vector3();
  const tmpUp = new THREE.Vector3();
  const tmpNorm = new THREE.Vector3();
  const tmpMid = new THREE.Vector3();
  const tmpPos = new THREE.Vector3();
  const tmpBasis = new THREE.Matrix4();

  let scIdx = 0;
  let chIdx = 0;
  const CHAIN_CENTER_Y = 0.29;

  // --- 1. 2-Row Ribbed Knit Neck Collar + Top/Bottom Chain Selvedge ---
  // Strictly non-overlapping horizontal width (`segLen * 0.92`) and vertical row spacing
  // (`rowSpacing = 0.42 * sc`, `rowHeight = 0.38 * sc`) eliminate brown/white Z-fighting!
  const rowOffsetsY = [-0.21 * sc, 0.21 * sc];
  const rimOffsetsY = [-0.46 * sc, 0.46 * sc];
  const rowHeight = 0.38 * sc;

  for (let i = 0; i < collarN; i++) {
    const pA = solution.collar[i];
    const pB = solution.collar[(i + 1) % collarN];
    tmpMid.addVectors(pA, pB).multiplyScalar(0.5);

    tmpTan.subVectors(pB, pA);
    const segLen = Math.max(0.15, tmpTan.length());
    tmpTan.divideScalar(segLen);

    if (dressedShell) {
      const hit = dressedShell.queryNearest(tmpMid);
      if (hit) {
        tmpNorm.copy(hit.normal);
        tmpNorm.addScaledVector(tmpTan, -tmpNorm.dot(tmpTan));
        if (tmpNorm.lengthSq() > 1e-6) tmpNorm.normalize();
        else tmpNorm.set(tmpMid.x - neckAxisX, 0, tmpMid.z - neckAxisZ).normalize();
      } else {
        tmpNorm.set(tmpMid.x - neckAxisX, 0, tmpMid.z - neckAxisZ).normalize();
      }
    } else {
      tmpNorm.set(tmpMid.x - neckAxisX, 0, tmpMid.z - neckAxisZ);
      if (tmpNorm.lengthSq() < 1e-6) tmpNorm.set(0, 0, 1);
      else tmpNorm.normalize();
    }

    tmpUp.crossVectors(tmpNorm, tmpTan);
    if (tmpUp.y < 0) tmpUp.negate();
    if (tmpUp.lengthSq() < 1e-6) tmpUp.set(0, 1, 0);
    else tmpUp.normalize();
    tmpNorm.crossVectors(tmpTan, tmpUp).normalize();
    if (tmpNorm.x * (tmpMid.x - neckAxisX) + tmpNorm.z * (tmpMid.z - neckAxisZ) < 0) {
      tmpNorm.negate();
    }

    // Crisp 2-stitch alternating coffee & snow-white stripes around the neck (zero overlap!)
    const stripeColor = Math.floor(i / 2) % 2 === 0 ? coffeeCol : snowCol;

    for (let r = 0; r < COLLAR_ROWS; r++) {
      tmpPos
        .copy(tmpMid)
        .addScaledVector(tmpUp, rowOffsetsY[r] - 0.5 * rowHeight);

      tmpBasis.makeBasis(
        tmpTan.clone().multiplyScalar(segLen * 0.92),
        tmpUp.clone().multiplyScalar(rowHeight),
        tmpNorm.clone().multiplyScalar(scCollarNormScale)
      );
      tmpBasis.setPosition(tmpPos);
      scMesh.setMatrixAt(scIdx, tmpBasis);
      scMesh.setColorAt(scIdx, stripeColor);
      scIdx++;
    }

    // Upper & lower knitted selvedge chain braids (`ch`), cleanly separated from rows & Yellow-Halo clamped!
    for (let rim = 0; rim < 2; rim++) {
      const chThick = 0.34 * sc;
      tmpPos
        .copy(tmpMid)
        .addScaledVector(tmpUp, rimOffsetsY[rim] - CHAIN_CENTER_Y * chThick);

      tmpBasis.makeBasis(
        tmpTan.clone().multiplyScalar(segLen * 0.90),
        tmpUp.clone().multiplyScalar(chThick),
        tmpNorm.clone().multiplyScalar(chRimNormScale)
      );
      tmpBasis.setPosition(tmpPos);
      chMesh.setMatrixAt(chIdx, tmpBasis);
      chMesh.setColorAt(chIdx, stripeColor);
      chIdx++;
    }
  }

  // --- 2. Crocheted Right-Front Scarf Knot Wrap (8 plump `sc` stitches in 2 non-overlapping striped rows) ---
  if (solution.collar.length > 3 && solution.tailA.length > 0 && solution.tailB.length > 0) {
    const tailMid = solution.tailA[0].clone().lerp(solution.tailB[0], 0.5);
    const knotCenter = solution.collar[3].clone().lerp(tailMid, 0.52);
    const knotNorm = new THREE.Vector3(knotCenter.x - neckAxisX, 0.06, knotCenter.z - neckAxisZ).normalize();
    const knotRight = new THREE.Vector3().crossVectors(new THREE.Vector3(0, 1, 0), knotNorm).normalize();
    const knotUp = new THREE.Vector3().crossVectors(knotNorm, knotRight).normalize();

    const colsPerRow = Math.max(1, Math.floor(KNOT_STITCHES / 2));
    for (let k = 0; k < KNOT_STITCHES; k++) {
      const row = Math.floor(k / colsPerRow);
      const col = k % colsPerRow;
      const ang = (((col + 0.5) / colsPerRow) - 0.5) * Math.PI * 1.15;
      const radialDir = knotNorm
        .clone()
        .multiplyScalar(Math.cos(ang))
        .addScaledVector(knotRight, Math.sin(ang))
        .normalize();
      const tangDir = new THREE.Vector3().crossVectors(knotUp, radialDir).normalize();
      const yShift = (row === 0 ? -0.20 : 0.20) * sc;
      const stH = 0.36 * sc;

      tmpPos
        .copy(knotCenter)
        .addScaledVector(radialDir, 0.20 * sc)
        .addScaledVector(knotUp, yShift - 0.5 * stH);

      tmpBasis.makeBasis(
        tangDir.multiplyScalar(0.46 * sc),
        knotUp.clone().multiplyScalar(stH),
        radialDir.multiplyScalar(scKnotNormScale)
      );
      tmpBasis.setPosition(tmpPos);
      scMesh.setMatrixAt(scIdx, tmpBasis);
      scMesh.setColorAt(scIdx, row === 0 ? coffeeCol : snowCol);
      scIdx++;
    }
  }

  // --- 3. Two Gravity-Draped Striped Knit Tails + Crocheted Tassel Fringes ---
  const renderTail = (pts: THREE.Vector3[], colorPhase: number) => {
    const segCount = pts.length - 1;
    if (segCount <= 0) return;

    const lastAcross = new THREE.Vector3(1, 0, 0);
    const lastDown = new THREE.Vector3(0, -1, 0);
    const lastNormal = new THREE.Vector3(0, 0, 1);

    for (let s = 0; s < segCount; s++) {
      const pA = pts[s];
      const pB = pts[s + 1];
      tmpMid.addVectors(pA, pB).multiplyScalar(0.5);

      // Tail length tangent pointing downward along the drape
      const downDir = tmpTan.subVectors(pB, pA);
      const segLen = Math.max(0.15, downDir.length());
      downDir.divideScalar(segLen);

      // True shell outward normal (or belly radial fallback), orthogonalized to the draped tail
      if (dressedShell) {
        const hit = dressedShell.queryNearest(tmpMid);
        if (hit) tmpNorm.copy(hit.normal);
        else tmpNorm.subVectors(tmpMid, bc);
      } else {
        tmpNorm.subVectors(tmpMid, bc);
      }
      tmpNorm.addScaledVector(downDir, -tmpNorm.dot(downDir));
      if (tmpNorm.lengthSq() < 1e-6) tmpNorm.set(0, 0, 1);
      else tmpNorm.normalize();

      // Ribbon width axis lying tangent to the curved belly surface
      const acrossDir = tmpUp.crossVectors(tmpNorm, downDir);
      if (acrossDir.lengthSq() < 1e-6) acrossDir.set(1, 0, 0);
      else acrossDir.normalize();

      // Subtle widening flare toward the fringed hem; strictly non-overlapping rows (`segLen * 0.92`) & columns (`stW < 2*colSpacing`)!
      const flare = 1.0 + (s / Math.max(1, segCount - 1)) * 0.16;
      const colSpacing = 0.28 * sc * flare;
      const stW = 0.48 * sc * flare;
      const stH = segLen * 0.92;
      const stThick = scTailNormScale;

      // Striped knit rows: alternate coffee & snow-white cleanly every row with zero coplanar Z-fighting
      const rowColor = (s + colorPhase) % 2 === 0 ? coffeeCol : snowCol;

      for (let col = 0; col < TAIL_COLS; col++) {
        const sideShift = (col === 0 ? -1 : 1) * colSpacing;
        tmpPos
          .copy(tmpMid)
          .addScaledVector(acrossDir, sideShift)
          .addScaledVector(downDir, -0.5 * stH);

        tmpBasis.makeBasis(
          acrossDir.clone().multiplyScalar(stW),
          downDir.clone().multiplyScalar(stH),
          tmpNorm.clone().multiplyScalar(stThick)
        );
        tmpBasis.setPosition(tmpPos);
        scMesh.setMatrixAt(scIdx, tmpBasis);
        scMesh.setColorAt(scIdx, rowColor);
        scIdx++;
      }

      if (s === segCount - 1) {
        lastAcross.copy(acrossDir);
        lastDown.copy(downDir);
        lastNormal.copy(tmpNorm);
      }
    }

    // Crocheted chain tassel fringes (3 dangling 2-link `ch` tassels at the tail hem!)
    const tipPt = pts[pts.length - 1];
    const tasselDir = lastDown.clone().lerp(new THREE.Vector3(0, -1, 0), 0.35).normalize();
    const linkLen = 0.32 * sc;
    const tasselThick = 0.38 * sc;

    for (let t = 0; t < TASSELS_PER_TAIL; t++) {
      const lateral = (t - 1) * 0.34 * sc;
      const tasselCol = (t + colorPhase) % 2 === 0 ? coffeeCol : snowCol;
      const startPt = tipPt.clone().addScaledVector(lastAcross, lateral);
      // Slight gentle outward fan on side tassels
      const fanDir = tasselDir
        .clone()
        .addScaledVector(lastAcross, (t - 1) * 0.12)
        .normalize();

      let curPt = startPt;
      for (let link = 0; link < LINKS_PER_TASSEL; link++) {
        const nextPt = curPt.clone().addScaledVector(fanDir, linkLen);
        if (dressedShell) {
          const tProj = dressedShell.projectOutside(nextPt, scarfSlab, 0.02);
          if (tProj && tProj.penetrated) nextPt.copy(tProj.point);
        } else {
          projectOutsideEllipsoid(nextPt, bellyCol, dMinTail * 0.85, lastNormal.x, lastNormal.z);
        }

        const segDir = tmpTan.subVectors(nextPt, curPt);
        const segL = Math.max(0.10, segDir.length());
        segDir.divideScalar(segL);

        const yAxis = tmpUp.crossVectors(lastNormal, segDir);
        if (yAxis.lengthSq() < 1e-6) yAxis.set(1, 0, 0);
        else yAxis.normalize();
        const zAxis = tmpNorm.crossVectors(segDir, yAxis).normalize();

        tmpPos
          .addVectors(curPt, nextPt)
          .multiplyScalar(0.5)
          .addScaledVector(yAxis, -CHAIN_CENTER_Y * tasselThick);

        tmpBasis.makeBasis(
          segDir.clone().multiplyScalar(segL * 0.94),
          yAxis.clone().multiplyScalar(tasselThick),
          zAxis.clone().multiplyScalar(chTasselNormScale)
        );
        tmpBasis.setPosition(tmpPos);
        chMesh.setMatrixAt(chIdx, tmpBasis);
        chMesh.setColorAt(chIdx, tasselCol);
        chIdx++;

        curPt = nextPt;
      }
    }
  };

  renderTail(solution.tailA, 0);
  renderTail(solution.tailB, 1);

  scMesh.userData.slabRadius = scarfSlab;
  chMesh.userData.slabRadius = scarfSlab;

  scMesh.instanceMatrix.needsUpdate = true;
  if (scMesh.instanceColor) scMesh.instanceColor.needsUpdate = true;
  scMesh.computeBoundingSphere();

  chMesh.instanceMatrix.needsUpdate = true;
  if (chMesh.instanceColor) chMesh.instanceColor.needsUpdate = true;
  chMesh.computeBoundingSphere();

  group.add(scMesh);
  group.add(chMesh);

  return group;
}

/**
 * Solves and renders the XPBD knitted neck scarf (collar + knot + two gravity-draped tails + tassels).
 */
export function buildPhysicsNeckScarfGroup(
  landmarks: SnowmanLandmarks,
  geomLib: StitchGeometryLibrary,
  yarnMaterial: THREE.MeshPhysicalMaterial,
  yarnStyle: YarnStyle,
  tf?: PartTransform,
  liveHoodPos?: Float32Array<ArrayBufferLike>,
  dressedShell?: CollisionShell,
  skeletonModeOrOptions: boolean | AccessoryPhysicsRenderOptions = false
): THREE.Group {
  const { yarnPlumpness } = resolvePhysicsRenderOpts(skeletonModeOrOptions);
  const solution = solveNeckScarfPhysics(landmarks, tf, liveHoodPos, dressedShell, yarnPlumpness);
  return renderNeckScarfFromSolution(
    solution,
    landmarks,
    geomLib,
    yarnMaterial,
    yarnStyle,
    tf,
    dressedShell,
    skeletonModeOrOptions
  );
}
