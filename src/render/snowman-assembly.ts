import * as THREE from "three";
import { parsePattern } from "../core/parser";
import { buildTopology } from "../core/topology";
import type { PartTransform, PatternPart, TopologyGraph, YarnStyle } from "../core/types";
import { validateParsedPattern } from "../core/validator";
import {
  buildClothVoxelSDF,
  computePartYarnSlab,
  type VoxelSDF
} from "../physics/cloth-world";
import {
  buildCollisionShell,
  type CollisionShell,
  type ShellLayerInput
} from "../physics/collision-shell";
import {
  type AccessoryPhysicsRenderOptions,
  type AccessoryRenderMode,
  buildPhysicsNeckScarfGroup,
  buildPhysicsTwigArmGroup,
  computeClampedNormalScale
} from "../physics/scarf-arms-physics";
import { YarnPhysicsSolver } from "../physics/solver";
import {
  buildYellowHaloShellMesh,
  computeLayerThicknessProfile
} from "./knit-surface-mesh";
import { buildSolidKnitClothMesh } from "./solid-knit-cloth";
import { createStitchGeometryLibrary, type StitchGeometryLibrary } from "./stitch-geometry";

export type { AccessoryRenderMode };
export { computeClampedNormalScale };

export interface SnowmanAssemblyRenderOptions {
  renderMode?: AccessoryRenderMode;
  skeletonMode?: boolean;
  showYellowHalo?: boolean;
  yarnPlumpness?: number;
  selectedStitch?: { partId: string; nodeId: number } | null;
}

const _MEASURE_MAT = new THREE.Matrix4();

/**
 * Measures the exact maximum world-space normal extent (`normalBasisLen * parentWorldScale * measuredOuter`)
 * across every stitch instance of an `InstancedMesh` so tests & verifiers can mathematically assert
 * Mode B Yellow-Halo anti-clipping (`maxNormalExtent <= R_slab + 1e-4`).
 */
export function measureMaxInstancedNormalExtent(
  mesh: THREE.InstancedMesh,
  measuredOuter: number,
  parentWorldScale = 1.0
): number {
  let maxExt = 0;
  for (let i = 0; i < mesh.count; i++) {
    mesh.getMatrixAt(i, _MEASURE_MAT);
    const e = _MEASURE_MAT.elements;
    const nLen = Math.hypot(e[8], e[9], e[10]);
    const ext = nLen * parentWorldScale * measuredOuter;
    if (ext > maxExt) maxExt = ext;
  }
  return maxExt;
}

export interface SnowmanLandmarks {
  headCenter: THREE.Vector3;
  headRadius: number;
  headTopY: number;
  neckY: number;
  neckRadius: number;
  bellyCenter: THREE.Vector3;
  bellyRadius: number;
  bellyBottomY: number;
}

export interface CompiledAccessoryPart {
  part: PatternPart;
  graph: TopologyGraph;
  solvedPos: Float32Array;
}

/**
 * Extracts live anatomical landmarks (Head, Pinched Neck, Belly) directly from the
 * physics-solved Snowman body vertex buffer so every crocheted accessory hugs the
 * doll accurately even as the user adjusts stuffing, tension, or yarn elasticity!
 */
export function extractSnowmanLandmarks(
  graph: TopologyGraph,
  pos: Float32Array<ArrayBufferLike>
): SnowmanLandmarks | null {
  const totalR = graph.roundRanges.length;
  if (graph.mode !== "round" || totalR < 16 || pos.length < graph.nodes.length * 3) {
    return null;
  }

  const roundStat = (rIdx: number) => {
    const rg = graph.roundRanges[rIdx];
    let cx = 0, cy = 0, cz = 0;
    for (let k = 0; k < rg.count; k++) {
      const o = (rg.start + k) * 3;
      cx += pos[o]; cy += pos[o + 1]; cz += pos[o + 2];
    }
    cx /= rg.count; cy /= rg.count; cz /= rg.count;
    let rad = 0;
    for (let k = 0; k < rg.count; k++) {
      const o = (rg.start + k) * 3;
      rad += Math.hypot(pos[o] - cx, pos[o + 2] - cz);
    }
    rad /= rg.count;
    return { cx, cy, cz, rad, count: rg.count };
  };

  // Find pinched neck (minimum stitch count in middle third of doll)
  let neckIdx = Math.floor(totalR * 0.42);
  let minNeckCnt = Infinity;
  for (let r = Math.floor(totalR * 0.25); r <= Math.floor(totalR * 0.58); r++) {
    if (graph.roundRanges[r].count < minNeckCnt) {
      minNeckCnt = graph.roundRanges[r].count;
      neckIdx = r;
    }
  }

  // Head equator (widest round above neck)
  let headEqIdx = Math.max(1, neckIdx - 3);
  let headRadius = 0;
  for (let r = 1; r < neckIdx; r++) {
    const st = roundStat(r);
    if (st.rad > headRadius) {
      headRadius = st.rad;
      headEqIdx = r;
    }
  }

  // Belly equator (widest round below neck)
  let bellyEqIdx = Math.min(totalR - 2, neckIdx + 6);
  let bellyRadius = 0;
  for (let r = neckIdx + 1; r < totalR - 1; r++) {
    const st = roundStat(r);
    if (st.rad > bellyRadius) {
      bellyRadius = st.rad;
      bellyEqIdx = r;
    }
  }

  const top = roundStat(0);
  const headEq = roundStat(headEqIdx);
  const neck = roundStat(neckIdx);
  const bellyEq = roundStat(bellyEqIdx);
  const bot = roundStat(totalR - 1);

  const headMidY = 0.5 * (top.cy + neck.cy) + 0.12 * headRadius;
  const bellyMidY = 0.5 * (neck.cy + bot.cy) - 0.04 * bellyRadius;

  return {
    headCenter: new THREE.Vector3(headEq.cx, headMidY, headEq.cz),
    headRadius: Math.max(1.5, headRadius),
    headTopY: top.cy,
    neckY: neck.cy,
    neckRadius: Math.max(1.0, neck.rad),
    bellyCenter: new THREE.Vector3(bellyEq.cx, bellyMidY, bellyEq.cz),
    bellyRadius: Math.max(2.0, bellyRadius),
    bellyBottomY: bot.cy
  };
}

/**
 * Compiles & physics-solves a crocheted accessory part from its real written Chinese pattern.
 */
export function compileAccessoryPart(
  part: PatternPart,
  yarnStyle: YarnStyle
): CompiledAccessoryPart {
  const parsed = validateParsedPattern(parsePattern(part.patternCn, "cn", part.baseColor));
  const graph = buildTopology(parsed);
  const solver = new YarnPhysicsSolver();
  const isNose = part.mount === "snowman-nose";
  const isFlatDisc = part.mount === "snowman-earmuffs" || part.mount === "snowman-goggles";
  solver.loadTopology(graph, {
    yarnStyle,
    tension: 0.96,
    yarnPlumpness: 1.04,
    stuffing: isNose ? 0.42 : 0,
    drawstring: 0,
    bendingStiffness: isFlatDisc ? 0.62 : 0.48,
    strandCoupling: 0.55,
    bloTorque: 0.65,
    yarnElasticity: 0.35
  });
  for (let i = 0; i < 8; i++) solver.step(2);
  return {
    part,
    graph,
    solvedPos: new Float32Array(solver.pos)
  };
}

function makeTubeStrand(
  pts: THREE.Vector3[],
  radius: number,
  mat: THREE.Material,
  tubularSegs = 18,
  radialSegs = 7
): THREE.Mesh {
  const curve = new THREE.CatmullRomCurve3(pts, false, "centripetal", 0.5);
  const geom = new THREE.TubeGeometry(curve, tubularSegs, radius, radialSegs, false);
  const uv = geom.getAttribute("uv") as THREE.BufferAttribute;
  const arcLen = Math.max(0.2, curve.getLength());
  for (let i = 0; i < uv.count; i++) uv.setX(i, uv.getX(i) * arcLen * 0.95);
  uv.needsUpdate = true;
  const mesh = new THREE.Mesh(geom, mat);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

const STITCH_HIGHLIGHT_COLOR = new THREE.Color("#ffcf54");
const SKELETON_COURSE_COLOR = "#d9483b";
const SKELETON_POST_COLOR = "#4f6d84";
const SKELETON_STRAP_COLOR = "#3f6b56";
const NOOP_RAYCAST = () => {};

function resolveAssemblyRenderOptions(
  skeletonModeOrOptions: boolean | SnowmanAssemblyRenderOptions | undefined
): {
  renderMode: AccessoryRenderMode;
  showYellowHalo: boolean;
  yarnPlumpness: number;
  selectedStitch: { partId: string; nodeId: number } | null;
} {
  if (typeof skeletonModeOrOptions === "object" && skeletonModeOrOptions !== null) {
    const renderMode: AccessoryRenderMode =
      skeletonModeOrOptions.renderMode ??
      (skeletonModeOrOptions.skeletonMode ? "skeleton" : "yarn");
    const showYellowHalo =
      skeletonModeOrOptions.showYellowHalo !== undefined
        ? skeletonModeOrOptions.showYellowHalo
        : renderMode === "skeleton";
    const yarnPlumpness = skeletonModeOrOptions.yarnPlumpness ?? 1.0;
    const selectedStitch = skeletonModeOrOptions.selectedStitch ?? null;
    return { renderMode, showYellowHalo, yarnPlumpness, selectedStitch };
  }
  const isSkel = Boolean(skeletonModeOrOptions);
  return {
    renderMode: isSkel ? "skeleton" : "yarn",
    showYellowHalo: isSkel,
    yarnPlumpness: 1.0,
    selectedStitch: null
  };
}

function packNodePositions(nodePos: THREE.Vector3[]): Float32Array {
  const arr = new Float32Array(nodePos.length * 3);
  for (let i = 0; i < nodePos.length; i++) {
    const p = nodePos[i];
    const o = i * 3;
    arr[o] = p.x;
    arr[o + 1] = p.y;
    arr[o + 2] = p.z;
  }
  return arr;
}

function attachNonBlockingYellowHalo(group: THREE.Group, halo: THREE.Mesh): void {
  halo.raycast = NOOP_RAYCAST;
  halo.userData.isYellowHalo = true;
  group.add(halo);
}

/**
 * Builds a 1D capsule-network wireframe (`THREE.LineSegments`) from any `TopologyGraph` + solved `nodePos`,
 * rendering course edges in terracotta (`#b85337`), post edges in slate blue (`#4f6d84`),
 * and optional extra edges (e.g. hood `9ch` chin strap in sage `#3f6b56`) — matching the body's exact 1D skeleton style!
 */
export function buildGraphSkeletonLines(
  graph: TopologyGraph,
  nodePos: THREE.Vector3[],
  firstPartialRound = graph.roundRanges.length,
  extraPairs?: Array<[number, number, string]>
): THREE.LineSegments {
  const segs: Array<[THREE.Vector3, THREE.Vector3, string]> = [];
  const nodes = graph.nodes;
  const isRoundMode = graph.mode === "round";

  for (let r = 0; r < graph.roundRanges.length; r++) {
    const rg = graph.roundRanges[r];
    const isOpen = !isRoundMode || r >= firstPartialRound;
    for (let k = 0; k < rg.count; k++) {
      const a = rg.start + k;
      if (a >= nodePos.length) continue;

      const hasNext = isOpen ? k + 1 < rg.count : rg.count > 1;
      if (hasNext) {
        const b = isOpen ? a + 1 : rg.start + ((k + 1) % rg.count);
        if (b < nodePos.length) {
          segs.push([nodePos[a], nodePos[b], SKELETON_COURSE_COLOR]);
        }
      }

      if (r > 0) {
        const nd = nodes[a];
        if (!isOpen && nd.parents.length > 0) {
          for (const pid of nd.parents) {
            if (pid >= 0 && pid < nodePos.length) {
              segs.push([nodePos[a], nodePos[pid], SKELETON_POST_COLOR]);
            }
          }
        } else {
          const prevRg = graph.roundRanges[r - 1];
          const mappedK =
            r === firstPartialRound && rg.count <= prevRg.count
              ? k
              : Math.min(
                  prevRg.count - 1,
                  Math.max(0, Math.round(((k + 0.5) / rg.count) * prevRg.count - 0.5))
                );
          const pid = prevRg.start + mappedK;
          if (pid >= 0 && pid < nodePos.length) {
            segs.push([nodePos[a], nodePos[pid], SKELETON_POST_COLOR]);
          }
        }
      }
    }
  }

  if (extraPairs) {
    for (const [a, b, hex] of extraPairs) {
      if (a >= 0 && a < nodePos.length && b >= 0 && b < nodePos.length) {
        segs.push([nodePos[a], nodePos[b], hex]);
      }
    }
  }

  const posArr = new Float32Array(segs.length * 6);
  const colArr = new Float32Array(segs.length * 6);
  const tmpCol = new THREE.Color();
  for (let i = 0; i < segs.length; i++) {
    const [pA, pB, hex] = segs[i];
    tmpCol.set(hex);
    const o = i * 6;
    posArr[o] = pA.x; posArr[o + 1] = pA.y; posArr[o + 2] = pA.z;
    posArr[o + 3] = pB.x; posArr[o + 4] = pB.y; posArr[o + 5] = pB.z;
    colArr[o] = tmpCol.r; colArr[o + 1] = tmpCol.g; colArr[o + 2] = tmpCol.b;
    colArr[o + 3] = tmpCol.r; colArr[o + 4] = tmpCol.g; colArr[o + 5] = tmpCol.b;
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(posArr, 3));
  geom.setAttribute("color", new THREE.BufferAttribute(colArr, 3));
  geom.computeBoundingSphere();
  return new THREE.LineSegments(geom, new THREE.LineBasicMaterial({ vertexColors: true }));
}

function buildWireSegments(
  segs: Array<[THREE.Vector3, THREE.Vector3, string]>
): THREE.LineSegments {
  const posArr = new Float32Array(segs.length * 6);
  const colArr = new Float32Array(segs.length * 6);
  const tmpCol = new THREE.Color();
  for (let i = 0; i < segs.length; i++) {
    const [a, b, hex] = segs[i];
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
  return new THREE.LineSegments(geom, new THREE.LineBasicMaterial({ vertexColors: true }));
}

function applyStitchHighlightColor(
  outColor: THREE.Color,
  baseHex: string,
  roundHiColor: THREE.Color,
  stitchIndex: number,
  stitchRound: number,
  highlightRound: number,
  highlightStitchIndex: number,
  roundOnlyDimFactor: number
): void {
  outColor.set(baseHex);
  if (highlightStitchIndex >= 0) {
    if (stitchIndex === highlightStitchIndex) {
      outColor.lerp(STITCH_HIGHLIGHT_COLOR, 0.88);
    } else if (highlightRound >= 0 && stitchRound === highlightRound) {
      outColor.lerp(STITCH_HIGHLIGHT_COLOR, 0.35);
    } else {
      outColor.multiplyScalar(0.78);
    }
  } else if (highlightRound >= 0) {
    if (stitchRound === highlightRound) {
      outColor.lerp(roundHiColor, 0.72);
    } else {
      outColor.multiplyScalar(roundOnlyDimFactor);
    }
  }
}

/**
 * Conforms the real 12-round / 254-stitch Aviator Hood (`R1:8x .. R5:28x .. R6-R11:24x 翻转片钩 .. R12:20x`)
 * cleanly over the snowman head as a sleek, tailored crocheted helmet framing a neat circular white face
 * (with a smooth tidy knit border around the face opening — zero bumpy wig bangs!).
 */
export function buildAviatorHoodGroup(
  compiled: CompiledAccessoryPart,
  landmarks: SnowmanLandmarks,
  geomLib: StitchGeometryLibrary,
  yarnMaterial: THREE.MeshPhysicalMaterial,
  yarnStyle: YarnStyle,
  liveHoodPos?: Float32Array<ArrayBufferLike>,
  highlightRound = -1,
  highlightStitchIndex = -1,
  renderMode: AccessoryRenderMode = "yarn",
  showYellowHalo = true,
  slabRadius = 0.24
): THREE.Group {
  const group = new THREE.Group();
  const { graph, part } = compiled;
  const nodes = graph.nodes;
  const totalR = graph.roundRanges.length;
  if (nodes.length === 0 || totalR < 4) return group;

  const headHalfH = Math.max(landmarks.headRadius * 0.78, (landmarks.headTopY - landmarks.neckY) * 0.50);
  const Rx = landmarks.headRadius + 0.42;
  const Ry = headHalfH + 0.40;
  const Rz = landmarks.headRadius + 0.42;
  const hc = landmarks.headCenter;

  const axisBack = new THREE.Vector3(0, 0.08, -0.996).normalize();
  const axisRight = new THREE.Vector3(1, 0, 0);
  const axisUp = new THREE.Vector3().crossVectors(axisRight, axisBack).normalize();

  let firstPartialRound = totalR;
  for (let r = 1; r < totalR; r++) {
    if (graph.rounds[r]?.isTurnedPartial || graph.roundRanges[r].count < graph.roundRanges[r - 1].count) {
      firstPartialRound = r;
      break;
    }
  }

  const nodePos = new Array<THREE.Vector3>(nodes.length);
  const useLivePhysics = Boolean(liveHoodPos && liveHoodPos.length >= nodes.length * 3);
  const rimPhi = 2.18;

  if (useLivePhysics && liveHoodPos) {
    // REAL LIVE TWO-LAYER PHYSICS: place every single hood stitch at its coupled XPBD cloth coordinates!
    for (let i = 0; i < nodes.length; i++) {
      const o = i * 3;
      nodePos[i] = new THREE.Vector3(liveHoodPos[o], liveHoodPos[o + 1], liveHoodPos[o + 2]);
    }
  } else {
    const maxTurnRounds = Math.max(1, totalR - firstPartialRound);
    const prevClosedCount =
      firstPartialRound > 0 ? graph.roundRanges[firstPartialRound - 1].count : graph.roundRanges[0].count;
    const firstOpenCount =
      firstPartialRound < totalR ? graph.roundRanges[firstPartialRound].count : prevClosedCount;
    const workedArc =
      firstPartialRound < totalR && firstOpenCount < prevClosedCount
        ? Math.PI * 2 * (firstOpenCount / Math.max(1, prevClosedCount))
        : Math.PI * 1.48;
    const closedStartAngle = Math.PI * 0.5 - workedArc * 0.5;
    const endArcSpan = Math.min(workedArc, Math.PI * 1.38);

    for (let r = 0; r < totalR; r++) {
      const rg = graph.roundRanges[r];
      const isPartial = r >= firstPartialRound;
      const turnT = isPartial
        ? maxTurnRounds > 1
          ? (r - firstPartialRound) / (maxTurnRounds - 1)
          : 1
        : 0;
      const phi = !isPartial
        ? 0.18 + ((r + 0.45) / Math.max(1, firstPartialRound)) * 1.04
        : 1.28 + turnT * (rimPhi - 1.28);
      const arcSpan = isPartial ? workedArc + turnT * (endArcSpan - workedArc) : Math.PI * 2;
      const startAngle = isPartial ? Math.PI * 0.5 - arcSpan * 0.5 : closedStartAngle;
      const sinP = Math.sin(phi);
      const cosP = Math.cos(phi);

      for (let k = 0; k < rg.count; k++) {
        const id = rg.start + k;
        const theta = isPartial
          ? rg.count > 1
            ? startAngle + (k / (rg.count - 1)) * arcSpan
            : Math.PI * 0.5
          : startAngle + (k / rg.count) * Math.PI * 2;

        const dir = new THREE.Vector3()
          .addScaledVector(axisBack, cosP)
          .addScaledVector(axisRight, sinP * Math.cos(theta))
          .addScaledVector(axisUp, sinP * Math.sin(theta));

        const rimHug = r === totalR - 1 ? 0.96 : r === totalR - 2 ? 0.985 : 1.0;
        nodePos[id] = new THREE.Vector3(
          hc.x + dir.x * Rx * rimHug,
          hc.y + dir.y * Ry * rimHug,
          hc.z + dir.z * Rz * rimHug
        );
      }
    }
  }

  const effectiveHighlightRound =
    highlightRound >= 0
      ? highlightRound
      : highlightStitchIndex >= 0 && highlightStitchIndex < nodes.length
      ? nodes[highlightStitchIndex].round
      : -1;

  if (renderMode === "skeleton") {
    const extraPairs: Array<[number, number, string]> = [];
    if (firstPartialRound < totalR) {
      const lastRg = graph.roundRanges[totalR - 1];
      if (lastRg && lastRg.count >= 4) {
        // 9ch chin strap linking the two cheek tips of the last open turned hood row in sage green
        extraPairs.push([lastRg.start, lastRg.start + lastRg.count - 1, SKELETON_STRAP_COLOR]);
      }
    }
    const skel = buildGraphSkeletonLines(graph, nodePos, firstPartialRound, extraPairs);
    skel.name = "hood-skeleton";
    group.add(skel);
    if (showYellowHalo) {
      const posArr = useLivePhysics && liveHoodPos ? liveHoodPos : packNodePositions(nodePos);
      const halo = buildYellowHaloShellMesh(graph, posArr, slabRadius, firstPartialRound);
      halo.name = "hood-yellow-halo";
      attachNonBlockingYellowHalo(group, halo);
    }
    return group;
  }

  if (renderMode === "knit-mesh") {
    const posArr = useLivePhysics && liveHoodPos ? liveHoodPos : packNodePositions(nodePos);
    const knitMesh = buildSolidKnitClothMesh({
      graph,
      positions: posArr,
      yarnStyle,
      slabRadius,
      doubleSidedSolid: true,
      firstPartialRound,
      closeTopCap: true,
      closeBottomCap: false,
      selectedRound: effectiveHighlightRound,
      selectedStitchIndex: highlightStitchIndex,
      partId: part.id,
      stitchPartId: part.id
    });
    group.add(knitMesh);
    return group;
  }

  const scGeom = geomLib.getGeometry("sc", yarnStyle);
  const scThick = geomLib.getMeasuredThickness("sc", yarnStyle);
  const hoodNormalScale = computeClampedNormalScale(0.72, slabRadius, scThick.outer, scThick.inner);
  const mesh = new THREE.InstancedMesh(scGeom, yarnMaterial, nodes.length);
  mesh.userData.stitchPartId = part.id;
  mesh.userData.slabRadius = slabRadius;
  mesh.castShadow = true;
  mesh.receiveShadow = true;

  // Back crown center = mean of R0 ring
  const backPole = new THREE.Vector3();
  const r0Rg = graph.roundRanges[0];
  for (let k = 0; k < r0Rg.count; k++) backPole.add(nodePos[r0Rg.start + k]);
  if (r0Rg.count > 0) backPole.divideScalar(r0Rg.count);

  const tmpT = new THREE.Vector3();
  const tmpU = new THREE.Vector3();
  const tmpN = new THREE.Vector3();
  const tmpParent = new THREE.Vector3();
  const tmpOut = new THREE.Vector3();
  const tmpBasis = new THREE.Matrix4();
  const tmpColor = new THREE.Color();
  const hiColor = new THREE.Color("#f08c46");

  for (let i = 0; i < nodes.length; i++) {
    const nd = nodes[i];
    const p = nodePos[i];
    const rg = graph.roundRanges[nd.round];
    const isPartial = nd.round >= firstPartialRound;
    const k = nd.indexInRound;
    const prevIdx = isPartial ? Math.max(rg.start, i - 1) : rg.start + ((k - 1 + rg.count) % rg.count);
    const nextIdx = isPartial ? Math.min(rg.start + rg.count - 1, i + 1) : rg.start + ((k + 1) % rg.count);

    tmpT.subVectors(nodePos[nextIdx], nodePos[prevIdx]);
    const span = tmpT.length();
    const stitchW =
      prevIdx === i || nextIdx === i
        ? Math.max(0.36, Math.min(1.02, span))
        : Math.max(0.36, Math.min(1.02, span * 0.50));
    if (span > 1e-4) tmpT.divideScalar(span);
    else tmpT.set(1, 0, 0);

    if (nd.round === 0) {
      tmpParent.copy(backPole);
    } else if (nd.parents.length > 0 && !isPartial) {
      tmpParent.set(0, 0, 0);
      for (const pid of nd.parents) tmpParent.add(nodePos[pid]);
      tmpParent.divideScalar(nd.parents.length);
      // Real crochet V/W increases sit cleanly side-by-side inside their parent stitch hole instead of colliding!
      if (nd.siblingCount > 1) {
        const sibShift = (nd.siblingIndex - (nd.siblingCount - 1) * 0.5) * 0.24 * stitchW;
        tmpParent.addScaledVector(tmpT, sibShift);
      }
    } else {
      const prevRg = graph.roundRanges[nd.round - 1];
      const mappedK =
        nd.round === firstPartialRound && rg.count <= prevRg.count
          ? k
          : Math.min(
              prevRg.count - 1,
              Math.max(0, Math.round(((k + 0.5) / rg.count) * prevRg.count - 0.5))
            );
      tmpParent.copy(nodePos[prevRg.start + mappedK]);
    }

    tmpU.subVectors(p, tmpParent);
    const postH = Math.max(0.36, Math.min(1.04, tmpU.length()));
    if (tmpU.lengthSq() > 1e-5) tmpU.normalize();
    else tmpU.set(0, 0, 1);

    tmpN.crossVectors(tmpT, tmpU);
    if (tmpN.lengthSq() < 1e-5) tmpN.set(0, 1, 0);
    else tmpN.normalize();
    tmpOut.subVectors(p, hc);
    if (tmpN.dot(tmpOut) < 0) tmpN.negate();
    tmpT.crossVectors(tmpU, tmpN).normalize();

    tmpBasis.makeBasis(
      tmpT.multiplyScalar(stitchW * 1.02),
      tmpU.multiplyScalar(postH * 1.02),
      tmpN.multiplyScalar(hoodNormalScale)
    );
    tmpBasis.setPosition(tmpParent);
    mesh.setMatrixAt(i, tmpBasis);

    applyStitchHighlightColor(
      tmpColor,
      nd.color || part.baseColor,
      hiColor,
      i,
      nd.round,
      effectiveHighlightRound,
      highlightStitchIndex,
      0.72
    );
    mesh.setColorAt(i, tmpColor);
  }

  mesh.instanceMatrix.needsUpdate = true;
  if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  mesh.computeBoundingSphere();
  group.add(mesh);

  // Clean knitted face-opening trim cord directly tracing the live last open round (`R12`)!
  const trimMat = yarnMaterial.clone();
  trimMat.color.set(effectiveHighlightRound === totalR - 1 ? "#f08c46" : part.baseColor);
  const lastRg = graph.roundRanges[totalR - 1];
  if (lastRg && lastRg.count >= 4) {
    const rimPts: THREE.Vector3[] = [];
    for (let k = 0; k < lastRg.count; k++) {
      rimPts.push(nodePos[lastRg.start + k].clone());
    }
    group.add(makeTubeStrand(rimPts, Math.min(0.28, slabRadius * 0.90), trimMat, lastRg.count * 2, 7));
  }

  return group;
}

let fallbackFinishingGeomLib: StitchGeometryLibrary | null = null;

function getFallbackFinishingGeomLib(): StitchGeometryLibrary {
  if (!fallbackFinishingGeomLib) {
    fallbackFinishingGeomLib = createStitchGeometryLibrary();
  }
  return fallbackFinishingGeomLib;
}

/**
 * Samples the weighted outer radial distance of live solved stitches (`liveHoodPos` or `liveBodyPos`)
 * lying within a narrow cone around `dir` from `origin` so attached accessories seat flush with ZERO air gap.
 * Falls back cleanly to `fallbackDist` when `points` is missing or empty along `dir`.
 */
export function sampleSurfaceAlongDir(
  origin: THREE.Vector3,
  dir: THREE.Vector3,
  points: Float32Array<ArrayBufferLike> | undefined,
  fallbackDist: number
): number {
  if (!points || points.length < 3) return fallbackDist;
  const dLen = dir.length();
  if (dLen < 1e-6) return fallbackDist;
  const ux = dir.x / dLen;
  const uy = dir.y / dLen;
  const uz = dir.z / dLen;

  const minCos = 0.88; // ~28 deg cone captures multiple real stitches without blurring across chambers
  const minR = fallbackDist * 0.45;
  const maxR = fallbackDist * 1.55;

  let weightSum = 0;
  let distSum = 0;
  let fallbackBestCos = 0.72;
  let fallbackBestR = fallbackDist;
  let foundFallback = false;

  const count = Math.floor(points.length / 3);
  for (let i = 0; i < count; i++) {
    const o = i * 3;
    const vx = points[o] - origin.x;
    const vy = points[o + 1] - origin.y;
    const vz = points[o + 2] - origin.z;
    const r = Math.hypot(vx, vy, vz);
    if (r < minR || r > maxR || r < 1e-5) continue;
    const cosA = (vx * ux + vy * uy + vz * uz) / r;
    if (cosA >= minCos) {
      const t = (cosA - minCos) / (1 - minCos);
      const w = 0.08 + t * t * t;
      weightSum += w;
      distSum += r * w;
    } else if (cosA > fallbackBestCos) {
      fallbackBestCos = cosA;
      fallbackBestR = r;
      foundFallback = true;
    }
  }

  if (weightSum > 1e-6) {
    return distSum / weightSum;
  }
  return foundFallback ? fallbackBestR : fallbackDist;
}

/**
 * Builds the cute finishing details from the reference photo:
 * 1. Real XPBD-solved knitted coffee-and-white striped neck scarf with gravity-draped tails;
 * 2. Two round beveled wooden 2-hole buttons stitched snugly on the front belly;
 * 3. Optional legacy hardcoded capsule eyes, smile & sphere blush cheeks (disabled by default
 *    when the dedicated stitch-hole embroidery + powdery blush craft system is active).
 */
export function buildSnowmanFinishingGroup(
  landmarks: SnowmanLandmarks,
  baseYarnMat: THREE.MeshPhysicalMaterial,
  woodMat: THREE.MeshStandardMaterial,
  tf?: PartTransform,
  includeLegacyFace = false,
  geomLib?: StitchGeometryLibrary,
  yarnStyle: YarnStyle = "yu",
  liveBodyPos?: Float32Array<ArrayBufferLike>,
  liveHoodPos?: Float32Array<ArrayBufferLike>,
  bodyShell?: CollisionShell,
  dressedShell?: CollisionShell,
  skeletonModeOrOptions: boolean | SnowmanAssemblyRenderOptions = false
): THREE.Group {
  const group = new THREE.Group();
  const { renderMode, showYellowHalo, yarnPlumpness } = resolveAssemblyRenderOptions(
    skeletonModeOrOptions
  );
  const skeletonMode = renderMode === "skeleton";
  const profile = computeLayerThicknessProfile(yarnPlumpness);
  const ox = tf?.offsetX ?? 0;
  const oy = tf?.offsetY ?? 0;
  const oz = tf?.offsetZ ?? 0;
  const sc = Math.max(0.55, Math.min(1.6, tf?.scale || 1));
  const { headCenter: hc, headRadius: hr, bellyCenter: bc, bellyRadius: br } = landmarks;

  // --- 1. Real XPBD Knitted Coffee & Snow-White Neck Scarf + Gravity-Draped Tails ---
  // True 3-layer dressing order: Body (inner) -> Hood (middle) -> Scarf (outermost via generic CollisionShell)!
  const activeGeomLib = geomLib ?? getFallbackFinishingGeomLib();
  const bodyYarnOut = profile.body;
  const physicsRenderOpts: AccessoryPhysicsRenderOptions = {
    renderMode,
    showYellowHalo,
    yarnPlumpness
  };
  const scarfGroup = buildPhysicsNeckScarfGroup(
    landmarks,
    activeGeomLib,
    baseYarnMat,
    yarnStyle,
    tf,
    liveHoodPos,
    dressedShell,
    physicsRenderOpts
  );
  group.add(scarfGroup);

  // --- 2. Two Round Wooden 2-Hole Buttons proudly mounted ON TOP of the front belly yarn fuzz ---
  const buttonThreadMat = skeletonMode ? null : baseYarnMat.clone();
  if (buttonThreadMat) buttonThreadMat.color.set("#f8f6f1");
  const holeMat = skeletonMode
    ? null
    : new THREE.MeshStandardMaterial({ color: "#4a3325", roughness: 0.92 });
  const btnOffsets = [
    { dy: 1.15, pitch: -0.18 },
    { dy: -1.15, pitch: 0.18 }
  ];
  for (const cfg of btnOffsets) {
    const btnGroup = new THREE.Group();
    if (skeletonMode) {
      const segs: Array<[THREE.Vector3, THREE.Vector3, string]> = [];
      const ringSegs = 20;
      const rBtn = 0.88;
      for (let i = 0; i < ringSegs; i++) {
        const a0 = (i / ringSegs) * Math.PI * 2;
        const a1 = ((i + 1) / ringSegs) * Math.PI * 2;
        segs.push([
          new THREE.Vector3(Math.cos(a0) * rBtn, Math.sin(a0) * rBtn, 0.08),
          new THREE.Vector3(Math.cos(a1) * rBtn, Math.sin(a1) * rBtn, 0.08),
          SKELETON_COURSE_COLOR
        ]);
      }
      segs.push([
        new THREE.Vector3(-0.22, 0, 0.12),
        new THREE.Vector3(0.22, 0, 0.12),
        SKELETON_POST_COLOR
      ]);
      const wireBtn = buildWireSegments(segs);
      wireBtn.name = "button-skeleton";
      btnGroup.add(wireBtn);
    } else {
      const discGeom = new THREE.CylinderGeometry(0.86, 0.90, 0.24, 24);
      discGeom.rotateX(Math.PI * 0.5);
      const disc = new THREE.Mesh(discGeom, woodMat);
      disc.castShadow = true;
      disc.receiveShadow = true;
      btnGroup.add(disc);

      const rimGeom = new THREE.TorusGeometry(0.70, 0.10, 8, 24);
      const rim = new THREE.Mesh(rimGeom, woodMat);
      rim.position.z = 0.09;
      btnGroup.add(rim);

      for (const hx of [-0.21, 0.21]) {
        const hole = new THREE.Mesh(new THREE.CylinderGeometry(0.09, 0.09, 0.28, 10), holeMat!);
        hole.rotation.x = Math.PI * 0.5;
        hole.position.set(hx, 0, 0.01);
        btnGroup.add(hole);
      }
      const stitchBar = makeTubeStrand(
        [new THREE.Vector3(-0.21, 0, 0.14), new THREE.Vector3(0, 0, 0.20), new THREE.Vector3(0.21, 0, 0.14)],
        0.068,
        buttonThreadMat!,
        6,
        5
      );
      btnGroup.add(stitchBar);
    }

    const fallbackLocalZ = Math.sqrt(Math.max(4, br * br - cfg.dy * cfg.dy * 0.42));
    const approxBtnPos = new THREE.Vector3(bc.x, bc.y + cfg.dy, bc.z + fallbackLocalZ + bodyYarnOut + 0.20);
    const seat = bodyShell?.seatRigidPart(approxBtnPos, 0.14, 0.02);

    if (seat) {
      btnGroup.position.set(seat.position.x + ox, seat.position.y + oy, seat.position.z + oz);
      btnGroup.lookAt(
        btnGroup.position.x + seat.normal.x * 10,
        btnGroup.position.y + seat.normal.y * 10,
        btnGroup.position.z + seat.normal.z * 10
      );
    } else {
      const btnDir = new THREE.Vector3(0, cfg.dy, fallbackLocalZ).normalize();
      const fallbackR = Math.hypot(cfg.dy, fallbackLocalZ);
      const rBelly = sampleSurfaceAlongDir(bc, btnDir, liveBodyPos, fallbackR);
      const rMount = rBelly + bodyYarnOut + 0.12;
      btnGroup.position.set(
        bc.x + ox,
        bc.y + btnDir.y * rMount + oy,
        bc.z + btnDir.z * rMount + oz
      );
      btnGroup.rotation.x = cfg.pitch;
    }
    if (Math.abs(sc - 1) > 0.01) btnGroup.scale.setScalar(sc);
    group.add(btnGroup);
  }

  // --- 3. Legacy Hardcoded Eyes, Smile & Blush Cheeks (only drawn when includeLegacyFace === true && !skeletonMode) ---
  if (includeLegacyFace && !skeletonMode) {
    const eyeMat = new THREE.MeshStandardMaterial({ color: "#3d291e", roughness: 0.80 });
    for (const side of [-1, 1]) {
      const angle = side * 0.30;
      const ex = hc.x + Math.sin(angle) * (hr + 0.48) + ox;
      const ez = hc.z + Math.cos(angle) * (hr + 0.46) + oz;
      const ey = hc.y + hr * 0.12 + oy;
      const eye = new THREE.Mesh(new THREE.CapsuleGeometry(0.17, 0.24, 6, 8), eyeMat);
      eye.position.set(ex, ey, ez);
      eye.rotation.y = angle;
      eye.rotation.z = -side * 0.06;
      group.add(eye);

      const blushAngle = side * 0.44;
      const bx = hc.x + Math.sin(blushAngle) * (hr + 0.40) + ox;
      const bz = hc.z + Math.cos(blushAngle) * (hr + 0.40) + oz;
      const by = hc.y - hr * 0.14 + oy;
      const blushMat = new THREE.MeshStandardMaterial({
        color: "#ea9586",
        roughness: 0.96,
        transparent: true,
        opacity: 0.80
      });
      const blush = new THREE.Mesh(new THREE.SphereGeometry(0.56, 12, 10), blushMat);
      blush.scale.set(1.08, 0.72, 0.28);
      blush.position.set(bx, by, bz);
      blush.lookAt(hc.x + Math.sin(blushAngle) * (hr + 6) + ox, by, hc.z + Math.cos(blushAngle) * (hr + 6) + oz);
      group.add(blush);
    }

    // Cheerful little stitched dark-coffee smile clearly visible right below the carrot nose!
    const smileY = hc.y - hr * 0.39 + oy;
    const smilePts = [
      new THREE.Vector3(hc.x - 0.52 + ox, smileY + 0.13, hc.z + hr * 0.94 + 0.48 + oz),
      new THREE.Vector3(hc.x + ox, smileY - 0.11, hc.z + hr + 0.54 + oz),
      new THREE.Vector3(hc.x + 0.52 + ox, smileY + 0.13, hc.z + hr * 0.94 + 0.48 + oz)
    ];
    group.add(makeTubeStrand(smilePts, 0.095, eyeMat, 10, 6));
  }

  return group;
}

/**
 * Builds an authentic, finely-detailed 2-ply (`拆两股`) crocheted carrot nose directly from its
 * real parsed pattern (`R1: 4x`, `R2: 2(x,v)`, `R3: 2(x,v,x)`, `R4: 8x` = 26 real `sc_yu` stitches!)
 * with true proportional stitch chord widths (never clamped oversize -> zero crumpled meatball!).
 */
function buildCrochetedCarrotNoseGroup(
  compiled: CompiledAccessoryPart,
  geomLib: StitchGeometryLibrary,
  yarnMaterial: THREE.MeshPhysicalMaterial,
  yarnStyle: YarnStyle,
  highlightRound = -1,
  highlightStitchIndex = -1,
  renderMode: AccessoryRenderMode = "yarn",
  showYellowHalo = true,
  slabRadius = 0.16,
  parentScale = 1.0
): THREE.Group {
  const group = new THREE.Group();
  const { graph, part } = compiled;
  const nodes = graph.nodes;
  const totalR = graph.roundRanges.length;
  if (nodes.length === 0 || totalR === 0) return group;

  let maxCount = 4;
  for (let r = 0; r < totalR; r++) maxCount = Math.max(maxCount, graph.roundRanges[r].count);

  // Dainty plump rounded-tip 2-ply carrot silhouette along local +Z (z=0 flush on face, z=tipLen is Magic Ring apex!)
  const tipLen = Math.max(1.05, (totalR - 0.15) * 0.38);
  const roundRadii: number[] = [];
  const roundZs: number[] = [];
  for (let r = 0; r < totalR; r++) {
    const cnt = graph.roundRanges[r].count;
    const tFromTip = (r + 0.65) / totalR; // ~0.16 (R1) .. ~0.91 (R4)
    const domeFactor = Math.sin(Math.min(1, tFromTip) * Math.PI * 0.54);
    const rad = 0.20 + 0.60 * Math.pow(cnt / maxCount, 0.85) * domeFactor;
    const z = tipLen * (1 - Math.pow(tFromTip, 1.05) * 0.96);
    roundRadii.push(rad);
    roundZs.push(z);
  }

  const nodePos = new Array<THREE.Vector3>(nodes.length);
  for (let r = 0; r < totalR; r++) {
    const rg = graph.roundRanges[r];
    const rad = roundRadii[r];
    const z = roundZs[r];
    const phase = r * 0.35; // gentle natural spiral offset
    for (let k = 0; k < rg.count; k++) {
      const theta = (k / rg.count) * Math.PI * 2 + phase;
      nodePos[rg.start + k] = new THREE.Vector3(Math.cos(theta) * rad, Math.sin(theta) * rad, z);
    }
  }

  const effectiveHighlightRound =
    highlightRound >= 0
      ? highlightRound
      : highlightStitchIndex >= 0 && highlightStitchIndex < nodes.length
      ? nodes[highlightStitchIndex].round
      : -1;

  const localNoseSlab = slabRadius / Math.max(0.1, parentScale);

  if (renderMode === "skeleton") {
    const skel = buildGraphSkeletonLines(graph, nodePos);
    skel.name = "nose-skeleton";
    group.add(skel);
    if (showYellowHalo) {
      const halo = buildYellowHaloShellMesh(graph, packNodePositions(nodePos), localNoseSlab);
      halo.name = "nose-yellow-halo";
      attachNonBlockingYellowHalo(group, halo);
    }
    return group;
  }

  if (renderMode === "knit-mesh") {
    const knitMesh = buildSolidKnitClothMesh({
      graph,
      positions: packNodePositions(nodePos),
      yarnStyle,
      slabRadius: localNoseSlab,
      doubleSidedSolid: false,
      closeTopCap: true,
      closeBottomCap: true,
      selectedRound: effectiveHighlightRound,
      selectedStitchIndex: highlightStitchIndex,
      partId: part.id,
      stitchPartId: part.id
    });
    group.add(knitMesh);
    return group;
  }

  const scGeom = geomLib.getGeometry("sc", yarnStyle);
  const scThick = geomLib.getMeasuredThickness("sc", yarnStyle);
  const noseNormalScale = computeClampedNormalScale(
    0.46,
    slabRadius,
    scThick.outer,
    scThick.inner,
    parentScale
  );
  const mesh = new THREE.InstancedMesh(scGeom, yarnMaterial, nodes.length);
  mesh.userData.stitchPartId = part.id;
  mesh.userData.slabRadius = slabRadius;
  mesh.castShadow = true;
  mesh.receiveShadow = true;

  const tipApex = new THREE.Vector3(0, 0, tipLen);
  const tmpT = new THREE.Vector3();
  const tmpU = new THREE.Vector3();
  const tmpN = new THREE.Vector3();
  const tmpParent = new THREE.Vector3();
  const tmpOut = new THREE.Vector3();
  const tmpBasis = new THREE.Matrix4();
  const tmpColor = new THREE.Color();
  const hiColor = new THREE.Color("#ffd06b");

  for (let i = 0; i < nodes.length; i++) {
    const nd = nodes[i];
    const p = nodePos[i];
    const rg = graph.roundRanges[nd.round];
    const k = nd.indexInRound;
    const prevIdx = rg.start + ((k - 1 + rg.count) % rg.count);
    const nextIdx = rg.start + ((k + 1) % rg.count);

    tmpT.subVectors(nodePos[nextIdx], nodePos[prevIdx]);
    const chord = 2 * roundRadii[nd.round] * Math.sin(Math.PI / Math.max(3, rg.count));
    if (tmpT.lengthSq() > 1e-5) tmpT.normalize();
    else tmpT.set(1, 0, 0);

    if (nd.round === 0) {
      tmpParent.copy(tipApex);
    } else {
      const prevRg = graph.roundRanges[nd.round - 1];
      if (nd.parents.length > 0) {
        tmpParent.set(0, 0, 0);
        for (const pid of nd.parents) tmpParent.add(nodePos[pid]);
        tmpParent.divideScalar(nd.parents.length);
      } else {
        const mk = Math.floor((k / rg.count) * prevRg.count) % prevRg.count;
        tmpParent.copy(nodePos[prevRg.start + mk]);
      }
      if (nd.siblingCount > 1) {
        const shift = (nd.siblingIndex - (nd.siblingCount - 1) * 0.5) * 0.22 * chord;
        tmpParent.addScaledVector(tmpT, shift);
      }
    }

    tmpU.subVectors(p, tmpParent);
    const postH = Math.max(0.28, Math.min(0.68, tmpU.length()));
    if (tmpU.lengthSq() > 1e-5) tmpU.normalize();
    else tmpU.set(0, 0, -1);

    tmpN.crossVectors(tmpT, tmpU);
    if (tmpN.lengthSq() < 1e-5) tmpN.set(0, 0, 1);
    else tmpN.normalize();
    tmpOut.set(p.x, p.y, p.z - tipLen * 0.22);
    if (tmpN.dot(tmpOut) < 0) tmpN.negate();
    tmpT.crossVectors(tmpU, tmpN).normalize();

    // True fine 2-ply stitch scale (slim crisp YU x-beads clamped strictly inside Yellow Halo `R_nose`!)
    tmpBasis.makeBasis(
      tmpT.multiplyScalar(chord * 1.12),
      tmpU.multiplyScalar(postH * 1.12),
      tmpN.multiplyScalar(noseNormalScale)
    );
    tmpBasis.setPosition(tmpParent);
    mesh.setMatrixAt(i, tmpBasis);

    applyStitchHighlightColor(
      tmpColor,
      nd.color || part.baseColor,
      hiColor,
      i,
      nd.round,
      effectiveHighlightRound,
      highlightStitchIndex,
      0.68
    );
    mesh.setColorAt(i, tmpColor);
  }

  mesh.instanceMatrix.needsUpdate = true;
  if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  mesh.computeBoundingSphere();
  group.add(mesh);

  // Subtle tucked matching orange cotton stuffing plug inside the 2-ply cone (ordered base->tip for outward normals!)
  const corePts: THREE.Vector2[] = [new THREE.Vector2(0.01, 0.04)];
  for (let r = totalR - 1; r >= 0; r--) {
    corePts.push(new THREE.Vector2(Math.max(0.08, roundRadii[r] * 0.84), roundZs[r]));
  }
  corePts.push(new THREE.Vector2(0.01, tipLen * 0.92));
  const coreGeom = new THREE.LatheGeometry(corePts, 16);
  coreGeom.rotateX(Math.PI * 0.5);
  const coreMat = new THREE.MeshStandardMaterial({
    color: part.baseColor,
    roughness: 0.96,
    side: THREE.DoubleSide
  });
  group.add(new THREE.Mesh(coreGeom, coreMat));

  return group;
}

/**
 * Builds an authentic 2-color oval crocheted aviator goggle lens directly from its real pattern
 * (`R1: 环起 2x, w, x, v` = 8 sky-blue stitches, `R2: 换色咖啡 2x, 3v, 2x, v` = 12 coffee rim stitches)!
 */
function buildCrochetedGoggleLens(
  compiled: CompiledAccessoryPart,
  geomLib: StitchGeometryLibrary,
  yarnMaterial: THREE.MeshPhysicalMaterial,
  yarnStyle: YarnStyle,
  highlightRound = -1,
  highlightStitchIndex = -1,
  renderMode: AccessoryRenderMode = "yarn",
  showYellowHalo = true,
  slabRadius = 0.20,
  parentScale = 0.92,
  sideId?: string
): THREE.Group {
  const group = new THREE.Group();
  const { graph, part } = compiled;
  const nodes = graph.nodes;
  const totalR = graph.roundRanges.length;
  if (nodes.length === 0 || totalR === 0) return group;

  const nodePos = new Array<THREE.Vector3>(nodes.length);
  const ovalA = [0.68, 1.18]; // horizontal semi-axes for R1 lens & R2 coffee rim
  const ovalB = [0.48, 0.84]; // vertical semi-axes

  for (let r = 0; r < totalR; r++) {
    const rg = graph.roundRanges[r];
    const rx = r < ovalA.length ? ovalA[r] : 1.18 + (r - 1) * 0.42;
    const ry = r < ovalB.length ? ovalB[r] : 0.84 + (r - 1) * 0.34;
    // Anchor lens back strictly at z ≈ 0 so it seats flush on the hood brow with zero floating gap!
    const z = r === 0 ? 0.03 : 0.01;
    for (let k = 0; k < rg.count; k++) {
      const theta = (k / rg.count) * Math.PI * 2;
      nodePos[rg.start + k] = new THREE.Vector3(Math.cos(theta) * rx, Math.sin(theta) * ry, z);
    }
  }

  const effectiveHighlightRound =
    highlightRound >= 0
      ? highlightRound
      : highlightStitchIndex >= 0 && highlightStitchIndex < nodes.length
      ? nodes[highlightStitchIndex].round
      : -1;

  const localGogSlab = slabRadius / Math.max(0.1, parentScale);

  if (renderMode === "skeleton") {
    const skel = buildGraphSkeletonLines(graph, nodePos);
    skel.name = "goggles-skeleton";
    group.add(skel);
    if (showYellowHalo) {
      const halo = buildYellowHaloShellMesh(graph, packNodePositions(nodePos), localGogSlab);
      halo.name = "goggles-yellow-halo";
      attachNonBlockingYellowHalo(group, halo);
    }
    return group;
  }

  if (renderMode === "knit-mesh") {
    const knitMesh = buildSolidKnitClothMesh({
      graph,
      positions: packNodePositions(nodePos),
      yarnStyle,
      slabRadius: localGogSlab,
      doubleSidedSolid: true,
      closeTopCap: true,
      closeBottomCap: false,
      selectedRound: effectiveHighlightRound,
      selectedStitchIndex: highlightStitchIndex,
      partId: sideId ?? part.id,
      stitchPartId: part.id
    });
    group.add(knitMesh);
    return group;
  }

  const scGeom = geomLib.getGeometry("sc", yarnStyle);
  const scThick = geomLib.getMeasuredThickness("sc", yarnStyle);
  const gogNormalScale = computeClampedNormalScale(
    0.52,
    slabRadius,
    scThick.outer,
    scThick.inner,
    parentScale
  );
  const mesh = new THREE.InstancedMesh(scGeom, yarnMaterial, nodes.length);
  mesh.userData.stitchPartId = part.id;
  mesh.userData.slabRadius = slabRadius;
  mesh.castShadow = true;
  mesh.receiveShadow = true;

  const centerPt = new THREE.Vector3(0, 0, 0.02);
  const tmpT = new THREE.Vector3();
  const tmpU = new THREE.Vector3();
  const tmpN = new THREE.Vector3();
  const tmpParent = new THREE.Vector3();
  const tmpBasis = new THREE.Matrix4();
  const tmpColor = new THREE.Color();
  const hiColor = new THREE.Color("#ffd06b");

  for (let i = 0; i < nodes.length; i++) {
    const nd = nodes[i];
    const p = nodePos[i];
    const rg = graph.roundRanges[nd.round];
    const k = nd.indexInRound;
    const prevIdx = rg.start + ((k - 1 + rg.count) % rg.count);
    const nextIdx = rg.start + ((k + 1) % rg.count);

    tmpT.subVectors(nodePos[nextIdx], nodePos[prevIdx]);
    const span = tmpT.length();
    const stitchW = Math.max(0.36, span * 0.56);
    if (span > 1e-5) tmpT.divideScalar(span);
    else tmpT.set(1, 0, 0);

    if (nd.round === 0) {
      tmpParent.copy(centerPt);
    } else if (nd.parents.length > 0) {
      tmpParent.set(0, 0, 0);
      for (const pid of nd.parents) tmpParent.add(nodePos[pid]);
      tmpParent.divideScalar(nd.parents.length);
      if (nd.siblingCount > 1) {
        const shift = (nd.siblingIndex - (nd.siblingCount - 1) * 0.5) * 0.20 * stitchW;
        tmpParent.addScaledVector(tmpT, shift);
      }
    } else {
      tmpParent.copy(centerPt);
    }

    tmpU.subVectors(p, tmpParent);
    const postH = Math.max(0.38, Math.min(0.76, tmpU.length()));
    if (tmpU.lengthSq() > 1e-5) tmpU.normalize();
    else tmpU.set(1, 0, 0);

    tmpN.set(0, 0, 1);
    tmpT.crossVectors(tmpU, tmpN).normalize();

    tmpBasis.makeBasis(
      tmpT.multiplyScalar(stitchW * 1.12),
      tmpU.multiplyScalar(postH * 1.12),
      tmpN.multiplyScalar(gogNormalScale)
    );
    tmpBasis.setPosition(tmpParent);
    mesh.setMatrixAt(i, tmpBasis);

    applyStitchHighlightColor(
      tmpColor,
      nd.color || part.baseColor,
      hiColor,
      i,
      nd.round,
      effectiveHighlightRound,
      highlightStitchIndex,
      0.68
    );
    mesh.setColorAt(i, tmpColor);
  }

  mesh.instanceMatrix.needsUpdate = true;
  if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  mesh.computeBoundingSphere();
  group.add(mesh);

  // Slim sky-blue inner backing disc tucked strictly inside R1 so zero dark gaps show through the lens
  const backDisc = new THREE.Mesh(
    new THREE.CylinderGeometry(0.92, 0.92, 0.16, 20),
    new THREE.MeshStandardMaterial({ color: part.baseColor, roughness: 0.90 })
  );
  backDisc.rotation.x = Math.PI * 0.5;
  // Cylinder local axis is Y (depth after rotateX), so oval height maps to local Z!
  backDisc.scale.set(0.96, 1.0, 0.68);
  backDisc.position.z = 0.04;
  group.add(backDisc);

  return group;
}

/**
 * Builds a fluffy, tight-center crocheted earmuff cup directly from its real pattern (`R1: 6x, R2: 6v` = 18 sts)
 * with ZERO hollow center donut hole (closed magic-ring center + gentle dome cup!).
 */
function buildCrochetedEarmuffCup(
  compiled: CompiledAccessoryPart,
  geomLib: StitchGeometryLibrary,
  yarnMaterial: THREE.MeshPhysicalMaterial,
  yarnStyle: YarnStyle,
  highlightRound = -1,
  highlightStitchIndex = -1,
  renderMode: AccessoryRenderMode = "yarn",
  showYellowHalo = true,
  slabRadius = 0.22,
  parentScale = 1.12,
  sideId?: string
): THREE.Group {
  const group = new THREE.Group();
  const { graph, part } = compiled;
  const nodes = graph.nodes;
  const totalR = graph.roundRanges.length;
  if (nodes.length === 0 || totalR === 0) return group;

  // Local +Z faces outward from the ear; outer R2 rim sits strictly at z = 0.00 (ZERO floating offset!)
  // Real R1: 6X, R2: 6V earmuff is a flat-to-gently-domed 2-round crocheted disc with NO cotton stuffing!
  const roundRadii: number[] = [];
  const roundZs: number[] = [];
  const maxRIdx = Math.max(1, totalR - 1);
  for (let r = 0; r < totalR; r++) {
    const rad = r === 0 ? 0.52 : 0.52 + r * 0.62;
    const z = ((maxRIdx - r) / maxRIdx) * 0.16;
    roundRadii.push(rad);
    roundZs.push(z);
  }

  const nodePos = new Array<THREE.Vector3>(nodes.length);
  for (let r = 0; r < totalR; r++) {
    const rg = graph.roundRanges[r];
    const rad = roundRadii[r];
    const z = roundZs[r];
    for (let k = 0; k < rg.count; k++) {
      const theta = (k / rg.count) * Math.PI * 2 + r * 0.28;
      nodePos[rg.start + k] = new THREE.Vector3(Math.cos(theta) * rad, Math.sin(theta) * rad, z);
    }
  }

  const effectiveHighlightRound =
    highlightRound >= 0
      ? highlightRound
      : highlightStitchIndex >= 0 && highlightStitchIndex < nodes.length
      ? nodes[highlightStitchIndex].round
      : -1;

  const localEarSlab = slabRadius / Math.max(0.1, parentScale);

  if (renderMode === "skeleton") {
    const skel = buildGraphSkeletonLines(graph, nodePos);
    skel.name = "earmuffs-skeleton";
    group.add(skel);
    if (showYellowHalo) {
      const halo = buildYellowHaloShellMesh(graph, packNodePositions(nodePos), localEarSlab);
      halo.name = "earmuffs-yellow-halo";
      attachNonBlockingYellowHalo(group, halo);
    }
    return group;
  }

  if (renderMode === "knit-mesh") {
    const knitMesh = buildSolidKnitClothMesh({
      graph,
      positions: packNodePositions(nodePos),
      yarnStyle,
      slabRadius: localEarSlab,
      doubleSidedSolid: true,
      closeTopCap: true,
      closeBottomCap: false,
      selectedRound: effectiveHighlightRound,
      selectedStitchIndex: highlightStitchIndex,
      partId: sideId ?? part.id,
      stitchPartId: part.id
    });
    group.add(knitMesh);
    return group;
  }

  const scGeom = geomLib.getGeometry("sc", yarnStyle);
  const scThick = geomLib.getMeasuredThickness("sc", yarnStyle);
  const earNormalScale = computeClampedNormalScale(
    0.86,
    slabRadius,
    scThick.outer,
    scThick.inner,
    parentScale
  );
  const mesh = new THREE.InstancedMesh(scGeom, yarnMaterial, nodes.length);
  mesh.userData.stitchPartId = part.id;
  mesh.userData.slabRadius = slabRadius;
  mesh.castShadow = true;
  mesh.receiveShadow = true;

  const apex = new THREE.Vector3(0, 0, 0.22);
  const tmpT = new THREE.Vector3();
  const tmpU = new THREE.Vector3();
  const tmpN = new THREE.Vector3();
  const tmpParent = new THREE.Vector3();
  const tmpOut = new THREE.Vector3();
  const tmpBasis = new THREE.Matrix4();
  const tmpColor = new THREE.Color();
  const hiColor = new THREE.Color("#f08c46");

  for (let i = 0; i < nodes.length; i++) {
    const nd = nodes[i];
    const p = nodePos[i];
    const rg = graph.roundRanges[nd.round];
    const k = nd.indexInRound;
    const prevIdx = rg.start + ((k - 1 + rg.count) % rg.count);
    const nextIdx = rg.start + ((k + 1) % rg.count);

    tmpT.subVectors(nodePos[nextIdx], nodePos[prevIdx]);
    const chord = 2 * roundRadii[nd.round] * Math.sin(Math.PI / Math.max(3, rg.count));
    if (tmpT.lengthSq() > 1e-5) tmpT.normalize();
    else tmpT.set(1, 0, 0);

    if (nd.round === 0) {
      tmpParent.copy(apex);
    } else if (nd.parents.length > 0) {
      tmpParent.set(0, 0, 0);
      for (const pid of nd.parents) tmpParent.add(nodePos[pid]);
      tmpParent.divideScalar(nd.parents.length);
      if (nd.siblingCount > 1) {
        const shift = (nd.siblingIndex - (nd.siblingCount - 1) * 0.5) * 0.22 * chord;
        tmpParent.addScaledVector(tmpT, shift);
      }
    } else {
      tmpParent.copy(apex);
    }

    tmpU.subVectors(p, tmpParent);
    const postH = Math.max(0.42, Math.min(0.84, tmpU.length()));
    if (tmpU.lengthSq() > 1e-5) tmpU.normalize();
    else tmpU.set(1, 0, 0);

    tmpN.crossVectors(tmpT, tmpU);
    if (tmpN.lengthSq() < 1e-5) tmpN.set(0, 0, 1);
    else tmpN.normalize();
    tmpOut.set(p.x * 0.5, p.y * 0.5, 1.0);
    if (tmpN.dot(tmpOut) < 0) tmpN.negate();
    tmpT.crossVectors(tmpU, tmpN).normalize();

    tmpBasis.makeBasis(
      tmpT.multiplyScalar(chord * 1.24),
      tmpU.multiplyScalar(postH * 1.18),
      tmpN.multiplyScalar(earNormalScale)
    );
    tmpBasis.setPosition(tmpParent);
    mesh.setMatrixAt(i, tmpBasis);

    applyStitchHighlightColor(
      tmpColor,
      nd.color || part.baseColor,
      hiColor,
      i,
      nd.round,
      effectiveHighlightRound,
      highlightStitchIndex,
      0.72
    );
    mesh.setColorAt(i, tmpColor);
  }

  mesh.instanceMatrix.needsUpdate = true;
  if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  mesh.computeBoundingSphere();
  group.add(mesh);

  // No fake cotton sphere inside a flat 2-round crocheted earmuff!
  return group;
}

function tagPartTree(obj: THREE.Object3D, partId: string): void {
  obj.name = partId;
  obj.userData.partId = partId;
  obj.traverse((child) => {
    child.userData.partId = partId;
  });
}

export type BilateralSide = -1 | 1 | 0;

function createDefaultPartTransform(): PartTransform {
  return {
    offsetX: 0,
    offsetY: 0,
    offsetZ: 0,
    pitchDeg: 0,
    yawDeg: 0,
    rollDeg: 0,
    scale: 1,
    openDeg: 0
  };
}

function normalizePartTransform(tf: PartTransform): PartTransform {
  return {
    ...createDefaultPartTransform(),
    ...tf,
    yawDeg: tf.yawDeg ?? 0,
    rollDeg: tf.rollDeg ?? 0
  };
}

export function parsePartId(partId: string): { baseId: string; side: BilateralSide } {
  if (partId.length > 2 && partId.endsWith(":L")) {
    return { baseId: partId.slice(0, -2), side: -1 };
  }
  if (partId.length > 2 && partId.endsWith(":R")) {
    return { baseId: partId.slice(0, -2), side: 1 };
  }
  return { baseId: partId, side: 0 };
}

export function makeSidePartId(baseId: string, side: -1 | 1): string {
  const cleanBase = parsePartId(baseId).baseId;
  return `${cleanBase}:${side === -1 ? "L" : "R"}`;
}

export function isBilateralAccessory(partId: string): boolean {
  const { baseId } = parsePartId(partId);
  return baseId === "earmuffs" || baseId === "goggles" || baseId === "arms";
}

export function mirrorPartId(partId: string): string | null {
  const { baseId, side } = parsePartId(partId);
  if (side === 0 || !isBilateralAccessory(baseId)) return null;
  return makeSidePartId(baseId, side === -1 ? 1 : -1);
}

export function resolveSideTransform(
  partTransforms: Record<string, PartTransform> | undefined,
  baseId: string,
  side: -1 | 1
): PartTransform {
  const cleanBase = parsePartId(baseId).baseId;
  const sideId = makeSidePartId(cleanBase, side);
  const found = partTransforms?.[sideId] ?? partTransforms?.[cleanBase];
  return found ? normalizePartTransform(found) : createDefaultPartTransform();
}

export function applySymmetryTransform(
  transforms: Record<string, PartTransform>,
  editedId: string,
  nextTf: PartTransform,
  mirrorEnabled: boolean
): Record<string, PartTransform> {
  const normalized = normalizePartTransform(nextTf);
  const next: Record<string, PartTransform> = {
    ...transforms,
    [editedId]: { ...normalized }
  };
  if (mirrorEnabled) {
    const mirrorId = mirrorPartId(editedId);
    if (mirrorId) {
      next[mirrorId] = { ...normalized };
    }
  }
  return next;
}

export function centerAlignSymmetryPair(
  transforms: Record<string, PartTransform>,
  partId: string
): Record<string, PartTransform> {
  const { baseId, side } = parsePartId(partId);
  const mirrorId = mirrorPartId(partId);
  if (!mirrorId || side === 0) {
    return { ...transforms };
  }
  const sourceTf = resolveSideTransform(transforms, baseId, side);
  return {
    ...transforms,
    [partId]: { ...sourceTf },
    [mirrorId]: { ...sourceTf }
  };
}

const GOGGLE_ELEV = 0.96; // ~55° up from +Z -> sits right on the upper brow of the brown hood!
const GOGGLE_YAW_BASE = 0.46; // ~26° left/right azimuth

function computeGoggleLensPlacement(
  landmarks: SnowmanLandmarks,
  side: -1 | 1,
  tf?: PartTransform,
  surfacePoints?: Float32Array<ArrayBufferLike>,
  hoodVisible = true
): {
  pos: THREE.Vector3;
  normal: THREE.Vector3;
  surfRx: number;
  surfRy: number;
  surfRz: number;
  rSurf: number;
} {
  const { headCenter: hc, headRadius: hr, headTopY, neckY } = landmarks;
  const headHalfH = Math.max(hr * 0.78, (headTopY - neckY) * 0.50);
  const surfRx = hoodVisible ? hr + 0.42 : hr;
  const surfRy = hoodVisible ? headHalfH + 0.40 : headHalfH;
  const surfRz = hoodVisible ? hr + 0.42 : hr;
  const yaw = side * GOGGLE_YAW_BASE;
  const dx = Math.sin(yaw) * Math.cos(GOGGLE_ELEV);
  const dy = Math.sin(GOGGLE_ELEV);
  const dz = Math.cos(yaw) * Math.cos(GOGGLE_ELEV);
  const ox = tf?.offsetX ?? 0;
  const oy = tf?.offsetY ?? 0;
  const oz = tf?.offsetZ ?? 0;

  const fallbackR = 1 / Math.hypot(dx / surfRx, dy / surfRy, dz / surfRz);
  // Symmetrize live left/right samples so lenses seat flush on live hood/head stitches while staying strictly centered!
  let rSurf = fallbackR;
  if (surfacePoints && surfacePoints.length >= 3) {
    const absDx = Math.abs(dx);
    const rL = sampleSurfaceAlongDir(hc, new THREE.Vector3(-absDx, dy, dz), surfacePoints, fallbackR);
    const rR = sampleSurfaceAlongDir(hc, new THREE.Vector3(absDx, dy, dz), surfacePoints, fallbackR);
    rSurf = 0.5 * (rL + rR);
  }
  const rMount = rSurf + 0.14;

  return {
    pos: new THREE.Vector3(
      hc.x + dx * rMount + side * ox,
      hc.y + dy * rMount + oy,
      hc.z + dz * rMount + oz
    ),
    normal: new THREE.Vector3(dx / surfRx, dy / surfRy, dz / surfRz).normalize(),
    surfRx,
    surfRy,
    surfRz,
    rSurf
  };
}

/**
 * Returns the world-space gizmo anchor pivot for any snowman accessory part.
 * Supports bilateral side-specific IDs (`"earmuffs:L"`, `"earmuffs:R"`, `"goggles:L"`, `"goggles:R"`,
 * `"arms:L"`, `"arms:R"`) with base IDs falling back to right side (`+1`) for backwards compatibility.
 */
export function getAccessoryAnchorPosition(
  partId: string,
  landmarks: SnowmanLandmarks,
  tf?: PartTransform
): THREE.Vector3 {
  const { baseId, side } = parsePartId(partId);
  const effectiveSide: -1 | 1 = side === -1 ? -1 : 1;
  const ox = tf?.offsetX ?? 0;
  const oy = tf?.offsetY ?? 0;
  const oz = tf?.offsetZ ?? 0;
  const { headCenter: hc, headRadius: hr, headTopY, neckY, neckRadius: nr, bellyCenter: bc, bellyRadius: br } =
    landmarks;
  const headHalfH = Math.max(hr * 0.78, (headTopY - neckY) * 0.50);

  switch (baseId) {
    case "hood":
      return new THREE.Vector3(hc.x + ox, hc.y + headHalfH * 0.72 + oy, hc.z - hr * 0.18 + oz);
    case "nose":
      return new THREE.Vector3(hc.x + ox, hc.y - hr * 0.08 + oy, hc.z + hr + 0.36 + oz);
    case "earmuffs":
      return new THREE.Vector3(
        hc.x + effectiveSide * (hr + 0.72 + ox),
        hc.y - hr * 0.02 + oy,
        hc.z + hr * 0.06 + oz
      );
    case "goggles":
      return computeGoggleLensPlacement(landmarks, effectiveSide, tf).pos;
    case "arms":
      return new THREE.Vector3(
        bc.x + effectiveSide * (br * 0.74 + 1.05 + ox),
        neckY - 1.05 + oy,
        bc.z + br * 0.22 + oz
      );
    case "finishing":
      return new THREE.Vector3(hc.x + ox, neckY + oy, hc.z + nr + 0.55 + oz);
    default:
      return new THREE.Vector3(hc.x + ox, hc.y + oy, hc.z + oz);
  }
}

/**
 * Builds the complete dynamic 3D accessory group for all visible crocheted parts + finishing details.
 */
export function buildSnowmanAssemblySceneGroup(
  compiledParts: CompiledAccessoryPart[],
  visiblePartIds: Set<string>,
  showFinishing: boolean,
  landmarks: SnowmanLandmarks,
  geomLib: StitchGeometryLibrary,
  yarnMaterial: THREE.MeshPhysicalMaterial,
  woodMaterial: THREE.MeshStandardMaterial,
  yarnStyle: YarnStyle,
  liveHoodPos?: Float32Array<ArrayBufferLike>,
  highlightPartId?: string,
  highlightRound = -1,
  partTransforms: Record<string, PartTransform> = {},
  includeLegacyFace = false,
  highlightStitchIndex = -1,
  liveBodyPos?: Float32Array<ArrayBufferLike>,
  liveBodyGraph?: TopologyGraph,
  skeletonModeOrOptions: boolean | SnowmanAssemblyRenderOptions = false
): THREE.Group {
  const root = new THREE.Group();
  const { renderMode, showYellowHalo, yarnPlumpness, selectedStitch } =
    resolveAssemblyRenderOptions(skeletonModeOrOptions);
  const skeletonMode = renderMode === "skeleton";
  const effectiveHighlightPartId = selectedStitch ? selectedStitch.partId : highlightPartId;
  const effectiveHighlightStitchIndex = selectedStitch
    ? selectedStitch.nodeId
    : highlightStitchIndex;

  const { headCenter: hc, headRadius: hr } = landmarks;
  const getTf = (id: string): PartTransform =>
    partTransforms[id] ? normalizePartTransform(partTransforms[id]) : createDefaultPartTransform();
  const isSideVisible = (baseId: string, side: -1 | 1): boolean =>
    visiblePartIds.has(baseId) || visiblePartIds.has(makeSidePartId(baseId, side));
  const matchesHighlightPart = (baseId: string): boolean =>
    Boolean(effectiveHighlightPartId) &&
    (effectiveHighlightPartId === baseId ||
      parsePartId(effectiveHighlightPartId!).baseId === baseId);
  const resolveHighlight = (baseId: string): number =>
    matchesHighlightPart(baseId) ? highlightRound : -1;
  const resolveHighlightStitch = (baseId: string): number =>
    matchesHighlightPart(baseId) && effectiveHighlightStitchIndex >= 0
      ? effectiveHighlightStitchIndex
      : -1;

  // Unified Red-Core + Yellow-Halo Layer Thickness Profile & Generic Multi-Layer CollisionShell!
  const profile = computeLayerThicknessProfile(yarnPlumpness);
  const bodyYarnOut = profile.body;
  const hoodYarnOut = profile.hood;
  const hoodVisibleGlobal = visiblePartIds.has("hood");
  const hoodCompiled = compiledParts.find((c) => c.part.mount === "snowman-hood");

  root.userData.renderMode = renderMode;
  root.userData.thicknessProfile = profile;

  let bodyShell: CollisionShell | undefined;
  let dressedShell: CollisionShell | undefined;
  let bodySdf: VoxelSDF | null = null;
  let dressedSdf: VoxelSDF | null = null;
  if (liveBodyGraph && liveBodyPos && liveBodyPos.length >= liveBodyGraph.nodes.length * 3) {
    const bodyLayer: ShellLayerInput = {
      label: "body",
      graph: liveBodyGraph,
      positions: liveBodyPos,
      outerThickness: bodyYarnOut,
      closedEndCaps: true
    };
    bodySdf = buildClothVoxelSDF([bodyLayer]);
    bodyShell = bodySdf?.shell ?? buildCollisionShell([bodyLayer]);
    if (
      hoodVisibleGlobal &&
      hoodCompiled &&
      liveHoodPos &&
      liveHoodPos.length >= hoodCompiled.graph.nodes.length * 3
    ) {
      dressedSdf = buildClothVoxelSDF([
        bodyLayer,
        {
          label: "hood",
          graph: hoodCompiled.graph,
          positions: liveHoodPos,
          outerThickness: hoodYarnOut,
          closedEndCaps: false
        }
      ]);
      dressedShell = dressedSdf?.shell ?? buildCollisionShell([
        bodyLayer,
        {
          label: "hood",
          graph: hoodCompiled.graph,
          positions: liveHoodPos,
          outerThickness: hoodYarnOut,
          closedEndCaps: false
        }
      ]);
    } else {
      dressedSdf = bodySdf;
      dressedShell = bodyShell;
    }
  }
  root.userData.bodyShell = bodyShell;
  root.userData.dressedShell = dressedShell;

  for (const cp of compiledParts) {
    const isBilateral = isBilateralAccessory(cp.part.id);
    if (
      !visiblePartIds.has(cp.part.id) &&
      (!isBilateral ||
        (!visiblePartIds.has(makeSidePartId(cp.part.id, -1)) &&
          !visiblePartIds.has(makeSidePartId(cp.part.id, 1))))
    ) {
      continue;
    }

    switch (cp.part.mount) {
      case "snowman-hood": {
        const tf = getTf(cp.part.id);
        const yawRad = ((tf.yawDeg ?? 0) * Math.PI) / 180;
        const rollRad = ((tf.rollDeg ?? 0) * Math.PI) / 180;
        const partHi = resolveHighlight(cp.part.id);
        const partStitchHi = resolveHighlightStitch(cp.part.id);
        const hoodGroup = buildAviatorHoodGroup(
          cp,
          landmarks,
          geomLib,
          yarnMaterial,
          yarnStyle,
          liveHoodPos,
          partHi,
          partStitchHi,
          renderMode,
          showYellowHalo,
          profile.hood
        );
        if (yawRad !== 0 || rollRad !== 0) {
          const hoodPivot = new THREE.Group();
          hoodPivot.position.copy(hc);
          hoodGroup.position.set(-hc.x, -hc.y, -hc.z);
          hoodPivot.add(hoodGroup);
          hoodPivot.rotation.set(0, yawRad, rollRad);
          tagPartTree(hoodPivot, cp.part.id);
          root.add(hoodPivot);
        } else {
          tagPartTree(hoodGroup, cp.part.id);
          root.add(hoodGroup);
        }
        break;
      }

      case "snowman-nose": {
        const tf = getTf(cp.part.id);
        const pitchRad = (tf.pitchDeg * Math.PI) / 180;
        const yawRad = ((tf.yawDeg ?? 0) * Math.PI) / 180;
        const rollRad = ((tf.rollDeg ?? 0) * Math.PI) / 180;
        const sc = Math.max(0.55, Math.min(1.6, tf.scale || 1));
        const partHi = resolveHighlight(cp.part.id);
        const partStitchHi = resolveHighlightStitch(cp.part.id);
        const noseSlab = Math.min(profile.nose, computePartYarnSlab(cp.part.yarnScale, yarnPlumpness)) * sc;
        const noseGroup = buildCrochetedCarrotNoseGroup(
          cp,
          geomLib,
          yarnMaterial,
          yarnStyle,
          partHi,
          partStitchHi,
          renderMode,
          showYellowHalo,
          noseSlab,
          sc
        );
        const noseDir = new THREE.Vector3(0, -0.08, 1).normalize();
        const approxNosePos = hc.clone().addScaledVector(noseDir, hr + bodyYarnOut + 0.16);
        const seat = bodySdf?.seatFlush(approxNosePos, 0.03) ?? bodyShell?.seatRigidPart(approxNosePos, 0.02, 0.04);
        if (seat) {
          noseGroup.position.set(
            seat.position.x + tf.offsetX,
            seat.position.y + tf.offsetY,
            seat.position.z + tf.offsetZ
          );
        } else {
          const rFace = sampleSurfaceAlongDir(hc, noseDir, liveBodyPos, hr);
          const rNoseMount = rFace + 0.04;
          noseGroup.position.set(
            hc.x + tf.offsetX,
            hc.y + noseDir.y * rNoseMount + tf.offsetY,
            hc.z + noseDir.z * rNoseMount + tf.offsetZ
          );
        }
        noseGroup.rotation.set(-0.06 + pitchRad, yawRad, rollRad);
        noseGroup.scale.setScalar(sc);
        tagPartTree(noseGroup, cp.part.id);
        root.add(noseGroup);
        break;
      }

      case "snowman-earmuffs": {
        const partHi = resolveHighlight(cp.part.id);
        const partStitchHi = resolveHighlightStitch(cp.part.id);
        const hoodVisible = visiblePartIds.has("hood");

        let earMountHalfX: number;
        let earBaseY = hc.y - hr * 0.02;
        let earBaseZ = hc.z + hr * 0.06;
        let earNormX = 0;
        let earNormY = 0;
        let earNormZ = 0;
        let hasShellEar = false;

        if (dressedShell) {
          const approxR = hr + (hoodVisible ? 0.42 + hoodYarnOut : bodyYarnOut) + 0.25;
          const approxL = new THREE.Vector3(hc.x - approxR, earBaseY, earBaseZ);
          const approxRVec = new THREE.Vector3(hc.x + approxR, earBaseY, earBaseZ);
          // Account for double-sided cloth back-face thickness in knit-mesh mode so the earmuff back
          // kisses the hood's outer cotton cleanly instead of slicing halfway behind the hood!
          const earEmbed = renderMode === "knit-mesh" ? -0.58 * profile.earmuff : -0.01;
          const seatL = dressedSdf?.seatFlush(approxL, earEmbed) ?? dressedShell.seatRigidPart(approxL, Math.max(0.02, -earEmbed), 0.01);
          const seatR = dressedSdf?.seatFlush(approxRVec, earEmbed) ?? dressedShell.seatRigidPart(approxRVec, Math.max(0.02, -earEmbed), 0.01);
          if (seatL && seatR) {
            earMountHalfX =
              0.5 * (Math.abs(seatL.position.x - hc.x) + Math.abs(seatR.position.x - hc.x));
            earBaseY = 0.5 * (seatL.position.y + seatR.position.y);
            earBaseZ = 0.5 * (seatL.position.z + seatR.position.z);
            earNormX = 0.5 * (Math.abs(seatL.normal.x) + Math.abs(seatR.normal.x));
            earNormY = 0.5 * (seatL.normal.y + seatR.normal.y);
            earNormZ = 0.5 * (seatL.normal.z + seatR.normal.z);
            hasShellEar = true;
          } else {
            earMountHalfX = (hoodVisible ? hr + 0.42 + hoodYarnOut : hr + bodyYarnOut) + 0.02;
          }
        } else {
          const earSurfacePts =
            hoodVisible && liveHoodPos && liveHoodPos.length >= 3 ? liveHoodPos : liveBodyPos;
          const earFallbackR = hoodVisible ? hr + 0.42 : hr;
          const rEarL = sampleSurfaceAlongDir(hc, new THREE.Vector3(-1, -0.02, 0.08), earSurfacePts, earFallbackR);
          const rEarR = sampleSurfaceAlongDir(hc, new THREE.Vector3(1, -0.02, 0.08), earSurfacePts, earFallbackR);
          earMountHalfX = 0.5 * (rEarL + rEarR) + 0.14;
        }

        for (const side of [-1, 1] as const) {
          if (!isSideVisible(cp.part.id, side)) continue;
          const sideId = makeSidePartId(cp.part.id, side);
          const sideTf = resolveSideTransform(partTransforms, cp.part.id, side);
          const pitchRad = (sideTf.pitchDeg * Math.PI) / 180;
          const yawRad = ((sideTf.yawDeg ?? 0) * Math.PI) / 180;
          const rollRad = ((sideTf.rollDeg ?? 0) * Math.PI) / 180;
          const sc = Math.max(0.55, Math.min(1.6, sideTf.scale || 1));

          const earGroup = buildCrochetedEarmuffCup(
            cp,
            geomLib,
            yarnMaterial,
            yarnStyle,
            partHi,
            partStitchHi,
            renderMode,
            showYellowHalo,
            profile.earmuff * sc,
            sc * 1.12,
            sideId
          );
          earGroup.position.set(
            hc.x + side * (earMountHalfX + sideTf.offsetX),
            earBaseY + sideTf.offsetY,
            earBaseZ + sideTf.offsetZ
          );
          if (hasShellEar) {
            // Align local +Z directly along live shell normal so the crocheted R2 rim hugs the curved hood 360° around!
            const earNormal = new THREE.Vector3(side * earNormX, earNormY, earNormZ).normalize();
            earGroup.lookAt(
              earGroup.position.x + earNormal.x * 10,
              earGroup.position.y + earNormal.y * 10,
              earGroup.position.z + earNormal.z * 10
            );
            if (pitchRad !== 0 || yawRad !== 0 || rollRad !== 0) {
              const userQuat = new THREE.Quaternion().setFromEuler(
                new THREE.Euler(pitchRad, side * yawRad, side * rollRad, "XZY")
              );
              earGroup.quaternion.premultiply(userQuat);
            }
          } else {
            // XZY order (M = Rx * Rz * Ry): Ry mounts cup outward & swings forward/back along cheeks (green Y),
            // Rz tilts cup up/down outward symmetrically (blue Z), Rx spins cleanly around X (red X).
            earGroup.rotation.order = "XZY";
            earGroup.rotation.y = side * (Math.PI * 0.5 - 0.12 + yawRad);
            earGroup.rotation.z = side * rollRad;
            earGroup.rotation.x = pitchRad;
          }
          earGroup.scale.setScalar(sc * 1.12);
          tagPartTree(earGroup, sideId);
          root.add(earGroup);
        }
        break;
      }

      case "snowman-goggles": {
        let leftCenter: THREE.Vector3 | null = null;
        let rightCenter: THREE.Vector3 | null = null;
        let leftTf: PartTransform | null = null;
        let rightTf: PartTransform | null = null;
        let surfRy = 0;
        let surfRz = 0;
        const partHi = resolveHighlight(cp.part.id);
        const partStitchHi = resolveHighlightStitch(cp.part.id);
        const hoodVisible = visiblePartIds.has("hood");
        const goggleSurfacePts =
          hoodVisible && liveHoodPos && liveHoodPos.length >= 3 ? liveHoodPos : liveBodyPos;

        // Precompute symmetric CollisionShell seat for left & right goggle lenses when available
        let shellGogHalfX = 0;
        let shellGogY = 0;
        let shellGogZ = 0;
        let shellGogNormX = 0;
        let shellGogNormY = 0;
        let shellGogNormZ = 0;
        let hasShellGog = false;

        if (dressedShell) {
          const baseL = computeGoggleLensPlacement(landmarks, -1, undefined, goggleSurfacePts, hoodVisible);
          const baseR = computeGoggleLensPlacement(landmarks, 1, undefined, goggleSurfacePts, hoodVisible);
          surfRy = baseR.surfRy;
          surfRz = baseR.surfRz;
          const probeBump = (hoodVisible ? hoodYarnOut : bodyYarnOut) + 0.35;
          const approxL = baseL.pos.clone().addScaledVector(baseL.normal, probeBump);
          const approxR = baseR.pos.clone().addScaledVector(baseR.normal, probeBump);
          const gogEmbed = renderMode === "knit-mesh" ? -0.56 * profile.goggle : 0.01;
          const seatL = dressedSdf?.seatFlush(approxL, gogEmbed) ?? dressedShell.seatRigidPart(approxL, Math.max(0.02, -gogEmbed), 0.02);
          const seatR = dressedSdf?.seatFlush(approxR, gogEmbed) ?? dressedShell.seatRigidPart(approxR, Math.max(0.02, -gogEmbed), 0.02);
          if (seatL && seatR) {
            shellGogHalfX =
              0.5 * (Math.abs(seatL.position.x - hc.x) + Math.abs(seatR.position.x - hc.x));
            shellGogY = 0.5 * (seatL.position.y + seatR.position.y);
            shellGogZ = 0.5 * (seatL.position.z + seatR.position.z);
            shellGogNormX = 0.5 * (Math.abs(seatL.normal.x) + Math.abs(seatR.normal.x));
            shellGogNormY = 0.5 * (seatL.normal.y + seatR.normal.y);
            shellGogNormZ = 0.5 * (seatL.normal.z + seatR.normal.z);
            hasShellGog = true;
          }
        }

        for (const side of [-1, 1] as const) {
          if (!isSideVisible(cp.part.id, side)) continue;
          const sideId = makeSidePartId(cp.part.id, side);
          const sideTf = resolveSideTransform(partTransforms, cp.part.id, side);
          const pitchRad = (sideTf.pitchDeg * Math.PI) / 180;
          const yawRad = ((sideTf.yawDeg ?? 0) * Math.PI) / 180;
          const rollRad = ((sideTf.rollDeg ?? 0) * Math.PI) / 180;
          const sc = Math.max(0.55, Math.min(1.6, sideTf.scale || 1));

          let pos: THREE.Vector3;
          let normal: THREE.Vector3;
          if (hasShellGog) {
            pos = new THREE.Vector3(
              hc.x + side * (shellGogHalfX + sideTf.offsetX),
              shellGogY + sideTf.offsetY,
              shellGogZ + sideTf.offsetZ
            );
            normal = new THREE.Vector3(side * shellGogNormX, shellGogNormY, shellGogNormZ).normalize();
          } else {
            const placement = computeGoggleLensPlacement(
              landmarks,
              side,
              sideTf,
              goggleSurfacePts,
              hoodVisible
            );
            surfRy = placement.surfRy;
            surfRz = placement.surfRz;
            pos = placement.pos;
            normal = placement.normal;
          }

          const lensWrap = buildCrochetedGoggleLens(
            cp,
            geomLib,
            yarnMaterial,
            yarnStyle,
            partHi,
            partStitchHi,
            renderMode,
            showYellowHalo,
            profile.goggle * sc,
            sc * 0.92,
            sideId
          );
          lensWrap.position.copy(pos);
          // Orient lens +Z outward along the exact curved shell normal so the backing hugs flush!
          lensWrap.lookAt(
            pos.x + normal.x * 10,
            pos.y + normal.y * 10,
            pos.z + normal.z * 10
          );
          if (pitchRad !== 0) lensWrap.rotateX(pitchRad);
          if (yawRad !== 0) lensWrap.rotateY(side * yawRad);
          if (rollRad !== 0) lensWrap.rotateZ(side * rollRad);
          lensWrap.scale.setScalar(sc * 0.92);
          tagPartTree(lensWrap, sideId);
          root.add(lensWrap);

          if (side === -1) {
            leftCenter = pos.clone();
            leftTf = sideTf;
          } else {
            rightCenter = pos.clone();
            rightTf = sideTf;
          }
        }

        // Real 2ch coffee-brown nose bridge curving snugly along the forehead hood between both live lenses.
        // Kept as a non-blocking direct child (no userData.partId) so clicking left/right lenses selects
        // "goggles:L" / "goggles:R" cleanly without intercepting selection!
        if (leftCenter && rightCenter && leftTf && rightTf) {
          const avgScale =
            0.5 *
            (Math.max(0.55, Math.min(1.6, leftTf.scale || 1)) +
              Math.max(0.55, Math.min(1.6, rightTf.scale || 1)));
          let midPt: THREE.Vector3;
          if (dressedShell) {
            midPt = new THREE.Vector3(
              0.5 * (leftCenter.x + rightCenter.x),
              0.5 * (leftCenter.y + rightCenter.y),
              0.5 * (leftCenter.z + rightCenter.z)
            );
            const proj = dressedShell.projectOutside(midPt, 0.12 * avgScale, 0.02);
            if (proj && proj.penetrated) midPt.copy(proj.point);
          } else {
            const midDir = new THREE.Vector3(0, Math.sin(GOGGLE_ELEV), Math.cos(GOGGLE_ELEV));
            const fallbackMidR = 1 / Math.hypot(midDir.y / surfRy, midDir.z / surfRz);
            const rMidSurf = sampleSurfaceAlongDir(hc, midDir, goggleSurfacePts, fallbackMidR);
            const rMidMount = rMidSurf + 0.16;
            midPt = new THREE.Vector3(
              0.5 * (leftCenter.x + rightCenter.x),
              hc.y + midDir.y * rMidMount + 0.5 * (leftTf.offsetY + rightTf.offsetY),
              hc.z + midDir.z * rMidMount + 0.5 * (leftTf.offsetZ + rightTf.offsetZ)
            );
          }
          const leftAnchor = leftCenter.clone().lerp(midPt, 0.45);
          const rightAnchor = rightCenter.clone().lerp(midPt, 0.45);
          if (skeletonMode) {
            const bridgeWire = buildWireSegments([
              [leftAnchor, midPt, SKELETON_STRAP_COLOR],
              [midPt, rightAnchor, SKELETON_STRAP_COLOR]
            ]);
            bridgeWire.name = `${cp.part.id}:bridge`;
            bridgeWire.userData.bridgeOf = cp.part.id;
            root.add(bridgeWire);
          } else {
            const cocoaMat = yarnMaterial.clone();
            cocoaMat.color.set(cp.part.secondaryColor ?? "#5c4033");
            const bridgeMesh = makeTubeStrand(
              [leftAnchor, midPt, rightAnchor],
              0.18 * avgScale,
              cocoaMat,
              8,
              6
            );
            bridgeMesh.name = `${cp.part.id}:bridge`;
            bridgeMesh.userData.bridgeOf = cp.part.id;
            root.add(bridgeMesh);
          }
        }
        break;
      }

      case "snowman-arms": {
        for (const side of [-1, 1] as const) {
          if (!isSideVisible(cp.part.id, side)) continue;
          const sideId = makeSidePartId(cp.part.id, side);
          const sideTf = resolveSideTransform(partTransforms, cp.part.id, side);
          const pitchRad = (sideTf.pitchDeg * Math.PI) / 180;
          const yawRad = ((sideTf.yawDeg ?? 0) * Math.PI) / 180;
          const rollRad = ((sideTf.rollDeg ?? 0) * Math.PI) / 180;

          // Build resting physics arm at shoulder (zero pitch in physics so 3-axis XYZ pivot drives clean 1:1 shoulder rotation)
          const armRenderOpts: AccessoryPhysicsRenderOptions = {
            renderMode,
            showYellowHalo,
            yarnPlumpness
          };
          const armGroup = buildPhysicsTwigArmGroup(
            side,
            cp.part.baseColor,
            landmarks,
            { ...sideTf, pitchDeg: 0 },
            geomLib,
            yarnMaterial,
            yarnStyle,
            bodyShell,
            dressedShell,
            armRenderOpts
          );
          const sol = armGroup.userData.solution as { stem: THREE.Vector3[] } | undefined;
          const shoulder = sol?.stem[0]
            ? sol.stem[0].clone()
            : new THREE.Vector3(
                landmarks.bellyCenter.x + side * (landmarks.bellyRadius * 0.92 + sideTf.offsetX),
                landmarks.neckY - 1.15 + sideTf.offsetY,
                landmarks.bellyCenter.z + landmarks.bellyRadius * 0.24 + sideTf.offsetZ
              );

          const armPivot = new THREE.Group();
          armPivot.position.copy(shoulder);
          armGroup.position.set(-shoulder.x, -shoulder.y, -shoulder.z);
          armPivot.add(armGroup);
          armPivot.rotation.set(pitchRad, side * yawRad, side * rollRad);
          armPivot.userData.solution = armGroup.userData.solution;
          armPivot.userData.shoulder = shoulder.clone();
          armPivot.userData.baseColor = cp.part.baseColor;
          armPivot.userData.side = side;
          tagPartTree(armPivot, sideId);
          root.add(armPivot);
        }
        break;
      }
    }
  }

  if (showFinishing) {
    // Only wrap scarf outside the aviator hood when the hood is actually visible!
    const scarfHoodPos = hoodVisibleGlobal ? liveHoodPos : undefined;
    const finRenderOpts: SnowmanAssemblyRenderOptions = {
      renderMode,
      showYellowHalo,
      yarnPlumpness,
      selectedStitch
    };
    const finGroup = buildSnowmanFinishingGroup(
      landmarks,
      yarnMaterial,
      woodMaterial,
      getTf("finishing"),
      includeLegacyFace,
      geomLib,
      yarnStyle,
      liveBodyPos,
      scarfHoodPos,
      bodyShell,
      dressedShell,
      finRenderOpts
    );
    tagPartTree(finGroup, "finishing");
    root.add(finGroup);
  }

  return root;
}
