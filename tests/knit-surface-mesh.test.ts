import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { parsePattern } from "../src/core/parser";
import { PATTERN_PRESETS } from "../src/core/presets";
import { buildTopology } from "../src/core/topology";
import type { TopologyGraph } from "../src/core/types";
import { validateParsedPattern } from "../src/core/validator";
import { solveNeckScarfPhysics } from "../src/physics/scarf-arms-physics";
import { YarnPhysicsSolver } from "../src/physics/solver";
import {
  buildContinuousKnitSurface,
  buildScarfKnitBandMesh,
  buildYellowHaloShellMesh,
  clampStitchNormalScale,
  computeLayerThicknessProfile,
  createKnitStitchTextures,
  minLayerSeparation
} from "../src/render/knit-surface-mesh";
import { extractSnowmanLandmarks } from "../src/render/snowman-assembly";
import { createStitchGeometryLibrary } from "../src/render/stitch-geometry";
import { computeBlushTintMap, createDefaultSnowmanCraft } from "../src/render/surface-craft";

function disposeMesh(mesh: THREE.Mesh): void {
  mesh.geometry.dispose();
  if (Array.isArray(mesh.material)) {
    for (const m of mesh.material) m.dispose();
  } else {
    mesh.material.dispose();
  }
}

function assertValidKnitMesh(mesh: THREE.Mesh, graph: TopologyGraph): void {
  const posAttr = mesh.geometry.getAttribute("position") as THREE.BufferAttribute;
  const normAttr = mesh.geometry.getAttribute("normal") as THREE.BufferAttribute;
  const uvAttr = mesh.geometry.getAttribute("uv") as THREE.BufferAttribute;
  const colAttr = mesh.geometry.getAttribute("color") as THREE.BufferAttribute;

  expect(posAttr).toBeDefined();
  expect(normAttr).toBeDefined();
  expect(uvAttr).toBeDefined();
  expect(colAttr).toBeDefined();

  expect(posAttr.count).toBeGreaterThan(0);
  expect(posAttr.count % 3).toBe(0);
  expect(normAttr.count).toBe(posAttr.count);
  expect(uvAttr.count).toBe(posAttr.count);
  expect(colAttr.count).toBe(posAttr.count);

  for (let i = 0; i < posAttr.count; i++) {
    const px = posAttr.getX(i);
    const py = posAttr.getY(i);
    const pz = posAttr.getZ(i);
    expect(Number.isFinite(px)).toBe(true);
    expect(Number.isFinite(py)).toBe(true);
    expect(Number.isFinite(pz)).toBe(true);

    const nx = normAttr.getX(i);
    const ny = normAttr.getY(i);
    const nz = normAttr.getZ(i);
    expect(Number.isFinite(nx)).toBe(true);
    expect(Number.isFinite(ny)).toBe(true);
    expect(Number.isFinite(nz)).toBe(true);
    expect(Math.hypot(nx, ny, nz)).toBeCloseTo(1, 3);

    const u = uvAttr.getX(i);
    const v = uvAttr.getY(i);
    expect(Number.isFinite(u)).toBe(true);
    expect(Number.isFinite(v)).toBe(true);
    expect(u).toBeGreaterThanOrEqual(0);
    expect(u).toBeLessThanOrEqual(1);
    expect(v).toBeGreaterThanOrEqual(0);
    expect(v).toBeLessThanOrEqual(1);

    const r = colAttr.getX(i);
    const g = colAttr.getY(i);
    const b = colAttr.getZ(i);
    expect(Number.isFinite(r)).toBe(true);
    expect(Number.isFinite(g)).toBe(true);
    expect(Number.isFinite(b)).toBe(true);
  }

  const triCount = posAttr.count / 3;
  const triToNodeId = mesh.userData.triToNodeId as Int32Array;
  expect(triToNodeId).toBeInstanceOf(Int32Array);
  expect(triToNodeId.length).toBe(triCount);

  for (let t = 0; t < triCount; t++) {
    const nid = triToNodeId[t];
    expect(Number.isInteger(nid)).toBe(true);
    expect(nid).toBeGreaterThanOrEqual(0);
    expect(nid).toBeLessThan(graph.nodes.length);
  }
}

describe("Shared Layer Thickness Registry (Red-Core / Yellow-Halo)", () => {
  it("computes positive LayerThicknessProfile clamped cleanly across yarnPlumpness range", () => {
    const thin = computeLayerThicknessProfile(0.5); // clamped to 0.75
    const mid = computeLayerThicknessProfile(1.0);
    const plush = computeLayerThicknessProfile(2.2); // clamped to 1.5

    expect(thin.body).toBeCloseTo(0.28 * 0.75, 6);
    expect(thin.hood).toBeCloseTo(0.24 * 0.75, 6);
    expect(thin.scarf).toBeCloseTo(0.22 * 0.75, 6);
    expect(thin.earmuff).toBeCloseTo(0.22 * 0.75, 6);
    expect(thin.goggle).toBeCloseTo(0.20 * 0.75, 6);
    expect(thin.nose).toBeCloseTo(0.16 * 0.75, 6);
    expect(thin.arm).toBeCloseTo(0.16 * 0.75, 6);

    expect(mid.body).toBeCloseTo(0.28, 6);
    expect(mid.hood).toBeCloseTo(0.24, 6);
    expect(mid.scarf).toBeCloseTo(0.22, 6);
    expect(mid.earmuff).toBeCloseTo(0.22, 6);
    expect(mid.goggle).toBeCloseTo(0.20, 6);
    expect(mid.nose).toBeCloseTo(0.16, 6);
    expect(mid.arm).toBeCloseTo(0.16, 6);

    expect(plush.body).toBeCloseTo(0.28 * 1.5, 6);
    expect(plush.nose).toBeCloseTo(0.16 * 1.5, 6);

    // Every layer has strictly positive slab thickness even at minimum plumpness
    for (const val of Object.values(thin)) {
      expect(val).toBeGreaterThan(0.1);
    }
  });

  it("clamps stitch normalScale so rendered peaks stay strictly inside slabRadius (clamp * measuredOuter <= slabRadius + 1e-6)", () => {
    const lib = createStitchGeometryLibrary();
    try {
      const scYuOuter = lib.getMeasuredThickness("sc", "yu").outer;
      const scYoOuter = lib.getMeasuredThickness("sc", "yo").outer;
      const profile = computeLayerThicknessProfile(1.0);

      for (const slabRadius of Object.values(profile)) {
        const sYu = clampStitchNormalScale(slabRadius, scYuOuter);
        const sYo = clampStitchNormalScale(slabRadius, scYoOuter);
        expect(sYu).toBeGreaterThanOrEqual(0.28);
        expect(sYu).toBeLessThanOrEqual(1.0);
        expect(sYu * scYuOuter).toBeLessThanOrEqual(slabRadius + 1e-6);

        expect(sYo).toBeGreaterThanOrEqual(0.28);
        expect(sYo).toBeLessThanOrEqual(1.0);
        expect(sYo * scYoOuter).toBeLessThanOrEqual(slabRadius + 1e-6);
      }

      // Upper cap at 1.0 when measured outer is already smaller than slabRadius
      expect(clampStitchNormalScale(0.45, 0.25)).toBe(1.0);
      // Lower floor at 0.28 when target slab is tiny relative to outer
      expect(clampStitchNormalScale(0.05, 0.50)).toBe(0.28);
    } finally {
      lib.dispose();
    }
  });

  it("computes minLayerSeparation as rA + rB - pressEps with 0.05 floor", () => {
    const profile = computeLayerThicknessProfile(1.06);
    expect(minLayerSeparation(profile.body, profile.hood)).toBeCloseTo(
      profile.body + profile.hood - 0.02,
      6
    );
    expect(minLayerSeparation(profile.body, profile.scarf, 0.03)).toBeCloseTo(
      profile.body + profile.scarf - 0.03,
      6
    );
    expect(minLayerSeparation(0.01, 0.01, 0.05)).toBe(0.05);
  });

  it("returns null cleanly in Node runtime for createKnitStitchTextures without DOM Canvas, and caches/encodes valid pixels when canvas is present", () => {
    expect(typeof document).toBe("undefined");
    expect(createKnitStitchTextures("yu")).toBeNull();
    expect(createKnitStitchTextures("yo")).toBeNull();

    // Verify full 256x256 procedural texture synthesis, pixel ranges, YU vs YO differentiation, and caching
    const savedDoc = (globalThis as { document?: unknown }).document;
    const captured = new Map<object, Uint8ClampedArray>();
    const fakeDocument = {
      createElement: (tag: string) => {
        if (tag !== "canvas") throw new Error(`unexpected tag ${tag}`);
        const canvasObj: { width: number; height: number; getContext: (kind: string) => unknown } = {
          width: 0,
          height: 0,
          getContext: (kind: string) => {
            if (kind !== "2d") return null;
            return {
              createImageData: (w: number, h: number) => ({
                width: w,
                height: h,
                data: new Uint8ClampedArray(w * h * 4)
              }),
              putImageData: (img: { data: Uint8ClampedArray }) => {
                captured.set(canvasObj, img.data);
              }
            };
          }
        };
        return canvasObj;
      }
    };

    try {
      (globalThis as { document?: unknown }).document = fakeDocument;
      const yu1 = createKnitStitchTextures("yu")!;
      const yu2 = createKnitStitchTextures("yu")!;
      const yo = createKnitStitchTextures("yo")!;

      expect(yu1).not.toBeNull();
      expect(yu2).toBe(yu1); // Cached per YarnStyle
      expect(yo).not.toBeNull();
      expect(yo).not.toBe(yu1);

      const yuAlbedo = captured.get(yu1.albedoMap.image as object)!;
      const yuBump = captured.get(yu1.bumpMap.image as object)!;
      const yuNormal = captured.get(yu1.normalMap.image as object)!;
      const yuRough = captured.get(yu1.roughnessMap.image as object)!;
      const yoBump = captured.get(yo.bumpMap.image as object)!;

      expect(yuAlbedo.length).toBe(256 * 256 * 4);
      let minA = 255, maxA = 0;
      let minB = 255, maxB = 0;
      let minR = 255, maxR = 0;
      let minNz = 255;
      let diffBumpSum = 0;

      for (let i = 0; i < 256 * 256; i++) {
        const p4 = i * 4;
        const a = yuAlbedo[p4];
        const b = yuBump[p4];
        const r = yuRough[p4];
        const nz = yuNormal[p4 + 2];
        if (a < minA) minA = a;
        if (a > maxA) maxA = a;
        if (b < minB) minB = b;
        if (b > maxB) maxB = b;
        if (r < minR) minR = r;
        if (r > maxR) maxR = r;
        if (nz < minNz) minNz = nz;
        diffBumpSum += Math.abs(b - yoBump[p4]);
      }

      // Luminous cotton crests (245..255) and soft shaded valleys (165..195)
      expect(minA).toBeGreaterThanOrEqual(165);
      expect(minA).toBeLessThanOrEqual(195);
      expect(maxA).toBeGreaterThanOrEqual(245);
      expect(maxA).toBeLessThanOrEqual(255);

      // High-contrast relief in bumpMap
      expect(maxB - minB).toBeGreaterThan(180);

      // Outward Sobel normal map (+Z > 128 everywhere)
      expect(minNz).toBeGreaterThan(128);

      // Matte cotton roughness in [215, 255]
      expect(minR).toBeGreaterThanOrEqual(215);
      expect(maxR).toBeLessThanOrEqual(255);

      // YU cross-stitch X vs YO classic V produce distinctly different relief heightfields
      expect(diffBumpSum / (256 * 256)).toBeGreaterThan(8);

      yu1.dispose();
      yo.dispose();
    } finally {
      if (savedDoc === undefined) {
        delete (globalThis as { document?: unknown }).document;
      } else {
        (globalThis as { document?: unknown }).document = savedDoc;
      }
    }
  });
});

describe("Continuous Knit Surface Builder & Yellow Halo Shell", () => {
  const snowmanPreset = PATTERN_PRESETS.find((p) => p.id === "snowman-body")!;
  const bodyParsed = validateParsedPattern(
    parsePattern(snowmanPreset.patternCn, "cn", snowmanPreset.baseColor)
  );
  const bodyGraph = buildTopology(bodyParsed);
  const bodySolver = new YarnPhysicsSolver();
  bodySolver.loadTopology(bodyGraph, snowmanPreset.physics);
  bodySolver.step(6);

  it("builds a closed watertight continuous knit surface for snowman-body with blush tint, selection highlight, and valid triToNodeId", () => {
    const profile = computeLayerThicknessProfile(snowmanPreset.physics.yarnPlumpness);
    const craft = createDefaultSnowmanCraft(bodyGraph, bodySolver.pos);
    const blushMap = computeBlushTintMap(bodyGraph, bodySolver.pos, craft.blushDabs);

    const mesh = buildContinuousKnitSurface({
      graph: bodyGraph,
      positions: bodySolver.pos,
      yarnStyle: "yu",
      slabRadius: profile.body,
      blushTintMap: blushMap,
      selectedRound: 7,
      selectedStitchIndex: 120,
      partId: "body",
      stitchPartId: "body"
    });

    try {
      assertValidKnitMesh(mesh, bodyGraph);
      expect(mesh.userData.partId).toBe("body");
      expect(mesh.userData.stitchPartId).toBe("body");

      // Selected stitch 120 triangles must carry golden highlight (#ffcf54) distinct from base white
      const triToNodeId = mesh.userData.triToNodeId as Int32Array;
      const colAttr = mesh.geometry.getAttribute("color") as THREE.BufferAttribute;
      const gold = new THREE.Color("#ffcf54");
      let foundSelected = false;
      for (let t = 0; t < triToNodeId.length; t++) {
        if (triToNodeId[t] === 120) {
          foundSelected = true;
          const v = t * 3;
          const r = colAttr.getX(v);
          const g = colAttr.getY(v);
          const b = colAttr.getZ(v);
          expect(Math.abs(r - gold.r)).toBeLessThan(0.22);
          expect(Math.abs(g - gold.g)).toBeLessThan(0.22);
          expect(Math.abs(b - gold.b)).toBeLessThan(0.22);
        }
      }
      expect(foundSelected).toBe(true);

      // Verify blush tint actually modulated cheek vertex colors (pinkish lower B relative to R)
      let blushedVerts = 0;
      for (let i = 0; i < colAttr.count; i++) {
        const r = colAttr.getX(i);
        const b = colAttr.getZ(i);
        if (r - b > 0.08) blushedVerts++;
      }
      expect(blushedVerts).toBeGreaterThan(20);
    } finally {
      disposeMesh(mesh);
    }
  });

  it("builds open turned aviator hood continuous knit surface with ZERO triangles spanning across the open face gap", () => {
    const hoodPart = snowmanPreset.parts!.find((p) => p.id === "hood")!;
    const hoodParsed = validateParsedPattern(
      parsePattern(hoodPart.patternCn, "cn", hoodPart.baseColor)
    );
    const hoodGraph = buildTopology(hoodParsed);
    const profile = computeLayerThicknessProfile(snowmanPreset.physics.yarnPlumpness);

    const coupledSolver = new YarnPhysicsSolver();
    coupledSolver.loadTopology(bodyGraph, snowmanPreset.physics);
    coupledSolver.setHoodOverlay(hoodGraph);
    for (let i = 0; i < 8; i++) coupledSolver.step(2);

    const firstPartialRound = coupledSolver.hoodCloth.firstPartialRound;
    expect(firstPartialRound).toBe(5);
    const hoodPos = coupledSolver.hoodCloth.pos;

    const mesh = buildContinuousKnitSurface({
      graph: hoodGraph,
      positions: hoodPos,
      yarnStyle: "yu",
      slabRadius: profile.hood,
      firstPartialRound,
      colorOverride: hoodPart.baseColor,
      partId: "hood",
      stitchPartId: "hood"
    });

    try {
      assertValidKnitMesh(mesh, hoodGraph);

      // Compute open cheek gap width so we can prove NO triangle has a giant face-gap-bridging edge!
      const lastRg = hoodGraph.roundRanges[hoodGraph.roundRanges.length - 1];
      const firstTip = new THREE.Vector3(
        hoodPos[lastRg.start * 3],
        hoodPos[lastRg.start * 3 + 1],
        hoodPos[lastRg.start * 3 + 2]
      );
      const lastTipIdx = lastRg.start + lastRg.count - 1;
      const lastTip = new THREE.Vector3(
        hoodPos[lastTipIdx * 3],
        hoodPos[lastTipIdx * 3 + 1],
        hoodPos[lastTipIdx * 3 + 2]
      );
      const gapWidth = firstTip.distanceTo(lastTip);
      expect(gapWidth).toBeGreaterThan(2.0);

      const posAttr = mesh.geometry.getAttribute("position") as THREE.BufferAttribute;
      const triCount = posAttr.count / 3;
      const a = new THREE.Vector3();
      const b = new THREE.Vector3();
      const c = new THREE.Vector3();
      let maxEdgeLen = 0;

      // Open face center is directly in front (+Z) of the snowman's head center
      const landmarks = extractSnowmanLandmarks(bodyGraph, coupledSolver.pos)!;
      const faceProbe = new THREE.Vector3(
        landmarks.headCenter.x,
        landmarks.headCenter.y,
        landmarks.headCenter.z + landmarks.headRadius + profile.hood
      );
      let minFaceCenterDist = Infinity;

      for (let t = 0; t < triCount; t++) {
        a.fromBufferAttribute(posAttr, t * 3);
        b.fromBufferAttribute(posAttr, t * 3 + 1);
        c.fromBufferAttribute(posAttr, t * 3 + 2);

        const e0 = a.distanceTo(b);
        const e1 = b.distanceTo(c);
        const e2 = c.distanceTo(a);
        const m = Math.max(e0, e1, e2);
        if (m > maxEdgeLen) maxEdgeLen = m;

        const cx = (a.x + b.x + c.x) / 3;
        const cy = (a.y + b.y + c.y) / 3;
        const cz = (a.z + b.z + c.z) / 3;
        const dFace = Math.hypot(cx - faceProbe.x, cy - faceProbe.y, cz - faceProbe.z);
        if (dFace < minFaceCenterDist) minFaceCenterDist = dFace;
      }

      // Zero long edges bridging the open chin/face window (every edge << gapWidth)
      expect(maxEdgeLen).toBeLessThan(gapWidth * 0.72);
      // Zero triangles covering the open front face center!
      expect(minFaceCenterDist).toBeGreaterThan(landmarks.headRadius * 0.55);
    } finally {
      disposeMesh(mesh);
    }
  });

  it("builds a clean continuous knit surface for an alternating @flat swatch with zero bowties", () => {
    const flatPattern = [
      "@flat",
      "R1: 10X",
      "R2: 10X",
      "R3: 10X",
      "R4: 10X",
      "R5: 10X",
      "R6: 10X"
    ].join("\n");
    const parsed = validateParsedPattern(parsePattern(flatPattern, "cn", "#d8a48f"));
    expect(parsed.mode).toBe("flat");
    const graph = buildTopology(parsed);
    const solver = new YarnPhysicsSolver();
    solver.loadTopology(graph, {
      yarnStyle: "yo",
      tension: 0.98,
      yarnPlumpness: 1.0,
      stuffing: 0,
      drawstring: 0,
      bendingStiffness: 0.52,
      strandCoupling: 0.55,
      bloTorque: 0.65
    });
    solver.step(4);

    const mesh = buildContinuousKnitSurface({
      graph,
      positions: solver.pos,
      yarnStyle: "yo",
      slabRadius: 0.24
    });

    try {
      assertValidKnitMesh(mesh, graph);

      // 5 bands * 9 cells * 2 triangles = 90 triangles
      const posAttr = mesh.geometry.getAttribute("position") as THREE.BufferAttribute;
      const normAttr = mesh.geometry.getAttribute("normal") as THREE.BufferAttribute;
      expect(posAttr.count / 3).toBe(90);

      // Every triangle's geometric face normal must strictly agree with its smooth vertex normals (zero twisted bowties!)
      const a = new THREE.Vector3();
      const b = new THREE.Vector3();
      const c = new THREE.Vector3();
      const n0 = new THREE.Vector3();
      const n1 = new THREE.Vector3();
      const n2 = new THREE.Vector3();
      const e1 = new THREE.Vector3();
      const e2 = new THREE.Vector3();
      const fn = new THREE.Vector3();
      const avgN = new THREE.Vector3();
      const meanFaceN = new THREE.Vector3();

      for (let t = 0; t < posAttr.count / 3; t++) {
        a.fromBufferAttribute(posAttr, t * 3);
        b.fromBufferAttribute(posAttr, t * 3 + 1);
        c.fromBufferAttribute(posAttr, t * 3 + 2);
        n0.fromBufferAttribute(normAttr, t * 3);
        n1.fromBufferAttribute(normAttr, t * 3 + 1);
        n2.fromBufferAttribute(normAttr, t * 3 + 2);
        e1.subVectors(b, a);
        e2.subVectors(c, a);
        fn.crossVectors(e1, e2).normalize();
        avgN.copy(n0).add(n1).add(n2).normalize();
        expect(fn.dot(avgN)).toBeGreaterThan(0.85);
        meanFaceN.add(fn);
      }
      meanFaceN.normalize();
      for (let t = 0; t < posAttr.count / 3; t++) {
        a.fromBufferAttribute(posAttr, t * 3);
        b.fromBufferAttribute(posAttr, t * 3 + 1);
        c.fromBufferAttribute(posAttr, t * 3 + 2);
        e1.subVectors(b, a);
        e2.subVectors(c, a);
        fn.crossVectors(e1, e2).normalize();
        expect(fn.dot(meanFaceN)).toBeGreaterThan(0.25);
      }
    } finally {
      disposeMesh(mesh);
    }

    // Also verify strictly planar alternating flat swatch orients every face along +Z with exact 0-degree twist
    const planarPos = new Float32Array(graph.nodes.length * 3);
    for (let r = 0; r < graph.roundRanges.length; r++) {
      const rg = graph.roundRanges[r];
      const dir = graph.nodes[rg.start].rowDirection;
      for (let k = 0; k < rg.count; k++) {
        const o = (rg.start + k) * 3;
        planarPos[o] = dir === 1 ? (rg.count - 1) * 0.5 - k : -(rg.count - 1) * 0.5 + k;
        planarPos[o + 1] = r;
        planarPos[o + 2] = 0;
      }
    }
    const planarMesh = buildContinuousKnitSurface({
      graph,
      positions: planarPos,
      yarnStyle: "yo",
      slabRadius: 0.24
    });
    try {
      assertValidKnitMesh(planarMesh, graph);
      const pAttr = planarMesh.geometry.getAttribute("position") as THREE.BufferAttribute;
      const a = new THREE.Vector3();
      const b = new THREE.Vector3();
      const c = new THREE.Vector3();
      const fn = new THREE.Vector3();
      for (let t = 0; t < pAttr.count / 3; t++) {
        a.fromBufferAttribute(pAttr, t * 3);
        b.fromBufferAttribute(pAttr, t * 3 + 1);
        c.fromBufferAttribute(pAttr, t * 3 + 2);
        fn.crossVectors(b.sub(a), c.sub(a)).normalize();
        expect(fn.z).toBeGreaterThan(0.999);
      }
    } finally {
      disposeMesh(planarMesh);
    }
  });

  it("displaces buildYellowHaloShellMesh vertices strictly outward by slabRadius", () => {
    const slabRadius = 0.31;
    const haloMesh = buildYellowHaloShellMesh(bodyGraph, bodySolver.pos, slabRadius);

    try {
      const mat = haloMesh.material as THREE.MeshBasicMaterial;
      expect(mat.transparent).toBe(true);
      expect(mat.opacity).toBeCloseTo(0.22, 4);
      expect(mat.depthWrite).toBe(false);
      expect(mat.side).toBe(THREE.DoubleSide);
      expect(mat.color.getHexString()).toBe("f2b824");

      const posAttr = haloMesh.geometry.getAttribute("position") as THREE.BufferAttribute;
      const normAttr = haloMesh.geometry.getAttribute("normal") as THREE.BufferAttribute;
      expect(posAttr.count).toBeGreaterThanOrEqual(bodyGraph.nodes.length);

      const n = bodyGraph.nodes.length;
      const centroid = new THREE.Vector3();
      for (let i = 0; i < n; i++) {
        centroid.x += bodySolver.pos[i * 3];
        centroid.y += bodySolver.pos[i * 3 + 1];
        centroid.z += bodySolver.pos[i * 3 + 2];
      }
      centroid.divideScalar(n);

      let outwardCount = 0;
      for (let i = 0; i < n; i++) {
        const rx = bodySolver.pos[i * 3];
        const ry = bodySolver.pos[i * 3 + 1];
        const rz = bodySolver.pos[i * 3 + 2];

        const hx = posAttr.getX(i);
        const hy = posAttr.getY(i);
        const hz = posAttr.getZ(i);

        const dx = hx - rx;
        const dy = hy - ry;
        const dz = hz - rz;
        const dispDist = Math.hypot(dx, dy, dz);
        expect(dispDist).toBeCloseTo(slabRadius, 4);

        const nx = normAttr.getX(i);
        const ny = normAttr.getY(i);
        const nz = normAttr.getZ(i);
        // Displacement vector must point strictly along +normal by +slabRadius
        expect(dx * nx + dy * ny + dz * nz).toBeCloseTo(slabRadius, 4);

        // And radially outward relative to the doll interior on non-neck convex walls
        const cx = rx - centroid.x;
        const cy = ry - centroid.y;
        const cz = rz - centroid.z;
        if (dx * cx + dy * cy + dz * cz > 0) outwardCount++;
      }
      // Virtually all vertices displace outward from centroid (closed 3D snowman)
      expect(outwardCount / n).toBeGreaterThan(0.95);
    } finally {
      disposeMesh(haloMesh);
    }
  });

  it("builds buildScarfKnitBandMesh with finite geometry and alternating coffee/snow-white vertex colors", () => {
    const landmarks = extractSnowmanLandmarks(bodyGraph, bodySolver.pos)!;
    const solution = solveNeckScarfPhysics(landmarks);
    const profile = computeLayerThicknessProfile(snowmanPreset.physics.yarnPlumpness);

    const scarfMesh = buildScarfKnitBandMesh(solution, 1.0, "yu", profile.scarf);
    try {
      const posAttr = scarfMesh.geometry.getAttribute("position") as THREE.BufferAttribute;
      const normAttr = scarfMesh.geometry.getAttribute("normal") as THREE.BufferAttribute;
      const uvAttr = scarfMesh.geometry.getAttribute("uv") as THREE.BufferAttribute;
      const colAttr = scarfMesh.geometry.getAttribute("color") as THREE.BufferAttribute;

      expect(posAttr.count).toBeGreaterThan(400);
      expect(posAttr.count % 3).toBe(0);

      const coffee = new THREE.Color("#5c4033");
      const snow = new THREE.Color("#f8f6f1");
      let coffeeVerts = 0;
      let snowVerts = 0;

      for (let i = 0; i < posAttr.count; i++) {
        expect(Number.isFinite(posAttr.getX(i))).toBe(true);
        expect(Number.isFinite(posAttr.getY(i))).toBe(true);
        expect(Number.isFinite(posAttr.getZ(i))).toBe(true);

        const nLen = Math.hypot(normAttr.getX(i), normAttr.getY(i), normAttr.getZ(i));
        expect(nLen).toBeCloseTo(1, 3);

        expect(uvAttr.getX(i)).toBeGreaterThanOrEqual(0);
        expect(uvAttr.getX(i)).toBeLessThanOrEqual(1);
        expect(uvAttr.getY(i)).toBeGreaterThanOrEqual(0);
        expect(uvAttr.getY(i)).toBeLessThanOrEqual(1);

        const r = colAttr.getX(i);
        const g = colAttr.getY(i);
        const b = colAttr.getZ(i);
        const dCoffee = Math.hypot(r - coffee.r, g - coffee.g, b - coffee.b);
        const dSnow = Math.hypot(r - snow.r, g - snow.g, b - snow.b);
        expect(Math.min(dCoffee, dSnow)).toBeLessThan(1e-4);
        if (dCoffee < dSnow) coffeeVerts++;
        else snowVerts++;
      }

      expect(coffeeVerts).toBeGreaterThan(100);
      expect(snowVerts).toBeGreaterThan(100);
    } finally {
      disposeMesh(scarfMesh);
    }
  });
});
