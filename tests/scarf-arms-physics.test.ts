import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { parsePattern } from "../src/core/parser";
import { PATTERN_PRESETS } from "../src/core/presets";
import { buildTopology } from "../src/core/topology";
import type { PartTransform } from "../src/core/types";
import { validateParsedPattern } from "../src/core/validator";
import { buildCollisionShell } from "../src/physics/collision-shell";
import {
  buildPhysicsNeckScarfGroup,
  buildPhysicsTwigArmGroup,
  solveNeckScarfPhysics,
  solveTwigArmPhysics
} from "../src/physics/scarf-arms-physics";
import { YarnPhysicsSolver } from "../src/physics/solver";
import { computeLayerThicknessProfile } from "../src/render/knit-surface-mesh";
import {
  extractSnowmanLandmarks,
  measureMaxInstancedNormalExtent,
  type SnowmanLandmarks
} from "../src/render/snowman-assembly";
import { createStitchGeometryLibrary } from "../src/render/stitch-geometry";

function makeSymmetricLandmarks(): SnowmanLandmarks {
  return {
    headCenter: new THREE.Vector3(0, 6.45, 0),
    headRadius: 4.62,
    headTopY: 9.54,
    neckY: 2.26,
    neckRadius: 3.27,
    bellyCenter: new THREE.Vector3(0, -2.62, 0),
    bellyRadius: 6.55,
    bellyBottomY: -6.97
  };
}

function bellyEllipsoidMetric(p: THREE.Vector3, lm: SnowmanLandmarks): number {
  const rx = lm.bellyRadius;
  const rz = lm.bellyRadius;
  const ry = Math.max(
    lm.bellyRadius * 0.82,
    (lm.neckY - lm.bellyCenter.y) * 1.08,
    (lm.neckY - lm.bellyBottomY) * 0.56
  );
  return Math.hypot(
    (p.x - lm.bellyCenter.x) / rx,
    (p.y - lm.bellyCenter.y) / ry,
    (p.z - lm.bellyCenter.z) / rz
  );
}

function assertAllInstancedMatricesFinite(group: THREE.Group): THREE.InstancedMesh[] {
  const instanced: THREE.InstancedMesh[] = [];
  const mat = new THREE.Matrix4();
  group.traverse((obj) => {
    if (obj instanceof THREE.InstancedMesh) {
      instanced.push(obj);
      expect(obj.count).toBeGreaterThan(0);
      for (let i = 0; i < obj.count; i++) {
        obj.getMatrixAt(i, mat);
        for (let e = 0; e < 16; e++) {
          expect(Number.isFinite(mat.elements[e]), `Non-finite matrix element at ${obj.name}[${i}][${e}]`).toBe(true);
        }
        // Check matrix has non-zero scale / determinant (not collapsed)
        expect(Math.abs(mat.determinant()), `Degenerate matrix at ${obj.name}[${i}]`).toBeGreaterThan(1e-6);
      }
      if (obj.instanceColor) {
        const arr = obj.instanceColor.array;
        for (let i = 0; i < arr.length; i++) {
          expect(Number.isFinite(arr[i])).toBe(true);
        }
      }
    }
  });
  return instanced;
}

describe("Real XPBD Crocheted Twig Arms & Knitted Neck Scarf Physics", () => {
  const baseTf: PartTransform = {
    offsetX: 0,
    offsetY: 0,
    offsetZ: 0,
    pitchDeg: 0,
    scale: 1
  };

  it("solves strictly mirror-symmetric left & right branched twig arms around bellyCenter.x with zero belly penetration", () => {
    const lm = makeSymmetricLandmarks();
    const customTf: PartTransform = {
      offsetX: 0.15,
      offsetY: -0.1,
      offsetZ: 0.08,
      pitchDeg: 8,
      scale: 1.08
    };

    for (const tf of [baseTf, customTf]) {
      const left = solveTwigArmPhysics(-1, lm, tf);
      const right = solveTwigArmPhysics(1, lm, tf);

      expect(left.side).toBe(-1);
      expect(right.side).toBe(1);

      // Exact branched topology: 6 stem nodes, 4 upper branch nodes (from stem[3]), 3 lower branch nodes (from stem[4])
      expect(left.stem).toHaveLength(6);
      expect(left.upper).toHaveLength(4);
      expect(left.lower).toHaveLength(3);
      expect(right.stem).toHaveLength(6);
      expect(right.upper).toHaveLength(4);
      expect(right.lower).toHaveLength(3);

      // Branches connect cleanly at stem[3] and stem[4] with zero discontinuity
      expect(left.upper[0].distanceTo(left.stem[3])).toBeLessThan(1e-9);
      expect(left.lower[0].distanceTo(left.stem[4])).toBeLessThan(1e-9);
      expect(right.upper[0].distanceTo(right.stem[3])).toBeLessThan(1e-9);
      expect(right.lower[0].distanceTo(right.stem[4])).toBeLessThan(1e-9);

      // Strict mirror symmetry around bellyCenter.x for EVERY node in stem, upper, and lower
      const checkMirror = (a: THREE.Vector3[], b: THREE.Vector3[]) => {
        for (let i = 0; i < a.length; i++) {
          const dxL = a[i].x - lm.bellyCenter.x;
          const dxR = b[i].x - lm.bellyCenter.x;
          expect(dxL).toBeCloseTo(-dxR, 5);
          expect(a[i].y).toBeCloseTo(b[i].y, 5);
          expect(a[i].z).toBeCloseTo(b[i].z, 5);
        }
      };
      checkMirror(left.stem, right.stem);
      checkMirror(left.upper, right.upper);
      checkMirror(left.lower, right.lower);

      // Shoulder root `stem[0]` seats snugly INTO the outer belly shoulder stitch wall (zero air gap, gap < 0.35!),
      // while all outer twig nodes (`stem[1..]`, `upper`, `lower`) stay strictly outside the belly ellipsoid!
      for (const arm of [left, right]) {
        const rootU = bellyEllipsoidMetric(arm.stem[0], lm);
        expect(Number.isFinite(rootU)).toBe(true);
        // Snug into shoulder stitch wall: neither deeply buried (< 0.88) nor floating out in mid-air (> 1.05)!
        expect(rootU).toBeGreaterThan(0.88);
        expect(rootU).toBeLessThan(1.06);

        const outerNodes = [...arm.stem.slice(1), ...arm.upper, ...arm.lower];
        for (const p of outerNodes) {
          expect(Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.z)).toBe(true);
          expect(bellyEllipsoidMetric(p, lm)).toBeGreaterThan(1.0);
        }
      }

      // Upper twig rises above stem fork; lower twig forks outward-slightly-below upper twig
      expect(right.upper[3].y).toBeGreaterThan(right.stem[3].y + 0.4);
      expect(right.lower[2].y).toBeLessThan(right.upper[3].y - 0.5);
    }
  });

  it("droops noticeably more under gravity when stiffness is lower while preserving segment lengths & belly clearance", () => {
    const lm = makeSymmetricLandmarks();
    const stiffArm = solveTwigArmPhysics(1, lm, baseTf, 0.90);
    const medArm = solveTwigArmPhysics(1, lm, baseTf, 0.55);
    const softArm = solveTwigArmPhysics(1, lm, baseTf, 0.15);

    // Monotonic gravity droop with decreasing bending stiffness across all three branch tips!
    expect(softArm.stem[5].y).toBeLessThan(medArm.stem[5].y - 0.05);
    expect(medArm.stem[5].y).toBeLessThan(stiffArm.stem[5].y - 0.03);
    expect(softArm.upper[3].y).toBeLessThan(stiffArm.upper[3].y - 0.12);
    expect(softArm.lower[2].y).toBeLessThan(stiffArm.lower[2].y - 0.12);

    // XPBD 1-hop inextensibility: stem segments stay very close to restLen = 0.44
    for (const arm of [stiffArm, softArm]) {
      for (let i = 0; i < arm.stem.length - 1; i++) {
        const segLen = arm.stem[i].distanceTo(arm.stem[i + 1]);
        expect(segLen).toBeGreaterThan(0.41);
        expect(segLen).toBeLessThan(0.47);
      }
      // Even at very low stiffness, zero belly penetration on all outer twig nodes!
      for (const p of [...arm.stem.slice(1), ...arm.upper, ...arm.lower]) {
        expect(bellyEllipsoidMetric(p, lm)).toBeGreaterThan(1.0);
      }
    }

    // Even when pushed inward via negative offsetX, root never buries deep & all outer twig nodes stay strictly outside!
    const pushedInTf: PartTransform = { offsetX: -2.2, offsetY: -0.8, offsetZ: 0, pitchDeg: -15, scale: 1 };
    const clampedArm = solveTwigArmPhysics(1, lm, pushedInTf, 0.25);
    expect(bellyEllipsoidMetric(clampedArm.stem[0], lm)).toBeGreaterThan(0.88);
    for (const p of [...clampedArm.stem.slice(1), ...clampedArm.upper, ...clampedArm.lower]) {
      expect(bellyEllipsoidMetric(p, lm)).toBeGreaterThan(1.0);
    }
  });

  it("builds valid Three.js crocheted ch/sl InstancedMesh geometry for both twig arms with zero NaN", () => {
    const lm = makeSymmetricLandmarks();
    const geomLib = createStitchGeometryLibrary();
    const yarnMat = new THREE.MeshPhysicalMaterial({ color: "#ffffff" });

    try {
      for (const side of [-1, 1] as const) {
        const grp = buildPhysicsTwigArmGroup(side, "#5c4033", lm, baseTf, geomLib, yarnMat, "yu");
        const instanced = assertAllInstancedMatricesFinite(grp);
        // Has both foundation `ch` and return `sl` InstancedMeshes!
        expect(instanced.length).toBeGreaterThanOrEqual(2);
        const totalStitches = instanced.reduce((acc, m) => acc + m.count, 0);
        // 10 segments * 2 (ch + sl) + 3 tip sl knots = 23 real crocheted stitch instances per arm
        expect(totalStitches).toBe(23);
      }
    } finally {
      geomLib.dispose();
      yarnMat.dispose();
    }
  });

  it("solves XPBD knitted neck scarf collar completely outside neckRadius and drapes both tails downward over belly with zero penetration", () => {
    const lm = makeSymmetricLandmarks();
    const scarf = solveNeckScarfPhysics(lm);

    // Collar has 24 stitched segments wrapping 360 deg around the neck
    expect(scarf.collar.length).toBeGreaterThanOrEqual(22);
    expect(scarf.tailA.length).toBeGreaterThanOrEqual(9);
    expect(scarf.tailB.length).toBeGreaterThanOrEqual(8);

    const neckAxisX = 0.5 * (lm.headCenter.x + lm.bellyCenter.x);
    const neckAxisZ = 0.5 * (lm.headCenter.z + lm.bellyCenter.z);

    // Every collar node hugs the pinched R11 neck tightly (0.20 < gap < 0.35, zero air halo!) & stays outside belly ellipsoid!
    let sumCollarY = 0;
    let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
    for (const p of scarf.collar) {
      expect(Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.z)).toBe(true);
      const rNeck = Math.hypot(p.x - neckAxisX, p.z - neckAxisZ);
      const collarGap = rNeck - lm.neckRadius;
      expect(collarGap).toBeGreaterThan(0.20);
      expect(collarGap).toBeLessThan(0.35);
      expect(bellyEllipsoidMetric(p, lm)).toBeGreaterThan(1.0);
      sumCollarY += p.y;
      minX = Math.min(minX, p.x);
      maxX = Math.max(maxX, p.x);
      minZ = Math.min(minZ, p.z);
      maxZ = Math.max(maxZ, p.z);
    }
    const collarY = sumCollarY / scarf.collar.length;
    // Wraps all 4 quadrants around the neck
    expect(minX).toBeLessThan(neckAxisX - lm.neckRadius);
    expect(maxX).toBeGreaterThan(neckAxisX + lm.neckRadius);
    expect(minZ).toBeLessThan(neckAxisZ - lm.neckRadius);
    expect(maxZ).toBeGreaterThan(neckAxisZ + lm.neckRadius);

    // Both scarf tails hang downward under gravity (tailEnd.y < collarY) AND hug the belly ellipsoid snugly (gap < 0.35, zero penetration)!
    for (const tail of [scarf.tailA, scarf.tailB]) {
      const start = tail[0];
      const end = tail[tail.length - 1];
      expect(end.y).toBeLessThan(collarY - 2.0);
      expect(end.y).toBeLessThan(start.y - 2.0);
      // Located on the right-front side of the snowman (+X, +Z)
      expect(start.x).toBeGreaterThan(neckAxisX + 0.5);
      expect(start.z).toBeGreaterThan(neckAxisZ + 0.5);

      let sumBellyGap = 0;
      let bellySampleCount = 0;
      for (let i = 0; i < tail.length; i++) {
        const p = tail[i];
        expect(Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.z)).toBe(true);
        const u = bellyEllipsoidMetric(p, lm);
        // Zero belly ellipsoid penetration!
        expect(u).toBeGreaterThan(1.0);
        if (i >= 2) {
          // Approximate normal gap from ellipsoid surface: (u - 1) * avgBellyR
          const approxGap = (u - 1.0) * lm.bellyRadius;
          sumBellyGap += approxGap;
          bellySampleCount++;
        }
      }

      // Draped belly segment hugs tightly along the curved belly surface (mean gap < 0.35, ZERO floating stand-off!)
      const meanTailGap = sumBellyGap / Math.max(1, bellySampleCount);
      expect(meanTailGap).toBeLessThan(0.35);
    }

    // The two draped scarf tails remain cleanly separated (zero inter-tail clipping!)
    for (let i = 1; i < scarf.tailA.length; i++) {
      for (let j = 1; j < scarf.tailB.length; j++) {
        expect(scarf.tailA[i].distanceTo(scarf.tailB[j])).toBeGreaterThan(0.50);
      }
    }
  });

  it("builds valid striped crocheted InstancedMesh neck scarf (zero plain smooth tubes, alternating coffee & snow-white, zero NaN)", () => {
    const lm = makeSymmetricLandmarks();
    const geomLib = createStitchGeometryLibrary();
    const yarnMat = new THREE.MeshPhysicalMaterial({ color: "#ffffff" });

    try {
      const grp = buildPhysicsNeckScarfGroup(lm, geomLib, yarnMat, "yu");
      const instanced = assertAllInstancedMatricesFinite(grp);

      // Uses genuine `sc` and `ch` InstancedMeshes (and ZERO static TubeGeometry meshes!)
      expect(instanced.length).toBe(2);
      let plainMeshCount = 0;
      grp.traverse((obj) => {
        if (obj instanceof THREE.Mesh && !(obj instanceof THREE.InstancedMesh)) {
          plainMeshCount++;
        }
      });
      expect(plainMeshCount).toBe(0);

      // Verify both alternating coffee (#5c4033) and snow-white (#f8f6f1) stripes are present in instance colors
      const scMesh = instanced.find((m) => m.name === "scarf-sc-stitches")!;
      expect(scMesh).toBeDefined();
      expect(scMesh.count).toBeGreaterThan(80);
      const col = new THREE.Color();
      const coffeeRef = new THREE.Color("#5c4033");
      const snowRef = new THREE.Color("#f8f6f1");
      let coffeeCount = 0;
      let snowCount = 0;
      for (let i = 0; i < scMesh.count; i++) {
        scMesh.getColorAt(i, col);
        if (Math.hypot(col.r - coffeeRef.r, col.g - coffeeRef.g, col.b - coffeeRef.b) < 0.05) coffeeCount++;
        if (Math.hypot(col.r - snowRef.r, col.g - snowRef.g, col.b - snowRef.b) < 0.05) snowCount++;
      }
      expect(coffeeCount).toBeGreaterThan(25);
      expect(snowCount).toBeGreaterThan(25);

      const chMesh = instanced.find((m) => m.name === "scarf-ch-trim-tassels")!;
      expect(chMesh).toBeDefined();
      // 24*2 collar selvedge braids + 2*3*2 crocheted tassel links = 60 ch stitches
      expect(chMesh.count).toBe(60);
    } finally {
      geomLib.dispose();
      yarnMat.dispose();
    }
  });

  it("integrates cleanly with live XPBD-solved SnowmanLandmarks from the real 714-stitch snowman preset", () => {
    const preset = PATTERN_PRESETS.find((p) => p.id === "snowman-body")!;
    const graph = buildTopology(validateParsedPattern(parsePattern(preset.patternCn, "cn", preset.baseColor)));
    const solver = new YarnPhysicsSolver();
    solver.loadTopology(graph, preset.physics);
    for (let i = 0; i < 12; i++) solver.step(2);

    const lm = extractSnowmanLandmarks(graph, solver.pos)!;
    expect(lm).not.toBeNull();

    const leftArm = solveTwigArmPhysics(-1, lm, baseTf);
    const rightArm = solveTwigArmPhysics(1, lm, baseTf);
    const scarf = solveNeckScarfPhysics(lm);

    // Shoulder roots seat snugly into belly shoulder; outer twig nodes stay strictly outside belly ellipsoid
    for (const arm of [leftArm, rightArm]) {
      const rootU = bellyEllipsoidMetric(arm.stem[0], lm);
      expect(rootU).toBeGreaterThan(0.88);
      expect(rootU).toBeLessThan(1.06);
      for (const p of [...arm.stem.slice(1), ...arm.upper, ...arm.lower]) {
        expect(bellyEllipsoidMetric(p, lm)).toBeGreaterThan(1.0);
      }
    }

    const neckAxisX = 0.5 * (lm.headCenter.x + lm.bellyCenter.x);
    const neckAxisZ = 0.5 * (lm.headCenter.z + lm.bellyCenter.z);
    let collarY = 0;
    for (const p of scarf.collar) {
      const collarGap = Math.hypot(p.x - neckAxisX, p.z - neckAxisZ) - lm.neckRadius;
      expect(collarGap).toBeGreaterThan(0.20);
      expect(collarGap).toBeLessThan(0.35);
      collarY += p.y;
    }
    collarY /= scarf.collar.length;

    expect(scarf.tailA[scarf.tailA.length - 1].y).toBeLessThan(collarY - 2.0);
    expect(scarf.tailB[scarf.tailB.length - 1].y).toBeLessThan(collarY - 2.0);
    for (const tail of [scarf.tailA, scarf.tailB]) {
      let gapSum = 0;
      let gapCount = 0;
      for (let i = 0; i < tail.length; i++) {
        const u = bellyEllipsoidMetric(tail[i], lm);
        expect(u).toBeGreaterThan(1.0);
        if (i >= 2) {
          gapSum += (u - 1.0) * lm.bellyRadius;
          gapCount++;
        }
      }
      expect(gapSum / Math.max(1, gapCount)).toBeLessThan(0.35);
    }
  }, 15000);

  it("wraps the knitted neck scarf OUTSIDE the live coupled aviator hood in the back and sides (Body -> Hood -> Scarf)", () => {
    const preset = PATTERN_PRESETS.find((p) => p.id === "snowman-body")!;
    const bodyGraph = buildTopology(validateParsedPattern(parsePattern(preset.patternCn, "cn", preset.baseColor)));
    const hoodPart = preset.parts!.find((p) => p.id === "hood")!;
    const hoodGraph = buildTopology(validateParsedPattern(parsePattern(hoodPart.patternCn, "cn", hoodPart.baseColor)));

    const solver = new YarnPhysicsSolver();
    solver.loadTopology(bodyGraph, preset.physics);
    solver.setHoodOverlay(hoodGraph);
    for (let i = 0; i < 14; i++) solver.step(2);

    const lm = extractSnowmanLandmarks(bodyGraph, solver.pos)!;
    expect(lm).not.toBeNull();
    const liveHoodPos = solver.hoodCloth.pos;

    const bareScarf = solveNeckScarfPhysics(lm);
    const layeredScarf = solveNeckScarfPhysics(lm, undefined, liveHoodPos);

    // Measure angular max hood radius in the neck/collar band (|y - neckY| < 1.8) across 24 bins
    const BINS = 24;
    const twoPi = Math.PI * 2;
    const hoodBinMax = new Float64Array(BINS);
    for (let i = 0; i < liveHoodPos.length / 3; i++) {
      const hy = liveHoodPos[i * 3 + 1];
      if (Math.abs(hy - lm.neckY) >= 1.8) continue;
      const dx = liveHoodPos[i * 3] - lm.headCenter.x;
      const dz = liveHoodPos[i * 3 + 2] - lm.headCenter.z;
      const r = Math.hypot(dx, dz);
      let theta = Math.atan2(dx, dz);
      if (theta < 0) theta += twoPi;
      const bin = Math.floor((theta / twoPi) * BINS) % BINS;
      if (r > hoodBinMax[bin]) hoodBinMax[bin] = r;
    }

    const neckAxisX = 0.5 * (lm.headCenter.x + lm.bellyCenter.x);
    const neckAxisZ = 0.5 * (lm.headCenter.z + lm.bellyCenter.z);
    let checkedHoodCovered = 0;
    let frontBareCount = 0;

    for (const p of layeredScarf.collar) {
      const rCollar = Math.hypot(p.x - neckAxisX, p.z - neckAxisZ);
      let theta = Math.atan2(p.x - lm.headCenter.x, p.z - lm.headCenter.z);
      if (theta < 0) theta += twoPi;
      const bin = Math.floor((theta / twoPi) * BINS) % BINS;
      const hoodNeckR = hoodBinMax[bin];

      if (hoodNeckR > 0) {
        // Every collar node in the hood-covered back/sides wraps strictly OUTSIDE the hood stitches!
        expect(rCollar).toBeGreaterThan(hoodNeckR + 0.25);
        checkedHoodCovered++;
      } else if (p.z > neckAxisZ + lm.neckRadius * 0.7 && Math.abs(p.x - neckAxisX) < 1.2) {
        // Open front chin stays tucked cleanly near the bare neck
        expect(rCollar).toBeLessThan(lm.neckRadius + 0.9);
        frontBareCount++;
      }
    }

    // Confirmed multiple hood-covered back/side collar nodes AND front open chin nodes
    expect(checkedHoodCovered).toBeGreaterThanOrEqual(12);
    expect(frontBareCount).toBeGreaterThanOrEqual(1);

    // Overall back/side collar radius expanded meaningfully outside the bare-neck scarf
    const meanBackR = (collar: THREE.Vector3[]) => {
      const back = collar.filter((p) => p.z < neckAxisZ);
      return back.reduce((sum, p) => sum + Math.hypot(p.x - neckAxisX, p.z - neckAxisZ), 0) / back.length;
    };
    expect(meanBackR(layeredScarf.collar)).toBeGreaterThan(meanBackR(bareScarf.collar) + 1.0);

    // Draped tails still hang downward over the belly without penetration!
    expect(layeredScarf.tailA[layeredScarf.tailA.length - 1].y).toBeLessThan(lm.neckY - 2.0);
    expect(layeredScarf.tailB[layeredScarf.tailB.length - 1].y).toBeLessThan(lm.neckY - 2.0);
    for (const p of [...layeredScarf.tailA, ...layeredScarf.tailB]) {
      expect(bellyEllipsoidMetric(p, lm)).toBeGreaterThan(1.0);
    }
  }, 20000);

  it("collides scarf collar, draped tails, and twig arms against real generic CollisionShell (0.15 <= signedDist <= 0.42, zero clipping & zero floating)", () => {
    const preset = PATTERN_PRESETS.find((p) => p.id === "snowman-body")!;
    const bodyGraph = buildTopology(validateParsedPattern(parsePattern(preset.patternCn, "cn", preset.baseColor)));
    const hoodPart = preset.parts!.find((p) => p.id === "hood")!;
    const hoodGraph = buildTopology(validateParsedPattern(parsePattern(hoodPart.patternCn, "cn", hoodPart.baseColor)));

    const solver = new YarnPhysicsSolver();
    solver.loadTopology(bodyGraph, preset.physics);
    solver.setHoodOverlay(hoodGraph);
    for (let i = 0; i < 14; i++) solver.step(2);

    const lm = extractSnowmanLandmarks(bodyGraph, solver.pos)!;
    expect(lm).not.toBeNull();

    const geomLib = createStitchGeometryLibrary();
    const yarnMat = new THREE.MeshPhysicalMaterial({ color: "#ffffff" });
    try {
      const profile = computeLayerThicknessProfile(1.0);
      const bodyLayer = {
        label: "body",
        graph: bodyGraph,
        positions: solver.pos,
        outerThickness: profile.body,
        closedEndCaps: true
      };
      const bodyShell = buildCollisionShell([bodyLayer]);
      const dressedShell = buildCollisionShell([
        bodyLayer,
        {
          label: "hood",
          graph: hoodGraph,
          positions: solver.hoodCloth.pos,
          outerThickness: profile.hood,
          closedEndCaps: false
        }
      ]);

      // 1. Scarf collar & tails obey Red-Core + Yellow-Halo Separation Law (`>= profile.scarf - 0.02 = 0.20`
      //    outside `dressedShell`, which already sits at `Red_parent + R_parent`) across ALL 3 band heights!
      const tStart = performance.now();
      const scarf = solveNeckScarfPhysics(lm, undefined, solver.hoodCloth.pos, dressedShell, 1.0);
      const scarfElapsedMs = performance.now() - tStart;
      expect(scarfElapsedMs).toBeLessThan(600);

      const minScarfClear = profile.scarf - 0.02; // 0.20 at plumpness=1.0
      const probe = new THREE.Vector3();
      const stationOffsets = [0, 0.25, -0.25];
      for (const p of scarf.collar) {
        let minBandDist = Infinity;
        for (const dy of stationOffsets) {
          probe.set(p.x, p.y + dy, p.z);
          const bodyHit = bodyShell.queryNearest(probe)!;
          const dressHit = dressedShell.queryNearest(probe)!;
          const dressProj = dressedShell.projectOutside(probe, profile.scarf, 0.02)!;
          expect(bodyHit.signedDist).toBeGreaterThanOrEqual(minScarfClear - 0.005);
          expect(dressHit.distance).toBeGreaterThanOrEqual(minScarfClear - 0.005);
          expect(dressProj.penetrated).toBe(false);
          if (dressHit.layerLabel === "body") {
            expect(dressHit.signedDist).toBeGreaterThanOrEqual(minScarfClear - 0.005);
          }
          if (dressHit.distance < minBandDist) minBandDist = dressHit.distance;
        }
        // Closest vertical slice of the thick band hugs the dressed shell without floating in mid-air
        expect(minBandDist).toBeLessThanOrEqual(0.55);
      }
      for (const p of [...scarf.tailA, ...scarf.tailB]) {
        const hit = dressedShell.queryNearest(p)!;
        expect(hit.signedDist).toBeGreaterThanOrEqual(minScarfClear - 0.005);
        expect(hit.signedDist).toBeLessThanOrEqual(0.60);
      }
      expect(scarf.tailA[scarf.tailA.length - 1].y).toBeLessThan(lm.neckY - 2.0);
      expect(scarf.tailB[scarf.tailB.length - 1].y).toBeLessThan(lm.neckY - 2.0);

      // 2. Mode B ("yarn") scarf stitches stay strictly inside Yellow Halo `profile.scarf` (`maxNormalExtent <= profile.scarf + 1e-4`)!
      const scarfGrp = buildPhysicsNeckScarfGroup(
        lm,
        geomLib,
        yarnMat,
        "yu",
        undefined,
        solver.hoodCloth.pos,
        dressedShell,
        { renderMode: "yarn", yarnPlumpness: 1.0 }
      );
      assertAllInstancedMatricesFinite(scarfGrp);
      const scThick = geomLib.getMeasuredThickness("sc", "yu");
      const chThick = geomLib.getMeasuredThickness("ch", "yu");
      const scarfScMesh = scarfGrp.children.find((c) => c.name === "scarf-sc-stitches") as THREE.InstancedMesh;
      const scarfChMesh = scarfGrp.children.find((c) => c.name === "scarf-ch-trim-tassels") as THREE.InstancedMesh;
      expect(measureMaxInstancedNormalExtent(scarfScMesh, scThick.outer, 1.0)).toBeLessThanOrEqual(
        profile.scarf + 1e-4
      );
      expect(measureMaxInstancedNormalExtent(scarfChMesh, chThick.outer, 1.0)).toBeLessThanOrEqual(
        profile.scarf + 1e-4
      );

      // 2b. Mode A ("knit-mesh") scarf renders continuous striped knit band mesh with zero NaN!
      const scarfKnitGrp = buildPhysicsNeckScarfGroup(
        lm,
        geomLib,
        yarnMat,
        "yu",
        undefined,
        solver.hoodCloth.pos,
        dressedShell,
        { renderMode: "knit-mesh", yarnPlumpness: 1.0 }
      );
      const bandMesh = scarfKnitGrp.children.find((c) => c.name === "scarf-knit-band") as THREE.Mesh;
      expect(bandMesh).toBeInstanceOf(THREE.Mesh);
      const bandPos = bandMesh.geometry.getAttribute("position") as THREE.BufferAttribute;
      expect(bandPos.count).toBeGreaterThan(60);
      for (let i = 0; i < bandPos.array.length; i++) {
        expect(Number.isFinite(bandPos.array[i])).toBe(true);
      }

      // 3. Twig arms anchored flush on bodyShell, outer twig nodes strictly outside dressedShell
      const leftArm = solveTwigArmPhysics(-1, lm, baseTf, 0.62, bodyShell, dressedShell, 1.0);
      const rightArm = solveTwigArmPhysics(1, lm, baseTf, 0.62, bodyShell, dressedShell, 1.0);
      for (const arm of [leftArm, rightArm]) {
        const rootHit = bodyShell.queryNearest(arm.stem[0])!;
        expect(rootHit.signedDist).toBeGreaterThanOrEqual(-0.08);
        expect(rootHit.signedDist).toBeLessThanOrEqual(0.12);
        for (const p of [...arm.stem.slice(1), ...arm.upper, ...arm.lower]) {
          const hit = dressedShell.queryNearest(p)!;
          expect(hit.signedDist).toBeGreaterThanOrEqual(0.12);
        }
      }
    } finally {
      geomLib.dispose();
      yarnMat.dispose();
    }
  }, 20000);
});
