import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { parsePattern } from "../src/core/parser";
import { PATTERN_PRESETS } from "../src/core/presets";
import { buildTopology } from "../src/core/topology";
import type { PartTransform } from "../src/core/types";
import { validateParsedPattern } from "../src/core/validator";
import { buildCollisionShell } from "../src/physics/collision-shell";
import type { TwigArmSolution } from "../src/physics/scarf-arms-physics";
import { YarnPhysicsSolver } from "../src/physics/solver";
import { computeLayerThicknessProfile } from "../src/render/knit-surface-mesh";
import {
  applySymmetryTransform,
  buildSnowmanAssemblySceneGroup,
  buildSnowmanFinishingGroup,
  centerAlignSymmetryPair,
  compileAccessoryPart,
  extractSnowmanLandmarks,
  getAccessoryAnchorPosition,
  isBilateralAccessory,
  makeSidePartId,
  measureMaxInstancedNormalExtent,
  mirrorPartId,
  parsePartId,
  resolveSideTransform,
  type SnowmanLandmarks
} from "../src/render/snowman-assembly";
import { createStitchGeometryLibrary } from "../src/render/stitch-geometry";

function makeTransform(overrides: Partial<PartTransform> = {}): PartTransform {
  return {
    offsetX: 0,
    offsetY: 0,
    offsetZ: 0,
    pitchDeg: 0,
    yawDeg: 0,
    rollDeg: 0,
    scale: 1,
    openDeg: 0,
    ...overrides
  };
}

function makeSyntheticLandmarks(): SnowmanLandmarks {
  return {
    headCenter: new THREE.Vector3(1.25, 6.4, -0.35),
    headRadius: 4.4,
    headTopY: 10.6,
    neckY: 2.3,
    neckRadius: 2.6,
    bellyCenter: new THREE.Vector3(0.85, -2.1, 0.2),
    bellyRadius: 6.1,
    bellyBottomY: -7.5
  };
}

describe("Bilateral C4D Symmetry Helpers", () => {
  it("parses side-specific and non-bilateral part IDs accurately", () => {
    expect(parsePartId("earmuffs:L")).toEqual({ baseId: "earmuffs", side: -1 });
    expect(parsePartId("earmuffs:R")).toEqual({ baseId: "earmuffs", side: 1 });
    expect(parsePartId("goggles:L")).toEqual({ baseId: "goggles", side: -1 });
    expect(parsePartId("arms:R")).toEqual({ baseId: "arms", side: 1 });
    expect(parsePartId("hood")).toEqual({ baseId: "hood", side: 0 });
    expect(parsePartId("nose")).toEqual({ baseId: "nose", side: 0 });
    expect(parsePartId("finishing")).toEqual({ baseId: "finishing", side: 0 });
    expect(parsePartId("goggles:bridge")).toEqual({ baseId: "goggles:bridge", side: 0 });

    expect(makeSidePartId("earmuffs", -1)).toBe("earmuffs:L");
    expect(makeSidePartId("earmuffs", 1)).toBe("earmuffs:R");
    expect(makeSidePartId("goggles:L", 1)).toBe("goggles:R");
  });

  it("identifies bilateral accessories and mirrors :L <-> :R while returning null for non-bilateral parts", () => {
    expect(isBilateralAccessory("earmuffs")).toBe(true);
    expect(isBilateralAccessory("earmuffs:L")).toBe(true);
    expect(isBilateralAccessory("goggles:R")).toBe(true);
    expect(isBilateralAccessory("arms:L")).toBe(true);
    expect(isBilateralAccessory("hood")).toBe(false);
    expect(isBilateralAccessory("nose")).toBe(false);
    expect(isBilateralAccessory("finishing")).toBe(false);
    expect(isBilateralAccessory("goggles:bridge")).toBe(false);

    expect(mirrorPartId("earmuffs:L")).toBe("earmuffs:R");
    expect(mirrorPartId("earmuffs:R")).toBe("earmuffs:L");
    expect(mirrorPartId("goggles:L")).toBe("goggles:R");
    expect(mirrorPartId("goggles:R")).toBe("goggles:L");
    expect(mirrorPartId("arms:L")).toBe("arms:R");
    expect(mirrorPartId("arms:R")).toBe("arms:L");

    expect(mirrorPartId("hood")).toBeNull();
    expect(mirrorPartId("nose")).toBeNull();
    expect(mirrorPartId("finishing")).toBeNull();
    expect(mirrorPartId("earmuffs")).toBeNull();
    expect(mirrorPartId("hood:L")).toBeNull();
  });

  it("applies symmetry transforms when mirrorEnabled is ON vs independent edits when OFF", () => {
    const initial: Record<string, PartTransform> = {
      "earmuffs:L": makeTransform({ offsetX: 0.1, offsetY: 0.2 }),
      "earmuffs:R": makeTransform({ offsetX: -0.3, offsetY: -0.4 }),
      hood: makeTransform({ openDeg: 10 })
    };
    const edited = makeTransform({ offsetX: 0.85, offsetY: 0.45, offsetZ: -0.2, pitchDeg: 12, scale: 1.15 });

    // Mirror ON -> updates both :L and :R to exact independent copies
    const mirrored = applySymmetryTransform(initial, "earmuffs:L", edited, true);
    expect(mirrored["earmuffs:L"]).toEqual(edited);
    expect(mirrored["earmuffs:R"]).toEqual(edited);
    expect(mirrored["earmuffs:L"]).not.toBe(mirrored["earmuffs:R"]);
    expect(mirrored.hood).toEqual(initial.hood);
    // Input object not mutated
    expect(initial["earmuffs:L"].offsetX).toBe(0.1);
    expect(initial["earmuffs:R"].offsetX).toBe(-0.3);

    // Mirror OFF -> updates ONLY edited side, opposite side untouched
    const independent = applySymmetryTransform(initial, "earmuffs:L", edited, false);
    expect(independent["earmuffs:L"]).toEqual(edited);
    expect(independent["earmuffs:R"]).toEqual(initial["earmuffs:R"]);

    // Non-bilateral part with Mirror ON -> only updates itself
    const hoodEdit = makeTransform({ pitchDeg: -8, openDeg: 18 });
    const hoodUpdated = applySymmetryTransform(initial, "hood", hoodEdit, true);
    expect(hoodUpdated.hood).toEqual(hoodEdit);
    expect(Object.keys(hoodUpdated).sort()).toEqual(["earmuffs:L", "earmuffs:R", "hood"]);
  });

  it("center-aligns a diverged symmetry pair to match the active side exactly", () => {
    const tfL = makeTransform({ offsetX: 0.6, offsetY: 0.35, offsetZ: 0.15, pitchDeg: 8, scale: 1.08 });
    const tfR = makeTransform({ offsetX: -0.4, offsetY: -0.25, offsetZ: -0.1, pitchDeg: -12, scale: 0.92 });
    const diverged: Record<string, PartTransform> = {
      "goggles:L": tfL,
      "goggles:R": tfR
    };

    const alignedToL = centerAlignSymmetryPair(diverged, "goggles:L");
    expect(alignedToL["goggles:L"]).toEqual(tfL);
    expect(alignedToL["goggles:R"]).toEqual(tfL);
    expect(alignedToL["goggles:L"]).not.toBe(alignedToL["goggles:R"]);

    const alignedToR = centerAlignSymmetryPair(diverged, "goggles:R");
    expect(alignedToR["goggles:L"]).toEqual(tfR);
    expect(alignedToR["goggles:R"]).toEqual(tfR);

    // Resolves legacy base-id fallback when active side is not yet explicitly stored
    const legacyBase = makeTransform({ offsetX: 0.5, scale: 1.1 });
    const alignedFromLegacy = centerAlignSymmetryPair(
      { arms: legacyBase, "arms:R": tfR },
      "arms:L"
    );
    expect(alignedFromLegacy["arms:L"]).toEqual(legacyBase);
    expect(alignedFromLegacy["arms:R"]).toEqual(legacyBase);

    // Non-bilateral parts are left untouched
    const hoodOnly = { hood: makeTransform({ openDeg: 15 }) };
    expect(centerAlignSymmetryPair(hoodOnly, "hood")).toEqual(hoodOnly);
  });

  it("resolves side transforms with side -> base -> default fallback order", () => {
    const baseTf = makeTransform({ offsetX: 0.3, offsetY: 0.2 });
    const leftTf = makeTransform({ offsetX: 0.9, offsetY: -0.1 });
    const map: Record<string, PartTransform> = {
      earmuffs: baseTf,
      "earmuffs:L": leftTf
    };

    expect(resolveSideTransform(map, "earmuffs", -1)).toEqual(leftTf);
    expect(resolveSideTransform(map, "earmuffs", 1)).toEqual(baseTf);
    expect(resolveSideTransform(map, "goggles", -1)).toEqual(makeTransform());
  });
});

describe("Bilateral Anchor Symmetry Around Head/Belly Midline", () => {
  it("computes strictly equidistant symmetric anchors for earmuffs, goggles, and arms around hc.x / bc.x", () => {
    const lm = makeSyntheticLandmarks();
    const tfZero = makeTransform();
    const tfShifted = makeTransform({ offsetX: 0.75, offsetY: 0.4, offsetZ: -0.25 });

    for (const tf of [tfZero, tfShifted]) {
      // Earmuffs around headCenter.x
      const earL = getAccessoryAnchorPosition("earmuffs:L", lm, tf);
      const earR = getAccessoryAnchorPosition("earmuffs:R", lm, tf);
      const earLegacy = getAccessoryAnchorPosition("earmuffs", lm, tf);
      expect(earL.x).toBeLessThan(lm.headCenter.x);
      expect(earR.x).toBeGreaterThan(lm.headCenter.x);
      expect((earL.x + earR.x) * 0.5).toBeCloseTo(lm.headCenter.x, 6);
      expect(Math.abs(earL.x - lm.headCenter.x)).toBeCloseTo(Math.abs(earR.x - lm.headCenter.x), 6);
      expect(earL.y).toBeCloseTo(earR.y, 6);
      expect(earL.z).toBeCloseTo(earR.z, 6);
      expect(earLegacy.distanceTo(earR)).toBeCloseTo(0, 6);

      // Goggles around headCenter.x
      const gogL = getAccessoryAnchorPosition("goggles:L", lm, tf);
      const gogR = getAccessoryAnchorPosition("goggles:R", lm, tf);
      const gogLegacy = getAccessoryAnchorPosition("goggles", lm, tf);
      expect(gogL.x).toBeLessThan(lm.headCenter.x);
      expect(gogR.x).toBeGreaterThan(lm.headCenter.x);
      expect((gogL.x + gogR.x) * 0.5).toBeCloseTo(lm.headCenter.x, 6);
      expect(Math.abs(gogL.x - lm.headCenter.x)).toBeCloseTo(Math.abs(gogR.x - lm.headCenter.x), 6);
      expect(gogL.y).toBeCloseTo(gogR.y, 6);
      expect(gogL.z).toBeCloseTo(gogR.z, 6);
      expect(gogLegacy.distanceTo(gogR)).toBeCloseTo(0, 6);

      // Arms around bellyCenter.x
      const armL = getAccessoryAnchorPosition("arms:L", lm, tf);
      const armR = getAccessoryAnchorPosition("arms:R", lm, tf);
      const armLegacy = getAccessoryAnchorPosition("arms", lm, tf);
      expect(armL.x).toBeLessThan(lm.bellyCenter.x);
      expect(armR.x).toBeGreaterThan(lm.bellyCenter.x);
      expect((armL.x + armR.x) * 0.5).toBeCloseTo(lm.bellyCenter.x, 6);
      expect(Math.abs(armL.x - lm.bellyCenter.x)).toBeCloseTo(Math.abs(armR.x - lm.bellyCenter.x), 6);
      expect(armL.y).toBeCloseTo(armR.y, 6);
      expect(armL.z).toBeCloseTo(armR.z, 6);
      expect(armLegacy.distanceTo(armR)).toBeCloseTo(0, 6);
    }

    // Positive offsetX widens outward on BOTH sides equally
    const earL0 = getAccessoryAnchorPosition("earmuffs:L", lm, tfZero);
    const earL1 = getAccessoryAnchorPosition("earmuffs:L", lm, tfShifted);
    const earR0 = getAccessoryAnchorPosition("earmuffs:R", lm, tfZero);
    const earR1 = getAccessoryAnchorPosition("earmuffs:R", lm, tfShifted);
    expect(earL0.x - earL1.x).toBeCloseTo(0.75, 6);
    expect(earR1.x - earR0.x).toBeCloseTo(0.75, 6);
  });
});

describe("buildSnowmanAssemblySceneGroup Bilateral Split & Finishing Options", () => {
  it("creates separate tagged :L and :R direct child groups for earmuffs, goggles, and arms with independent transforms", () => {
    const preset = PATTERN_PRESETS.find((p) => p.id === "snowman-body")!;
    const bodyGraph = buildTopology(
      validateParsedPattern(parsePattern(preset.patternCn, "cn", preset.baseColor))
    );
    const solver = new YarnPhysicsSolver();
    solver.loadTopology(bodyGraph, preset.physics);
    solver.step(8);
    const lm = extractSnowmanLandmarks(bodyGraph, solver.pos)!;
    expect(lm).not.toBeNull();

    const compiled = preset.parts!.map((part) => compileAccessoryPart(part, "yu"));
    const visible = new Set(preset.parts!.map((p) => p.id));
    const geomLib = createStitchGeometryLibrary();
    const yarnMat = new THREE.MeshPhysicalMaterial({ color: "#ffffff" });
    const woodMat = new THREE.MeshStandardMaterial({ color: "#d4b48c" });

    try {
      // 1. Symmetric default assembly
      const symGroup = buildSnowmanAssemblySceneGroup(
        compiled,
        visible,
        true,
        lm,
        geomLib,
        yarnMat,
        woodMat,
        "yu"
      );

      const taggedIds = symGroup.children
        .map((c) => c.userData?.partId as string | undefined)
        .filter((id): id is string => typeof id === "string");

      expect(taggedIds).toContain("hood");
      expect(taggedIds).toContain("nose");
      expect(taggedIds).toContain("earmuffs:L");
      expect(taggedIds).toContain("earmuffs:R");
      expect(taggedIds).toContain("goggles:L");
      expect(taggedIds).toContain("goggles:R");
      expect(taggedIds).toContain("arms:L");
      expect(taggedIds).toContain("arms:R");
      expect(taggedIds).toContain("finishing");

      // Never merged into monolithic bilateral parent groups
      expect(taggedIds).not.toContain("earmuffs");
      expect(taggedIds).not.toContain("goggles");
      expect(taggedIds).not.toContain("arms");

      // Goggles bridge exists as a non-blocking direct child without userData.partId
      const bridge = symGroup.children.find((c) => c.name === "goggles:bridge");
      expect(bridge).toBeDefined();
      expect(bridge!.userData.partId).toBeUndefined();

      // Verify every descendant inside each bilateral side group carries that side's exact partId
      for (const sideId of ["earmuffs:L", "earmuffs:R", "goggles:L", "goggles:R", "arms:L", "arms:R"]) {
        const child = symGroup.children.find((c) => c.userData?.partId === sideId)!;
        expect(child).toBeDefined();
        let descendantCount = 0;
        child.traverse((node) => {
          expect(node.userData.partId).toBe(sideId);
          descendantCount++;
        });
        expect(descendantCount).toBeGreaterThan(1);
      }

      // Verify exact symmetry of Left vs Right group positions around hc.x / bc.x
      const earL = symGroup.children.find((c) => c.userData?.partId === "earmuffs:L")!;
      const earR = symGroup.children.find((c) => c.userData?.partId === "earmuffs:R")!;
      expect((earL.position.x + earR.position.x) * 0.5).toBeCloseTo(lm.headCenter.x, 5);
      expect(earL.position.y).toBeCloseTo(earR.position.y, 5);
      expect(earL.position.z).toBeCloseTo(earR.position.z, 5);

      const gogL = symGroup.children.find((c) => c.userData?.partId === "goggles:L")!;
      const gogR = symGroup.children.find((c) => c.userData?.partId === "goggles:R")!;
      expect((gogL.position.x + gogR.position.x) * 0.5).toBeCloseTo(lm.headCenter.x, 5);
      expect(gogL.position.y).toBeCloseTo(gogR.position.y, 5);
      expect(gogL.position.z).toBeCloseTo(gogR.position.z, 5);

      const armL = symGroup.children.find((c) => c.userData?.partId === "arms:L")!;
      const armR = symGroup.children.find((c) => c.userData?.partId === "arms:R")!;
      const solL = armL.userData.solution as TwigArmSolution;
      const solR = armR.userData.solution as TwigArmSolution;
      expect(solL).toBeDefined();
      expect(solR).toBeDefined();
      let armLHasInstanced = false;
      armL.traverse((n) => {
        if (n instanceof THREE.InstancedMesh) armLHasInstanced = true;
      });
      let armRHasInstanced = false;
      armR.traverse((n) => {
        if (n instanceof THREE.InstancedMesh) armRHasInstanced = true;
      });
      expect(armLHasInstanced).toBe(true);
      expect(armRHasInstanced).toBe(true);
      for (let i = 0; i < solL.stem.length; i++) {
        expect((solL.stem[i].x + solR.stem[i].x) * 0.5).toBeCloseTo(lm.bellyCenter.x, 4);
        expect(solL.stem[i].y).toBeCloseTo(solR.stem[i].y, 4);
        expect(solL.stem[i].z).toBeCloseTo(solR.stem[i].z, 4);
      }

      // 2. Independent asymmetric side transforms apply separately per side
      const asymTransforms: Record<string, PartTransform> = {
        "earmuffs:L": makeTransform({ offsetX: 0.8, offsetY: 0.6 }),
        "earmuffs:R": makeTransform({ offsetX: -0.2, offsetY: -0.3 }),
        "goggles:L": makeTransform({ offsetY: 0.5 }),
        "goggles:R": makeTransform({ offsetY: -0.25 }),
        "arms:L": makeTransform({ offsetX: 0.5, pitchDeg: 20, yawDeg: 15, rollDeg: 25 }),
        "arms:R": makeTransform({ offsetX: 0, pitchDeg: -10, yawDeg: -12, rollDeg: -18 })
      };
      const asymGroup = buildSnowmanAssemblySceneGroup(
        compiled,
        visible,
        false,
        lm,
        geomLib,
        yarnMat,
        woodMat,
        "yu",
        undefined,
        undefined,
        -1,
        asymTransforms
      );

      const aEarL = asymGroup.children.find((c) => c.userData?.partId === "earmuffs:L")!;
      const aEarR = asymGroup.children.find((c) => c.userData?.partId === "earmuffs:R")!;
      expect(aEarL.position.y - earL.position.y).toBeCloseTo(0.6, 5);
      expect(aEarR.position.y - earR.position.y).toBeCloseTo(-0.3, 5);
      expect(earL.position.x - aEarL.position.x).toBeCloseTo(0.8, 5);
      expect(aEarR.position.x - earR.position.x).toBeCloseTo(-0.2, 5);

      const aGogL = asymGroup.children.find((c) => c.userData?.partId === "goggles:L")!;
      const aGogR = asymGroup.children.find((c) => c.userData?.partId === "goggles:R")!;
      expect(aGogL.position.y - gogL.position.y).toBeCloseTo(0.5, 5);
      expect(aGogR.position.y - gogR.position.y).toBeCloseTo(-0.25, 5);

      const aArmL = asymGroup.children.find((c) => c.userData?.partId === "arms:L")!;
      const aArmR = asymGroup.children.find((c) => c.userData?.partId === "arms:R")!;
      const aSolL = aArmL.userData.solution as TwigArmSolution;
      const aSolR = aArmR.userData.solution as TwigArmSolution;
      // Left arm shifted outward (-X) by ~0.5 and pivoted cleanly around its shoulder root
      expect(solL.stem[0].x - aSolL.stem[0].x).toBeCloseTo(0.5, 2);
      expect(aSolR.stem[0].x - solR.stem[0].x).toBeCloseTo(0, 2);
      expect(aArmL.position.distanceTo(aSolL.stem[0])).toBeCloseTo(0, 5);
      expect(aArmL.rotation.x).toBeCloseTo((20 * Math.PI) / 180, 5);
      expect(aArmL.rotation.y).toBeCloseTo((-15 * Math.PI) / 180, 5);
      expect(aArmL.rotation.z).toBeCloseTo((-25 * Math.PI) / 180, 5);
      expect(aArmR.rotation.x).toBeCloseTo((-10 * Math.PI) / 180, 5);
      expect(aArmR.rotation.y).toBeCloseTo((-12 * Math.PI) / 180, 5);
      expect(aArmR.rotation.z).toBeCloseTo((-18 * Math.PI) / 180, 5);
    } finally {
      geomLib.dispose();
      yarnMat.dispose();
      woodMat.dispose();
    }
  }, 15000);

  it("omits legacy hardcoded face meshes by default in buildSnowmanFinishingGroup while keeping physics scarf and wooden buttons", () => {
    const lm = makeSyntheticLandmarks();
    const geomLib = createStitchGeometryLibrary();
    const yarnMat = new THREE.MeshPhysicalMaterial({ color: "#ffffff" });
    const woodMat = new THREE.MeshStandardMaterial({ color: "#d4b48c" });

    try {
      const modernFin = buildSnowmanFinishingGroup(lm, yarnMat, woodMat, undefined, false, geomLib, "yu");
      // 1 XPBD knitted scarf group + 2 wooden belly button groups = 3 children
      expect(modernFin.children).toHaveLength(3);
      const scarfGroup = modernFin.children.find((c) => c.name === "physics-neck-scarf");
      expect(scarfGroup).toBeDefined();
      expect(scarfGroup!.children.every((c) => c instanceof THREE.InstancedMesh)).toBe(true);

      const legacyFin = buildSnowmanFinishingGroup(lm, yarnMat, woodMat, undefined, true, geomLib, "yu");
      // Adds 2 capsule eyes + 2 blush spheres + 1 smile tube = +5 children (8 total)
      expect(legacyFin.children).toHaveLength(8);
    } finally {
      geomLib.dispose();
      yarnMat.dispose();
      woodMat.dispose();
    }
  });

  it("tags stitchPartId matching cp.graph.nodes.length on hood, nose, goggles, and earmuffs InstancedMeshes and highlights single stitches", () => {
    const preset = PATTERN_PRESETS.find((p) => p.id === "snowman-body")!;
    const compiled = preset.parts!.map((part) => compileAccessoryPart(part, "yu"));
    const byId = new Map(compiled.map((cp) => [cp.part.id, cp]));
    const visible = new Set(preset.parts!.map((p) => p.id));
    const lm = makeSyntheticLandmarks();
    const geomLib = createStitchGeometryLibrary();
    const yarnMat = new THREE.MeshPhysicalMaterial({ color: "#ffffff" });
    const woodMat = new THREE.MeshStandardMaterial({ color: "#d4b48c" });

    try {
      const hoodTargetIdx = 12;
      const hoodTargetRound = byId.get("hood")!.graph.nodes[hoodTargetIdx].round;
      const group = buildSnowmanAssemblySceneGroup(
        compiled,
        visible,
        false,
        lm,
        geomLib,
        yarnMat,
        woodMat,
        "yu",
        undefined,
        "hood",
        hoodTargetRound,
        {},
        false,
        hoodTargetIdx
      );

      const expectedTargets: Array<{ childPartId: string; stitchPartId: string }> = [
        { childPartId: "hood", stitchPartId: "hood" },
        { childPartId: "nose", stitchPartId: "nose" },
        { childPartId: "goggles:L", stitchPartId: "goggles" },
        { childPartId: "goggles:R", stitchPartId: "goggles" },
        { childPartId: "earmuffs:L", stitchPartId: "earmuffs" },
        { childPartId: "earmuffs:R", stitchPartId: "earmuffs" }
      ];

      for (const { childPartId, stitchPartId } of expectedTargets) {
        const partGroup = group.children.find((c) => c.userData?.partId === childPartId);
        expect(partGroup, `Missing child group ${childPartId}`).toBeDefined();

        const stitchMeshes: THREE.InstancedMesh[] = [];
        partGroup!.traverse((node) => {
          if (node instanceof THREE.InstancedMesh && node.userData?.stitchPartId === stitchPartId) {
            stitchMeshes.push(node);
          }
        });

        expect(stitchMeshes).toHaveLength(1);
        const mesh = stitchMeshes[0];
        expect(mesh.userData.partId).toBe(childPartId);
        expect(mesh.userData.stitchPartId).toBe(stitchPartId);
        expect(mesh.count).toBe(byId.get(stitchPartId)!.graph.nodes.length);
      }

      // Verify single-stitch gold-amber (#ffcf54) highlight on hood vs gentle round highlight vs dimmed other rounds
      const hoodGroup = group.children.find((c) => c.userData?.partId === "hood")!;
      const hoodMesh = hoodGroup.children.find((c) => c instanceof THREE.InstancedMesh) as THREE.InstancedMesh;
      const hoodNodes = byId.get("hood")!.graph.nodes;
      const hoodBaseHex = byId.get("hood")!.part.baseColor;
      const gold = new THREE.Color("#ffcf54");

      const clickedCol = new THREE.Color();
      hoodMesh.getColorAt(hoodTargetIdx, clickedCol);
      const expectedClicked = new THREE.Color(hoodNodes[hoodTargetIdx].color || hoodBaseHex).lerp(gold, 0.88);
      expect(clickedCol.r).toBeCloseTo(expectedClicked.r, 4);
      expect(clickedCol.g).toBeCloseTo(expectedClicked.g, 4);
      expect(clickedCol.b).toBeCloseTo(expectedClicked.b, 4);

      const sameRoundIdx = hoodNodes.findIndex((n, idx) => idx !== hoodTargetIdx && n.round === hoodTargetRound);
      const sameRoundCol = new THREE.Color();
      hoodMesh.getColorAt(sameRoundIdx, sameRoundCol);
      const expectedSameRound = new THREE.Color(hoodNodes[sameRoundIdx].color || hoodBaseHex).lerp(gold, 0.35);
      expect(sameRoundCol.r).toBeCloseTo(expectedSameRound.r, 4);
      expect(sameRoundCol.g).toBeCloseTo(expectedSameRound.g, 4);
      expect(sameRoundCol.b).toBeCloseTo(expectedSameRound.b, 4);

      const otherRoundIdx = hoodNodes.findIndex((n) => n.round !== hoodTargetRound);
      const otherRoundCol = new THREE.Color();
      hoodMesh.getColorAt(otherRoundIdx, otherRoundCol);
      const expectedOther = new THREE.Color(hoodNodes[otherRoundIdx].color || hoodBaseHex).multiplyScalar(0.78);
      expect(otherRoundCol.r).toBeCloseTo(expectedOther.r, 4);
      expect(otherRoundCol.g).toBeCloseTo(expectedOther.g, 4);
      expect(otherRoundCol.b).toBeCloseTo(expectedOther.b, 4);

      // Verify non-highlighted part (nose) keeps its un-dimmed base color
      const noseGroup = group.children.find((c) => c.userData?.partId === "nose")!;
      const noseMesh = noseGroup.children.find((c) => c instanceof THREE.InstancedMesh) as THREE.InstancedMesh;
      const noseCol = new THREE.Color();
      noseMesh.getColorAt(0, noseCol);
      const expectedNose = new THREE.Color(byId.get("nose")!.graph.nodes[0].color || byId.get("nose")!.part.baseColor);
      expect(noseCol.r).toBeCloseTo(expectedNose.r, 4);
      expect(noseCol.g).toBeCloseTo(expectedNose.g, 4);
      expect(noseCol.b).toBeCloseTo(expectedNose.b, 4);

      // Verify side-qualified highlightPartId ("goggles:L") resolves baseId ("goggles") for stitch highlighting
      const goggleIdx = 3;
      const goggleGroup = buildSnowmanAssemblySceneGroup(
        compiled,
        visible,
        false,
        lm,
        geomLib,
        yarnMat,
        woodMat,
        "yu",
        undefined,
        "goggles:L",
        -1,
        {},
        false,
        goggleIdx
      );
      const gogLeft = goggleGroup.children.find((c) => c.userData?.partId === "goggles:L")!;
      const gogMesh = gogLeft.children.find((c) => c instanceof THREE.InstancedMesh) as THREE.InstancedMesh;
      const gogClickedCol = new THREE.Color();
      gogMesh.getColorAt(goggleIdx, gogClickedCol);
      const gogBase = byId.get("goggles")!.graph.nodes[goggleIdx].color || byId.get("goggles")!.part.baseColor;
      const expectedGogClicked = new THREE.Color(gogBase).lerp(gold, 0.88);
      expect(gogClickedCol.r).toBeCloseTo(expectedGogClicked.r, 4);
      expect(gogClickedCol.g).toBeCloseTo(expectedGogClicked.g, 4);
      expect(gogClickedCol.b).toBeCloseTo(expectedGogClicked.b, 4);
    } finally {
      geomLib.dispose();
      yarnMat.dispose();
      woodMat.dispose();
    }
  }, 15000);

  it("applies mirrored 3-axis XYZ rotations (pitchDeg, yawDeg, rollDeg) on earmuffs, goggles, arms, nose, and hood", () => {
    const preset = PATTERN_PRESETS.find((p) => p.id === "snowman-body")!;
    const compiled = preset.parts!.map((part) => compileAccessoryPart(part, "yu"));
    const visible = new Set(preset.parts!.map((p) => p.id));
    const lm = makeSyntheticLandmarks();
    const geomLib = createStitchGeometryLibrary();
    const yarnMat = new THREE.MeshPhysicalMaterial({ color: "#ffffff" });
    const woodMat = new THREE.MeshStandardMaterial({ color: "#d4b48c" });

    try {
      const earTf = makeTransform({ pitchDeg: 15, yawDeg: 24, rollDeg: 32 });
      const gogTf = makeTransform({ pitchDeg: -10, yawDeg: 18, rollDeg: 22 });
      const armTf = makeTransform({ pitchDeg: 12, yawDeg: 20, rollDeg: 28 });
      const noseTf = makeTransform({ pitchDeg: 14, yawDeg: -16, rollDeg: 9 });
      const hoodTf = makeTransform({ yawDeg: 11, rollDeg: -7 });

      let transforms: Record<string, PartTransform> = {};
      transforms = applySymmetryTransform(transforms, "earmuffs:R", earTf, true);
      transforms = applySymmetryTransform(transforms, "goggles:R", gogTf, true);
      transforms = applySymmetryTransform(transforms, "arms:R", armTf, true);
      transforms = applySymmetryTransform(transforms, "nose", noseTf, true);
      transforms = applySymmetryTransform(transforms, "hood", hoodTf, true);

      const group = buildSnowmanAssemblySceneGroup(
        compiled,
        visible,
        false,
        lm,
        geomLib,
        yarnMat,
        woodMat,
        "yu",
        undefined,
        undefined,
        -1,
        transforms
      );

      // Earmuffs: mirrored Y & Z rotations + visibly tilted outward normal across midline x = hc.x
      const earL = group.children.find((c) => c.userData?.partId === "earmuffs:L")!;
      const earR = group.children.find((c) => c.userData?.partId === "earmuffs:R")!;
      expect(earL.rotation.x).toBeCloseTo(earR.rotation.x, 5);
      expect(earL.rotation.y).toBeCloseTo(-earR.rotation.y, 5);
      expect(earL.rotation.z).toBeCloseTo(-earR.rotation.z, 5);
      expect(Math.abs(earR.rotation.z)).toBeCloseTo((32 * Math.PI) / 180, 5);

      earL.updateMatrixWorld();
      earR.updateMatrixWorld();
      const earNormL = new THREE.Vector3(0, 0, 1).applyQuaternion(earL.quaternion);
      const earNormR = new THREE.Vector3(0, 0, 1).applyQuaternion(earR.quaternion);
      // Roll visibly tilts both earmuff discs upward symmetrically (y > 0.45), yaw swings them forward/back symmetrically!
      expect(earNormL.x).toBeCloseTo(-earNormR.x, 5);
      expect(earNormL.y).toBeCloseTo(earNormR.y, 5);
      expect(earNormL.z).toBeCloseTo(earNormR.z, 5);
      expect(earNormR.y).toBeGreaterThan(0.45);
      expect(Math.abs(earNormR.z)).toBeGreaterThan(0.1);

      // Goggles: mirrored world-space normal & up axes
      const gogL = group.children.find((c) => c.userData?.partId === "goggles:L")!;
      const gogR = group.children.find((c) => c.userData?.partId === "goggles:R")!;
      const gogNormL = new THREE.Vector3(0, 0, 1).applyQuaternion(gogL.quaternion);
      const gogNormR = new THREE.Vector3(0, 0, 1).applyQuaternion(gogR.quaternion);
      expect(gogNormL.x).toBeCloseTo(-gogNormR.x, 5);
      expect(gogNormL.y).toBeCloseTo(gogNormR.y, 5);
      expect(gogNormL.z).toBeCloseTo(gogNormR.z, 5);

      // Arms: mirrored shoulder-pivot rotations
      const armL = group.children.find((c) => c.userData?.partId === "arms:L")!;
      const armR = group.children.find((c) => c.userData?.partId === "arms:R")!;
      expect(armL.rotation.x).toBeCloseTo(armR.rotation.x, 5);
      expect(armL.rotation.y).toBeCloseTo(-armR.rotation.y, 5);
      expect(armL.rotation.z).toBeCloseTo(-armR.rotation.z, 5);

      // Nose: direct 3-axis Euler rotation
      const nose = group.children.find((c) => c.userData?.partId === "nose")!;
      expect(nose.rotation.x).toBeCloseTo(-0.06 + (14 * Math.PI) / 180, 5);
      expect(nose.rotation.y).toBeCloseTo((-16 * Math.PI) / 180, 5);
      expect(nose.rotation.z).toBeCloseTo((9 * Math.PI) / 180, 5);

      // Hood: pivoted cleanly around headCenter with (0, yawRad, rollRad)
      const hood = group.children.find((c) => c.userData?.partId === "hood")!;
      expect(hood.position.distanceTo(lm.headCenter)).toBeCloseTo(0, 5);
      expect(hood.rotation.x).toBeCloseTo(0, 5);
      expect(hood.rotation.y).toBeCloseTo((11 * Math.PI) / 180, 5);
      expect(hood.rotation.z).toBeCloseTo((-7 * Math.PI) / 180, 5);
    } finally {
      geomLib.dispose();
      yarnMat.dispose();
      woodMat.dispose();
    }
  }, 15000);

  it("seats earmuffs, goggles, carrot nose, wooden buttons, and twig arms flush onto generic CollisionShell (never buried, never floating)", () => {
    const preset = PATTERN_PRESETS.find((p) => p.id === "snowman-body")!;
    const bodyGraph = buildTopology(
      validateParsedPattern(parsePattern(preset.patternCn, "cn", preset.baseColor))
    );
    const hoodPart = preset.parts!.find((p) => p.id === "hood")!;
    const hoodGraph = buildTopology(
      validateParsedPattern(parsePattern(hoodPart.patternCn, "cn", hoodPart.baseColor))
    );

    const solver = new YarnPhysicsSolver();
    solver.loadTopology(bodyGraph, preset.physics);
    solver.setHoodOverlay(hoodGraph);
    for (let i = 0; i < 12; i++) solver.step(2);

    const lm = extractSnowmanLandmarks(bodyGraph, solver.pos)!;
    expect(lm).not.toBeNull();
    const liveBodyPos = solver.pos;
    const liveHoodPos = solver.hoodCloth.pos;

    const compiled = preset.parts!.map((part) => compileAccessoryPart(part, "yu"));
    const visibleAll = new Set(preset.parts!.map((p) => p.id));
    const geomLib = createStitchGeometryLibrary();
    const yarnMat = new THREE.MeshPhysicalMaterial({ color: "#ffffff" });
    const woodMat = new THREE.MeshStandardMaterial({ color: "#d4b48c" });

    try {
      const profile = computeLayerThicknessProfile(1.0);
      const bodyLayer = {
        label: "body",
        graph: bodyGraph,
        positions: liveBodyPos,
        outerThickness: profile.body,
        closedEndCaps: true
      };
      const bodyShell = buildCollisionShell([bodyLayer]);
      const dressedShell = buildCollisionShell([
        bodyLayer,
        {
          label: "hood",
          graph: hoodGraph,
          positions: liveHoodPos,
          outerThickness: profile.hood,
          closedEndCaps: false
        }
      ]);

      const group = buildSnowmanAssemblySceneGroup(
        compiled,
        visibleAll,
        true,
        lm,
        geomLib,
        yarnMat,
        woodMat,
        "yu",
        liveHoodPos,
        undefined,
        -1,
        {},
        false,
        -1,
        liveBodyPos,
        bodyGraph
      );

      // 1. Earmuffs seat flush onto dressedShell ("hood" outer skin) symmetrically without clipping, floating, or peeking back pad!
      const earL = group.children.find((c) => c.userData?.partId === "earmuffs:L")!;
      const earR = group.children.find((c) => c.userData?.partId === "earmuffs:R")!;
      expect((earL.position.x + earR.position.x) * 0.5).toBeCloseTo(lm.headCenter.x, 5);
      const earHitL = dressedShell.queryNearest(earL.position)!;
      const earHitR = dressedShell.queryNearest(earR.position)!;
      expect(earHitL.signedDist).toBeGreaterThanOrEqual(-0.08);
      expect(earHitL.signedDist).toBeLessThan(0.25);
      expect(earHitR.signedDist).toBeGreaterThanOrEqual(-0.08);
      expect(earHitR.signedDist).toBeLessThan(0.25);
      // Inner earmuff pad sits strictly at z > 0 (never pokes behind the crocheted R2 rim!)
      const earPad = earR.children.find(
        (c) => c instanceof THREE.Mesh && !(c instanceof THREE.InstancedMesh)
      ) as THREE.Mesh;
      expect(earPad).toBeDefined();
      earPad.geometry.computeBoundingBox();
      const padBackZ = earPad.position.z + earPad.geometry.boundingBox!.min.z * earPad.scale.z;
      expect(padBackZ).toBeGreaterThan(0);

      // 2. Goggles seat flush onto dressedShell forehead skin symmetrically (zero gap, zero burial!)
      const gogL = group.children.find((c) => c.userData?.partId === "goggles:L")!;
      const gogR = group.children.find((c) => c.userData?.partId === "goggles:R")!;
      expect((gogL.position.x + gogR.position.x) * 0.5).toBeCloseTo(lm.headCenter.x, 5);
      const gogHitL = dressedShell.queryNearest(gogL.position)!;
      const gogHitR = dressedShell.queryNearest(gogR.position)!;
      expect(gogHitL.signedDist).toBeGreaterThanOrEqual(-0.05);
      expect(gogHitL.signedDist).toBeLessThan(0.25);
      expect(gogHitR.signedDist).toBeGreaterThanOrEqual(-0.05);
      expect(gogHitR.signedDist).toBeLessThan(0.25);

      // 3. Carrot nose base seats flush onto bodyShell white face skin (signedDist ~ 0.02)
      const nose = group.children.find((c) => c.userData?.partId === "nose")!;
      const noseHit = bodyShell.queryNearest(nose.position)!;
      expect(noseHit.signedDist).toBeGreaterThanOrEqual(0.0);
      expect(noseHit.signedDist).toBeLessThan(0.15);

      // 4. Wooden belly buttons sit PROUDLY ON TOP of bodyShell white belly yarn (signedDist >= 0.08 -> NEVER buried, <= 0.25 -> NEVER floating!)
      const finishing = group.children.find((c) => c.userData?.partId === "finishing")!;
      const buttonGroups = finishing.children.filter((c) => c.name !== "physics-neck-scarf");
      expect(buttonGroups).toHaveLength(2);
      for (const btn of buttonGroups) {
        const btnHit = bodyShell.queryNearest(btn.position)!;
        expect(btnHit.signedDist).toBeGreaterThanOrEqual(0.08);
        expect(btnHit.signedDist).toBeLessThanOrEqual(0.25);
      }

      // 5. When hood is hidden, earmuffs & goggles drop cleanly down onto the bare bodyShell skin!
      const visibleNoHood = new Set(["nose", "earmuffs", "goggles", "arms"]);
      const bareGroup = buildSnowmanAssemblySceneGroup(
        compiled,
        visibleNoHood,
        false,
        lm,
        geomLib,
        yarnMat,
        woodMat,
        "yu",
        liveHoodPos,
        undefined,
        -1,
        {},
        false,
        -1,
        liveBodyPos,
        bodyGraph
      );
      const bareEarR = bareGroup.children.find((c) => c.userData?.partId === "earmuffs:R")!;
      const bareGogR = bareGroup.children.find((c) => c.userData?.partId === "goggles:R")!;
      expect(bareEarR.position.x).toBeLessThan(earR.position.x - 0.15);
      expect(bareGogR.position.distanceTo(lm.headCenter)).toBeLessThan(gogR.position.distanceTo(lm.headCenter) - 0.15);
      expect(bodyShell.queryNearest(bareEarR.position)!.signedDist).toBeLessThan(0.25);
      expect(bodyShell.queryNearest(bareGogR.position)!.signedDist).toBeLessThan(0.25);

      // 6. Earmuffs preserve exact mirror symmetry with dressedShell + non-zero 3-axis XYZ rotation (`premultiply` path!)
      const earRotTfs = applySymmetryTransform(
        {},
        "earmuffs:R",
        makeTransform({ pitchDeg: 14, yawDeg: 22, rollDeg: 26 }),
        true
      );
      const rotShellGroup = buildSnowmanAssemblySceneGroup(
        compiled,
        visibleAll,
        false,
        lm,
        geomLib,
        yarnMat,
        woodMat,
        "yu",
        liveHoodPos,
        undefined,
        -1,
        earRotTfs,
        false,
        -1,
        liveBodyPos,
        bodyGraph
      );
      const rEarL = rotShellGroup.children.find((c) => c.userData?.partId === "earmuffs:L")!;
      const rEarR = rotShellGroup.children.find((c) => c.userData?.partId === "earmuffs:R")!;
      const rNormL = new THREE.Vector3(0, 0, 1).applyQuaternion(rEarL.quaternion);
      const rNormR = new THREE.Vector3(0, 0, 1).applyQuaternion(rEarR.quaternion);
      expect(rNormL.x).toBeCloseTo(-rNormR.x, 5);
      expect(rNormL.y).toBeCloseTo(rNormR.y, 5);
      expect(rNormL.z).toBeCloseTo(rNormR.z, 5);
    } finally {
      geomLib.dispose();
      yarnMat.dispose();
      woodMat.dispose();
    }
  }, 20000);

  it("renders crisp 1D capsule LineSegments wireframes for every accessory with zero InstancedMeshes when skeletonMode is true", () => {
    const preset = PATTERN_PRESETS.find((p) => p.id === "snowman-body")!;
    const bodyGraph = buildTopology(
      validateParsedPattern(parsePattern(preset.patternCn, "cn", preset.baseColor))
    );
    const hoodPart = preset.parts!.find((p) => p.id === "hood")!;
    const hoodGraph = buildTopology(
      validateParsedPattern(parsePattern(hoodPart.patternCn, "cn", hoodPart.baseColor))
    );
    const solver = new YarnPhysicsSolver();
    solver.loadTopology(bodyGraph, preset.physics);
    solver.setHoodOverlay(hoodGraph);
    for (let i = 0; i < 8; i++) solver.step(2);

    const lm = extractSnowmanLandmarks(bodyGraph, solver.pos)!;
    const compiled = preset.parts!.map((part) => compileAccessoryPart(part, "yu"));
    const visibleAll = new Set(preset.parts!.map((p) => p.id));
    const geomLib = createStitchGeometryLibrary();
    const yarnMat = new THREE.MeshPhysicalMaterial({ color: "#ffffff" });
    const woodMat = new THREE.MeshStandardMaterial({ color: "#d4b48c" });

    try {
      const skelGroup = buildSnowmanAssemblySceneGroup(
        compiled,
        visibleAll,
        true,
        lm,
        geomLib,
        yarnMat,
        woodMat,
        "yu",
        solver.hoodCloth.pos,
        undefined,
        -1,
        {},
        false,
        -1,
        solver.pos,
        bodyGraph,
        true
      );

      // Zero InstancedMeshes and zero non-halo solid Mesh primitives anywhere in skeleton mode!
      // By default Mode C ("skeleton") attaches translucent non-blocking Yellow Halo shells (`userData.isYellowHalo = true`)!
      let instancedCount = 0;
      let solidNonHaloMeshCount = 0;
      let yellowHaloCount = 0;
      let totalLineSegments = 0;
      const raycaster = new THREE.Raycaster(
        new THREE.Vector3(0, lm.headCenter.y, 20),
        new THREE.Vector3(0, 0, -1)
      );
      skelGroup.updateMatrixWorld(true);
      skelGroup.traverse((obj) => {
        if (obj instanceof THREE.InstancedMesh) {
          instancedCount++;
        } else if (obj instanceof THREE.Mesh) {
          if (obj.userData?.isYellowHalo) {
            yellowHaloCount++;
            const mat = obj.material as THREE.MeshBasicMaterial;
            expect(mat.transparent).toBe(true);
            expect(mat.depthWrite).toBe(false);
            // Non-blocking raycast: translucent Yellow Halo NEVER steals part clicks!
            const hits: THREE.Intersection[] = [];
            obj.raycast(raycaster, hits);
            expect(hits).toHaveLength(0);
          } else {
            solidNonHaloMeshCount++;
          }
        } else if (obj instanceof THREE.LineSegments) {
          totalLineSegments++;
          const posAttr = obj.geometry.getAttribute("position") as THREE.BufferAttribute;
          expect(posAttr.count).toBeGreaterThanOrEqual(2);
          for (let i = 0; i < posAttr.array.length; i++) {
            expect(Number.isFinite(posAttr.array[i])).toBe(true);
          }
        }
      });
      expect(instancedCount).toBe(0);
      expect(solidNonHaloMeshCount).toBe(0);
      expect(yellowHaloCount).toBeGreaterThanOrEqual(10);
      expect(totalLineSegments).toBeGreaterThanOrEqual(10);

      // When showYellowHalo is explicitly false, skeleton mode renders pure 1D LineSegments with 0 Meshes!
      const pureWireGroup = buildSnowmanAssemblySceneGroup(
        compiled,
        visibleAll,
        true,
        lm,
        geomLib,
        yarnMat,
        woodMat,
        "yu",
        solver.hoodCloth.pos,
        undefined,
        -1,
        {},
        false,
        -1,
        solver.pos,
        bodyGraph,
        { renderMode: "skeleton", showYellowHalo: false }
      );
      let pureWireMeshCount = 0;
      pureWireGroup.traverse((obj) => {
        if (obj instanceof THREE.Mesh) pureWireMeshCount++;
      });
      expect(pureWireMeshCount).toBe(0);

      // Every visible accessory part group contains valid LineSegments tagged with its exact partId
      const expectedPartIds = [
        "hood",
        "nose",
        "earmuffs:L",
        "earmuffs:R",
        "goggles:L",
        "goggles:R",
        "arms:L",
        "arms:R",
        "finishing"
      ];
      for (const pid of expectedPartIds) {
        const partChild = skelGroup.children.find((c) => c.userData?.partId === pid);
        expect(partChild, `Missing skeleton part ${pid}`).toBeDefined();
        let lineCount = 0;
        partChild!.traverse((n) => {
          if (n instanceof THREE.LineSegments) lineCount++;
        });
        expect(lineCount, `Part ${pid} has no LineSegments`).toBeGreaterThanOrEqual(1);
      }

      // Goggles bridge exists as a non-blocking LineSegments child without userData.partId
      const bridgeWire = skelGroup.children.find((c) => c.name === "goggles:bridge");
      expect(bridgeWire).toBeInstanceOf(THREE.LineSegments);
      expect(bridgeWire!.userData.partId).toBeUndefined();
    } finally {
      geomLib.dispose();
      yarnMat.dispose();
      woodMat.dispose();
    }
  }, 20000);

  it("enforces Mode B Yellow-Halo normal clamp (<= R_slab) and builds Mode A continuous knit-mesh surfaces with triToNodeId", () => {
    const preset = PATTERN_PRESETS.find((p) => p.id === "snowman-body")!;
    const bodyGraph = buildTopology(
      validateParsedPattern(parsePattern(preset.patternCn, "cn", preset.baseColor))
    );
    const hoodPart = preset.parts!.find((p) => p.id === "hood")!;
    const hoodGraph = buildTopology(
      validateParsedPattern(parsePattern(hoodPart.patternCn, "cn", hoodPart.baseColor))
    );
    const solver = new YarnPhysicsSolver();
    solver.loadTopology(bodyGraph, preset.physics);
    solver.setHoodOverlay(hoodGraph);
    for (let i = 0; i < 8; i++) solver.step(2);

    const lm = extractSnowmanLandmarks(bodyGraph, solver.pos)!;
    const compiled = preset.parts!.map((part) => compileAccessoryPart(part, "yu"));
    const byId = new Map(compiled.map((c) => [c.part.id, c]));
    const visibleAll = new Set(preset.parts!.map((p) => p.id));
    const geomLib = createStitchGeometryLibrary();
    const yarnMat = new THREE.MeshPhysicalMaterial({ color: "#ffffff" });
    const woodMat = new THREE.MeshStandardMaterial({ color: "#d4b48c" });

    try {
      const profile = computeLayerThicknessProfile(1.0);
      const scThick = geomLib.getMeasuredThickness("sc", "yu");
      const chThick = geomLib.getMeasuredThickness("ch", "yu");

      // 1. Mode B ("yarn"): EVERY instanced stitch layer stays strictly inside its Yellow Halo `R_slab`!
      const modeB = buildSnowmanAssemblySceneGroup(
        compiled,
        visibleAll,
        true,
        lm,
        geomLib,
        yarnMat,
        woodMat,
        "yu",
        solver.hoodCloth.pos,
        undefined,
        -1,
        {},
        false,
        -1,
        solver.pos,
        bodyGraph,
        { renderMode: "yarn", yarnPlumpness: 1.0 }
      );

      const expectedModeBClamps: Array<{
        partId: string;
        slab: number;
        measuredOuter: number;
        parentScale: number;
      }> = [
        { partId: "hood", slab: profile.hood, measuredOuter: scThick.outer, parentScale: 1.0 },
        { partId: "nose", slab: profile.nose, measuredOuter: scThick.outer, parentScale: 1.0 },
        { partId: "earmuffs:L", slab: profile.earmuff, measuredOuter: scThick.outer, parentScale: 1.12 },
        { partId: "earmuffs:R", slab: profile.earmuff, measuredOuter: scThick.outer, parentScale: 1.12 },
        { partId: "goggles:L", slab: profile.goggle, measuredOuter: scThick.outer, parentScale: 0.92 },
        { partId: "goggles:R", slab: profile.goggle, measuredOuter: scThick.outer, parentScale: 0.92 },
        { partId: "arms:R", slab: profile.arm, measuredOuter: chThick.outer, parentScale: 1.0 }
      ];

      for (const { partId, slab, measuredOuter, parentScale } of expectedModeBClamps) {
        const partChild = modeB.children.find((c) => c.userData?.partId === partId)!;
        expect(partChild, `Missing Mode B part ${partId}`).toBeDefined();
        let foundInstanced = 0;
        partChild.traverse((node) => {
          if (node instanceof THREE.InstancedMesh) {
            foundInstanced++;
            const maxExt = measureMaxInstancedNormalExtent(node, measuredOuter, parentScale);
            expect(maxExt, `${partId} normal extent exceeded slab ${slab}`).toBeLessThanOrEqual(
              slab + 1e-4
            );
          }
        });
        expect(foundInstanced).toBeGreaterThanOrEqual(1);
      }

      // 2. Mode A ("knit-mesh"): continuous 1-stitch-per-tile knit surfaces w/ valid `triToNodeId` + striped scarf band!
      const modeA = buildSnowmanAssemblySceneGroup(
        compiled,
        visibleAll,
        true,
        lm,
        geomLib,
        yarnMat,
        woodMat,
        "yu",
        solver.hoodCloth.pos,
        undefined,
        -1,
        {},
        false,
        -1,
        solver.pos,
        bodyGraph,
        {
          renderMode: "knit-mesh",
          yarnPlumpness: 1.0,
          selectedStitch: { partId: "hood", nodeId: 12 }
        }
      );

      const knitSurfaceParts: Array<{ childPartId: string; baseId: string }> = [
        { childPartId: "hood", baseId: "hood" },
        { childPartId: "nose", baseId: "nose" },
        { childPartId: "earmuffs:L", baseId: "earmuffs" },
        { childPartId: "earmuffs:R", baseId: "earmuffs" },
        { childPartId: "goggles:L", baseId: "goggles" },
        { childPartId: "goggles:R", baseId: "goggles" }
      ];

      for (const { childPartId, baseId } of knitSurfaceParts) {
        const partChild = modeA.children.find((c) => c.userData?.partId === childPartId)!;
        expect(partChild, `Missing Mode A part ${childPartId}`).toBeDefined();
        let knitMesh: THREE.Mesh | null = null;
        partChild.traverse((n) => {
          if (n instanceof THREE.Mesh && n.userData?.triToNodeId instanceof Int32Array) {
            knitMesh = n;
          }
        });
        expect(knitMesh, `Mode A part ${childPartId} missing continuous knit mesh`).not.toBeNull();
        const mesh = knitMesh!;
        const triMap = mesh.userData.triToNodeId as Int32Array;
        const maxNodes = byId.get(baseId)!.graph.nodes.length;
        expect(triMap.length).toBeGreaterThan(0);
        for (let t = 0; t < triMap.length; t++) {
          expect(triMap[t]).toBeGreaterThanOrEqual(0);
          expect(triMap[t]).toBeLessThan(maxNodes);
        }
        const posAttr = mesh.geometry.getAttribute("position") as THREE.BufferAttribute;
        expect(posAttr.count).toBe(triMap.length * 3);
        for (let i = 0; i < posAttr.array.length; i++) {
          expect(Number.isFinite(posAttr.array[i])).toBe(true);
        }
        expect(mesh.userData.stitchPartId).toBe(baseId);
      }

      // Mode A finishing contains striped continuous scarf band mesh + 2 wooden buttons
      const finA = modeA.children.find((c) => c.userData?.partId === "finishing")!;
      let scarfBand: THREE.Mesh | null = null;
      finA.traverse((n) => {
        if (n instanceof THREE.Mesh && n.name === "scarf-knit-band") scarfBand = n;
      });
      expect(scarfBand).not.toBeNull();
      const bandPos = scarfBand!.geometry.getAttribute("position") as THREE.BufferAttribute;
      expect(bandPos.count).toBeGreaterThan(60);
      for (let i = 0; i < bandPos.array.length; i++) {
        expect(Number.isFinite(bandPos.array[i])).toBe(true);
      }
      // Cohesive non-blocking goggles:bridge and bilateral twig arms remain present in Mode A
      expect(modeA.children.find((c) => c.name === "goggles:bridge")).toBeInstanceOf(THREE.Mesh);
      expect(modeA.children.find((c) => c.userData?.partId === "arms:L")).toBeDefined();
      expect(modeA.children.find((c) => c.userData?.partId === "arms:R")).toBeDefined();
    } finally {
      geomLib.dispose();
      yarnMat.dispose();
      woodMat.dispose();
    }
  }, 20000);
});
