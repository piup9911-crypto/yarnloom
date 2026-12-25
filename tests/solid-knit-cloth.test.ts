import { describe, expect, it } from "vitest";
import { parsePattern } from "../src/core/parser";
import { PATTERN_PRESETS } from "../src/core/presets";
import { buildTopology } from "../src/core/topology";
import { validateParsedPattern } from "../src/core/validator";
import { YarnPhysicsSolver } from "../src/physics/solver";
import { buildSolidKnitClothMesh } from "../src/render/solid-knit-cloth";
import { compileAccessoryPart } from "../src/render/snowman-assembly";

describe("YarnLoom v2 Solid Double-Sided Thick Knit Cloth Renderer", () => {
  it("builds a watertight pillowed 2x2 subdivided knit cloth for snowman-body with valid triToNodeId and blush", () => {
    const preset = PATTERN_PRESETS.find((p) => p.id === "snowman-body")!;
    const graph = buildTopology(validateParsedPattern(parsePattern(preset.patternCn, "cn", preset.baseColor)));
    const solver = new YarnPhysicsSolver();
    solver.loadTopology(graph, preset.physics);
    for (let i = 0; i < 6; i++) solver.step(2);

    const blushMap = new Float32Array(graph.nodes.length * 4);
    blushMap[0] = 0.92; blushMap[1] = 0.56; blushMap[2] = 0.54; blushMap[3] = 0.65;

    const mesh = buildSolidKnitClothMesh({
      graph,
      positions: solver.pos,
      yarnStyle: "yu",
      slabRadius: 0.26,
      doubleSidedSolid: false,
      closeTopCap: true,
      closeBottomCap: true,
      blushTintMap: blushMap,
      selectedStitchIndex: 12,
      partId: "body",
      stitchPartId: "body"
    });

    const pos = mesh.geometry.getAttribute("position");
    const norm = mesh.geometry.getAttribute("normal");
    const uv = mesh.geometry.getAttribute("uv");
    const triMap = mesh.userData.triToNodeId as Int32Array;

    expect(pos.count).toBeGreaterThan(graph.nodes.length * 12);
    expect(triMap.length).toBe(pos.count / 3);
    for (let i = 0; i < pos.count; i++) {
      expect(Number.isFinite(pos.getX(i))).toBe(true);
      expect(Number.isFinite(norm.getX(i))).toBe(true);
      expect(uv.getX(i)).toBeGreaterThanOrEqual(-1e-4);
      expect(uv.getX(i)).toBeLessThanOrEqual(1 + 1e-4);
    }
    for (let t = 0; t < triMap.length; t++) {
      expect(triMap[t]).toBeGreaterThanOrEqual(0);
      expect(triMap[t]).toBeLessThan(graph.nodes.length);
    }
  });

  it("builds double-sided thick solid knit cloth with rounded rim walls for open hood and flat 2-round earmuff", () => {
    const preset = PATTERN_PRESETS.find((p) => p.id === "snowman-body")!;
    const hoodPart = preset.parts!.find((p) => p.mount === "snowman-hood")!;
    const earPart = preset.parts!.find((p) => p.mount === "snowman-earmuffs")!;
    const bodyGraph = buildTopology(validateParsedPattern(parsePattern(preset.patternCn, "cn", preset.baseColor)));
    const hoodCompiled = compileAccessoryPart(hoodPart, "yu");
    const earCompiled = compileAccessoryPart(earPart, "yu");

    const solver = new YarnPhysicsSolver();
    solver.loadTopology(bodyGraph, preset.physics);
    solver.setHoodOverlay(hoodCompiled.graph);
    for (let i = 0; i < 6; i++) solver.step(2);

    const hoodMesh = buildSolidKnitClothMesh({
      graph: hoodCompiled.graph,
      positions: solver.hoodCloth.pos,
      yarnStyle: "yu",
      slabRadius: 0.22,
      doubleSidedSolid: true,
      firstPartialRound: solver.hoodCloth.firstPartialRound,
      closeTopCap: true,
      closeBottomCap: false,
      partId: "hood",
      stitchPartId: "hood"
    });
    expect(hoodMesh.userData.doubleSidedSolid).toBe(true);
    expect(hoodMesh.geometry.getAttribute("position").count).toBeGreaterThan(2000);

    const earMesh = buildSolidKnitClothMesh({
      graph: earCompiled.graph,
      positions: earCompiled.solvedPos,
      yarnStyle: "yu",
      slabRadius: 0.18,
      doubleSidedSolid: true,
      closeTopCap: true,
      closeBottomCap: false,
      partId: "earmuffs:R",
      stitchPartId: "earmuffs"
    });
    const earPos = earMesh.geometry.getAttribute("position");
    expect(earPos.count).toBeGreaterThan(150);
    for (let i = 0; i < earPos.count; i++) {
      expect(Number.isFinite(earPos.getX(i))).toBe(true);
    }
  });
});
