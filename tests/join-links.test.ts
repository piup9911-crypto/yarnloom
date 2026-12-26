import * as THREE from "three";
import { describe, expect, it } from "vitest";
import {
  applyJoinLinksToGraph,
  buildLinkDerivedQuads,
  createUserStitchLink,
  extractDefaultJoinLinks,
  formatStitchNodeShortLabel
} from "../src/core/join-links";
import { parsePattern } from "../src/core/parser";
import { PATTERN_PRESETS } from "../src/core/presets";
import { buildTopology } from "../src/core/topology";
import { validateParsedPattern } from "../src/core/validator";
import { YarnPhysicsSolver } from "../src/physics/solver";
import {
  findMagneticSnapNode,
  getLinkPreviewNodePosition,
  pickExistingLinkAtScreen
} from "../src/render/link-editor-overlay";

describe("C4D Magnetic Point-Snap Linker & Custom Join Quad Generation", () => {
  const bunnyPreset = PATTERN_PRESETS.find((p) => p.id === "twin-ear-bunny")!;

  it("auto-proposes mirror-symmetric default seam + front/back saddle links forming 2 clean 4-sided quads", () => {
    const validated = validateParsedPattern(
      parsePattern(bunnyPreset.patternCn, "cn", bunnyPreset.baseColor)
    );
    const graph = buildTopology(validated);
    const defaults = extractDefaultJoinLinks(graph, 0);

    // 1 center slip-stitch seam + 2 mirror-symmetric front/back saddle quad-bridges
    expect(defaults).toHaveLength(3);
    expect(defaults.filter((l) => l.kind === "seam")).toHaveLength(1);
    expect(defaults.filter((l) => l.kind === "quad-bridge")).toHaveLength(2);

    // Verify mirror-symmetric stitch indices on Ear 1 (12 sts) & Ear 2 (12 sts):
    // L[0] <-> R[6] (seam), L[11] <-> R[7] (front), L[1] <-> R[5] (back)
    const idxPairs = defaults.map((l) => [
      graph.nodes[l.nodeA].indexInRound,
      graph.nodes[l.nodeB].indexInRound
    ]);
    expect(idxPairs).toEqual([
      [0, 6],
      [11, 7],
      [1, 5]
    ]);

    // Adjacent link pairs MUST automatically derive at least 2 closed 4-sided saddle quads
    const quads = buildLinkDerivedQuads(graph, defaults);
    expect(quads.length).toBeGreaterThanOrEqual(2);

    // Human-readable bilingual node labels
    expect(formatStitchNodeShortLabel(graph, defaults[0].nodeA, "zh")).toContain("左支");
    expect(formatStitchNodeShortLabel(graph, defaults[0].nodeB, "zh")).toContain("右支");
  });

  it("supports ±1 stitch phase nudge and user custom stitch links driving live XPBD solver cleanly", () => {
    const validated = validateParsedPattern(
      parsePattern(bunnyPreset.patternCn, "cn", bunnyPreset.baseColor)
    );
    const graph = buildTopology(validated);

    // Shift right branch by +1 stitch
    const shifted = extractDefaultJoinLinks(graph, 1);
    expect(graph.nodes[shifted[0].nodeB].indexInRound).toBe(7);

    // Build custom user links (e.g. 2 tight seams + 1 quad-bridge) and confirm into graph
    const rgL = graph.roundRanges[6];
    const rgR = graph.roundRanges[13];
    const customLinks = [
      createUserStitchLink(rgL.start + 0, rgR.start + 6, "seam", 1),
      createUserStitchLink(rgL.start + 11, rgR.start + 7, "quad-bridge", 2),
      createUserStitchLink(rgL.start + 1, rgR.start + 5, "quad-bridge", 3)
    ];
    const nextGraph = applyJoinLinksToGraph(graph, customLinks);
    expect(nextGraph.customJoinLinks).toHaveLength(3);
    expect(nextGraph.joinSeamPairs).toEqual([[rgL.start + 0, rgR.start + 6]]);

    const solver = new YarnPhysicsSolver();
    solver.loadTopology(nextGraph, bunnyPreset.physics);
    for (let i = 0; i < 30; i++) solver.step(2);

    for (let i = 0; i < solver.pos.length; i++) {
      expect(Number.isFinite(solver.pos[i])).toBe(true);
    }

    // Confirmed seam pair locks snugly together (< 0.55)
    const u = rgL.start + 0;
    const v = rgR.start + 6;
    const seamDist = Math.hypot(
      solver.pos[v * 3] - solver.pos[u * 3],
      solver.pos[v * 3 + 1] - solver.pos[u * 3 + 1],
      solver.pos[v * 3 + 2] - solver.pos[u * 3 + 2]
    );
    expect(seamDist).toBeLessThan(0.55);
  });

  it("magnetically snaps cursor to nearest vertex within 28px WITHOUT mutating 3D mesh positions", () => {
    const validated = validateParsedPattern(
      parsePattern(bunnyPreset.patternCn, "cn", bunnyPreset.baseColor)
    );
    const graph = buildTopology(validated);
    const solver = new YarnPhysicsSolver();
    solver.loadTopology(graph, bunnyPreset.physics);
    const posSnapshot = new Float32Array(solver.pos);

    const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 100);
    camera.position.set(0, 4, 18);
    camera.lookAt(0, 2, 0);
    camera.updateMatrixWorld(true);
    camera.updateProjectionMatrix();

    const targetNode = graph.roundRanges[6].start + 11; // Front-inner stitch on Left Ear R7
    const previewPos = getLinkPreviewNodePosition(graph, solver.pos, targetNode, true, new THREE.Vector3());
    const projected = previewPos.clone().project(camera);

    // Offset pointer by ~12px (well inside 28px magnetic snap radius)
    const vpW = 800;
    const vpH = 800;
    const offsetNdcX = projected.x + (12 / vpW) * 2;
    const offsetNdcY = projected.y - (6 / vpH) * 2;

    const hit = findMagneticSnapNode(
      graph,
      solver.pos,
      graph.roundRanges.length,
      camera,
      offsetNdcX,
      offsetNdcY,
      vpW,
      vpH,
      28,
      -1,
      true
    );
    expect(hit).not.toBeNull();
    expect(hit!.screenDistPx).toBeLessThanOrEqual(28);

    // Far away cursor returns null (no false magnetic snap!)
    const miss = findMagneticSnapNode(
      graph,
      solver.pos,
      graph.roundRanges.length,
      camera,
      0.98,
      0.98,
      vpW,
      vpH,
      28,
      -1,
      true
    );
    expect(miss).toBeNull();

    // Screen-space existing wire picking finds link midpoint cleanly
    const defaults = extractDefaultJoinLinks(graph, 0);
    const midA = getLinkPreviewNodePosition(graph, solver.pos, defaults[0].nodeA, true, new THREE.Vector3());
    const midB = getLinkPreviewNodePosition(graph, solver.pos, defaults[0].nodeB, true, new THREE.Vector3());
    const midProj = midA.add(midB).multiplyScalar(0.5).project(camera);
    const pickedId = pickExistingLinkAtScreen(
      graph,
      solver.pos,
      defaults,
      camera,
      midProj.x,
      midProj.y,
      vpW,
      vpH,
      16,
      true
    );
    expect(pickedId).toBe(defaults[0].id);

    // CRITICAL C4D GUARANTEE: Magnetic snap & visualSpread NEVER mutate actual solver vertex positions!
    expect(Array.from(solver.pos)).toEqual(Array.from(posSnapshot));
  });
});
