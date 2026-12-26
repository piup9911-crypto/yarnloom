import { describe, expect, it } from "vitest";
import { parsePattern } from "../src/core/parser";
import { PATTERN_PRESETS } from "../src/core/presets";
import { buildTopology } from "../src/core/topology";
import { validateParsedPattern } from "../src/core/validator";
import { YarnPhysicsSolver } from "../src/physics/solver";
import { buildYellowHaloShellMesh } from "../src/render/knit-surface-mesh";
import { buildSolidKnitClothMesh } from "../src/render/solid-knit-cloth";
import { createStitchGeometryLibrary } from "../src/render/stitch-geometry";

function measureRoundRadii(
  pos: Float32Array,
  start: number,
  count: number
): { minR: number; maxR: number; meanR: number; meanY: number } {
  let cx = 0, cz = 0, cy = 0;
  for (let k = 0; k < count; k++) {
    const o = (start + k) * 3;
    cx += pos[o];
    cy += pos[o + 1];
    cz += pos[o + 2];
  }
  cx /= count;
  cy /= count;
  cz /= count;
  let minR = Infinity;
  let maxR = 0;
  let sumR = 0;
  for (let k = 0; k < count; k++) {
    const o = (start + k) * 3;
    const r = Math.hypot(pos[o] - cx, pos[o + 2] - cz);
    if (r < minR) minR = r;
    if (r > maxR) maxR = r;
    sumR += r;
  }
  return { minR, maxR, meanR: sumR / count, meanY: cy };
}

function measureMaxTriangleEdge(mesh: {
  geometry: {
    index: { count: number; array: ArrayLike<number> } | null;
    getAttribute: (name: string) => unknown;
  };
}): number {
  const attr = mesh.geometry.getAttribute("position") as { count: number; array: ArrayLike<number> } | undefined;
  if (!attr || attr.count < 3) return 0;
  const a = attr.array;
  const idx = mesh.geometry.index;
  let maxEdge = 0;
  const checkTri = (i0: number, i1: number, i2: number) => {
    const o0 = i0 * 3;
    const o1 = i1 * 3;
    const o2 = i2 * 3;
    const e01 = Math.hypot(a[o1] - a[o0], a[o1 + 1] - a[o0 + 1], a[o1 + 2] - a[o0 + 2]);
    const e12 = Math.hypot(a[o2] - a[o1], a[o2 + 1] - a[o1 + 1], a[o2 + 2] - a[o1 + 2]);
    const e20 = Math.hypot(a[o0] - a[o2], a[o0 + 1] - a[o2 + 1], a[o0 + 2] - a[o2 + 2]);
    if (e01 > maxEdge) maxEdge = e01;
    if (e12 > maxEdge) maxEdge = e12;
    if (e20 > maxEdge) maxEdge = e20;
  };
  if (idx) {
    for (let i = 0; i + 2 < idx.count; i += 3) {
      checkTri(idx.array[i], idx.array[i + 1], idx.array[i + 2]);
    }
  } else {
    for (let i = 0; i + 2 < attr.count; i += 3) {
      checkTri(i, i + 1, i + 2);
    }
  }
  return maxEdge;
}

describe("Phase 2 + 3: Generic Pattern Syntax, Shells, Spikes, Ovals & Secondary Edges", () => {
  it("parses, validates & solves the built-in 5-point star basket preset with crisp star walls and zero air-gap slashes", () => {
    const preset = PATTERN_PRESETS.find((p) => p.id === "star-basket");
    expect(preset).toBeDefined();

    const validated = validateParsedPattern(parsePattern(preset!.patternCn, "cn", preset!.baseColor));
    expect(validated.diagnostics.filter((d) => d.severity === "error")).toHaveLength(0);
    expect(validated.diagnostics.filter((d) => d.code === "UNKNOWN_TOKEN")).toHaveLength(0);

    // Expected rounds: R1(15), R2(45), R3(65), R4(65), R5(65), R6(65), R7(65), R8(65), R9(65), R10(65), R3补边(65)
    expect(validated.rounds.map((r) => r.outCount)).toEqual([
      15, 45, 65, 65, 65, 65, 65, 65, 65, 65, 65
    ]);
    expect(validated.rounds[0].chainRingSize).toBe(8);
    expect(validated.rounds[2].startParentOffset).toBe(1);
    expect(validated.rounds[3].defaultLoopMod).toBe("blo");
    expect(validated.rounds[10].surfaceAttachRound).toBe(2);

    const graph = buildTopology(validated);
    // R5 & R6 must contain SPK spike stitches anchoring 2 rounds down (r - 2)
    const r5Range = graph.roundRanges[4];
    const r5Spikes = graph.nodes
      .slice(r5Range.start, r5Range.start + r5Range.count)
      .filter((n) => n.isSpike);
    expect(r5Spikes.length).toBeGreaterThanOrEqual(30);
    for (const sp of r5Spikes) {
      expect(sp.parents).toHaveLength(1);
      expect(graph.nodes[sp.parents[0]].round).toBe(2); // R3!
    }

    // Solve physics and verify 3D geometry preserves the 5-point star from base to basket rim!
    const solver = new YarnPhysicsSolver();
    solver.loadTopology(graph, preset!.physics);
    for (let i = 0; i < 40; i++) solver.step(2);

    for (let i = 0; i < solver.pos.length; i++) {
      expect(Number.isFinite(solver.pos[i])).toBe(true);
    }

    const r3Stats = measureRoundRadii(solver.pos, graph.roundRanges[2].start, graph.roundRanges[2].count);
    const r10Stats = measureRoundRadii(solver.pos, graph.roundRanges[9].start, graph.roundRanges[9].count);
    const trimRange = graph.roundRanges[10];
    const trimStats = measureRoundRadii(solver.pos, trimRange.start, trimRange.count);

    // Star base R3 has sharp star tips vs k2 valleys
    expect(r3Stats.maxR / r3Stats.minR).toBeGreaterThan(1.22);
    // BLO 90° wall preserves the 5-point star outline all the way up to the R10 rim without collapsing inward!
    expect(r10Stats.maxR / r10Stats.minR).toBeGreaterThan(1.18);
    expect(r10Stats.minR).toBeGreaterThan(r3Stats.minR * 0.94);
    // Wall stands upright cleanly above flat star base
    expect(Math.abs(r10Stats.meanY - r3Stats.meanY)).toBeGreaterThan(3.5);
    // Secondary R3 rim trim hugs R3 cleanly (NOT floating up at R10!)
    expect(Math.abs(trimStats.meanY - r3Stats.meanY)).toBeLessThan(1.2);

    // Yellow Halo & Solid Knit Cloth MUST NOT draw diagonal air-gap bands from R10 rim back to R3 trim!
    const halo = buildYellowHaloShellMesh(graph, solver.pos, 0.28);
    const cloth = buildSolidKnitClothMesh({
      graph,
      positions: solver.pos,
      yarnStyle: "yu",
      slabRadius: 0.28,
      doubleSidedSolid: true
    });
    expect(measureMaxTriangleEdge(cloth)).toBeLessThan(3.5);
    expect(measureMaxTriangleEdge(halo)).toBeLessThan(5.0);
    // Explicitly verify ZERO triangles in Yellow Halo span the full basket wall height (R10 rim -> R3 trim)
    const hPos = halo.geometry.getAttribute("position").array;
    const hIdx = halo.geometry.index!;
    let maxTriDeltaY = 0;
    for (let i = 0; i + 2 < hIdx.count; i += 3) {
      const y0 = hPos[hIdx.array[i] * 3 + 1];
      const y1 = hPos[hIdx.array[i + 1] * 3 + 1];
      const y2 = hPos[hIdx.array[i + 2] * 3 + 1];
      const dy = Math.max(y0, y1, y2) - Math.min(y0, y1, y2);
      if (dy > maxTriDeltaY) maxTriDeltaY = dy;
    }
    expect(maxTriDeltaY).toBeLessThan(2.5);
    halo.geometry.dispose();
    cloth.geometry.dispose();
  });

  it("parses oval foundation chain, [4X] shell, S slip-stitch & 2-stitch PUFFA puff clusters cleanly", () => {
    const pawPattern = [
      "R1: 5ch（回到倒数第二个单山钩）：V, 2X, [4X], 2X, V",
      "R2: 2V, 2X, 4V, 2X, 2V",
      "R3: 20S",
      "R4: 6X, 4个枣形针（2个针目钩一个枣形针，即一个针目钩2个未完成的中长针）, 6X",
      "R5: 6X, 4X（钩内半针）, 6X",
      "R6-7: 16X"
    ].join("\n");

    const validated = validateParsedPattern(parsePattern(pawPattern, "cn", "#3a3533"));
    expect(validated.diagnostics.filter((d) => d.severity === "error")).toHaveLength(0);
    expect(validated.rounds.map((r) => r.outCount)).toEqual([12, 20, 20, 16, 16, 16, 16]);
    expect(validated.rounds[0].ovalChainLength).toBe(5);
    expect(validated.rounds[2].ops.every((o) => o.code === "SL")).toBe(true);
    expect(validated.rounds[3].ops.filter((o) => o.code === "PUFFA")).toHaveLength(4);

    const graph = buildTopology(validated);
    const solver = new YarnPhysicsSolver();
    solver.loadTopology(graph, { stuffing: 0.25 });
    for (let i = 0; i < 20; i++) solver.step(2);

    // Verify oval elongation on R1/R2
    const r1 = graph.roundRanges[0];
    let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
    for (let k = 0; k < r1.count; k++) {
      const o = (r1.start + k) * 3;
      minX = Math.min(minX, solver.pos[o]);
      maxX = Math.max(maxX, solver.pos[o]);
      minZ = Math.min(minZ, solver.pos[o + 2]);
      maxZ = Math.max(maxZ, solver.pos[o + 2]);
    }
    const spanX = maxX - minX;
    const spanZ = maxZ - minZ;
    expect(Math.max(spanX, spanZ) / Math.max(0.1, Math.min(spanX, spanZ))).toBeGreaterThan(1.15);

    // Verify 3D puff stitch geometry builds cleanly
    const lib = createStitchGeometryLibrary();
    const puffGeom = lib.getGeometry("puff", "yu");
    expect(puffGeom.getAttribute("position").count).toBeGreaterThan(100);
    lib.dispose();
  });

  it("supports explicit @edge secondary rim directive and cross-round repeat R7-9: 重复R5-6", () => {
    const pattern = [
      "R1: 6X",
      "R2: 6V",
      "R3: 12X [BLO]",
      "R4: 12X",
      "R5: (X, 下拉短针) 循环",
      "R6: (下拉短针, X) 循环",
      "R7-9: 重复R5-6",
      "@edge R2 FLO: 12SL"
    ].join("\n");

    const validated = validateParsedPattern(parsePattern(pattern, "cn"));
    expect(validated.diagnostics.filter((d) => d.severity === "error")).toHaveLength(0);
    expect(validated.rounds).toHaveLength(10);
    expect(validated.rounds[6].ops[0].code).toBe("X");
    expect(validated.rounds[7].ops[0].code).toBe("SPK");
    expect(validated.rounds[8].ops[0].code).toBe("X");
    expect(validated.rounds[9].surfaceAttachRound).toBe(1);
    expect(validated.rounds[9].outCount).toBe(12);
    expect(validated.rounds[9].ops.every((o) => o.code === "SL")).toBe(true);
  });
});
