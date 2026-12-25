import { describe, expect, it } from "vitest";
import { parsePattern } from "../src/core/parser";
import { PATTERN_PRESETS } from "../src/core/presets";
import { buildTopology } from "../src/core/topology";
import { validateParsedPattern } from "../src/core/validator";
import type { YarnStyle } from "../src/core/types";
import { YarnPhysicsSolver } from "../src/physics/solver";

function solvePreset(presetId: string, styleOverride?: YarnStyle) {
  const preset = PATTERN_PRESETS.find((p) => p.id === presetId)!;
  const parsed = validateParsedPattern(parsePattern(preset.patternCn, "cn", preset.baseColor));
  const graph = buildTopology(parsed);
  const solver = new YarnPhysicsSolver();
  const params = styleOverride ? { ...preset.physics, yarnStyle: styleOverride } : preset.physics;
  solver.loadTopology(graph, params);
  solver.step(14);
  return { solver, graph };
}

function boundingBox(pos: Float32Array) {
  let minX = Infinity, maxX = -Infinity;
  let minY = Infinity, maxY = -Infinity;
  let minZ = Infinity, maxZ = -Infinity;
  for (let i = 0; i < pos.length; i += 3) {
    const x = pos[i], y = pos[i + 1], z = pos[i + 2];
    expect(Number.isFinite(x)).toBe(true);
    expect(Number.isFinite(y)).toBe(true);
    expect(Number.isFinite(z)).toBe(true);
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }
  return { dx: maxX - minX, dy: maxY - minY, dz: maxZ - minZ };
}

describe("Inter-Yarn Coupled XPBD + 1D Capsule Physics Solver", () => {
  it("converges all 8 presets cleanly without NaN or numerical blowup", () => {
    for (const preset of PATTERN_PRESETS) {
      const { solver } = solvePreset(preset.id);
      const box = boundingBox(solver.pos);
      expect(box.dx).toBeGreaterThan(0.5);
      expect(box.dx).toBeLessThan(80);
      expect(solver.lastTelemetry.activeNodes).toBeGreaterThan(0);
    }
  }, 15000);

  it("reproduces authentic Yarn-Under (十字短针) 6X / 7X / 8X 8-round disc physics without hardcoded cheats", () => {
    const yu6 = solvePreset("disc-6x-8r", "yu").solver.lastTelemetry;
    const yu7 = solvePreset("disc-7x-8r", "yu").solver.lastTelemetry;
    const yu8 = solvePreset("disc-8x-8r", "yu").solver.lastTelemetry;

    // 6X YU (2π/0.90 ≈ 6.98 > 6) must curl into a bowl with significantly deeper cupDepth than 7X
    expect(yu6.shape.cupDepth).toBeGreaterThan(yu7.shape.cupDepth * 10);
    expect(yu6.shape.verdict).toBe("cupping");

    // 7X YU closely matches flat Euclidean circumference -> crisp flat disc!
    expect(yu7.shape.verdict).toBe("flat");
    expect(yu7.shape.cupDepth).toBeLessThan(0.3);
    expect(yu7.shape.rimWaveAmp).toBeLessThan(0.5);

    // 8X YU exceeds flat circumference -> buckles cleanly into 3D waves!
    expect(yu8.shape.rimWaveAmp).toBeGreaterThan(yu7.shape.rimWaveAmp * 3.0);
    expect(yu8.shape.verdict).toBe("ruffling");
  });

  it("reproduces authentic Yarn-Over (普通短针) shift: 6X lies flat while 8X ruffles strongly", () => {
    const yo6 = solvePreset("disc-6x-8r", "yo").solver.lastTelemetry.shape;
    const yu6 = solvePreset("disc-6x-8r", "yu").solver.lastTelemetry.shape;
    const yo8 = solvePreset("disc-8x-8r", "yo").solver.lastTelemetry.shape;

    // Because YO is wider (~1.045H -> 2π/1.045 ≈ 6.01), YO 6X settles dramatically flatter than YU 6X!
    expect(yo6.cupDepth).toBeLessThan(yu6.cupDepth * 0.4);
    expect(yo6.verdict).toBe("flat");

    // YO 8X has huge circumference excess -> strong ruffling!
    expect(yo8.verdict).toBe("ruffling");
    expect(yo8.rimWaveAmp).toBeGreaterThan(0.6);
  });

  it("propagates yarn pull across neighboring stitches when tugging a single stitch", () => {
    const { solver, graph } = solvePreset("disc-7x-8r", "yu");
    const targetId = graph.roundRanges[5].start;
    const neighborId = targetId + 1;

    const beforeNeighbor = solver.getNodePosition(neighborId);
    const startTarget = solver.getNodePosition(targetId);

    solver.startGrab(targetId, startTarget[0] + 2.4, startTarget[1] + 1.4, startTarget[2]);
    for (let i = 0; i < 15; i++) solver.step(2);
    const afterNeighbor = solver.getNodePosition(neighborId);
    solver.endGrab();

    const disp = Math.hypot(
      afterNeighbor[0] - beforeNeighbor[0],
      afterNeighbor[1] - beforeNeighbor[1],
      afterNeighbor[2] - beforeNeighbor[2]
    );
    expect(disp).toBeGreaterThan(0.3);
  });

  it("keeps open-top stuffed bowls/pouches centered without drifting downward", () => {
    const preset = PATTERN_PRESETS.find((p) => p.id === "blo-basket")!;
    const parsed = validateParsedPattern(parsePattern(preset.patternCn, "cn", preset.baseColor));
    const graph = buildTopology(parsed);
    const solver = new YarnPhysicsSolver();
    solver.loadTopology(graph, { ...preset.physics, stuffing: 1.0 });

    const centerY = () => {
      let sy = 0;
      const n = graph.nodes.length;
      for (let i = 0; i < n; i++) sy += solver.pos[i * 3 + 1];
      return sy / n;
    };

    const yBefore = centerY();
    for (let i = 0; i < 40; i++) solver.step(2);
    const yAfter = centerY();

    expect(Math.abs(yAfter - yBefore)).toBeLessThan(0.15);
  });
});
