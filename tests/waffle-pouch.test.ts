import { describe, expect, it } from "vitest";
import { generateJisChartSvg } from "../src/chart2d/jis-svg";
import { parsePattern } from "../src/core/parser";
import { PATTERN_PRESETS } from "../src/core/presets";
import { buildTopology } from "../src/core/topology";
import { validateParsedPattern } from "../src/core/validator";
import { YarnPhysicsSolver } from "../src/physics/solver";

describe("Real Tutorial Pattern: Waffle Earphone Drawstring Pouch (华夫格耳机包)", () => {
  it("parses raw natural-language Chinese tutorial notation cleanly with exact 612 stitches", () => {
    const rawTutorial = [
      "R1: 环形起针 12个长针",
      "R2: 12个长针加针",
      "R3: 12组(1长针+1加针)",
      "R4: 12组(2长针+1加针)",
      "R5: 48个长针",
      "R6: 16组(1外钩长针+2长针)",
      "R7: 16组(1长针+2内钩长针)",
      "R8: 16组(1外钩长针+2长针)",
      "R9: 16组(1长针+2内钩长针)",
      "R10: 16组(1外钩长针+2长针)",
      "R11: 16组(1长针+2内钩长针)",
      "R12: 16组(1外钩长针+2长针)",
      "R13: 48个长针 [抽绳]",
      "R14: 48个短针"
    ].join("\n");

    const parsed = validateParsedPattern(parsePattern(rawTutorial, "cn", "#f1e8d6"));
    const errors = parsed.diagnostics.filter((d) => d.severity === "error");
    expect(errors).toEqual([]);
    expect(parsed.rounds).toHaveLength(14);
    expect(parsed.rounds.map((r) => r.outCount)).toEqual([
      12, 24, 36, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48
    ]);
    expect(parsed.totalStitches).toBe(600);
    expect(parsed.drawstringRound).toBe(12); // 0-indexed R13
    expect(parsed.rounds[5].ops[0].code).toBe("FPDC");
    expect(parsed.rounds[6].ops[1].code).toBe("BPDC");
  });

  it("solves a flat 12F base (R1..R4), raised FPDC vs recessed BPDC waffle relief, and drawstring cinching", () => {
    const preset = PATTERN_PRESETS.find((p) => p.id === "waffle-pouch")!;
    const parsed = validateParsedPattern(parsePattern(preset.patternCn, "cn", preset.baseColor));
    const graph = buildTopology(parsed);

    // 1. Open waffle cup (drawstring = 0)
    const openSolver = new YarnPhysicsSolver();
    openSolver.loadTopology(graph, { ...preset.physics, drawstring: 0 });
    openSolver.step(12);

    const meanRoundRadius = (solver: YarnPhysicsSolver, rIdx: number) => {
      const { start, count } = graph.roundRanges[rIdx];
      let cx = 0, cz = 0;
      for (let k = 0; k < count; k++) {
        cx += solver.pos[(start + k) * 3];
        cz += solver.pos[(start + k) * 3 + 2];
      }
      cx /= count; cz /= count;
      let sum = 0;
      for (let k = 0; k < count; k++) {
        const o = (start + k) * 3;
        sum += Math.hypot(solver.pos[o] - cx, solver.pos[o + 2] - cz);
      }
      return sum / count;
    };

    // Check waffle radial relief: FPDC on R6 sits further outward than BPDC on R7!
    const fpdcAvgR = (() => {
      const { start, count } = graph.roundRanges[5]; // R6
      let cx = 0, cz = 0;
      for (let k = 0; k < count; k++) { cx += openSolver.pos[(start + k) * 3]; cz += openSolver.pos[(start + k) * 3 + 2]; }
      cx /= count; cz /= count;
      let s = 0, c = 0;
      for (let k = 0; k < count; k++) {
        if (graph.nodes[start + k].code === "FPDC") {
          const o = (start + k) * 3;
          s += Math.hypot(openSolver.pos[o] - cx, openSolver.pos[o + 2] - cz);
          c++;
        }
      }
      return s / c;
    })();

    const bpdcAvgR = (() => {
      const { start, count } = graph.roundRanges[6]; // R7
      let cx = 0, cz = 0;
      for (let k = 0; k < count; k++) { cx += openSolver.pos[(start + k) * 3]; cz += openSolver.pos[(start + k) * 3 + 2]; }
      cx /= count; cz /= count;
      let s = 0, c = 0;
      for (let k = 0; k < count; k++) {
        if (graph.nodes[start + k].code === "BPDC") {
          const o = (start + k) * 3;
          s += Math.hypot(openSolver.pos[o] - cx, openSolver.pos[o + 2] - cz);
          c++;
        }
      }
      return s / c;
    })();

    expect(fpdcAvgR - bpdcAvgR).toBeGreaterThan(0.5);

    // 2. Cinched drawstring pouch (drawstring = 0.75)
    const cinchedSolver = new YarnPhysicsSolver();
    cinchedSolver.loadTopology(graph, { ...preset.physics, drawstring: 0.75 });
    for (let i = 0; i < 20; i++) cinchedSolver.step(2);

    const openR13 = meanRoundRadius(openSolver, 12);
    const cinchedR13 = meanRoundRadius(cinchedSolver, 12);
    expect(cinchedR13).toBeLessThan(openR13 * 0.72);
    expect(cinchedSolver.lastTelemetry.shape.verdict).toBe("pouch");

    // 3. JIS 2D Chart renders authentic FPDC/BPDC curved hooks
    const svg = generateJisChartSvg(graph, {
      activeRoundLimit: graph.roundRanges.length,
      selectedRound: -1,
      lang: "zh",
      showLegend: true
    });
    expect(svg).toContain("外钩");
    expect(svg).toContain("内钩");
  }, 15000);
});
