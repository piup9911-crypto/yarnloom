import { describe, expect, it } from "vitest";
import { parsePattern } from "../src/core/parser";
import { PATTERN_PRESETS } from "../src/core/presets";
import { buildTopology } from "../src/core/topology";
import { validateParsedPattern } from "../src/core/validator";

describe("Validator, topology graph & built-in presets", () => {
  it("flags stitch count mismatches with exact round diagnostics", () => {
    const parsed = validateParsedPattern(parsePattern("R1: 6X\nR2: 6V\nR3: 15X", "cn"));
    const errors = parsed.diagnostics.filter((d) => d.severity === "error");
    expect(errors).toHaveLength(1);
    expect(errors[0].code).toBe("STITCH_MISMATCH");
    expect(errors[0].roundIndex).toBe(2);
    expect(errors[0].messageZh).toContain("15");
    expect(errors[0].messageZh).toContain("12");
  });

  it("verifies all 11 built-in presets parse cleanly with zero errors and valid topology", () => {
    expect(PATTERN_PRESETS).toHaveLength(11);
    for (const preset of PATTERN_PRESETS) {
      const validated = validateParsedPattern(
        parsePattern(preset.patternCn, "cn", preset.baseColor)
      );
      const errors = validated.diagnostics.filter((d) => d.severity === "error");
      expect(errors, `Preset ${preset.id} had errors: ${JSON.stringify(errors)}`).toHaveLength(0);
      expect(validated.mode).toBe(preset.mode);

      const graph = buildTopology(validated);
      expect(graph.nodes.length).toBe(validated.totalStitches);
      expect(graph.roundRanges.length).toBe(validated.rounds.length);

      // Every node after round 0 (except independent branch starts like second ear Magic Ring) connects to lower-round parents
      for (const nd of graph.nodes) {
        if (nd.round > 0 && nd.code !== "CH" && !graph.rounds[nd.round]?.branch?.isBranchStart) {
          expect(nd.parents.length).toBeGreaterThan(0);
          const allowedParents = graph.branchJoinMap?.[nd.round];
          const surfaceAttach = graph.rounds[nd.round]?.surfaceAttachRound;
          for (const p of nd.parents) {
            if (allowedParents) {
              expect(allowedParents).toContain(graph.nodes[p].round);
            } else if (surfaceAttach !== undefined) {
              expect(graph.nodes[p].round).toBe(surfaceAttach);
            } else if (nd.isSpike && nd.round >= 2) {
              expect(graph.nodes[p].round).toBe(nd.round - 2);
            } else {
              expect(graph.nodes[p].round).toBe(nd.round - 1);
            }
          }
        }
      }
    }
  });

  it("reverses parent anchoring cleanly on alternating flat turned rows", () => {
    const validated = validateParsedPattern(
      parsePattern("@flat\nRow 1: 4CH\nRow 2: 1CH, 4X\nRow 3: 1CH, 4X", "cn")
    );
    const graph = buildTopology(validated);
    // Row 1: ids 0,1,2,3 (R->L)
    // Row 2: ids 4,5,6,7 (L->R) -> stitch 4 attaches to stitch 3 (last stitch of Row 1)!
    expect(graph.nodes[4].rowDirection).toBe(-1);
    expect(graph.nodes[4].parents).toEqual([3]);
    expect(graph.nodes[7].parents).toEqual([0]);
    // Row 3: ids 8,9,10,11 (R->L) -> stitch 8 attaches to stitch 7 (last stitch of Row 2)!
    expect(graph.nodes[8].rowDirection).toBe(1);
    expect(graph.nodes[8].parents).toEqual([7]);
  });
});
