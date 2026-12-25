import { describe, expect, it } from "vitest";
import { parsePattern } from "../src/core/parser";
import { PATTERN_PRESETS } from "../src/core/presets";
import {
  buildTopology,
  describeStitchLocation,
  findNodesForSourceOffset
} from "../src/core/topology";
import type { NotationSystem, TopologyGraph } from "../src/core/types";

function assertUniversalProvenance(
  raw: string,
  notation: NotationSystem = "cn",
  baseColor = "#f1e8d6"
): TopologyGraph {
  const parsed = parsePattern(raw, notation, baseColor);
  const graph = buildTopology(parsed);

  expect(graph.nodes.length).toBeGreaterThan(0);

  for (const rd of parsed.rounds) {
    expect(rd.sourceLineIndex).toBe(rd.lineIndex);
    expect(rd.sourceLineStart).toBeTypeOf("number");
    expect(rd.sourceLineEnd).toBeTypeOf("number");
    expect(rd.sourceRawLine).toBeTypeOf("string");
    expect(rd.sourceLineStart!).toBeGreaterThanOrEqual(0);
    expect(rd.sourceLineEnd!).toBeLessThanOrEqual(raw.length);
    expect(raw.slice(rd.sourceLineStart!, rd.sourceLineEnd!)).toBe(rd.sourceRawLine);

    for (const op of rd.ops) {
      expect(op.source).toBeDefined();
      const src = op.source!;
      expect(src.charStart).toBeGreaterThanOrEqual(0);
      expect(src.charEnd).toBeGreaterThan(src.charStart);
      expect(src.charEnd).toBeLessThanOrEqual(raw.length);
      expect(src.tokenText.length).toBeGreaterThan(0);
      expect(raw.slice(src.charStart, src.charEnd)).toBe(src.tokenText);

      if (op.repeatGroup) {
        const rg = op.repeatGroup;
        expect(rg.index).toBeGreaterThanOrEqual(0);
        expect(rg.index).toBeLessThan(rg.total);
        expect(rg.groupStart).toBeGreaterThanOrEqual(0);
        expect(rg.groupEnd).toBeGreaterThan(rg.groupStart);
        expect(rg.groupEnd).toBeLessThanOrEqual(raw.length);
        expect(raw.slice(rg.groupStart, rg.groupEnd)).toBe(rg.groupText);
      }
    }
  }

  for (const nd of graph.nodes) {
    expect(nd.sourceLineIndex).toBeTypeOf("number");
    expect(nd.sourceCharStart).toBeTypeOf("number");
    expect(nd.sourceCharEnd).toBeTypeOf("number");
    expect(nd.sourceTokenText).toBeTypeOf("string");
    expect(nd.opIndexInRound).toBe(nd.opIndex);

    expect(nd.sourceCharStart!).toBeGreaterThanOrEqual(0);
    expect(nd.sourceCharEnd!).toBeGreaterThan(nd.sourceCharStart!);
    expect(nd.sourceCharEnd!).toBeLessThanOrEqual(raw.length);
    expect(nd.sourceTokenText!.length).toBeGreaterThan(0);
    expect(raw.slice(nd.sourceCharStart!, nd.sourceCharEnd!)).toBe(nd.sourceTokenText);

    if (nd.repeatIndex !== undefined) {
      expect(nd.repeatTotal).toBeGreaterThan(0);
      expect(nd.repeatIndex).toBeGreaterThanOrEqual(0);
      expect(nd.repeatIndex).toBeLessThan(nd.repeatTotal!);
      expect(nd.repeatGroupStart).toBeGreaterThanOrEqual(0);
      expect(nd.repeatGroupEnd).toBeGreaterThan(nd.repeatGroupStart!);
      expect(nd.repeatGroupEnd).toBeLessThanOrEqual(raw.length);
    }

    const loc = describeStitchLocation(graph, nd.id);
    expect(loc).not.toBeNull();
    expect(loc!.nodeId).toBe(nd.id);
    expect(loc!.roundIndex).toBe(nd.round);
    expect(loc!.stitchIndex1Based).toBe(nd.indexInRound + 1);
    expect(loc!.sourceCharStart).toBe(nd.sourceCharStart);
    expect(loc!.sourceCharEnd).toBe(nd.sourceCharEnd);
    expect(loc!.sourceTokenText).toBe(nd.sourceTokenText);
    expect(loc!.summaryZh.length).toBeGreaterThan(0);
    expect(loc!.summaryEn.length).toBeGreaterThan(0);
  }

  return graph;
}

describe("Pattern provenance & exact stitch-to-text localization", () => {
  it("tracks exact provenance for every stitch in snowman-body (R4 repeats, R7-R9 range, R12 FLO, R26 close)", () => {
    const preset = PATTERN_PRESETS.find((p) => p.id === "snowman-body")!;
    const raw = preset.patternCn;
    const graph = assertUniversalProvenance(raw, "cn", preset.baseColor);
    expect(graph.nodes).toHaveLength(714);

    // 1. R4: 6(x, v, x) -> 24 stitches (6 groups of 4: x, v[0], v[1], x)
    const r4Range = graph.roundRanges[3];
    expect(r4Range.count).toBe(24);
    const r4LineOffset = raw.indexOf("R4: 6(x, v, x)");
    const r4GroupStart = r4LineOffset + "R4: ".length;
    const r4GroupEnd = r4GroupStart + "6(x, v, x)".length;

    // Group 1 (repeatIndex 0): verify first `x` and second `x` have distinct spans
    const g0FirstX = graph.nodes[r4Range.start + 0];
    const g0V1 = graph.nodes[r4Range.start + 1];
    const g0V2 = graph.nodes[r4Range.start + 2];
    const g0SecondX = graph.nodes[r4Range.start + 3];
    expect(raw.slice(g0FirstX.sourceCharStart!, g0FirstX.sourceCharEnd!)).toBe("x");
    expect(raw.slice(g0SecondX.sourceCharStart!, g0SecondX.sourceCharEnd!)).toBe("x");
    expect(g0FirstX.sourceCharStart).not.toBe(g0SecondX.sourceCharStart);
    expect(g0FirstX.sourceCharStart).toBeLessThan(g0V1.sourceCharStart!);
    expect(g0V1.sourceCharStart).toBeLessThan(g0SecondX.sourceCharStart!);
    expect(g0V1.sourceCharStart).toBe(g0V2.sourceCharStart);
    expect(g0V1.siblingIndex).toBe(0);
    expect(g0V2.siblingIndex).toBe(1);
    expect(g0V2.siblingCount).toBe(2);

    // Group 3 (repeatIndex 2): stitch #11 (0-based 10) is 2nd sibling of V increase!
    const g2V2 = graph.nodes[r4Range.start + 10];
    const locG2V2 = describeStitchLocation(graph, g2V2.id)!;
    expect(locG2V2.roundIndex).toBe(3);
    expect(locG2V2.roundLabel).toBe("R4");
    expect(locG2V2.stitchIndex1Based).toBe(11);
    expect(locG2V2.roundStitchCount).toBe(24);
    expect(locG2V2.stitchKind).toBe("V");
    expect(locG2V2.siblingIndex).toBe(1);
    expect(locG2V2.siblingCount).toBe(2);
    expect(locG2V2.repeatIndex).toBe(2);
    expect(locG2V2.repeatTotal).toBe(6);
    expect(locG2V2.repeatGroupStart).toBe(r4GroupStart);
    expect(locG2V2.repeatGroupEnd).toBe(r4GroupEnd);
    expect(raw.slice(locG2V2.sourceCharStart, locG2V2.sourceCharEnd)).toBe("v");
    expect(locG2V2.summaryZh).toContain("R4");
    expect(locG2V2.summaryZh).toContain("第 11 / 24 针");
    expect(locG2V2.summaryZh).toContain("第 2/2 针");
    expect(locG2V2.summaryZh).toContain("第 3/6 组");
    expect(locG2V2.summaryZh).toContain("「v」");
    expect(locG2V2.summaryEn).toContain("R4");
    expect(locG2V2.summaryEn).toContain("St 11 / 24");
    expect(locG2V2.summaryEn).toContain("st 2/2");
    expect(locG2V2.summaryEn).toContain("Repeat 3/6");

    // Reverse sync: clicking `v` in R4 highlights all 12 V stitches in R4
    const hitV = findNodesForSourceOffset(graph, g2V2.sourceCharStart!);
    expect(hitV).not.toBeNull();
    expect(hitV!.roundIndex).toBe(3);
    expect(hitV!.nodeIds).toHaveLength(12);
    expect(hitV!.nodeIds.every((id) => graph.nodes[id].code === "V")).toBe(true);

    // Clicking first `x` highlights only the 6 pre-V x stitches; clicking second `x` highlights only the 6 post-V x stitches
    const hitFirstX = findNodesForSourceOffset(graph, g0FirstX.sourceCharStart!);
    const hitSecondX = findNodesForSourceOffset(graph, g0SecondX.sourceCharStart!);
    expect(hitFirstX!.nodeIds).toHaveLength(6);
    expect(hitSecondX!.nodeIds).toHaveLength(6);
    expect(hitFirstX!.nodeIds.map((id) => graph.nodes[id].indexInRound)).toEqual([0, 4, 8, 12, 16, 20]);
    expect(hitSecondX!.nodeIds.map((id) => graph.nodes[id].indexInRound)).toEqual([3, 7, 11, 15, 19, 23]);

    // Clicking repeat prefix `6` highlights all 24 stitches of `6(x, v, x)`
    const hitGroup = findNodesForSourceOffset(graph, r4GroupStart);
    expect(hitGroup).not.toBeNull();
    expect(hitGroup!.roundIndex).toBe(3);
    expect(hitGroup!.nodeIds).toHaveLength(24);

    // 2. R7-R9: 30x (range-expanded rounds all point back to that original line & `30x` span)
    const r7LineStart = raw.indexOf("R7-R9: 30x");
    const r7TokenStart = r7LineStart + "R7-R9: ".length;
    for (const rIdx of [6, 7, 8]) {
      const rd = graph.rounds[rIdx];
      expect(rd.sourceRawLine).toBe("R7-R9: 30x");
      expect(rd.sourceLineStart).toBe(r7LineStart);
      const rg = graph.roundRanges[rIdx];
      expect(rg.count).toBe(30);
      const sample = graph.nodes[rg.start + 5];
      expect(sample.sourceCharStart).toBe(r7TokenStart);
      expect(raw.slice(sample.sourceCharStart!, sample.sourceCharEnd!)).toBe("30x");
    }
    const hitRange = findNodesForSourceOffset(graph, r7TokenStart);
    expect(hitRange).not.toBeNull();
    expect(hitRange!.roundIndex).toBe(6);
    expect(hitRange!.nodeIds).toHaveLength(90);

    // 3. R12: 外半针 6(x, v, x)
    const r12Range = graph.roundRanges[11];
    const r12Node = graph.nodes[r12Range.start];
    expect(r12Node.loopMod).toBe("flo");
    expect(raw.slice(r12Node.repeatGroupStart!, r12Node.repeatGroupEnd!)).toBe("6(x, v, x)");
    expect(raw.slice(r12Node.sourceCharStart!, r12Node.sourceCharEnd!)).toBe("x");
    const locR12 = describeStitchLocation(graph, r12Node.id)!;
    expect(locR12.summaryZh).toContain("外半针");
    expect(locR12.summaryEn).toContain("FLO");

    // 4. R26: 6a
    const r26Range = graph.roundRanges[25];
    expect(r26Range.count).toBe(6);
    const r26Node = graph.nodes[r26Range.start];
    expect(r26Node.code).toBe("A");
    expect(r26Node.repeatIndex).toBeUndefined();
    expect(raw.slice(r26Node.sourceCharStart!, r26Node.sourceCharEnd!)).toBe("6a");
    const hitR26 = findNodesForSourceOffset(graph, r26Node.sourceCharStart!);
    expect(hitR26).toEqual({
      roundIndex: 25,
      nodeIds: Array.from({ length: 6 }, (_, k) => r26Range.start + k)
    });
  });

  it("tracks exact provenance for snowman hood (including range + 翻转片钩) and all 5 accessory parts", () => {
    const preset = PATTERN_PRESETS.find((p) => p.id === "snowman-body")!;
    for (const part of preset.parts!) {
      assertUniversalProvenance(part.patternCn, "cn", part.baseColor);
    }

    // Explicit combined range + turned partial line: `R6-R11: 24x, 翻转片钩`
    const customHood = [
      "R1: 8x",
      "R2: 4(x, v)",
      "R3: 6(x, v)",
      "R4: 6(x, v, x)",
      "R5: 4(5x, v)",
      "R6-R11: 24x, 翻转片钩",
      "R12: 4(2x, a, 2x)"
    ].join("\n");
    const hoodGraph = assertUniversalProvenance(customHood, "cn", "#b88248");
    expect(hoodGraph.rounds).toHaveLength(12);
    expect(hoodGraph.rounds[5].isTurnedPartial).toBe(true);
    const turnedLineOffset = customHood.indexOf("R6-R11: 24x, 翻转片钩");
    const token24xStart = turnedLineOffset + "R6-R11: ".length;

    for (let r = 5; r <= 10; r++) {
      expect(hoodGraph.rounds[r].sourceRawLine).toBe("R6-R11: 24x, 翻转片钩");
      const firstNode = hoodGraph.nodes[hoodGraph.roundRanges[r].start];
      expect(firstNode.sourceCharStart).toBe(token24xStart);
      expect(customHood.slice(firstNode.sourceCharStart!, firstNode.sourceCharEnd!)).toBe("24x");
    }

    // Reverse lookup on `24x` returns all 6 * 24 = 144 stitches across R6..R11
    const hitTurned = findNodesForSourceOffset(hoodGraph, token24xStart);
    expect(hitTurned).not.toBeNull();
    expect(hitTurned!.roundIndex).toBe(5);
    expect(hitTurned!.nodeIds).toHaveLength(144);

    // Goggles part: two separate `2x` tokens on R2 map to distinct stitch sets
    const goggles = preset.parts!.find((p) => p.id === "goggles")!;
    const gogglesGraph = assertUniversalProvenance(goggles.patternCn, "cn", goggles.baseColor);
    const r2LineStart = goggles.patternCn.indexOf("R2:");
    const first2xIdx = goggles.patternCn.indexOf("2x", r2LineStart);
    const second2xIdx = goggles.patternCn.indexOf("2x", first2xIdx + 2);
    const hitFirst2x = findNodesForSourceOffset(gogglesGraph, first2xIdx)!;
    const hitSecond2x = findNodesForSourceOffset(gogglesGraph, second2xIdx)!;
    expect(hitFirst2x.roundIndex).toBe(1);
    expect(hitSecond2x.roundIndex).toBe(1);
    expect(hitFirst2x.nodeIds).toHaveLength(2);
    expect(hitSecond2x.nodeIds).toHaveLength(2);
    expect(hitFirst2x.nodeIds).not.toEqual(hitSecond2x.nodeIds);
  });

  it("tracks exact provenance for waffle-pouch, prefix `16(外F, 2F)`, and natural Chinese `16组(1外钩长针+2长针)`", () => {
    // Built-in waffle-pouch preset (`(外F, 2F)*16`)
    const preset = PATTERN_PRESETS.find((p) => p.id === "waffle-pouch")!;
    const pouchGraph = assertUniversalProvenance(preset.patternCn, "cn", preset.baseColor);
    expect(pouchGraph.nodes).toHaveLength(600);

    const r6Start = pouchGraph.roundRanges[5].start;
    const fpdcNode = pouchGraph.nodes[r6Start];
    const dcNode = pouchGraph.nodes[r6Start + 1];
    expect(fpdcNode.code).toBe("FPDC");
    expect(dcNode.code).toBe("F");
    expect(preset.patternCn.slice(fpdcNode.sourceCharStart!, fpdcNode.sourceCharEnd!)).toBe("外F");
    expect(preset.patternCn.slice(dcNode.sourceCharStart!, dcNode.sourceCharEnd!)).toBe("2F");
    expect(preset.patternCn.slice(fpdcNode.repeatGroupStart!, fpdcNode.repeatGroupEnd!)).toBe("(外F, 2F)*16");
    expect(fpdcNode.repeatIndex).toBe(0);
    expect(fpdcNode.repeatTotal).toBe(16);

    // Prefix repeat form `16(外F, 2F)`
    const prefixWaffle = [
      "R1: 12F",
      "R2: 12FV",
      "R3: 12(F, FV)",
      "R4: 12(2F, FV)",
      "R5: 48F",
      "R6: 16(外F, 2F)"
    ].join("\n");
    const prefixGraph = assertUniversalProvenance(prefixWaffle, "cn");
    const pr6Start = prefixGraph.roundRanges[5].start;
    const pFpdc = prefixGraph.nodes[pr6Start];
    const pDc = prefixGraph.nodes[pr6Start + 1];
    expect(prefixWaffle.slice(pFpdc.repeatGroupStart!, pFpdc.repeatGroupEnd!)).toBe("16(外F, 2F)");
    expect(prefixWaffle.slice(pFpdc.sourceCharStart!, pFpdc.sourceCharEnd!)).toBe("外F");
    expect(prefixWaffle.slice(pDc.sourceCharStart!, pDc.sourceCharEnd!)).toBe("2F");

    const hitFpdc = findNodesForSourceOffset(prefixGraph, pFpdc.sourceCharStart!)!;
    const hit2F = findNodesForSourceOffset(prefixGraph, pDc.sourceCharStart!)!;
    const hitWrapper = findNodesForSourceOffset(prefixGraph, pFpdc.repeatGroupStart!)!;
    expect(hitFpdc.roundIndex).toBe(5);
    expect(hitFpdc.nodeIds).toHaveLength(16);
    expect(hit2F.nodeIds).toHaveLength(32);
    expect(hitWrapper.nodeIds).toHaveLength(48);

    // Natural Chinese tutorial syntax (`12个长针`, `16组(1外钩长针+2长针)`)
    const naturalRaw = [
      "R1: 环形起针 12个长针",
      "R2: 12个长针加针",
      "R3: 12组(1长针+1加针)",
      "R4: 12组(2长针+1加针)",
      "R5: 16组(1外钩长针+2长针)"
    ].join("\n");
    const naturalGraph = assertUniversalProvenance(naturalRaw, "cn");
    expect(naturalGraph.nodes[0].sourceTokenText).toBe("12个长针");
    expect(naturalGraph.nodes[naturalGraph.roundRanges[4].start].sourceTokenText).toBe("1外钩长针");
    expect(naturalGraph.nodes[naturalGraph.roundRanges[4].start + 1].sourceTokenText).toBe("2长针");
  });

  it("tracks exact provenance for @flat swatch preset, CRLF endings, US notation, and nested repeats", () => {
    const flatPreset = PATTERN_PRESETS.find((p) => p.id === "flat-swatch")!;
    const flatGraph = assertUniversalProvenance(flatPreset.patternCn, "cn", flatPreset.baseColor);
    expect(flatGraph.mode).toBe("flat");

    // Clicking `@flat` directive returns null
    expect(findNodesForSourceOffset(flatGraph, 0)).toBeNull();
    expect(findNodesForSourceOffset(flatGraph, 4)).toBeNull();

    // Row 2 (`Row 2: 1CH, 12X #f1e8d6`) skips turning chain `1CH, ` and points to `12X`
    const row2Node = flatGraph.nodes[flatGraph.roundRanges[1].start];
    expect(flatPreset.patternCn.slice(row2Node.sourceCharStart!, row2Node.sourceCharEnd!)).toBe("12X");
    const locRow2 = describeStitchLocation(flatGraph, row2Node.id)!;
    expect(locRow2.roundLabel).toBe("Row 2");
    expect(locRow2.summaryZh).toContain("Row 2");
    expect(locRow2.summaryZh).toContain("第 1 / 12 针");

    // CRLF (`\r\n`) endings preserve exact global offsets
    const crlfRaw = "@flat\r\nRow 1: 4CH\r\nRow 2: 1CH, 4X\r\nRow 3: 2CH, 4T";
    const crlfGraph = assertUniversalProvenance(crlfRaw, "cn");
    expect(crlfGraph.nodes[crlfGraph.roundRanges[2].start].sourceTokenText).toBe("4T");

    // US notation with space-separated count (`6 sc`, `(sc, inc) x 6`)
    const usRaw = "R1: 6 sc\nR2: 6 inc\nR3: (sc, inc) x 6";
    const usGraph = assertUniversalProvenance(usRaw, "us");
    expect(usGraph.nodes[0].sourceTokenText).toBe("6 sc");
    const r3Start = usGraph.roundRanges[2].start;
    expect(usRaw.slice(usGraph.nodes[r3Start].repeatGroupStart!, usGraph.nodes[r3Start].repeatGroupEnd!)).toBe(
      "(sc, inc) x 6"
    );

    // Nested repeat: `R1: 2(x, 3(v, x))` -> 2 * (1 + 3 * (2 + 1)) = 20 stitches
    const nestedRaw = "R1: 2(x, 3(v, x))";
    const nestedGraph = assertUniversalProvenance(nestedRaw, "cn");
    expect(nestedGraph.nodes).toHaveLength(20);
    // Clicking outer `2` highlights all 20 stitches; clicking inner `3` highlights only the 18 inner stitches
    const outerStart = nestedRaw.indexOf("2(");
    const innerStart = nestedRaw.indexOf("3(");
    expect(findNodesForSourceOffset(nestedGraph, outerStart)!.nodeIds).toHaveLength(20);
    expect(findNodesForSourceOffset(nestedGraph, innerStart)!.nodeIds).toHaveLength(18);
  });

  it("validates universal provenance invariants across all 9 built-in presets and guards invalid lookups", () => {
    for (const preset of PATTERN_PRESETS) {
      assertUniversalProvenance(preset.patternCn, "cn", preset.baseColor);
    }

    const sampleGraph = assertUniversalProvenance("// comment\n\nR1: 6x", "cn");
    expect(describeStitchLocation(sampleGraph, -1)).toBeNull();
    expect(describeStitchLocation(sampleGraph, sampleGraph.nodes.length)).toBeNull();
    expect(describeStitchLocation(sampleGraph, 1.5)).toBeNull();
    expect(describeStitchLocation(sampleGraph, Number.NaN)).toBeNull();

    expect(findNodesForSourceOffset(sampleGraph, -1)).toBeNull();
    expect(findNodesForSourceOffset(sampleGraph, Number.NaN)).toBeNull();
    expect(findNodesForSourceOffset(sampleGraph, 2)).toBeNull(); // comment line
    expect(findNodesForSourceOffset(sampleGraph, 9999)).toBeNull();

    // Clicking line header `R1:` falls back to full R1 stitches
    const r1HeaderOffset = "// comment\n\n".length;
    const hitHeader = findNodesForSourceOffset(sampleGraph, r1HeaderOffset);
    expect(hitHeader).toEqual({
      roundIndex: 0,
      nodeIds: [0, 1, 2, 3, 4, 5]
    });
  });
});
