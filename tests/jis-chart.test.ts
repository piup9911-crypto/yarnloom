import { describe, expect, it } from "vitest";
import { generateJisChartSvg } from "../src/chart2d/jis-svg";
import { parsePattern } from "../src/core/parser";
import { PATTERN_PRESETS } from "../src/core/presets";
import { buildTopology } from "../src/core/topology";
import { validateParsedPattern } from "../src/core/validator";

describe("Authentic JIS 2D Crochet Symbol Chart SVG Generator", () => {
  it("renders magic ring わ, round indices, branching increases, and legend in round mode", () => {
    const ball = PATTERN_PRESETS.find((p) => p.id === "amigurumi-ball")!;
    const graph = buildTopology(validateParsedPattern(parsePattern(ball.patternCn, "cn", ball.baseColor)));
    const svg = generateJisChartSvg(graph, {
      activeRoundLimit: graph.roundRanges.length,
      selectedRound: 2,
      lang: "zh",
      showLegend: true
    });

    expect(svg.startsWith("<svg ")).toBe(true);
    expect(svg).toContain(">わ<");
    expect(svg).toContain('data-round="0"');
    expect(svg).toContain('data-round="9"');
    expect(svg).toContain("短针");
    expect(svg).toContain("<ellipse"); // Turning chain oval
  });

  it("renders bottom-to-top alternating directional arrows for flat rows", () => {
    const swatch = PATTERN_PRESETS.find((p) => p.id === "flat-swatch")!;
    const graph = buildTopology(validateParsedPattern(parsePattern(swatch.patternCn, "cn", swatch.baseColor)));
    const svg = generateJisChartSvg(graph, {
      activeRoundLimit: graph.roundRanges.length,
      selectedRound: -1,
      lang: "en",
      showLegend: true
    });

    expect(svg).toContain("← 1");
    expect(svg).toContain("2 →");
    expect(svg).not.toContain(">わ<");
    expect(svg).toContain("sc");
  });

  it("auto-switches tall 3D amigurumi & open-front hoods to interactive layer-highlighted silhouette + zoomed single-layer ring", () => {
    const snowman = PATTERN_PRESETS.find((p) => p.id === "snowman-body")!;
    const bodyGraph = buildTopology(validateParsedPattern(parsePattern(snowman.patternCn, "cn", snowman.baseColor)));
    const bodySvg = generateJisChartSvg(bodyGraph, {
      activeRoundLimit: bodyGraph.roundRanges.length,
      selectedRound: 11, // R12 FLO
      lang: "zh",
      showLegend: true,
      mode: "auto"
    });
    expect(bodySvg).toContain("纵剖分层");
    expect(bodySvg).toContain("R12");
    expect(bodySvg).toContain("外半针");
    expect(bodySvg).toContain('data-round="11"');

    // Open-front hood highlights skipped face-window stitches on R6!
    const hood = snowman.parts!.find((p) => p.id === "hood")!;
    const hoodGraph = buildTopology(validateParsedPattern(parsePattern(hood.patternCn, "cn", hood.baseColor)));
    const hoodSvg = generateJisChartSvg(hoodGraph, {
      activeRoundLimit: hoodGraph.roundRanges.length,
      selectedRound: 5, // R6 翻转片钩
      lang: "zh",
      showLegend: true,
      mode: "auto"
    });
    expect(hoodSvg).toContain("留空 4 针");
    expect(hoodSvg).toContain("翻转片钩");

    // 8-round flat disc stays in classic full radial JIS bullseye in auto mode!
    const disc = PATTERN_PRESETS.find((p) => p.id === "disc-7x-8r")!;
    const discGraph = buildTopology(validateParsedPattern(parsePattern(disc.patternCn, "cn", disc.baseColor)));
    const discSvg = generateJisChartSvg(discGraph, {
      activeRoundLimit: discGraph.roundRanges.length,
      selectedRound: 3,
      lang: "zh",
      showLegend: true,
      mode: "auto"
    });
    expect(discSvg).toContain(">わ<");
    expect(discSvg).not.toContain("纵剖分层");
  });
});
