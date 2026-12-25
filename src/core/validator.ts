import type { Diagnostic, ParseResult } from "./types";

export function validateParsedPattern(parsed: ParseResult): ParseResult {
  const diagnostics: Diagnostic[] = [...parsed.diagnostics];

  if (parsed.rounds.length === 0) {
    diagnostics.push({
      lineIndex: 0,
      roundIndex: 0,
      severity: "error",
      code: "EMPTY_PATTERN",
      messageZh: "请至少输入一圈或一行有效针法（例如 R1: 6X）",
      messageEn: "Enter at least one valid round or row (e.g., R1: 6 sc)"
    });
    return { ...parsed, diagnostics };
  }

  for (let i = 1; i < parsed.rounds.length; i++) {
    const prev = parsed.rounds[i - 1];
    const curr = parsed.rounds[i];

    // Foundation chain -> Row 1 allows skipping turning chains;
    // Partial-round turns (e.g. hood face opening `翻转片钩`) intentionally leave stitches unworked;
    // Inline branch chains (e.g. forked twig arms `2sl, 4ch, 3sl, 3ch, 2sl, 3sl`) consume their own inline chains!
    const validPartialTurn = Boolean(curr.isTurnedPartial && curr.inCount > 0 && curr.inCount < prev.outCount);
    let inlineChains = 0;
    for (const op of curr.ops) {
      if (op.code === "CH") inlineChains++;
    }
    const validChainBranch = inlineChains > 0 && curr.inCount <= prev.outCount + inlineChains;
    if (curr.inCount > 0 && curr.inCount !== prev.outCount && !validPartialTurn && !validChainBranch) {
      const diff = curr.inCount - prev.outCount;
      const dirZh = diff > 0 ? `多消耗了 ${diff} 针` : `少消耗了 ${Math.abs(diff)} 针`;
      const dirEn =
        diff > 0
          ? `consumes ${diff} extra stitch(es)`
          : `leaves ${Math.abs(diff)} stitch(es) unworked`;
      diagnostics.push({
        lineIndex: curr.lineIndex,
        roundIndex: curr.roundIndex,
        severity: "error",
        code: "STITCH_MISMATCH",
        messageZh: `${curr.label} 消耗 ${curr.inCount} 针，但 ${prev.label} 是 ${prev.outCount} 针（${dirZh}）`,
        messageEn: `${curr.label} consumes ${curr.inCount} sts, but ${prev.label} has ${prev.outCount} sts (${dirEn})`
      });
    }

    // Warn on extreme single-round shrinkage which causes puckering/pinching in real yarn
    if (parsed.mode === "round" && prev.outCount >= 12 && curr.outCount < prev.outCount * 0.42) {
      diagnostics.push({
        lineIndex: curr.lineIndex,
        roundIndex: curr.roundIndex,
        severity: "warning",
        code: "HIGH_CURVATURE_WARN",
        messageZh: `${curr.label} 单圈收针过急（${prev.outCount} → ${curr.outCount}），实物容易起尖角或拉紧露缝`,
        messageEn: `${curr.label} decreases steeply (${prev.outCount} → ${curr.outCount}); real yarn may pucker or gap`
      });
    }
  }

  return {
    ...parsed,
    diagnostics
  };
}
