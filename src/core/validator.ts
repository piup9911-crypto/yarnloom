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

    // New independent branch start (e.g. second ear / second leg Magic Ring): no parent continuity check against prior branch!
    if (curr.branch?.isBranchStart) {
      continue;
    }

    // Multi-tube join round OR secondary surface edge round (e.g. `在R3留下的半针钩一圈引拔`):
    const joinSources = curr.branch?.joinSourceRounds;
    const isMultiJoin = Boolean(joinSources && joinSources.length >= 2);
    const isSurfaceAttach = curr.surfaceAttachRound !== undefined;
    const expectedPrevOut = isMultiJoin
      ? joinSources!.reduce((acc, rIdx) => acc + (parsed.rounds[rIdx]?.outCount ?? 0), 0) +
        (curr.branch?.joinBridgeChains ?? 0) * 2
      : isSurfaceAttach
      ? parsed.rounds[curr.surfaceAttachRound!]?.outCount ?? prev.outCount
      : prev.outCount;

    // Foundation chain -> Row 1 allows skipping turning chains;
    // Partial-round turns (e.g. hood face opening `翻转片钩`) intentionally leave stitches unworked;
    // Inline branch chains (e.g. forked twig arms `2sl, 4ch, 3sl, 3ch, 2sl, 3sl`) consume their own inline chains!
    const validPartialTurn = Boolean(curr.isTurnedPartial && curr.inCount > 0 && curr.inCount < expectedPrevOut);
    let inlineChains = 0;
    for (const op of curr.ops) {
      if (op.code === "CH") inlineChains++;
    }
    const validChainBranch = inlineChains > 0 && curr.inCount <= expectedPrevOut + inlineChains;
    if (curr.inCount > 0 && curr.inCount !== expectedPrevOut && !validPartialTurn && !validChainBranch) {
      const diff = curr.inCount - expectedPrevOut;
      const dirZh = diff > 0 ? `多消耗了 ${diff} 针` : `少消耗了 ${Math.abs(diff)} 针`;
      const dirEn =
        diff > 0
          ? `consumes ${diff} extra stitch(es)`
          : `leaves ${Math.abs(diff)} stitch(es) unworked`;
      const srcDescZh = isMultiJoin ? `汇合来源合计` : prev.label;
      const srcDescEn = isMultiJoin ? `joined branches total` : prev.label;
      diagnostics.push({
        lineIndex: curr.lineIndex,
        roundIndex: curr.roundIndex,
        severity: "error",
        code: "STITCH_MISMATCH",
        messageZh: `${curr.label} 消耗 ${curr.inCount} 针，但 ${srcDescZh} 是 ${expectedPrevOut} 针（${dirZh}）`,
        messageEn: `${curr.label} consumes ${curr.inCount} sts, but ${srcDescEn} has ${expectedPrevOut} sts (${dirEn})`
      });
    }

    // Warn on extreme single-round shrinkage which causes puckering/pinching in real yarn
    if (!isMultiJoin && parsed.mode === "round" && prev.outCount >= 12 && curr.outCount < prev.outCount * 0.42) {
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
