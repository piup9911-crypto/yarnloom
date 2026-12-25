import { NAMED_COLORS, STITCH_CATALOG, resolveStitchToken } from "./stitches";
import type {
  ConstructionMode,
  Diagnostic,
  LoopModifier,
  NotationSystem,
  ParsedLine,
  ParseResult,
  RepeatGroupSpan,
  StitchOp
} from "./types";

interface RawLineSpan {
  lineIndex: number;
  rawLine: string;
  lineStart: number;
  lineEnd: number;
}

interface AnchoredToken {
  text: string;
  localStart: number;
  localEnd: number;
  repeatGroup?: RepeatGroupSpan;
}

function splitLinesWithOffsets(text: string): RawLineSpan[] {
  const result: RawLineSpan[] = [];
  let lineIndex = 0;
  let pos = 0;
  while (pos <= text.length) {
    const nl = text.indexOf("\n", pos);
    if (nl === -1) {
      const end = text.length;
      result.push({ lineIndex, rawLine: text.slice(pos, end), lineStart: pos, lineEnd: end });
      break;
    }
    const end = nl > pos && text[nl - 1] === "\r" ? nl - 1 : nl;
    result.push({ lineIndex, rawLine: text.slice(pos, end), lineStart: pos, lineEnd: end });
    lineIndex++;
    pos = nl + 1;
  }
  return result;
}

function maskWithSpaces(str: string, regex: RegExp): string {
  return str.replace(regex, (match) => " ".repeat(match.length));
}

function checkBalancedParens(expr: string): boolean {
  let depth = 0;
  for (let i = 0; i < expr.length; i++) {
    const ch = expr[i];
    if (ch === "(" || ch === "（") depth++;
    else if (ch === ")" || ch === "）") {
      depth--;
      if (depth < 0) return false;
    }
  }
  return depth === 0;
}

function findMatchingCloseParen(str: string, openIdx: number, endIdx: number): number {
  let depth = 0;
  for (let i = openIdx; i < endIdx; i++) {
    const ch = str[i];
    if (ch === "(" || ch === "（") depth++;
    else if (ch === ")" || ch === "）") {
      depth--;
      if (depth === 0) return i;
    }
  }
  return -1;
}

function isDelimiterChar(ch: string): boolean {
  return /[\s,，+、;；]/.test(ch);
}

function isParenChar(ch: string): boolean {
  return ch === "(" || ch === "（" || ch === ")" || ch === "）";
}

function extractColorFromLine(raw: string): string | null {
  const hex = raw.match(/#([0-9a-fA-F]{6})\b/);
  if (hex) return `#${hex[1].toLowerCase()}`;
  const named = raw.match(/(?:换色|color\s*[:=]?)\s*([\u4e00-\u9fa5]+)/i);
  if (named && NAMED_COLORS[named[1]]) {
    return NAMED_COLORS[named[1]];
  }
  return null;
}

function detectLoopModifier(raw: string): LoopModifier {
  if (/\[?\bBLO\b\]?|后半针|内半针/i.test(raw)) return "blo";
  if (/\[?\bFLO\b\]?|前半针|外半针/i.test(raw)) return "flo";
  return "both";
}

const POSTFIX_REPEAT_RE = /^\s*(?:\*|x|X|×|组)?\s*(\d+)(?![a-zA-Z\u4e00-\u9fa5])/;
const PREFIX_REPEAT_RE = /^(\d+)\s*(\*|x|X|×|组)?\s*[（(]/;

function scanAnchoredTokens(
  masked: string,
  rawLine: string,
  lineStart: number,
  segStart: number,
  segEnd: number,
  inheritedRepeat: RepeatGroupSpan | undefined,
  out: AnchoredToken[],
  depth = 0
): void {
  if (depth > 24) return;

  let i = segStart;
  while (i < segEnd) {
    const ch = masked[i];
    if (isDelimiterChar(ch) || ch === ")" || ch === "）") {
      i++;
      continue;
    }

    // Case 1: Parenthesized group with optional postfix multiplier `(x, v)*6` / `(sc, inc) x 6`
    if (ch === "(" || ch === "（") {
      const closeIdx = findMatchingCloseParen(masked, i, segEnd);
      if (closeIdx === -1) {
        i++;
        continue;
      }

      const afterClose = masked.slice(closeIdx + 1, segEnd);
      const postfixMatch = afterClose.match(POSTFIX_REPEAT_RE);
      if (postfixMatch) {
        const count = Math.min(96, Math.max(1, parseInt(postfixMatch[1], 10)));
        const groupLocalEnd = closeIdx + 1 + postfixMatch[0].length;
        const groupStart = lineStart + i;
        const groupEnd = lineStart + groupLocalEnd;
        const groupText = rawLine.slice(i, groupLocalEnd);

        for (let rep = 0; rep < count; rep++) {
          const group: RepeatGroupSpan = {
            index: rep,
            total: count,
            groupStart,
            groupEnd,
            groupText
          };
          scanAnchoredTokens(masked, rawLine, lineStart, i + 1, closeIdx, group, out, depth + 1);
        }
        i = groupLocalEnd;
        continue;
      }

      // Grouping parens without multiplier: preserve inherited repeat group
      scanAnchoredTokens(
        masked,
        rawLine,
        lineStart,
        i + 1,
        closeIdx,
        inheritedRepeat,
        out,
        depth + 1
      );
      i = closeIdx + 1;
      continue;
    }

    // Case 2: Prefix repeat multiplier `6(x, v, x)` / `6*(X, V)` / `16组(1外钩长针+2长针)`
    if (ch >= "0" && ch <= "9") {
      const sliceFromI = masked.slice(i, segEnd);
      const prefixMatch = sliceFromI.match(PREFIX_REPEAT_RE);
      if (prefixMatch) {
        const openIdx = i + prefixMatch[0].length - 1;
        const closeIdx = findMatchingCloseParen(masked, openIdx, segEnd);
        if (closeIdx !== -1) {
          const opChar = prefixMatch[2];
          const afterClose = masked.slice(closeIdx + 1, segEnd);
          const hasPostfix = POSTFIX_REPEAT_RE.test(afterClose);

          // If pattern is `2x (v, x)*6` (space-separated stitch + postfix repeat), let `2x` parse as a stitch!
          if (!(hasPostfix && (opChar === "x" || opChar === "X"))) {
            const count = Math.min(96, Math.max(1, parseInt(prefixMatch[1], 10)));
            const groupLocalEnd = closeIdx + 1;
            const groupStart = lineStart + i;
            const groupEnd = lineStart + groupLocalEnd;
            const groupText = rawLine.slice(i, groupLocalEnd);

            for (let rep = 0; rep < count; rep++) {
              const group: RepeatGroupSpan = {
                index: rep,
                total: count,
                groupStart,
                groupEnd,
                groupText
              };
              scanAnchoredTokens(
                masked,
                rawLine,
                lineStart,
                openIdx + 1,
                closeIdx,
                group,
                out,
                depth + 1
              );
            }
            i = groupLocalEnd;
            continue;
          }
        }
      }
    }

    // Case 3: Normal stitch or numeric token
    let j = i;
    while (j < segEnd && !isDelimiterChar(masked[j]) && !isParenChar(masked[j])) {
      j++;
    }
    out.push({
      text: rawLine.slice(i, j),
      localStart: i,
      localEnd: j,
      repeatGroup: inheritedRepeat
    });
    i = j;
  }
}

export function detectConstructionMode(text: string): ConstructionMode {
  if (/^\s*@flat\b/im.test(text)) return "flat";
  if (/^\s*@round\b/im.test(text)) return "round";
  const hasFlatHints = /(?:^|\n)\s*(?:Row\s*\d+|第\s*\d+\s*行|片钩|起针\s*\d+|Foundation)/im.test(text);
  const hasRoundHints = /(?:^|\n)\s*(?:R\d+|Round\s*\d+|第\s*\d+\s*圈|环起|MR\b)/im.test(text);
  if (hasFlatHints && !hasRoundHints) return "flat";
  return "round";
}

export function parsePattern(
  text: string,
  notation: NotationSystem,
  defaultColor = "#f1e8d6"
): ParseResult {
  const mode = detectConstructionMode(text);
  const lineSpans = splitLinesWithOffsets(text);
  const rounds: ParsedLine[] = [];
  const diagnostics: Diagnostic[] = [];

  let activeColor = defaultColor;
  let totalStitches = 0;
  let drawstringRound = -1;

  // Optional top-level directive like "@drawstring R13"
  const dsDirective = text.match(/^\s*@drawstring\s+R?(\d+)/im);
  const explicitDrawstringOneBased = dsDirective ? parseInt(dsDirective[1], 10) : -1;

  for (const { lineIndex, rawLine, lineStart, lineEnd } of lineSpans) {
    const trimmedLine = rawLine.trim();
    if (!trimmedLine || trimmedLine.startsWith("//") || trimmedLine.startsWith("@")) continue;

    const lineColor = extractColorFromLine(trimmedLine);
    if (lineColor) activeColor = lineColor;

    const defaultLoopMod = detectLoopModifier(trimmedLine);
    const isJoined = /\b(?:sl\s*st|slst|引拔合圈|引拔收尾)\b/i.test(trimmedLine);
    const lineHasDrawstring = /\[?\s*(?:抽绳|drawstring)\s*\]?/i.test(trimmedLine);
    const isTurnedPartial = /翻转片钩|片钩翻转|留空/i.test(trimmedLine);

    // Detect round/row range headers like `R7-R9: 30x`, `R16-20: 42x`, `Row 4-6: 12X`, `第7-9圈: 30x`
    let repeatRounds = 1;
    const rangeHeader = trimmedLine.match(
      /^(?:Round|Row|R|第)\s*(\d+)\s*[-–~～至到]\s*(?:Round|Row|R)?\s*(\d+)\s*(?:圈|行)?\s*[:：.\-]?\s*/i
    );
    if (rangeHeader) {
      const rStart = parseInt(rangeHeader[1], 10);
      const rEnd = parseInt(rangeHeader[2], 10);
      if (rEnd >= rStart) {
        repeatRounds = Math.min(40, rEnd - rStart + 1);
      }
    }

    // Mask non-stitch headers/directives with identical-length spaces so every char index matches `rawLine` 1-to-1!
    let masked = rawLine;
    masked = maskWithSpaces(
      masked,
      /^\s*(?:Round|Row|R|第)\s*\d+\s*[-–~～至到]\s*(?:Round|Row|R)?\s*\d+\s*(?:圈|行)?\s*[:：.\-]?\s*/i
    );
    masked = maskWithSpaces(masked, /^\s*(?:Round|Row|R|第)\s*\d+\s*(?:圈|行)?\s*[:：.\-]?\s*/i);
    masked = maskWithSpaces(masked, /^\s*(?:Foundation|起针)\s*[:：.\-]?\s*/i);
    masked = maskWithSpaces(masked, /(?:换色|color\s*[:=]?)\s*[\u4e00-\u9fa5#a-zA-Z0-9]+/gi);
    masked = maskWithSpaces(masked, /#[0-9a-fA-F]{6}\b/g);
    masked = maskWithSpaces(
      masked,
      /\[?\b(?:BLO|FLO)\b\]?(?![-_])|后半针|前半针|内半针|外半针/gi
    );
    masked = maskWithSpaces(masked, /\[?\s*(?:抽绳|drawstring)\s*\]?/gi);
    masked = maskWithSpaces(
      masked,
      /(?:翻转片钩|片钩翻转|环起|环形起针|魔法环|MR\b|magic\s*ring|turn|翻面|翻转|引拔合圈|引拔收尾)/gi
    );
    masked = maskWithSpaces(masked, /[（(]\s*\d+\s*(?:针|sts?)?\s*[）)]\s*$/i);

    if (!masked.trim()) continue;

    if (!checkBalancedParens(masked)) {
      diagnostics.push({
        lineIndex,
        roundIndex: rounds.length,
        severity: "error",
        code: "UNBALANCED_PARENS",
        messageZh: `第 ${lineIndex + 1} 行括号未成对闭合`,
        messageEn: `Line ${lineIndex + 1} has unbalanced parentheses`
      });
    }

    let turningChains = 0;
    if (mode === "flat" && rounds.length > 0) {
      const turnMatch = masked.match(/^\s*(?:立\s*(\d+)\s*锁?针?|(\d+)\s*CH|CH\s*(\d+))\s*[,，+\s]+/i);
      if (turnMatch) {
        turningChains = parseInt(turnMatch[1] || turnMatch[2] || turnMatch[3], 10) || 0;
        masked = " ".repeat(turnMatch[0].length) + masked.slice(turnMatch[0].length);
      }
    }

    // Context hint: if a round explicitly uses F/长针 and says "1加针", resolve "加针" as FV (长针加针)!
    const roundIsDcContext = /(?:长针|(?<![a-zA-Z])F(?![a-zA-Z])|FV|FPDC|BPDC|外F|内F)/i.test(masked);

    const tokens: AnchoredToken[] = [];
    scanAnchoredTokens(masked, rawLine, lineStart, 0, masked.length, undefined, tokens);

    const ops: StitchOp[] = [];
    let pendingCount: number | null = null;
    let pendingStart: number | null = null;
    let pendingRepeatGroup: RepeatGroupSpan | undefined = undefined;

    for (let t = 0; t < tokens.length; t++) {
      const tokObj = tokens[t];
      const tok = tokObj.text;

      // Reset pendingCount if it came from a different repeat group iteration
      if (pendingCount !== null && pendingRepeatGroup !== tokObj.repeatGroup) {
        pendingCount = null;
        pendingStart = null;
        pendingRepeatGroup = undefined;
      }

      const pureNumMatch = tok.match(/^(\d+)个?$/);
      if (pureNumMatch) {
        pendingCount = Math.min(240, Math.max(1, parseInt(pureNumMatch[1], 10)));
        pendingStart = tokObj.localStart;
        pendingRepeatGroup = tokObj.repeatGroup;
        continue;
      }

      let tokenMod: LoopModifier = defaultLoopMod;
      let cleanTok = tok;
      if (/^blo[-_]/i.test(cleanTok)) {
        tokenMod = "blo";
        cleanTok = cleanTok.replace(/^blo[-_]/i, "");
      } else if (/^flo[-_]/i.test(cleanTok)) {
        tokenMod = "flo";
        cleanTok = cleanTok.replace(/^flo[-_]/i, "");
      }

      if (pendingCount !== null && cleanTok.startsWith("个") && cleanTok.length > 1) {
        cleanTok = cleanTok.slice(1);
      }

      const m = cleanTok.match(/^(?:(\d+)个?)?([a-zA-Z\-\u4e00-\u9fa5]+)(\d+)?$/);
      if (!m) {
        diagnostics.push({
          lineIndex,
          roundIndex: rounds.length,
          severity: "warning",
          code: "UNKNOWN_TOKEN",
          messageZh: `无法识别记号「${tok}」，已跳过`,
          messageEn: `Unrecognized stitch token "${tok}", skipped`
        });
        pendingCount = null;
        pendingStart = null;
        pendingRepeatGroup = undefined;
        continue;
      }

      const leadingNum = m[1] ? parseInt(m[1], 10) : null;
      const baseWord = m[2];
      const trailingNum = m[3] ? m[3] : "";

      let code = resolveStitchToken(baseWord + trailingNum, notation);
      let repeat = pendingCount ?? leadingNum ?? 1;

      if (!code && trailingNum) {
        code = resolveStitchToken(baseWord, notation);
        if (code && leadingNum == null && pendingCount == null) {
          repeat = parseInt(trailingNum, 10);
        }
      }

      // Natural tutorial context: "(2长针+1加针)" inside a DC round means DC-increase (FV)!
      if (code === "V" && baseWord === "加针" && roundIsDcContext) {
        code = "FV";
      }

      const spanLocalStart = pendingStart !== null ? pendingStart : tokObj.localStart;
      const spanLocalEnd = tokObj.localEnd;

      pendingCount = null;
      pendingStart = null;
      pendingRepeatGroup = undefined;

      if (!code) {
        diagnostics.push({
          lineIndex,
          roundIndex: rounds.length,
          severity: "warning",
          code: "UNKNOWN_TOKEN",
          messageZh: `未识别的针法「${tok}」`,
          messageEn: `Unknown stitch "${tok}"`
        });
        continue;
      }

      const sourceSpan = {
        lineIndex,
        charStart: lineStart + spanLocalStart,
        charEnd: lineStart + spanLocalEnd,
        tokenText: rawLine.slice(spanLocalStart, spanLocalEnd),
        rawLine
      };

      const capped = Math.min(240, Math.max(1, repeat));
      for (let k = 0; k < capped; k++) {
        ops.push({
          code,
          loopMod: tokenMod,
          source: { ...sourceSpan },
          ...(tokObj.repeatGroup ? { repeatGroup: { ...tokObj.repeatGroup } } : {})
        });
      }
    }

    if (ops.length === 0) continue;

    let inCount = 0;
    let outCount = 0;
    for (const op of ops) {
      const spec = STITCH_CATALOG[op.code];
      inCount += spec.inCount;
      outCount += spec.outCount;
    }

    for (let rep = 0; rep < repeatRounds; rep++) {
      const roundIndex = rounds.length;
      const isDrawstringRound =
        (lineHasDrawstring && rep === repeatRounds - 1) ||
        (explicitDrawstringOneBased > 0 && roundIndex + 1 === explicitDrawstringOneBased);
      if (isDrawstringRound) drawstringRound = roundIndex;

      const label = mode === "flat" ? `Row ${roundIndex + 1}` : `R${roundIndex + 1}`;
      totalStitches += outCount;

      rounds.push({
        lineIndex,
        roundIndex,
        label,
        rawText: trimmedLine,
        sourceLineIndex: lineIndex,
        sourceRawLine: rawLine,
        sourceLineStart: lineStart,
        sourceLineEnd: lineEnd,
        ops: ops.map((o) => ({
          ...o,
          ...(o.source ? { source: { ...o.source } } : {}),
          ...(o.repeatGroup ? { repeatGroup: { ...o.repeatGroup } } : {})
        })),
        inCount,
        outCount,
        color: activeColor,
        turningChains,
        isJoined,
        isDrawstringRound,
        isTurnedPartial: isTurnedPartial && rep === 0,
        defaultLoopMod
      });
    }
  }

  return {
    mode,
    rounds,
    diagnostics,
    totalStitches,
    drawstringRound
  };
}
