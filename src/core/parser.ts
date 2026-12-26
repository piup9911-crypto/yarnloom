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
  shellGroupId?: number;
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

function isOpenBracket(ch: string): boolean {
  return ch === "(" || ch === "（" || ch === "[" || ch === "【";
}

function isCloseBracket(ch: string): boolean {
  return ch === ")" || ch === "）" || ch === "]" || ch === "】";
}

function checkBalancedParens(expr: string): boolean {
  let depth = 0;
  for (let i = 0; i < expr.length; i++) {
    const ch = expr[i];
    if (isOpenBracket(ch)) depth++;
    else if (isCloseBracket(ch)) {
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
    if (isOpenBracket(ch)) depth++;
    else if (isCloseBracket(ch)) {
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
  return isOpenBracket(ch) || isCloseBracket(ch);
}

function parseCnOrArabicNum(raw: string): number {
  const arabic = parseInt(raw, 10);
  if (Number.isFinite(arabic)) return arabic;
  const map: Record<string, number> = {
    一: 1, 二: 2, 两: 2, 三: 3, 四: 4, 五: 5, 六: 6, 七: 7, 八: 8, 九: 9, 十: 10
  };
  return map[raw] ?? 1;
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
  if (/\[?\bBLO\b\]?|后半针|内半针|远离自己的半针/i.test(raw)) return "blo";
  if (/\[?\bFLO\b\]?|前半针|外半针|靠近自己的半针/i.test(raw)) return "flo";
  return "both";
}

const POSTFIX_REPEAT_RE = /^\s*(?:(?:\*|x|X|×|组|重复)\s*(\d+)\s*次?|(\d+)\s*次|(\d+)(?![a-zA-Z\u4e00-\u9fa5]))/;
const PREFIX_REPEAT_RE = /^(\d+)\s*(\*|x|X|×|组)?\s*[（(\[【]/;

function scanAnchoredTokens(
  masked: string,
  rawLine: string,
  lineStart: number,
  segStart: number,
  segEnd: number,
  inheritedRepeat: RepeatGroupSpan | undefined,
  inheritedShell: number | undefined,
  shellCounter: { next: number },
  out: AnchoredToken[],
  depth = 0
): void {
  if (depth > 24) return;

  let i = segStart;
  while (i < segEnd) {
    const ch = masked[i];
    if (isDelimiterChar(ch) || isCloseBracket(ch)) {
      i++;
      continue;
    }

    // Case 1: Bracketed group `(...)` / `【...】` / `[...]` with optional postfix multiplier OR same-stitch Shell Cluster!
    if (isOpenBracket(ch)) {
      const closeIdx = findMatchingCloseParen(masked, i, segEnd);
      if (closeIdx === -1) {
        i++;
        continue;
      }

      const afterClose = masked.slice(closeIdx + 1, segEnd);
      const postfixMatch = afterClose.match(POSTFIX_REPEAT_RE);
      if (postfixMatch) {
        const rawCount = postfixMatch[1] || postfixMatch[2] || postfixMatch[3];
        const count = Math.min(96, Math.max(1, parseInt(rawCount, 10)));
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
          scanAnchoredTokens(
            masked,
            rawLine,
            lineStart,
            i + 1,
            closeIdx,
            group,
            inheritedShell,
            shellCounter,
            out,
            depth + 1
          );
        }
        i = groupLocalEnd;
        continue;
      }

      // Unmultiplied bracket inside a sequence (e.g. `(F, 1ch, E, 1ch, F)` or `[4X]`):
      // represents a Same-Stitch Shell Cluster worked into ONE single parent stitch!
      const isSquareBracket = ch === "[" || ch === "【";
      const hasOuterSiblings =
        depth > 0 ||
        masked.slice(segStart, i).trim().length > 0 ||
        masked.slice(closeIdx + 1, segEnd).trim().length > 0;
      const clusterShellId =
        inheritedShell ?? (isSquareBracket || hasOuterSiblings ? shellCounter.next++ : undefined);

      scanAnchoredTokens(
        masked,
        rawLine,
        lineStart,
        i + 1,
        closeIdx,
        inheritedRepeat,
        clusterShellId,
        shellCounter,
        out,
        depth + 1
      );
      i = closeIdx + 1;
      continue;
    }

    // Case 2: Prefix repeat multiplier `6(x, v, x)` / `5【Fv, (F, 1ch, E, 1ch, F), Fv】` / `16组(1外钩长针+2长针)`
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
                inheritedShell,
                shellCounter,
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
      repeatGroup: inheritedRepeat,
      ...(inheritedShell !== undefined ? { shellGroupId: inheritedShell } : {})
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

  // Generic multi-tube branch & join tracking (supports `@branch`, `@join`, and natural Chinese "重复 R1-R8...引拔相连")
  let activeBranchId: string | null = null;
  const branchRoundIndices = new Map<string, number[]>();
  const branchOrder: string[] = [];
  let pendingBranchStart = false;
  let pendingJoin: { sourceBranchIds: string[]; bridgeChains: number } | null = null;
  let autoBranchSeq = 0;

  const ensureBranchRegistered = (id: string): number[] => {
    let list = branchRoundIndices.get(id);
    if (!list) {
      list = [];
      branchRoundIndices.set(id, list);
      branchOrder.push(id);
    }
    return list;
  };

  const cloneBranchRounds = (srcId: string, dstId: string, displaySuffix?: string): void => {
    const srcIndices = branchRoundIndices.get(srcId);
    if (!srcIndices || srcIndices.length === 0) return;
    const dstList = ensureBranchRegistered(dstId);
    for (let idx = 0; idx < srcIndices.length; idx++) {
      const orig = rounds[srcIndices[idx]];
      if (!orig) continue;
      const newRoundIndex = rounds.length;
      const baseLabel = orig.label.replace(/\s*\([^)]*\)\s*$/, "");
      const cloned: ParsedLine = {
        ...orig,
        roundIndex: newRoundIndex,
        label: displaySuffix ? `${baseLabel} (${displaySuffix})` : `${dstId} · ${baseLabel}`,
        ops: orig.ops.map((o) => ({
          ...o,
          ...(o.source ? { source: { ...o.source } } : {}),
          ...(o.repeatGroup ? { repeatGroup: { ...o.repeatGroup } } : {})
        })),
        branch: {
          branchId: dstId,
          branchIndex: 1,
          branchSiblingCount: 2,
          localRoundIndex: idx,
          isBranchStart: idx === 0
        }
      };
      rounds.push(cloned);
      dstList.push(newRoundIndex);
      totalStitches += cloned.outCount;
    }
  };

  const isCraftNoteOnlyLine = (s: string): boolean => {
    return /^(?:从[\u4e00-\u9fa5A-Za-z0-9]+钩起|塞棉(?:定型)?|断线[。.]?|收口.*|眼睛在.*|嘴巴在.*|留长?线.*|不断线.*|结束[。.]?)$/i.test(
      s.trim()
    );
  };

  for (const { lineIndex, rawLine, lineStart, lineEnd } of lineSpans) {
    const trimmedLine = rawLine.trim();
    if (!trimmedLine || trimmedLine.startsWith("//")) continue;

    // 1. Explicit `@branch <id>` or `@branch <dstId> = <srcId>`
    const branchDir = trimmedLine.match(
      /^@branch\s+([a-zA-Z0-9_\-\u4e00-\u9fa5]+)(?:\s*=\s*([a-zA-Z0-9_\-\u4e00-\u9fa5]+))?\s*$/i
    );
    if (branchDir) {
      const dstId = branchDir[1];
      const srcId = branchDir[2];
      if (srcId) {
        cloneBranchRounds(srcId, dstId);
        activeBranchId = dstId;
        pendingBranchStart = false;
      } else {
        activeBranchId = dstId;
        ensureBranchRegistered(dstId);
        pendingBranchStart = true;
      }
      continue;
    }

    // 2. Explicit `@join <b1> + <b2> [+ ...]` (supports optional `2ch` bridge token in between)
    const joinDir = trimmedLine.match(/^@join\s+(.+)$/i);
    if (joinDir) {
      const rawParts = joinDir[1]
        .split(/\s*[+＋,，]\s*/)
        .map((p) => p.trim())
        .filter(Boolean);
      const srcIds: string[] = [];
      let bridgeChains = 0;
      for (const p of rawParts) {
        const chMatch = p.match(/^(\d+)\s*ch$/i);
        if (chMatch) {
          bridgeChains += parseInt(chMatch[1], 10) || 0;
        } else if (branchRoundIndices.has(p)) {
          srcIds.push(p);
        }
      }
      if (srcIds.length >= 2) {
        pendingJoin = { sourceBranchIds: srcIds, bridgeChains };
        activeBranchId = null;
        pendingBranchStart = false;
      }
      continue;
    }

    if (trimmedLine.startsWith("@") && !/^@edge\b/i.test(trimmedLine)) continue;

    // 3. Natural Chinese twin-tube repeat & join: e.g. `重复R1-R8，从第一个耳朵第一针引拔相连`
    const cnRepeatJoin = trimmedLine.match(
      /^重复\s*R?(\d+)\s*[-–~～至到]\s*R?(\d+).*(?:相连|连接|引拔|并钩)/i
    );
    if (cnRepeatJoin && rounds.length > 0) {
      const srcId = activeBranchId ?? `branch-${++autoBranchSeq}`;
      const srcList = ensureBranchRegistered(srcId);
      if (srcList.length === 0) {
        // Retroactively assign all unbranched rounds so far to branch 1
        for (let idx = 0; idx < rounds.length; idx++) {
          rounds[idx].branch = {
            branchId: srcId,
            branchIndex: 0,
            branchSiblingCount: 2,
            localRoundIndex: idx,
            isBranchStart: idx === 0
          };
          srcList.push(idx);
        }
      }
      const dstId = `branch-${++autoBranchSeq}`;
      cloneBranchRounds(srcId, dstId, "2");
      pendingJoin = { sourceBranchIds: [srcId, dstId], bridgeChains: 0 };
      activeBranchId = null;
      pendingBranchStart = false;
      continue;
    }

    // 4. Natural Chinese `不断线，引拔到...相连` joining the two latest completed branches
    if (/引拔到.*(?:相连|开始钩|继续钩)|不断线.*(?:连钩|连接)/i.test(trimmedLine)) {
      const completedBranches = branchOrder.filter((id) => (branchRoundIndices.get(id)?.length ?? 0) > 0);
      if (completedBranches.length >= 2) {
        const lastTwo = completedBranches.slice(-2);
        pendingJoin = { sourceBranchIds: lastTwo, bridgeChains: 0 };
        activeBranchId = null;
        pendingBranchStart = false;
      }
      continue;
    }

    // 5a. Phase 3 Secondary Surface Edge (`在R3留下的半针钩一圈引拔` or `@edge R3 FLO: 65SL`)
    const surfaceEdgeMatch = trimmedLine.match(
      /^(?:在\s*R?(\d+)\s*留下的(?:外|内|前|后)?半针(?:上)?(?:钩)?一圈\s*(.+)|@edge\s+R?(\d+)\s*(FLO|BLO)?\s*[:：]?\s*(.+))$/i
    );
    if (surfaceEdgeMatch && rounds.length > 0) {
      const targetOneBased = parseInt(surfaceEdgeMatch[1] || surfaceEdgeMatch[3], 10);
      const targetIdx = Math.max(0, Math.min(rounds.length - 1, targetOneBased - 1));
      const targetRound = rounds[targetIdx];
      const targetCount = targetRound?.outCount ?? 0;
      const edgeLoopRaw = (surfaceEdgeMatch[4] || "").toLowerCase();
      const attachLoop: LoopModifier =
        edgeLoopRaw === "blo" ? "blo" : "flo";
      const stitchSpecRaw = (surfaceEdgeMatch[2] || surfaceEdgeMatch[5] || "SL").trim();
      const edgeCode = resolveStitchToken(stitchSpecRaw.replace(/^\d+/, ""), notation) ?? "SL";
      if (targetCount > 0) {
        const edgeOps: StitchOp[] = [];
        const span = {
          lineIndex,
          charStart: lineStart,
          charEnd: lineEnd,
          tokenText: trimmedLine,
          rawLine
        };
        for (let k = 0; k < targetCount; k++) {
          edgeOps.push({ code: edgeCode, loopMod: attachLoop, source: { ...span } });
        }
        const edgeSpec = STITCH_CATALOG[edgeCode];
        const edgeRoundIdx = rounds.length;
        totalStitches += targetCount * edgeSpec.outCount;
        rounds.push({
          lineIndex,
          roundIndex: edgeRoundIdx,
          label: `R${targetOneBased} 补边`,
          rawText: trimmedLine,
          sourceLineIndex: lineIndex,
          sourceRawLine: rawLine,
          sourceLineStart: lineStart,
          sourceLineEnd: lineEnd,
          ops: edgeOps,
          inCount: targetCount * edgeSpec.inCount,
          outCount: targetCount * edgeSpec.outCount,
          color: activeColor,
          turningChains: 0,
          isJoined: true,
          isDrawstringRound: false,
          defaultLoopMod: attachLoop,
          surfaceAttachRound: targetIdx,
          surfaceAttachLoop: attachLoop
        });
      }
      continue;
    }

    // 5b. Cross-round pattern repetition (`R7-9: 重复R5-6` / `R7-R9: 重复R5-R6`, NOT twin-tube `引拔相连`)
    const repeatRangeHeader = trimmedLine.match(
      /^(?:Round|Row|R|第)\s*(\d+)\s*[-–~～至到]\s*(?:Round|Row|R)?\s*(\d+)\s*(?:圈|行)?\s*[:：.\-]?\s*重复\s*R?(\d+)\s*[-–~～至到]\s*R?(\d+)\s*$/i
    );
    if (repeatRangeHeader && rounds.length > 0) {
      const dstStart = parseInt(repeatRangeHeader[1], 10);
      const dstEnd = parseInt(repeatRangeHeader[2], 10);
      const srcStart = Math.max(0, parseInt(repeatRangeHeader[3], 10) - 1);
      const srcEnd = Math.min(rounds.length - 1, parseInt(repeatRangeHeader[4], 10) - 1);
      const dstCount = Math.min(40, Math.max(1, dstEnd - dstStart + 1));
      const srcSpanLen = Math.max(1, srcEnd - srcStart + 1);
      for (let rep = 0; rep < dstCount; rep++) {
        const srcRd = rounds[srcStart + (rep % srcSpanLen)];
        if (!srcRd) continue;
        const roundIndex = rounds.length;
        const label = mode === "flat" ? `Row ${roundIndex + 1}` : `R${roundIndex + 1}`;
        totalStitches += srcRd.outCount;
        rounds.push({
          ...srcRd,
          lineIndex,
          roundIndex,
          label,
          rawText: trimmedLine,
          sourceLineIndex: lineIndex,
          sourceRawLine: rawLine,
          sourceLineStart: lineStart,
          sourceLineEnd: lineEnd,
          color: activeColor,
          ops: srcRd.ops.map((o) => ({
            ...o,
            source: {
              lineIndex,
              charStart: lineStart,
              charEnd: lineEnd,
              tokenText: trimmedLine,
              rawLine
            }
          }))
        });
      }
      continue;
    }

    // 5. Standalone craft note lines (e.g. `从耳朵钩起`, `断线`, `塞棉`, `眼睛在R13-R15间`)
    if (isCraftNoteOnlyLine(trimmedLine)) {
      if (/^断线/i.test(trimmedLine) && rounds.length > 0 && !activeBranchId) {
        const srcId = `branch-${++autoBranchSeq}`;
        const srcList = ensureBranchRegistered(srcId);
        for (let idx = 0; idx < rounds.length; idx++) {
          rounds[idx].branch = {
            branchId: srcId,
            branchIndex: 0,
            branchSiblingCount: 1,
            localRoundIndex: idx,
            isBranchStart: idx === 0
          };
          srcList.push(idx);
        }
        activeBranchId = null;
      }
      continue;
    }

    // If a previous branch ended via `断线` and a fresh `R1:` starts, auto-open a new sibling branch!
    if (
      !activeBranchId &&
      !pendingJoin &&
      branchOrder.length > 0 &&
      /^(?:Round|R|第)\s*1\b/i.test(trimmedLine)
    ) {
      activeBranchId = `branch-${++autoBranchSeq}`;
      ensureBranchRegistered(activeBranchId);
      pendingBranchStart = true;
    }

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
    // Detect chain-ring start (`8ch引拔成环，环内钩15F`), oval chain start (`5ch（回到倒数第二个单山钩）：...`),
    // and slip-stitch start-cursor shift (`引拔过渡到第二针`)!
    let chainRingSize: number | undefined = undefined;
    let ovalChainLength: number | undefined = undefined;
    let startParentOffset: number | undefined = undefined;
    const lineHasCycleLoop = /循环\s*$/.test(trimmedLine);

    const chainRingMatch = masked.match(/(\d+)\s*(?:ch|锁针)\s*(?:引拔)?成环(?:[,，\s]*环内(?:钩)?)?/i);
    if (chainRingMatch) {
      chainRingSize = Math.max(3, parseInt(chainRingMatch[1], 10));
      masked = maskWithSpaces(masked, /(\d+)\s*(?:ch|锁针)\s*(?:引拔)?成环(?:[,，\s]*环内(?:钩)?)?/i);
    }

    const ovalMatch = masked.match(
      /(\d+)\s*(?:ch|锁针)\s*[（(][^）)]*(?:倒数?第?[二2]|单山|挑山)[^）)]*[）)]\s*[:：,，\s]*/i
    );
    if (ovalMatch) {
      ovalChainLength = Math.max(2, parseInt(ovalMatch[1], 10));
      masked = maskWithSpaces(
        masked,
        /(\d+)\s*(?:ch|锁针)\s*[（(][^）)]*(?:倒数?第?[二2]|单山|挑山)[^）)]*[）)]\s*[:：,，\s]*/i
      );
    }

    const offsetMatch = masked.match(/引拔(?:过渡)?(?:到|至)第?\s*([一二三四五六七八九十\d]+)\s*针?[,，\s]*/i);
    if (offsetMatch) {
      startParentOffset = Math.max(0, parseCnOrArabicNum(offsetMatch[1]) - 1);
      masked = maskWithSpaces(masked, /引拔(?:过渡)?(?:到|至)第?\s*([一二三四五六七八九十\d]+)\s*针?[,，\s]*/i);
    }

    masked = maskWithSpaces(
      masked,
      /[（(]\s*(?:只?钩)?(?:内|外|前|后|远离自己的|靠近自己的)半针\s*[）)]/gi
    );
    masked = maskWithSpaces(
      masked,
      /\[?\b(?:BLO|FLO)\b\]?(?![-_])|后半针|前半针|内半针|外半针|远离自己的半针|靠近自己的半针/gi
    );
    masked = maskWithSpaces(masked, /\[?\s*(?:抽绳|drawstring)\s*\]?/gi);
    masked = maskWithSpaces(masked, /(?:\d+\s*ch|立\d+锁?针?)\s*(?:翻转|翻面)[,，\s]*/gi);
    masked = maskWithSpaces(
      masked,
      /(?:翻转片钩|片钩翻转|环起|环形起针|魔法环|MR\b|magic\s*ring|turn|翻面|翻转|引拔合圈|引拔收尾|循环)/gi
    );
    masked = maskWithSpaces(masked, /[（(]\s*\d+\s*(?:针|sts?)?\s*[）)]\s*$/i);
    // Strip verbose parenthetical prose notes like `（2个针目钩一个枣形针...）` (keep short stitch clusters!)
    masked = maskWithSpaces(masked, /[（(][^）()]*[\u4e00-\u9fa5]{5,}[^）()]*[）)]/g);

    // Dynamic full-round shorthand (`钩一圈x`, `一圈x`, `引拔一圈`, `一圈引拔`): expand to previous round's stitch count!
    const prevRoundOut = rounds.length > 0 ? rounds[rounds.length - 1].outCount : 0;
    let fullRoundExpandedCode: ReturnType<typeof resolveStitchToken> = null;
    if (prevRoundOut > 0) {
      const fullRoundA = masked.match(/^\s*(?:钩)?一圈\s*([a-zA-Z\u4e00-\u9fa5]+)\s*$/i);
      const fullRoundB = masked.match(/^\s*([a-zA-Z\u4e00-\u9fa5]+)\s*一圈\s*$/i);
      const rawFullWord = fullRoundA?.[1] ?? fullRoundB?.[1] ?? null;
      if (rawFullWord) {
        fullRoundExpandedCode = resolveStitchToken(rawFullWord, notation);
      }
    }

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
    // Context hint: if tutorial note explicitly specifies "2个针目钩一个枣形针", map 枣形针 -> PUFFA (2-in, 1-out)!
    const lineUsesTwoStPuff = /[2两二]\s*个?针目钩[1一]个?枣形针/i.test(trimmedLine);

    const ops: StitchOp[] = [];
    const shellCounter = { next: 1 };

    if (fullRoundExpandedCode) {
      const span = {
        lineIndex,
        charStart: lineStart,
        charEnd: lineEnd,
        tokenText: trimmedLine,
        rawLine
      };
      for (let k = 0; k < prevRoundOut; k++) {
        ops.push({ code: fullRoundExpandedCode, loopMod: defaultLoopMod, source: { ...span } });
      }
    } else {
      const tokens: AnchoredToken[] = [];
      scanAnchoredTokens(
        masked,
        rawLine,
        lineStart,
        0,
        masked.length,
        undefined,
        undefined,
        shellCounter,
        tokens
      );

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
        let tokenShellId = tokObj.shellGroupId;
        if (/^blo[-_]/i.test(cleanTok)) {
          tokenMod = "blo";
          cleanTok = cleanTok.replace(/^blo[-_]/i, "");
        } else if (/^flo[-_]/i.test(cleanTok)) {
          tokenMod = "flo";
          cleanTok = cleanTok.replace(/^flo[-_]/i, "");
        }
        // Chain-space shell shorthand (`锁针洞3F`, `锁针洞内3F`, `洞内3F`): all stitches share 1 parent chain-space!
        const chSpMatch = cleanTok.match(/^(?:锁针洞内?|洞内|ch-?sp)(.+)$/i);
        if (chSpMatch) {
          cleanTok = chSpMatch[1];
          if (tokenShellId === undefined) {
            tokenShellId = shellCounter.next++;
          }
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
        if (code === "PUFF" && lineUsesTwoStPuff) {
          code = "PUFFA";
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
            ...(tokenShellId !== undefined ? { shellGroupId: tokenShellId } : {}),
            source: { ...sourceSpan },
            ...(tokObj.repeatGroup ? { repeatGroup: { ...tokObj.repeatGroup } } : {})
          });
        }
      }

      // Dynamic `循环` (repeat to end of round, e.g. `(短针, 下拉短针) 循环`): tile cleanly across `prevRoundOut`!
      if (lineHasCycleLoop && prevRoundOut > 0 && ops.length > 0) {
        const unitOps = ops.slice();
        const unitIn = unitOps.reduce((acc, o) => acc + STITCH_CATALOG[o.code].inCount, 0);
        if (unitIn > 0 && unitIn < prevRoundOut) {
          ops.length = 0;
          let consumed = 0;
          let idx = 0;
          while (consumed < prevRoundOut) {
            const template = unitOps[idx % unitOps.length];
            const need = STITCH_CATALOG[template.code].inCount;
            if (consumed + need > prevRoundOut) break;
            ops.push({
              ...template,
              ...(template.source ? { source: { ...template.source } } : {})
            });
            consumed += need;
            idx++;
          }
        }
      }
    }

    if (ops.length === 0) continue;

    // Compute exact round inCount / outCount (all ops sharing a `shellGroupId` consume ONE single parent stitch!)
    let inCount = 0;
    let outCount = 0;
    const countedShells = new Set<number>();
    for (const op of ops) {
      const spec = STITCH_CATALOG[op.code];
      if (op.shellGroupId !== undefined) {
        if (!countedShells.has(op.shellGroupId)) {
          countedShells.add(op.shellGroupId);
          inCount += 1;
        }
      } else {
        inCount += spec.inCount;
      }
      outCount += spec.outCount;
    }

    for (let rep = 0; rep < repeatRounds; rep++) {
      const roundIndex = rounds.length;
      const isDrawstringRound =
        (lineHasDrawstring && rep === repeatRounds - 1) ||
        (explicitDrawstringOneBased > 0 && roundIndex + 1 === explicitDrawstringOneBased);
      if (isDrawstringRound) drawstringRound = roundIndex;

      // Build optional multi-tube branch/join metadata (left undefined for standard single-tube patterns!)
      let branchInfo: ParsedLine["branch"] = undefined;
      if (pendingJoin) {
        const joinSourceRounds: number[] = [];
        const sibCount = pendingJoin.sourceBranchIds.length;
        for (let bIdx = 0; bIdx < sibCount; bIdx++) {
          const bId = pendingJoin.sourceBranchIds[bIdx];
          const bRounds = branchRoundIndices.get(bId);
          if (bRounds && bRounds.length > 0) {
            joinSourceRounds.push(bRounds[bRounds.length - 1]);
            for (let k = 0; k < bRounds.length; k++) {
              const targetRd = rounds[bRounds[k]];
              if (targetRd) {
                targetRd.branch = {
                  branchId: bId,
                  branchIndex: bIdx,
                  branchSiblingCount: sibCount,
                  localRoundIndex: k,
                  isBranchStart: k === 0
                };
              }
            }
          }
        }
        if (joinSourceRounds.length >= 2) {
          branchInfo = {
            branchId: "main",
            branchIndex: 0,
            branchSiblingCount: 1,
            localRoundIndex: 0,
            isBranchStart: false,
            joinSourceRounds,
            ...(pendingJoin.bridgeChains > 0 ? { joinBridgeChains: pendingJoin.bridgeChains } : {})
          };
        }
        pendingJoin = null;
      } else if (activeBranchId) {
        const list = ensureBranchRegistered(activeBranchId);
        const localIdx = list.length;
        branchInfo = {
          branchId: activeBranchId,
          branchIndex: Math.max(0, branchOrder.indexOf(activeBranchId)),
          branchSiblingCount: Math.max(1, branchOrder.length),
          localRoundIndex: localIdx,
          isBranchStart: pendingBranchStart || localIdx === 0
        };
        list.push(roundIndex);
        pendingBranchStart = false;
      }

      const label =
        mode === "flat"
          ? `Row ${roundIndex + 1}`
          : branchInfo && branchInfo.branchId !== "main"
          ? `${branchInfo.branchId} · R${branchInfo.localRoundIndex + 1}`
          : `R${roundIndex + 1}`;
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
        defaultLoopMod,
        ...(branchInfo ? { branch: branchInfo } : {}),
        ...(startParentOffset !== undefined && rep === 0 ? { startParentOffset } : {}),
        ...(chainRingSize !== undefined && rep === 0 ? { chainRingSize } : {}),
        ...(ovalChainLength !== undefined && rep === 0 ? { ovalChainLength } : {})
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
