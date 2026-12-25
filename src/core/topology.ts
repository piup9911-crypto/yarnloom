import { STITCH_CATALOG } from "./stitches";
import type { ParseResult, StitchKind, StitchNode, TopologyGraph } from "./types";

export interface StitchLocationInfo {
  nodeId: number;
  roundIndex: number;
  roundLabel: string;
  stitchIndex1Based: number;
  roundStitchCount: number;
  stitchKind: StitchKind;
  stitchNameZh: string;
  stitchNameEn: string;
  siblingIndex: number;
  siblingCount: number;
  sourceLineIndex: number;
  sourceCharStart: number;
  sourceCharEnd: number;
  sourceTokenText: string;
  repeatIndex?: number;
  repeatTotal?: number;
  repeatGroupStart?: number;
  repeatGroupEnd?: number;
  summaryZh: string;
  summaryEn: string;
}

export function buildTopology(parsed: ParseResult): TopologyGraph {
  const nodes: StitchNode[] = [];
  const roundRanges: Array<{ start: number; count: number }> = [];
  const roundNodeIds: number[][] = [];
  const strandOrder: number[] = [];
  const branchJoinMap: Record<number, number[]> = {};
  const joinOrderedParents: Record<number, number[]> = {};
  const joinSeamPairs: Array<[number, number]> = [];
  let hasBranchJoin = false;

  for (let r = 0; r < parsed.rounds.length; r++) {
    const rd = parsed.rounds[r];
    const curIds: number[] = [];
    const start = nodes.length;

    const rowDirection: 1 | -1 = parsed.mode === "flat" && r % 2 === 1 ? -1 : 1;
    let orderedPrev: number[] = [];
    const joinSources = rd.branch?.joinSourceRounds;

    if (r === 0 || rd.branch?.isBranchStart) {
      orderedPrev = [];
    } else if (joinSources && joinSources.length >= 2) {
      hasBranchJoin = true;
      branchJoinMap[r] = [...joinSources];
      const B = joinSources.length;
      const seamNodePerBranch: number[] = [];
      for (let b = 0; b < B; b++) {
        const srcIds = roundNodeIds[joinSources[b]] ?? [];
        const m = srcIds.length;
        if (m === 0) continue;
        // Seam-aligned winding phase (0-twist Pair-of-Pants manifold):
        // - For B=2 (left at -X, right at +X): left seam faces +X (theta=0 -> k=0), right seam faces -X (theta=pi -> k=m/2)!
        // - For B>=3: branch b at angle alpha_b faces inward seam at (alpha_b + pi) mod 2pi.
        const seamIdx =
          B === 2
            ? b === 0
              ? 0
              : Math.floor(m / 2)
            : Math.round(((b / B + 0.5) % 1) * m) % m;
        seamNodePerBranch.push(srcIds[seamIdx]);
        for (let j = 0; j < m; j++) {
          orderedPrev.push(srcIds[(seamIdx + j) % m]);
        }
      }
      joinOrderedParents[r] = orderedPrev.slice();
      if (B === 2) {
        const srcL = roundNodeIds[joinSources[0]] ?? [];
        const srcR = roundNodeIds[joinSources[1]] ?? [];
        if (srcL.length >= 2 && srcR.length >= 2) {
          const mL = srcL.length;
          const mR = srcR.length;
          const halfR = Math.floor(mR / 2);
          // Front-to-front, back-to-back & cross-locked X-mirror-symmetric seam stitches
          // keeping the two 12X tubes hugging tightly in a true figure-8 (∞) waist with ZERO gap or twist!
          const lBack = srcL[0];
          const lFront = srcL[mL - 1];
          const rBack = srcR[(halfR - 1 + mR) % mR];
          const rFront = srcR[halfR];
          joinSeamPairs.push([lBack, rBack]);
          joinSeamPairs.push([lFront, rFront]);
          joinSeamPairs.push([lBack, rFront]);
          joinSeamPairs.push([lFront, rBack]);
        }
      } else {
        for (let b = 0; b < seamNodePerBranch.length; b++) {
          const nextB = (b + 1) % seamNodePerBranch.length;
          joinSeamPairs.push([seamNodePerBranch[b], seamNodePerBranch[nextB]]);
        }
      }
    } else {
      const prevIds = r > 0 ? roundNodeIds[r - 1] : [];
      orderedPrev = parsed.mode === "flat" && r > 0 ? [...prevIds].reverse() : prevIds;
    }

    let parentCursor = 0;

    for (let opIdx = 0; opIdx < rd.ops.length; opIdx++) {
      const op = rd.ops[opIdx];
      const spec = STITCH_CATALOG[op.code];
      const parents: number[] = [];

      if (orderedPrev.length > 0 && spec.inCount > 0) {
        for (let c = 0; c < spec.inCount; c++) {
          const pIdx =
            parsed.mode === "round"
              ? (parentCursor + c) % orderedPrev.length
              : Math.min(orderedPrev.length - 1, parentCursor + c);
          parents.push(orderedPrev[pIdx]);
        }
        parentCursor += spec.inCount;
      }

      const sourceLineIndex = op.source?.lineIndex ?? rd.sourceLineIndex ?? rd.lineIndex;
      const repeat = op.repeatGroup;

      for (let s = 0; s < spec.outCount; s++) {
        const id = nodes.length;
        const node: StitchNode = {
          id,
          round: r,
          indexInRound: curIds.length,
          code: op.code,
          archetype: spec.archetype,
          height: spec.height,
          widthFactor: spec.widthFactor,
          postStiffness: spec.postStiffness,
          postOffset: spec.postOffset,
          independentWidth: Boolean(spec.independentWidth),
          loopMod: op.loopMod,
          color: rd.color,
          parents: parents.slice(),
          opIndex: opIdx,
          opIndexInRound: opIdx,
          siblingIndex: s,
          siblingCount: spec.outCount,
          rowDirection,
          sourceLineIndex
        };

        if (op.source) {
          node.sourceCharStart = op.source.charStart;
          node.sourceCharEnd = op.source.charEnd;
          node.sourceTokenText = op.source.tokenText;
        }
        if (repeat) {
          node.repeatIndex = repeat.index;
          node.repeatTotal = repeat.total;
          node.repeatGroupStart = repeat.groupStart;
          node.repeatGroupEnd = repeat.groupEnd;
        }

        nodes.push(node);
        curIds.push(id);
        strandOrder.push(id);
      }
    }

    roundNodeIds.push(curIds);
    roundRanges.push({ start, count: curIds.length });
  }

  return {
    mode: parsed.mode,
    nodes,
    rounds: parsed.rounds,
    roundRanges,
    strandOrder,
    drawstringRound: parsed.drawstringRound,
    ...(hasBranchJoin
      ? {
          hasBranchJoin: true,
          branchJoinMap,
          joinOrderedParents,
          joinSeamPairs
        }
      : {})
  };
}

export function describeStitchLocation(
  graph: TopologyGraph,
  nodeId: number
): StitchLocationInfo | null {
  if (!Number.isInteger(nodeId) || nodeId < 0 || nodeId >= graph.nodes.length) {
    return null;
  }

  const node = graph.nodes[nodeId];
  const round = graph.rounds[node.round];
  const range = graph.roundRanges[node.round];
  if (!node || !round || !range) {
    return null;
  }

  const spec = STITCH_CATALOG[node.code];
  const stitchIndex1Based = node.indexInRound + 1;
  const roundStitchCount = range.count;
  const sourceLineIndex = node.sourceLineIndex ?? round.sourceLineIndex ?? round.lineIndex;
  const sourceCharStart = node.sourceCharStart ?? round.sourceLineStart ?? 0;
  const sourceCharEnd = node.sourceCharEnd ?? round.sourceLineEnd ?? 0;
  const sourceTokenText = node.sourceTokenText ?? round.rawText;

  const loopZh =
    node.loopMod === "blo" ? " [内半针]" : node.loopMod === "flo" ? " [外半针]" : "";
  const loopEn =
    node.loopMod === "blo" ? " [BLO]" : node.loopMod === "flo" ? " [FLO]" : "";

  const siblingZh =
    node.siblingCount > 1 ? `（第 ${node.siblingIndex + 1}/${node.siblingCount} 针）` : "";
  const siblingEn =
    node.siblingCount > 1 ? ` (st ${node.siblingIndex + 1}/${node.siblingCount})` : "";

  const hasRepeat =
    node.repeatIndex !== undefined &&
    node.repeatTotal !== undefined &&
    node.repeatTotal > 0;

  const groupZh = hasRepeat
    ? `第 ${node.repeatIndex! + 1}/${node.repeatTotal!} 组「${sourceTokenText}」`
    : sourceTokenText
      ? `「${sourceTokenText}」`
      : "";
  const groupEn = hasRepeat
    ? `Repeat ${node.repeatIndex! + 1}/${node.repeatTotal!} "${sourceTokenText}"`
    : sourceTokenText
      ? `"${sourceTokenText}"`
      : "";

  const zhParts = [
    round.label,
    `第 ${stitchIndex1Based} / ${roundStitchCount} 针`,
    `${spec.cn} ${spec.labelZh}${loopZh}${siblingZh}`
  ];
  if (groupZh) zhParts.push(groupZh);

  const enParts = [
    round.label,
    `St ${stitchIndex1Based} / ${roundStitchCount}`,
    `${spec.labelEn}${loopEn}${siblingEn}`
  ];
  if (groupEn) enParts.push(groupEn);

  const info: StitchLocationInfo = {
    nodeId: node.id,
    roundIndex: node.round,
    roundLabel: round.label,
    stitchIndex1Based,
    roundStitchCount,
    stitchKind: node.code,
    stitchNameZh: spec.labelZh,
    stitchNameEn: spec.labelEn,
    siblingIndex: node.siblingIndex,
    siblingCount: node.siblingCount,
    sourceLineIndex,
    sourceCharStart,
    sourceCharEnd,
    sourceTokenText,
    summaryZh: zhParts.join(" · "),
    summaryEn: enParts.join(" · ")
  };

  if (hasRepeat) {
    info.repeatIndex = node.repeatIndex;
    info.repeatTotal = node.repeatTotal;
    if (node.repeatGroupStart !== undefined) info.repeatGroupStart = node.repeatGroupStart;
    if (node.repeatGroupEnd !== undefined) info.repeatGroupEnd = node.repeatGroupEnd;
  }

  return info;
}

export function findNodesForSourceOffset(
  graph: TopologyGraph,
  charOffset: number
): { roundIndex: number; nodeIds: number[] } | null {
  if (!Number.isFinite(charOffset) || charOffset < 0 || graph.nodes.length === 0) {
    return null;
  }

  // Tier 1: Exact stitch token span `[sourceCharStart, sourceCharEnd)`
  const tokenNodeIds: number[] = [];
  let tokenRoundIndex = -1;
  for (let i = 0; i < graph.nodes.length; i++) {
    const nd = graph.nodes[i];
    if (
      nd.sourceCharStart !== undefined &&
      nd.sourceCharEnd !== undefined &&
      charOffset >= nd.sourceCharStart &&
      charOffset < nd.sourceCharEnd
    ) {
      if (tokenRoundIndex === -1) tokenRoundIndex = nd.round;
      tokenNodeIds.push(nd.id);
    }
  }
  if (tokenNodeIds.length > 0) {
    return { roundIndex: tokenRoundIndex, nodeIds: tokenNodeIds };
  }

  // Tier 2: Enclosing repeat group span `[repeatGroupStart, repeatGroupEnd)` (narrowest span wins for nested repeats)
  let bestGroupStart = -1;
  let bestGroupEnd = -1;
  let bestGroupLen = Infinity;
  for (let i = 0; i < graph.nodes.length; i++) {
    const nd = graph.nodes[i];
    if (
      nd.repeatGroupStart !== undefined &&
      nd.repeatGroupEnd !== undefined &&
      charOffset >= nd.repeatGroupStart &&
      charOffset < nd.repeatGroupEnd
    ) {
      const len = nd.repeatGroupEnd - nd.repeatGroupStart;
      if (len < bestGroupLen) {
        bestGroupLen = len;
        bestGroupStart = nd.repeatGroupStart;
        bestGroupEnd = nd.repeatGroupEnd;
      }
    }
  }
  if (bestGroupStart !== -1) {
    const groupNodeIds: number[] = [];
    let groupRoundIndex = -1;
    for (let i = 0; i < graph.nodes.length; i++) {
      const nd = graph.nodes[i];
      if (
        nd.sourceCharStart !== undefined &&
        nd.sourceCharEnd !== undefined &&
        nd.sourceCharStart >= bestGroupStart &&
        nd.sourceCharEnd <= bestGroupEnd
      ) {
        if (groupRoundIndex === -1) groupRoundIndex = nd.round;
        groupNodeIds.push(nd.id);
      }
    }
    if (groupNodeIds.length > 0) {
      return { roundIndex: groupRoundIndex, nodeIds: groupNodeIds };
    }
  }

  // Tier 3: Enclosing parsed round line `[sourceLineStart, sourceLineEnd]`
  const lineNodeIds: number[] = [];
  let lineRoundIndex = -1;
  for (let r = 0; r < graph.rounds.length; r++) {
    const rd = graph.rounds[r];
    if (
      rd.sourceLineStart !== undefined &&
      rd.sourceLineEnd !== undefined &&
      charOffset >= rd.sourceLineStart &&
      charOffset <= rd.sourceLineEnd
    ) {
      const range = graph.roundRanges[r];
      if (range && range.count > 0) {
        if (lineRoundIndex === -1) lineRoundIndex = r;
        for (let k = 0; k < range.count; k++) {
          lineNodeIds.push(range.start + k);
        }
      }
    }
  }
  if (lineNodeIds.length > 0) {
    return { roundIndex: lineRoundIndex, nodeIds: lineNodeIds };
  }

  return null;
}
