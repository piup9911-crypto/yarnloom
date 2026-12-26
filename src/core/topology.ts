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
    } else if (rd.surfaceAttachRound !== undefined) {
      // Secondary surface edge attached to an earlier round's leftover loops (e.g. R3 FLO slip-stitch trim!)
      orderedPrev = roundNodeIds[rd.surfaceAttachRound] ?? [];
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
          const mR = srcR.length;
          const halfR = Math.floor(mR / 2);
          // True single-point slip-stitch kiss (`从第一个耳朵第一针引拔相连`):
          // touches ONLY the single tangent stitch between the two round ears — NEVER flattens or glues the ear walls together!
          joinSeamPairs.push([srcL[0], srcR[halfR]]);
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

    // Precompute total emitted stitch count per Same-Stitch Shell Cluster so sibling fan indexing spans the whole shell!
    const shellTotalOut = new Map<number, number>();
    const shellEmitted = new Map<number, number>();
    const shellParentMap = new Map<number, number[]>();
    for (const op of rd.ops) {
      if (op.shellGroupId !== undefined) {
        const spec = STITCH_CATALOG[op.code];
        shellTotalOut.set(op.shellGroupId, (shellTotalOut.get(op.shellGroupId) ?? 0) + spec.outCount);
      }
    }

    let parentCursor = rd.startParentOffset ?? 0;

    for (let opIdx = 0; opIdx < rd.ops.length; opIdx++) {
      const op = rd.ops[opIdx];
      const spec = STITCH_CATALOG[op.code];
      const parents: number[] = [];

      if (orderedPrev.length > 0) {
        if (op.shellGroupId !== undefined) {
          // Same-stitch Shell Cluster: all ops in this cluster share ONE single parent stitch/chain-space!
          // Inline `CH` spaces inside a shell (e.g. `(F, 1ch, E, 1ch, F)`) float cleanly at the top rim
          // between tall legs without a short vertical post pulling them down to the base round!
          let shared = shellParentMap.get(op.shellGroupId);
          if (!shared) {
            const pIdx =
              parsed.mode === "round"
                ? ((parentCursor % orderedPrev.length) + orderedPrev.length) % orderedPrev.length
                : Math.min(orderedPrev.length - 1, parentCursor);
            shared = [orderedPrev[pIdx]];
            shellParentMap.set(op.shellGroupId, shared);
            parentCursor += 1;
          }
          if (op.code !== "CH") {
            parents.push(...shared);
          }
        } else if (spec.inCount > 0) {
          const spikeDelta = spec.parentRoundDelta ?? 1;
          const canSpikeTwoDown =
            spikeDelta >= 2 &&
            r >= 2 &&
            !rd.branch?.joinSourceRounds &&
            !parsed.rounds[r - 1]?.branch?.isBranchStart &&
            roundNodeIds[r - 2]?.length > 0;
          if (canSpikeTwoDown) {
            // Spike stitch (`下拉短针`): advances R-1 cursor by 1, but anchors its vertical post 2 rounds down into R-2!
            const grandIds = roundNodeIds[r - 2];
            const prevIdxMod =
              ((parentCursor % orderedPrev.length) + orderedPrev.length) % orderedPrev.length;
            const grandIdx = Math.min(
              grandIds.length - 1,
              Math.floor((prevIdxMod / Math.max(1, orderedPrev.length)) * grandIds.length)
            );
            parents.push(grandIds[grandIdx]);
            parentCursor += spec.inCount;
          } else {
            for (let c = 0; c < spec.inCount; c++) {
              const rawIdx = parentCursor + c;
              const pIdx =
                parsed.mode === "round"
                  ? ((rawIdx % orderedPrev.length) + orderedPrev.length) % orderedPrev.length
                  : Math.min(orderedPrev.length - 1, rawIdx);
              parents.push(orderedPrev[pIdx]);
            }
            parentCursor += spec.inCount;
          }
        }
      }

      // Skip stitch (`K` / `sk`): consumed parent cursor above, emits 0 stitch nodes!
      if (spec.outCount === 0) continue;

      const sourceLineIndex = op.source?.lineIndex ?? rd.sourceLineIndex ?? rd.lineIndex;
      const repeat = op.repeatGroup;
      const clusterSize = op.shellGroupId !== undefined ? shellTotalOut.get(op.shellGroupId) ?? spec.outCount : spec.outCount;

      for (let s = 0; s < spec.outCount; s++) {
        const id = nodes.length;
        let sibIdx = s;
        if (op.shellGroupId !== undefined) {
          sibIdx = shellEmitted.get(op.shellGroupId) ?? 0;
          shellEmitted.set(op.shellGroupId, sibIdx + 1);
        }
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
          siblingIndex: sibIdx,
          siblingCount: clusterSize,
          rowDirection,
          ...(spec.parentRoundDelta && spec.parentRoundDelta >= 2 ? { isSpike: true } : {}),
          ...(op.shellGroupId !== undefined ? { shellGroupId: op.shellGroupId } : {}),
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
