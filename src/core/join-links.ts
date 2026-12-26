import type { StitchLink, StitchLinkKind, TopologyGraph } from "./types";

/**
 * Pure, generic point-to-point stitch connection engine for the C4D-style
 * "System Auto-Propose -> Manual Magnetic Snap Adjust -> Confirm & Generate" workflow.
 *
 * Works across symmetric multi-tube joins (bunny ears, twin legs, 3+ tubes) and any
 * arbitrary user-chosen pair of stitches on a TopologyGraph.
 */

export function formatStitchNodeShortLabel(
  graph: TopologyGraph,
  nodeId: number,
  lang: "zh" | "en" = "zh"
): string {
  const nd = graph.nodes[nodeId];
  if (!nd) return `#${nodeId}`;
  const rd = graph.rounds[nd.round];
  const st1 = nd.indexInRound + 1;
  if (!rd) return `R${nd.round + 1}#${st1}`;

  if (rd.branch && rd.branch.branchId !== "main") {
    const bIdx = rd.branch.branchIndex;
    const localR = rd.branch.localRoundIndex + 1;
    if (rd.branch.branchSiblingCount === 2) {
      const side =
        lang === "zh" ? (bIdx === 0 ? "左支" : "右支") : bIdx === 0 ? "L" : "R";
      return `${side} R${localR} · #${st1}`;
    }
    const prefix = lang === "zh" ? `支${bIdx + 1}` : `B${bIdx + 1}`;
    return `${prefix} R${localR} · #${st1}`;
  }

  return `${rd.label} · #${st1}`;
}

function wrapIndex(idx: number, len: number): number {
  return ((idx % len) + len) % len;
}

/**
 * Generates clean, mirror-symmetric default point-to-point links for any multi-tube join
 * (e.g. twin bunny ears or twin legs):
 *   - Center slip-stitch kiss (`seam`): `L[0] <-> R[half + phaseShiftB]`
 *   - Symmetric Front Saddle bridge (`quad-bridge`): `L[mL - 1] <-> R[half + 1 + phaseShiftB]`
 *   - Symmetric Back Saddle bridge (`quad-bridge`): `L[1] <-> R[half - 1 + phaseShiftB]`
 *
 * These three links cleanly form TWO mirror-symmetric 4-sided saddle quads:
 *   Front quad: `(L[0], R[half], R[half+1], L[mL-1])`
 *   Back quad:  `(L[0], R[half], R[half-1], L[1])`
 */
export function extractDefaultJoinLinks(
  graph: TopologyGraph,
  phaseShiftB = 0
): StitchLink[] {
  if (!graph.branchJoinMap) return [];
  const links: StitchLink[] = [];
  let seq = 1;

  for (const [joinRoundStr, srcRounds] of Object.entries(graph.branchJoinMap)) {
    const B = srcRounds.length;
    if (B < 2) continue;

    if (B === 2) {
      const rgL = graph.roundRanges[srcRounds[0]];
      const rgR = graph.roundRanges[srcRounds[1]];
      if (!rgL || !rgR || rgL.count < 3 || rgR.count < 3) continue;

      const mL = rgL.count;
      const mR = rgR.count;
      const seamL = 0;
      const seamR = wrapIndex(Math.floor(mR / 2) + phaseShiftB, mR);

      // 1. Center slip-stitch kiss (`引拔相连`)
      links.push({
        id: `auto-seam-${joinRoundStr}-${seq++}`,
        nodeA: rgL.start + seamL,
        nodeB: rgR.start + seamR,
        kind: "seam",
        restFactor: 0.34,
        auto: true
      });

      // 2. Mirror-symmetric Front Saddle top bridge (`L[mL-1]` front-inner <-> `R[seamR+1]` front-inner)
      links.push({
        id: `auto-front-${joinRoundStr}-${seq++}`,
        nodeA: rgL.start + wrapIndex(seamL - 1, mL),
        nodeB: rgR.start + wrapIndex(seamR + 1, mR),
        kind: "quad-bridge",
        restFactor: 1.18,
        auto: true
      });

      // 3. Mirror-symmetric Back Saddle top bridge (`L[1]` back-inner <-> `R[seamR-1]` back-inner)
      links.push({
        id: `auto-back-${joinRoundStr}-${seq++}`,
        nodeA: rgL.start + wrapIndex(seamL + 1, mL),
        nodeB: rgR.start + wrapIndex(seamR - 1, mR),
        kind: "quad-bridge",
        restFactor: 1.18,
        auto: true
      });
    } else {
      // N-tube ring join (B >= 3): seam-kiss each adjacent pair of branches around the junction
      const seamNodes: number[] = [];
      for (let b = 0; b < B; b++) {
        const rg = graph.roundRanges[srcRounds[b]];
        if (!rg || rg.count < 2) continue;
        const rawIdx = Math.round(((b / B + 0.5) % 1) * rg.count) + (b === 1 ? phaseShiftB : 0);
        seamNodes.push(rg.start + wrapIndex(rawIdx, rg.count));
      }
      for (let b = 0; b < seamNodes.length; b++) {
        const nextB = (b + 1) % seamNodes.length;
        links.push({
          id: `auto-seam-${joinRoundStr}-${seq++}`,
          nodeA: seamNodes[b],
          nodeB: seamNodes[nextB],
          kind: "seam",
          restFactor: 0.34,
          auto: true
        });
      }
    }
  }

  return links;
}

/**
 * Checks whether two node IDs are immediate neighbors along the same round (wrapping in round mode).
 */
export function areRoundNeighbors(graph: TopologyGraph, u: number, v: number): boolean {
  const nu = graph.nodes[u];
  const nv = graph.nodes[v];
  if (!nu || !nv || nu.round !== nv.round || u === v) return false;
  const rg = graph.roundRanges[nu.round];
  if (!rg || rg.count < 2) return false;
  const diff = Math.abs(nu.indexInRound - nv.indexInRound);
  if (diff === 1) return true;
  return graph.mode === "round" && diff === rg.count - 1;
}

/**
 * Derives every true 4-sided quad `[a1, b1, b2, a2]` formed by a set of StitchLinks:
 *   1. Adjacent link pairs: when Link 1 `(a1 <-> b1)` and Link 2 `(a2 <-> b2)` have
 *      `a1` adjacent to `a2` on side A AND `b1` adjacent to `b2` on side B (either orientation),
 *      they enclose a clean 4-sided quad `(a1, b1, b2, a2)`!
 *   2. Child-round bridge quads: for a `quad-bridge` link `(a <-> b)` whose endpoints each have
 *      a direct child `(cA, cB)` on a joined round where `cA` and `cB` are neighbors, emits `(a, b, cB, cA)`.
 */
export function buildLinkDerivedQuads(
  graph: TopologyGraph,
  links: readonly StitchLink[]
): Array<[number, number, number, number]> {
  const quads: Array<[number, number, number, number]> = [];
  const seen = new Set<string>();

  const addQuad = (q0: number, q1: number, q2: number, q3: number) => {
    const uniq = new Set([q0, q1, q2, q3]);
    if (uniq.size !== 4) return;
    const key = [q0, q1, q2, q3].sort((x, y) => x - y).join(",");
    if (seen.has(key)) return;
    seen.add(key);
    quads.push([q0, q1, q2, q3]);
  };

  // 1. Adjacent pairs of links forming a closed 4-sided quad between two rims
  for (let i = 0; i < links.length; i++) {
    const l1 = links[i];
    for (let j = i + 1; j < links.length; j++) {
      const l2 = links[j];
      // Same orientation: (a1 adj a2) && (b1 adj b2)
      if (areRoundNeighbors(graph, l1.nodeA, l2.nodeA) && areRoundNeighbors(graph, l1.nodeB, l2.nodeB)) {
        addQuad(l1.nodeA, l1.nodeB, l2.nodeB, l2.nodeA);
      } else if (
        // Flipped orientation: (a1 adj b2) && (b1 adj a2)
        areRoundNeighbors(graph, l1.nodeA, l2.nodeB) &&
        areRoundNeighbors(graph, l1.nodeB, l2.nodeA)
      ) {
        addQuad(l1.nodeA, l1.nodeB, l2.nodeA, l2.nodeB);
      }
    }
  }

  // 2. Vertical saddle quads bridging a link `(a <-> b)` down to its adjacent children `(cA, cB)`
  if (graph.branchJoinMap) {
    const childByParent = new Map<number, number[]>();
    for (const joinRoundStr of Object.keys(graph.branchJoinMap)) {
      const jr = parseInt(joinRoundStr, 10);
      const rg = graph.roundRanges[jr];
      if (!rg) continue;
      for (let k = 0; k < rg.count; k++) {
        const cid = rg.start + k;
        for (const pid of graph.nodes[cid].parents) {
          let list = childByParent.get(pid);
          if (!list) {
            list = [];
            childByParent.set(pid, list);
          }
          list.push(cid);
        }
      }
    }
    for (const ln of links) {
      const kidsA = childByParent.get(ln.nodeA);
      const kidsB = childByParent.get(ln.nodeB);
      if (!kidsA || !kidsB) continue;
      for (const cA of kidsA) {
        for (const cB of kidsB) {
          if (areRoundNeighbors(graph, cA, cB)) {
            addQuad(ln.nodeA, ln.nodeB, cB, cA);
          }
        }
      }
    }
  }

  return quads;
}

/**
 * Returns a clean updated TopologyGraph applying the user's confirmed StitchLink list
 * (without mutating the input graph in place).
 */
export function applyJoinLinksToGraph(
  graph: TopologyGraph,
  links: readonly StitchLink[]
): TopologyGraph {
  const sanitized: StitchLink[] = [];
  const seenPairs = new Set<string>();
  const n = graph.nodes.length;

  for (const ln of links) {
    if (
      !Number.isInteger(ln.nodeA) ||
      !Number.isInteger(ln.nodeB) ||
      ln.nodeA < 0 ||
      ln.nodeB < 0 ||
      ln.nodeA >= n ||
      ln.nodeB >= n ||
      ln.nodeA === ln.nodeB
    ) {
      continue;
    }
    const lo = Math.min(ln.nodeA, ln.nodeB);
    const hi = Math.max(ln.nodeA, ln.nodeB);
    const key = `${lo}:${hi}`;
    if (seenPairs.has(key)) continue;
    seenPairs.add(key);
    sanitized.push({
      id: ln.id,
      nodeA: ln.nodeA,
      nodeB: ln.nodeB,
      kind: ln.kind,
      ...(ln.restFactor !== undefined ? { restFactor: ln.restFactor } : {}),
      ...(ln.auto ? { auto: true } : {})
    });
  }

  const seamPairs: Array<[number, number]> = sanitized
    .filter((l) => l.kind === "seam")
    .map((l) => [l.nodeA, l.nodeB]);

  return {
    ...graph,
    customJoinLinks: sanitized,
    joinSeamPairs: seamPairs
  };
}

/**
 * Collects the priority candidate node IDs for C4D magnetic snapping (branch terminal rims & join rings),
 * so hover-snap gently favors seam boundaries while still allowing snapping to ANY stitch on the mesh.
 */
export function getPriorityLinkCandidateNodes(graph: TopologyGraph): Set<number> {
  const set = new Set<number>();
  if (graph.branchJoinMap) {
    for (const [jrStr, srcRounds] of Object.entries(graph.branchJoinMap)) {
      const jr = parseInt(jrStr, 10);
      const jRg = graph.roundRanges[jr];
      if (jRg) {
        for (let k = 0; k < jRg.count; k++) set.add(jRg.start + k);
      }
      for (const sr of srcRounds) {
        const sRg = graph.roundRanges[sr];
        if (sRg) {
          for (let k = 0; k < sRg.count; k++) set.add(sRg.start + k);
        }
      }
    }
  }
  if (set.size === 0 && graph.roundRanges.length > 0) {
    // For single-tube or open pieces, highlight the rim round & R0 as gentle visual landmarks
    const lastRg = graph.roundRanges[graph.roundRanges.length - 1];
    for (let k = 0; k < lastRg.count; k++) set.add(lastRg.start + k);
  }
  return set;
}

export function createUserStitchLink(
  nodeA: number,
  nodeB: number,
  kind: StitchLinkKind,
  seq: number
): StitchLink {
  return {
    id: `user-link-${seq}`,
    nodeA,
    nodeB,
    kind,
    restFactor: kind === "seam" ? 0.34 : 0.88,
    auto: false
  };
}
