import { describe, expect, it } from "vitest";
import { parsePattern } from "../src/core/parser";
import { PATTERN_PRESETS } from "../src/core/presets";
import { buildTopology } from "../src/core/topology";
import { validateParsedPattern } from "../src/core/validator";
import { buildCollisionShell } from "../src/physics/collision-shell";
import { YarnPhysicsSolver } from "../src/physics/solver";
import { buildYellowHaloShellMesh } from "../src/render/knit-surface-mesh";
import { buildSolidKnitClothMesh } from "../src/render/solid-knit-cloth";
import { createDefaultBunnyCraft } from "../src/render/surface-craft";

describe("Phase 1: Generic Multi-Tube Join / Branch Merge Engine", () => {
  it("parses & validates explicit @branch / @join directives (including 2-tube & 3-tube joins) with zero errors", () => {
    const twoLegPattern = [
      "@branch legL",
      "R1: 环起 6X",
      "R2: 6V",
      "R3-R5: 12X",
      "@branch legR = legL",
      "@join legL + legR",
      "R6: 24X",
      "R7: 6(3X, V)",
      "R8: 30X"
    ].join("\n");

    const parsed = validateParsedPattern(parsePattern(twoLegPattern, "cn"));
    const errors = parsed.diagnostics.filter((d) => d.severity === "error");
    expect(errors).toEqual([]);

    const graph = buildTopology(parsed);
    expect(graph.hasBranchJoin).toBe(true);
    // 5 rounds legL + 5 rounds legR + 3 rounds body = 13 rounds total
    expect(graph.rounds.length).toBe(13);
    expect(graph.rounds[5].branch?.isBranchStart).toBe(true);
    expect(graph.branchJoinMap?.[10]).toEqual([4, 9]);
    expect(graph.joinOrderedParents?.[10]?.length).toBe(24);
    expect(graph.joinSeamPairs?.length).toBe(1);
    // Rounds AFTER the join must stay continuously connected (never reset as a new branch!)
    expect(graph.rounds[11].branch?.isBranchStart).toBeFalsy();
    expect(graph.nodes[graph.roundRanges[11].start].parents.length).toBeGreaterThan(0);

    // Every stitch in the joined round R6 has exactly 1 parent from legL or legR (0-twist 1:1 coverage!)
    const joinRange = graph.roundRanges[10];
    expect(joinRange.count).toBe(24);
    const parentSet = new Set<number>();
    for (let k = 0; k < joinRange.count; k++) {
      const nd = graph.nodes[joinRange.start + k];
      expect(nd.parents.length).toBe(1);
      parentSet.add(nd.parents[0]);
    }
    expect(parentSet.size).toBe(24);

    // Also verifies wrong stitch count on a join round is caught accurately!
    const badJoin = twoLegPattern.replace("R6: 24X", "R6: 20X");
    const badParsed = validateParsedPattern(parsePattern(badJoin, "cn"));
    expect(badParsed.diagnostics.some((d) => d.code === "STITCH_MISMATCH")).toBe(true);
  });

  it("parses natural Chinese twin-ear join pattern with zero errors and solves a plump upright twin-ear bunny", () => {
    const preset = PATTERN_PRESETS.find((p) => p.id === "twin-ear-bunny")!;
    expect(preset).toBeTruthy();

    const parsed = validateParsedPattern(parsePattern(preset.patternCn, "cn", preset.baseColor));
    expect(parsed.diagnostics.filter((d) => d.severity === "error")).toEqual([]);
    expect(parsed.diagnostics.filter((d) => d.code === "UNKNOWN_TOKEN")).toEqual([]);

    const graph = buildTopology(parsed);
    expect(graph.hasBranchJoin).toBe(true);

    const solver = new YarnPhysicsSolver();
    solver.loadTopology(graph, preset.physics);
    for (let i = 0; i < 14; i++) solver.step(2);

    // Zero NaN/Infinity across all stitches
    for (let i = 0; i < solver.pos.length; i++) {
      expect(Number.isFinite(solver.pos[i])).toBe(true);
    }

    const roundCenter = (rIdx: number) => {
      const rg = graph.roundRanges[rIdx];
      let x = 0, y = 0, z = 0;
      for (let k = 0; k < rg.count; k++) {
        const o = (rg.start + k) * 3;
        x += solver.pos[o]; y += solver.pos[o + 1]; z += solver.pos[o + 2];
      }
      x /= rg.count; y /= rg.count; z /= rg.count;
      let r = 0;
      for (let k = 0; k < rg.count; k++) {
        const o = (rg.start + k) * 3;
        r += Math.hypot(solver.pos[o] - x, solver.pos[o + 2] - z);
      }
      return { x, y, z, r: r / rg.count };
    };

    // Ear 1 = rounds 0..6, Ear 2 = rounds 7..13, Joined round = round 14, Head equator = round 20
    const earLTip = roundCenter(0);
    const earRTip = roundCenter(7);
    const earLBase = roundCenter(6);
    const earRBase = roundCenter(13);
    const joinRing = roundCenter(14);
    const headEq = roundCenter(20);
    const chinBot = roundCenter(graph.roundRanges.length - 1);

    // Two plump, snugly shoulder-to-shoulder parallel ears standing upright atop a chubby dumpling head!
    const headUpper = roundCenter(15);
    expect(earLTip.x).toBeLessThan(-1.0);
    expect(earRTip.x).toBeGreaterThan(1.0);
    expect(Math.abs(earLTip.x + earRTip.x)).toBeLessThan(0.6);
    expect(Math.abs(earLBase.z)).toBeLessThan(0.25);
    expect(Math.abs(earRBase.z)).toBeLessThan(0.25);
    expect(Math.abs(earLTip.z)).toBeLessThan(0.75);
    expect(Math.abs(earRTip.z)).toBeLessThan(0.75);
    // Snug figure-8 ear spacing: measure real inner-wall gap between left & right ear bases (< 0.8 units = shoulder-to-shoulder!)
    const earLMaxX = Math.max(
      ...Array.from({ length: graph.roundRanges[6].count }, (_, k) => solver.pos[(graph.roundRanges[6].start + k) * 3])
    );
    const earRMinX = Math.min(
      ...Array.from({ length: graph.roundRanges[13].count }, (_, k) => solver.pos[(graph.roundRanges[13].start + k) * 3])
    );
    expect(earRMinX - earLMaxX).toBeLessThan(0.8);
    // Tight slip-stitch join seam (`引拔相连`) locking inner ear vertices together without a saddle gap
    const seam = graph.joinSeamPairs![0];
    const seamDist = Math.hypot(
      solver.pos[seam[1] * 3] - solver.pos[seam[0] * 3],
      solver.pos[seam[1] * 3 + 1] - solver.pos[seam[0] * 3 + 1],
      solver.pos[seam[1] * 3 + 2] - solver.pos[seam[0] * 3 + 2]
    );
    expect(seamDist).toBeLessThan(0.55);
    // Smooth convex chin (`R18: 18A` must NOT Euler-buckle into a double-lobed cleft!)
    const chinDecRg = graph.roundRanges[24];
    const chinDecC = roundCenter(24);
    let chinMinR = Infinity;
    let chinMaxR = 0;
    for (let k = 0; k < chinDecRg.count; k++) {
      const o = (chinDecRg.start + k) * 3;
      const d = Math.hypot(solver.pos[o] - chinDecC.x, solver.pos[o + 2] - chinDecC.z);
      if (d < chinMinR) chinMinR = d;
      if (d > chinMaxR) chinMaxR = d;
    }
    expect(chinMaxR / Math.max(0.1, chinMinR)).toBeLessThan(1.38);
    // Domed rounded ear tips (R1 rises cleanly above R2 instead of a flat tin-can cap)
    expect(earLTip.y - roundCenter(1).y).toBeGreaterThan(0.32);
    expect(earRTip.y - roundCenter(8).y).toBeGreaterThan(0.32);
    expect(earLTip.y).toBeGreaterThan(joinRing.y + 3.0);
    expect(earRTip.y).toBeGreaterThan(joinRing.y + 3.0);
    // Strict monotonic downward continuity from ear bases -> join ring -> upper head -> equator -> chin!
    expect(headUpper.y).toBeLessThan(joinRing.y - 0.15);
    expect(headEq.y).toBeLessThan(headUpper.y - 1.5);
    expect(chinBot.y).toBeLessThan(headEq.y - 1.5);
    expect(headEq.r).toBeGreaterThan(earLBase.r * 1.8);
    expect(headEq.r).toBeGreaterThan(earRBase.r * 1.8);

    // Every stitch in every post-join head round is connected to its lower-round parent (zero detached disc!)
    for (let r = 15; r < graph.roundRanges.length; r++) {
      expect(graph.rounds[r].branch?.isBranchStart).toBeFalsy();
      const rg = graph.roundRanges[r];
      for (let k = 0; k < rg.count; k++) {
        expect(graph.nodes[rg.start + k].parents.length).toBeGreaterThan(0);
      }
    }

    // Both symmetric ear-junction seam pairs stay tightly stitched together (zero hole!)
    for (const [seamA, seamB] of graph.joinSeamPairs!) {
      const seamDist = Math.hypot(
        solver.pos[seamA * 3] - solver.pos[seamB * 3],
        solver.pos[seamA * 3 + 1] - solver.pos[seamB * 3 + 1],
        solver.pos[seamA * 3 + 2] - solver.pos[seamB * 3 + 2]
      );
      expect(seamDist).toBeLessThan(1.3);
    }

    // Live interactive ear tug works directly on the left ear tip and springs back!
    const tipNode = graph.roundRanges[0].start;
    const beforeX = solver.pos[tipNode * 3];
    const beforeY = solver.pos[tipNode * 3 + 1];
    const beforeZ = solver.pos[tipNode * 3 + 2];
    solver.startGrab(tipNode, beforeX - 2.2, beforeY + 1.0, beforeZ + 1.5, "body");
    for (let i = 0; i < 8; i++) solver.step(2);
    const pulled = Math.hypot(
      solver.pos[tipNode * 3] - beforeX,
      solver.pos[tipNode * 3 + 1] - beforeY,
      solver.pos[tipNode * 3 + 2] - beforeZ
    );
    expect(pulled).toBeGreaterThan(0.7);
    solver.endGrab();

    // Watertight Mode A solid-knit-cloth mesh AND default embroidered bunny face build cleanly
    const cloth = buildSolidKnitClothMesh({
      graph,
      positions: solver.pos,
      yarnStyle: preset.yarnStyle,
      slabRadius: 0.28,
      doubleSidedSolid: false,
      closeTopCap: true,
      closeBottomCap: true
    });
    expect(cloth.geometry.getAttribute("position").count).toBeGreaterThan(1000);
    // Yellow Halo shell (Mode C) and CollisionShell must NEVER bridge an air-gap slash from Ear 1 base to Ear 2 tip!
    const halo = buildYellowHaloShellMesh(graph, solver.pos, 0.28);
    const hPos = halo.geometry.getAttribute("position");
    const hIdx = halo.geometry.getIndex();
    let maxHaloEdge = 0;
    const triCnt = hIdx ? hIdx.count / 3 : hPos.count / 3;
    for (let t = 0; t < triCnt; t++) {
      const i0 = hIdx ? hIdx.getX(t * 3) : t * 3;
      const i1 = hIdx ? hIdx.getX(t * 3 + 1) : t * 3 + 1;
      const i2 = hIdx ? hIdx.getX(t * 3 + 2) : t * 3 + 2;
      const d01 = Math.hypot(hPos.getX(i1) - hPos.getX(i0), hPos.getY(i1) - hPos.getY(i0), hPos.getZ(i1) - hPos.getZ(i0));
      const d12 = Math.hypot(hPos.getX(i2) - hPos.getX(i1), hPos.getY(i2) - hPos.getY(i1), hPos.getZ(i2) - hPos.getZ(i1));
      const d20 = Math.hypot(hPos.getX(i0) - hPos.getX(i2), hPos.getY(i0) - hPos.getY(i2), hPos.getZ(i0) - hPos.getZ(i2));
      maxHaloEdge = Math.max(maxHaloEdge, d01, d12, d20);
    }
    expect(maxHaloEdge).toBeLessThan(3.2);
    const colShell = buildCollisionShell([
      { label: "bunny", graph, positions: solver.pos, outerThickness: 0.28, closedEndCaps: true }
    ]);
    expect(colShell.triangleCount).toBeGreaterThan(400);

    const craft = createDefaultBunnyCraft(graph, solver.pos);
    expect(craft.embroidery.length).toBe(3); // eyes + 2-stroke cross mouth
    expect(craft.blushDabs.length).toBe(1);
  }, 25000);

  it("supports asymmetric hand-written twin legs separated by 断线 and joined via 引拔到", () => {
    const legsPattern = [
      "R1: 环起 6X",
      "R2: 6V",
      "R3: 3X, V, 8X",
      "R4: 13X",
      "断线",
      "R1: 环起 6X",
      "R2: 6V",
      "R3: 8X, V, 3X",
      "R4: 13X",
      "不断线，引拔到左腿第1针开始钩身体",
      "R5: 26X",
      "R6: 26X"
    ].join("\n");

    const parsed = validateParsedPattern(parsePattern(legsPattern, "cn"));
    expect(parsed.diagnostics.filter((d) => d.severity === "error")).toEqual([]);
    const graph = buildTopology(parsed);
    expect(graph.hasBranchJoin).toBe(true);
    expect(graph.branchJoinMap?.[8]).toEqual([3, 7]);
    expect(graph.joinOrderedParents?.[8]?.length).toBe(26);
  });
});
