import { describe, expect, it } from "vitest";
import { parsePattern } from "../src/core/parser";
import { PATTERN_PRESETS } from "../src/core/presets";
import { buildTopology } from "../src/core/topology";
import { validateParsedPattern } from "../src/core/validator";
import { buildCollisionShell } from "../src/physics/collision-shell";
import { LiveScarfTugSim, LiveTwigArmTugSim } from "../src/physics/live-accessory-tug";
import { solveNeckScarfPhysics, solveTwigArmPhysics } from "../src/physics/scarf-arms-physics";
import { YarnPhysicsSolver } from "../src/physics/solver";
import { compileAccessoryPart, extractSnowmanLandmarks } from "../src/render/snowman-assembly";

describe("Full Multi-Part Live Tug Physics (Body + Hood + Scarf + Twig Arms)", () => {
  it("pulls live aviator hood stitches outward during grab and springs snugly back onto head on release", () => {
    const preset = PATTERN_PRESETS.find((p) => p.id === "snowman-body")!;
    const bodyGraph = buildTopology(validateParsedPattern(parsePattern(preset.patternCn, "cn", preset.baseColor)));
    const hoodPart = preset.parts!.find((p) => p.mount === "snowman-hood")!;
    const hoodCompiled = compileAccessoryPart(hoodPart, preset.yarnStyle);

    const solver = new YarnPhysicsSolver();
    solver.loadTopology(bodyGraph, preset.physics);
    solver.setHoodOverlay(hoodCompiled.graph);
    for (let i = 0; i < 12; i++) solver.step(2);

    // Pick a front brim stitch on R12
    const r12 = hoodCompiled.graph.roundRanges[hoodCompiled.graph.roundRanges.length - 1];
    const targetNode = r12.start + Math.floor(r12.count / 2);
    const beforeX = solver.hoodCloth.pos[targetNode * 3];
    const beforeY = solver.hoodCloth.pos[targetNode * 3 + 1];
    const beforeZ = solver.hoodCloth.pos[targetNode * 3 + 2];

    // Grab & pull hood brim forward + upward by +2.0 units
    solver.startGrab(targetNode, beforeX, beforeY + 1.4, beforeZ + 1.8, "hood");
    for (let i = 0; i < 8; i++) solver.step(2);

    const pulledDist = Math.hypot(
      solver.hoodCloth.pos[targetNode * 3] - beforeX,
      solver.hoodCloth.pos[targetNode * 3 + 1] - beforeY,
      solver.hoodCloth.pos[targetNode * 3 + 2] - beforeZ
    );
    expect(pulledDist).toBeGreaterThan(0.8);

    // Release and verify hood springs smoothly back toward resting head drape with zero NaN
    solver.endGrab();
    for (let i = 0; i < 20; i++) solver.step(2);
    const afterDist = Math.hypot(
      solver.hoodCloth.pos[targetNode * 3] - beforeX,
      solver.hoodCloth.pos[targetNode * 3 + 1] - beforeY,
      solver.hoodCloth.pos[targetNode * 3 + 2] - beforeZ
    );
    expect(afterDist).toBeLessThan(pulledDist * 0.55);
    for (let i = 0; i < solver.hoodCloth.pos.length; i++) {
      expect(Number.isFinite(solver.hoodCloth.pos[i])).toBe(true);
    }
  }, 20000);

  it("pulls scarf tail outward in LiveScarfTugSim without belly clipping and drapes back down on release", () => {
    const preset = PATTERN_PRESETS.find((p) => p.id === "snowman-body")!;
    const bodyGraph = buildTopology(validateParsedPattern(parsePattern(preset.patternCn, "cn", preset.baseColor)));
    const solver = new YarnPhysicsSolver();
    solver.loadTopology(bodyGraph, preset.physics);
    for (let i = 0; i < 10; i++) solver.step(2);

    const lm = extractSnowmanLandmarks(bodyGraph, solver.pos)!;
    const shell = buildCollisionShell([
      { label: "body", graph: bodyGraph, positions: solver.pos, outerThickness: 0.28, closedEndCaps: true }
    ]);
    const initialScarf = solveNeckScarfPhysics(lm, undefined, undefined, shell, 1.0);
    const sim = new LiveScarfTugSim(initialScarf, 1.0, 0.14, shell);

    // Grab tip of tailA
    const tipIdx = sim.collarCount + sim.tailACount - 1;
    const startPos = sim.getNodePositions()[tipIdx].clone();
    sim.startGrab(tipIdx, startPos.x + 2.2, startPos.y + 2.4, startPos.z + 1.5);
    for (let i = 0; i < 12; i++) sim.step(3);

    const lifted = sim.getNodePositions()[tipIdx].clone();
    expect(lifted.distanceTo(startPos)).toBeGreaterThan(1.2);
    expect(lifted.y).toBeGreaterThan(startPos.y + 0.8);

    // Release -> swings & drapes back down under gravity without penetrating shell
    sim.endGrab();
    for (let i = 0; i < 35; i++) sim.step(3);
    const settled = sim.getNodePositions()[tipIdx].clone();
    expect(settled.y).toBeLessThan(lifted.y - 0.6);
    for (const p of sim.getNodePositions()) {
      expect(Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.z)).toBe(true);
      const hit = shell.queryNearest(p)!;
      expect(hit.signedDist).toBeGreaterThanOrEqual(0.08);
    }
  }, 20000);

  it("bends forked twig arm elastically in LiveTwigArmTugSim and springs back cleanly on release", () => {
    const preset = PATTERN_PRESETS.find((p) => p.id === "snowman-body")!;
    const bodyGraph = buildTopology(validateParsedPattern(parsePattern(preset.patternCn, "cn", preset.baseColor)));
    const solver = new YarnPhysicsSolver();
    solver.loadTopology(bodyGraph, preset.physics);
    for (let i = 0; i < 10; i++) solver.step(2);

    const lm = extractSnowmanLandmarks(bodyGraph, solver.pos)!;
    const shell = buildCollisionShell([
      { label: "body", graph: bodyGraph, positions: solver.pos, outerThickness: 0.28, closedEndCaps: true }
    ]);
    const initialArm = solveTwigArmPhysics(1, lm, { offsetX: 0, offsetY: 0, offsetZ: 0, pitchDeg: 0, scale: 1 }, 0.62, shell, shell, 1.0);
    const sim = new LiveTwigArmTugSim(initialArm, 0.14, shell);

    const tipIdx = 5; // stem tip
    const rootBefore = sim.getNodePositions()[0].clone();
    const tipBefore = sim.getNodePositions()[tipIdx].clone();

    sim.startGrab(tipIdx, tipBefore.x + 0.4, tipBefore.y + 1.8, tipBefore.z + 0.6);
    for (let i = 0; i < 12; i++) sim.step(3);
    const tipPulled = sim.getNodePositions()[tipIdx].clone();
    expect(tipPulled.y).toBeGreaterThan(tipBefore.y + 0.6);
    // Shoulder root stays firmly anchored on the body!
    expect(sim.getNodePositions()[0].distanceTo(rootBefore)).toBeCloseTo(0, 5);

    sim.endGrab();
    for (let i = 0; i < 25; i++) sim.step(3);
    const tipBack = sim.getNodePositions()[tipIdx].clone();
    expect(tipBack.distanceTo(tipBefore)).toBeLessThan(tipPulled.distanceTo(tipBefore) * 0.45);
  }, 20000);
});
