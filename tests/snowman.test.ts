import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { parsePattern } from "../src/core/parser";
import { PATTERN_PRESETS } from "../src/core/presets";
import { buildTopology } from "../src/core/topology";
import { validateParsedPattern } from "../src/core/validator";
import { YarnPhysicsSolver } from "../src/physics/solver";
import { computeSoftLayerContact } from "../src/physics/cloth-world";
import { computeLayerThicknessProfile } from "../src/render/knit-surface-mesh";
import {
  buildSnowmanAssemblySceneGroup,
  compileAccessoryPart,
  extractSnowmanLandmarks,
  measureMaxInstancedNormalExtent
} from "../src/render/snowman-assembly";
import { createStitchGeometryLibrary } from "../src/render/stitch-geometry";

describe("Real Xiaohongshu YU Amigurumi Pattern: Chubby Snowman (胖嘟嘟小雪人)", () => {
  it("parses exact Xiaohongshu shorthand (R7-R9, R16-20, 6(x, v, x), 外半针) cleanly into 26 rounds / 714 stitches", () => {
    const preset = PATTERN_PRESETS.find((p) => p.id === "snowman-body")!;
    const parsed = validateParsedPattern(parsePattern(preset.patternCn, "cn", preset.baseColor));
    const errors = parsed.diagnostics.filter((d) => d.severity === "error");

    expect(errors).toEqual([]);
    expect(parsed.rounds).toHaveLength(26);
    expect(parsed.totalStitches).toBe(714);
    // Verify R7-R9 expanded to 3 rounds of 30, R11 neck = 18, R12 FLO = 24, R16-20 = 5 rounds of 42, R26 = 6
    expect(parsed.rounds[6].outCount).toBe(30);
    expect(parsed.rounds[8].outCount).toBe(30);
    expect(parsed.rounds[10].outCount).toBe(18);
    expect(parsed.rounds[11].outCount).toBe(24);
    expect(parsed.rounds[11].defaultLoopMod).toBe("flo");
    expect(parsed.rounds[15].outCount).toBe(42);
    expect(parsed.rounds[19].outCount).toBe(42);
    expect(parsed.rounds[25].outCount).toBe(6);
  });

  it("solves an upright two-chamber figure-8 snowman silhouette (Belly > Head > Pinched Neck, Head above Belly)", () => {
    const preset = PATTERN_PRESETS.find((p) => p.id === "snowman-body")!;
    const parsed = validateParsedPattern(parsePattern(preset.patternCn, "cn", preset.baseColor));
    const graph = buildTopology(parsed);
    const solver = new YarnPhysicsSolver();
    solver.loadTopology(graph, preset.physics);
    for (let i = 0; i < 16; i++) solver.step(2);

    const roundMetrics = (rIdx: number) => {
      const { start, count } = graph.roundRanges[rIdx];
      let cx = 0, cy = 0, cz = 0;
      for (let k = 0; k < count; k++) {
        const o = (start + k) * 3;
        cx += solver.pos[o]; cy += solver.pos[o + 1]; cz += solver.pos[o + 2];
      }
      cx /= count; cy /= count; cz /= count;
      let sumR = 0;
      for (let k = 0; k < count; k++) {
        const o = (start + k) * 3;
        sumR += Math.hypot(solver.pos[o] - cx, solver.pos[o + 2] - cz);
      }
      return { y: cy, radius: sumR / count };
    };

    const head = roundMetrics(7);   // R8 (30x)
    const neck = roundMetrics(10);  // R11 (18x pinched waist)
    const belly = roundMetrics(17); // R18 (42x chubby belly)
    const topCrown = roundMetrics(0); // R1 (6x magic ring)
    const bottomClose = roundMetrics(25); // R26 (6a ultimate finish close)

    // Stands upright: Head above Neck above Belly!
    expect(head.y).toBeGreaterThan(neck.y + 1.5);
    expect(neck.y).toBeGreaterThan(belly.y + 2.0);

    // Classic chubby snowman figure-8 silhouette: Belly > Head > Pinched Neck!
    expect(head.radius).toBeGreaterThan(neck.radius * 1.25);
    expect(belly.radius).toBeGreaterThan(head.radius * 1.22);

    // Balanced two-balloon proportions (Belly/Head ~ 42/30 = 1.40, no gourd distortion!)
    const bellyToHead = belly.radius / head.radius;
    expect(bellyToHead).toBeGreaterThan(1.25);
    expect(bellyToHead).toBeLessThan(1.52);

    // Ultimate Finish tight bottom close: R26 (6a) cinches tightly shut instead of leaving a gaping ~0.94 hole!
    expect(bottomClose.radius).toBeLessThan(0.45);

    // Young-Laplace balloon pressure + XPBD yarn tension + Poisson coupling keeps silhouette naturally rounded!
    const totalHeight = topCrown.y - bottomClose.y;
    const maxDiameter = belly.radius * 2;
    const aspectRatio = totalHeight / maxDiameter;
    expect(aspectRatio).toBeGreaterThan(1.10);
    expect(aspectRatio).toBeLessThan(1.36);

    // Pythagorean V/A row-height alignment: R2 (6v), R11 (6(x,a,x)), and R12 (FLO 6(x,v,x)) stay level with zero V-notch sag!
    for (const rIdx of [1, 10, 11]) {
      const { start, count } = graph.roundRanges[rIdx];
      let cy = 0;
      for (let k = 0; k < count; k++) cy += solver.pos[(start + k) * 3 + 1];
      cy /= count;
      let maxDip = 0;
      for (let k = 0; k < count; k++) {
        maxDip = Math.max(maxDip, Math.abs(solver.pos[(start + k) * 3 + 1] - cy));
      }
      expect(maxDip).toBeLessThan(0.16);
    }

    expect(solver.lastTelemetry.shape.verdict).toBe("closed3d");
    // Verify zero self-spinning around Y axis and automatic equilibrium convergence!
    const trackId = graph.roundRanges[17].start;
    const angleBefore = Math.atan2(-solver.pos[trackId * 3 + 2], solver.pos[trackId * 3]);
    for (let i = 0; i < 20; i++) solver.step(2);
    const angleAfter = Math.atan2(-solver.pos[trackId * 3 + 2], solver.pos[trackId * 3]);
    expect(Math.abs(angleAfter - angleBefore)).toBeLessThan(0.02); // < 1.15 deg across 40 substeps
    expect(solver.lastTelemetry.converged).toBe(true);
  }, 15000);

  it("obeys real XPBD yarn tension & Poisson coupling: higher elasticity stretches belly wider and shortens height under identical pressure", () => {
    const preset = PATTERN_PRESETS.find((p) => p.id === "snowman-body")!;
    const parsed = validateParsedPattern(parsePattern(preset.patternCn, "cn", preset.baseColor));
    const graph = buildTopology(parsed);

    const measure = (yarnElasticity: number) => {
      const s = new YarnPhysicsSolver();
      s.loadTopology(graph, { ...preset.physics, yarnElasticity });
      for (let i = 0; i < 20; i++) s.step(2);
      const bellyRg = graph.roundRanges[17];
      let cx = 0, cz = 0;
      for (let k = 0; k < bellyRg.count; k++) {
        const o = (bellyRg.start + k) * 3;
        cx += s.pos[o]; cz += s.pos[o + 2];
      }
      cx /= bellyRg.count; cz /= bellyRg.count;
      let bellyR = 0;
      for (let k = 0; k < bellyRg.count; k++) {
        const o = (bellyRg.start + k) * 3;
        bellyR += Math.hypot(s.pos[o] - cx, s.pos[o + 2] - cz);
      }
      bellyR /= bellyRg.count;
      const topY = s.pos[1];
      const botY = s.pos[graph.roundRanges[25].start * 3 + 1];
      return { bellyR, height: topY - botY };
    };

    const stiff = measure(0.10);
    const soft = measure(0.95);

    // Under identical stuffing pressure, softer yarn stretches wider horizontally AND contracts shorter via Poisson coupling!
    expect(soft.bellyR).toBeGreaterThan(stiff.bellyR + 0.25);
    expect(soft.height).toBeLessThan(stiff.height - 0.15);
  }, 20000);

  it("parses, validates with zero errors, and compiles all 5 real snowman accessory parts + live landmarks", () => {
    const preset = PATTERN_PRESETS.find((p) => p.id === "snowman-body")!;
    expect(preset.parts).toBeDefined();
    expect(preset.parts!.length).toBe(5);

    for (const part of preset.parts!) {
      const parsed = validateParsedPattern(parsePattern(part.patternCn, "cn", part.baseColor));
      const errors = parsed.diagnostics.filter((d) => d.severity === "error");
      expect(errors, `Part ${part.id} had errors: ${JSON.stringify(errors)}`).toEqual([]);
      expect(parsed.totalStitches).toBeGreaterThan(0);

      const compiled = compileAccessoryPart(part, "yu");
      expect(compiled.graph.nodes.length).toBe(parsed.totalStitches);
      expect(compiled.solvedPos.length).toBe(parsed.totalStitches * 3);
    }

    // Verify hood specifically parsed all 12 rounds including R6 partial turn (`翻转片钩`) -> 254 stitches
    const hood = preset.parts!.find((p) => p.id === "hood")!;
    const hoodParsed = validateParsedPattern(parsePattern(hood.patternCn, "cn", hood.baseColor));
    expect(hoodParsed.rounds).toHaveLength(12);
    expect(hoodParsed.rounds[5].isTurnedPartial).toBe(true);
    expect(hoodParsed.rounds[5].outCount).toBe(24);
    expect(hoodParsed.totalStitches).toBe(254);

    // Verify live landmark extraction on solved body
    const bodyParsed = validateParsedPattern(parsePattern(preset.patternCn, "cn", preset.baseColor));
    const bodyGraph = buildTopology(bodyParsed);
    const bodySolver = new YarnPhysicsSolver();
    bodySolver.loadTopology(bodyGraph, preset.physics);
    bodySolver.step(8);
    const lm = extractSnowmanLandmarks(bodyGraph, bodySolver.pos);
    expect(lm).not.toBeNull();
    expect(lm!.headCenter.y).toBeGreaterThan(lm!.neckY + 1.5);
    expect(lm!.neckY).toBeGreaterThan(lm!.bellyCenter.y + 2.0);
    expect(lm!.bellyRadius).toBeGreaterThan(lm!.headRadius);
    expect(lm!.headRadius).toBeGreaterThan(lm!.neckRadius);
  }, 15000);

  it("couples the non-closed open-front hood with the stuffed head via d_min clearance and two-way squeeze/stretch", () => {
    const preset = PATTERN_PRESETS.find((p) => p.id === "snowman-body")!;
    const hoodPart = preset.parts!.find((p) => p.id === "hood")!;
    const bodyGraph = buildTopology(validateParsedPattern(parsePattern(preset.patternCn, "cn", preset.baseColor)));
    const hoodGraph = buildTopology(validateParsedPattern(parsePattern(hoodPart.patternCn, "cn", hoodPart.baseColor)));

    // 1. Bare snowman (no hood)
    const bareSolver = new YarnPhysicsSolver();
    bareSolver.loadTopology(bodyGraph, preset.physics);
    for (let i = 0; i < 16; i++) bareSolver.step(2);

    // 2. Coupled snowman WITH open-front hood on
    const coupledSolver = new YarnPhysicsSolver();
    coupledSolver.loadTopology(bodyGraph, preset.physics);
    coupledSolver.setHoodOverlay(hoodGraph);
    for (let i = 0; i < 16; i++) coupledSolver.step(2);

    const m = coupledSolver.hoodCloth.lastMetrics;
    const dMin = coupledSolver.getHoodClearance();
    const profile = computeLayerThicknessProfile(preset.physics.yarnPlumpness);
    const expectedMinSep = computeSoftLayerContact(profile.body, profile.hood, 0.26).minCenterDistance;
    expect(dMin).toBeGreaterThanOrEqual(expectedMinSep - 1e-6);
    expect(m.active).toBe(true);
    // v2 soft-wool-nesting: hood hugs the stuffed head tightly without bloated floating air gap!
    expect(m.meanClearance).toBeGreaterThanOrEqual(expectedMinSep * 0.94);
    expect(m.meanClearance).toBeLessThan(dMin + 0.22);
    // Hood first partial turn starts at R6 (index 5) -> open front, NOT closed!
    expect(coupledSolver.hoodCloth.firstPartialRound).toBe(5);
    // Two-way coupling: head experiences gentle inward squeeze impulse while hood stretches over head!
    expect(m.headSqueezeImpulse).toBeGreaterThan(0);

    // Compare head radius covered by hood (R8 back half, z < 0) vs bare head
    const backHeadRadius = (s: YarnPhysicsSolver) => {
      const rg = bodyGraph.roundRanges[7]; // R8
      let cx = 0, cz = 0;
      for (let k = 0; k < rg.count; k++) { cx += s.pos[(rg.start + k) * 3]; cz += s.pos[(rg.start + k) * 3 + 2]; }
      cx /= rg.count; cz /= rg.count;
      let sum = 0, cnt = 0;
      for (let k = 0; k < rg.count; k++) {
        const o = (rg.start + k) * 3;
        if (s.pos[o + 2] < cz) {
          sum += Math.hypot(s.pos[o] - cx, s.pos[o + 2] - cz);
          cnt++;
        }
      }
      return sum / Math.max(1, cnt);
    };
    expect(backHeadRadius(coupledSolver)).toBeLessThan(backHeadRadius(bareSolver));

    // Verify default open hood wraps cleanly past the head equator to frame forehead & cheeks (NOT snapped behind the head
    // AND NOT covering the central eyes/nose face window!): 0.25 * R < mean(R12.z - headCenter.z) < 0.72 * R!
    const lm = extractSnowmanLandmarks(bodyGraph, coupledSolver.pos)!;
    const meanR12Z = (s: YarnPhysicsSolver) => {
      const r12 = hoodGraph.roundRanges[hoodGraph.roundRanges.length - 1];
      let sumZ = 0;
      for (let k = 0; k < r12.count; k++) sumZ += s.hoodCloth.pos[(r12.start + k) * 3 + 2];
      return sumZ / r12.count;
    };
    const defaultR12Z = meanR12Z(coupledSolver);
    expect(defaultR12Z - lm.headCenter.z).toBeGreaterThan(lm.headRadius * 0.25);
    expect(defaultR12Z - lm.headCenter.z).toBeLessThan(lm.headRadius * 0.72);

    // Verify user PartTransform (`openDeg: +18`, `pitchDeg: -10`) pulls the live coupled hood rim measurably further back!
    const openedSolver = new YarnPhysicsSolver();
    openedSolver.loadTopology(bodyGraph, preset.physics);
    openedSolver.setHoodOverlay(hoodGraph, {
      offsetX: 0,
      offsetY: 0,
      offsetZ: 0,
      pitchDeg: -10,
      scale: 1,
      openDeg: 18
    });
    for (let i = 0; i < 16; i++) openedSolver.step(2);
    expect(meanR12Z(openedSolver)).toBeLessThan(defaultR12Z - 0.35);

    // Verify back-of-head closed crown rings R1..R5 (indices 0..4) stay concentric, round, untwisted & non-self-overlapping:
    // - |windingTurns| === 1, angularInversions === 0, maxR / minR < 1.40
    // - strictly increasing concentric ring radii (`meanR(R1) < meanR(R2) < meanR(R3) < meanR(R4) < meanR(R5)`)
    // - clean minimum pairwise spacing between crown stitches (`minPairDist > 0.42`)
    const hPos = coupledSolver.hoodCloth.pos;
    const r0 = hoodGraph.roundRanges[0];
    let poleX = 0, poleY = 0, poleZ = 0;
    for (let k = 0; k < r0.count; k++) {
      const o = (r0.start + k) * 3;
      poleX += hPos[o]; poleY += hPos[o + 1]; poleZ += hPos[o + 2];
    }
    poleX /= r0.count; poleY /= r0.count; poleZ /= r0.count;
    // Orthonormal tangent basis (uAxis, vAxis) perpendicular to crown axis
    let axX = poleX - lm.headCenter.x;
    let axY = poleY - lm.headCenter.y;
    let axZ = poleZ - lm.headCenter.z;
    const axLen = Math.hypot(axX, axY, axZ) || 1;
    axX /= axLen; axY /= axLen; axZ /= axLen;

    // vAxis = normalize(ax x (1, 0, 0)), uAxis = normalize(vAxis x ax)
    let vx = 0, vy = axZ, vz = -axY;
    const vLen = Math.hypot(vx, vy, vz) || 1;
    vx /= vLen; vy /= vLen; vz /= vLen;
    const ux = vy * axZ - vz * axY;
    const uy = vz * axX - vx * axZ;
    const uz = vx * axY - vy * axX;

    const ringMeanR: number[] = [];
    const crownIds: number[] = [];
    for (let r = 0; r < 5; r++) {
      const rg = hoodGraph.roundRanges[r];
      const angs: number[] = [];
      const rs: number[] = [];
      let sumR = 0;
      for (let k = 0; k < rg.count; k++) {
        const id = rg.start + k;
        if (r < 4) crownIds.push(id);
        const o = id * 3;
        const dx = hPos[o] - poleX;
        const dy = hPos[o + 1] - poleY;
        const dz = hPos[o + 2] - poleZ;
        const localU = dx * ux + dy * uy + dz * uz;
        const localV = dx * vx + dy * vy + dz * vz;
        const rad = Math.hypot(localU, localV);
        angs.push(Math.atan2(localV, localU));
        rs.push(rad);
        sumR += rad;
      }
      ringMeanR.push(sumR / rg.count);

      let sumDa = 0;
      for (let k = 0; k < rg.count; k++) {
        let da = angs[(k + 1) % rg.count] - angs[k];
        while (da > Math.PI) da -= Math.PI * 2;
        while (da < -Math.PI) da += Math.PI * 2;
        sumDa += da;
      }
      const windingTurns = Math.round(sumDa / (Math.PI * 2));
      const sign = sumDa >= 0 ? 1 : -1;
      let angularInversions = 0;
      for (let k = 0; k < rg.count; k++) {
        let da = angs[(k + 1) % rg.count] - angs[k];
        while (da > Math.PI) da -= Math.PI * 2;
        while (da < -Math.PI) da += Math.PI * 2;
        if (da * sign <= 0) angularInversions++;
      }

      const minR = Math.min(...rs);
      const maxR = Math.max(...rs);
      expect(Math.abs(windingTurns), `R${r + 1} windingTurns`).toBe(1);
      expect(angularInversions, `R${r + 1} angularInversions`).toBe(0);
      expect(maxR / Math.max(1e-5, minR), `R${r + 1} roundness ratio`).toBeLessThan(1.40);
    }

    expect(ringMeanR[0]).toBeLessThan(ringMeanR[1]);
    expect(ringMeanR[1]).toBeLessThan(ringMeanR[2]);
    expect(ringMeanR[2]).toBeLessThan(ringMeanR[3]);
    expect(ringMeanR[3]).toBeLessThan(ringMeanR[4]);

    let minPairDist = Infinity;
    for (let i = 0; i < crownIds.length; i++) {
      const oa = crownIds[i] * 3;
      for (let j = i + 1; j < crownIds.length; j++) {
        const ob = crownIds[j] * 3;
        const d = Math.hypot(hPos[ob] - hPos[oa], hPos[ob + 1] - hPos[oa + 1], hPos[ob + 2] - hPos[oa + 2]);
        if (d < minPairDist) minPairDist = d;
      }
    }
    expect(minPairDist).toBeGreaterThan(0.42);

    // Verify Mode B ("yarn") hood stitches stay strictly inside their Yellow Halo (`maxNormalExtent <= profile.hood + 1e-4`)!
    const geomLib = createStitchGeometryLibrary();
    const yarnMat = new THREE.MeshPhysicalMaterial({ color: "#ffffff" });
    const woodMat = new THREE.MeshStandardMaterial({ color: "#d4b48c" });
    try {
      const compiledHood = compileAccessoryPart(hoodPart, "yu");
      const hoodScene = buildSnowmanAssemblySceneGroup(
        [compiledHood],
        new Set(["hood"]),
        false,
        lm,
        geomLib,
        yarnMat,
        woodMat,
        "yu",
        coupledSolver.hoodCloth.pos,
        undefined,
        -1,
        {},
        false,
        -1,
        coupledSolver.pos,
        bodyGraph,
        { renderMode: "yarn", yarnPlumpness: preset.physics.yarnPlumpness }
      );
      const hoodMesh = hoodScene.children
        .find((c) => c.userData?.partId === "hood")!
        .children.find((c) => c instanceof THREE.InstancedMesh) as THREE.InstancedMesh;
      const scThick = geomLib.getMeasuredThickness("sc", "yu");
      const maxHoodExtent = measureMaxInstancedNormalExtent(hoodMesh, scThick.outer, 1.0);
      expect(maxHoodExtent).toBeLessThanOrEqual(profile.hood + 1e-4);
    } finally {
      geomLib.dispose();
      yarnMat.dispose();
      woodMat.dispose();
    }
  }, 25000);
});
