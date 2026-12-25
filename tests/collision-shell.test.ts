import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { parsePattern } from "../src/core/parser";
import { PATTERN_PRESETS } from "../src/core/presets";
import { buildTopology } from "../src/core/topology";
import type { ConstructionMode, ParsedLine, StitchNode, TopologyGraph } from "../src/core/types";
import { validateParsedPattern } from "../src/core/validator";
import {
  buildCollisionShell,
  computeContactClearance,
  type ShellLayerInput
} from "../src/physics/collision-shell";
import { YarnPhysicsSolver } from "../src/physics/solver";
import {
  createStitchGeometryLibrary,
  measureGeometryThickness
} from "../src/render/stitch-geometry";

/**
 * Helper to synthesize a generic TopologyGraph from round stitch counts and optional per-round metadata.
 */
function makeSyntheticGraph(
  roundCounts: number[],
  opts?: { mode?: ConstructionMode; turnedPartialFrom?: number }
): TopologyGraph {
  const mode: ConstructionMode = opts?.mode ?? "round";
  const turnedFrom = opts?.turnedPartialFrom ?? Infinity;
  const nodes: StitchNode[] = [];
  const rounds: ParsedLine[] = [];
  const roundRanges: Array<{ start: number; count: number }> = [];
  const strandOrder: number[] = [];

  for (let r = 0; r < roundCounts.length; r++) {
    const count = roundCounts[r];
    const start = nodes.length;
    const rowDirection: 1 | -1 = mode === "flat" && r % 2 === 1 ? -1 : 1;
    const prevRange = r > 0 ? roundRanges[r - 1] : null;

    for (let k = 0; k < count; k++) {
      const id = nodes.length;
      const parents: number[] = [];
      if (prevRange && prevRange.count > 0) {
        const mapped = Math.min(
          prevRange.count - 1,
          Math.floor((k / Math.max(1, count)) * prevRange.count)
        );
        parents.push(prevRange.start + mapped);
      }
      nodes.push({
        id,
        round: r,
        indexInRound: k,
        code: "X",
        archetype: "sc",
        height: 1,
        widthFactor: 1,
        postStiffness: 1,
        postOffset: 0,
        independentWidth: false,
        loopMod: "both",
        color: "#ffffff",
        parents,
        opIndex: k,
        siblingIndex: 0,
        siblingCount: 1,
        rowDirection
      });
      strandOrder.push(id);
    }

    roundRanges.push({ start, count });
    rounds.push({
      lineIndex: r,
      roundIndex: r,
      label: mode === "flat" ? `Row ${r + 1}` : `R${r + 1}`,
      rawText: `${count}x`,
      ops: [],
      inCount: r === 0 ? 0 : roundCounts[r - 1],
      outCount: count,
      color: "#ffffff",
      turningChains: 0,
      isJoined: false,
      isDrawstringRound: false,
      isTurnedPartial: r === turnedFrom,
      defaultLoopMod: "both"
    });
  }

  return {
    mode,
    nodes,
    rounds,
    roundRanges,
    strandOrder,
    drawstringRound: -1
  };
}

/**
 * Generates a generic closed sphere TopologyGraph + Float32Array positions centered at `center`.
 */
function buildSphereMesh(
  radius: number,
  rings = 14,
  segs = 28,
  center: [number, number, number] = [0, 0, 0]
): { graph: TopologyGraph; positions: Float32Array } {
  const counts: number[] = [];
  for (let r = 0; r < rings; r++) {
    // Taper pole rings smoothly like crochet R1..R_last
    const frac = (r + 0.5) / rings;
    const sinPhi = Math.sin(frac * Math.PI);
    counts.push(Math.max(8, Math.round(segs * sinPhi)));
  }
  const graph = makeSyntheticGraph(counts, { mode: "round" });
  const positions = new Float32Array(graph.nodes.length * 3);

  for (let r = 0; r < rings; r++) {
    const phi = ((r + 0.5) / rings) * Math.PI;
    const sinP = Math.sin(phi);
    const cosP = Math.cos(phi);
    const rg = graph.roundRanges[r];
    for (let k = 0; k < rg.count; k++) {
      const theta = (k / rg.count) * Math.PI * 2;
      const o = (rg.start + k) * 3;
      positions[o] = center[0] + radius * sinP * Math.cos(theta);
      positions[o + 1] = center[1] + radius * cosP;
      positions[o + 2] = center[2] + radius * sinP * Math.sin(theta);
    }
  }
  return { graph, positions };
}

/**
 * Generates an open turned spherical cap centered at `center`, covering `-Z` back/top/sides
 * and leaving a wide open window facing `+Z` (no vertices in the front cone!).
 */
function buildOpenCapMesh(
  radius: number,
  closedRings = 4,
  partialRings = 5,
  center: [number, number, number] = [0, 0, 0]
): { graph: TopologyGraph; positions: Float32Array } {
  const counts: number[] = [];
  for (let r = 0; r < closedRings; r++) {
    counts.push(8 + r * 6); // 8, 14, 20, 26
  }
  for (let r = 0; r < partialRings; r++) {
    counts.push(20);
  }
  const graph = makeSyntheticGraph(counts, {
    mode: "round",
    turnedPartialFrom: closedRings
  });
  const positions = new Float32Array(graph.nodes.length * 3);

  // Axis points toward -Z (cap crown at -Z, open window facing +Z)
  const totalR = closedRings + partialRings;
  for (let r = 0; r < totalR; r++) {
    const isPartial = r >= closedRings;
    const phi = !isPartial
      ? 0.14 + (r / Math.max(1, closedRings - 1)) * 1.02
      : 1.24 + ((r - closedRings + 1) / partialRings) * 0.78; // up to ~2.02 rad (~116 deg from -Z)
    const sinP = Math.sin(phi);
    const cosP = Math.cos(phi);
    const rg = graph.roundRanges[r];

    // Partial rows wrap 240 deg over top & sides, leaving a 120 deg gap at the bottom (-Y)!
    const arcSpan = isPartial ? Math.PI * 1.35 : Math.PI * 2;
    const startAngle = isPartial ? -Math.PI * 0.5 + (Math.PI * 2 - arcSpan) * 0.5 : 0;

    for (let k = 0; k < rg.count; k++) {
      const frac = isPartial ? (k + 0.5) / rg.count : k / rg.count;
      const theta = startAngle + frac * arcSpan;
      const dx = sinP * Math.cos(theta);
      const dy = sinP * Math.sin(theta);
      const dz = -cosP;
      const o = (rg.start + k) * 3;
      positions[o] = center[0] + radius * dx;
      positions[o + 1] = center[1] + radius * dy;
      positions[o + 2] = center[2] + radius * dz;
    }
  }

  return { graph, positions };
}

describe("Exact Measured Stitch Thickness (stitch-geometry.ts)", () => {
  it("measures positive exact outer & inner thickness for sc_yu (> 0.15) and caches bounding-box calculation", () => {
    const lib = createStitchGeometryLibrary();
    try {
      const scYu = lib.getMeasuredThickness("sc", "yu");
      const scYo = lib.getMeasuredThickness("sc", "yo");
      const dc = lib.getMeasuredThickness("dc", "yu");
      const fpdc = lib.getMeasuredThickness("fpdc", "yo");
      const bpdc = lib.getMeasuredThickness("bpdc", "yo");

      expect(scYu.outer).toBeGreaterThan(0.15);
      expect(scYu.inner).toBeGreaterThan(0.15);
      expect(scYu.total).toBeCloseTo(scYu.inner + scYu.outer, 6);

      // Verify exact agreement with direct measureGeometryThickness(geom)
      const direct = measureGeometryThickness(lib.getGeometry("sc", "yu"));
      expect(scYu.outer).toBeCloseTo(direct.outer, 6);
      expect(scYu.inner).toBeCloseTo(direct.inner, 6);

      // Repeated lookups return the exact cached frozen instance
      expect(lib.getMeasuredThickness("sc", "yu")).toBe(scYu);

      // All archetypes report sane positive thicknesses
      expect(scYo.outer).toBeGreaterThan(0.15);
      expect(dc.outer).toBeGreaterThan(0.15);
      expect(fpdc.outer).toBeGreaterThan(0.30);
      expect(bpdc.inner).toBeGreaterThan(0.20);
    } finally {
      lib.dispose();
    }
  });

  it("computes contact clearance cleanly with floor clamp", () => {
    expect(computeContactClearance(0.45, 0.24, 0.03)).toBeCloseTo(0.66, 6);
    expect(computeContactClearance(0.01, 0.01, 0.05)).toBeCloseTo(0.02, 6);
  });
});

describe("Generic Multi-Layer Triangulated CollisionShell", () => {
  it("handles a closed sphere with exact signedDist, projectOutside, and seatRigidPart", () => {
    const R = 5.0;
    const outerThickness = 0.45;
    const expectedSkinR = R + outerThickness;
    const { graph, positions } = buildSphereMesh(R, 16, 32);

    const shell = buildCollisionShell([
      {
        label: "sphere",
        graph,
        positions,
        outerThickness,
        closedEndCaps: true
      }
    ]);

    expect(shell.triangleCount).toBeGreaterThan(600);
    expect(shell.layers).toEqual(["sphere"]);

    // 1. Inside skin -> negative signedDist
    const insidePt = new THREE.Vector3(expectedSkinR - 0.6, 0, 0);
    const hitIn = shell.queryNearest(insidePt)!;
    expect(hitIn).not.toBeNull();
    expect(hitIn.layerLabel).toBe("sphere");
    expect(hitIn.signedDist).toBeLessThan(-0.45);
    expect(hitIn.normal.x).toBeGreaterThan(0.95);

    // 2. Directly on displaced outer yarn skin -> signedDist ≈ 0
    const onSkinPt = new THREE.Vector3(expectedSkinR, 0, 0);
    const hitSkin = shell.queryNearest(onSkinPt)!;
    expect(Math.abs(hitSkin.signedDist)).toBeLessThan(0.06);

    // 3. Outside skin -> positive signedDist
    const outsidePt = new THREE.Vector3(expectedSkinR + 0.8, 0, 0);
    const hitOut = shell.queryNearest(outsidePt)!;
    expect(hitOut.signedDist).toBeGreaterThan(0.72);
    expect(hitOut.signedDist).toBeLessThan(0.88);

    // 4. Polar caps (top +Y and bottom -Y) also orient cleanly outward
    const topHit = shell.queryNearest(new THREE.Vector3(0, expectedSkinR + 0.4, 0))!;
    expect(topHit.normal.y).toBeGreaterThan(0.9);
    expect(topHit.signedDist).toBeGreaterThan(0.25);

    const botHit = shell.queryNearest(new THREE.Vector3(0, -(expectedSkinR + 0.4), 0))!;
    expect(botHit.normal.y).toBeLessThan(-0.9);
    expect(botHit.signedDist).toBeGreaterThan(0.25);

    // 5. projectOutside eliminates penetration to exact target = childInnerThickness - pressEps
    const childInner = 0.25;
    const pressEps = 0.03;
    const target = childInner - pressEps; // 0.22
    const proj = shell.projectOutside(insidePt, childInner, pressEps)!;
    expect(proj.penetrated).toBe(true);
    expect(proj.signedDist).toBeLessThan(0);
    const afterHit = shell.queryNearest(proj.point)!;
    expect(afterHit.signedDist).toBeCloseTo(target, 2);

    // Untouched point already outside target stays unmoved (penetrated: false)
    const noPen = shell.projectOutside(outsidePt, childInner, pressEps)!;
    expect(noPen.penetrated).toBe(false);
    expect(noPen.point.distanceTo(outsidePt)).toBeLessThan(1e-6);

    // 6. seatRigidPart places a rigid button flush onto the outer yarn skin (neither buried nor floating)
    const backThickness = 0.14;
    const seatEps = 0.02;
    const seated = shell.seatRigidPart(new THREE.Vector3(4.2, 0.4, 1.2), backThickness, seatEps)!;
    expect(seated.layerLabel).toBe("sphere");
    const seatedHit = shell.queryNearest(seated.position)!;
    expect(seatedHit.signedDist).toBeCloseTo(backThickness - seatEps, 2);
    expect(seated.normal.length()).toBeCloseTo(1, 5);
  });

  it("handles a pinched hourglass cylinder accurately at BOTH the narrow waist and flared walls", () => {
    const rings = 17;
    const segs = 28;
    const counts = Array.from({ length: rings }, () => segs);
    const graph = makeSyntheticGraph(counts, { mode: "round" });
    const positions = new Float32Array(graph.nodes.length * 3);
    const outerThickness = 0.42;

    const radiusAtY = (y: number) => 1.8 + 2.2 * (1 - Math.exp(-(y * y) / 7.5));

    for (let r = 0; r < rings; r++) {
      const y = -6 + (r / (rings - 1)) * 12;
      const rad = radiusAtY(y);
      const rg = graph.roundRanges[r];
      for (let k = 0; k < rg.count; k++) {
        const theta = (k / rg.count) * Math.PI * 2;
        const o = (rg.start + k) * 3;
        positions[o] = rad * Math.cos(theta);
        positions[o + 1] = y;
        positions[o + 2] = rad * Math.sin(theta);
      }
    }

    const shell = buildCollisionShell([
      { label: "hourglass", graph, positions, outerThickness, closedEndCaps: false }
    ]);

    // At the narrow pinched waist (y = 0, base r = 1.8, skin r = 2.22):
    const waistSkinR = radiusAtY(0) + outerThickness;
    const waistInside = shell.queryNearest(new THREE.Vector3(waistSkinR - 0.35, 0, 0))!;
    expect(waistInside.signedDist).toBeLessThan(-0.25);
    expect(waistInside.normal.x).toBeGreaterThan(0.92);

    const waistOnSkin = shell.queryNearest(new THREE.Vector3(waistSkinR, 0, 0))!;
    expect(Math.abs(waistOnSkin.signedDist)).toBeLessThan(0.06);

    const waistOutside = shell.queryNearest(new THREE.Vector3(waistSkinR + 0.5, 0, 0))!;
    expect(waistOutside.signedDist).toBeGreaterThan(0.42);

    // At the flared lower wall (y = -4.5): normal still points strictly outward!
    const flareR = radiusAtY(-4.5) + outerThickness;
    const flareOut = shell.queryNearest(new THREE.Vector3(flareR + 0.4, -4.5, 0))!;
    expect(flareOut.normal.x).toBeGreaterThan(0.85);
    expect(flareOut.signedDist).toBeGreaterThan(0.3);

    // Open-ended cylinder (28 sts on R0 & R_last, closedEndCaps: false) must remain open at top/bottom!
    const openTopCenter = shell.queryNearest(new THREE.Vector3(0, 6, 0))!;
    expect(openTopCenter.distance).toBeGreaterThan(radiusAtY(6) * 0.8);

    // Project a point stuck inside the narrow waist cleanly outside to clearance 0.20
    const proj = shell.projectOutside(new THREE.Vector3(1.5, 0, 0), 0.23, 0.03)!;
    expect(proj.penetrated).toBe(true);
    expect(shell.queryNearest(proj.point)!.signedDist).toBeCloseTo(0.20, 2);
  });

  it("handles open turned partial cap & flat sheets WITHOUT bridging false triangles across open gaps", () => {
    const capR = 4.5;
    const outerThickness = 0.36;
    const { graph: capGraph, positions: capPos } = buildOpenCapMesh(capR, 4, 5);
    const capShell = buildCollisionShell([
      { label: "open-cap", graph: capGraph, positions: capPos, outerThickness, closedEndCaps: false }
    ]);

    expect(capShell.triangleCount).toBeGreaterThan(100);

    // Back crown (-Z) is solid textile skin at z = -(capR + outerThickness)
    const backSkin = capShell.queryNearest(new THREE.Vector3(0, 0, -(capR + outerThickness)))!;
    expect(Math.abs(backSkin.signedDist)).toBeLessThan(0.08);
    expect(backSkin.normal.z).toBeLessThan(-0.9);

    // Front open face window (+Z at radius capR) MUST NOT have false bridging triangles!
    const openWindowProbe = new THREE.Vector3(0, 0, capR);
    const windowHit = capShell.queryNearest(openWindowProbe)!;
    expect(windowHit.distance).toBeGreaterThan(capR * 0.55);

    // Bottom open chin gap (-Y at mid-Z) MUST ALSO remain unbridged!
    const bottomGapProbe = new THREE.Vector3(0, -capR, 0.8);
    const gapHit = capShell.queryNearest(bottomGapProbe)!;
    expect(gapHit.distance).toBeGreaterThan(1.2);

    // Flat sheet (`mode: "flat"`, alternating rowDirection +1 / -1) must triangulate with zero bowties
    const rows = 6;
    const cols = 8;
    const flatGraph = makeSyntheticGraph(Array.from({ length: rows }, () => cols), { mode: "flat" });
    const flatPos = new Float32Array(flatGraph.nodes.length * 3);
    for (let r = 0; r < rows; r++) {
      const rg = flatGraph.roundRanges[r];
      const dir = flatGraph.nodes[rg.start].rowDirection;
      for (let k = 0; k < cols; k++) {
        const x = dir === 1 ? (cols - 1) * 0.5 - k : -(cols - 1) * 0.5 + k;
        const y = r;
        const o = (rg.start + k) * 3;
        flatPos[o] = x;
        flatPos[o + 1] = y;
        flatPos[o + 2] = 0;
      }
    }

    const flatShell = buildCollisionShell([
      { label: "swatch", graph: flatGraph, positions: flatPos, outerThickness: 0.30 }
    ]);
    expect(flatShell.triangleCount).toBe((rows - 1) * (cols - 1) * 2);

    const frontHit = flatShell.queryNearest(new THREE.Vector3(0, 2.5, 0.8))!;
    expect(frontHit.normal.z).toBeCloseTo(1, 4);
    expect(frontHit.signedDist).toBeCloseTo(0.5, 3);

    const backHit = flatShell.queryNearest(new THREE.Vector3(0, 2.5, -0.2))!;
    expect(backHit.signedDist).toBeCloseTo(-0.5, 3);

    const pushed = flatShell.projectOutside(new THREE.Vector3(0, 2.5, -0.2), 0.25, 0.03)!;
    expect(pushed.penetrated).toBe(true);
    expect(pushed.point.z).toBeCloseTo(0.30 + 0.22, 3);
  });

  it("handles a multi-layer stacked shell (inner closed layer + outer open overlay) with label filtering", () => {
    const innerR = 4.0;
    const innerThick = 0.45; // inner skin at 4.45
    const outerR = 4.9;
    const outerThick = 0.38; // outer skin at 5.28

    const inner = buildSphereMesh(innerR, 14, 28);
    const outer = buildOpenCapMesh(outerR, 4, 5);

    const layers: ShellLayerInput[] = [
      {
        label: "inner-layer",
        graph: inner.graph,
        positions: inner.positions,
        outerThickness: innerThick,
        closedEndCaps: true
      },
      {
        label: "outer-layer",
        graph: outer.graph,
        positions: outer.positions,
        outerThickness: outerThick,
        closedEndCaps: false
      }
    ];
    const shell = buildCollisionShell(layers);
    expect(shell.layers).toEqual(["inner-layer", "outer-layer"]);

    // 1. In the uncovered +Z window, queries hit inner-layer cleanly
    const frontQuery = shell.queryNearest(new THREE.Vector3(0, 0, 4.65))!;
    expect(frontQuery.layerLabel).toBe("inner-layer");
    expect(frontQuery.signedDist).toBeCloseTo(0.20, 1);

    const frontSeated = shell.seatRigidPart(new THREE.Vector3(0, 0, 4.35), 0.14, 0.02)!;
    expect(frontSeated.layerLabel).toBe("inner-layer");
    expect(frontSeated.position.z).toBeCloseTo(innerR + innerThick + 0.12, 1);

    // 2. Over the covered -Z region, queries hit outer-layer
    const backQuery = shell.queryNearest(new THREE.Vector3(0, 0, -5.55))!;
    expect(backQuery.layerLabel).toBe("outer-layer");
    expect(backQuery.signedDist).toBeCloseTo(0.27, 1);

    // 3. A point trapped BETWEEN inner skin (4.45) and outer skin (5.28) is pushed outside outer-layer!
    const trapped = new THREE.Vector3(0, 0, -4.75);
    const projTrapped = shell.projectOutside(trapped, 0.24, 0.02)!;
    expect(projTrapped.penetrated).toBe(true);
    expect(projTrapped.layerLabel).toBe("outer-layer");
    expect(projTrapped.point.z).toBeLessThan(-(outerR + outerThick + 0.16));

    // 4. seatRigidPart with an approx anchor between inner & outer still seats ON TOP of outer-layer!
    const seatedOnOuter = shell.seatRigidPart(trapped, 0.08, 0.02)!;
    expect(seatedOnOuter.layerLabel).toBe("outer-layer");
    expect(seatedOnOuter.position.z).toBeCloseTo(-(outerR + outerThick + 0.06), 1);

    // 5. filterLabels restricts queries strictly to the requested subset
    const filtered = shell.queryNearest(
      new THREE.Vector3(0, 0, -5.55),
      new Set(["inner-layer"])
    )!;
    expect(filtered.layerLabel).toBe("inner-layer");
    expect(filtered.signedDist).toBeGreaterThan(0.95);

    expect(shell.queryNearest(new THREE.Vector3(0, 0, 0), new Set(["nonexistent"]))).toBeNull();
  });

  it("benchmarks 60 queries on a ~1,400-triangle real crochet shell completing well under 10ms", () => {
    const preset = PATTERN_PRESETS[0];
    const parsed = validateParsedPattern(parsePattern(preset.patternCn, "cn", preset.baseColor));
    const graph = buildTopology(parsed);
    const solver = new YarnPhysicsSolver();
    solver.loadTopology(graph, preset.physics);
    solver.step(6);

    const geomLib = createStitchGeometryLibrary();
    const outerThick = geomLib.getMeasuredThickness("sc", preset.yarnStyle).outer * 0.95;
    geomLib.dispose();

    const shell = buildCollisionShell([
      {
        label: "body-bench",
        graph,
        positions: solver.pos,
        outerThickness: outerThick,
        closedEndCaps: true
      }
    ]);

    // 714 stitches -> ~1,400 manifold triangles
    expect(shell.triangleCount).toBeGreaterThan(1200);
    expect(shell.triangleCount).toBeLessThan(1800);

    // Build 60 realistic probe points distributed along the height & circumference
    const probes: THREE.Vector3[] = [];
    for (let i = 0; i < 60; i++) {
      const ang = (i / 60) * Math.PI * 6;
      const y = -5.5 + (i / 59) * 11.0;
      const r = 3.2 + Math.sin(i * 0.5) * 1.4;
      probes.push(new THREE.Vector3(Math.cos(ang) * r, y, Math.sin(ang) * r));
    }

    // Warm up JIT once
    for (let i = 0; i < 10; i++) {
      shell.queryNearest(probes[i]);
    }

    const t0 = performance.now();
    let hitCount = 0;
    for (let i = 0; i < probes.length; i++) {
      const res = shell.projectOutside(probes[i], 0.24, 0.02);
      if (res) hitCount++;
    }
    const elapsedMs = performance.now() - t0;

    expect(hitCount).toBe(60);
    expect(elapsedMs).toBeLessThan(10);
  }, 15000);
});
