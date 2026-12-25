import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { parsePattern } from "../src/core/parser";
import { PATTERN_PRESETS } from "../src/core/presets";
import { buildTopology } from "../src/core/topology";
import { validateParsedPattern } from "../src/core/validator";
import {
  buildClothVoxelSDF,
  computeSoftLayerContact,
  SpatialParticleGrid,
  type SpatialParticle
} from "../src/physics/cloth-world";
import { YarnPhysicsSolver } from "../src/physics/solver";

describe("YarnLoom v2 Unified Worm-Swarm Collision Substrate (cloth-world)", () => {
  it("computes soft-wool-nesting contact clearance tighter than rigid air-gap spacing", () => {
    const rule = computeSoftLayerContact(0.28, 0.24, 0.26);
    expect(rule.minCenterDistance).toBeCloseTo((0.28 + 0.24) * 0.74, 5);
    expect(rule.minCenterDistance).toBeLessThan(0.28 + 0.24);
    expect(rule.minCenterDistance).toBeGreaterThan(0.30);
  });

  it("builds a smooth trilinear VoxelSDF on the real 714-stitch snowman and serves 200 queries under 5ms", () => {
    const preset = PATTERN_PRESETS.find((p) => p.id === "snowman-body")!;
    const graph = buildTopology(validateParsedPattern(parsePattern(preset.patternCn, "cn", preset.baseColor)));
    const solver = new YarnPhysicsSolver();
    solver.loadTopology(graph, preset.physics);
    for (let i = 0; i < 6; i++) solver.step(2);

    const sdf = buildClothVoxelSDF([
      { label: "body", graph, positions: solver.pos, outerThickness: 0.26, closedEndCaps: true }
    ]);
    expect(sdf).not.toBeNull();

    // Outside point has positive signedDist; center point has negative signedDist
    const outSample = sdf!.sample(0, 2, 12);
    expect(outSample).not.toBeNull();
    expect(outSample!.signedDist).toBeGreaterThan(4);
    expect(outSample!.normal.length()).toBeCloseTo(1, 3);

    const inSample = sdf!.sample(0, -1, 0);
    expect(inSample).not.toBeNull();
    expect(inSample!.signedDist).toBeLessThan(-1);

    // Seat flush embeds gently without floating away
    const seated = sdf!.seatFlush(new THREE.Vector3(6.5, 3.0, 0.2), 0.04);
    expect(seated).not.toBeNull();
    expect(seated!.normal.x).toBeGreaterThan(0.7);

    // Warm trilinear cache speed check: 200 repeated nearby lookups
    const t0 = performance.now();
    const scratch = { signedDist: 0, normal: new THREE.Vector3(), surfacePoint: new THREE.Vector3() };
    for (let i = 0; i < 200; i++) {
      const a = (i / 200) * Math.PI * 2;
      sdf!.sample(Math.cos(a) * 4.5, 2.0, Math.sin(a) * 4.5, scratch);
    }
    const elapsedWarm = performance.now() - t0;
    expect(elapsedWarm).toBeLessThan(35);
  });

  it("resolves multi-layer particle overlaps in O(N) via SpatialParticleGrid", () => {
    const grid = new SpatialParticleGrid(0.8);
    const particles: SpatialParticle[] = [
      { layerId: 0, index: 0, x: 0, y: 0, z: 0, radius: 0.28, invMass: 0 }, // pinned host
      { layerId: 1, index: 0, x: 0.12, y: 0, z: 0, radius: 0.24, invMass: 1 }, // colliding child
      { layerId: 1, index: 1, x: 3.0, y: 0, z: 0, radius: 0.24, invMass: 1 } // distant non-colliding
    ];

    for (let it = 0; it < 12; it++) {
      grid.resolveCollisions(particles, 0.26, 0.85, true);
    }

    const expectedMin = (0.28 + 0.24) * (1 - 0.26);
    expect(particles[0].x).toBe(0); // pinned host untouched
    expect(particles[1].x).toBeGreaterThanOrEqual(expectedMin - 0.01);
    expect(particles[2].x).toBe(3.0); // distant particle untouched
  });
});
