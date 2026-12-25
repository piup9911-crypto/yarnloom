import { describe, expect, it } from "vitest";
import {
  closestPointsBetweenSegments,
  resolveYarnCapsuleCollisions,
  type SegmentClosestResult
} from "../src/physics/capsule-collision";

describe("1D Segment-to-Segment Yarn Capsule Collision", () => {
  it("computes exact closest distance for skewed orthogonal 3D segments", () => {
    const res: SegmentClosestResult = { s: 0, t: 0, dx: 0, dy: 0, dz: 0, distSq: 0 };
    // Segment A along X at y=0, Segment B along Z at y=0.5
    closestPointsBetweenSegments(-1, 0, 0, 1, 0, 0, 0, 0.5, -1, 0, 0.5, 1, res);
    expect(res.s).toBeCloseTo(0.5, 4);
    expect(res.t).toBeCloseTo(0.5, 4);
    expect(Math.sqrt(res.distSq)).toBeCloseTo(0.5, 4);
    expect(res.dy).toBeCloseTo(0.5, 4);
  });

  it("clamps closest points cleanly onto endpoints for separated segments", () => {
    const res: SegmentClosestResult = { s: 0, t: 0, dx: 0, dy: 0, dz: 0, distSq: 0 };
    closestPointsBetweenSegments(0, 0, 0, 1, 0, 0, 3, 0, 0, 4, 0, 0, res);
    expect(res.s).toBe(1);
    expect(res.t).toBe(0);
    expect(Math.sqrt(res.distSq)).toBeCloseTo(2, 4);
  });

  it("pushes two overlapping 1D yarn capsules apart to respect circular yarn diameter", () => {
    // Two parallel segments separated by only 0.2 along Y, with required yarn diameter 0.8
    const pos = new Float32Array([
      0, 0, 0,
      1, 0, 0,
      0, 0.2, 0,
      1, 0.2, 0
    ]);
    const capsules = [
      { a: 0, b: 1, round: 0 },
      { a: 2, b: 3, round: 1 }
    ];

    let totalContacts = 0;
    for (let i = 0; i < 12; i++) {
      totalContacts += resolveYarnCapsuleCollisions(pos, capsules, 2, 0.8, 0.45);
    }
    expect(totalContacts).toBeGreaterThan(0);

    const sepAfter = Math.abs(pos[7] - pos[1]);
    expect(sepAfter).toBeGreaterThan(0.65);
  });
});
