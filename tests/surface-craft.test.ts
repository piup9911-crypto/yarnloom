import * as THREE from "three";
import { describe, expect, it, vi } from "vitest";
import { parsePattern } from "../src/core/parser";
import { PATTERN_PRESETS } from "../src/core/presets";
import { buildTopology } from "../src/core/topology";
import { validateParsedPattern } from "../src/core/validator";
import { YarnPhysicsSolver } from "../src/physics/solver";
import { extractSnowmanLandmarks } from "../src/render/snowman-assembly";
import {
  BLUSH_COLORS,
  EMBROIDERY_COLORS,
  buildSurfaceCraftSceneGroup,
  computeBlushTintMap,
  computeOutwardNormalForNode,
  createDefaultSnowmanCraft,
  disposeSurfaceCraftGroup,
  findFrontCenterStitchInRound,
  formatEmbroideryRecipe,
  getStitchNodeId,
  mirrorStitchHole,
  type BlushDab,
  type EmbroideryStroke,
  type StitchHoleRef
} from "../src/render/surface-craft";

function solveSnowmanBody() {
  const preset = PATTERN_PRESETS.find((p) => p.id === "snowman-body")!;
  const parsed = validateParsedPattern(parsePattern(preset.patternCn, "cn", preset.baseColor));
  const graph = buildTopology(parsed);
  const solver = new YarnPhysicsSolver();
  solver.loadTopology(graph, preset.physics);
  for (let i = 0; i < 16; i++) solver.step(2);
  return { graph, positions: new Float32Array(solver.pos) };
}

function roundCenterX(graph: ReturnType<typeof buildTopology>, pos: Float32Array, round: number): number {
  const rg = graph.roundRanges[round];
  let sum = 0;
  for (let k = 0; k < rg.count; k++) sum += pos[(rg.start + k) * 3];
  return sum / rg.count;
}

function assertAllGeometriesFinite(group: THREE.Group): number {
  let meshOrLineCount = 0;
  group.traverse((obj) => {
    if (obj instanceof THREE.Mesh || obj instanceof THREE.Line || obj instanceof THREE.LineSegments) {
      meshOrLineCount++;
      const posAttr = obj.geometry.getAttribute("position") as THREE.BufferAttribute | undefined;
      expect(posAttr).toBeDefined();
      expect(posAttr!.count).toBeGreaterThan(0);
      for (let i = 0; i < posAttr!.count; i++) {
        expect(Number.isFinite(posAttr!.getX(i))).toBe(true);
        expect(Number.isFinite(posAttr!.getY(i))).toBe(true);
        expect(Number.isFinite(posAttr!.getZ(i))).toBe(true);
      }
      expect(Number.isFinite(obj.position.x)).toBe(true);
      expect(Number.isFinite(obj.position.y)).toBe(true);
      expect(Number.isFinite(obj.position.z)).toBe(true);
    }
  });
  return meshOrLineCount;
}

describe("Surface Craft: Stitch-Hole Embroidery & 3D Powdery Blush", () => {
  const solved = solveSnowmanBody();

  it("exports curated embroidery and blush color palettes", () => {
    expect(EMBROIDERY_COLORS.map((c) => c.hex)).toEqual([
      "#3d291e",
      "#25201c",
      "#ea9586",
      "#faf6ef",
      "#b85337"
    ]);
    expect(BLUSH_COLORS.map((c) => c.hex)).toEqual([
      "#ee9686",
      "#f2a882",
      "#e77d92",
      "#d3a186"
    ]);
  });

  it("resolves valid stitch hole refs and rejects out-of-bounds indices", () => {
    const { graph } = solved;
    const id = getStitchNodeId(graph, { round: 6, indexInRound: 5 });
    expect(id).toBe(graph.roundRanges[6].start + 5);
    expect(graph.nodes[id].round).toBe(6);
    expect(graph.nodes[id].indexInRound).toBe(5);

    expect(getStitchNodeId(graph, { round: -1, indexInRound: 0 })).toBe(-1);
    expect(getStitchNodeId(graph, { round: 99, indexInRound: 0 })).toBe(-1);
    expect(getStitchNodeId(graph, { round: 6, indexInRound: -1 })).toBe(-1);
    expect(getStitchNodeId(graph, { round: 6, indexInRound: 30 })).toBe(-1);
    expect(getStitchNodeId(graph, { round: 6.5, indexInRound: 1 })).toBe(-1);
  });

  it("computes outward unit normals on closed snowman head and flat swatches", () => {
    const { graph, positions } = solved;
    const frontK = findFrontCenterStitchInRound(graph, positions, 7);
    expect(frontK).toBeGreaterThanOrEqual(0);
    const frontId = getStitchNodeId(graph, { round: 7, indexInRound: frontK });
    const frontN = computeOutwardNormalForNode(graph, positions, frontId);
    expect(frontN.length()).toBeCloseTo(1, 4);
    expect(frontN.z).toBeGreaterThan(0.8);

    // Every stitch on head equator round R8 points radially outward
    const rg = graph.roundRanges[7];
    let rcx = 0;
    let rcz = 0;
    for (let k = 0; k < rg.count; k++) {
      rcx += positions[(rg.start + k) * 3];
      rcz += positions[(rg.start + k) * 3 + 2];
    }
    rcx /= rg.count;
    rcz /= rg.count;
    for (let k = 0; k < rg.count; k++) {
      const id = rg.start + k;
      const n = computeOutwardNormalForNode(graph, positions, id);
      const radX = positions[id * 3] - rcx;
      const radZ = positions[id * 3 + 2] - rcz;
      const radLen = Math.hypot(radX, radZ);
      expect((n.x * radX + n.z * radZ) / radLen).toBeGreaterThan(0.65);
    }

    // Flat swatch normals point outward along +Z
    const flatPreset = PATTERN_PRESETS.find((p) => p.id === "flat-swatch")!;
    const flatGraph = buildTopology(
      validateParsedPattern(parsePattern(flatPreset.patternCn, "cn", flatPreset.baseColor))
    );
    const flatSolver = new YarnPhysicsSolver();
    flatSolver.loadTopology(flatGraph, flatPreset.physics);
    flatSolver.step(4);
    const midFlatId = getStitchNodeId(flatGraph, { round: 3, indexInRound: 6 });
    const flatN = computeOutwardNormalForNode(flatGraph, flatSolver.pos, midFlatId);
    expect(flatN.length()).toBeCloseTo(1, 4);
    expect(flatN.z).toBeGreaterThan(0.7);
  });

  it("mirrors stitch holes symmetrically across roundCx on the same round and preserves front center", () => {
    const { graph, positions } = solved;
    const round = 7; // R8 (30x head equator)
    const cx = roundCenterX(graph, positions, round);
    const rg = graph.roundRanges[round];

    // Pick a stitch clearly to the right (+X) on the front face
    let rightHole: StitchHoleRef = { round, indexInRound: 0 };
    let bestScore = -Infinity;
    for (let k = 0; k < rg.count; k++) {
      const o = (rg.start + k) * 3;
      const dx = positions[o] - cx;
      const z = positions[o + 2];
      if (dx > 0.8 && z > 2.0 && z - Math.abs(dx - 1.4) > bestScore) {
        bestScore = z - Math.abs(dx - 1.4);
        rightHole = { round, indexInRound: k };
      }
    }

    const mirrored = mirrorStitchHole(graph, positions, rightHole);
    expect(mirrored.round).toBe(round);
    expect(mirrored.indexInRound).not.toBe(rightHole.indexInRound);

    const origId = getStitchNodeId(graph, rightHole);
    const mirId = getStitchNodeId(graph, mirrored);
    const origDx = positions[origId * 3] - cx;
    const mirDx = positions[mirId * 3] - cx;
    expect(origDx).toBeGreaterThan(0.5);
    expect(mirDx).toBeLessThan(-0.5);
    expect(Math.abs(origDx + mirDx)).toBeLessThan(0.55);
    expect(Math.abs(positions[origId * 3 + 2] - positions[mirId * 3 + 2])).toBeLessThan(0.6);

    // Involution: mirroring twice returns the original stitch hole
    const roundTrip = mirrorStitchHole(graph, positions, mirrored);
    expect(roundTrip).toEqual(rightHole);

    // Exact front-center stitch on a clean symmetric ring mirrors to itself
    const symPos = new Float32Array(positions);
    const testRound = 7;
    const testRg = graph.roundRanges[testRound];
    for (let k = 0; k < testRg.count; k++) {
      // Place k = 0 dead-front at x = 0, z = +4.2
      const theta = (k / testRg.count) * Math.PI * 2;
      const o = (testRg.start + k) * 3;
      symPos[o] = Math.sin(theta) * 4.2;
      symPos[o + 1] = 3.0;
      symPos[o + 2] = Math.cos(theta) * 4.2;
    }
    const exactFront = findFrontCenterStitchInRound(graph, symPos, testRound);
    expect(exactFront).toBe(0);
    expect(mirrorStitchHole(graph, symPos, { round: testRound, indexInRound: exactFront })).toEqual({
      round: testRound,
      indexInRound: exactFront
    });
  });

  it("creates valid default snowman eyes, curved smile, and rosy cheek blush on the head above the neck", () => {
    const { graph, positions } = solved;
    const craft = createDefaultSnowmanCraft(graph, positions);

    expect(craft.embroidery.length).toBeGreaterThanOrEqual(2);
    expect(craft.blushDabs.length).toBeGreaterThanOrEqual(1);

    const eyes = craft.embroidery.find((s) => s.symmetric);
    const smile = craft.embroidery.find((s) => !s.symmetric);
    expect(eyes).toBeDefined();
    expect(smile).toBeDefined();
    expect(eyes!.points.length).toBeGreaterThanOrEqual(2);
    expect(smile!.points.length).toBe(3);

    // Neck is R11 (round index 10); all head craft anchors must sit on rounds 0..9
    const neckY = positions[graph.roundRanges[10].start * 3 + 1];
    for (const stroke of craft.embroidery) {
      for (const pt of stroke.points) {
        const id = getStitchNodeId(graph, pt);
        expect(id).toBeGreaterThanOrEqual(0);
        expect(pt.round).toBeLessThan(10);
        expect(positions[id * 3 + 1]).toBeGreaterThan(neckY);
        expect(positions[id * 3 + 2]).toBeGreaterThan(1.0);
      }
    }

    // Smile corners should be symmetric left/right and higher than smile center
    const [smileL, smileMid, smileR] = smile!.points;
    const idL = getStitchNodeId(graph, smileL);
    const idMid = getStitchNodeId(graph, smileMid);
    const idR = getStitchNodeId(graph, smileR);
    expect(smileL.indexInRound).not.toBe(smileR.indexInRound);
    expect(positions[idL * 3] * positions[idR * 3]).toBeLessThan(0);
    expect(positions[idL * 3 + 1]).toBeGreaterThan(positions[idMid * 3 + 1]);

    // Blush dab check
    const cheek = craft.blushDabs[0];
    expect(cheek.symmetric).toBe(true);
    expect(cheek.color).toBe("#ee9686");
    expect(cheek.radius).toBeCloseTo(1.55, 2);
    expect(cheek.opacity).toBeCloseTo(0.52, 2);
    const cheekId = getStitchNodeId(graph, cheek.anchor);
    expect(cheekId).toBeGreaterThanOrEqual(0);
    expect(cheek.anchor.round).toBeLessThan(10);
    expect(positions[cheekId * 3 + 2]).toBeGreaterThan(1.0);
  });

  it("computes smooth radial Gaussian blush tints with symmetry and weight clamping", () => {
    const { graph, positions } = solved;
    const emptyTint = computeBlushTintMap(graph, positions, []);
    expect(emptyTint.length).toBe(graph.nodes.length * 4);
    expect(emptyTint.every((v) => v === 0)).toBe(true);

    // Single symmetric cheek dab
    const craft = createDefaultSnowmanCraft(graph, positions);
    const dab = craft.blushDabs[0];
    const tint = computeBlushTintMap(graph, positions, [dab]);

    const anchorId = getStitchNodeId(graph, dab.anchor);
    const mirrorHole = mirrorStitchHole(graph, positions, dab.anchor);
    const mirrorId = getStitchNodeId(graph, mirrorHole);
    expect(mirrorId).not.toBe(anchorId);

    // Peak weight at anchor and its mirror twin
    const anchorW = tint[anchorId * 4 + 3];
    const mirrorW = tint[mirrorId * 4 + 3];
    expect(anchorW).toBeGreaterThanOrEqual(dab.opacity - 1e-4);
    expect(anchorW).toBeLessThanOrEqual(0.72);
    expect(Math.abs(anchorW - mirrorW)).toBeLessThan(0.03);

    // Smooth radial decay: closer neighbor has higher weight than farther stitch on the same round
    const rg = graph.roundRanges[dab.anchor.round];
    const nearK = (dab.anchor.indexInRound + 1) % rg.count;
    const farK = (dab.anchor.indexInRound + 4) % rg.count;
    const backK = (dab.anchor.indexInRound + Math.floor(rg.count / 2)) % rg.count;
    const nearW = tint[(rg.start + nearK) * 4 + 3];
    const farW = tint[(rg.start + farK) * 4 + 3];
    const backW = tint[(rg.start + backK) * 4 + 3];
    expect(anchorW).toBeGreaterThan(nearW);
    expect(nearW).toBeGreaterThan(farW);
    expect(backW).toBe(0);

    // Heavy overlapping dabs stay cleanly clamped to <= 0.72
    const stacked: BlushDab[] = [
      { ...dab, id: "b1", opacity: 0.95 },
      { ...dab, id: "b2", opacity: 0.95 }
    ];
    const stackedTint = computeBlushTintMap(graph, positions, stacked);
    expect(stackedTint[anchorId * 4 + 3]).toBeCloseTo(0.72, 4);
  });

  it("formats clean bilingual 1-indexed embroidery sewing recipes", () => {
    const strokes: EmbroideryStroke[] = [
      {
        id: "eye",
        color: "#3d291e",
        plies: 4,
        symmetric: true,
        points: [
          { round: 6, indexInRound: 13 },
          { round: 7, indexInRound: 13 }
        ]
      },
      {
        id: "smile",
        color: "#3d291e",
        plies: 2,
        symmetric: false,
        points: [
          { round: 8, indexInRound: 14 },
          { round: 9, indexInRound: 15 },
          { round: 8, indexInRound: 16 }
        ]
      }
    ];

    expect(formatEmbroideryRecipe(strokes, "zh")).toEqual([
      "R7#14 → R8#14 (对称)",
      "R9#15 → R10#16 → R9#17"
    ]);
    expect(formatEmbroideryRecipe(strokes, "en")).toEqual([
      "R7#14 → R8#14 (symmetric)",
      "R9#15 → R10#16 → R9#17"
    ]);
  });

  it("builds and disposes the 3D surface craft scene group cleanly in Node without NaN positions", () => {
    const { graph, positions } = solved;
    const craft = createDefaultSnowmanCraft(graph, positions);
    const sharedYarnMat = new THREE.MeshPhysicalMaterial({ color: "#ffffff", roughness: 0.94 });

    const frontK = findFrontCenterStitchInRound(graph, positions, 6);
    const group = buildSurfaceCraftSceneGroup(graph, positions, craft, sharedYarnMat, {
      pendingPoints: [{ round: 6, indexInRound: frontK }],
      pendingColor: "#b85337",
      pendingSymmetric: true,
      hoverHole: { round: 7, indexInRound: (frontK + 2) % graph.roundRanges[7].count },
      brushPreview: {
        hole: craft.blushDabs[0].anchor,
        radius: 1.55,
        color: "#ee9686",
        symmetric: true
      }
    });

    // Should contain eyes (2 symmetric tubes) + smile (1 tube) + cheeks (2 decals) + preview markers/rings
    const meshCount = assertAllGeometriesFinite(group);
    expect(meshCount).toBeGreaterThanOrEqual(8);

    const embMeshes = group.children.filter((c) => c.userData.craftKind === "embroidery");
    const decalMeshes = group.children.filter((c) => c.userData.craftKind === "blush-decal");
    expect(embMeshes).toHaveLength(3); // 2 symmetric eyes + 1 smile
    expect(decalMeshes).toHaveLength(2); // 2 symmetric cheek patches

    // Symmetric stroke lying strictly on the exact front midline must NOT double-draw
    const symPos = new Float32Array(positions);
    for (const r of [6, 7]) {
      const rg = graph.roundRanges[r];
      for (let k = 0; k < rg.count; k++) {
        const theta = (k / rg.count) * Math.PI * 2;
        const o = (rg.start + k) * 3;
        symPos[o] = Math.sin(theta) * 4.2;
        symPos[o + 1] = r === 6 ? 3.5 : 2.5;
        symPos[o + 2] = Math.cos(theta) * 4.2;
      }
    }
    const midlineGroup = buildSurfaceCraftSceneGroup(
      graph,
      symPos,
      {
        embroidery: [
          {
            id: "midline-stitch",
            color: "#3d291e",
            plies: 2,
            symmetric: true,
            points: [
              { round: 6, indexInRound: 0 },
              { round: 7, indexInRound: 0 }
            ]
          }
        ],
        blushDabs: []
      },
      sharedYarnMat
    );
    expect(midlineGroup.children.filter((c) => c.userData.craftKind === "embroidery")).toHaveLength(1);
    assertAllGeometriesFinite(midlineGroup);

    disposeSurfaceCraftGroup(group, sharedYarnMat);
    disposeSurfaceCraftGroup(midlineGroup, sharedYarnMat);
    expect(group.children).toHaveLength(0);
    expect(midlineGroup.children).toHaveLength(0);
    sharedYarnMat.dispose();
  });

  it("positions default snowman eyes above nose, smile below nose, and blush on outer cheeks", () => {
    const { graph, positions } = solved;
    const lm = extractSnowmanLandmarks(graph, positions)!;
    expect(lm).not.toBeNull();
    const noseY = lm.headCenter.y - lm.headRadius * 0.08;

    const craft = createDefaultSnowmanCraft(graph, positions);
    const eyes = craft.embroidery.find((s) => s.symmetric)!;
    const smile = craft.embroidery.find((s) => !s.symmetric)!;
    const cheek = craft.blushDabs[0];

    const eyeTopId = getStitchNodeId(graph, eyes.points[0]);
    const eyeBotId = getStitchNodeId(graph, eyes.points[1]);
    const eyeMidY = 0.5 * (positions[eyeTopId * 3 + 1] + positions[eyeBotId * 3 + 1]);
    // Eyes sit cleanly above carrot nose center
    expect(eyeMidY).toBeGreaterThan(noseY + 0.15);
    // Eyes stay within cute front face window (not off the side behind the aviator hood)
    expect(Math.abs(positions[eyeTopId * 3] - lm.headCenter.x)).toBeGreaterThan(0.7);
    expect(Math.abs(positions[eyeTopId * 3] - lm.headCenter.x)).toBeLessThan(lm.headRadius * 0.55);

    // Smile bottom center sits cleanly below the carrot nose and above the pinched neck
    const smileMidId = getStitchNodeId(graph, smile.points[1]);
    expect(positions[smileMidId * 3 + 1]).toBeLessThan(noseY - 0.5);
    expect(positions[smileMidId * 3 + 1]).toBeGreaterThan(lm.neckY + 0.2);

    // Blush cheek sits below eye top and outside eye X (flanking the carrot nose)
    const cheekId = getStitchNodeId(graph, cheek.anchor);
    expect(positions[cheekId * 3 + 1]).toBeLessThan(positions[eyeTopId * 3 + 1]);
    expect(Math.abs(positions[cheekId * 3] - lm.headCenter.x)).toBeGreaterThan(
      Math.abs(positions[eyeTopId * 3] - lm.headCenter.x)
    );
  });

  it("caches the procedural powdery blush CanvasTexture across rebuilds without disposing it", () => {
    const { graph, positions } = solved;
    const craft = createDefaultSnowmanCraft(graph, positions);
    const sharedYarnMat = new THREE.MeshPhysicalMaterial({ color: "#ffffff", roughness: 0.94 });

    const createElementSpy = vi.fn(() => {
      const fakeCtx = {
        createImageData: (w: number, h: number) => ({
          width: w,
          height: h,
          data: new Uint8ClampedArray(w * h * 4)
        }),
        putImageData: vi.fn()
      };
      return {
        width: 0,
        height: 0,
        getContext: vi.fn(() => fakeCtx)
      };
    });

    const prevDoc = (globalThis as { document?: unknown }).document;
    (globalThis as { document?: unknown }).document = { createElement: createElementSpy };

    try {
      const groupA = buildSurfaceCraftSceneGroup(graph, positions, craft, sharedYarnMat);
      const groupB = buildSurfaceCraftSceneGroup(graph, positions, craft, sharedYarnMat);

      const decalA = groupA.children.find((c) => c.userData.craftKind === "blush-decal") as THREE.Mesh;
      const decalB = groupB.children.find((c) => c.userData.craftKind === "blush-decal") as THREE.Mesh;
      expect(decalA).toBeDefined();
      expect(decalB).toBeDefined();

      const matA = decalA.material as THREE.MeshStandardMaterial;
      const matB = decalB.material as THREE.MeshStandardMaterial;
      expect(matA.map).toBeInstanceOf(THREE.CanvasTexture);
      expect(matA.map).toBe(matB.map);
      // Canvas created at most once across all rebuilds
      expect(createElementSpy).toHaveBeenCalledTimes(1);

      const texDisposeSpy = vi.spyOn(matA.map!, "dispose");
      const yarnDisposeSpy = vi.spyOn(sharedYarnMat, "dispose");
      const geomDisposeSpy = vi.spyOn(decalA.geometry, "dispose");
      const matADisposeSpy = vi.spyOn(matA, "dispose");

      disposeSurfaceCraftGroup(groupA, sharedYarnMat);

      expect(geomDisposeSpy).toHaveBeenCalledTimes(1);
      expect(matADisposeSpy).toHaveBeenCalledTimes(1);
      expect(texDisposeSpy).not.toHaveBeenCalled();
      expect(yarnDisposeSpy).not.toHaveBeenCalled();

      disposeSurfaceCraftGroup(groupB, sharedYarnMat);
      expect(texDisposeSpy).not.toHaveBeenCalled();
    } finally {
      if (prevDoc === undefined) {
        delete (globalThis as { document?: unknown }).document;
      } else {
        (globalThis as { document?: unknown }).document = prevDoc;
      }
      sharedYarnMat.dispose();
    }
  });
});
