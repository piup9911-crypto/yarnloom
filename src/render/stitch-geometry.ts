import * as THREE from "three";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import type { StitchArchetype, YarnStyle } from "../core/types";

/**
 * Builds a smooth circular-cross-section yarn strand in TRUE 1:1 physical coordinates
 * (every stitch archetype is constructed at its real height: SC=1.0, HDC=1.46, DC=1.92,
 * FPDC/BPDC=1.68, TR=2.55 — so scene3d applies scaleY ≈ 1.0 and NEVER stretches round
 * horizontal yarn tubes into distorted vertical mushrooms!).
 */
function makePlumpYarnArc(
  pts: Array<[number, number, number]>,
  radius: number,
  tubularSegments = 16,
  radialSegments = 12
): THREE.BufferGeometry {
  // Ensure smooth circular yarn cross-sections even when callers pass lightweight historical segment counts
  const smoothTubular = Math.max(10, Math.round(tubularSegments * 1.35));
  const smoothRadial = Math.max(10, radialSegments >= 7 ? 12 : 10);
  const vectors = pts.map(([x, y, z]) => new THREE.Vector3(x, y, z));
  const curve = new THREE.CatmullRomCurve3(vectors, false, "centripetal", 0.5);
  const arcLen = Math.max(0.1, curve.getLength());

  const tube = new THREE.TubeGeometry(curve, smoothTubular, radius, smoothRadial, false);
  const uv = tube.getAttribute("uv") as THREE.BufferAttribute;
  const uScale = arcLen * 0.95;
  for (let i = 0; i < uv.count; i++) {
    uv.setX(i, uv.getX(i) * uScale);
  }
  uv.needsUpdate = true;

  const parts: THREE.BufferGeometry[] = [tube.index ? tube.toNonIndexed() : tube];

  // Smooth rounded yarn caps matching 12-sided circular wool cross-sections
  const startCap = new THREE.SphereGeometry(radius * 0.95, 8, 6);
  startCap.translate(vectors[0].x, vectors[0].y, vectors[0].z);
  parts.push(startCap.index ? startCap.toNonIndexed() : startCap);

  const endPt = vectors[vectors.length - 1];
  const endCap = new THREE.SphereGeometry(radius * 0.95, 8, 6);
  endCap.translate(endPt.x, endPt.y, endPt.z);
  parts.push(endCap.index ? endCap.toNonIndexed() : endCap);

  const merged = mergeGeometries(parts, false);
  for (const p of parts) p.dispose();
  if (!merged) throw new Error("Failed to build smooth yarn arc");
  return merged;
}

function mergeStrands(geoms: THREE.BufferGeometry[]): THREE.BufferGeometry {
  const merged = mergeGeometries(geoms, false);
  for (const g of geoms) g.dispose();
  if (!merged) throw new Error("Failed to merge stitch arcs");
  merged.computeVertexNormals();
  return merged;
}

/**
 * Interlocking top chain braid (> > >) bridging smoothly across neighbor stitches
 * so columns blend into continuous woven fabric instead of chopped tile blocks.
 */
function buildTopBraidArcs(r: number, yTop: number): THREE.BufferGeometry[] {
  const flo = makePlumpYarnArc(
    [
      [-0.54, yTop - 0.05, 0.02],
      [-0.14, yTop + 0.04, 0.16],
      [0.24, yTop + 0.03, 0.15],
      [0.55, yTop - 0.05, 0.02]
    ],
    r * 0.90,
    10,
    7
  );
  const blo = makePlumpYarnArc(
    [
      [-0.54, yTop - 0.05, -0.04],
      [-0.14, yTop + 0.04, -0.16],
      [0.24, yTop + 0.03, -0.15],
      [0.55, yTop - 0.05, -0.04]
    ],
    r * 0.88,
    10,
    7
  );
  return [flo, blo];
}

/**
 * 十字短针 (YU · Yarn-Under Single Crochet, H = 1.0):
 * Authentic compact upright-pinched "x" kernel (matching real 4-ply milk cotton close-ups!)
 * — NOT a giant flat 45° edge-to-edge diagonal bar — paired with a softly rounded horizontal collar
 * that weaves continuously into neighboring stitches.
 */
function buildScYuGeometry(): THREE.BufferGeometry {
  const r = 0.222;
  return mergeStrands([
    // Under upright-leaning post (\): sits right behind over-leg (z=0.23) so BOTH legs of the "x" catch light evenly!
    makePlumpYarnArc(
      [
        [-0.22, 0.04, 0.05],
        [-0.12, 0.34, 0.23],
        [0.10, 0.64, 0.23],
        [0.21, 0.88, 0.06]
      ],
      r * 1.03,
      12,
      7
    ),
    // Over crossing strand (/): gentle snug cross at z=0.27 forming symmetric plump cotton "x" beads (not single slashes!)
    makePlumpYarnArc(
      [
        [0.22, 0.05, 0.07],
        [0.11, 0.35, 0.27],
        [-0.10, 0.63, 0.27],
        [-0.21, 0.87, 0.07]
      ],
      r * 1.03,
      12,
      7
    ),
    // Soft rounded closure loop / horizontal neck-tie bridging cleanly across to neighbor stitches
    makePlumpYarnArc(
      [
        [-0.50, 0.80, 0.03],
        [-0.16, 0.86, 0.19],
        [0.18, 0.86, 0.19],
        [0.50, 0.80, 0.03]
      ],
      r * 0.85,
      10,
      6
    ),
    // Rounded back cushion loop sealing gaps smoothly without bloated tile-edges
    makePlumpYarnArc(
      [
        [-0.48, 0.46, -0.10],
        [0.0, 0.48, -0.18],
        [0.48, 0.46, -0.10]
      ],
      r * 1.02,
      9,
      6
    ),
    makePlumpYarnArc(
      [
        [-0.28, 0.14, -0.09],
        [0.0, 0.22, -0.16],
        [0.28, 0.14, -0.09]
      ],
      r * 0.96,
      7,
      6
    ),
    ...buildTopBraidArcs(r * 0.90, 0.94)
  ]);
}

/** 普通短针 (YO · Yarn-Over Single Crochet, H = 1.0) — soft plump V-knot */
function buildScYoGeometry(): THREE.BufferGeometry {
  const r = 0.224;
  return mergeStrands([
    makePlumpYarnArc(
      [
        [-0.14, 0.06, 0.04],
        [-0.33, 0.36, 0.30],
        [-0.26, 0.68, 0.28],
        [-0.16, 0.88, 0.08]
      ],
      r * 1.03,
      12,
      7
    ),
    makePlumpYarnArc(
      [
        [0.08, 0.06, 0.04],
        [0.31, 0.38, 0.31],
        [0.32, 0.68, 0.27],
        [0.22, 0.88, 0.08]
      ],
      r * 1.03,
      12,
      7
    ),
    makePlumpYarnArc(
      [
        [-0.46, 0.79, 0.06],
        [0.02, 0.78, 0.25],
        [0.48, 0.79, 0.06]
      ],
      r * 0.86,
      9,
      6
    ),
    makePlumpYarnArc(
      [
        [-0.48, 0.46, -0.14],
        [0.0, 0.50, -0.25],
        [0.48, 0.46, -0.14]
      ],
      r * 1.02,
      9,
      6
    ),
    ...buildTopBraidArcs(r * 0.94, 0.94)
  ]);
}

/** Half Double Crochet (T / 中长针, true physical H = 1.46) */
function buildHdcGeometry(): THREE.BufferGeometry {
  const r = 0.225;
  const H = 1.46;
  return mergeStrands([
    makePlumpYarnArc(
      [
        [-0.16, 0.06, 0.04],
        [-0.26, H * 0.36, 0.22],
        [-0.22, H * 0.72, 0.20],
        [-0.14, H * 0.92, 0.06]
      ],
      r * 1.02,
      12,
      7
    ),
    makePlumpYarnArc(
      [
        [0.16, 0.06, 0.04],
        [0.26, H * 0.36, 0.22],
        [0.22, H * 0.72, 0.20],
        [0.14, H * 0.92, 0.06]
      ],
      r * 1.02,
      12,
      7
    ),
    makePlumpYarnArc(
      [
        [-0.42, H * 0.36, 0.02],
        [0.0, H * 0.52, 0.32],
        [0.42, H * 0.68, 0.02]
      ],
      r * 0.96,
      10,
      7
    ),
    makePlumpYarnArc(
      [
        [-0.50, H * 0.74, -0.14],
        [0.0, H * 0.78, -0.26],
        [0.50, H * 0.74, -0.14]
      ],
      r * 0.95,
      9,
      6
    ),
    ...buildTopBraidArcs(r * 0.95, H - 0.06)
  ]);
}

/**
 * Double Crochet (F / 长针, true physical H = 1.92):
 * ONE solid, plump, tightly twisted wool column (zero hollow ladder window inside a stitch!)
 * wrapped softly with 2 diagonal yarn-over strands + neat top braid.
 */
function buildDcGeometry(): THREE.BufferGeometry {
  const r = 0.245;
  const H = 1.92;
  return mergeStrands([
    // Solid chunky twisted center wool column (two closely braided strands with zero center gap)
    makePlumpYarnArc(
      [
        [-0.10, 0.04, 0.02],
        [-0.14, H * 0.32, 0.14],
        [0.08, H * 0.62, 0.15],
        [-0.08, H * 0.92, 0.04]
      ],
      r * 1.08,
      11,
      7
    ),
    makePlumpYarnArc(
      [
        [0.10, 0.04, -0.02],
        [0.14, H * 0.34, 0.08],
        [-0.08, H * 0.64, 0.10],
        [0.08, H * 0.92, -0.02]
      ],
      r * 1.06,
      11,
      7
    ),
    // Two soft diagonal yarn-over wraps hugging tightly around the chunky column
    makePlumpYarnArc(
      [
        [-0.32, H * 0.26, -0.02],
        [0.0, H * 0.35, 0.26],
        [0.32, H * 0.44, -0.02]
      ],
      r * 0.88,
      8,
      6
    ),
    makePlumpYarnArc(
      [
        [-0.32, H * 0.56, -0.02],
        [0.0, H * 0.65, 0.26],
        [0.32, H * 0.74, -0.02]
      ],
      r * 0.88,
      8,
      6
    ),
    ...buildTopBraidArcs(r * 0.86, H - 0.05)
  ]);
}

/**
 * Front-Post Double Crochet (FPDC / 外钩长针, true compact waffle pitch H = 1.18):
 * Physically hooks DOWN around the mid-waist of the parent post (y = -0.34 -> 1.18!)
 * forming ONE continuous, unbroken, plush vertical wool rib protruding forward at z = +0.34
 * with NO bulky horizontal ridge interrupting the vertical column!
 */
function buildFpdcGeometry(): THREE.BufferGeometry {
  const r = 0.27;
  const H = 1.18;
  return mergeStrands([
    // Lower front-wrap embracing the parent post's waist below (eliminates horizontal seams!)
    makePlumpYarnArc(
      [
        [-0.24, -0.26, 0.02],
        [0.0, -0.32, 0.38],
        [0.24, -0.26, 0.02]
      ],
      r * 0.96,
      8,
      6
    ),
    // Continuous chunky braided vertical rib rising cleanly proud on the front face (+Z)
    makePlumpYarnArc(
      [
        [-0.11, -0.24, 0.24],
        [-0.14, H * 0.25, 0.38],
        [0.08, H * 0.68, 0.38],
        [-0.06, H * 1.02, 0.24]
      ],
      r * 1.12,
      11,
      7
    ),
    makePlumpYarnArc(
      [
        [0.11, -0.24, 0.20],
        [0.14, H * 0.28, 0.34],
        [-0.08, H * 0.70, 0.34],
        [0.06, H * 1.02, 0.20]
      ],
      r * 1.10,
      11,
      7
    ),
    // Compact rear backing connecting cleanly into the recessed pocket edges
    makePlumpYarnArc(
      [
        [-0.36, H * 0.45, -0.06],
        [0.0, H * 0.48, -0.14],
        [0.36, H * 0.45, -0.06]
      ],
      r * 0.85,
      7,
      6
    )
  ]);
}

/**
 * Back-Post Double Crochet (BPDC / 内钩长针, true compact waffle pitch H = 1.18):
 * Hooks from the BACK around the parent post -> recesses the vertical post deep behind
 * (z = -0.24) to carve the genuine dark-shadowed square waffle pit, while popping ONLY
 * ONE crisp horizontal top-V braid bar forward (z = +0.34, flush with the vertical ribs!)
 * to form the iconic '#' waffle grid!
 */
function buildBpdcGeometry(): THREE.BufferGeometry {
  const r = 0.245;
  const H = 1.18;
  return mergeStrands([
    // ONE crisp horizontal braided ridge (the exposed unused top V-loop of R6's 2F!) flush with vertical ribs
    makePlumpYarnArc(
      [
        [-0.56, 0.04, 0.22],
        [-0.18, 0.08, 0.38],
        [0.18, 0.08, 0.38],
        [0.56, 0.04, 0.22]
      ],
      r * 1.04,
      9,
      7
    ),
    // Recessed solid back post forming the dark deep floor of the square waffle pocket!
    makePlumpYarnArc(
      [
        [-0.12, 0.02, -0.22],
        [-0.14, H * 0.50, -0.28],
        [0.06, H * 0.96, -0.14]
      ],
      r * 1.04,
      9,
      7
    ),
    makePlumpYarnArc(
      [
        [0.12, 0.02, -0.22],
        [0.14, H * 0.50, -0.28],
        [-0.06, H * 0.96, -0.14]
      ],
      r * 1.02,
      9,
      7
    ),
    // Soft rear top braid tucked inside the recessed plane (no giant forward bump!)
    makePlumpYarnArc(
      [
        [-0.50, H * 0.94, -0.10],
        [0.0, H * 0.98, -0.20],
        [0.50, H * 0.94, -0.10]
      ],
      r * 0.88,
      8,
      6
    )
  ]);
}

/** Treble Crochet (E / 长长针, true physical H = 2.55) */
function buildTrGeometry(): THREE.BufferGeometry {
  const r = 0.22;
  const H = 2.55;
  return mergeStrands([
    makePlumpYarnArc(
      [
        [-0.16, 0.08, 0.04],
        [-0.22, H * 0.35, 0.18],
        [-0.18, H * 0.68, 0.18],
        [-0.14, H * 0.94, 0.04]
      ],
      r * 0.98,
      12,
      7
    ),
    makePlumpYarnArc(
      [
        [0.16, 0.08, -0.02],
        [0.22, H * 0.35, 0.14],
        [0.18, H * 0.68, 0.14],
        [0.14, H * 0.94, -0.02]
      ],
      r * 0.98,
      12,
      7
    ),
    ...[0.24, 0.49, 0.74].map((frac) =>
      makePlumpYarnArc(
        [
          [-0.36, H * frac - 0.08, -0.04],
          [0.0, H * frac + 0.04, 0.28],
          [0.36, H * frac + 0.14, -0.04]
        ],
        r * 0.90,
        8,
        6
      )
    ),
    ...buildTopBraidArcs(r * 0.94, H - 0.06)
  ]);
}

/** Puff / Bobble Cluster Stitch (枣形针 / PUFF / PUFFA, true physical H = 1.44):
 * Three plump bowed cotton strands pinched together at base & crown into a tactile raised berry puff! */
function buildPuffGeometry(): THREE.BufferGeometry {
  const r = 0.235;
  const H = 1.44;
  return mergeStrands([
    // Center raised plump puff belly
    makePlumpYarnArc(
      [
        [0.0, 0.06, 0.04],
        [0.0, H * 0.45, 0.44],
        [0.0, H * 0.72, 0.36],
        [0.0, H * 0.94, 0.06]
      ],
      r * 1.08,
      11,
      7
    ),
    // Left bowed petal strand
    makePlumpYarnArc(
      [
        [-0.08, 0.06, 0.02],
        [-0.36, H * 0.44, 0.30],
        [-0.28, H * 0.72, 0.24],
        [-0.08, H * 0.94, 0.05]
      ],
      r * 1.02,
      11,
      7
    ),
    // Right bowed petal strand
    makePlumpYarnArc(
      [
        [0.08, 0.06, 0.02],
        [0.36, H * 0.44, 0.30],
        [0.28, H * 0.72, 0.24],
        [0.08, H * 0.94, 0.05]
      ],
      r * 1.02,
      11,
      7
    ),
    // Rear backing cushion
    makePlumpYarnArc(
      [
        [-0.32, H * 0.46, -0.14],
        [0.0, H * 0.50, -0.22],
        [0.32, H * 0.46, -0.14]
      ],
      r * 0.94,
      8,
      6
    ),
    ...buildTopBraidArcs(r * 0.92, H - 0.06)
  ]);
}

/** Chain / Slip Stitch (CH / SL, true physical H = 0.55) */
function buildChainGeometry(): THREE.BufferGeometry {
  const r = 0.19;
  return mergeStrands([
    ...buildTopBraidArcs(r, 0.34),
    makePlumpYarnArc(
      [
        [-0.46, 0.26, 0.0],
        [0.0, 0.18, -0.18],
        [0.46, 0.26, 0.0]
      ],
      r * 0.86,
      8,
      6
    )
  ]);
}

export interface StitchThickness {
  inner: number;
  outer: number;
  total: number;
}

export function measureGeometryThickness(geom: THREE.BufferGeometry): StitchThickness {
  if (!geom.boundingBox) {
    geom.computeBoundingBox();
  }
  const bb = geom.boundingBox;
  if (!bb) {
    return { inner: 0, outer: 0.05, total: 0.05 };
  }
  const inner = Math.max(0, -bb.min.z);
  const outer = Math.max(0.05, bb.max.z);
  return {
    inner,
    outer,
    total: inner + outer
  };
}

export interface StitchGeometryLibrary {
  getGeometry: (archetype: StitchArchetype, yarnStyle: YarnStyle) => THREE.BufferGeometry;
  getMeasuredThickness: (archetype: StitchArchetype, yarnStyle: YarnStyle) => StitchThickness;
  dispose: () => void;
}

export function createStitchGeometryLibrary(): StitchGeometryLibrary {
  const map: Record<string, THREE.BufferGeometry> = {
    sc_yu: buildScYuGeometry(),
    sc_yo: buildScYoGeometry(),
    hdc: buildHdcGeometry(),
    dc: buildDcGeometry(),
    fpdc: buildFpdcGeometry(),
    bpdc: buildBpdcGeometry(),
    tr: buildTrGeometry(),
    puff: buildPuffGeometry(),
    sl: buildChainGeometry(),
    ch: buildChainGeometry()
  };
  const thicknessCache: Record<string, StitchThickness> = {};

  const resolveKey = (archetype: StitchArchetype, yarnStyle: YarnStyle): string => {
    if (archetype === "sc") {
      return yarnStyle === "yu" ? "sc_yu" : "sc_yo";
    }
    return map[archetype] ? archetype : "sc_yu";
  };

  return {
    getGeometry(archetype: StitchArchetype, yarnStyle: YarnStyle): THREE.BufferGeometry {
      return map[resolveKey(archetype, yarnStyle)];
    },
    getMeasuredThickness(archetype: StitchArchetype, yarnStyle: YarnStyle): StitchThickness {
      const key = resolveKey(archetype, yarnStyle);
      let cached = thicknessCache[key];
      if (!cached) {
        cached = Object.freeze(measureGeometryThickness(map[key]));
        thicknessCache[key] = cached;
      }
      return cached;
    },
    dispose() {
      for (const g of Object.values(map)) g.dispose();
    }
  };
}
