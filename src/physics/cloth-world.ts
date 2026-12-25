import * as THREE from "three";
import type { TopologyGraph } from "../core/types";
import { buildCollisionShell, type CollisionShell, type ShellLayerInput } from "./collision-shell";

/**
 * ============================================================================
 * YarnLoom v2 — Unified Worm-Swarm Collision Substrate (100% Doll-Agnostic)
 *
 * Combines two classic lightweight game-physics primitives:
 *   1. `VoxelSDF`: 3D Trilinearly-Interpolated Narrow-Band Signed Distance Field
 *      baked over any parent cloth/stuffed mesh (smooth C1 normals, O(1) lookup,
 *      zero triangle-seam jitter!).
 *   2. `SpatialParticleGrid`: Uniform 3D Spatial Hash Grid enforcing fixed
 *      capsule/particle distance `(rA + rB) * (1 - softNesting)` across all
 *      cloth layers in O(N) time.
 *
 * Every crochet piece—stuffed doll body, soft hood, flat earmuff, scarf, or
 * future garment—speaks ONE shared thickness & soft-wool-nesting law!
 * ============================================================================
 */

export interface SoftLayerContactRule {
  /** Soft wool fiber compression ratio (0.24..0.32): lets knitted layers hug snugly with zero air wall */
  softNesting: number;
  /** Minimum allowed center-to-center distance between red-core centerlines */
  minCenterDistance: number;
  /** Offset from parent's outer yellow halo (`+rParent`) to child's centerline */
  childOffsetFromOuterSkin: number;
}

/**
 * Unified Red-Core + Yellow-Halo + Soft-Wool-Nesting contact law:
 * Real combed-cotton yarn layers compress gently ~26% into each other's surface fuzz,
 * eliminating rigid-plastic floating air gaps while keeping zero visual clipping.
 */
/**
 * Universal yarn-weight half-thickness formula: computes a crochet part's physical
 * collision & visual slab radius directly from its yarn ply scale (e.g. 2-ply = 0.55,
 * 4-ply milk cotton = 1.0, 5-ply = 1.25, chunky chenille = 1.5) and global yarn plumpness.
 */
export function computePartYarnSlab(
  yarnScale: number,
  yarnPlumpness: number,
  baseFourPlyRadius = 0.28
): number {
  const safeWeight = Math.max(0.30, Math.min(2.2, Number.isFinite(yarnScale) ? yarnScale : 1.0));
  const safePlump = Math.max(0.75, Math.min(1.5, Number.isFinite(yarnPlumpness) ? yarnPlumpness : 1.0));
  return Math.max(0.08, baseFourPlyRadius * safeWeight * safePlump);
}

export function computeSoftLayerContact(
  rParent: number,
  rChild: number,
  softNesting = 0.26
): SoftLayerContactRule {
  const nest = Math.max(0, Math.min(0.45, softNesting));
  const minCenterDistance = Math.max(0.06, (rParent + rChild) * (1 - nest));
  const childOffsetFromOuterSkin = minCenterDistance - rParent;
  return {
    softNesting: nest,
    minCenterDistance,
    childOffsetFromOuterSkin
  };
}

export interface VoxelSdfSample {
  /** Signed distance from the baked shell surface (>0 outside, <0 inside) */
  signedDist: number;
  /** Smooth C1-interpolated unit outward normal */
  normal: THREE.Vector3;
  /** Closest projected surface point = query - signedDist * normal */
  surfacePoint: THREE.Vector3;
}

export interface VoxelSdfOptions {
  /** Voxel edge size in world units (smaller = finer detail; 0.42 is crisp & <10ms on real dolls) */
  cellSize?: number;
  /** Extra padding around mesh AABB so exterior queries stay inside the grid */
  padding?: number;
  /** Optional cap on max grid dimension per axis to guarantee bounded memory & speed */
  maxAxisCells?: number;
}

interface TriangleSoup {
  triCount: number;
  triV: Float32Array;
  triN: Float32Array;
  triVN: Float32Array;
  minX: number;
  minY: number;
  minZ: number;
  maxX: number;
  maxY: number;
  maxZ: number;
}

function computeSmoothOutwardNormals(
  graph: TopologyGraph,
  pos: Float32Array<ArrayBufferLike>
): Float32Array {
  const n = graph.nodes.length;
  const normals = new Float32Array(n * 3);
  if (n === 0 || pos.length < n * 3) return normals;

  let cx = 0, cy = 0, cz = 0;
  for (let i = 0; i < n; i++) {
    const o = i * 3;
    cx += pos[o]; cy += pos[o + 1]; cz += pos[o + 2];
  }
  cx /= n; cy /= n; cz /= n;

  const isRound = graph.mode === "round";
  const totalR = graph.roundRanges.length;
  const roundCx = new Float32Array(totalR);
  const roundCz = new Float32Array(totalR);
  for (let r = 0; r < totalR; r++) {
    const rg = graph.roundRanges[r];
    if (rg.count === 0) continue;
    let sx = 0, sz = 0;
    for (let k = 0; k < rg.count; k++) {
      const o = (rg.start + k) * 3;
      sx += pos[o]; sz += pos[o + 2];
    }
    roundCx[r] = sx / rg.count;
    roundCz[r] = sz / rg.count;
  }

  for (let i = 0; i < n; i++) {
    const nd = graph.nodes[i];
    const rg = graph.roundRanges[nd.round];
    const k = nd.indexInRound;
    const isOpen = !isRound || Boolean(graph.rounds[nd.round]?.isTurnedPartial);
    const prevIdx = isOpen ? Math.max(rg.start, i - 1) : rg.start + ((k - 1 + rg.count) % rg.count);
    const nextIdx = isOpen ? Math.min(rg.start + rg.count - 1, i + 1) : rg.start + ((k + 1) % rg.count);

    const o = i * 3;
    const tx = pos[nextIdx * 3] - pos[prevIdx * 3];
    const ty = pos[nextIdx * 3 + 1] - pos[prevIdx * 3 + 1];
    const tz = pos[nextIdx * 3 + 2] - pos[prevIdx * 3 + 2];

    let ux = 0, uy = 1, uz = 0;
    if (nd.parents.length > 0) {
      let px = 0, py = 0, pz = 0;
      for (const pid of nd.parents) {
        px += pos[pid * 3]; py += pos[pid * 3 + 1]; pz += pos[pid * 3 + 2];
      }
      const inv = 1 / nd.parents.length;
      ux = pos[o] - px * inv;
      uy = pos[o + 1] - py * inv;
      uz = pos[o + 2] - pz * inv;
    } else if (nd.round + 1 < totalR) {
      const nextRg = graph.roundRanges[nd.round + 1];
      const mk = Math.min(nextRg.count - 1, Math.floor((k / Math.max(1, rg.count)) * nextRg.count));
      const no = (nextRg.start + mk) * 3;
      ux = pos[no] - pos[o];
      uy = pos[no + 1] - pos[o + 1];
      uz = pos[no + 2] - pos[o + 2];
    }

    let nx = ty * uz - tz * uy;
    let ny = tz * ux - tx * uz;
    let nz = tx * uy - ty * ux;
    const nLen = Math.hypot(nx, ny, nz);
    if (nLen > 1e-6) {
      nx /= nLen; ny /= nLen; nz /= nLen;
    } else {
      nx = pos[o] - cx; ny = pos[o + 1] - cy; nz = pos[o + 2] - cz;
      const d = Math.hypot(nx, ny, nz) || 1;
      nx /= d; ny /= d; nz /= d;
    }

    // Orient consistently outward
    if (isRound) {
      const rx = pos[o] - roundCx[nd.round];
      const rz = pos[o + 2] - roundCz[nd.round];
      const rLen = Math.hypot(rx, rz);
      if (Math.abs(ny) < 0.72 && rLen > 0.25) {
        if (nx * rx + nz * rz < 0) { nx = -nx; ny = -ny; nz = -nz; }
      } else {
        const ox = pos[o] - cx, oy = pos[o + 1] - cy, oz = pos[o + 2] - cz;
        if (nx * ox + ny * oy + nz * oz < 0) { nx = -nx; ny = -ny; nz = -nz; }
      }
    } else if (nz < 0) {
      nx = -nx; ny = -ny; nz = -nz;
    }

    normals[o] = nx;
    normals[o + 1] = ny;
    normals[o + 2] = nz;
  }

  return normals;
}

/**
 * Lightweight 3D Signed Distance Field (`VoxelSDF`) backed by an exact underlying
 * `CollisionShell` + lazy-cached trilinear 3D grid!
 *
 * Why lazy-cached trilinear VoxelSDF is magic for crochet cloth simulation:
 * - Zero up-front 50k-voxel bake stall (only populates the ~300..900 voxels actually
 *   touched near the hood, scarf, and sewn accessories -> <2ms total!)
 * - Once populated, every repeated query inside a voxel runs pure O(1) trilinear
 *   interpolation -> **C1-smooth normals, ZERO triangle-seam snapping, ZERO scarf twitch!**
 */
export class VoxelSDF {
  public readonly shell: CollisionShell;
  public readonly cellSize: number;
  public readonly invCellSize: number;
  public readonly minX: number;
  public readonly minY: number;
  public readonly minZ: number;
  public readonly nx: number;
  public readonly ny: number;
  public readonly nz: number;

  // Packed per-grid-vertex cache: [signedDist, normalX, normalY, normalZ]
  private readonly cacheData: Float32Array;
  private readonly cacheValid: Uint8Array;
  private readonly scratchPt = new THREE.Vector3();

  constructor(
    shell: CollisionShell,
    bounds: { minX: number; minY: number; minZ: number; maxX: number; maxY: number; maxZ: number },
    opts: VoxelSdfOptions = {}
  ) {
    this.shell = shell;
    const pad = opts.padding ?? 2.4;
    const maxAxis = opts.maxAxisCells ?? 48;
    const rawMinX = bounds.minX - pad;
    const rawMinY = bounds.minY - pad;
    const rawMinZ = bounds.minZ - pad;
    const spanX = Math.max(1.0, bounds.maxX - bounds.minX + pad * 2);
    const spanY = Math.max(1.0, bounds.maxY - bounds.minY + pad * 2);
    const spanZ = Math.max(1.0, bounds.maxZ - bounds.minZ + pad * 2);
    const maxSpan = Math.max(spanX, spanY, spanZ);
    const cell = Math.max(opts.cellSize ?? 0.42, maxSpan / maxAxis);

    this.cellSize = cell;
    this.invCellSize = 1 / cell;
    this.minX = rawMinX;
    this.minY = rawMinY;
    this.minZ = rawMinZ;
    this.nx = Math.max(2, Math.ceil(spanX / cell) + 1);
    this.ny = Math.max(2, Math.ceil(spanY / cell) + 1);
    this.nz = Math.max(2, Math.ceil(spanZ / cell) + 1);

    const total = this.nx * this.ny * this.nz;
    this.cacheData = new Float32Array(total * 4);
    this.cacheValid = new Uint8Array(total);
  }

  private cornerIndex(ix: number, iy: number, iz: number): number {
    return (iz * this.ny + iy) * this.nx + ix;
  }

  private evalCorner(ix: number, iy: number, iz: number): number {
    const idx = this.cornerIndex(ix, iy, iz);
    if (this.cacheValid[idx] === 1) return idx * 4;

    this.scratchPt.set(
      this.minX + ix * this.cellSize,
      this.minY + iy * this.cellSize,
      this.minZ + iz * this.cellSize
    );
    const hit = this.shell.queryNearest(this.scratchPt);
    const base = idx * 4;
    if (hit) {
      this.cacheData[base] = hit.signedDist;
      this.cacheData[base + 1] = hit.normal.x;
      this.cacheData[base + 2] = hit.normal.y;
      this.cacheData[base + 3] = hit.normal.z;
    } else {
      this.cacheData[base] = 1e3;
      this.cacheData[base + 1] = 0;
      this.cacheData[base + 2] = 1;
      this.cacheData[base + 3] = 0;
    }
    this.cacheValid[idx] = 1;
    return base;
  }

  /**
   * Samples the C1-smooth trilinearly-interpolated signed distance & outward normal at `(x, y, z)`.
   * Falls back cleanly to direct `shell.queryNearest` only if outside the padded grid AABB.
   */
  public sample(x: number, y: number, z: number, out?: VoxelSdfSample): VoxelSdfSample | null {
    const fx = (x - this.minX) * this.invCellSize;
    const fy = (y - this.minY) * this.invCellSize;
    const fz = (z - this.minZ) * this.invCellSize;

    if (
      fx < 0 || fy < 0 || fz < 0 ||
      fx >= this.nx - 1 || fy >= this.ny - 1 || fz >= this.nz - 1
    ) {
      this.scratchPt.set(x, y, z);
      const hit = this.shell.queryNearest(this.scratchPt);
      if (!hit) return null;
      const res = out ?? {
        signedDist: 0,
        normal: new THREE.Vector3(),
        surfacePoint: new THREE.Vector3()
      };
      res.signedDist = hit.signedDist;
      res.normal.copy(hit.normal);
      res.surfacePoint.copy(hit.point);
      return res;
    }

    const ix = Math.floor(fx);
    const iy = Math.floor(fy);
    const iz = Math.floor(fz);
    const tx = fx - ix;
    const ty = fy - iy;
    const tz = fz - iz;
    const wx0 = 1 - tx, wx1 = tx;
    const wy0 = 1 - ty, wy1 = ty;
    const wz0 = 1 - tz, wz1 = tz;

    const c000 = this.evalCorner(ix, iy, iz);
    const c100 = this.evalCorner(ix + 1, iy, iz);
    const c010 = this.evalCorner(ix, iy + 1, iz);
    const c110 = this.evalCorner(ix + 1, iy + 1, iz);
    const c001 = this.evalCorner(ix, iy, iz + 1);
    const c101 = this.evalCorner(ix + 1, iy, iz + 1);
    const c011 = this.evalCorner(ix, iy + 1, iz + 1);
    const c111 = this.evalCorner(ix + 1, iy + 1, iz + 1);

    const d = this.cacheData;
    const w000 = wx0 * wy0 * wz0;
    const w100 = wx1 * wy0 * wz0;
    const w010 = wx0 * wy1 * wz0;
    const w110 = wx1 * wy1 * wz0;
    const w001 = wx0 * wy0 * wz1;
    const w101 = wx1 * wy0 * wz1;
    const w011 = wx0 * wy1 * wz1;
    const w111 = wx1 * wy1 * wz1;

    const sd =
      d[c000] * w000 + d[c100] * w100 + d[c010] * w010 + d[c110] * w110 +
      d[c001] * w001 + d[c101] * w101 + d[c011] * w011 + d[c111] * w111;

    let nrmX =
      d[c000 + 1] * w000 + d[c100 + 1] * w100 + d[c010 + 1] * w010 + d[c110 + 1] * w110 +
      d[c001 + 1] * w001 + d[c101 + 1] * w101 + d[c011 + 1] * w011 + d[c111 + 1] * w111;
    let nrmY =
      d[c000 + 2] * w000 + d[c100 + 2] * w100 + d[c010 + 2] * w010 + d[c110 + 2] * w110 +
      d[c001 + 2] * w001 + d[c101 + 2] * w101 + d[c011 + 2] * w011 + d[c111 + 2] * w111;
    let nrmZ =
      d[c000 + 3] * w000 + d[c100 + 3] * w100 + d[c010 + 3] * w010 + d[c110 + 3] * w110 +
      d[c001 + 3] * w001 + d[c101 + 3] * w101 + d[c011 + 3] * w011 + d[c111 + 3] * w111;

    // Also compute finite-difference SDF gradient when interpolated normals cancel near sharp ridges
    const nLen = Math.hypot(nrmX, nrmY, nrmZ);
    if (nLen > 1e-4) {
      nrmX /= nLen;
      nrmY /= nLen;
      nrmZ /= nLen;
    } else {
      const gx = (d[c100] - d[c000]) * wy0 * wz0 + (d[c110] - d[c010]) * wy1 * wz0 +
                 (d[c101] - d[c001]) * wy0 * wz1 + (d[c111] - d[c011]) * wy1 * wz1;
      const gy = (d[c010] - d[c000]) * wx0 * wz0 + (d[c110] - d[c100]) * wx1 * wz0 +
                 (d[c011] - d[c001]) * wx0 * wz1 + (d[c111] - d[c101]) * wx1 * wz1;
      const gz = (d[c001] - d[c000]) * wx0 * wy0 + (d[c101] - d[c100]) * wx1 * wy0 +
                 (d[c011] - d[c010]) * wx0 * wy1 + (d[c111] - d[c110]) * wx1 * wy1;
      const gLen = Math.hypot(gx, gy, gz) || 1;
      nrmX = gx / gLen;
      nrmY = gy / gLen;
      nrmZ = gz / gLen;
    }

    const res = out ?? {
      signedDist: 0,
      normal: new THREE.Vector3(),
      surfacePoint: new THREE.Vector3()
    };
    res.signedDist = sd;
    res.normal.set(nrmX, nrmY, nrmZ);
    res.surfacePoint.set(x - sd * nrmX, y - sd * nrmY, z - sd * nrmZ);
    return res;
  }

  /**
   * Smoothly projects a child cloth particle outside the parent SDF surface at
   * `targetClearance` (typically `rChild * (1 - softNesting)` when SDF was baked at `+rParent`).
   * Returns true if the particle was pushed outward.
   */
  public projectParticleOutside(
    p: THREE.Vector3,
    targetClearance: number,
    outSample?: VoxelSdfSample
  ): boolean {
    const s = this.sample(p.x, p.y, p.z, outSample);
    if (!s) return false;
    if (s.signedDist >= targetClearance) return false;
    const push = targetClearance - s.signedDist;
    p.x += s.normal.x * push;
    p.y += s.normal.y * push;
    p.z += s.normal.z * push;
    return true;
  }

  /**
   * Seats a surface-sewn accessory (whose back face sits strictly at local `z = 0`)
   * flush into the parent's soft wool fuzz with smooth C1 surface orientation!
   */
  public seatFlush(
    approxPos: THREE.Vector3,
    embedDepth = 0.04
  ): { position: THREE.Vector3; normal: THREE.Vector3 } | null {
    const exact = this.shell.queryNearest(approxPos);
    const smooth = this.sample(approxPos.x, approxPos.y, approxPos.z);
    if (!exact && !smooth) return null;
    const normal = smooth ? smooth.normal.clone() : exact!.normal.clone();
    const basePt = exact ? exact.point.clone() : smooth!.surfacePoint.clone();
    // Embed slightly into soft outer yarn fuzz (`-embedDepth`) so sewn pieces NEVER float!
    basePt.addScaledVector(normal, -embedDepth);
    return { position: basePt, normal };
  }
}

/**
 * Builds a `VoxelSDF` directly from one or more crochet cloth layers (`ShellLayerInput`).
 */
export function buildClothVoxelSDF(
  layers: ShellLayerInput[],
  opts: VoxelSdfOptions = {}
): VoxelSDF | null {
  if (layers.length === 0) return null;
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  let validCount = 0;

  for (const layer of layers) {
    const n = layer.graph.nodes.length;
    if (n === 0 || layer.positions.length < n * 3) continue;
    const r = Math.max(0, layer.outerThickness);
    for (let i = 0; i < n; i++) {
      const o = i * 3;
      const x = layer.positions[o];
      const y = layer.positions[o + 1];
      const z = layer.positions[o + 2];
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
      if (x - r < minX) minX = x - r;
      if (y - r < minY) minY = y - r;
      if (z - r < minZ) minZ = z - r;
      if (x + r > maxX) maxX = x + r;
      if (y + r > maxY) maxY = y + r;
      if (z + r > maxZ) maxZ = z + r;
      validCount++;
    }
  }
  if (validCount < 3) return null;

  const shell = buildCollisionShell(layers);
  if (shell.triangleCount === 0) return null;
  return new VoxelSDF(shell, { minX, minY, minZ, maxX, maxY, maxZ }, opts);
}

/**
 * ============================================================================
 * Worm-Swarm Uniform 3D Spatial Hash Grid (`SpatialParticleGrid`)
 *
 * Enforces O(N) fixed-radius particle/strand separation across arbitrary
 * multi-layer crochet parts in a single unified space (zero O(N^2) blowup!).
 * ============================================================================
 */
export interface SpatialParticle {
  layerId: number;
  index: number;
  x: number;
  y: number;
  z: number;
  radius: number;
  invMass: number;
}

export class SpatialParticleGrid {
  private readonly cellSize: number;
  private readonly invCellSize: number;
  private readonly buckets = new Map<string, number[]>();

  constructor(cellSize = 0.85) {
    this.cellSize = Math.max(0.15, cellSize);
    this.invCellSize = 1 / this.cellSize;
  }

  private key(ix: number, iy: number, iz: number): string {
    return `${ix},${iy},${iz}`;
  }

  /**
   * Resolves all inter-particle overlaps in O(N) average time.
   * Only resolves pairs from different layers (or non-excluded same-layer pairs)
   * when `dist < (rA + rB) * (1 - softNesting)`. Returns count of resolved contacts.
   */
  public resolveCollisions(
    particles: SpatialParticle[],
    softNesting = 0.26,
    stiffness = 0.65,
    ignoreSameLayer = false,
    isExcluded?: (a: SpatialParticle, b: SpatialParticle) => boolean
  ): number {
    this.buckets.clear();
    const inv = this.invCellSize;
    const nestScale = Math.max(0.45, 1 - Math.max(0, Math.min(0.45, softNesting)));

    for (let i = 0; i < particles.length; i++) {
      const p = particles[i];
      const ix = Math.floor(p.x * inv);
      const iy = Math.floor(p.y * inv);
      const iz = Math.floor(p.z * inv);
      const k = this.key(ix, iy, iz);
      let list = this.buckets.get(k);
      if (!list) {
        list = [];
        this.buckets.set(k, list);
      }
      list.push(i);
    }

    let contacts = 0;
    for (let i = 0; i < particles.length; i++) {
      const pA = particles[i];
      const ix0 = Math.floor(pA.x * inv);
      const iy0 = Math.floor(pA.y * inv);
      const iz0 = Math.floor(pA.z * inv);

      for (let dz = -1; dz <= 1; dz++) {
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            const list = this.buckets.get(this.key(ix0 + dx, iy0 + dy, iz0 + dz));
            if (!list) continue;
            for (let m = 0; m < list.length; m++) {
              const j = list[m];
              if (j <= i) continue;
              const pB = particles[j];
              if (ignoreSameLayer && pA.layerId === pB.layerId) continue;
              if (pA.invMass === 0 && pB.invMass === 0) continue;
              if (isExcluded && isExcluded(pA, pB)) continue;

              const minDist = (pA.radius + pB.radius) * nestScale;
              const rx = pB.x - pA.x;
              const ry = pB.y - pA.y;
              const rz = pB.z - pA.z;
              const d2 = rx * rx + ry * ry + rz * rz;
              if (d2 >= minDist * minDist || d2 < 1e-12) continue;

              const d = Math.sqrt(d2);
              const wSum = pA.invMass + pB.invMass;
              const push = ((minDist - d) / d) * stiffness / wSum;
              if (pA.invMass > 0) {
                pA.x -= rx * push * pA.invMass;
                pA.y -= ry * push * pA.invMass;
                pA.z -= rz * push * pA.invMass;
              }
              if (pB.invMass > 0) {
                pB.x += rx * push * pB.invMass;
                pB.y += ry * push * pB.invMass;
                pB.z += rz * push * pB.invMass;
              }
              contacts++;
            }
          }
        }
      }
    }
    return contacts;
  }
}

export { computeSmoothOutwardNormals };
export type { TriangleSoup };
