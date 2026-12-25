/**
 * 1D Segment-to-Segment Capsule Collision ("把体碰撞简化成线的计算").
 *
 * Uses a zero-allocation flat Int32Array spatial hash table + Christer Ericson's
 * Real-Time Collision Detection §5.1.9 clamped segment-segment distance solver
 * for 60 FPS Web Worker simulation on mobile & older laptops.
 */

export interface SegmentClosestResult {
  s: number;
  t: number;
  dx: number;
  dy: number;
  dz: number;
  distSq: number;
}

export interface YarnCapsule {
  a: number;
  b: number;
  round: number;
}

const EPS = 1e-8;
const HASH_SIZE = 4096; // Power of 2 for bitmasking
const HASH_MASK = HASH_SIZE - 1;

const cellHead = new Int32Array(HASH_SIZE);
let nextEntry = new Int32Array(2048);
let capCellX = new Int32Array(2048);
let capCellY = new Int32Array(2048);
let capCellZ = new Int32Array(2048);

function hashCell(gx: number, gy: number, gz: number): number {
  return ((Math.imul(gx, 73856093) ^ Math.imul(gy, 19349663) ^ Math.imul(gz, 83492791)) & HASH_MASK);
}

export function closestPointsBetweenSegments(
  ax: number, ay: number, az: number,
  bx: number, by: number, bz: number,
  cx: number, cy: number, cz: number,
  dx: number, dy: number, dz: number,
  out: SegmentClosestResult
): SegmentClosestResult {
  const d1x = bx - ax, d1y = by - ay, d1z = bz - az;
  const d2x = dx - cx, d2y = dy - cy, d2z = dz - cz;
  const rx = ax - cx, ry = ay - cy, rz = az - cz;

  const a = d1x * d1x + d1y * d1y + d1z * d1z;
  const e = d2x * d2x + d2y * d2y + d2z * d2z;
  const f = d2x * rx + d2y * ry + d2z * rz;

  let s = 0;
  let t = 0;

  if (a <= EPS && e <= EPS) {
    s = 0;
    t = 0;
  } else if (a <= EPS) {
    s = 0;
    t = Math.max(0, Math.min(1, f / e));
  } else {
    const c = d1x * rx + d1y * ry + d1z * rz;
    if (e <= EPS) {
      t = 0;
      s = Math.max(0, Math.min(1, -c / a));
    } else {
      const b = d1x * d2x + d1y * d2y + d1z * d2z;
      const denom = a * e - b * b;

      if (denom > EPS) {
        s = Math.max(0, Math.min(1, (b * f - c * e) / denom));
      } else {
        s = 0;
      }

      t = (b * s + f) / e;
      if (t < 0) {
        t = 0;
        s = Math.max(0, Math.min(1, -c / a));
      } else if (t > 1) {
        t = 1;
        s = Math.max(0, Math.min(1, (b - c) / a));
      }
    }
  }

  const px = ax + d1x * s;
  const py = ay + d1y * s;
  const pz = az + d1z * s;
  const qx = cx + d2x * t;
  const qy = cy + d2y * t;
  const qz = cz + d2z * t;

  const diffX = qx - px;
  const diffY = qy - py;
  const diffZ = qz - pz;

  out.s = s;
  out.t = t;
  out.dx = diffX;
  out.dy = diffY;
  out.dz = diffZ;
  out.distSq = diffX * diffX + diffY * diffY + diffZ * diffZ;
  return out;
}

const SCRATCH: SegmentClosestResult = { s: 0, t: 0, dx: 0, dy: 0, dz: 0, distSq: 0 };

/**
 * Zero-allocation spatial-hashed 1D capsule-to-capsule XPBD contact solver.
 */
export function resolveYarnCapsuleCollisions(
  pos: Float32Array,
  capsules: YarnCapsule[],
  activeRoundLimit: number,
  diameter: number,
  stiffness = 0.28
): number {
  const nCaps = capsules.length;
  if (nCaps < 2 || diameter <= 1e-4) return 0;

  if (nextEntry.length < nCaps) {
    const nextCap = Math.max(nCaps, nextEntry.length * 2);
    nextEntry = new Int32Array(nextCap);
    capCellX = new Int32Array(nextCap);
    capCellY = new Int32Array(nextCap);
    capCellZ = new Int32Array(nextCap);
  }

  cellHead.fill(-1);

  const cellSize = Math.max(0.65, diameter * 1.18);
  const invCell = 1 / cellSize;

  for (let i = 0; i < nCaps; i++) {
    const cap = capsules[i];
    if (cap.round >= activeRoundLimit) continue;
    const oa = cap.a * 3;
    const ob = cap.b * 3;
    const gx = Math.floor(0.5 * (pos[oa] + pos[ob]) * invCell);
    const gy = Math.floor(0.5 * (pos[oa + 1] + pos[ob + 1]) * invCell);
    const gz = Math.floor(0.5 * (pos[oa + 2] + pos[ob + 2]) * invCell);
    capCellX[i] = gx;
    capCellY[i] = gy;
    capCellZ[i] = gz;
    const h = hashCell(gx, gy, gz);
    nextEntry[i] = cellHead[h];
    cellHead[h] = i;
  }

  const diamSq = diameter * diameter;
  let contacts = 0;

  for (let i = 0; i < nCaps; i++) {
    const capI = capsules[i];
    if (capI.round >= activeRoundLimit) continue;
    const ia = capI.a;
    const ib = capI.b;
    const oa = ia * 3;
    const ob = ib * 3;
    const gx = capCellX[i];
    const gy = capCellY[i];
    const gz = capCellZ[i];

    for (let ox = -1; ox <= 1; ox++) {
      for (let oy = -1; oy <= 1; oy++) {
        for (let oz = -1; oz <= 1; oz++) {
          let j = cellHead[hashCell(gx + ox, gy + oy, gz + oz)];
          while (j !== -1) {
            if (j > i) {
              const capJ = capsules[j];
              const ic = capJ.a;
              const id = capJ.b;

              if (ia !== ic && ia !== id && ib !== ic && ib !== id) {
                const oc = ic * 3;
                const od = id * 3;

                closestPointsBetweenSegments(
                  pos[oa], pos[oa + 1], pos[oa + 2],
                  pos[ob], pos[ob + 1], pos[ob + 2],
                  pos[oc], pos[oc + 1], pos[oc + 2],
                  pos[od], pos[od + 1], pos[od + 2],
                  SCRATCH
                );

                if (SCRATCH.distSq < diamSq && SCRATCH.distSq > 1e-10) {
                  const dist = Math.sqrt(SCRATCH.distSq);
                  const pen = (diameter - dist) * stiffness;
                  const nx = SCRATCH.dx / dist;
                  const ny = SCRATCH.dy / dist;
                  const nz = SCRATCH.dz / dist;

                  const s = SCRATCH.s;
                  const t = SCRATCH.t;
                  const wA = 1 - s;
                  const wB = s;
                  const wC = 1 - t;
                  const wD = t;
                  const scale = pen / Math.max(0.25, wA * wA + wB * wB + wC * wC + wD * wD);

                  pos[oa] -= nx * scale * wA;
                  pos[oa + 1] -= ny * scale * wA;
                  pos[oa + 2] -= nz * scale * wA;

                  pos[ob] -= nx * scale * wB;
                  pos[ob + 1] -= ny * scale * wB;
                  pos[ob + 2] -= nz * scale * wB;

                  pos[oc] += nx * scale * wC;
                  pos[oc + 1] += ny * scale * wC;
                  pos[oc + 2] += nz * scale * wC;

                  pos[od] += nx * scale * wD;
                  pos[od + 1] += ny * scale * wD;
                  pos[od + 2] += nz * scale * wD;

                  contacts++;
                }
              }
            }
            j = nextEntry[j];
          }
        }
      }
    }
  }

  return contacts;
}
