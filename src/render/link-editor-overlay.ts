import * as THREE from "three";
import {
  buildLinkDerivedQuads,
  getPriorityLinkCandidateNodes
} from "../core/join-links";
import type { StitchLink, StitchLinkKind, TopologyGraph } from "../core/types";

export interface MagneticSnapHit {
  nodeId: number;
  screenDistPx: number;
  worldPos: THREE.Vector3;
}

export interface LinkEditorVisualState {
  links: readonly StitchLink[];
  pendingFromNode: number;
  hoverSnapNode: number;
  hoverLinkId: string | null;
  linkKind: StitchLinkKind;
  visualSpread: boolean;
  cursorWorldPos: THREE.Vector3 | null;
}

/**
 * Pure visual preview position helper: when `visualSpread` is enabled in Link Edit mode,
 * gently parts parallel branch tubes (e.g. twin bunny ears) horizontally ONLY for effortless
 * clicking/inspection — NEVER mutating real solver vertex positions!
 */
export function getLinkPreviewNodePosition(
  graph: TopologyGraph,
  positions: Float32Array<ArrayBufferLike>,
  nodeId: number,
  visualSpread: boolean,
  out: THREE.Vector3
): THREE.Vector3 {
  const o = nodeId * 3;
  out.set(positions[o] ?? 0, positions[o + 1] ?? 0, positions[o + 2] ?? 0);
  if (!visualSpread || !graph.hasBranchJoin) return out;
  const nd = graph.nodes[nodeId];
  const rd = nd ? graph.rounds[nd.round] : undefined;
  const br = rd?.branch;
  if (!br || br.branchId === "main") return out;

  if (br.branchSiblingCount === 2) {
    out.x += br.branchIndex === 0 ? -0.58 : 0.58;
  } else if (br.branchSiblingCount > 2) {
    const alpha = (br.branchIndex / br.branchSiblingCount) * Math.PI * 2;
    out.x += Math.cos(alpha) * 0.58;
    out.z -= Math.sin(alpha) * 0.58;
  }
  return out;
}

/**
 * C4D-style Screen-Space Magnetic Proximity Point Snap:
 * Snaps cursor smoothly onto the nearest stitch vertex within `snapRadiusPx` (default 28px)
 * WITHOUT ever moving or slamming 3D mesh vertices together!
 */
export function findMagneticSnapNode(
  graph: TopologyGraph,
  positions: Float32Array<ArrayBufferLike>,
  activeRoundLimit: number,
  camera: THREE.Camera,
  pointerNdcX: number,
  pointerNdcY: number,
  viewportW: number,
  viewportH: number,
  snapRadiusPx = 28,
  excludeNodeId = -1,
  visualSpread = false
): MagneticSnapHit | null {
  const n = graph.nodes.length;
  if (n === 0 || positions.length < n * 3 || viewportW <= 0 || viewportH <= 0) {
    return null;
  }

  const cursorPxX = (pointerNdcX * 0.5 + 0.5) * viewportW;
  const cursorPxY = (-pointerNdcY * 0.5 + 0.5) * viewportH;
  const priorityNodes = getPriorityLinkCandidateNodes(graph);

  const tmpW = new THREE.Vector3();
  const tmpP = new THREE.Vector3();
  const bestPos = new THREE.Vector3();
  let bestNode = -1;
  let bestScore = Infinity;
  let bestScreenDist = Infinity;

  for (let i = 0; i < n; i++) {
    if (i === excludeNodeId) continue;
    if (graph.nodes[i].round >= activeRoundLimit) continue;

    getLinkPreviewNodePosition(graph, positions, i, visualSpread, tmpW);
    tmpP.copy(tmpW).project(camera);
    if (tmpP.z < -1 || tmpP.z > 1) continue;

    const sx = (tmpP.x * 0.5 + 0.5) * viewportW;
    const sy = (-tmpP.y * 0.5 + 0.5) * viewportH;
    const distPx = Math.hypot(sx - cursorPxX, sy - cursorPxY);
    if (distPx > snapRadiusPx) continue;

    // Slightly favor priority seam/rim vertices & nearer depth when vertices overlap in 2D projection
    const prioBias = priorityNodes.has(i) ? 0 : 7.5;
    const depthBias = (tmpP.z + 1) * 3.5;
    const score = distPx + prioBias + depthBias;
    if (score < bestScore) {
      bestScore = score;
      bestNode = i;
      bestScreenDist = distPx;
      bestPos.copy(tmpW);
    }
  }

  if (bestNode < 0) return null;
  return {
    nodeId: bestNode,
    screenDistPx: bestScreenDist,
    worldPos: bestPos
  };
}

/**
 * Picks an existing pending StitchLink segment in 2D screen space (within `hitRadiusPx`)
 * so clicking an existing guide wire highlights & removes it cleanly.
 */
export function pickExistingLinkAtScreen(
  graph: TopologyGraph,
  positions: Float32Array<ArrayBufferLike>,
  links: readonly StitchLink[],
  camera: THREE.Camera,
  pointerNdcX: number,
  pointerNdcY: number,
  viewportW: number,
  viewportH: number,
  hitRadiusPx = 14,
  visualSpread = false
): string | null {
  if (links.length === 0 || viewportW <= 0 || viewportH <= 0) return null;
  const cx = (pointerNdcX * 0.5 + 0.5) * viewportW;
  const cy = (-pointerNdcY * 0.5 + 0.5) * viewportH;

  const pA = new THREE.Vector3();
  const pB = new THREE.Vector3();
  let bestId: string | null = null;
  let bestDist = hitRadiusPx;

  for (const ln of links) {
    getLinkPreviewNodePosition(graph, positions, ln.nodeA, visualSpread, pA).project(camera);
    getLinkPreviewNodePosition(graph, positions, ln.nodeB, visualSpread, pB).project(camera);
    if ((pA.z < -1 || pA.z > 1) && (pB.z < -1 || pB.z > 1)) continue;

    const ax = (pA.x * 0.5 + 0.5) * viewportW;
    const ay = (-pA.y * 0.5 + 0.5) * viewportH;
    const bx = (pB.x * 0.5 + 0.5) * viewportW;
    const by = (-pB.y * 0.5 + 0.5) * viewportH;

    const abx = bx - ax;
    const aby = by - ay;
    const abLenSq = abx * abx + aby * aby;
    const t =
      abLenSq > 1e-4 ? Math.max(0, Math.min(1, ((cx - ax) * abx + (cy - ay) * aby) / abLenSq)) : 0.5;
    const qx = ax + abx * t;
    const qy = ay + aby * t;
    const dist = Math.hypot(cx - qx, cy - qy);
    if (dist < bestDist) {
      bestDist = dist;
      bestId = ln.id;
    }
  }

  return bestId;
}

/**
 * Self-contained Three.js overlay for the C4D Magnetic Point-Snap Linker:
 * renders candidate vertex pins, snap reticle, anchor A ring, rubber-band preview line,
 * pending seam/bridge guide tubes, and live translucent 4-sided quad previews!
 */
export class LinkEditorOverlay {
  public readonly group = new THREE.Group();

  private dotGeom: THREE.SphereGeometry;
  private dotMat: THREE.MeshBasicMaterial;
  private candidateDots: THREE.InstancedMesh | null = null;

  private snapReticle: THREE.Group;
  private snapOuterRing: THREE.Mesh;
  private snapInnerDot: THREE.Mesh;

  private anchorRing: THREE.Mesh;
  private rubberBandLine: THREE.Line;
  private linksGroup = new THREE.Group();
  private quadsGroup = new THREE.Group();

  private seamMat: THREE.MeshBasicMaterial;
  private bridgeMat: THREE.MeshBasicMaterial;
  private hoverDeleteMat: THREE.MeshBasicMaterial;
  private quadFillMat: THREE.MeshBasicMaterial;
  private quadPreviewFillMat: THREE.MeshBasicMaterial;
  private quadBorderMat: THREE.LineBasicMaterial;
  private unitCylGeom: THREE.CylinderGeometry;
  private knotGeom: THREE.SphereGeometry;

  private tmpA = new THREE.Vector3();
  private tmpB = new THREE.Vector3();
  private tmpMid = new THREE.Vector3();
  private tmpDir = new THREE.Vector3();
  private tmpUp = new THREE.Vector3(0, 1, 0);
  private tmpQuat = new THREE.Quaternion();
  private tmpMat = new THREE.Matrix4();

  constructor() {
    this.group.name = "c4d-link-editor-overlay";
    this.group.visible = false;
    this.group.renderOrder = 15;

    this.dotGeom = new THREE.SphereGeometry(0.115, 10, 8);
    this.dotMat = new THREE.MeshBasicMaterial({
      color: "#fff8eb",
      transparent: true,
      opacity: 0.92,
      depthTest: false
    });

    this.seamMat = new THREE.MeshBasicMaterial({
      color: "#d44b32",
      depthTest: false,
      transparent: true,
      opacity: 0.95
    });
    this.bridgeMat = new THREE.MeshBasicMaterial({
      color: "#228599",
      depthTest: false,
      transparent: true,
      opacity: 0.94
    });
    this.hoverDeleteMat = new THREE.MeshBasicMaterial({
      color: "#e03131",
      depthTest: false,
      transparent: true,
      opacity: 1.0
    });
    this.quadFillMat = new THREE.MeshBasicMaterial({
      color: "#2ea3b8",
      transparent: true,
      opacity: 0.24,
      side: THREE.DoubleSide,
      depthWrite: false
    });
    this.quadPreviewFillMat = new THREE.MeshBasicMaterial({
      color: "#e59a2e",
      transparent: true,
      opacity: 0.30,
      side: THREE.DoubleSide,
      depthWrite: false
    });
    this.quadBorderMat = new THREE.LineBasicMaterial({
      color: "#1e7d91",
      transparent: true,
      opacity: 0.85,
      depthTest: false
    });

    this.unitCylGeom = new THREE.CylinderGeometry(1, 1, 1, 8, 1);
    this.knotGeom = new THREE.SphereGeometry(0.11, 10, 8);

    // C4D Magnetic Snap Reticle (outer diamond/ring + inner lock dot)
    this.snapReticle = new THREE.Group();
    this.snapOuterRing = new THREE.Mesh(
      new THREE.RingGeometry(0.24, 0.34, 24),
      new THREE.MeshBasicMaterial({
        color: "#1ca5b8",
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.96,
        depthTest: false
      })
    );
    this.snapInnerDot = new THREE.Mesh(
      new THREE.CircleGeometry(0.10, 16),
      new THREE.MeshBasicMaterial({
        color: "#ffffff",
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.98,
        depthTest: false
      })
    );
    this.snapReticle.add(this.snapOuterRing, this.snapInnerDot);
    this.snapReticle.visible = false;
    this.snapReticle.renderOrder = 22;

    // Gold Anchor Ring pinned on Point A after 1st click
    this.anchorRing = new THREE.Mesh(
      new THREE.RingGeometry(0.22, 0.34, 24),
      new THREE.MeshBasicMaterial({
        color: "#e59326",
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.98,
        depthTest: false
      })
    );
    this.anchorRing.visible = false;
    this.anchorRing.renderOrder = 21;

    // Live Elastic Rubber-Band Preview Line (snaps to Point B without pulling mesh!)
    const rbGeom = new THREE.BufferGeometry();
    rbGeom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(6), 3));
    this.rubberBandLine = new THREE.Line(
      rbGeom,
      new THREE.LineDashedMaterial({
        color: "#e59326",
        dashSize: 0.22,
        gapSize: 0.14,
        depthTest: false
      })
    );
    this.rubberBandLine.visible = false;
    this.rubberBandLine.renderOrder = 20;

    this.group.add(
      this.quadsGroup,
      this.linksGroup,
      this.rubberBandLine,
      this.anchorRing,
      this.snapReticle
    );
  }

  public setVisible(visible: boolean): void {
    this.group.visible = visible;
  }

  public syncCameraBillboards(camera: THREE.Camera): void {
    if (!this.group.visible) return;
    if (this.snapReticle.visible) {
      this.snapReticle.quaternion.copy(camera.quaternion);
    }
    if (this.anchorRing.visible) {
      this.anchorRing.quaternion.copy(camera.quaternion);
    }
  }

  private clearChildGroup(grp: THREE.Group, disposeGeoms: boolean): void {
    while (grp.children.length > 0) {
      const c = grp.children[0];
      grp.remove(c);
      if (disposeGeoms && (c instanceof THREE.Mesh || c instanceof THREE.LineSegments)) {
        if (c.geometry !== this.unitCylGeom && c.geometry !== this.knotGeom) {
          c.geometry.dispose();
        }
      }
    }
  }

  public rebuild(
    graph: TopologyGraph | null,
    positions: Float32Array<ArrayBufferLike>,
    activeRoundLimit: number,
    state: LinkEditorVisualState
  ): void {
    if (!this.group.visible || !graph || positions.length < graph.nodes.length * 3) {
      this.snapReticle.visible = false;
      this.anchorRing.visible = false;
      this.rubberBandLine.visible = false;
      return;
    }

    const { links, pendingFromNode, hoverSnapNode, hoverLinkId, linkKind, visualSpread, cursorWorldPos } = state;

    // 1. Candidate Stitch Pins on priority seam/rim vertices
    const prioritySet = getPriorityLinkCandidateNodes(graph);
    const candidateIds: number[] = [];
    for (const id of prioritySet) {
      if (graph.nodes[id] && graph.nodes[id].round < activeRoundLimit) {
        candidateIds.push(id);
      }
    }
    if (this.candidateDots) {
      this.group.remove(this.candidateDots);
      this.candidateDots.dispose();
      this.candidateDots = null;
    }
    if (candidateIds.length > 0) {
      const inst = new THREE.InstancedMesh(this.dotGeom, this.dotMat, candidateIds.length);
      inst.renderOrder = 18;
      const col = new THREE.Color();
      for (let i = 0; i < candidateIds.length; i++) {
        const nid = candidateIds[i];
        getLinkPreviewNodePosition(graph, positions, nid, visualSpread, this.tmpA);
        const s = nid === pendingFromNode || nid === hoverSnapNode ? 1.45 : 1.0;
        this.tmpMat.makeTranslation(this.tmpA.x, this.tmpA.y, this.tmpA.z);
        if (s !== 1.0) this.tmpMat.scale(new THREE.Vector3(s, s, s));
        inst.setMatrixAt(i, this.tmpMat);
        const rd = graph.rounds[graph.nodes[nid].round];
        if (rd?.branch && rd.branch.branchId !== "main") {
          col.set(rd.branch.branchIndex === 0 ? "#ffe7ba" : "#d6f2f6");
        } else {
          col.set("#f2e5cf");
        }
        inst.setColorAt(i, col);
      }
      inst.instanceMatrix.needsUpdate = true;
      if (inst.instanceColor) inst.instanceColor.needsUpdate = true;
      this.candidateDots = inst;
      this.group.add(inst);
    }

    // 2. Pending Committed Links (Seam coral cylinders + Bridge teal cylinders)
    this.clearChildGroup(this.linksGroup, false);
    for (const ln of links) {
      getLinkPreviewNodePosition(graph, positions, ln.nodeA, visualSpread, this.tmpA);
      getLinkPreviewNodePosition(graph, positions, ln.nodeB, visualSpread, this.tmpB);
      this.tmpDir.subVectors(this.tmpB, this.tmpA);
      const len = this.tmpDir.length();
      if (len < 1e-4) continue;
      this.tmpMid.copy(this.tmpA).add(this.tmpB).multiplyScalar(0.5);
      this.tmpDir.divideScalar(len);
      this.tmpQuat.setFromUnitVectors(this.tmpUp, this.tmpDir);

      const isHovered = ln.id === hoverLinkId;
      const mat = isHovered
        ? this.hoverDeleteMat
        : ln.kind === "seam"
        ? this.seamMat
        : this.bridgeMat;
      const rad = isHovered ? 0.085 : ln.kind === "seam" ? 0.068 : 0.052;
      const tube = new THREE.Mesh(this.unitCylGeom, mat);
      tube.position.copy(this.tmpMid);
      tube.quaternion.copy(this.tmpQuat);
      tube.scale.set(rad, len, rad);
      tube.renderOrder = 19;
      this.linksGroup.add(tube);

      if (ln.kind === "seam") {
        const knot = new THREE.Mesh(this.knotGeom, mat);
        knot.position.copy(this.tmpMid);
        knot.renderOrder = 20;
        this.linksGroup.add(knot);
      }
    }

    // 3. Live Translucent 4-Sided Quad Preview (current links + hovered tentative pair!)
    this.clearChildGroup(this.quadsGroup, true);
    const committedQuads = buildLinkDerivedQuads(graph, links);
    const emitQuadPreview = (
      quads: Array<[number, number, number, number]>,
      fillMat: THREE.Material
    ) => {
      if (quads.length === 0) return;
      const fillPos: number[] = [];
      const edgePos: number[] = [];
      const v0 = new THREE.Vector3();
      const v1 = new THREE.Vector3();
      const v2 = new THREE.Vector3();
      const v3 = new THREE.Vector3();
      for (const [q0, q1, q2, q3] of quads) {
        getLinkPreviewNodePosition(graph, positions, q0, visualSpread, v0);
        getLinkPreviewNodePosition(graph, positions, q1, visualSpread, v1);
        getLinkPreviewNodePosition(graph, positions, q2, visualSpread, v2);
        getLinkPreviewNodePosition(graph, positions, q3, visualSpread, v3);
        fillPos.push(
          v0.x, v0.y, v0.z, v1.x, v1.y, v1.z, v2.x, v2.y, v2.z,
          v0.x, v0.y, v0.z, v2.x, v2.y, v2.z, v3.x, v3.y, v3.z
        );
        edgePos.push(
          v0.x, v0.y, v0.z, v1.x, v1.y, v1.z,
          v1.x, v1.y, v1.z, v2.x, v2.y, v2.z,
          v2.x, v2.y, v2.z, v3.x, v3.y, v3.z,
          v3.x, v3.y, v3.z, v0.x, v0.y, v0.z
        );
      }
      const fGeom = new THREE.BufferGeometry();
      fGeom.setAttribute("position", new THREE.Float32BufferAttribute(fillPos, 3));
      const fMesh = new THREE.Mesh(fGeom, fillMat);
      fMesh.renderOrder = 16;
      this.quadsGroup.add(fMesh);

      const eGeom = new THREE.BufferGeometry();
      eGeom.setAttribute("position", new THREE.Float32BufferAttribute(edgePos, 3));
      const eLines = new THREE.LineSegments(eGeom, this.quadBorderMat);
      eLines.renderOrder = 17;
      this.quadsGroup.add(eLines);
    };
    emitQuadPreview(committedQuads, this.quadFillMat);

    // If Point A is active and hovering a valid Point B, preview any brand-new 4-sided quad it will complete!
    if (pendingFromNode >= 0 && hoverSnapNode >= 0 && hoverSnapNode !== pendingFromNode) {
      const tentative: StitchLink = {
        id: "__preview__",
        nodeA: pendingFromNode,
        nodeB: hoverSnapNode,
        kind: linkKind
      };
      const nextQuads = buildLinkDerivedQuads(graph, [...links, tentative]);
      if (nextQuads.length > committedQuads.length) {
        emitQuadPreview(nextQuads.slice(committedQuads.length), this.quadPreviewFillMat);
      }
    }

    // 4. Anchor Point A Ring & Live Magnetic Rubber-Band Preview Line
    if (pendingFromNode >= 0 && pendingFromNode < graph.nodes.length) {
      getLinkPreviewNodePosition(graph, positions, pendingFromNode, visualSpread, this.tmpA);
      this.anchorRing.position.copy(this.tmpA);
      this.anchorRing.visible = true;

      let hasEnd = false;
      if (hoverSnapNode >= 0 && hoverSnapNode !== pendingFromNode) {
        getLinkPreviewNodePosition(graph, positions, hoverSnapNode, visualSpread, this.tmpB);
        hasEnd = true;
      } else if (cursorWorldPos) {
        this.tmpB.copy(cursorWorldPos);
        hasEnd = true;
      }

      if (hasEnd) {
        const attr = this.rubberBandLine.geometry.getAttribute("position") as THREE.BufferAttribute;
        attr.setXYZ(0, this.tmpA.x, this.tmpA.y, this.tmpA.z);
        attr.setXYZ(1, this.tmpB.x, this.tmpB.y, this.tmpB.z);
        attr.needsUpdate = true;
        this.rubberBandLine.computeLineDistances();
        const mat = this.rubberBandLine.material as THREE.LineDashedMaterial;
        mat.color.set(
          hoverSnapNode >= 0
            ? linkKind === "seam"
              ? "#d44b32"
              : "#1ca5b8"
            : "#e59326"
        );
        this.rubberBandLine.visible = true;
      } else {
        this.rubberBandLine.visible = false;
      }
    } else {
      this.anchorRing.visible = false;
      this.rubberBandLine.visible = false;
    }

    // 5. C4D Magnetic Snap Reticle
    if (hoverSnapNode >= 0 && hoverSnapNode < graph.nodes.length) {
      getLinkPreviewNodePosition(graph, positions, hoverSnapNode, visualSpread, this.tmpA);
      this.snapReticle.position.copy(this.tmpA);
      const ringMat = this.snapOuterRing.material as THREE.MeshBasicMaterial;
      ringMat.color.set(pendingFromNode >= 0 ? "#e59326" : "#1ca5b8");
      this.snapReticle.visible = true;
    } else {
      this.snapReticle.visible = false;
    }
  }

  public dispose(): void {
    this.clearChildGroup(this.linksGroup, false);
    this.clearChildGroup(this.quadsGroup, true);
    if (this.candidateDots) {
      this.group.remove(this.candidateDots);
      this.candidateDots.dispose();
      this.candidateDots = null;
    }
    this.dotGeom.dispose();
    this.dotMat.dispose();
    this.seamMat.dispose();
    this.bridgeMat.dispose();
    this.hoverDeleteMat.dispose();
    this.quadFillMat.dispose();
    this.quadPreviewFillMat.dispose();
    this.quadBorderMat.dispose();
    this.unitCylGeom.dispose();
    this.knotGeom.dispose();
    this.snapOuterRing.geometry.dispose();
    (this.snapOuterRing.material as THREE.Material).dispose();
    this.snapInnerDot.geometry.dispose();
    (this.snapInnerDot.material as THREE.Material).dispose();
    this.anchorRing.geometry.dispose();
    (this.anchorRing.material as THREE.Material).dispose();
    this.rubberBandLine.geometry.dispose();
    (this.rubberBandLine.material as THREE.Material).dispose();
  }
}
