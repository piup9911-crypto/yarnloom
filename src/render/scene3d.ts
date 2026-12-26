import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import {
  TransformControls,
  type TransformControlsMode
} from "three/examples/jsm/controls/TransformControls.js";
import type {
  PartTransform,
  StitchArchetype,
  StitchLink,
  StitchLinkKind,
  StitchNode,
  TopologyGraph,
  YarnStyle
} from "../core/types";
import { extractDefaultJoinLinks } from "../core/join-links";
import {
  LinkEditorOverlay,
  findMagneticSnapNode,
  getLinkPreviewNodePosition,
  pickExistingLinkAtScreen,
  type LinkEditorVisualState
} from "./link-editor-overlay";
import type { CollisionShell } from "../physics/collision-shell";
import { LiveScarfTugSim, LiveTwigArmTugSim } from "../physics/live-accessory-tug";
import {
  renderNeckScarfFromSolution,
  renderTwigArmFromSolution,
  type AccessoryPhysicsRenderOptions,
  type NeckScarfSolution,
  type TwigArmSolution
} from "../physics/scarf-arms-physics";
import { createStitchGeometryLibrary, type StitchGeometryLibrary } from "./stitch-geometry";
import {
  buildYellowHaloShellMesh,
  computeLayerThicknessProfile
} from "./knit-surface-mesh";
import { buildSolidKnitClothMesh } from "./solid-knit-cloth";
import {
  applySymmetryTransform,
  buildAviatorHoodGroup,
  buildSnowmanAssemblySceneGroup,
  computeClampedNormalScale,
  extractSnowmanLandmarks,
  getAccessoryAnchorPosition,
  mirrorPartId,
  parsePartId,
  resolveSideTransform,
  type AccessoryRenderMode,
  type CompiledAccessoryPart,
  type SnowmanLandmarks
} from "./snowman-assembly";
import {
  BLUSH_COLORS,
  EMBROIDERY_COLORS,
  buildSurfaceCraftSceneGroup,
  computeBlushTintMap,
  disposeSurfaceCraftGroup,
  getStitchNodeId,
  type StitchHoleRef,
  type SurfaceCraftBuildOptions,
  type SurfaceCraftState
} from "./surface-craft";
import { createYarnTextures, type YarnTextureSet } from "./yarn-textures";

export type RenderViewStyle = "yarn" | "knit-mesh" | "strain" | "skeleton" | "follow";
export type InteractMode = "orbit" | "embroidery" | "blush" | "tug" | "link";
export type GizmoMode = "translate" | "rotate" | "scale" | "pin";
export type TugPartId = "body" | "hood" | "scarf" | "arms:L" | "arms:R";

export interface SelectedStitchRef {
  partId: string;
  nodeId: number;
  groupNodeIds?: number[];
}

export interface SceneCallbacks {
  onGrabStart: (nodeId: number, x: number, y: number, z: number, partId?: string) => void;
  onGrabMove: (x: number, y: number, z: number) => void;
  onGrabEnd: () => void;
  onSelectRound: (roundIndex: number) => void;
  onSelectPart?: (partId: string | null) => void;
  onSelectStitch?: (partId: string | null, nodeId: number | null) => void;
  onPartContextMenu?: (partId: string, clientX: number, clientY: number) => void;
  onPartTransformChange?: (partId: string, transform: PartTransform, liveDragging: boolean) => void;
  onHoverStitchHole?: (hole: StitchHoleRef | null) => void;
  onEmbroideryClickHole?: (hole: StitchHoleRef) => void;
  onEmbroideryFinishStroke?: () => void;
  onBlushDab?: (hole: StitchHoleRef) => void;
  onLinkHoverNode?: (nodeId: number | null, hoverLinkId: string | null) => void;
  onLinkPickStart?: (nodeId: number) => void;
  onLinkCommitPair?: (nodeA: number, nodeB: number) => void;
  onLinkRemoveById?: (linkId: string) => void;
  onLinkCancelPending?: () => void;
}

const ARCHETYPES: StitchArchetype[] = ["sc", "hdc", "dc", "fpdc", "bpdc", "tr", "puff", "sl", "ch"];

function strainToColor(strain: number, gapRisk: number, out: THREE.Color): void {
  if (gapRisk > 0.35) {
    out.setRGB(0.84, 0.22, 0.18);
    return;
  }
  const t = Math.max(-1, Math.min(1, strain * 4.8));
  if (t >= 0) {
    out.setRGB(
      0.86 + (0.76 - 0.86) * t,
      0.81 + (0.24 - 0.81) * t,
      0.72 + (0.19 - 0.72) * t
    );
  } else {
    const u = -t;
    out.setRGB(
      0.86 + (0.24 - 0.86) * u,
      0.81 + (0.45 - 0.81) * u,
      0.72 + (0.66 - 0.72) * u
    );
  }
}

export class CrochetScene3D {
  private container: HTMLElement;
  private renderer: THREE.WebGLRenderer;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private controls: OrbitControls;
  private callbacks: SceneCallbacks;

  private textures: YarnTextureSet;
  private geomLib: StitchGeometryLibrary;
  private yarnMaterial: THREE.MeshPhysicalMaterial;

  private instancedMeshes = new Map<StitchArchetype, THREE.InstancedMesh>();
  private instanceToNode = new Map<StitchArchetype, number[]>();
  private bodyKnitMesh: THREE.Mesh | null = null;
  private bodyYellowHaloMesh: THREE.Mesh | null = null;
  private showYellowHalo = true;
  private skeletonLines: THREE.LineSegments | null = null;
  private stuffingCoreMesh: THREE.Mesh | null = null;
  private stuffingCoreMaterial: THREE.MeshStandardMaterial;
  private stuffingAmount = 0;
  private assemblyGroup: THREE.Group | null = null;
  private compiledAccessories: CompiledAccessoryPart[] = [];
  private visibleAccessoryIds = new Set<string>();
  private showSnowmanFinishing = false;
  private lastLandmarks: SnowmanLandmarks | null = null;
  private latestHoodPos: Float32Array<ArrayBufferLike> | undefined = undefined;
  private lastBuiltHoodPos: Float32Array | null = null;
  private highlightPartId = "body";
  private selectedPartId: string | null = null;
  private selectedStitch: SelectedStitchRef | null = null;
  private selectedStitchGroupSet = new Set<number>();
  private symmetryEnabled = true;
  private gizmoMode: GizmoMode = "translate";
  private gizmoPivot: THREE.Object3D;
  private transformControls: TransformControls;
  private selectionBox: THREE.BoxHelper | null = null;
  private mirrorSelectionBox: THREE.BoxHelper | null = null;
  private isGizmoDragging = false;
  private isPinDragging = false;
  private lastGizmoDragEndMs = 0;
  private bodyVisible = true;
  private soloInspectMode = false;
  private longPressTimer = 0;
  private longPressTriggered = false;
  private rightDownXY = { x: 0, y: 0 };
  private dragStartPivotPos = new THREE.Vector3();
  private dragStartTf: PartTransform = {
    offsetX: 0,
    offsetY: 0,
    offsetZ: 0,
    pitchDeg: 0,
    yawDeg: 0,
    rollDeg: 0,
    scale: 1,
    openDeg: 0
  };
  private pointerDownXY = { x: 0, y: 0 };
  private partTransforms: Record<string, PartTransform> = {};
  private assemblyDirty = false;
  private surfaceCraft: SurfaceCraftState = { embroidery: [], blushDabs: [] };
  private surfaceCraftGroup: THREE.Group | null = null;
  private surfaceCraftDirty = false;
  private blushTintMap: Float32Array = new Float32Array(0);
  private blushTintDirty = false;
  private pendingEmbroideryPoints: StitchHoleRef[] = [];
  private hoverStitchHole: StitchHoleRef | null = null;
  private embroideryTool: { color: string; plies: 2 | 4; symmetric: boolean } = {
    color: EMBROIDERY_COLORS[0].hex,
    plies: 4,
    symmetric: true
  };
  private blushTool = {
    color: BLUSH_COLORS[0].hex,
    radius: 1.55,
    opacity: 0.52,
    symmetric: true
  };
  private isBlushPainting = false;
  private lastBlushPaintPos = new THREE.Vector3(Infinity, Infinity, Infinity);
  private drawstringGroup: THREE.Group;
  private drawstringMaterial: THREE.MeshPhysicalMaterial;
  private woodMaterial: THREE.MeshStandardMaterial;
  private drawstringAmount = 0;
  private shadowDisc: THREE.Mesh;
  private grabRing: THREE.Mesh;
  private stitchFocusRing: THREE.Mesh;
  private linkOverlay: LinkEditorOverlay;
  private linkEditorState: LinkEditorVisualState = {
    links: [],
    pendingFromNode: -1,
    hoverSnapNode: -1,
    hoverLinkId: null,
    linkKind: "seam",
    visualSpread: true,
    cursorWorldPos: null
  };
  private linkDragPlane = new THREE.Plane();
  private linkCursorPt = new THREE.Vector3();

  private graph: TopologyGraph | null = null;
  private latestPos: Float32Array<ArrayBufferLike> = new Float32Array(0);
  private latestStrain: Float32Array<ArrayBufferLike> = new Float32Array(0);
  private latestGapRisk: Float32Array<ArrayBufferLike> = new Float32Array(0);
  private activeRoundLimit = 999;
  private growthStitchCount: number | undefined = undefined;
  private selectedRound = -1;
  private renderStyle: RenderViewStyle = "yarn";
  private yarnStyle: YarnStyle = "yu";
  private yarnPlumpness = 1.06;
  private interactMode: InteractMode = "orbit";

  private raycaster = new THREE.Raycaster();
  private pointer = new THREE.Vector2();
  private dragPlane = new THREE.Plane();
  private dragIntersect = new THREE.Vector3();
  private grabbedNodeId = -1;
  private grabbedPart: TugPartId | null = null;
  private hoodTugSettleFrames = 0;
  private liveScarfSim: LiveScarfTugSim | null = null;
  private liveArmSims: Partial<Record<"arms:L" | "arms:R", LiveTwigArmTugSim>> = {};

  private rafId = 0;
  private resizeObserver: ResizeObserver;

  // Reusable scratch math objects
  private tmpMat = new THREE.Matrix4();
  private tmpBasis = new THREE.Matrix4();
  private tmpPos = new THREE.Vector3();
  private tmpParent = new THREE.Vector3();
  private tmpPrev = new THREE.Vector3();
  private tmpNext = new THREE.Vector3();
  private tmpU = new THREE.Vector3();
  private tmpT = new THREE.Vector3();
  private tmpN = new THREE.Vector3();
  private tmpCentroid = new THREE.Vector3();
  private tmpOut = new THREE.Vector3();
  private tmpColor = new THREE.Color();
  private tmpBlushColor = new THREE.Color();
  private tmpStitchGold = new THREE.Color("#ffcf54");
  private tmpDimTarget = new THREE.Color("#e8e1d5");
  private tmpHiTarget = new THREE.Color("#dc6842");

  constructor(container: HTMLElement, callbacks: SceneCallbacks) {
    this.container = container;
    this.callbacks = callbacks;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color("#dbd1c2");

    const w = Math.max(300, container.clientWidth);
    const h = Math.max(300, container.clientHeight);
    this.camera = new THREE.PerspectiveCamera(36, w / h, 0.1, 250);
    this.camera.position.set(0, 14, 10);

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
      preserveDrawingBuffer: true
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2.0));
    this.renderer.setSize(w, h);
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.06;
    container.appendChild(this.renderer.domElement);

    // Warm balanced window craft-photography lighting: shows crisp 4-ply cotton twist & compact YU x-beads
    // without either flat clay washout or harsh pitch-black holes.
    const hemi = new THREE.HemisphereLight("#fffdf8", "#bcaea0", 0.84);
    this.scene.add(hemi);

    const key = new THREE.DirectionalLight("#fff7ea", 1.64);
    key.position.set(13, 16, 12);
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    key.shadow.camera.near = 2;
    key.shadow.camera.far = 48;
    const sBound = 14;
    key.shadow.camera.left = -sBound;
    key.shadow.camera.right = sBound;
    key.shadow.camera.top = sBound;
    key.shadow.camera.bottom = -sBound;
    key.shadow.bias = -0.0005;
    key.shadow.normalBias = 0.05;
    key.shadow.radius = 3.2;
    this.scene.add(key);

    const fill = new THREE.DirectionalLight("#eef2f8", 0.48);
    fill.position.set(-12, 5, 10);
    this.scene.add(fill);

    const rim = new THREE.DirectionalLight("#ffedd4", 0.56);
    rim.position.set(-8, 12, -14);
    this.scene.add(rim);

    // Soft studio table contact shadow
    const shadowCanvas = document.createElement("canvas");
    shadowCanvas.width = 128;
    shadowCanvas.height = 128;
    const sCtx = shadowCanvas.getContext("2d")!;
    const grad = sCtx.createRadialGradient(64, 64, 6, 64, 64, 62);
    grad.addColorStop(0, "rgba(62, 49, 36, 0.16)");
    grad.addColorStop(0.65, "rgba(62, 49, 36, 0.05)");
    grad.addColorStop(1, "rgba(62, 49, 36, 0)");
    sCtx.fillStyle = grad;
    sCtx.fillRect(0, 0, 128, 128);
    const shadowTex = new THREE.CanvasTexture(shadowCanvas);
    this.shadowDisc = new THREE.Mesh(
      new THREE.PlaneGeometry(22, 22),
      new THREE.MeshBasicMaterial({ map: shadowTex, transparent: true, depthWrite: false })
    );
    this.shadowDisc.rotation.x = -Math.PI / 2;
    this.shadowDisc.position.y = -3.0;
    this.scene.add(this.shadowDisc);

    this.grabRing = new THREE.Mesh(
      new THREE.RingGeometry(0.45, 0.62, 24),
      new THREE.MeshBasicMaterial({
        color: "#b85337",
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.9
      })
    );
    this.grabRing.visible = false;
    this.scene.add(this.grabRing);

    this.stitchFocusRing = new THREE.Mesh(
      new THREE.RingGeometry(0.36, 0.56, 28),
      new THREE.MeshBasicMaterial({
        color: "#ffcf54",
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.94,
        depthTest: false
      })
    );
    this.stitchFocusRing.renderOrder = 10;
    this.stitchFocusRing.visible = false;
    this.scene.add(this.stitchFocusRing);

    this.linkOverlay = new LinkEditorOverlay();
    this.scene.add(this.linkOverlay.group);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.minDistance = 3.2;
    this.controls.maxDistance = 48;

    this.textures = createYarnTextures();
    this.geomLib = createStitchGeometryLibrary();

    // Physical cloth/wool microfiber Sheen BRDF for authentic fuzzy combed-cotton softness!
    this.yarnMaterial = new THREE.MeshPhysicalMaterial({
      color: "#ffffff",
      map: this.textures.albedoMap,
      bumpMap: this.textures.bumpMap,
      bumpScale: 0.066,
      roughnessMap: this.textures.roughnessMap,
      roughness: 0.94,
      metalness: 0.0,
      sheen: 0.72,
      sheenRoughness: 0.76,
      sheenColor: new THREE.Color("#fffaf2")
    });

    this.drawstringGroup = new THREE.Group();
    this.scene.add(this.drawstringGroup);
    this.drawstringMaterial = this.yarnMaterial.clone();
    this.woodMaterial = new THREE.MeshStandardMaterial({
      color: "#d4b48c",
      roughness: 0.55,
      metalness: 0.04
    });

    // Soft luminous warm-white PP cotton inner stuffing core (eliminates pitch-black cavities
    // and gently reveals white cotton when over-stuffed > 92%!)
    this.stuffingCoreMaterial = new THREE.MeshStandardMaterial({
      color: "#faf7f2",
      emissive: new THREE.Color("#2e2b26"),
      emissiveIntensity: 0.85,
      roughness: 0.99,
      metalness: 0.0,
      side: THREE.DoubleSide
    });

    // C4D / Blender-style 3D TransformControls attached to a persistent pivot so dragging never drops on rebuild
    this.gizmoPivot = new THREE.Object3D();
    this.scene.add(this.gizmoPivot);
    this.transformControls = new TransformControls(this.camera, this.renderer.domElement);
    this.transformControls.setSize(0.76);
    this.transformControls.setSpace("world");
    this.scene.add(this.transformControls.getHelper());
    this.bindTransformControlsEvents();

    this.bindPointerEvents();
    this.resizeObserver = new ResizeObserver(() => this.handleResize());
    this.resizeObserver.observe(container);

    const loop = () => {
      this.rafId = requestAnimationFrame(loop);
      this.stepLiveAccessoryTugs();
      this.controls.update();
      if (this.grabRing.visible) {
        this.grabRing.quaternion.copy(this.camera.quaternion);
      }
      if (this.stitchFocusRing.visible) {
        this.stitchFocusRing.quaternion.copy(this.camera.quaternion);
      }
      this.linkOverlay.syncCameraBillboards(this.camera);
      this.renderer.render(this.scene, this.camera);
    };
    loop();
  }

  public setTopology(graph: TopologyGraph): void {
    this.graph = graph;
    this.growthStitchCount = undefined;
    this.hoverStitchHole = null;
    this.pendingEmbroideryPoints = [];
    this.selectedStitch = null;
    this.selectedStitchGroupSet.clear();
    this.stitchFocusRing.visible = false;
    this.isBlushPainting = false;
    this.lastBlushPaintPos.set(Infinity, Infinity, Infinity);
    this.lastLandmarks = null;
    this.lastBuiltHoodPos = null;
    this.assemblyDirty = true;
    this.blushTintMap = new Float32Array(0);
    this.blushTintDirty = true;
    this.surfaceCraftDirty = true;
    this.clearSurfaceCraftGroup();
    this.clearBodyKnitMesh();
    this.clearBodyYellowHaloMesh();
    this.rebuildInstancedMeshes();
    this.rebuildSkeletonMesh();
    this.rebuildStuffingCoreMesh();
  }

  public setSelectedStitch(sel: SelectedStitchRef | null): void {
    const prevPart = this.selectedStitch?.partId ?? null;
    const nextPart = sel?.partId ?? null;
    this.selectedStitch = sel
      ? {
          partId: sel.partId,
          nodeId: sel.nodeId,
          groupNodeIds: sel.groupNodeIds ? [...sel.groupNodeIds] : undefined
        }
      : null;
    this.selectedStitchGroupSet.clear();
    if (sel) {
      this.selectedStitchGroupSet.add(sel.nodeId);
      if (sel.groupNodeIds) {
        for (const nid of sel.groupNodeIds) this.selectedStitchGroupSet.add(nid);
      }
    }
    if ((prevPart && prevPart !== "body") || (nextPart && nextPart !== "body")) {
      this.assemblyDirty = true;
    }
    this.refreshInstances();
  }

  public setSymmetryEnabled(enabled: boolean): void {
    if (this.symmetryEnabled === enabled) return;
    this.symmetryEnabled = enabled;
    this.syncSelectionBox();
  }

  public setSoloInspectMode(active: boolean): void {
    if (this.soloInspectMode === active) return;
    this.soloInspectMode = active;
    if (active) {
      this.isGizmoDragging = false;
      this.isPinDragging = false;
      this.selectedPartId = null;
      this.clearSelectionBoxes();
      this.transformControls.detach();
      if (this.interactMode === "orbit") {
        this.renderer.domElement.style.cursor = "pointer";
      }
    } else {
      if (this.interactMode === "orbit") {
        this.renderer.domElement.style.cursor =
          this.gizmoMode === "pin" && this.selectedPartId ? "crosshair" : "grab";
      }
      this.syncSelectionBox();
      this.syncGizmoPivot();
    }
  }

  public setBodyVisible(visible: boolean): void {
    if (this.bodyVisible === visible) return;
    this.bodyVisible = visible;
    const showInstanced =
      this.bodyVisible && this.renderStyle !== "skeleton" && this.renderStyle !== "knit-mesh";
    for (const mesh of this.instancedMeshes.values()) {
      mesh.visible = showInstanced;
    }
    if (this.skeletonLines) {
      this.skeletonLines.visible = this.bodyVisible && this.renderStyle === "skeleton";
    }
    this.drawstringGroup.visible = this.bodyVisible;
    if (!this.bodyVisible) {
      if (this.bodyKnitMesh) this.bodyKnitMesh.visible = false;
      if (this.bodyYellowHaloMesh) this.bodyYellowHaloMesh.visible = false;
      if (this.stuffingCoreMesh) this.stuffingCoreMesh.visible = false;
      if (this.surfaceCraftGroup) this.surfaceCraftGroup.visible = false;
      if (this.selectedStitch?.partId === "body") {
        this.stitchFocusRing.visible = false;
      }
    }
    this.refreshInstances();
  }

  public focusOnPart(partId: string | null): void {
    if (!partId || partId === "body") {
      this.fitCamera(false);
      return;
    }
    if (!this.assemblyGroup || !this.assemblyGroup.visible) return;
    const { baseId } = parsePartId(partId);
    const box = new THREE.Box3();
    for (const child of this.assemblyGroup.children) {
      const childPid = typeof child.userData?.partId === "string" ? (child.userData.partId as string) : null;
      const bridgeOf = typeof child.userData?.bridgeOf === "string" ? (child.userData.bridgeOf as string) : null;
      const matches =
        (childPid !== null && (childPid === partId || parsePartId(childPid).baseId === baseId)) ||
        bridgeOf === baseId;
      if (matches) {
        box.expandByObject(child);
      }
    }
    if (box.isEmpty()) return;
    const center = new THREE.Vector3();
    box.getCenter(center);
    const sphere = new THREE.Sphere();
    box.getBoundingSphere(sphere);
    const radius = Math.max(0.8, sphere.radius);
    const dist = Math.max(4.5, radius * 3.1);
    const viewDir = new THREE.Vector3().subVectors(this.camera.position, this.controls.target);
    if (viewDir.lengthSq() < 1e-4) {
      viewDir.set(0.24, 0.18, 1.0).normalize();
    } else {
      viewDir.normalize();
    }
    this.controls.target.copy(center);
    this.camera.position.copy(center).addScaledVector(viewDir, dist);
    this.controls.update();
  }

  public setSurfaceCraft(craft: SurfaceCraftState): void {
    this.surfaceCraft = craft;
    this.surfaceCraftDirty = true;
    this.blushTintDirty = true;
    this.refreshInstances();
  }

  public setPendingEmbroideryPoints(points: StitchHoleRef[]): void {
    this.pendingEmbroideryPoints = points.map((p) => ({ round: p.round, indexInRound: p.indexInRound }));
    this.surfaceCraftDirty = true;
    this.updateSurfaceCraftGroup();
  }

  public setEmbroideryTool(opts: { color: string; plies: 2 | 4; symmetric: boolean }): void {
    this.embroideryTool = { ...opts };
    this.surfaceCraftDirty = true;
    this.updateSurfaceCraftGroup();
  }

  public setBlushTool(opts: { color: string; radius: number; opacity: number; symmetric: boolean }): void {
    this.blushTool = { ...opts };
    this.surfaceCraftDirty = true;
    this.updateSurfaceCraftGroup();
  }

  public setYarnStyle(style: YarnStyle): void {
    if (this.yarnStyle === style) return;
    this.yarnStyle = style;
    const scMesh = this.instancedMeshes.get("sc");
    if (scMesh) {
      scMesh.geometry = this.geomLib.getGeometry("sc", this.yarnStyle);
    }
    this.assemblyDirty = true;
    this.refreshInstances();
  }

  private isSelectedPartVisible(partId: string): boolean {
    if (partId === "finishing") return this.showSnowmanFinishing;
    const { baseId } = parsePartId(partId);
    return this.visibleAccessoryIds.has(partId) || this.visibleAccessoryIds.has(baseId);
  }

  public setAccessoryAssembly(
    parts: CompiledAccessoryPart[],
    visibleIds: Set<string>,
    showFinishing: boolean,
    partTransforms?: Record<string, PartTransform>
  ): void {
    this.compiledAccessories = parts;
    this.visibleAccessoryIds = new Set(visibleIds);
    this.showSnowmanFinishing = showFinishing;
    if (partTransforms) this.partTransforms = partTransforms;
    if (this.selectedPartId && !this.isSelectedPartVisible(this.selectedPartId)) {
      this.selectedPartId = null;
    }
    this.assemblyDirty = true;
    this.refreshInstances();
    this.syncSelectionBox();
    this.syncGizmoPivot();
  }

  public setSelectedPart(partId: string | null): void {
    if (this.soloInspectMode) {
      this.selectedPartId = null;
      this.clearSelectionBoxes();
      this.transformControls.detach();
      return;
    }
    this.selectedPartId = partId;
    this.syncSelectionBox();
    this.syncGizmoPivot();
    if (this.interactMode === "orbit") {
      this.renderer.domElement.style.cursor =
        this.gizmoMode === "pin" && this.selectedPartId ? "crosshair" : "grab";
    }
  }

  public setGizmoMode(mode: GizmoMode): void {
    this.gizmoMode = mode;
    this.syncGizmoPivot();
    if (this.interactMode === "orbit") {
      this.renderer.domElement.style.cursor = this.soloInspectMode
        ? "pointer"
        : mode === "pin" && this.selectedPartId
        ? "crosshair"
        : "grab";
    }
  }

  private getDefaultTransform(): PartTransform {
    return { offsetX: 0, offsetY: 0, offsetZ: 0, pitchDeg: 0, yawDeg: 0, rollDeg: 0, scale: 1, openDeg: 0 };
  }

  private resolvePartTransform(partId: string): PartTransform {
    const { baseId, side } = parsePartId(partId);
    if (side !== 0) {
      return resolveSideTransform(this.partTransforms, baseId, side);
    }
    const existing = this.partTransforms[partId];
    return existing ? { ...existing } : this.getDefaultTransform();
  }

  private bindTransformControlsEvents(): void {
    this.transformControls.addEventListener("dragging-changed", (ev) => {
      const dragging = Boolean((ev as { value?: unknown }).value);
      this.isGizmoDragging = dragging;
      this.controls.enabled = !dragging && this.interactMode !== "tug";
      if (dragging && this.selectedPartId) {
        this.dragStartPivotPos.copy(this.gizmoPivot.position);
        this.dragStartTf = this.resolvePartTransform(this.selectedPartId);
      } else if (!dragging && this.selectedPartId) {
        this.lastGizmoDragEndMs = performance.now();
        const id = this.selectedPartId;
        const tf = this.resolvePartTransform(id);
        this.syncGizmoPivot();
        this.callbacks.onPartTransformChange?.(id, { ...tf }, false);
      }
    });

    this.transformControls.addEventListener("objectChange", () => {
      if (!this.isGizmoDragging || !this.selectedPartId) return;
      const id = this.selectedPartId;
      const { side } = parsePartId(id);
      const base = this.dragStartTf;
      const next: PartTransform = { ...base };
      const mode = this.transformControls.getMode();
      if (mode === "translate") {
        const dx = this.gizmoPivot.position.x - this.dragStartPivotPos.x;
        const dy = this.gizmoPivot.position.y - this.dragStartPivotPos.y;
        const dz = this.gizmoPivot.position.z - this.dragStartPivotPos.z;
        const deltaOutward = side === -1 ? -dx : dx;
        next.offsetX = Math.max(-2.5, Math.min(2.5, Number((base.offsetX + deltaOutward).toFixed(2))));
        next.offsetY = Math.max(-3.0, Math.min(3.0, Number((base.offsetY + dy).toFixed(2))));
        next.offsetZ = Math.max(-3.0, Math.min(3.0, Number((base.offsetZ + dz).toFixed(2))));
      } else if (mode === "rotate") {
        const dX = (this.gizmoPivot.rotation.x * 180) / Math.PI;
        const dY = (this.gizmoPivot.rotation.y * 180) / Math.PI;
        const dZ = (this.gizmoPivot.rotation.z * 180) / Math.PI;
        const sY = side === -1 ? -dY : dY;
        const sZ = side === -1 ? -dZ : dZ;
        next.pitchDeg = Math.max(-90, Math.min(90, Math.round(base.pitchDeg + dX)));
        next.yawDeg = Math.max(-90, Math.min(90, Math.round((base.yawDeg ?? 0) + sY)));
        next.rollDeg = Math.max(-90, Math.min(90, Math.round((base.rollDeg ?? 0) + sZ)));
      } else if (mode === "scale") {
        const avg = (this.gizmoPivot.scale.x + this.gizmoPivot.scale.y + this.gizmoPivot.scale.z) / 3;
        next.scale = Math.max(0.60, Math.min(1.50, Number((base.scale * avg).toFixed(2))));
      }
      this.partTransforms = applySymmetryTransform(this.partTransforms, id, next, this.symmetryEnabled);
      this.assemblyDirty = true;
      this.refreshInstances();
      this.callbacks.onPartTransformChange?.(id, next, true);
    });
  }

  private clearSelectionBoxes(): void {
    if (this.selectionBox) {
      this.scene.remove(this.selectionBox);
      this.selectionBox.dispose();
      this.selectionBox = null;
    }
    if (this.mirrorSelectionBox) {
      this.scene.remove(this.mirrorSelectionBox);
      this.mirrorSelectionBox.dispose();
      this.mirrorSelectionBox = null;
    }
  }

  private syncSelectionBox(): void {
    this.clearSelectionBoxes();
    if (
      this.soloInspectMode ||
      !this.selectedPartId ||
      !this.assemblyGroup ||
      !this.assemblyGroup.visible ||
      this.interactMode !== "orbit"
    ) {
      return;
    }
    const target = this.assemblyGroup.children.find(
      (c) => c.userData?.partId === this.selectedPartId
    );
    if (!target) return;
    this.selectionBox = new THREE.BoxHelper(target, 0xd4623c);
    const mat = this.selectionBox.material as THREE.LineBasicMaterial;
    mat.transparent = true;
    mat.opacity = 0.72;
    this.scene.add(this.selectionBox);

    if (this.symmetryEnabled) {
      const mirrorId = mirrorPartId(this.selectedPartId);
      if (mirrorId) {
        const mirrorTarget = this.assemblyGroup.children.find(
          (c) => c.userData?.partId === mirrorId
        );
        if (mirrorTarget) {
          this.mirrorSelectionBox = new THREE.BoxHelper(mirrorTarget, 0xc89a7e);
          const mirrorMat = this.mirrorSelectionBox.material as THREE.LineBasicMaterial;
          mirrorMat.transparent = true;
          mirrorMat.opacity = 0.42;
          this.scene.add(this.mirrorSelectionBox);
        }
      }
    }
  }

  private getLivePartAnchor(partId: string, landmarks: SnowmanLandmarks, tf: PartTransform): THREE.Vector3 {
    const { baseId } = parsePartId(partId);
    if (
      this.assemblyGroup &&
      (baseId === "earmuffs" || baseId === "goggles" || baseId === "nose" || baseId === "arms")
    ) {
      const target = this.assemblyGroup.children.find((c) => c.userData?.partId === partId);
      if (target) {
        return target.position.clone();
      }
    }
    return getAccessoryAnchorPosition(partId, landmarks, tf);
  }

  private syncGizmoPivot(): void {
    if (this.isGizmoDragging) return;
    if (
      this.soloInspectMode ||
      !this.selectedPartId ||
      !this.lastLandmarks ||
      !this.assemblyGroup ||
      !this.assemblyGroup.visible ||
      this.interactMode !== "orbit" ||
      this.gizmoMode === "pin"
    ) {
      this.transformControls.detach();
      return;
    }
    const anchor = this.getLivePartAnchor(
      this.selectedPartId,
      this.lastLandmarks,
      this.resolvePartTransform(this.selectedPartId)
    );
    this.gizmoPivot.position.copy(anchor);
    this.gizmoPivot.rotation.set(0, 0, 0);
    this.gizmoPivot.scale.set(1, 1, 1);
    const tcMode = this.gizmoMode as TransformControlsMode;
    this.transformControls.setMode(tcMode);
    this.transformControls.showX = true;
    this.transformControls.showY = true;
    this.transformControls.showZ = true;
    this.transformControls.attach(this.gizmoPivot);
  }

  public setRenderStyle(style: RenderViewStyle): void {
    this.renderStyle = style;
    const showInstanced = this.bodyVisible && style !== "skeleton" && style !== "knit-mesh";
    for (const mesh of this.instancedMeshes.values()) {
      mesh.visible = showInstanced;
    }
    if (this.skeletonLines) {
      this.skeletonLines.visible = this.bodyVisible && style === "skeleton";
    }
    this.assemblyDirty = true;
    this.refreshInstances();
  }

  public setLinkEditorState(opts: {
    links: readonly StitchLink[];
    pendingFromNode: number;
    linkKind: StitchLinkKind;
    visualSpread: boolean;
  }): void {
    this.linkEditorState.links = opts.links;
    this.linkEditorState.pendingFromNode = opts.pendingFromNode;
    this.linkEditorState.linkKind = opts.linkKind;
    this.linkEditorState.visualSpread = opts.visualSpread;
    if (opts.pendingFromNode < 0) {
      this.linkEditorState.cursorWorldPos = null;
    }
    this.linkOverlay.setVisible(this.interactMode === "link");
    this.refreshInstances();
  }

  public setInteractMode(mode: InteractMode): void {
    this.interactMode = mode;
    if (mode !== "link") {
      this.linkEditorState.hoverSnapNode = -1;
      this.linkEditorState.hoverLinkId = null;
      this.linkEditorState.cursorWorldPos = null;
    }
    this.linkOverlay.setVisible(mode === "link");
    if (this.longPressTimer) {
      window.clearTimeout(this.longPressTimer);
      this.longPressTimer = 0;
    }
    this.longPressTriggered = false;
    this.isBlushPainting = false;
    this.lastBlushPaintPos.set(Infinity, Infinity, Infinity);
    this.controls.enabled = mode !== "tug";
    if (mode !== "embroidery" && mode !== "blush" && this.hoverStitchHole !== null) {
      this.hoverStitchHole = null;
      this.callbacks.onHoverStitchHole?.(null);
    }
    this.renderer.domElement.style.cursor =
      mode === "tug" ||
      mode === "embroidery" ||
      mode === "blush" ||
      mode === "link" ||
      (mode === "orbit" && !this.soloInspectMode && this.gizmoMode === "pin" && this.selectedPartId)
        ? "crosshair"
        : mode === "orbit" && this.soloInspectMode
        ? "pointer"
        : "grab";
    this.syncSelectionBox();
    this.syncGizmoPivot();
    if (mode !== "orbit") {
      this.stitchFocusRing.visible = false;
    } else if (this.selectedStitch?.partId === "body") {
      this.refreshInstances();
    }
    if (mode === "link") {
      this.refreshInstances();
    } else {
      this.refreshInstances();
    }
    this.surfaceCraftDirty = true;
    this.updateSurfaceCraftGroup();
  }

  public setSelection(
    selectedRound: number,
    activeRoundLimit: number,
    yarnPlumpness: number,
    growthStitchCount?: number,
    drawstringAmount?: number,
    stuffingAmount?: number,
    highlightPartId?: string
  ): void {
    const prevSel = this.selectedRound;
    const prevPart = this.highlightPartId;
    const prevPlump = this.yarnPlumpness;
    this.selectedRound = selectedRound;
    this.activeRoundLimit = activeRoundLimit;
    this.yarnPlumpness = yarnPlumpness;
    this.growthStitchCount = growthStitchCount;
    if (drawstringAmount !== undefined) this.drawstringAmount = drawstringAmount;
    if (stuffingAmount !== undefined) this.stuffingAmount = stuffingAmount;
    if (highlightPartId !== undefined) this.highlightPartId = highlightPartId;
    if (
      prevSel !== this.selectedRound ||
      prevPart !== this.highlightPartId ||
      Math.abs(prevPlump - this.yarnPlumpness) > 1e-4
    ) {
      this.assemblyDirty = true;
      if (Math.abs(prevPlump - this.yarnPlumpness) > 1e-4) {
        this.surfaceCraftDirty = true;
      }
    }
    this.refreshInstances();
  }

  public updatePhysicsFrame(
    positions: Float32Array<ArrayBufferLike>,
    strain: Float32Array<ArrayBufferLike>,
    gapRisk: Float32Array<ArrayBufferLike>,
    activeRoundLimit: number,
    hoodPositions?: Float32Array<ArrayBufferLike>
  ): void {
    this.latestPos = positions;
    this.latestStrain = strain;
    this.latestGapRisk = gapRisk;
    this.activeRoundLimit = activeRoundLimit;
    this.surfaceCraftDirty = true;
    if (this.surfaceCraft.blushDabs.length > 0) {
      this.blushTintDirty = true;
    }
    if (hoodPositions !== undefined) {
      this.latestHoodPos = hoodPositions;
      const liveHoodDragging = this.grabbedPart === "hood" || this.hoodTugSettleFrames > 0;
      if (liveHoodDragging && this.updateLiveHoodInPlace()) {
        this.lastBuiltHoodPos = new Float32Array(hoodPositions);
        if (this.grabbedPart !== "hood" && this.hoodTugSettleFrames > 0) {
          this.hoodTugSettleFrames--;
          if (this.hoodTugSettleFrames === 0) {
            this.assemblyDirty = true;
          }
        }
      } else if (!this.lastBuiltHoodPos || this.lastBuiltHoodPos.length !== hoodPositions.length) {
        // Hysteresis filter: only trigger full accessory/scarf rebuild when the hood actually moved
        // meaningfully (> 0.055 units), preventing sub-millimeter solver micro-tremors from twitching the scarf!
        this.assemblyDirty = true;
      } else {
        let maxHoodDelta = 0;
        for (let i = 0; i < hoodPositions.length; i += 3) {
          const dx = Math.abs(hoodPositions[i] - this.lastBuiltHoodPos[i]);
          const dy = Math.abs(hoodPositions[i + 1] - this.lastBuiltHoodPos[i + 1]);
          const dz = Math.abs(hoodPositions[i + 2] - this.lastBuiltHoodPos[i + 2]);
          const d = dx + dy + dz;
          if (d > maxHoodDelta) maxHoodDelta = d;
        }
        if (maxHoodDelta > 0.055) {
          this.assemblyDirty = true;
        }
      }
    } else if (this.latestHoodPos !== undefined) {
      this.latestHoodPos = undefined;
      this.lastBuiltHoodPos = null;
      this.hoodTugSettleFrames = 0;
      this.assemblyDirty = true;
    }
    this.refreshInstances();
  }

  public fitCamera(topDownBias = false): void {
    if (!this.graph || this.latestPos.length < 3) return;
    const n = this.graph.nodes.length;
    let maxR = 2.5;
    for (let i = 0; i < n; i++) {
      const o = i * 3;
      const d = Math.hypot(this.latestPos[o], this.latestPos[o + 1], this.latestPos[o + 2]);
      if (d > maxR) maxR = d;
    }
    const totalR = this.graph.roundRanges.length;
    let maxRoundCount = 0;
    for (let r = 0; r < totalR; r++) {
      if (this.graph.roundRanges[r].count > maxRoundCount) maxRoundCount = this.graph.roundRanges[r].count;
    }
    const lastRoundCount = this.graph.roundRanges[totalR - 1]?.count ?? 0;
    const isClosedDoll = this.graph.mode === "round" && totalR >= 8 && lastRoundCount <= maxRoundCount * 0.65;

    const dist = Math.max(9, maxR * 2.55);
    if (this.graph.mode === "flat") {
      this.camera.position.set(0, 1.5, dist * 1.05);
    } else if (topDownBias) {
      this.camera.position.set(dist * 0.22, dist * 0.90, dist * 0.58);
    } else if (isClosedDoll) {
      // Flattering front-facing 3/4 portrait view for upright amigurumi dolls (frames face, hood, goggles & scarf!)
      const hasAcc = this.compiledAccessories.length > 0;
      this.camera.position.set(
        dist * (hasAcc ? 0.16 : 0.28),
        dist * (hasAcc ? 0.14 : 0.22),
        dist * (hasAcc ? 1.08 : 0.96)
      );
    } else if (this.graph.drawstringRound >= 0) {
      // Flattering upright 3/4 pouch view showing waffle grid front, cinched mouth & drawstring cords!
      this.camera.position.set(dist * 0.42, dist * 0.36, dist * 0.92);
    } else {
      this.camera.position.set(dist * 0.44, dist * 0.52, dist * 0.84);
    }
    this.controls.target.set(0, 0, 0);
    this.controls.update();
  }

  public capturePngDataUrl(): string {
    this.renderer.render(this.scene, this.camera);
    return this.renderer.domElement.toDataURL("image/png");
  }

  public dispose(): void {
    cancelAnimationFrame(this.rafId);
    if (this.longPressTimer) {
      window.clearTimeout(this.longPressTimer);
      this.longPressTimer = 0;
    }
    this.resizeObserver.disconnect();
    this.controls.dispose();
    for (const mesh of this.instancedMeshes.values()) {
      this.scene.remove(mesh);
      mesh.dispose();
    }
    this.instancedMeshes.clear();
    if (this.skeletonLines) {
      this.scene.remove(this.skeletonLines);
      this.skeletonLines.geometry.dispose();
      if (Array.isArray(this.skeletonLines.material)) {
        for (const m of this.skeletonLines.material) m.dispose();
      } else {
        this.skeletonLines.material.dispose();
      }
      this.skeletonLines = null;
    }
    if (this.stuffingCoreMesh) {
      this.scene.remove(this.stuffingCoreMesh);
      this.stuffingCoreMesh.geometry.dispose();
      this.stuffingCoreMesh = null;
    }
    this.stuffingCoreMaterial.dispose();
    this.clearBodyKnitMesh();
    this.clearBodyYellowHaloMesh();
    this.clearAssemblyGroup();
    this.clearSurfaceCraftGroup();
    this.clearSelectionBoxes();
    this.transformControls.detach();
    this.scene.remove(this.transformControls.getHelper());
    this.transformControls.dispose();
    this.scene.remove(this.gizmoPivot);
    this.scene.remove(this.shadowDisc);
    this.shadowDisc.geometry.dispose();
    const shadowMat = this.shadowDisc.material as THREE.MeshBasicMaterial;
    shadowMat.map?.dispose();
    shadowMat.dispose();
    this.scene.remove(this.grabRing);
    this.grabRing.geometry.dispose();
    (this.grabRing.material as THREE.Material).dispose();
    this.scene.remove(this.stitchFocusRing);
    this.stitchFocusRing.geometry.dispose();
    (this.stitchFocusRing.material as THREE.Material).dispose();
    this.scene.remove(this.linkOverlay.group);
    this.linkOverlay.dispose();
    this.clearDrawstringMeshes();
    this.scene.remove(this.drawstringGroup);
    this.drawstringMaterial.dispose();
    this.woodMaterial.dispose();
    this.geomLib.dispose();
    this.textures.dispose();
    this.yarnMaterial.dispose();
    this.renderer.dispose();
    if (this.renderer.domElement.parentNode === this.container) {
      this.container.removeChild(this.renderer.domElement);
    }
  }

  private rebuildInstancedMeshes(): void {
    for (const mesh of this.instancedMeshes.values()) {
      this.scene.remove(mesh);
      mesh.dispose();
    }
    this.instancedMeshes.clear();
    this.instanceToNode.clear();

    if (!this.graph) return;

    const buckets = new Map<StitchArchetype, number[]>();
    for (const a of ARCHETYPES) buckets.set(a, []);
    const nodes = this.graph.nodes;
    for (const nd of nodes) {
      // In waffle stitch, an `F` sitting directly atop an `FPDC` parent continues the unbroken raised vertical rib!
      let visualArchetype = nd.archetype;
      if (nd.code === "F" && nd.parents.length > 0 && nodes[nd.parents[0]].code === "FPDC") {
        visualArchetype = "fpdc";
      }
      buckets.get(visualArchetype)!.push(nd.id);
    }

    for (const archetype of ARCHETYPES) {
      const ids = buckets.get(archetype)!;
      if (ids.length === 0) continue;
      const geom = this.geomLib.getGeometry(archetype, this.yarnStyle);
      const mesh = new THREE.InstancedMesh(geom, this.yarnMaterial, ids.length);
      mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      mesh.frustumCulled = false;
      mesh.visible =
        this.bodyVisible && this.renderStyle !== "skeleton" && this.renderStyle !== "knit-mesh";
      this.scene.add(mesh);
      this.instancedMeshes.set(archetype, mesh);
      this.instanceToNode.set(archetype, ids);
    }
  }

  private rebuildSkeletonMesh(): void {
    if (this.skeletonLines) {
      this.scene.remove(this.skeletonLines);
      this.skeletonLines.geometry.dispose();
      if (Array.isArray(this.skeletonLines.material)) {
        for (const m of this.skeletonLines.material) m.dispose();
      } else {
        this.skeletonLines.material.dispose();
      }
      this.skeletonLines = null;
    }
    if (!this.graph) return;

    const nodes = this.graph.nodes;
    const segPairs: Array<[number, number, number]> = [];
    const isRound = this.graph.mode === "round";

    for (let r = 0; r < this.graph.roundRanges.length; r++) {
      const { start, count } = this.graph.roundRanges[r];
      for (let k = 0; k < count; k++) {
        const a = start + k;
        const hasNext = isRound ? count > 1 : k + 1 < count;
        if (hasNext) {
          const b = isRound ? start + ((k + 1) % count) : a + 1;
          segPairs.push([a, b, 0]);
        }
        for (const p of nodes[a].parents) {
          segPairs.push([a, p, 1]);
        }
      }
    }
    // Render user-confirmed or mirror-symmetric default join links cleanly in wireframe!
    const effectiveLinks =
      this.graph.customJoinLinks !== undefined
        ? this.graph.customJoinLinks
        : extractDefaultJoinLinks(this.graph);
    for (const ln of effectiveLinks) {
      segPairs.push([ln.nodeA, ln.nodeB, 0]);
    }

    const posArr = new Float32Array(segPairs.length * 6);
    const colArr = new Float32Array(segPairs.length * 6);
    const cCourse = new THREE.Color("#d9483b");
    const cPost = new THREE.Color("#4f6d84");

    for (let i = 0; i < segPairs.length; i++) {
      const col = segPairs[i][2] === 0 ? cCourse : cPost;
      colArr[i * 6] = col.r; colArr[i * 6 + 1] = col.g; colArr[i * 6 + 2] = col.b;
      colArr[i * 6 + 3] = col.r; colArr[i * 6 + 4] = col.g; colArr[i * 6 + 5] = col.b;
    }

    const geom = new THREE.BufferGeometry();
    geom.setAttribute("position", new THREE.BufferAttribute(posArr, 3));
    geom.setAttribute("color", new THREE.BufferAttribute(colArr, 3));
    geom.userData.segPairs = segPairs;

    const mat = new THREE.LineBasicMaterial({ vertexColors: true });
    this.skeletonLines = new THREE.LineSegments(geom, mat);
    this.skeletonLines.visible = this.bodyVisible && this.renderStyle === "skeleton";
    this.skeletonLines.frustumCulled = false;
    this.scene.add(this.skeletonLines);
  }

  private rebuildStuffingCoreMesh(): void {
    if (this.stuffingCoreMesh) {
      this.scene.remove(this.stuffingCoreMesh);
      this.stuffingCoreMesh.geometry.dispose();
      this.stuffingCoreMesh = null;
    }
    if (!this.graph || this.graph.mode !== "round") return;
    const totalR = this.graph.roundRanges.length;
    if (totalR < 6) return;

    const ringSegs = 28;
    const vertCount = totalR * ringSegs + 2; // + top pole cap + bottom pole cap
    const positions = new Float32Array(vertCount * 3);
    const indices: number[] = [];

    for (let r = 0; r < totalR - 1; r++) {
      // Never bridge an air-gap plane across disjoint branch starts, multi-tube joins, or secondary surface edges!
      const nextRd = this.graph.rounds[r + 1];
      if (
        nextRd?.branch?.isBranchStart ||
        (nextRd?.branch?.joinSourceRounds?.length ?? 0) >= 2 ||
        nextRd?.surfaceAttachRound !== undefined ||
        this.graph.rounds[r]?.surfaceAttachRound !== undefined
      ) {
        continue;
      }
      const rowA = r * ringSegs;
      const rowB = (r + 1) * ringSegs;
      for (let j = 0; j < ringSegs; j++) {
        const jn = (j + 1) % ringSegs;
        indices.push(rowA + j, rowB + j, rowB + jn);
        indices.push(rowA + j, rowB + jn, rowA + jn);
      }
    }
    const topPoleIdx = totalR * ringSegs;
    const botPoleIdx = topPoleIdx + 1;
    const lastRow = (totalR - 1) * ringSegs;
    for (let j = 0; j < ringSegs; j++) {
      const jn = (j + 1) % ringSegs;
      indices.push(topPoleIdx, jn, j);
      indices.push(botPoleIdx, lastRow + j, lastRow + jn);
    }

    const geom = new THREE.BufferGeometry();
    geom.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geom.setIndex(indices);
    geom.userData.ringSegs = ringSegs;
    geom.userData.totalR = totalR;

    const mesh = new THREE.Mesh(geom, this.stuffingCoreMaterial);
    mesh.receiveShadow = true;
    mesh.castShadow = false;
    mesh.frustumCulled = false;
    mesh.visible = false;
    this.stuffingCoreMesh = mesh;
    this.scene.add(mesh);
  }

  private updateStuffingCore(isClosedDoll: boolean, roundCx: Float32Array, roundCz: Float32Array): void {
    if (!this.stuffingCoreMesh || !this.graph) return;
    const totalR = this.graph.roundRanges.length;
    const isPouchOrDoll = isClosedDoll || this.graph.drawstringRound >= 0;
    const showCore =
      this.bodyVisible &&
      (this.renderStyle === "yarn" || this.renderStyle === "follow") &&
      isPouchOrDoll &&
      this.stuffingAmount > 0.14 &&
      this.growthStitchCount === undefined &&
      this.activeRoundLimit >= totalR;
    this.stuffingCoreMesh.visible = showCore;
    if (!showCore) return;

    const geom = this.stuffingCoreMesh.geometry;
    const ringSegs = geom.userData.ringSegs as number;
    const attr = geom.getAttribute("position") as THREE.BufferAttribute;
    const arr = attr.array as Float32Array;
    const pos = this.latestPos;

    // Normal stuffing keeps soft white PP-cotton tucked behind plump stitches; heavy stuffing (>0.90) brings it closer
    // so stretched stitch gaps authentically reveal white cotton peeking through (漏棉)!
    const overStuff = Math.max(0, Math.min(1, (this.stuffingAmount - 0.90) / 0.25));
    const inset = (0.46 - overStuff * 0.20) * Math.max(0.85, this.yarnPlumpness);
    const cyGlobal = this.tmpCentroid.y;
    const twoPi = Math.PI * 2;

    for (let r = 0; r < totalR; r++) {
      const rg = this.graph.roundRanges[r];
      if (rg.count === 0) continue;
      const rcx = roundCx[r];
      const rcz = roundCz[r];
      const oStart = rg.start * 3;
      const theta0 = Math.atan2(-(pos[oStart + 2] - rcz), pos[oStart] - rcx);
      const rowBase = r * ringSegs;

      for (let j = 0; j < ringSegs; j++) {
        // Sample by exact uniform azimuth angle so adjacent rounds connect with zero twist!
        const theta = (j / ringSegs) * twoPi;
        let dTheta = (theta - theta0) % twoPi;
        if (dTheta < 0) dTheta += twoPi;
        const u = (dTheta / twoPi) * rg.count;
        const k0 = Math.floor(u) % rg.count;
        const k1 = (k0 + 1) % rg.count;
        const frac = u - Math.floor(u);
        const o0 = (rg.start + k0) * 3;
        const o1 = (rg.start + k1) * 3;
        let x = pos[o0] + (pos[o1] - pos[o0]) * frac;
        let y = pos[o0 + 1] + (pos[o1 + 1] - pos[o0 + 1]) * frac;
        let z = pos[o0 + 2] + (pos[o1 + 2] - pos[o0 + 2]) * frac;

        const dx = x - rcx;
        const dz = z - rcz;
        const rad = Math.hypot(dx, dz);
        if (rad > 1e-4) {
          const nextRad = Math.max(0.05, rad - inset);
          const s = nextRad / rad;
          x = rcx + dx * s;
          z = rcz + dz * s;
        }
        const dy = y - cyGlobal;
        const poleWeight = r <= 3 || r >= totalR - 4 ? 1.0 : 0.25;
        if (Math.abs(dy) > inset * poleWeight) {
          y -= Math.sign(dy) * inset * poleWeight;
        }

        const vo = (rowBase + j) * 3;
        arr[vo] = x;
        arr[vo + 1] = y;
        arr[vo + 2] = z;
      }
    }

    const topIdx = totalR * ringSegs * 3;
    const botIdx = topIdx + 3;
    let ty = 0, by = 0;
    for (let j = 0; j < ringSegs; j++) {
      ty += arr[j * 3 + 1];
      by += arr[((totalR - 1) * ringSegs + j) * 3 + 1];
    }
    arr[topIdx] = roundCx[0];
    arr[topIdx + 1] = ty / ringSegs;
    arr[topIdx + 2] = roundCz[0];

    arr[botIdx] = roundCx[totalR - 1];
    arr[botIdx + 1] = by / ringSegs;
    arr[botIdx + 2] = roundCz[totalR - 1];

    attr.needsUpdate = true;
    geom.computeVertexNormals();
  }

  private refreshInstances(): void {
    if (!this.graph || this.latestPos.length < this.graph.nodes.length * 3) return;
    const nodes = this.graph.nodes;
    const pos = this.latestPos;
    const limit = this.activeRoundLimit;
    const maxVisibleId =
      this.growthStitchCount !== undefined ? this.growthStitchCount : nodes.length;
    const isRound = this.graph.mode === "round";
    // Detect closed 3D figure vs flat disc so bottom poles of closed amigurumi NEVER flip inside-out!
    const totalR = this.graph.roundRanges.length;
    let maxRoundCount = 0;
    for (let r = 0; r < totalR; r++) {
      if (this.graph.roundRanges[r].count > maxRoundCount) maxRoundCount = this.graph.roundRanges[r].count;
    }
    const lastRoundCount = this.graph.roundRanges[totalR - 1]?.count ?? 0;
    const isClosedDoll = isRound && totalR >= 8 && lastRoundCount <= maxRoundCount * 0.65;

    // Precompute per-round center `(roundCx, roundCy, roundCz)` so multi-chamber dolls AND multi-tube
    // branched dolls (e.g. twin-ear bunny, joined legs) orient every Magic Ring & tube normal cleanly outward!
    const roundCx = new Float32Array(totalR);
    const roundCy = new Float32Array(totalR);
    const roundCz = new Float32Array(totalR);
    for (let r = 0; r < totalR; r++) {
      const rg = this.graph.roundRanges[r];
      if (rg.count === 0) continue;
      let sx = 0, sy = 0, sz = 0, c = 0;
      for (let k = 0; k < rg.count; k++) {
        const nid = rg.start + k;
        if (nid >= maxVisibleId) continue;
        sx += pos[nid * 3]; sy += pos[nid * 3 + 1]; sz += pos[nid * 3 + 2]; c++;
      }
      if (c > 0) {
        roundCx[r] = sx / c;
        roundCy[r] = sy / c;
        roundCz[r] = sz / c;
      }
    }

    this.tmpCentroid.set(0, 0, 0);
    let activeCnt = 0;
    let minY = Infinity;
    for (let i = 0; i < nodes.length; i++) {
      if (nodes[i].round >= limit || i >= maxVisibleId) continue;
      const o = i * 3;
      this.tmpCentroid.x += pos[o];
      this.tmpCentroid.y += pos[o + 1];
      this.tmpCentroid.z += pos[o + 2];
      if (pos[o + 1] < minY) minY = pos[o + 1];
      activeCnt++;
    }
    if (activeCnt > 0) {
      this.tmpCentroid.divideScalar(activeCnt);
      this.shadowDisc.position.y = minY - 1.3;
      this.shadowDisc.visible = true;
    } else {
      this.shadowDisc.visible = false;
    }

    const focusActive = this.renderStyle === "follow" || this.selectedRound >= 0;
    const focusRound = this.selectedRound >= 0 ? this.selectedRound : limit - 1;
    const bodyStitchSelected = this.selectedStitch?.partId === "body";
    const selectedBodyNodeId = bodyStitchSelected ? this.selectedStitch!.nodeId : -1;
    const plump = Math.max(0.75, this.yarnPlumpness);
    const thicknessProfile = computeLayerThicknessProfile(this.yarnPlumpness);
    const applyBlushTint =
      (this.renderStyle === "yarn" ||
        this.renderStyle === "knit-mesh" ||
        this.renderStyle === "follow") &&
      this.surfaceCraft.blushDabs.length > 0;
    if (applyBlushTint && (this.blushTintDirty || this.blushTintMap.length !== nodes.length * 4)) {
      this.blushTintMap = computeBlushTintMap(this.graph, pos, this.surfaceCraft.blushDabs);
      this.blushTintDirty = false;
    }

    for (const [archetype, mesh] of this.instancedMeshes.entries()) {
      const nodeIds = this.instanceToNode.get(archetype)!;
      const measured = this.geomLib.getMeasuredThickness(archetype, this.yarnStyle);
      const isReliefPost = archetype === "fpdc" || archetype === "bpdc";
      const bodySlabCap = isReliefPost ? thicknessProfile.body * 1.45 : thicknessProfile.body;
      const clampedNormalBase = computeClampedNormalScale(
        0.96 * plump,
        bodySlabCap,
        measured.outer,
        measured.inner
      );
      for (let inst = 0; inst < nodeIds.length; inst++) {
        const id = nodeIds[inst];
        const nd: StitchNode = nodes[id];

        if (nd.round >= limit || id >= maxVisibleId) {
          this.tmpMat.makeScale(0, 0, 0);
          mesh.setMatrixAt(inst, this.tmpMat);
          continue;
        }

        const o = id * 3;
        this.tmpPos.set(pos[o], pos[o + 1], pos[o + 2]);

        const range = this.graph.roundRanges[nd.round];
        const k = nd.indexInRound;
        const prevIdx = isRound
          ? range.start + ((k - 1 + range.count) % range.count)
          : Math.max(range.start, id - 1);
        const nextIdx = isRound
          ? range.start + ((k + 1) % range.count)
          : Math.min(range.start + range.count - 1, id + 1);

        this.tmpPrev.set(pos[prevIdx * 3], pos[prevIdx * 3 + 1], pos[prevIdx * 3 + 2]);
        this.tmpNext.set(pos[nextIdx * 3], pos[nextIdx * 3 + 1], pos[nextIdx * 3 + 2]);
        this.tmpT.subVectors(this.tmpNext, this.tmpPrev);
        const span = this.tmpT.length();
        const isClosingRound = isClosedDoll && nd.round === totalR - 1 && range.count <= 8;
        const stitchWidth = isClosingRound
          ? Math.max(0.46, Math.min(0.68, span * 0.72))
          : prevIdx === nextIdx
          ? 0.92
          : prevIdx === id || nextIdx === id
          ? Math.max(0.62, span)
          : Math.max(0.62, span * 0.5);

        if (span > 1e-4) this.tmpT.divideScalar(span);
        else this.tmpT.set(1, 0, 0);

        if (nd.parents.length > 0) {
          this.tmpParent.set(0, 0, 0);
          for (const pid of nd.parents) {
            this.tmpParent.x += pos[pid * 3];
            this.tmpParent.y += pos[pid * 3 + 1];
            this.tmpParent.z += pos[pid * 3 + 2];
          }
          this.tmpParent.divideScalar(nd.parents.length);
          // Real crochet V/W increases sit side-by-side inside the parent stitch hole rather than crushing onto a 0mm point!
          if (nd.siblingCount > 1) {
            const sibShift = (nd.siblingIndex - (nd.siblingCount - 1) * 0.5) * 0.24 * stitchWidth;
            this.tmpParent.addScaledVector(this.tmpT, sibShift);
          }
          this.tmpU.subVectors(this.tmpPos, this.tmpParent);
        } else {
          if (isRound) {
            const rdMeta = this.graph.rounds[nd.round];
            if (nd.code === "CH" && nd.round > 0) {
              // Inline chain-space arch (e.g. `1ch` inside a star shell `(F, 1ch, E, 1ch, F)`):
              // Keep compactly perched along the outer rim bridging its flanking stitches instead of stretching back to center!
              const rx = this.tmpPos.x - roundCx[nd.round];
              const rz = this.tmpPos.z - roundCz[nd.round];
              const rLen = Math.hypot(rx, rz) || 1;
              this.tmpU.set(rx / rLen, 0, rz / rLen).multiplyScalar(0.55);
              this.tmpParent.copy(this.tmpPos).sub(this.tmpU);
            } else if ((rdMeta?.chainRingSize ?? 0) >= 12) {
              // Wide open lace chain-ring (`>= 12ch`): preserve central eyelet hole;
              // tightly packed chain rings (e.g. 8ch w/ 15F) and Magic Rings pull cleanly shut!
              const rx = this.tmpPos.x - roundCx[nd.round];
              const ry = this.tmpPos.y - roundCy[nd.round];
              const rz = this.tmpPos.z - roundCz[nd.round];
              const rLen = Math.hypot(rx, ry, rz) || 1;
              const postPull = Math.min(nd.height * 0.92, rLen * 0.72);
              this.tmpU.set(rx / rLen, ry / rLen, rz / rLen).multiplyScalar(postPull);
              this.tmpParent.copy(this.tmpPos).sub(this.tmpU);
            } else {
              // Pull every Magic Ring (R0 + any parallel branch tip, e.g. both bunny ears!) tightly closed at its own ring center!
              this.tmpParent.set(roundCx[nd.round], roundCy[nd.round], roundCz[nd.round]);
              this.tmpU.subVectors(this.tmpPos, this.tmpParent);
              if (this.tmpU.lengthSq() < 1e-4) {
                this.tmpU.set(0, 0, 1);
              }
            }
          } else {
            this.tmpU.set(0, 0.72, 0);
            this.tmpParent.copy(this.tmpPos).sub(this.tmpU);
          }
        }

        const postHeight = Math.max(0.45, this.tmpU.length());
        this.tmpU.divideScalar(postHeight);

        // Consistently orient Right Side (+N) upward for flat discs & outward for closed 3D spheres
        this.tmpN.crossVectors(this.tmpT, this.tmpU);
        if (this.tmpN.lengthSq() < 1e-5) {
          this.tmpN.set(0, 1, 0);
        } else {
          this.tmpN.normalize();
        }

        if (isRound) {
          if (isClosedDoll) {
            // Closed amigurumi (e.g. Snowman / Sphere): use normalized horizontal radial on side walls
            // and global vertical pole sign on polar caps (|N.y| >= 0.72) so top/bottom poles NEVER invert!
            const radX = this.tmpPos.x - roundCx[nd.round];
            const radZ = this.tmpPos.z - roundCz[nd.round];
            const radLen = Math.hypot(radX, radZ);
            if (Math.abs(this.tmpN.y) < 0.72 && radLen > 0.22) {
              const radDot = (this.tmpN.x * radX + this.tmpN.z * radZ) / radLen;
              if (radDot < 0) this.tmpN.negate();
            } else {
              this.tmpOut.subVectors(this.tmpPos, this.tmpCentroid);
              if (this.tmpN.dot(this.tmpOut) < 0) this.tmpN.negate();
            }
          } else {
            const mostlyFlat = Math.abs(this.tmpU.y) < 0.45;
            if (mostlyFlat) {
              if (this.tmpN.y < 0) this.tmpN.negate();
            } else {
              this.tmpOut.subVectors(this.tmpPos, this.tmpCentroid);
              if (this.tmpOut.lengthSq() > 1e-4 && this.tmpN.dot(this.tmpOut) < 0) {
                this.tmpN.negate();
              }
            }
          }
        } else if (this.tmpN.z < 0) {
          this.tmpN.negate();
        }

        this.tmpT.crossVectors(this.tmpU, this.tmpN).normalize();

        // Match each geometry's authored physical height so circular wool cross-sections stay 1:1 round!
        const authoredH =
          archetype === "fpdc" || archetype === "bpdc"
            ? 1.18
            : archetype === "dc"
            ? 1.92
            : archetype === "hdc"
            ? 1.46
            : archetype === "puff"
            ? 1.44
            : archetype === "tr"
            ? 2.55
            : archetype === "sl" || archetype === "ch"
            ? 0.55
            : 1.0;
        const isExactSel = bodyStitchSelected && id === selectedBodyNodeId;
        const isGroupSel = bodyStitchSelected && !isExactSel && this.selectedStitchGroupSet.has(id);
        const popScale = isExactSel ? 1.14 : isGroupSel ? 1.07 : 1.0;
        const scaleX = stitchWidth * (1.06 + (plump - 1) * 0.22) * popScale;
        const scaleY = (postHeight / authoredH) * 1.04 * popScale;
        const scaleZ = clampedNormalBase * popScale;

        // Spike stitch (`下拉短针`): nudge subtly outward along +N so the long leg wraps cleanly OVER the R-1 row!
        if (nd.isSpike) {
          this.tmpParent.addScaledVector(this.tmpN, 0.08 * plump);
        }

        this.tmpBasis.makeBasis(
          this.tmpT.multiplyScalar(scaleX),
          this.tmpU.multiplyScalar(scaleY),
          this.tmpN.multiplyScalar(scaleZ)
        );
        this.tmpBasis.setPosition(this.tmpParent);
        mesh.setMatrixAt(inst, this.tmpBasis);

        if (this.renderStyle === "strain") {
          strainToColor(this.latestStrain[id] || 0, this.latestGapRisk[id] || 0, this.tmpColor);
        } else {
          this.tmpColor.set(nd.color);
          if (applyBlushTint && this.blushTintMap.length >= (id + 1) * 4) {
            const bBase = id * 4;
            const bWeight = this.blushTintMap[bBase + 3];
            if (bWeight > 1e-4) {
              this.tmpBlushColor.setRGB(
                this.blushTintMap[bBase],
                this.blushTintMap[bBase + 1],
                this.blushTintMap[bBase + 2]
              );
              this.tmpColor.lerp(this.tmpBlushColor, bWeight);
            }
          }
          if (isExactSel) {
            this.tmpColor.lerp(this.tmpStitchGold, 0.88);
          } else if (isGroupSel) {
            this.tmpColor.lerp(this.tmpStitchGold, 0.56);
          } else {
            const highlightBody = focusActive && this.highlightPartId === "body";
            if (highlightBody) {
              if (nd.round === focusRound) {
                this.tmpColor.lerp(this.tmpHiTarget, 0.52);
              } else {
                this.tmpColor.lerp(this.tmpDimTarget, 0.34);
              }
            }
          }
        }
        mesh.setColorAt(inst, this.tmpColor);
      }
      mesh.instanceMatrix.needsUpdate = true;
      mesh.boundingSphere = null;
      mesh.boundingBox = null;
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    }

    if (this.skeletonLines && this.skeletonLines.visible) {
      const segPairs = this.skeletonLines.geometry.userData.segPairs as Array<[number, number, number]>;
      const attr = this.skeletonLines.geometry.getAttribute("position") as THREE.BufferAttribute;
      const arr = attr.array as Float32Array;
      for (let i = 0; i < segPairs.length; i++) {
        const [a, b] = segPairs[i];
        if (nodes[a].round >= limit || nodes[b].round >= limit || a >= maxVisibleId || b >= maxVisibleId) {
          arr[i * 6] = arr[i * 6 + 1] = arr[i * 6 + 2] = 0;
          arr[i * 6 + 3] = arr[i * 6 + 4] = arr[i * 6 + 5] = 0;
        } else if (this.interactMode === "link" && this.linkEditorState.visualSpread) {
          getLinkPreviewNodePosition(this.graph, pos, a, true, this.tmpPrev);
          getLinkPreviewNodePosition(this.graph, pos, b, true, this.tmpNext);
          arr[i * 6] = this.tmpPrev.x; arr[i * 6 + 1] = this.tmpPrev.y; arr[i * 6 + 2] = this.tmpPrev.z;
          arr[i * 6 + 3] = this.tmpNext.x; arr[i * 6 + 4] = this.tmpNext.y; arr[i * 6 + 5] = this.tmpNext.z;
        } else {
          arr[i * 6] = pos[a * 3]; arr[i * 6 + 1] = pos[a * 3 + 1]; arr[i * 6 + 2] = pos[a * 3 + 2];
          arr[i * 6 + 3] = pos[b * 3]; arr[i * 6 + 4] = pos[b * 3 + 1]; arr[i * 6 + 5] = pos[b * 3 + 2];
        }
      }
      attr.needsUpdate = true;
    }

    if (this.grabbedPart === "body" && this.grabbedNodeId >= 0 && this.grabbedNodeId < nodes.length) {
      const o = this.grabbedNodeId * 3;
      this.grabRing.position.set(pos[o], pos[o + 1], pos[o + 2]);
      this.grabRing.visible = true;
    } else if (
      this.grabbedPart === "hood" &&
      this.latestHoodPos &&
      this.grabbedNodeId >= 0 &&
      this.grabbedNodeId * 3 + 2 < this.latestHoodPos.length
    ) {
      const o = this.grabbedNodeId * 3;
      this.tmpPos.set(this.latestHoodPos[o], this.latestHoodPos[o + 1], this.latestHoodPos[o + 2]);
      const hoodInner = this.getHoodInnerGroup();
      if (hoodInner) {
        hoodInner.updateMatrixWorld(true);
        hoodInner.localToWorld(this.tmpPos);
      }
      this.grabRing.position.copy(this.tmpPos);
      this.grabRing.visible = true;
    } else if (
      this.grabbedPart !== "scarf" &&
      this.grabbedPart !== "arms:L" &&
      this.grabbedPart !== "arms:R"
    ) {
      this.grabRing.visible = false;
    }

    if (
      this.bodyVisible &&
      this.interactMode === "orbit" &&
      bodyStitchSelected &&
      selectedBodyNodeId >= 0 &&
      selectedBodyNodeId < nodes.length &&
      nodes[selectedBodyNodeId].round < limit &&
      selectedBodyNodeId < maxVisibleId &&
      this.renderStyle !== "skeleton"
    ) {
      const so = selectedBodyNodeId * 3;
      this.stitchFocusRing.position.set(pos[so], pos[so + 1], pos[so + 2]);
      this.stitchFocusRing.visible = true;
    } else {
      this.stitchFocusRing.visible = false;
    }

    // v2 Solid Knit Cloth (knit-mesh): watertight 2x2 pillowed 3D crochet bead relief + double-sided thick rims
    if (this.bodyVisible && this.renderStyle === "knit-mesh") {
      this.clearBodyKnitMesh();
      this.bodyKnitMesh = buildSolidKnitClothMesh({
        graph: this.graph,
        positions: pos,
        yarnStyle: this.yarnStyle,
        slabRadius: thicknessProfile.body,
        doubleSidedSolid: !isClosedDoll,
        activeRoundLimit: limit,
        closeBottomCap: isClosedDoll,
        closeTopCap: isRound,
        blushTintMap: applyBlushTint ? this.blushTintMap : undefined,
        selectedRound:
          focusActive && this.highlightPartId === "body" ? focusRound : undefined,
        selectedStitchIndex: bodyStitchSelected ? selectedBodyNodeId : undefined,
        highlightNodes:
          bodyStitchSelected && this.selectedStitchGroupSet.size > 0
            ? this.selectedStitchGroupSet
            : undefined,
        partId: "body",
        stitchPartId: "body"
      });
      this.bodyKnitMesh.castShadow = true;
      this.bodyKnitMesh.receiveShadow = true;
      this.bodyKnitMesh.frustumCulled = false;
      this.scene.add(this.bodyKnitMesh);
    } else {
      this.clearBodyKnitMesh();
    }

    // Mode C (skeleton): translucent Yellow Thickness Halo envelope around body Red-Core wire
    // (hidden during C4D Link Edit so candidate vertices & translucent 4-sided quad previews shine crisply!)
    if (
      this.bodyVisible &&
      this.renderStyle === "skeleton" &&
      this.showYellowHalo &&
      this.interactMode !== "link"
    ) {
      this.clearBodyYellowHaloMesh();
      this.bodyYellowHaloMesh = buildYellowHaloShellMesh(
        this.graph,
        pos,
        thicknessProfile.body
      );
      this.bodyYellowHaloMesh.raycast = () => {};
      this.bodyYellowHaloMesh.frustumCulled = false;
      this.scene.add(this.bodyYellowHaloMesh);
    } else {
      this.clearBodyYellowHaloMesh();
    }

    if (this.interactMode === "link") {
      this.linkOverlay.setVisible(true);
      this.linkOverlay.rebuild(this.graph, pos, limit, this.linkEditorState);
    } else {
      this.linkOverlay.setVisible(false);
    }

    this.updateStuffingCore(isClosedDoll, roundCx, roundCz);
    this.updateAssemblyGroup();
    this.updateSurfaceCraftGroup();
    this.updateDrawstringCords();
  }

  private clearBodyKnitMesh(): void {
    if (!this.bodyKnitMesh) return;
    this.scene.remove(this.bodyKnitMesh);
    this.bodyKnitMesh.geometry.dispose();
    if (Array.isArray(this.bodyKnitMesh.material)) {
      for (const m of this.bodyKnitMesh.material) m.dispose();
    } else {
      this.bodyKnitMesh.material.dispose();
    }
    this.bodyKnitMesh = null;
  }

  private clearBodyYellowHaloMesh(): void {
    if (!this.bodyYellowHaloMesh) return;
    this.scene.remove(this.bodyYellowHaloMesh);
    this.bodyYellowHaloMesh.geometry.dispose();
    if (Array.isArray(this.bodyYellowHaloMesh.material)) {
      for (const m of this.bodyYellowHaloMesh.material) m.dispose();
    } else {
      this.bodyYellowHaloMesh.material.dispose();
    }
    this.bodyYellowHaloMesh = null;
  }

  private clearSurfaceCraftGroup(): void {
    if (!this.surfaceCraftGroup) return;
    disposeSurfaceCraftGroup(this.surfaceCraftGroup, this.yarnMaterial);
    this.scene.remove(this.surfaceCraftGroup);
    this.surfaceCraftGroup = null;
  }

  private updateSurfaceCraftGroup(): void {
    const totalR = this.graph?.roundRanges.length ?? 0;
    const hasCraftOrPreview =
      this.surfaceCraft.embroidery.length > 0 ||
      this.surfaceCraft.blushDabs.length > 0 ||
      this.pendingEmbroideryPoints.length > 0 ||
      ((this.interactMode === "embroidery" || this.interactMode === "blush") &&
        this.hoverStitchHole !== null);
    const shouldShow =
      this.bodyVisible &&
      hasCraftOrPreview &&
      Boolean(this.graph) &&
      this.latestPos.length >= (this.graph?.nodes.length ?? 0) * 3 &&
      (this.renderStyle === "yarn" ||
        this.renderStyle === "knit-mesh" ||
        this.renderStyle === "follow") &&
      this.growthStitchCount === undefined &&
      this.activeRoundLimit >= totalR;

    if (!shouldShow) {
      if (this.surfaceCraftGroup) this.surfaceCraftGroup.visible = false;
      return;
    }

    if (this.surfaceCraftDirty || !this.surfaceCraftGroup) {
      this.clearSurfaceCraftGroup();
      const bodyThickness = computeLayerThicknessProfile(this.yarnPlumpness).body;
      const opts: SurfaceCraftBuildOptions = { hostSlabRadius: bodyThickness };
      if (this.interactMode === "embroidery") {
        opts.pendingPoints = this.pendingEmbroideryPoints;
        opts.pendingColor = this.embroideryTool.color;
        opts.pendingSymmetric = this.embroideryTool.symmetric;
        opts.hoverHole = this.hoverStitchHole;
      } else if (this.interactMode === "blush" && this.hoverStitchHole) {
        opts.brushPreview = {
          hole: this.hoverStitchHole,
          radius: this.blushTool.radius,
          color: this.blushTool.color,
          symmetric: this.blushTool.symmetric
        };
      }
      this.surfaceCraftGroup = buildSurfaceCraftSceneGroup(
        this.graph!,
        this.latestPos,
        this.surfaceCraft,
        this.yarnMaterial,
        opts
      );
      this.scene.add(this.surfaceCraftGroup);
      this.surfaceCraftDirty = false;
    } else if (this.surfaceCraftGroup) {
      this.surfaceCraftGroup.visible = true;
    }
  }

  private disposeObjectTree(target: THREE.Object3D): void {
    const sharedMats = new Set<THREE.Material>([
      this.yarnMaterial,
      this.woodMaterial,
      this.drawstringMaterial,
      this.stuffingCoreMaterial
    ]);
    const sharedGeoms = new Set<THREE.BufferGeometry>();
    for (const m of this.instancedMeshes.values()) sharedGeoms.add(m.geometry);
    const disposedGeoms = new Set<THREE.BufferGeometry>();
    const disposedMats = new Set<THREE.Material>();

    target.traverse((obj) => {
      if (obj instanceof THREE.InstancedMesh) {
        obj.dispose();
        const mats = Array.isArray(obj.material) ? obj.material : obj.material ? [obj.material] : [];
        for (const mat of mats) {
          if (!sharedMats.has(mat) && !disposedMats.has(mat)) {
            disposedMats.add(mat);
            mat.dispose();
          }
        }
      } else if (
        obj instanceof THREE.Mesh ||
        obj instanceof THREE.Line ||
        obj instanceof THREE.LineSegments
      ) {
        if (obj.geometry && !sharedGeoms.has(obj.geometry) && !disposedGeoms.has(obj.geometry)) {
          disposedGeoms.add(obj.geometry);
          obj.geometry.dispose();
        }
        const mats = Array.isArray(obj.material) ? obj.material : obj.material ? [obj.material] : [];
        for (const mat of mats) {
          if (!sharedMats.has(mat) && !disposedMats.has(mat)) {
            disposedMats.add(mat);
            mat.dispose();
          }
        }
      }
    });
  }

  private clearAssemblyGroup(): void {
    this.liveScarfSim = null;
    this.liveArmSims = {};
    if (!this.assemblyGroup) return;
    this.disposeObjectTree(this.assemblyGroup);
    this.scene.remove(this.assemblyGroup);
    this.assemblyGroup = null;
  }

  private getAccessoryPhysicsRenderOpts(): AccessoryPhysicsRenderOptions {
    const renderMode: AccessoryRenderMode =
      this.renderStyle === "skeleton"
        ? "skeleton"
        : this.renderStyle === "knit-mesh"
        ? "knit-mesh"
        : "yarn";
    return {
      renderMode,
      showYellowHalo: this.renderStyle === "skeleton" && this.showYellowHalo,
      yarnPlumpness: this.yarnPlumpness
    };
  }

  private getHoodInnerGroup(): THREE.Object3D | null {
    if (!this.assemblyGroup) return null;
    const hoodObj = this.assemblyGroup.children.find((c) => c.userData?.partId === "hood");
    if (!hoodObj) return null;
    if (
      hoodObj.children.length === 1 &&
      (Math.abs(hoodObj.rotation.x) > 1e-5 ||
        Math.abs(hoodObj.rotation.y) > 1e-5 ||
        Math.abs(hoodObj.rotation.z) > 1e-5 ||
        hoodObj.position.lengthSq() > 1e-6)
    ) {
      return hoodObj.children[0];
    }
    return hoodObj;
  }

  /**
   * 60 FPS in-place hood mesh swap while interactively tugging the aviator hood (< 0.5ms),
   * avoiding full VoxelSDF/scarf assembly rebuilds on every pointer move!
   */
  private updateLiveHoodInPlace(): boolean {
    if (
      !this.assemblyGroup ||
      !this.lastLandmarks ||
      !this.latestHoodPos ||
      !this.visibleAccessoryIds.has("hood")
    ) {
      return false;
    }
    const hoodCompiled = this.compiledAccessories.find((c) => c.part.mount === "snowman-hood");
    if (!hoodCompiled) return false;
    const oldHood = this.assemblyGroup.children.find((c) => c.userData?.partId === "hood");
    if (!oldHood) return false;

    const opts = this.getAccessoryPhysicsRenderOpts();
    const profile = computeLayerThicknessProfile(this.yarnPlumpness);
    const accStitchSel =
      this.selectedStitch && this.selectedStitch.partId === "hood" ? this.selectedStitch : null;
    const partHi =
      accStitchSel !== null || this.highlightPartId === "hood" ? this.selectedRound : -1;
    const partStitchHi = accStitchSel ? accStitchSel.nodeId : -1;

    const hoodGroup = buildAviatorHoodGroup(
      hoodCompiled,
      this.lastLandmarks,
      this.geomLib,
      this.yarnMaterial,
      this.yarnStyle,
      this.latestHoodPos,
      partHi,
      partStitchHi,
      opts.renderMode,
      opts.showYellowHalo,
      profile.hood
    );

    const tf = this.resolvePartTransform("hood");
    const yawRad = ((tf.yawDeg ?? 0) * Math.PI) / 180;
    const rollRad = ((tf.rollDeg ?? 0) * Math.PI) / 180;
    let nextHoodObj: THREE.Object3D = hoodGroup;
    if (yawRad !== 0 || rollRad !== 0) {
      const hc = this.lastLandmarks.headCenter;
      const hoodPivot = new THREE.Group();
      hoodPivot.position.copy(hc);
      hoodGroup.position.set(-hc.x, -hc.y, -hc.z);
      hoodPivot.add(hoodGroup);
      hoodPivot.rotation.set(0, yawRad, rollRad);
      nextHoodObj = hoodPivot;
    }
    nextHoodObj.name = "hood";
    nextHoodObj.userData.partId = "hood";
    nextHoodObj.traverse((child) => {
      child.userData.partId = "hood";
    });

    this.assemblyGroup.remove(oldHood);
    this.disposeObjectTree(oldHood);
    this.assemblyGroup.add(nextHoodObj);
    return true;
  }

  /**
   * 60 FPS stateful XPBD step & zero-leak local mesh swap for live scarf & forked twig arm tugging!
   */
  private stepLiveAccessoryTugs(): void {
    if (!this.assemblyGroup || !this.assemblyGroup.visible) return;
    const opts = this.getAccessoryPhysicsRenderOpts();

    // 1. Live Knitted Neck Scarf Tug & Gravity Drape Return
    if (this.liveScarfSim) {
      if (this.liveScarfSim.isActive() && this.lastLandmarks) {
        this.liveScarfSim.step(3);
        const sol = this.liveScarfSim.toSolution();
        const finGroup = this.assemblyGroup.children.find((c) => c.userData?.partId === "finishing");
        if (finGroup) {
          const oldScarf = finGroup.children.find((c) => c.name === "physics-neck-scarf");
          const dressedShell = this.assemblyGroup.userData.dressedShell as CollisionShell | undefined;
          const nextScarf = renderNeckScarfFromSolution(
            sol,
            this.lastLandmarks,
            this.geomLib,
            this.yarnMaterial,
            this.yarnStyle,
            this.resolvePartTransform("finishing"),
            dressedShell,
            opts
          );
          nextScarf.userData.partId = "finishing";
          nextScarf.traverse((child) => {
            child.userData.partId = "finishing";
          });
          if (oldScarf) {
            finGroup.remove(oldScarf);
            this.disposeObjectTree(oldScarf);
          }
          finGroup.add(nextScarf);
        }
        if (this.grabbedPart === "scarf") {
          const gp = this.liveScarfSim.getGrabbedPosition();
          if (gp) {
            this.grabRing.position.copy(gp);
            this.grabRing.visible = true;
          }
        }
      } else {
        this.liveScarfSim = null;
      }
    }

    // 2. Live Left & Right Forked Twig Arm Elastic Bend & Spring-Back
    for (const sideId of ["arms:L", "arms:R"] as const) {
      const sim = this.liveArmSims[sideId];
      if (!sim) continue;
      if (sim.isActive()) {
        sim.step(3);
        const sol = sim.toSolution();
        const armPivot = this.assemblyGroup.children.find((c) => c.userData?.partId === sideId);
        if (armPivot) {
          const shoulder =
            (armPivot.userData.shoulder as THREE.Vector3 | undefined) ?? armPivot.position;
          const baseColor = (armPivot.userData.baseColor as string | undefined) ?? "#5c4033";
          const sideTf = this.resolvePartTransform(sideId);
          const nextArm = renderTwigArmFromSolution(
            sol,
            baseColor,
            { ...sideTf, pitchDeg: 0 },
            this.geomLib,
            this.yarnMaterial,
            this.yarnStyle,
            opts
          );
          nextArm.position.set(-shoulder.x, -shoulder.y, -shoulder.z);
          nextArm.userData.partId = sideId;
          nextArm.traverse((child) => {
            child.userData.partId = sideId;
          });
          while (armPivot.children.length > 0) {
            const old = armPivot.children[0];
            armPivot.remove(old);
            this.disposeObjectTree(old);
          }
          armPivot.add(nextArm);
          armPivot.userData.solution = sol;

          if (this.grabbedPart === sideId) {
            const gp = sim.getGrabbedPosition();
            if (gp) {
              nextArm.updateMatrixWorld(true);
              this.grabRing.position.copy(gp);
              nextArm.localToWorld(this.grabRing.position);
              this.grabRing.visible = true;
            }
          }
        }
      } else {
        delete this.liveArmSims[sideId];
      }
    }
  }

  private updateAssemblyGroup(): void {
    const hasAnything =
      (this.compiledAccessories.length > 0 && this.visibleAccessoryIds.size > 0) ||
      this.showSnowmanFinishing;
    if (!hasAnything) {
      this.clearAssemblyGroup();
      this.clearSelectionBoxes();
      this.lastLandmarks = null;
      this.transformControls.detach();
      return;
    }

    const totalR = this.graph?.roundRanges.length ?? 0;
    const shouldShow =
      Boolean(this.graph) &&
      this.growthStitchCount === undefined &&
      this.activeRoundLimit >= totalR;

    if (!shouldShow) {
      if (this.assemblyGroup) this.assemblyGroup.visible = false;
      if (this.selectionBox) this.selectionBox.visible = false;
      if (this.mirrorSelectionBox) this.mirrorSelectionBox.visible = false;
      this.transformControls.detach();
      return;
    }

    const lm = extractSnowmanLandmarks(this.graph!, this.latestPos);
    if (!lm) {
      if (this.assemblyGroup) this.assemblyGroup.visible = false;
      if (this.selectionBox) this.selectionBox.visible = false;
      if (this.mirrorSelectionBox) this.mirrorSelectionBox.visible = false;
      this.transformControls.detach();
      return;
    }

    let movedEnough = !this.lastLandmarks || !this.assemblyGroup;
    if (!movedEnough && this.lastLandmarks) {
      const d =
        this.lastLandmarks.headCenter.distanceTo(lm.headCenter) +
        this.lastLandmarks.bellyCenter.distanceTo(lm.bellyCenter) +
        Math.abs(this.lastLandmarks.headRadius - lm.headRadius) +
        Math.abs(this.lastLandmarks.bellyRadius - lm.bellyRadius) +
        Math.abs(this.lastLandmarks.neckY - lm.neckY);
      if (d > 0.05) movedEnough = true;
    }

    if (this.assemblyDirty || movedEnough) {
      this.clearAssemblyGroup();
      const accStitchSel =
        this.selectedStitch && this.selectedStitch.partId !== "body"
          ? this.selectedStitch
          : null;
      const accessoryRenderMode: AccessoryRenderMode =
        this.renderStyle === "skeleton"
          ? "skeleton"
          : this.renderStyle === "knit-mesh"
          ? "knit-mesh"
          : "yarn";
      this.assemblyGroup = buildSnowmanAssemblySceneGroup(
        this.compiledAccessories,
        this.visibleAccessoryIds,
        this.showSnowmanFinishing,
        lm,
        this.geomLib,
        this.yarnMaterial,
        this.woodMaterial,
        this.yarnStyle,
        this.latestHoodPos,
        accStitchSel ? accStitchSel.partId : this.highlightPartId,
        this.selectedRound,
        this.partTransforms,
        false,
        accStitchSel ? accStitchSel.nodeId : -1,
        this.latestPos,
        this.graph!,
        {
          renderMode: accessoryRenderMode,
          showYellowHalo: this.renderStyle === "skeleton" && this.showYellowHalo,
          yarnPlumpness: this.yarnPlumpness,
          selectedStitch: accStitchSel
            ? { partId: accStitchSel.partId, nodeId: accStitchSel.nodeId }
            : null
        }
      );
      this.scene.add(this.assemblyGroup);
      this.lastLandmarks = lm;
      this.lastBuiltHoodPos = this.latestHoodPos ? new Float32Array(this.latestHoodPos) : null;
      this.assemblyDirty = false;
      this.syncSelectionBox();
      this.syncGizmoPivot();
    } else if (this.assemblyGroup) {
      this.assemblyGroup.visible = true;
      if (this.selectionBox) this.selectionBox.visible = true;
      if (this.mirrorSelectionBox) this.mirrorSelectionBox.visible = true;
    }
  }

  private clearDrawstringMeshes(): void {
    while (this.drawstringGroup.children.length > 0) {
      const ch = this.drawstringGroup.children[0] as THREE.Mesh;
      this.drawstringGroup.remove(ch);
      ch.geometry.dispose();
    }
  }

  /**
   * Renders the two braided 70-ch drawstring cords weaving in-and-out through
   * the drawstring eyelet round (e.g. R13 of the Waffle Earphone Pouch) and exiting
   * on opposite sides with natural wooden toggle beads!
   */
  private updateDrawstringCords(): void {
    this.clearDrawstringMeshes();
    this.drawstringGroup.visible = this.bodyVisible;
    if (
      !this.bodyVisible ||
      !this.graph ||
      this.graph.drawstringRound < 0 ||
      this.graph.drawstringRound >= this.activeRoundLimit ||
      this.renderStyle === "skeleton" ||
      this.latestPos.length === 0
    ) {
      return;
    }

    const rIdx = this.graph.drawstringRound;
    const range = this.graph.roundRanges[rIdx];
    if (!range || range.count < 8) return;
    if (this.growthStitchCount !== undefined && this.growthStitchCount < range.start + range.count) return;

    const pos = this.latestPos;
    const nodes = this.graph.nodes;

    // Compute center & average Y of drawstring eyelet band (mid-height of R13 posts!)
    let rcx = 0, rcy = 0, rcz = 0;
    const ringPts: THREE.Vector3[] = [];
    for (let k = 0; k < range.count; k++) {
      const id = range.start + k;
      const nd = nodes[id];
      const o = id * 3;
      let mx = pos[o], my = pos[o + 1], mz = pos[o + 2];
      if (nd.parents.length > 0) {
        const po = nd.parents[0] * 3;
        mx = 0.5 * (mx + pos[po]);
        my = 0.5 * (my + pos[po + 1]);
        mz = 0.5 * (mz + pos[po + 2]);
      }
      rcx += mx; rcy += my; rcz += mz;
      ringPts.push(new THREE.Vector3(mx, my, mz));
    }
    rcx /= range.count; rcy /= range.count; rcz /= range.count;

    // Weave alternating outside/inside every 2 stitches around the eyelet band
    const wovenPts: THREE.Vector3[] = [];
    for (let k = 0; k < range.count; k++) {
      const p = ringPts[k].clone();
      const rx = p.x - rcx;
      const rz = p.z - rcz;
      const rLen = Math.hypot(rx, rz) + 1e-5;
      const weaveOffset = Math.floor(k / 2) % 2 === 0 ? 0.42 : -0.26;
      p.x += (rx / rLen) * weaveOffset;
      p.z += (rz / rLen) * weaveOffset;
      wovenPts.push(p);
    }

    const cordRadius = 0.24 * Math.max(0.85, this.yarnPlumpness);
    const cordColor = this.graph.rounds[rIdx]?.color || "#faf3e3";
    this.drawstringMaterial.color.set(cordColor);

    const buildArcUvTube = (curve: THREE.CatmullRomCurve3, segs: number, rad: number, closed: boolean) => {
      const g = new THREE.TubeGeometry(curve, segs, rad, 7, closed);
      const uv = g.getAttribute("uv") as THREE.BufferAttribute;
      const uScale = Math.max(1, curve.getLength() * 0.95);
      for (let i = 0; i < uv.count; i++) uv.setX(i, uv.getX(i) * uScale);
      uv.needsUpdate = true;
      return g;
    };

    // Closed woven ring inside the eyelets
    const ringCurve = new THREE.CatmullRomCurve3(wovenPts, true, "centripetal", 0.5);
    const ringMesh = new THREE.Mesh(
      buildArcUvTube(ringCurve, Math.min(84, range.count * 2), cordRadius, true),
      this.drawstringMaterial
    );
    ringMesh.castShadow = true;
    ringMesh.receiveShadow = true;
    this.drawstringGroup.add(ringMesh);

    // Twin left & right pull-loop cords extending gracefully outward & upward (longer when cinched tighter!)
    const pullLen = 3.2 + this.drawstringAmount * 4.4;
    const exitSides = [0, Math.floor(range.count / 2)];
    for (const exitIdx of exitSides) {
      const anchorA = wovenPts[exitIdx];
      const anchorB = wovenPts[(exitIdx + 1) % range.count];
      const dirX = anchorA.x - rcx;
      const dirZ = anchorA.z - rcz;
      const dLen = Math.hypot(dirX, dirZ) + 1e-5;
      const ux = dirX / dLen;
      const uz = dirZ / dLen;

      const tipX = anchorA.x + ux * (pullLen * 0.82);
      const tipY = anchorA.y + pullLen * 0.76;
      const tipZ = anchorA.z + uz * (pullLen * 0.82);

      // Double-strand loop cord exiting side & meeting at wooden bead
      const loopCurve = new THREE.CatmullRomCurve3([
        anchorA.clone(),
        new THREE.Vector3(
          anchorA.x + ux * pullLen * 0.44 - uz * 0.35,
          anchorA.y + pullLen * 0.46,
          anchorA.z + uz * pullLen * 0.44 + ux * 0.35
        ),
        new THREE.Vector3(tipX, tipY, tipZ),
        new THREE.Vector3(
          anchorB.x + ux * pullLen * 0.44 + uz * 0.35,
          anchorB.y + pullLen * 0.44,
          anchorB.z + uz * pullLen * 0.44 - ux * 0.35
        ),
        anchorB.clone()
      ]);

      const loopMesh = new THREE.Mesh(
        buildArcUvTube(loopCurve, 26, cordRadius * 0.94, false),
        this.drawstringMaterial
      );
      loopMesh.castShadow = true;
      loopMesh.receiveShadow = true;
      this.drawstringGroup.add(loopMesh);

      // Natural wooden bead right near the drawstring loop tip (just like the reference photo!)
      const bead = new THREE.Mesh(new THREE.SphereGeometry(cordRadius * 2.1, 14, 12), this.woodMaterial);
      bead.castShadow = true;
      bead.receiveShadow = true;
      bead.scale.set(1.0, 0.82, 1.0);
      bead.position.set(
        anchorA.x + ux * (pullLen * 0.72),
        anchorA.y + pullLen * 0.68,
        anchorA.z + uz * (pullLen * 0.72)
      );
      this.drawstringGroup.add(bead);
    }
  }

  private bindPointerEvents(): void {
    const dom = this.renderer.domElement;

    const updatePointer = (ev: MouseEvent) => {
      const rect = dom.getBoundingClientRect();
      this.pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
      this.pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
    };

    const pickNearestNode = (): number => {
      if (!this.graph || this.latestPos.length === 0) return -1;
      this.raycaster.setFromCamera(this.pointer, this.camera);
      const ray = this.raycaster.ray;
      const nodes = this.graph.nodes;
      let bestId = -1;
      let bestDist = 0.85;
      let bestCamDist = Infinity;

      const v = new THREE.Vector3();
      for (let i = 0; i < nodes.length; i++) {
        if (nodes[i].round >= this.activeRoundLimit) continue;
        v.set(this.latestPos[i * 3], this.latestPos[i * 3 + 1], this.latestPos[i * 3 + 2]);
        const dRay = ray.distanceToPoint(v);
        if (dRay < bestDist) {
          const dCam = v.distanceTo(this.camera.position);
          if (dCam < bestCamDist) {
            bestCamDist = dCam;
            bestId = i;
          }
        }
      }
      return bestId;
    };

    const pickAccessoryPart = (): string | null => {
      if (!this.assemblyGroup || !this.assemblyGroup.visible) return null;
      this.raycaster.setFromCamera(this.pointer, this.camera);
      const hits = this.raycaster.intersectObjects(this.assemblyGroup.children, true);
      for (const h of hits) {
        let cur: THREE.Object3D | null = h.object;
        while (cur && cur !== this.assemblyGroup) {
          if (typeof cur.userData?.partId === "string") {
            return cur.userData.partId as string;
          }
          cur = cur.parent;
        }
      }
      return null;
    };

    const holesEqual = (a: StitchHoleRef | null, b: StitchHoleRef | null): boolean => {
      if (a === b) return true;
      if (!a || !b) return false;
      return a.round === b.round && a.indexInRound === b.indexInRound;
    };

    const getVisibleBodyPickTargets = (): THREE.Object3D[] => {
      if (!this.bodyVisible) return [];
      if (this.renderStyle === "knit-mesh") {
        return this.bodyKnitMesh && this.bodyKnitMesh.visible ? [this.bodyKnitMesh] : [];
      }
      return Array.from(this.instancedMeshes.values()).filter((m) => m.visible);
    };

    const pickFrontStitchHole = (): StitchHoleRef | null => {
      if (!this.graph || this.latestPos.length < this.graph.nodes.length * 3) return null;
      this.raycaster.setFromCamera(this.pointer, this.camera);
      const bodyMeshes = getVisibleBodyPickTargets();
      const hits = this.raycaster.intersectObjects(bodyMeshes, false);
      const nodes = this.graph.nodes;
      if (hits.length > 0) {
        const hp = hits[0].point;
        let bestId = -1;
        let bestD2 = Infinity;
        for (let i = 0; i < nodes.length; i++) {
          if (nodes[i].round >= this.activeRoundLimit) continue;
          const o = i * 3;
          const dx = this.latestPos[o] - hp.x;
          const dy = this.latestPos[o + 1] - hp.y;
          const dz = this.latestPos[o + 2] - hp.z;
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 < bestD2) {
            bestD2 = d2;
            bestId = i;
          }
        }
        if (bestId >= 0) {
          return { round: nodes[bestId].round, indexInRound: nodes[bestId].indexInRound };
        }
      }
      const fallbackId = pickNearestNode();
      if (fallbackId >= 0) {
        return { round: nodes[fallbackId].round, indexInRound: nodes[fallbackId].indexInRound };
      }
      return null;
    };

    const snapSelectedPartToSurface = (liveDragging: boolean): boolean => {
      if (!this.selectedPartId || !this.lastLandmarks) return false;
      const id = this.selectedPartId;
      const { baseId, side } = parsePartId(id);
      this.raycaster.setFromCamera(this.pointer, this.camera);
      const targets: THREE.Object3D[] = getVisibleBodyPickTargets();
      if ((baseId === "goggles" || baseId === "earmuffs") && this.assemblyGroup) {
        const hoodObj = this.assemblyGroup.children.find((c) => c.userData?.partId === "hood");
        if (hoodObj) targets.push(hoodObj);
      }
      const hits = this.raycaster.intersectObjects(targets, true);
      if (hits.length === 0) return false;
      const p = hits[0].point;
      const lm = this.lastLandmarks;
      const curTf = this.resolvePartTransform(id);
      const curAnchor = this.getLivePartAnchor(id, lm, curTf);
      const next: PartTransform = { ...curTf };

      // Snap directly onto the exact clicked surface hit point relative to live mounted position (zero extra standoff gap!)
      const dx = p.x - curAnchor.x;
      const deltaOutward = side === -1 ? -dx : dx;
      next.offsetX = Math.max(-2.5, Math.min(2.5, Number((curTf.offsetX + deltaOutward).toFixed(2))));
      next.offsetY = Math.max(-3.0, Math.min(3.0, Number((curTf.offsetY + (p.y - curAnchor.y)).toFixed(2))));
      next.offsetZ = Math.max(-3.0, Math.min(3.0, Number((curTf.offsetZ + (p.z - curAnchor.z)).toFixed(2))));

      this.partTransforms = applySymmetryTransform(this.partTransforms, id, next, this.symmetryEnabled);
      this.assemblyDirty = true;
      this.refreshInstances();
      this.callbacks.onPartTransformChange?.(id, next, liveDragging);
      return true;
    };

    const updateHoverHole = (hole: StitchHoleRef | null) => {
      if (holesEqual(hole, this.hoverStitchHole)) return;
      this.hoverStitchHole = hole;
      this.callbacks.onHoverStitchHole?.(hole);
      this.surfaceCraftDirty = true;
      this.updateSurfaceCraftGroup();
    };

    const pickAny3DPartAtPointer = (): string | null => {
      this.raycaster.setFromCamera(this.pointer, this.camera);
      let bestAccDist = Infinity;
      let accPartId: string | null = null;
      if (this.assemblyGroup && this.assemblyGroup.visible) {
        const accHits = this.raycaster.intersectObjects(this.assemblyGroup.children, true);
        for (const h of accHits) {
          let cur: THREE.Object3D | null = h.object;
          while (cur && cur !== this.assemblyGroup) {
            if (typeof cur.userData?.partId === "string") {
              bestAccDist = h.distance;
              accPartId = cur.userData.partId as string;
              break;
            }
            cur = cur.parent;
          }
          if (accPartId !== null) break;
        }
      }
      let bestBodyDist = Infinity;
      if (this.bodyVisible && this.graph && this.renderStyle !== "skeleton") {
        const bodyMeshes = getVisibleBodyPickTargets();
        const bodyHits = this.raycaster.intersectObjects(bodyMeshes, false);
        if (bodyHits.length > 0) {
          bestBodyDist = bodyHits[0].distance;
        }
      }
      if (accPartId !== null && bestAccDist <= bestBodyDist) return accPartId;
      if (bestBodyDist < Infinity) return "body";
      return null;
    };

    const cancelLongPress = () => {
      if (this.longPressTimer) {
        window.clearTimeout(this.longPressTimer);
        this.longPressTimer = 0;
      }
    };

    dom.addEventListener("contextmenu", (ev) => {
      if (this.interactMode === "embroidery" || this.interactMode === "link") {
        ev.preventDefault();
        return;
      }
      if (this.interactMode === "orbit") {
        const moveDist = Math.hypot(ev.clientX - this.rightDownXY.x, ev.clientY - this.rightDownXY.y);
        if (moveDist < 6) {
          updatePointer(ev);
          const hitPart = pickAny3DPartAtPointer();
          if (hitPart) {
            ev.preventDefault();
            this.callbacks.onPartContextMenu?.(hitPart, ev.clientX, ev.clientY);
          }
        }
      }
    });

    const getScarfWorldNodes = (): readonly THREE.Vector3[] | null => {
      if (!this.showSnowmanFinishing || !this.assemblyGroup || !this.assemblyGroup.visible) {
        return null;
      }
      if (this.liveScarfSim) return this.liveScarfSim.getNodePositions();
      const finGroup = this.assemblyGroup.children.find((c) => c.userData?.partId === "finishing");
      const scarfObj = finGroup?.children.find((c) => c.name === "physics-neck-scarf");
      const sol = scarfObj?.userData?.solution as NeckScarfSolution | undefined;
      if (!sol) return null;
      return [...sol.collar, ...sol.tailA, ...sol.tailB];
    };

    const getArmWorldNodes = (
      sideId: "arms:L" | "arms:R"
    ): { inner: THREE.Object3D; pts: THREE.Vector3[] } | null => {
      if (!this.assemblyGroup || !this.assemblyGroup.visible) return null;
      const armPivot = this.assemblyGroup.children.find((c) => c.userData?.partId === sideId);
      if (!armPivot || armPivot.children.length === 0) return null;
      const inner = armPivot.children[0];
      inner.updateMatrixWorld(true);
      const sim = this.liveArmSims[sideId];
      let rawPts: readonly THREE.Vector3[];
      if (sim) {
        rawPts = sim.getNodePositions();
      } else {
        const sol = armPivot.userData.solution as TwigArmSolution | undefined;
        if (!sol) return null;
        rawPts = [...sol.stem, ...sol.upper.slice(1), ...sol.lower.slice(1)];
      }
      return {
        inner,
        pts: rawPts.map((p) => inner.localToWorld(p.clone()))
      };
    };

    const nearestInList = (
      pts: readonly THREE.Vector3[],
      targetPt: THREE.Vector3,
      startIdx = 0
    ): { idx: number; dist: number; pos: THREE.Vector3 } | null => {
      let bestIdx = -1;
      let bestD2 = Infinity;
      for (let i = startIdx; i < pts.length; i++) {
        const d2 = pts[i].distanceToSquared(targetPt);
        if (d2 < bestD2) {
          bestD2 = d2;
          bestIdx = i;
        }
      }
      if (bestIdx < 0) return null;
      return { idx: bestIdx, dist: Math.sqrt(bestD2), pos: pts[bestIdx].clone() };
    };

    const nearestBodyToPoint = (
      targetPt: THREE.Vector3
    ): { nodeId: number; pos: THREE.Vector3 } | null => {
      if (!this.bodyVisible || !this.graph || this.latestPos.length < 3) return null;
      const nodes = this.graph.nodes;
      let bestId = -1;
      let bestD2 = Infinity;
      for (let i = 0; i < nodes.length; i++) {
        if (nodes[i].round >= this.activeRoundLimit) continue;
        const o = i * 3;
        const dx = this.latestPos[o] - targetPt.x;
        const dy = this.latestPos[o + 1] - targetPt.y;
        const dz = this.latestPos[o + 2] - targetPt.z;
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < bestD2) {
          bestD2 = d2;
          bestId = i;
        }
      }
      if (bestId < 0) return null;
      const o = bestId * 3;
      return {
        nodeId: bestId,
        pos: new THREE.Vector3(this.latestPos[o], this.latestPos[o + 1], this.latestPos[o + 2])
      };
    };

    const nearestHoodToPoint = (
      targetPt: THREE.Vector3
    ): { nodeId: number; pos: THREE.Vector3 } | null => {
      if (
        !this.visibleAccessoryIds.has("hood") ||
        !this.latestHoodPos ||
        this.latestHoodPos.length < 3
      ) {
        return null;
      }
      const hoodInner = this.getHoodInnerGroup();
      if (hoodInner) hoodInner.updateMatrixWorld(true);
      const count = Math.floor(this.latestHoodPos.length / 3);
      const v = new THREE.Vector3();
      const bestPos = new THREE.Vector3();
      let bestId = -1;
      let bestD2 = Infinity;
      for (let i = 0; i < count; i++) {
        const o = i * 3;
        v.set(this.latestHoodPos[o], this.latestHoodPos[o + 1], this.latestHoodPos[o + 2]);
        if (hoodInner) hoodInner.localToWorld(v);
        const d2 = v.distanceToSquared(targetPt);
        if (d2 < bestD2) {
          bestD2 = d2;
          bestId = i;
          bestPos.copy(v);
        }
      }
      if (bestId < 0) return null;
      return { nodeId: bestId, pos: bestPos };
    };

    const pickNearestTugTarget = (): {
      part: TugPartId;
      nodeId: number;
      pos: THREE.Vector3;
    } | null => {
      this.raycaster.setFromCamera(this.pointer, this.camera);

      // Phase 1: True front-most visible surface ray hit (guarantees clicking scarf/hood/arm
      // never pierces through to a body stitch behind it, and sewn rigid parts flex their host!).
      let bestAccDist = Infinity;
      let accPartId: string | null = null;
      let accHitPt: THREE.Vector3 | null = null;
      if (this.assemblyGroup && this.assemblyGroup.visible && this.renderStyle !== "skeleton") {
        const accHits = this.raycaster.intersectObjects(this.assemblyGroup.children, true);
        for (const h of accHits) {
          let cur: THREE.Object3D | null = h.object;
          while (cur && cur !== this.assemblyGroup) {
            if (typeof cur.userData?.partId === "string") {
              bestAccDist = h.distance;
              accPartId = cur.userData.partId as string;
              accHitPt = h.point.clone();
              break;
            }
            cur = cur.parent;
          }
          if (accPartId !== null) break;
        }
      }

      let bestBodyDist = Infinity;
      let bodyHitPt: THREE.Vector3 | null = null;
      if (this.bodyVisible && this.graph && this.renderStyle !== "skeleton") {
        const bodyMeshes = getVisibleBodyPickTargets();
        const bodyHits = this.raycaster.intersectObjects(bodyMeshes, false);
        if (bodyHits.length > 0) {
          bestBodyDist = bodyHits[0].distance;
          bodyHitPt = bodyHits[0].point.clone();
        }
      }

      if (accPartId !== null && accHitPt && bestAccDist <= bestBodyDist + 0.08) {
        if (accPartId === "finishing") {
          const scarfNodes = getScarfWorldNodes();
          const near = scarfNodes ? nearestInList(scarfNodes, accHitPt, 0) : null;
          if (near && near.dist < 1.35) {
            return { part: "scarf", nodeId: near.idx, pos: near.pos };
          }
          // Clicking wooden belly buttons tugs the live body stitches underneath!
          const b = nearestBodyToPoint(accHitPt);
          if (b) return { part: "body", nodeId: b.nodeId, pos: b.pos };
        } else if (accPartId === "arms:L" || accPartId === "arms:R") {
          const armData = getArmWorldNodes(accPartId);
          const near = armData ? nearestInList(armData.pts, accHitPt, 1) : null;
          if (near) return { part: accPartId, nodeId: near.idx, pos: near.pos };
        } else if (accPartId === "hood") {
          const h = nearestHoodToPoint(accHitPt);
          if (h) return { part: "hood", nodeId: h.nodeId, pos: h.pos };
        } else if (accPartId.startsWith("earmuffs") || accPartId.startsWith("goggles")) {
          // Pulling sewn earmuffs / goggles pulls the live hood stitches underneath (or body if hood hidden)
          const h = nearestHoodToPoint(accHitPt);
          if (h) return { part: "hood", nodeId: h.nodeId, pos: h.pos };
          const b = nearestBodyToPoint(accHitPt);
          if (b) return { part: "body", nodeId: b.nodeId, pos: b.pos };
        } else {
          // Carrot nose or other body-sewn accessory -> pull host body stitches elastically!
          const b = nearestBodyToPoint(accHitPt);
          if (b) return { part: "body", nodeId: b.nodeId, pos: b.pos };
        }
      } else if (bodyHitPt && bestBodyDist < Infinity) {
        const b = nearestBodyToPoint(bodyHitPt);
        if (b) return { part: "body", nodeId: b.nodeId, pos: b.pos };
      }

      // Phase 2: Fallback nearest live node scan across ALL parts (supports skeleton mode & yarn edges)
      const ray = this.raycaster.ray;
      let bestTarget: { part: TugPartId; nodeId: number; pos: THREE.Vector3 } | null = null;
      let bestCamDist = Infinity;
      const consider = (part: TugPartId, nodeId: number, pt: THREE.Vector3, maxRayDist: number) => {
        const dRay = ray.distanceToPoint(pt);
        if (dRay < maxRayDist) {
          const dCam = pt.distanceTo(this.camera.position);
          if (dCam < bestCamDist) {
            bestCamDist = dCam;
            bestTarget = { part, nodeId, pos: pt.clone() };
          }
        }
      };

      const scarfNodes = getScarfWorldNodes();
      if (scarfNodes) {
        for (let i = 0; i < scarfNodes.length; i++) {
          consider("scarf", i, scarfNodes[i], 0.95);
        }
      }
      for (const sideId of ["arms:L", "arms:R"] as const) {
        const armData = getArmWorldNodes(sideId);
        if (armData) {
          for (let i = 1; i < armData.pts.length; i++) {
            consider(sideId, i, armData.pts[i], 0.85);
          }
        }
      }
      if (this.visibleAccessoryIds.has("hood") && this.latestHoodPos && this.latestHoodPos.length >= 3) {
        const hoodInner = this.getHoodInnerGroup();
        if (hoodInner) hoodInner.updateMatrixWorld(true);
        const count = Math.floor(this.latestHoodPos.length / 3);
        const v = new THREE.Vector3();
        for (let i = 0; i < count; i++) {
          const o = i * 3;
          v.set(this.latestHoodPos[o], this.latestHoodPos[o + 1], this.latestHoodPos[o + 2]);
          if (hoodInner) hoodInner.localToWorld(v);
          consider("hood", i, v, 0.88);
        }
      }
      if (this.bodyVisible && this.graph && this.latestPos.length >= 3) {
        const nodes = this.graph.nodes;
        const v = new THREE.Vector3();
        for (let i = 0; i < nodes.length; i++) {
          if (nodes[i].round >= this.activeRoundLimit) continue;
          const o = i * 3;
          v.set(this.latestPos[o], this.latestPos[o + 1], this.latestPos[o + 2]);
          consider("body", i, v, 0.85);
        }
      }
      return bestTarget;
    };

    dom.addEventListener("pointerdown", (ev) => {
      cancelLongPress();
      this.longPressTriggered = false;
      this.pointerDownXY = { x: ev.clientX, y: ev.clientY };
      if (ev.button === 2) {
        this.rightDownXY = { x: ev.clientX, y: ev.clientY };
      }
      updatePointer(ev);
      if (this.isGizmoDragging || this.transformControls.axis !== null) return;

      if (this.interactMode === "tug" || (this.interactMode === "orbit" && ev.shiftKey)) {
        const target = pickNearestTugTarget();
        if (target) {
          dom.setPointerCapture(ev.pointerId);
          this.controls.enabled = false;
          this.grabbedPart = target.part;
          this.grabbedNodeId = target.nodeId;
          const camDir = new THREE.Vector3();
          this.camera.getWorldDirection(camDir);
          this.dragPlane.setFromNormalAndCoplanarPoint(camDir.negate(), target.pos);
          this.grabRing.position.copy(target.pos);
          this.grabRing.visible = true;

          if (target.part === "body") {
            this.callbacks.onGrabStart(target.nodeId, target.pos.x, target.pos.y, target.pos.z, "body");
          } else if (target.part === "hood") {
            const solverPt = target.pos.clone();
            const hoodInner = this.getHoodInnerGroup();
            if (hoodInner) {
              hoodInner.updateMatrixWorld(true);
              hoodInner.worldToLocal(solverPt);
            }
            this.hoodTugSettleFrames = 0;
            this.callbacks.onGrabStart(target.nodeId, solverPt.x, solverPt.y, solverPt.z, "hood");
          } else if (target.part === "scarf") {
            if (!this.liveScarfSim && this.assemblyGroup) {
              const finGroup = this.assemblyGroup.children.find((c) => c.userData?.partId === "finishing");
              const scarfObj = finGroup?.children.find((c) => c.name === "physics-neck-scarf");
              const sol = scarfObj?.userData?.solution as NeckScarfSolution | undefined;
              if (sol) {
                const finTf = this.resolvePartTransform("finishing");
                const sc = Math.max(0.6, Math.min(1.6, finTf.scale || 1));
                const profile = computeLayerThicknessProfile(this.yarnPlumpness);
                const dressedShell = this.assemblyGroup.userData.dressedShell as CollisionShell | undefined;
                this.liveScarfSim = new LiveScarfTugSim(sol, sc, Math.max(0.12, profile.scarf * 0.72) * sc, dressedShell);
              }
            }
            this.liveScarfSim?.startGrab(target.nodeId, target.pos.x, target.pos.y, target.pos.z);
          } else if (target.part === "arms:L" || target.part === "arms:R") {
            const sideId = target.part;
            const armPivot = this.assemblyGroup?.children.find((c) => c.userData?.partId === sideId);
            if (!this.liveArmSims[sideId] && armPivot) {
              const sol = armPivot.userData.solution as TwigArmSolution | undefined;
              if (sol) {
                const sideTf = this.resolvePartTransform(sideId);
                const sc = Math.max(0.5, Math.min(1.8, sideTf.scale || 1));
                const profile = computeLayerThicknessProfile(this.yarnPlumpness);
                const dressedShell = this.assemblyGroup?.userData.dressedShell as CollisionShell | undefined;
                this.liveArmSims[sideId] = new LiveTwigArmTugSim(sol, Math.max(0.10, profile.arm * sc), dressedShell);
              }
            }
            const localPt = target.pos.clone();
            if (armPivot && armPivot.children.length > 0) {
              armPivot.children[0].updateMatrixWorld(true);
              armPivot.children[0].worldToLocal(localPt);
            }
            this.liveArmSims[sideId]?.startGrab(target.nodeId, localPt.x, localPt.y, localPt.z);
          }
        }
        return;
      }

      if (this.interactMode === "blush" && ev.button === 0 && !ev.shiftKey) {
        const hole = pickFrontStitchHole();
        if (hole && this.graph) {
          this.isBlushPainting = true;
          this.controls.enabled = false;
          dom.setPointerCapture(ev.pointerId);
          updateHoverHole(hole);
          const nid = getStitchNodeId(this.graph, hole);
          if (nid >= 0) {
            this.lastBlushPaintPos.set(
              this.latestPos[nid * 3],
              this.latestPos[nid * 3 + 1],
              this.latestPos[nid * 3 + 2]
            );
          }
          this.callbacks.onBlushDab?.(hole);
        }
        return;
      }

      if (
        !this.soloInspectMode &&
        this.interactMode === "orbit" &&
        this.gizmoMode === "pin" &&
        this.selectedPartId &&
        ev.button === 0
      ) {
        const hitPart = pickAccessoryPart();
        if (hitPart === this.selectedPartId || snapSelectedPartToSurface(true)) {
          this.isPinDragging = true;
          this.controls.enabled = false;
          dom.setPointerCapture(ev.pointerId);
          snapSelectedPartToSurface(true);
          return;
        }
      }

      if (this.interactMode === "orbit" && ev.button === 0 && !ev.shiftKey) {
        const hitPart = pickAny3DPartAtPointer();
        if (hitPart) {
          const downX = ev.clientX;
          const downY = ev.clientY;
          this.longPressTimer = window.setTimeout(() => {
            this.longPressTimer = 0;
            if (this.isGizmoDragging || this.isPinDragging || this.grabbedNodeId >= 0) return;
            this.longPressTriggered = true;
            this.controls.enabled = false;
            this.callbacks.onPartContextMenu?.(hitPart, downX, downY);
          }, 450);
        }
      }
    });

    dom.addEventListener("pointermove", (ev) => {
      if (this.longPressTimer) {
        const moveDist = Math.hypot(ev.clientX - this.pointerDownXY.x, ev.clientY - this.pointerDownXY.y);
        if (moveDist >= 6) {
          cancelLongPress();
        }
      }
      if (this.isPinDragging) {
        updatePointer(ev);
        snapSelectedPartToSurface(true);
        return;
      }
      if (this.isBlushPainting) {
        updatePointer(ev);
        const hole = pickFrontStitchHole();
        updateHoverHole(hole);
        if (hole && this.graph) {
          const nid = getStitchNodeId(this.graph, hole);
          if (nid >= 0) {
            this.tmpPos.set(
              this.latestPos[nid * 3],
              this.latestPos[nid * 3 + 1],
              this.latestPos[nid * 3 + 2]
            );
            if (this.tmpPos.distanceTo(this.lastBlushPaintPos) >= 0.55) {
              this.lastBlushPaintPos.copy(this.tmpPos);
              this.callbacks.onBlushDab?.(hole);
            }
          }
        }
        return;
      }
      if (this.grabbedPart !== null && this.grabbedNodeId >= 0) {
        updatePointer(ev);
        this.raycaster.setFromCamera(this.pointer, this.camera);
        if (this.raycaster.ray.intersectPlane(this.dragPlane, this.dragIntersect)) {
          if (this.grabbedPart === "body") {
            this.callbacks.onGrabMove(this.dragIntersect.x, this.dragIntersect.y, this.dragIntersect.z);
          } else if (this.grabbedPart === "hood") {
            const solverPt = this.dragIntersect.clone();
            const hoodInner = this.getHoodInnerGroup();
            if (hoodInner) {
              hoodInner.updateMatrixWorld(true);
              hoodInner.worldToLocal(solverPt);
            }
            this.callbacks.onGrabMove(solverPt.x, solverPt.y, solverPt.z);
          } else if (this.grabbedPart === "scarf") {
            this.liveScarfSim?.moveGrab(this.dragIntersect.x, this.dragIntersect.y, this.dragIntersect.z);
          } else if (this.grabbedPart === "arms:L" || this.grabbedPart === "arms:R") {
            const sideId = this.grabbedPart;
            const armPivot = this.assemblyGroup?.children.find((c) => c.userData?.partId === sideId);
            const localPt = this.dragIntersect.clone();
            if (armPivot && armPivot.children.length > 0) {
              armPivot.children[0].updateMatrixWorld(true);
              armPivot.children[0].worldToLocal(localPt);
            }
            this.liveArmSims[sideId]?.moveGrab(localPt.x, localPt.y, localPt.z);
          }
        }
        return;
      }
      if (
        !this.isGizmoDragging &&
        this.interactMode === "link" &&
        this.graph &&
        this.latestPos.length >= this.graph.nodes.length * 3
      ) {
        updatePointer(ev);
        const rect = dom.getBoundingClientRect();
        const snap = findMagneticSnapNode(
          this.graph,
          this.latestPos,
          this.activeRoundLimit,
          this.camera,
          this.pointer.x,
          this.pointer.y,
          rect.width,
          rect.height,
          28,
          this.linkEditorState.pendingFromNode,
          this.linkEditorState.visualSpread
        );
        const nextSnapId = snap ? snap.nodeId : -1;
        const nextHoverLink =
          nextSnapId < 0 && this.linkEditorState.pendingFromNode < 0
            ? pickExistingLinkAtScreen(
                this.graph,
                this.latestPos,
                this.linkEditorState.links,
                this.camera,
                this.pointer.x,
                this.pointer.y,
                rect.width,
                rect.height,
                14,
                this.linkEditorState.visualSpread
              )
            : null;

        let cursorPt: THREE.Vector3 | null = null;
        if (this.linkEditorState.pendingFromNode >= 0 && nextSnapId < 0) {
          getLinkPreviewNodePosition(
            this.graph,
            this.latestPos,
            this.linkEditorState.pendingFromNode,
            this.linkEditorState.visualSpread,
            this.tmpPos
          );
          const camDir = new THREE.Vector3();
          this.camera.getWorldDirection(camDir);
          this.linkDragPlane.setFromNormalAndCoplanarPoint(camDir.negate(), this.tmpPos);
          this.raycaster.setFromCamera(this.pointer, this.camera);
          if (this.raycaster.ray.intersectPlane(this.linkDragPlane, this.linkCursorPt)) {
            cursorPt = this.linkCursorPt.clone();
          }
        }

        const changed =
          nextSnapId !== this.linkEditorState.hoverSnapNode ||
          nextHoverLink !== this.linkEditorState.hoverLinkId;
        this.linkEditorState.hoverSnapNode = nextSnapId;
        this.linkEditorState.hoverLinkId = nextHoverLink;
        this.linkEditorState.cursorWorldPos = cursorPt;
        this.linkOverlay.rebuild(
          this.graph,
          this.latestPos,
          this.activeRoundLimit,
          this.linkEditorState
        );
        if (changed) {
          this.callbacks.onLinkHoverNode?.(nextSnapId >= 0 ? nextSnapId : null, nextHoverLink);
        }
        return;
      }
      if (
        !this.isGizmoDragging &&
        (this.interactMode === "embroidery" || this.interactMode === "blush")
      ) {
        updatePointer(ev);
        updateHoverHole(pickFrontStitchHole());
      }
    });

    dom.addEventListener("pointerleave", () => {
      if (!this.isBlushPainting && this.hoverStitchHole !== null) {
        updateHoverHole(null);
      }
      if (
        this.interactMode === "link" &&
        (this.linkEditorState.hoverSnapNode >= 0 || this.linkEditorState.hoverLinkId !== null)
      ) {
        this.linkEditorState.hoverSnapNode = -1;
        this.linkEditorState.hoverLinkId = null;
        this.linkEditorState.cursorWorldPos = null;
        if (this.graph) {
          this.linkOverlay.rebuild(
            this.graph,
            this.latestPos,
            this.activeRoundLimit,
            this.linkEditorState
          );
        }
        this.callbacks.onLinkHoverNode?.(null, null);
      }
    });

    const stopGrab = (ev?: PointerEvent) => {
      cancelLongPress();
      if (this.longPressTriggered) {
        this.longPressTriggered = false;
        this.controls.enabled = this.interactMode !== "tug";
        return;
      }
      if (this.isBlushPainting) {
        this.isBlushPainting = false;
        this.lastBlushPaintPos.set(Infinity, Infinity, Infinity);
        this.controls.enabled = this.interactMode !== "tug";
        return;
      }
      if (this.isPinDragging && this.selectedPartId) {
        this.isPinDragging = false;
        this.controls.enabled = this.interactMode !== "tug";
        const id = this.selectedPartId;
        const tf = this.resolvePartTransform(id);
        this.callbacks.onPartTransformChange?.(id, { ...tf }, false);
        return;
      }
      if (this.grabbedPart !== null || this.grabbedNodeId >= 0) {
        const releasedPart = this.grabbedPart;
        this.grabbedPart = null;
        this.grabbedNodeId = -1;
        this.grabRing.visible = false;
        if (releasedPart === "body") {
          this.callbacks.onGrabEnd();
        } else if (releasedPart === "hood") {
          this.hoodTugSettleFrames = 32;
          this.callbacks.onGrabEnd();
        } else if (releasedPart === "scarf") {
          this.liveScarfSim?.endGrab();
        } else if (releasedPart === "arms:L" || releasedPart === "arms:R") {
          this.liveArmSims[releasedPart]?.endGrab();
        }
        this.controls.enabled = this.interactMode !== "tug";
        return;
      }
      if (ev && ev.type === "pointerup" && this.interactMode === "link") {
        const moveDist = Math.hypot(ev.clientX - this.pointerDownXY.x, ev.clientY - this.pointerDownXY.y);
        if (moveDist < 6 && this.graph && this.latestPos.length >= this.graph.nodes.length * 3) {
          if (ev.button === 2) {
            this.callbacks.onLinkCancelPending?.();
            return;
          }
          if (ev.button === 0) {
            updatePointer(ev);
            const rect = dom.getBoundingClientRect();
            const pending = this.linkEditorState.pendingFromNode;
            const snap = findMagneticSnapNode(
              this.graph,
              this.latestPos,
              this.activeRoundLimit,
              this.camera,
              this.pointer.x,
              this.pointer.y,
              rect.width,
              rect.height,
              28,
              -1,
              this.linkEditorState.visualSpread
            );
            if (pending < 0) {
              if (snap) {
                this.callbacks.onLinkPickStart?.(snap.nodeId);
              } else {
                const hitLink = pickExistingLinkAtScreen(
                  this.graph,
                  this.latestPos,
                  this.linkEditorState.links,
                  this.camera,
                  this.pointer.x,
                  this.pointer.y,
                  rect.width,
                  rect.height,
                  14,
                  this.linkEditorState.visualSpread
                );
                if (hitLink) {
                  this.callbacks.onLinkRemoveById?.(hitLink);
                }
              }
            } else {
              if (snap && snap.nodeId !== pending) {
                this.callbacks.onLinkCommitPair?.(pending, snap.nodeId);
              } else {
                this.callbacks.onLinkCancelPending?.();
              }
            }
          }
        }
        return;
      }
      if (ev && ev.type === "pointerup" && this.interactMode === "embroidery") {
        const moveDist = Math.hypot(ev.clientX - this.pointerDownXY.x, ev.clientY - this.pointerDownXY.y);
        if (moveDist < 6) {
          if (ev.button === 0) {
            updatePointer(ev);
            const hole = pickFrontStitchHole();
            updateHoverHole(hole);
            if (hole) {
              this.callbacks.onEmbroideryClickHole?.(hole);
            }
          } else if (ev.button === 2) {
            this.callbacks.onEmbroideryFinishStroke?.();
          }
        }
        return;
      }
      if (
        ev &&
        ev.type === "pointerup" &&
        ev.button === 0 &&
        !this.isGizmoDragging &&
        performance.now() - this.lastGizmoDragEndMs > 120 &&
        this.transformControls.axis === null &&
        this.interactMode === "orbit"
      ) {
        const moveDist = Math.hypot(ev.clientX - this.pointerDownXY.x, ev.clientY - this.pointerDownXY.y);
        if (moveDist < 6) {
          updatePointer(ev);
          this.raycaster.setFromCamera(this.pointer, this.camera);

          // 1. Closest accessory hit (plus exact stitchPartId + instanceId if hit on a crocheted part mesh)
          let bestAccDist = Infinity;
          let accPartId: string | null = null;
          let accStitchPartId: string | null = null;
          let accStitchNodeId = -1;
          if (this.assemblyGroup && this.assemblyGroup.visible) {
            const accHits = this.raycaster.intersectObjects(this.assemblyGroup.children, true);
            for (const h of accHits) {
              let cur: THREE.Object3D | null = h.object;
              let foundPartId: string | null = null;
              while (cur && cur !== this.assemblyGroup) {
                if (typeof cur.userData?.partId === "string") {
                  foundPartId = cur.userData.partId as string;
                  break;
                }
                cur = cur.parent;
              }
              if (!foundPartId) continue;
              if (accPartId === null) {
                bestAccDist = h.distance;
                accPartId = foundPartId;
              } else if (foundPartId !== accPartId || h.distance > bestAccDist + 0.65) {
                break;
              }
              if (accStitchPartId === null && typeof h.object.userData?.stitchPartId === "string") {
                if (typeof h.instanceId === "number" && h.instanceId >= 0) {
                  accStitchPartId = h.object.userData.stitchPartId as string;
                  accStitchNodeId = h.instanceId;
                  break;
                }
                const triMap = h.object.userData?.triToNodeId as Int32Array | undefined;
                if (
                  triMap &&
                  typeof h.faceIndex === "number" &&
                  h.faceIndex >= 0 &&
                  h.faceIndex < triMap.length &&
                  triMap[h.faceIndex] >= 0
                ) {
                  accStitchPartId = h.object.userData.stitchPartId as string;
                  accStitchNodeId = triMap[h.faceIndex];
                  break;
                }
              }
            }
          }

          // 2. Closest visible body stitch hit (InstancedMesh instanceId OR Mode A knit-mesh triToNodeId)
          let bestBodyDist = Infinity;
          let bodyNodeId = -1;
          if (this.bodyVisible && this.graph && this.renderStyle !== "skeleton") {
            const bodyMeshes = getVisibleBodyPickTargets();
            const bodyHits = this.raycaster.intersectObjects(bodyMeshes, false);
            const maxVis = this.growthStitchCount ?? this.graph.nodes.length;
            for (const h of bodyHits) {
              let mappedId = -1;
              if (this.renderStyle === "knit-mesh" && h.object === this.bodyKnitMesh) {
                const triMap = h.object.userData?.triToNodeId as Int32Array | undefined;
                if (
                  triMap &&
                  typeof h.faceIndex === "number" &&
                  h.faceIndex >= 0 &&
                  h.faceIndex < triMap.length
                ) {
                  mappedId = triMap[h.faceIndex];
                }
              } else if (typeof h.instanceId === "number" && h.instanceId >= 0) {
                for (const [arch, mesh] of this.instancedMeshes.entries()) {
                  if (mesh === h.object) {
                    const arr = this.instanceToNode.get(arch);
                    if (arr && h.instanceId < arr.length) mappedId = arr[h.instanceId];
                    break;
                  }
                }
              }
              if (mappedId >= 0) {
                const nd = this.graph.nodes[mappedId];
                if (nd && nd.round < this.activeRoundLimit && mappedId < maxVis) {
                  bestBodyDist = h.distance;
                  bodyNodeId = mappedId;
                  break;
                }
              }
            }
          }

          // 3. Pick whichever valid hit is closest to the camera
          if (this.soloInspectMode) {
            if (accPartId !== null && bestAccDist <= bestBodyDist) {
              if (accStitchPartId !== null && accStitchNodeId >= 0) {
                this.setSelectedStitch({ partId: accStitchPartId, nodeId: accStitchNodeId });
                this.callbacks.onSelectStitch?.(accStitchPartId, accStitchNodeId);
              } else if (this.selectedStitch !== null) {
                this.setSelectedStitch(null);
                this.callbacks.onSelectStitch?.(null, null);
              }
            } else if (bodyNodeId >= 0) {
              this.setSelectedStitch({ partId: "body", nodeId: bodyNodeId });
              this.callbacks.onSelectStitch?.("body", bodyNodeId);
            } else if (this.selectedStitch !== null) {
              this.setSelectedStitch(null);
              this.callbacks.onSelectStitch?.(null, null);
            }
          } else if (accPartId !== null && bestAccDist <= bestBodyDist) {
            if (accPartId !== this.selectedPartId) {
              this.setSelectedPart(accPartId);
            }
            this.callbacks.onSelectPart?.(accPartId);
            if (accStitchPartId !== null && accStitchNodeId >= 0) {
              this.setSelectedStitch({ partId: accStitchPartId, nodeId: accStitchNodeId });
              this.callbacks.onSelectStitch?.(accStitchPartId, accStitchNodeId);
            } else if (this.selectedStitch !== null) {
              this.setSelectedStitch(null);
              this.callbacks.onSelectStitch?.(null, null);
            }
          } else if (bodyNodeId >= 0) {
            if (this.selectedPartId !== null) {
              this.setSelectedPart(null);
            }
            this.callbacks.onSelectPart?.(null);
            this.setSelectedStitch({ partId: "body", nodeId: bodyNodeId });
            this.callbacks.onSelectStitch?.("body", bodyNodeId);
          } else {
            if (this.selectedPartId !== null) {
              this.setSelectedPart(null);
              this.callbacks.onSelectPart?.(null);
            }
            if (this.selectedStitch !== null) {
              this.setSelectedStitch(null);
              this.callbacks.onSelectStitch?.(null, null);
            }
          }
        }
      }
    };
    dom.addEventListener("pointerup", (ev) => stopGrab(ev));
    dom.addEventListener("pointercancel", () => stopGrab());

    dom.addEventListener("dblclick", (ev) => {
      if (this.interactMode === "embroidery" || this.interactMode === "blush") return;
      updatePointer(ev);
      const hit = pickNearestNode();
      if (hit >= 0 && this.graph) {
        this.callbacks.onSelectRound(this.graph.nodes[hit].round);
      }
    });
  }

  private handleResize(): void {
    const w = Math.max(100, this.container.clientWidth);
    const h = Math.max(100, this.container.clientHeight);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }
}
