import "./styles/studio.css";
import { generateJisChartSvg } from "./chart2d/jis-svg";
import {
  applyJoinLinksToGraph,
  buildLinkDerivedQuads,
  createUserStitchLink,
  extractDefaultJoinLinks,
  formatStitchNodeShortLabel
} from "./core/join-links";
import { parsePattern } from "./core/parser";
import { PATTERN_PRESETS } from "./core/presets";
import { YARN_DYE_LOTS } from "./core/stitches";
import { formatOpsCompact, translatePattern } from "./core/translator";
import {
  buildTopology,
  describeStitchLocation,
  findNodesForSourceOffset,
  type StitchLocationInfo
} from "./core/topology";
import type {
  NotationSystem,
  ParseResult,
  PartTransform,
  PhysicsParams,
  ShapeDiagnosis,
  SolverTelemetry,
  StitchLink,
  StitchLinkKind,
  TopologyGraph,
  YarnStyle
} from "./core/types";
import { validateParsedPattern } from "./core/validator";
import { STRINGS, type Lang } from "./i18n/strings";
import type { WorkerRequest, WorkerResponse } from "./physics/physics.worker";
import { YarnPhysicsSolver } from "./physics/solver";
import {
  CrochetScene3D,
  type GizmoMode,
  type InteractMode,
  type RenderViewStyle,
  type SelectedStitchRef
} from "./render/scene3d";
import {
  applySymmetryTransform,
  centerAlignSymmetryPair,
  compileAccessoryPart,
  isBilateralAccessory,
  makeSidePartId,
  parsePartId,
  resolveSideTransform,
  type CompiledAccessoryPart
} from "./render/snowman-assembly";
import {
  BLUSH_COLORS,
  EMBROIDERY_COLORS,
  createDefaultBunnyCraft,
  createDefaultSnowmanCraft,
  formatEmbroideryRecipe,
  getStitchNodeId,
  type BlushDab,
  type EmbroideryStroke,
  type StitchHoleRef,
  type SurfaceCraftState
} from "./render/surface-craft";
import { ICONS } from "./ui/icons";

const FOLLOW_STORAGE_KEY = "yarnloom_follow_progress_v1";
const CRAFT_ICONS = {
  needle: `<svg class="icon" viewBox="0 0 24 24"><path d="M19.5 4.5a2.1 2.1 0 0 0-3 0L5.5 15.5l-1.5 4.5 4.5-1.5L19.5 7.5a2.1 2.1 0 0 0 0-3z"/><path d="M15.5 8.5l-1 1"/><path d="M9 19c3.5 1.5 7.5.5 10-2.5"/></svg>`,
  blush: `<svg class="icon" viewBox="0 0 24 24"><circle cx="12" cy="12" r="7.5"/><circle cx="12" cy="12" r="3.2" stroke-dasharray="2 2"/><path d="M12 4.5v1.5M12 18v1.5M4.5 12H6M18 12h1.5"/></svg>`,
  link: `<svg class="icon" viewBox="0 0 24 24"><circle cx="6.5" cy="17.5" r="2.6"/><circle cx="17.5" cy="6.5" r="2.6"/><path d="M8.5 15.5l7-7" stroke-dasharray="2.4 2"/><path d="M14.5 17.5h4M16.5 15.5v4"/></svg>`
};

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

interface StudioState {
  lang: Lang;
  presetId: string;
  notation: NotationSystem;
  leftPanelTab: "text" | "chart";
  patternEditMode: boolean;
  renderStyle: RenderViewStyle;
  yarnStyle: YarnStyle;
  interactMode: InteractMode;
  twoCol: boolean;
  baseColor: string;
  selectedRound: number;
  selectedStitch: SelectedStitchRef | null;
  activeRoundLimit: number;
  growthStitchCount: number | undefined;
  physics: PhysicsParams;
  parsed: ParseResult | null;
  graph: TopologyGraph | null;
  activePartId: string; // "body" or accessory part id
  bodyPatternText: string;
  partPatterns: Record<string, string>;
  visiblePartIds: Set<string>;
  showFinishing: boolean;
  bodyVisible: boolean;
  soloPartId: string | null;
  preSoloSnapshot: {
    visiblePartIds: Set<string>;
    showFinishing: boolean;
    bodyVisible: boolean;
  } | null;
  contextMenuPartId: string | null;
  compiledParts: CompiledAccessoryPart[];
  partTransforms: Record<string, PartTransform>;
  symmetryEnabled: boolean;
  lastSideByBase: Record<string, -1 | 1>;
  activePosePartId: string;
  selected3DPartId: string | null;
  gizmoMode: GizmoMode;
  surfaceCraft: SurfaceCraftState;
  embroideryColor: string;
  embroideryPlies: 2 | 4;
  embroiderySymmetric: boolean;
  pendingEmbroideryPoints: StitchHoleRef[];
  hoverStitchHole: StitchHoleRef | null;
  blushColor: string;
  blushRadius: number;
  blushOpacity: number;
  blushSymmetric: boolean;
  pendingJoinLinks: StitchLink[];
  linkPendingFromNode: number;
  linkHoverNode: number | null;
  linkHoverWireId: string | null;
  linkKind: StitchLinkKind;
  linkVisualSpread: boolean;
  linkPhaseShiftB: number;
  preLinkRenderStyle: RenderViewStyle | null;
  editorParsed: ParseResult | null;
  editorGraph: TopologyGraph | null;
  doneRounds: Record<string, number[]>;
  playing: boolean;
}

function loadSavedProgress(): Record<string, number[]> {
  try {
    const raw = localStorage.getItem(FOLLOW_STORAGE_KEY);
    return raw ? (JSON.parse(raw) as Record<string, number[]>) : {};
  } catch {
    return {};
  }
}

function saveProgress(map: Record<string, number[]>): void {
  try {
    localStorage.setItem(FOLLOW_STORAGE_KEY, JSON.stringify(map));
  } catch {
    // Ignore storage restriction
  }
}

class YarnLoomStudio {
  private state: StudioState;
  private scene3d!: CrochetScene3D;
  private worker: Worker | null = null;
  private fallbackSolver: YarnPhysicsSolver | null = null;
  private workerBusy = false;
  private isGrabbing = false;
  private settledFrames = 0;
  private stepTimer = 0;
  private playTimer = 0;
  private hoodPoseTimer = 0;
  private craftInitializedForPreset = false;
  private latestBodyPositions: Float32Array | null = null;
  private craftStrokeSeq = 1;

  private refs!: {
    workspace: HTMLElement;
    presetSelect: HTMLSelectElement;
    presetBlurb: HTMLElement;
    partsPanel: HTMLElement;
    partsChipList: HTMLElement;
    partsNote: HTMLElement;
    partsDressAllBtn: HTMLButtonElement;
    partsBodyOnlyBtn: HTMLButtonElement;
    leftModeTabs: HTMLElement;
    leftTabTextBtn: HTMLButtonElement;
    leftTabChartBtn: HTMLButtonElement;
    stitchLocatorCard: HTMLElement;
    stitchLocatorPart: HTMLElement;
    stitchLocatorPos: HTMLElement;
    stitchLocatorDetail: HTMLElement;
    stitchLocatorClearBtn: HTMLButtonElement;
    patternViewShell: HTMLElement;
    togglePatternEditBtn: HTMLButtonElement;
    patternHighlightView: HTMLElement;
    patternInput: HTMLTextAreaElement;
    quickTokensBar: HTMLElement;
    leftFlatChartWrap: HTMLElement;
    leftFlatChartTitle: HTMLElement;
    leftFlatChartMeta: HTMLElement;
    leftFlatChartCanvas: HTMLElement;
    modeBadge: HTMLElement;
    lintSummary: HTMLElement;
    lintMessage: HTMLElement;
    stitchTotalText: HTMLElement;
    diagList: HTMLElement;
    roundList: HTMLElement;
    viewport3d: HTMLElement;
    viewport3dHost: HTMLElement;
    soloBanner: HTMLElement;
    soloBannerLabel: HTMLElement;
    soloExitBtn: HTMLButtonElement;
    partContextMenu: HTMLElement;
    ctxMenuTitle: HTMLElement;
    ctxSoloBtn: HTMLButtonElement;
    ctxExitSoloBtn: HTMLButtonElement;
    ctxHideBtn: HTMLButtonElement;
    ctxPatternBtn: HTMLButtonElement;
    ctxResetPoseBtn: HTMLButtonElement;
    growthSlider: HTMLInputElement;
    scrubberLabel: HTMLElement;
    playGrowthBtn: HTMLButtonElement;
    orbitModeBtn: HTMLButtonElement;
    embroideryModeBtn: HTMLButtonElement;
    blushModeBtn: HTMLButtonElement;
    tugModeBtn: HTMLButtonElement;
    linkModeBtn: HTMLButtonElement;
    relaxBtn: HTMLButtonElement;
    resetCamBtn: HTMLButtonElement;
    gizmoBar: HTMLElement;
    gizmoPartLabel: HTMLElement;
    gizmoSymGroup: HTMLElement;
    gizmoSymmetryBtn: HTMLButtonElement;
    gizmoCenterAlignBtn: HTMLButtonElement;
    gizmoResetBtn: HTMLButtonElement;
    gizmoDeselectBtn: HTMLButtonElement;
    craftBar: HTMLElement;
    craftEmbroideryPanel: HTMLElement;
    craftHoleBadge: HTMLElement;
    craftEmbSymBtn: HTMLButtonElement;
    craftEmbSwatches: HTMLElement;
    craftPlies2Btn: HTMLButtonElement;
    craftPlies4Btn: HTMLButtonElement;
    craftFinishStrokeBtn: HTMLButtonElement;
    craftEmbUndoBtn: HTMLButtonElement;
    craftEmbResetBtn: HTMLButtonElement;
    craftRecipeText: HTMLElement;
    craftBlushPanel: HTMLElement;
    craftBlushSymBtn: HTMLButtonElement;
    craftBlushSwatches: HTMLElement;
    craftBlushRadiusSlider: HTMLInputElement;
    craftBlushRadiusVal: HTMLElement;
    craftBlushOpacitySlider: HTMLInputElement;
    craftBlushOpacityVal: HTMLElement;
    craftBlushUndoBtn: HTMLButtonElement;
    craftBlushClearBtn: HTMLButtonElement;
    craftBlushResetBtn: HTMLButtonElement;
    craftLinkPanel: HTMLElement;
    linkSnapBadge: HTMLElement;
    linkKindSeamBtn: HTMLButtonElement;
    linkKindBridgeBtn: HTMLButtonElement;
    linkSpreadBtn: HTMLButtonElement;
    linkShiftMinusBtn: HTMLButtonElement;
    linkShiftPlusBtn: HTMLButtonElement;
    linkUndoBtn: HTMLButtonElement;
    linkClearBtn: HTMLButtonElement;
    linkResetBtn: HTMLButtonElement;
    linkApplyBtn: HTMLButtonElement;
    linkChipStrip: HTMLElement;
    stageHint: HTMLElement;
    statStrainVal: HTMLElement;
    statCapsulesVal: HTMLElement;
    statShapeVal: HTMLElement;
    statMsVal: HTMLElement;
    partPoseSection: HTMLElement;
    posePartPills: HTMLElement;
    poseSymmetryRow: HTMLElement;
    poseSideLBtn: HTMLButtonElement;
    poseSideRBtn: HTMLButtonElement;
    poseSymmetryBtn: HTMLButtonElement;
    poseCenterAlignBtn: HTMLButtonElement;
    poseResetBtn: HTMLButtonElement;
    poseYSlider: HTMLInputElement;
    poseZSlider: HTMLInputElement;
    poseXSlider: HTMLInputElement;
    posePitchSlider: HTMLInputElement;
    poseYawSlider: HTMLInputElement;
    poseRollSlider: HTMLInputElement;
    poseScaleSlider: HTMLInputElement;
    poseOpenSlider: HTMLInputElement;
    poseOpenRow: HTMLElement;
    poseYVal: HTMLElement;
    poseZVal: HTMLElement;
    poseXVal: HTMLElement;
    posePitchVal: HTMLElement;
    poseYawVal: HTMLElement;
    poseRollVal: HTMLElement;
    poseScaleVal: HTMLElement;
    poseOpenVal: HTMLElement;
    paletteGrid: HTMLElement;
    couplingSlider: HTMLInputElement;
    tensionSlider: HTMLInputElement;
    stuffingSlider: HTMLInputElement;
    elasticitySlider: HTMLInputElement;
    drawstringSlider: HTMLInputElement;
    plumpSlider: HTMLInputElement;
    bloSlider: HTMLInputElement;
    stiffSlider: HTMLInputElement;
    couplingVal: HTMLElement;
    tensionVal: HTMLElement;
    stuffingVal: HTMLElement;
    elasticityVal: HTMLElement;
    drawstringVal: HTMLElement;
    plumpVal: HTMLElement;
    bloVal: HTMLElement;
    stiffVal: HTMLElement;
    layoutToggleBtn: HTMLButtonElement;
    layoutToggleText: HTMLElement;
    langToggleBtn: HTMLButtonElement;
    exportSvgBtn: HTMLButtonElement;
    exportPngBtn: HTMLButtonElement;
    toast: HTMLElement;
  };

  constructor(root: HTMLElement) {
    const initial = PATTERN_PRESETS[0]; // 7X 8-round YU flat disc benchmark
    this.state = {
      lang: "zh",
      presetId: initial.id,
      notation: "cn",
      leftPanelTab: "text",
      patternEditMode: false,
      renderStyle: "yarn",
      yarnStyle: initial.yarnStyle,
      interactMode: "orbit",
      twoCol: false,
      baseColor: initial.baseColor,
      selectedRound: -1,
      selectedStitch: null,
      activeRoundLimit: 1,
      growthStitchCount: undefined,
      physics: { ...initial.physics },
      parsed: null,
      graph: null,
      activePartId: "body",
      bodyPatternText: initial.patternCn,
      partPatterns: {},
      visiblePartIds: new Set<string>(),
      showFinishing: Boolean(initial.hasSnowmanFinishing),
      bodyVisible: true,
      soloPartId: null,
      preSoloSnapshot: null,
      contextMenuPartId: null,
      compiledParts: [],
      partTransforms: {},
      symmetryEnabled: true,
      lastSideByBase: {},
      activePosePartId: initial.parts?.[0]?.id ?? "hood",
      selected3DPartId: null,
      gizmoMode: "translate",
      surfaceCraft: { embroidery: [], blushDabs: [] },
      embroideryColor: EMBROIDERY_COLORS[0].hex,
      embroideryPlies: 4,
      embroiderySymmetric: true,
      pendingEmbroideryPoints: [],
      hoverStitchHole: null,
      blushColor: BLUSH_COLORS[0].hex,
      blushRadius: 1.55,
      blushOpacity: 0.52,
      blushSymmetric: true,
      pendingJoinLinks: [],
      linkPendingFromNode: -1,
      linkHoverNode: null,
      linkHoverWireId: null,
      linkKind: "seam",
      linkVisualSpread: true,
      linkPhaseShiftB: 0,
      preLinkRenderStyle: null,
      editorParsed: null,
      editorGraph: null,
      doneRounds: loadSavedProgress(),
      playing: false
    };

    this.mountDom(root);
    this.initPhysicsBackend();
    this.initScene3D();
    this.bindEvents();
    this.loadPreset(initial.id);
    this.applyI18n();
    this.startPhysicsPump();
  }

  private t(key: string): string {
    return STRINGS[this.state.lang][key] ?? key;
  }

  private mountDom(root: HTMLElement): void {
    const presetOptions = PATTERN_PRESETS.map(
      (p) => `<option value="${p.id}">${p.nameZh} · ${p.tagZh}</option>`
    ).join("");

    root.innerHTML = `
      <div class="app-shell">
        <header class="studio-header">
          <div class="header-left">
            <div class="brand">
              <div class="brand-mark" aria-hidden="true">${ICONS.brand}</div>
              <div class="brand-title">
                <strong data-i18n="brandName"></strong>
                <span data-i18n="brandSub"></span>
              </div>
            </div>
            <select id="presetSelect" class="preset-select" aria-label="Pattern Preset">${presetOptions}</select>
          </div>

          <div class="header-right">
            <button id="layoutToggleBtn" class="btn-subtle">${ICONS.columns}<span id="layoutToggleText"></span></button>
            <button id="langToggleBtn" class="btn-subtle">${ICONS.globe}<span>中 / EN</span></button>
            <button id="exportPngBtn" class="btn-subtle">${ICONS.camera}<span data-i18n="exportPng"></span></button>
            <button id="exportSvgBtn" class="btn-primary" style="display:none;">${ICONS.download}<span data-i18n="exportSvg"></span></button>
          </div>
        </header>

        <main id="workspace" class="workspace">
          <section class="editor-pane" aria-label="Pattern Editor">
            <div class="pane-header">
              <div class="pane-title">
                ${ICONS.list}
                <span data-i18n="editorTitle"></span>
                <span id="modeBadge" class="mode-badge"></span>
              </div>
              <div class="notation-pills" role="group" aria-label="Notation">
                <button class="is-active" data-notation="cn">中文</button>
                <button data-notation="us">US</button>
                <button data-notation="uk">UK</button>
              </div>
            </div>

            <div class="editor-body">
              <div class="exp-pill-bar" role="group" aria-label="Quick Showcase">
                <button class="exp-pill is-active" data-disc-preset="snowman-body">小雪人</button>
                <button class="exp-pill" data-disc-preset="waffle-pouch">华夫格包</button>
                <button class="exp-pill" data-disc-preset="disc-6x-8r">6X·8圈</button>
                <button class="exp-pill" data-disc-preset="disc-7x-8r">7X·8圈</button>
                <button class="exp-pill" data-disc-preset="disc-8x-8r">8X·8圈</button>
              </div>

              <div id="presetBlurb" class="preset-blurb"></div>

              <div id="partsPanel" class="parts-panel" style="display:none;">
                <div class="parts-header">
                  <span class="parts-title" data-i18n="secParts"></span>
                  <div class="parts-actions">
                    <button id="partsDressAllBtn" class="parts-mini-btn" type="button" data-i18n="partAllShow"></button>
                    <button id="partsBodyOnlyBtn" class="parts-mini-btn" type="button" data-i18n="partNaked"></button>
                  </div>
                </div>
                <div id="partsChipList" class="parts-chip-list"></div>
                <div id="partsNote" class="parts-note"></div>
              </div>

              <div id="leftModeTabs" class="left-mode-tabs" style="display:none;" role="tablist" aria-label="Flat Pattern View">
                <button id="leftTabTextBtn" class="left-mode-tab is-active" type="button" data-i18n="leftTabText"></button>
                <button id="leftTabChartBtn" class="left-mode-tab" type="button" data-i18n="leftTabChart"></button>
              </div>

              <div id="stitchLocatorCard" class="stitch-locator-card" style="display:none;">
                <div class="stitch-locator-head">
                  <div class="stitch-locator-badges">
                    <span id="stitchLocatorPart" class="stitch-locator-part"></span>
                    <span id="stitchLocatorPos" class="stitch-locator-pos"></span>
                  </div>
                  <button id="stitchLocatorClearBtn" class="parts-mini-btn" type="button" data-i18n="locatorClear"></button>
                </div>
                <div id="stitchLocatorDetail" class="stitch-locator-detail"></div>
              </div>

              <div id="patternViewShell" class="pattern-view-shell">
                <div class="pattern-view-bar">
                  <span class="pattern-view-hint" data-i18n="patternViewHint"></span>
                  <button id="togglePatternEditBtn" class="parts-mini-btn" type="button" data-i18n="btnEditPattern"></button>
                </div>
                <div id="patternHighlightView" class="pattern-highlight-view" aria-label="Interactive Written Pattern"></div>
                <textarea id="patternInput" class="pattern-textarea" style="display:none;" spellcheck="false" aria-label="Crochet Pattern Input"></textarea>
              </div>

              <div id="quickTokensBar" class="quick-tokens" aria-label="Quick Stitch Palette">
                <button class="token-chip" data-insert="6X">X 短针</button>
                <button class="token-chip" data-insert="6V">V 加针</button>
                <button class="token-chip" data-insert="6A">A 减针</button>
                <button class="token-chip" data-insert="12F">F 长针</button>
                <button class="token-chip" data-insert="外F">外钩长针</button>
                <button class="token-chip" data-insert="内F">内钩长针</button>
                <button class="token-chip" data-insert=" [BLO]">[BLO]</button>
                <button class="token-chip" data-insert=" [抽绳]">[抽绳]</button>
              </div>

              <div id="leftFlatChartWrap" class="left-flat-chart-wrap" style="display:none;">
                <div class="left-flat-chart-head">
                  <strong id="leftFlatChartTitle"></strong>
                  <span id="leftFlatChartMeta"></span>
                </div>
                <div id="leftFlatChartCanvas" class="left-flat-chart-canvas"></div>
              </div>

              <div id="lintSummary" class="lint-summary">
                <span id="lintMessage"></span>
                <span id="stitchTotalText"></span>
              </div>
              <div id="diagList" class="diag-list"></div>
              <div id="roundList" class="round-list" aria-label="Parsed Rounds"></div>
            </div>
          </section>

          <section class="stage-pane" aria-label="Visualization Stage">
            <div id="stageGrid" class="stage-grid">
              <div id="viewport3d" class="viewport-3d">
                <div id="viewport3dHost" class="viewport-3d-host"></div>

                <div class="stage-hud-top">
                  <div class="hud-group" role="group" aria-label="Canvas Interaction">
                    <button id="orbitModeBtn" class="hud-pill is-active">${ICONS.orbit}<span data-i18n="interactOrbit"></span></button>
                    <button id="embroideryModeBtn" class="hud-pill">${CRAFT_ICONS.needle}<span data-i18n="interactEmbroidery"></span></button>
                    <button id="blushModeBtn" class="hud-pill">${CRAFT_ICONS.blush}<span data-i18n="interactBlush"></span></button>
                    <button id="tugModeBtn" class="hud-pill">${ICONS.hand}<span data-i18n="interactTug"></span></button>
                    <button id="linkModeBtn" class="hud-pill">${CRAFT_ICONS.link}<span data-i18n="interactLink"></span></button>
                    <button id="relaxBtn" class="hud-pill">${ICONS.refresh}<span data-i18n="btnRelax"></span></button>
                    <button id="resetCamBtn" class="hud-pill">${ICONS.target}<span data-i18n="btnResetCam"></span></button>
                  </div>

                  <div class="telemetry-strip" aria-label="Physics Telemetry">
                    <span><span data-i18n="statShape"></span> <strong id="statShapeVal">-</strong></span>
                    <span><span data-i18n="statCapsules"></span> <strong id="statCapsulesVal">0</strong></span>
                    <span><span data-i18n="statStrain"></span> <strong id="statStrainVal">0%</strong></span>
                    <span><span data-i18n="statMs"></span> <strong id="statMsVal">0ms</strong></span>
                  </div>
                </div>

                <div id="gizmoBar" class="gizmo-bar" style="display:none;" role="toolbar" aria-label="3D Part Transform">
                  <span id="gizmoPartLabel" class="gizmo-part-label"></span>
                  <div class="gizmo-mode-group">
                    <button class="gizmo-btn is-active" data-gizmo-mode="translate" type="button" data-i18n="gizmoMove"></button>
                    <button class="gizmo-btn" data-gizmo-mode="rotate" type="button" data-i18n="gizmoRotate"></button>
                    <button class="gizmo-btn" data-gizmo-mode="scale" type="button" data-i18n="gizmoScale"></button>
                    <button class="gizmo-btn" data-gizmo-mode="pin" type="button" data-i18n="gizmoPin"></button>
                  </div>
                  <div id="gizmoSymGroup" class="gizmo-sym-group" style="display:none;">
                    <button id="gizmoSymmetryBtn" class="gizmo-btn is-sage is-active" type="button" data-i18n="symmetryToggle"></button>
                    <button id="gizmoCenterAlignBtn" class="gizmo-btn" type="button" data-i18n="centerAlign"></button>
                  </div>
                  <button id="gizmoResetBtn" class="gizmo-btn" type="button" data-i18n="btnPoseReset"></button>
                  <button id="gizmoDeselectBtn" class="gizmo-btn" type="button" data-i18n="gizmoDeselect"></button>
                </div>

                <div id="craftBar" class="craft-bar" style="display:none;" role="toolbar" aria-label="Surface Craft Tools">
                  <div id="craftEmbroideryPanel" class="craft-panel" style="display:none;">
                    <div class="craft-row">
                      <span id="craftHoleBadge" class="craft-hole-badge is-idle"></span>
                      <button id="craftEmbSymBtn" class="craft-btn is-active" type="button" data-i18n="craftSymEmbroidery"></button>
                      <span class="craft-divider"></span>
                      <div id="craftEmbSwatches" class="craft-swatches" role="group" aria-label="Embroidery Yarn Color"></div>
                      <div class="craft-plies-group" role="group" aria-label="Yarn Plies">
                        <button id="craftPlies2Btn" class="craft-plies-btn" type="button" data-i18n="craftPlies2"></button>
                        <button id="craftPlies4Btn" class="craft-plies-btn is-active" type="button" data-i18n="craftPlies4"></button>
                      </div>
                      <span class="craft-divider"></span>
                      <button id="craftFinishStrokeBtn" class="craft-btn is-accent" type="button" data-i18n="craftFinishStroke" disabled></button>
                      <button id="craftEmbUndoBtn" class="craft-btn" type="button" data-i18n="craftUndo"></button>
                      <button id="craftEmbResetBtn" class="craft-btn" type="button" data-i18n="craftResetDefault"></button>
                    </div>
                    <div class="craft-recipe-line">
                      <span class="craft-recipe-label" data-i18n="craftRecipeLabel"></span>
                      <span id="craftRecipeText" class="craft-recipe-text"></span>
                    </div>
                  </div>

                  <div id="craftBlushPanel" class="craft-panel" style="display:none;">
                    <div class="craft-row">
                      <button id="craftBlushSymBtn" class="craft-btn is-active" type="button" data-i18n="craftSymBlush"></button>
                      <span class="craft-divider"></span>
                      <div id="craftBlushSwatches" class="craft-swatches" role="group" aria-label="Blush Powder Color"></div>
                      <span class="craft-divider"></span>
                      <label class="craft-slider-group">
                        <span data-i18n="craftBlushSize"></span>
                        <input id="craftBlushRadiusSlider" class="range-input" type="range" min="0.70" max="2.80" step="0.05" value="1.55" />
                        <span id="craftBlushRadiusVal" class="craft-slider-val">1.55</span>
                      </label>
                      <label class="craft-slider-group">
                        <span data-i18n="craftBlushOpacity"></span>
                        <input id="craftBlushOpacitySlider" class="range-input" type="range" min="15" max="85" step="1" value="52" />
                        <span id="craftBlushOpacityVal" class="craft-slider-val">52%</span>
                      </label>
                      <span class="craft-divider"></span>
                      <button id="craftBlushUndoBtn" class="craft-btn" type="button" data-i18n="craftUndo"></button>
                      <button id="craftBlushClearBtn" class="craft-btn" type="button" data-i18n="craftClear"></button>
                      <button id="craftBlushResetBtn" class="craft-btn" type="button" data-i18n="craftResetDefault"></button>
                    </div>
                  </div>

                  <div id="craftLinkPanel" class="craft-panel" style="display:none;">
                    <div class="craft-row">
                      <span id="linkSnapBadge" class="craft-hole-badge is-idle"></span>
                      <div class="craft-plies-group" role="group" aria-label="Link Type">
                        <button id="linkKindSeamBtn" class="craft-plies-btn is-active" type="button" data-i18n="linkKindSeam"></button>
                        <button id="linkKindBridgeBtn" class="craft-plies-btn" type="button" data-i18n="linkKindBridge"></button>
                      </div>
                      <button id="linkSpreadBtn" class="craft-btn is-teal is-active" type="button" data-i18n="linkSpreadToggle"></button>
                      <span class="craft-divider"></span>
                      <button id="linkShiftMinusBtn" class="craft-btn" type="button" data-i18n="linkShiftMinus"></button>
                      <button id="linkShiftPlusBtn" class="craft-btn" type="button" data-i18n="linkShiftPlus"></button>
                      <button id="linkUndoBtn" class="craft-btn" type="button" data-i18n="craftUndo"></button>
                      <button id="linkClearBtn" class="craft-btn" type="button" data-i18n="craftClear"></button>
                      <button id="linkResetBtn" class="craft-btn" type="button" data-i18n="craftResetDefault"></button>
                      <span class="craft-divider"></span>
                      <button id="linkApplyBtn" class="craft-btn is-generate" type="button" data-i18n="linkApplyGenerate"></button>
                    </div>
                    <div id="linkChipStrip" class="link-chip-strip"></div>
                  </div>
                </div>

                <div id="soloBanner" class="solo-banner" style="display:none;" role="status">
                  <span class="solo-banner-dot" aria-hidden="true"></span>
                  <span id="soloBannerLabel" class="solo-banner-label"></span>
                  <button id="soloExitBtn" class="solo-exit-btn" type="button" data-i18n="soloExitBtn"></button>
                </div>

                <div id="partContextMenu" class="part-context-menu" style="display:none;" role="menu" aria-label="Part Actions">
                  <div id="ctxMenuTitle" class="ctx-menu-header"></div>
                  <button id="ctxSoloBtn" class="ctx-menu-item is-primary" type="button" role="menuitem" data-i18n="ctxSoloPart"></button>
                  <button id="ctxExitSoloBtn" class="ctx-menu-item" type="button" role="menuitem" style="display:none;" data-i18n="ctxExitSolo"></button>
                  <button id="ctxHideBtn" class="ctx-menu-item" type="button" role="menuitem" data-i18n="ctxHidePart"></button>
                  <button id="ctxPatternBtn" class="ctx-menu-item" type="button" role="menuitem" data-i18n="ctxViewPattern"></button>
                  <button id="ctxResetPoseBtn" class="ctx-menu-item" type="button" role="menuitem" data-i18n="ctxResetPose"></button>
                </div>

                <div id="stageHint" class="stage-hint"></div>
              </div>
            </div>

            <div class="scrubber-bar">
              <button id="playGrowthBtn" class="btn-subtle" style="height:30px;padding:0 10px;">
                ${ICONS.play}<span data-i18n="btnPlay"></span>
              </button>
              <span id="scrubberLabel" class="scrubber-label"></span>
              <input id="growthSlider" class="range-input" type="range" min="1" max="1" value="1" aria-label="Growth Scrubber" />
            </div>
          </section>

          <aside class="inspector-pane" aria-label="Yarn & Physics Inspector">
            <div id="partPoseSection" class="inspector-section part-pose-section" style="display:none;">
              <div class="pose-header">
                <div class="section-title" data-i18n="secPartPose"></div>
                <button id="poseResetBtn" class="parts-mini-btn" type="button" data-i18n="btnPoseReset"></button>
              </div>
              <div id="posePartPills" class="pose-part-pills"></div>
              <div id="poseSymmetryRow" class="pose-symmetry-row" style="display:none;">
                <div class="pose-side-switch" role="group" aria-label="Bilateral Side">
                  <button id="poseSideLBtn" class="pose-side-btn" type="button" data-i18n="partSideLeft"></button>
                  <button id="poseSideRBtn" class="pose-side-btn is-active" type="button" data-i18n="partSideRight"></button>
                </div>
                <div class="pose-sym-actions">
                  <button id="poseSymmetryBtn" class="parts-mini-btn is-active" type="button" data-i18n="symmetryToggle"></button>
                  <button id="poseCenterAlignBtn" class="parts-mini-btn" type="button" data-i18n="centerAlign"></button>
                </div>
              </div>

              <div class="control-row">
                <div class="control-head">
                  <span data-i18n="lblPoseY"></span>
                  <span id="poseYVal" class="control-val">0.00</span>
                </div>
                <input id="poseYSlider" class="range-input" type="range" min="-3" max="3" step="0.05" value="0" />
              </div>

              <div class="control-row">
                <div class="control-head">
                  <span data-i18n="lblPoseZ"></span>
                  <span id="poseZVal" class="control-val">0.00</span>
                </div>
                <input id="poseZSlider" class="range-input" type="range" min="-3" max="3" step="0.05" value="0" />
              </div>

              <div class="control-row">
                <div class="control-head">
                  <span data-i18n="lblPoseX"></span>
                  <span id="poseXVal" class="control-val">0.00</span>
                </div>
                <input id="poseXSlider" class="range-input" type="range" min="-2.5" max="2.5" step="0.05" value="0" />
              </div>

              <div class="control-row">
                <div class="control-head">
                  <span data-i18n="lblPosePitch"></span>
                  <span id="posePitchVal" class="control-val">0°</span>
                </div>
                <input id="posePitchSlider" class="range-input" type="range" min="-90" max="90" step="1" value="0" />
              </div>

              <div class="control-row">
                <div class="control-head">
                  <span data-i18n="lblPoseYaw"></span>
                  <span id="poseYawVal" class="control-val">0°</span>
                </div>
                <input id="poseYawSlider" class="range-input" type="range" min="-90" max="90" step="1" value="0" />
              </div>

              <div class="control-row">
                <div class="control-head">
                  <span data-i18n="lblPoseRoll"></span>
                  <span id="poseRollVal" class="control-val">0°</span>
                </div>
                <input id="poseRollSlider" class="range-input" type="range" min="-90" max="90" step="1" value="0" />
              </div>

              <div class="control-row">
                <div class="control-head">
                  <span data-i18n="lblPoseScale"></span>
                  <span id="poseScaleVal" class="control-val">1.00×</span>
                </div>
                <input id="poseScaleSlider" class="range-input" type="range" min="0.60" max="1.50" step="0.02" value="1" />
              </div>

              <div id="poseOpenRow" class="control-row">
                <div class="control-head">
                  <span data-i18n="lblPoseOpen"></span>
                  <span id="poseOpenVal" class="control-val">0°</span>
                </div>
                <input id="poseOpenSlider" class="range-input" type="range" min="-25" max="30" step="1" value="0" />
              </div>
            </div>

            <div class="inspector-section">
              <div class="section-title" data-i18n="secYarnStyle"></div>
              <div class="two-grid">
                <button class="mode-card is-active" data-yarn-style="yu">
                  <span data-i18n="styleYu"></span>
                  <small data-i18n="styleYuSub"></small>
                </button>
                <button class="mode-card" data-yarn-style="yo">
                  <span data-i18n="styleYo"></span>
                  <small data-i18n="styleYoSub"></small>
                </button>
              </div>
              <div class="two-grid">
                <button class="mode-card is-active" data-render="yarn">
                  <span data-i18n="renderYarn"></span>
                  <small data-i18n="renderYarnSub"></small>
                </button>
                <button class="mode-card" data-render="knit-mesh">
                  <span data-i18n="renderKnitMesh"></span>
                  <small data-i18n="renderKnitMeshSub"></small>
                </button>
                <button class="mode-card" data-render="skeleton">
                  <span data-i18n="renderSkel"></span>
                  <small data-i18n="renderSkelSub"></small>
                </button>
                <button class="mode-card" data-render="strain">
                  <span data-i18n="renderStrain"></span>
                  <small data-i18n="renderStrainSub"></small>
                </button>
                <button class="mode-card" data-render="follow" style="grid-column: 1 / -1;">
                  <span data-i18n="renderFollow"></span>
                  <small data-i18n="renderFollowSub"></small>
                </button>
              </div>
            </div>

            <div class="inspector-section">
              <div class="section-title" data-i18n="secPalette"></div>
              <div id="paletteGrid" class="yarn-palette"></div>
            </div>

            <div class="inspector-section">
              <div class="section-title" data-i18n="secPhysics"></div>

              <div class="control-row">
                <div class="control-head">
                  <span data-i18n="lblCoupling"></span>
                  <span id="couplingVal" class="control-val">0.62</span>
                </div>
                <input id="couplingSlider" class="range-input" type="range" min="0" max="1" step="0.05" value="0.62" />
              </div>

              <div class="control-row">
                <div class="control-head">
                  <span data-i18n="lblTension"></span>
                  <span id="tensionVal" class="control-val">1.00</span>
                </div>
                <input id="tensionSlider" class="range-input" type="range" min="0.82" max="1.24" step="0.02" value="1.00" />
              </div>

              <div class="control-row">
                <div class="control-head">
                  <span data-i18n="lblPlump"></span>
                  <span id="plumpVal" class="control-val">1.06×</span>
                </div>
                <input id="plumpSlider" class="range-input" type="range" min="0.80" max="1.45" step="0.02" value="1.06" />
              </div>

              <div class="control-row">
                <div class="control-head">
                  <span data-i18n="lblStiff"></span>
                  <span id="stiffVal" class="control-val">0.58</span>
                </div>
                <input id="stiffSlider" class="range-input" type="range" min="0.10" max="0.95" step="0.02" value="0.58" />
              </div>

              <div class="control-row">
                <div class="control-head">
                  <span data-i18n="lblDrawstring"></span>
                  <span id="drawstringVal" class="control-val">68%</span>
                </div>
                <input id="drawstringSlider" class="range-input" type="range" min="0" max="100" step="1" value="68" />
              </div>

              <div class="control-row">
                <div class="control-head">
                  <span data-i18n="lblStuffing"></span>
                  <span id="stuffingVal" class="control-val">80%</span>
                </div>
                <input id="stuffingSlider" class="range-input" type="range" min="0" max="115" step="1" value="80" />
              </div>

              <div class="control-row">
                <div class="control-head">
                  <span data-i18n="lblElasticity"></span>
                  <span id="elasticityVal" class="control-val">56%</span>
                </div>
                <input id="elasticitySlider" class="range-input" type="range" min="0" max="100" step="2" value="56" />
              </div>

              <div class="control-row">
                <div class="control-head">
                  <span data-i18n="lblBlo"></span>
                  <span id="bloVal" class="control-val">0.72</span>
                </div>
                <input id="bloSlider" class="range-input" type="range" min="0" max="1" step="0.05" value="0.72" />
              </div>
            </div>

            <div class="inspector-section" style="border-bottom:none;">
              <div class="follow-hint" data-i18n="followHelp"></div>
            </div>
          </aside>
        </main>
      </div>
      <div id="toast" class="toast" role="status" aria-live="polite"></div>
    `;

    const q = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
    this.refs = {
      workspace: q("workspace"),
      presetSelect: q<HTMLSelectElement>("presetSelect"),
      presetBlurb: q("presetBlurb"),
      partsPanel: q("partsPanel"),
      partsChipList: q("partsChipList"),
      partsNote: q("partsNote"),
      partsDressAllBtn: q<HTMLButtonElement>("partsDressAllBtn"),
      partsBodyOnlyBtn: q<HTMLButtonElement>("partsBodyOnlyBtn"),
      leftModeTabs: q("leftModeTabs"),
      leftTabTextBtn: q<HTMLButtonElement>("leftTabTextBtn"),
      leftTabChartBtn: q<HTMLButtonElement>("leftTabChartBtn"),
      stitchLocatorCard: q("stitchLocatorCard"),
      stitchLocatorPart: q("stitchLocatorPart"),
      stitchLocatorPos: q("stitchLocatorPos"),
      stitchLocatorDetail: q("stitchLocatorDetail"),
      stitchLocatorClearBtn: q<HTMLButtonElement>("stitchLocatorClearBtn"),
      patternViewShell: q("patternViewShell"),
      togglePatternEditBtn: q<HTMLButtonElement>("togglePatternEditBtn"),
      patternHighlightView: q("patternHighlightView"),
      patternInput: q<HTMLTextAreaElement>("patternInput"),
      quickTokensBar: q("quickTokensBar"),
      leftFlatChartWrap: q("leftFlatChartWrap"),
      leftFlatChartTitle: q("leftFlatChartTitle"),
      leftFlatChartMeta: q("leftFlatChartMeta"),
      leftFlatChartCanvas: q("leftFlatChartCanvas"),
      modeBadge: q("modeBadge"),
      lintSummary: q("lintSummary"),
      lintMessage: q("lintMessage"),
      stitchTotalText: q("stitchTotalText"),
      diagList: q("diagList"),
      roundList: q("roundList"),
      viewport3d: q("viewport3d"),
      viewport3dHost: q("viewport3dHost"),
      soloBanner: q("soloBanner"),
      soloBannerLabel: q("soloBannerLabel"),
      soloExitBtn: q<HTMLButtonElement>("soloExitBtn"),
      partContextMenu: q("partContextMenu"),
      ctxMenuTitle: q("ctxMenuTitle"),
      ctxSoloBtn: q<HTMLButtonElement>("ctxSoloBtn"),
      ctxExitSoloBtn: q<HTMLButtonElement>("ctxExitSoloBtn"),
      ctxHideBtn: q<HTMLButtonElement>("ctxHideBtn"),
      ctxPatternBtn: q<HTMLButtonElement>("ctxPatternBtn"),
      ctxResetPoseBtn: q<HTMLButtonElement>("ctxResetPoseBtn"),
      growthSlider: q<HTMLInputElement>("growthSlider"),
      scrubberLabel: q("scrubberLabel"),
      playGrowthBtn: q<HTMLButtonElement>("playGrowthBtn"),
      orbitModeBtn: q<HTMLButtonElement>("orbitModeBtn"),
      embroideryModeBtn: q<HTMLButtonElement>("embroideryModeBtn"),
      blushModeBtn: q<HTMLButtonElement>("blushModeBtn"),
      tugModeBtn: q<HTMLButtonElement>("tugModeBtn"),
      linkModeBtn: q<HTMLButtonElement>("linkModeBtn"),
      relaxBtn: q<HTMLButtonElement>("relaxBtn"),
      resetCamBtn: q<HTMLButtonElement>("resetCamBtn"),
      gizmoBar: q("gizmoBar"),
      gizmoPartLabel: q("gizmoPartLabel"),
      gizmoSymGroup: q("gizmoSymGroup"),
      gizmoSymmetryBtn: q<HTMLButtonElement>("gizmoSymmetryBtn"),
      gizmoCenterAlignBtn: q<HTMLButtonElement>("gizmoCenterAlignBtn"),
      gizmoResetBtn: q<HTMLButtonElement>("gizmoResetBtn"),
      gizmoDeselectBtn: q<HTMLButtonElement>("gizmoDeselectBtn"),
      craftBar: q("craftBar"),
      craftEmbroideryPanel: q("craftEmbroideryPanel"),
      craftHoleBadge: q("craftHoleBadge"),
      craftEmbSymBtn: q<HTMLButtonElement>("craftEmbSymBtn"),
      craftEmbSwatches: q("craftEmbSwatches"),
      craftPlies2Btn: q<HTMLButtonElement>("craftPlies2Btn"),
      craftPlies4Btn: q<HTMLButtonElement>("craftPlies4Btn"),
      craftFinishStrokeBtn: q<HTMLButtonElement>("craftFinishStrokeBtn"),
      craftEmbUndoBtn: q<HTMLButtonElement>("craftEmbUndoBtn"),
      craftEmbResetBtn: q<HTMLButtonElement>("craftEmbResetBtn"),
      craftRecipeText: q("craftRecipeText"),
      craftBlushPanel: q("craftBlushPanel"),
      craftBlushSymBtn: q<HTMLButtonElement>("craftBlushSymBtn"),
      craftBlushSwatches: q("craftBlushSwatches"),
      craftBlushRadiusSlider: q<HTMLInputElement>("craftBlushRadiusSlider"),
      craftBlushRadiusVal: q("craftBlushRadiusVal"),
      craftBlushOpacitySlider: q<HTMLInputElement>("craftBlushOpacitySlider"),
      craftBlushOpacityVal: q("craftBlushOpacityVal"),
      craftBlushUndoBtn: q<HTMLButtonElement>("craftBlushUndoBtn"),
      craftBlushClearBtn: q<HTMLButtonElement>("craftBlushClearBtn"),
      craftBlushResetBtn: q<HTMLButtonElement>("craftBlushResetBtn"),
      craftLinkPanel: q("craftLinkPanel"),
      linkSnapBadge: q("linkSnapBadge"),
      linkKindSeamBtn: q<HTMLButtonElement>("linkKindSeamBtn"),
      linkKindBridgeBtn: q<HTMLButtonElement>("linkKindBridgeBtn"),
      linkSpreadBtn: q<HTMLButtonElement>("linkSpreadBtn"),
      linkShiftMinusBtn: q<HTMLButtonElement>("linkShiftMinusBtn"),
      linkShiftPlusBtn: q<HTMLButtonElement>("linkShiftPlusBtn"),
      linkUndoBtn: q<HTMLButtonElement>("linkUndoBtn"),
      linkClearBtn: q<HTMLButtonElement>("linkClearBtn"),
      linkResetBtn: q<HTMLButtonElement>("linkResetBtn"),
      linkApplyBtn: q<HTMLButtonElement>("linkApplyBtn"),
      linkChipStrip: q("linkChipStrip"),
      stageHint: q("stageHint"),
      statShapeVal: q("statShapeVal"),
      statCapsulesVal: q("statCapsulesVal"),
      statStrainVal: q("statStrainVal"),
      statMsVal: q("statMsVal"),
      partPoseSection: q("partPoseSection"),
      posePartPills: q("posePartPills"),
      poseSymmetryRow: q("poseSymmetryRow"),
      poseSideLBtn: q<HTMLButtonElement>("poseSideLBtn"),
      poseSideRBtn: q<HTMLButtonElement>("poseSideRBtn"),
      poseSymmetryBtn: q<HTMLButtonElement>("poseSymmetryBtn"),
      poseCenterAlignBtn: q<HTMLButtonElement>("poseCenterAlignBtn"),
      poseResetBtn: q<HTMLButtonElement>("poseResetBtn"),
      poseYSlider: q<HTMLInputElement>("poseYSlider"),
      poseZSlider: q<HTMLInputElement>("poseZSlider"),
      poseXSlider: q<HTMLInputElement>("poseXSlider"),
      posePitchSlider: q<HTMLInputElement>("posePitchSlider"),
      poseYawSlider: q<HTMLInputElement>("poseYawSlider"),
      poseRollSlider: q<HTMLInputElement>("poseRollSlider"),
      poseScaleSlider: q<HTMLInputElement>("poseScaleSlider"),
      poseOpenSlider: q<HTMLInputElement>("poseOpenSlider"),
      poseOpenRow: q("poseOpenRow"),
      poseYVal: q("poseYVal"),
      poseZVal: q("poseZVal"),
      poseXVal: q("poseXVal"),
      posePitchVal: q("posePitchVal"),
      poseYawVal: q("poseYawVal"),
      poseRollVal: q("poseRollVal"),
      poseScaleVal: q("poseScaleVal"),
      poseOpenVal: q("poseOpenVal"),
      paletteGrid: q("paletteGrid"),
      couplingSlider: q<HTMLInputElement>("couplingSlider"),
      tensionSlider: q<HTMLInputElement>("tensionSlider"),
      stuffingSlider: q<HTMLInputElement>("stuffingSlider"),
      elasticitySlider: q<HTMLInputElement>("elasticitySlider"),
      drawstringSlider: q<HTMLInputElement>("drawstringSlider"),
      plumpSlider: q<HTMLInputElement>("plumpSlider"),
      bloSlider: q<HTMLInputElement>("bloSlider"),
      stiffSlider: q<HTMLInputElement>("stiffSlider"),
      couplingVal: q("couplingVal"),
      tensionVal: q("tensionVal"),
      stuffingVal: q("stuffingVal"),
      elasticityVal: q("elasticityVal"),
      drawstringVal: q("drawstringVal"),
      plumpVal: q("plumpVal"),
      bloVal: q("bloVal"),
      stiffVal: q("stiffVal"),
      layoutToggleBtn: q<HTMLButtonElement>("layoutToggleBtn"),
      layoutToggleText: q("layoutToggleText"),
      langToggleBtn: q<HTMLButtonElement>("langToggleBtn"),
      exportSvgBtn: q<HTMLButtonElement>("exportSvgBtn"),
      exportPngBtn: q<HTMLButtonElement>("exportPngBtn"),
      toast: q("toast")
    };
  }

  private initPhysicsBackend(): void {
    try {
      this.worker = new Worker(new URL("./physics/physics.worker.ts", import.meta.url), {
        type: "module"
      });
      this.worker.onmessage = (ev: MessageEvent<WorkerResponse>) => {
        this.workerBusy = false;
        const msg = ev.data;
        if (msg.type === "frame") {
          this.handlePhysicsFrame(
            msg.positions,
            msg.strain,
            msg.gapRisk,
            msg.telemetry,
            msg.hoodPositions
          );
        }
      };
      this.worker.onerror = () => {
        this.worker?.terminate();
        this.worker = null;
        this.fallbackSolver = new YarnPhysicsSolver();
        if (this.state.graph) {
          this.fallbackSolver.loadTopology(this.state.graph, this.state.physics);
          this.fallbackSolver.setActiveRoundLimit(this.state.activeRoundLimit);
        }
      };
    } catch {
      this.fallbackSolver = new YarnPhysicsSolver();
    }
  }

  private postPhysics(req: WorkerRequest): void {
    if (req.type !== "step") {
      this.settledFrames = 0;
    }
    if (this.worker) {
      if (req.type === "step") {
        if (this.workerBusy) return;
        this.workerBusy = true;
      }
      this.worker.postMessage(req);
      return;
    }
    if (!this.fallbackSolver) return;
    switch (req.type) {
      case "load":
        this.fallbackSolver.loadTopology(req.graph, req.params);
        this.fallbackSolver.setActiveRoundLimit(req.activeRoundLimit);
        if (req.hoodGraph) this.fallbackSolver.setHoodOverlay(req.hoodGraph, req.hoodTransform);
        this.handlePhysicsFrame(
          this.fallbackSolver.pos,
          this.fallbackSolver.strain,
          this.fallbackSolver.gapRisk,
          this.fallbackSolver.lastTelemetry,
          this.fallbackSolver.hoodCloth.isActive() ? this.fallbackSolver.hoodCloth.pos : undefined
        );
        break;
      case "hoodOverlay":
        this.fallbackSolver.setHoodOverlay(req.hoodGraph, req.hoodTransform);
        this.fallbackSolver.step(2);
        this.handlePhysicsFrame(
          this.fallbackSolver.pos,
          this.fallbackSolver.strain,
          this.fallbackSolver.gapRisk,
          this.fallbackSolver.lastTelemetry,
          this.fallbackSolver.hoodCloth.isActive() ? this.fallbackSolver.hoodCloth.pos : undefined
        );
        break;
      case "params":
        this.fallbackSolver.updateParams(req.params);
        break;
      case "roundLimit":
        this.fallbackSolver.setActiveRoundLimit(req.limit);
        break;
      case "grabStart":
        this.fallbackSolver.startGrab(req.nodeId, req.x, req.y, req.z, req.partId);
        break;
      case "grabMove":
        this.fallbackSolver.moveGrab(req.x, req.y, req.z);
        break;
      case "grabEnd":
        this.fallbackSolver.endGrab();
        break;
      case "step": {
        const tel = this.fallbackSolver.step(req.substeps ?? 2);
        this.handlePhysicsFrame(
          this.fallbackSolver.pos,
          this.fallbackSolver.strain,
          this.fallbackSolver.gapRisk,
          tel,
          this.fallbackSolver.hoodCloth.isActive() ? this.fallbackSolver.hoodCloth.pos : undefined
        );
        break;
      }
    }
  }

  private initScene3D(): void {
    this.scene3d = new CrochetScene3D(this.refs.viewport3dHost, {
      onGrabStart: (nodeId, x, y, z, partId) => {
        this.isGrabbing = true;
        this.settledFrames = 0;
        this.postPhysics({ type: "grabStart", nodeId, x, y, z, partId });
      },
      onGrabMove: (x, y, z) => {
        this.settledFrames = 0;
        this.postPhysics({ type: "grabMove", x, y, z });
      },
      onGrabEnd: () => {
        this.isGrabbing = false;
        this.settledFrames = 0;
        this.postPhysics({ type: "grabEnd" });
      },
      onSelectRound: (roundIndex) => {
        this.state.selectedRound = this.state.selectedRound === roundIndex ? -1 : roundIndex;
        this.syncSelectionViews();
      },
      onSelectPart: (partId) => {
        this.handleSelect3DPart(partId, true);
      },
      onSelectStitch: (partId, nodeId) => {
        this.handleSelect3DStitch(partId, nodeId);
      },
      onPartContextMenu: (partId, clientX, clientY) => {
        this.openPartContextMenu(partId, clientX, clientY);
      },
      onPartTransformChange: (partId, tf, liveDragging) => {
        this.state.partTransforms = applySymmetryTransform(
          this.state.partTransforms,
          partId,
          tf,
          this.state.symmetryEnabled
        );
        const { baseId, side } = parsePartId(partId);
        if (side !== 0) this.state.lastSideByBase[baseId] = side;
        if (this.state.activePosePartId !== partId) {
          this.state.activePosePartId = partId;
          this.renderPartPoseControls();
        } else {
          this.syncPoseSlidersFromState();
        }
        const part = this.getCurrentPreset().parts?.find((p) => p.id === baseId);
        if (part?.mount === "snowman-hood") {
          window.clearTimeout(this.hoodPoseTimer);
          if (!liveDragging) {
            this.settledFrames = 0;
            this.syncHoodOverlayPhysics();
          } else {
            this.hoodPoseTimer = window.setTimeout(() => {
              this.settledFrames = 0;
              this.syncHoodOverlayPhysics();
            }, 65);
          }
        }
      },
      onHoverStitchHole: (hole) => {
        this.state.hoverStitchHole = hole;
        this.updateCraftHoleBadge();
      },
      onEmbroideryClickHole: (hole) => {
        this.handleEmbroideryClickHole(hole);
      },
      onEmbroideryFinishStroke: () => {
        this.commitPendingEmbroideryStroke();
      },
      onBlushDab: (hole) => {
        this.handleBlushDab(hole);
      },
      onLinkHoverNode: (nodeId, hoverLinkId) => {
        this.state.linkHoverNode = nodeId;
        this.state.linkHoverWireId = hoverLinkId;
        this.updateLinkSnapBadge();
      },
      onLinkPickStart: (nodeId) => {
        this.state.linkPendingFromNode = nodeId;
        this.syncLinkOverlay();
        this.renderCraftBar();
      },
      onLinkCommitPair: (nodeA, nodeB) => {
        this.handleLinkCommitPair(nodeA, nodeB);
      },
      onLinkRemoveById: (linkId) => {
        this.removePendingLinkById(linkId);
      },
      onLinkCancelPending: () => {
        if (this.state.linkPendingFromNode >= 0) {
          this.state.linkPendingFromNode = -1;
          this.syncLinkOverlay();
          this.renderCraftBar();
        }
      }
    });
    this.scene3d.setSymmetryEnabled(this.state.symmetryEnabled);
    this.scene3d.setEmbroideryTool({
      color: this.state.embroideryColor,
      plies: this.state.embroideryPlies,
      symmetric: this.state.embroiderySymmetric
    });
    this.scene3d.setBlushTool({
      color: this.state.blushColor,
      radius: this.state.blushRadius,
      opacity: this.state.blushOpacity,
      symmetric: this.state.blushSymmetric
    });
  }

  private resolveSelectablePartId(partId: string): string {
    const { baseId, side } = parsePartId(partId);
    if (!isBilateralAccessory(baseId)) return baseId;
    if (side !== 0) return makeSidePartId(baseId, side);
    if (this.state.selected3DPartId) {
      const curSel = parsePartId(this.state.selected3DPartId);
      if (curSel.baseId === baseId && curSel.side !== 0) {
        return makeSidePartId(baseId, curSel.side);
      }
    }
    const curPose = parsePartId(this.state.activePosePartId);
    if (curPose.baseId === baseId && curPose.side !== 0) {
      return makeSidePartId(baseId, curPose.side);
    }
    const remembered = this.state.lastSideByBase[baseId] ?? 1;
    return makeSidePartId(baseId, remembered);
  }

  private getPartDisplayLabel(partId: string): string {
    const { baseId, side } = parsePartId(partId);
    if (baseId === "body") return this.t("partBody");
    if (baseId === "finishing") return this.t("partFinishing");
    const part = this.getCurrentPreset().parts?.find((p) => p.id === baseId);
    const baseName = part ? (this.state.lang === "zh" ? part.nameZh : part.nameEn) : baseId;
    if (side === 0) return baseName;
    const sideLabel = side === -1 ? this.t("partSideLeft") : this.t("partSideRight");
    return this.state.lang === "zh" ? `${baseName}（${sideLabel}）` : `${baseName} (${sideLabel})`;
  }

  private openPartContextMenu(partId: string, clientX: number, clientY: number): void {
    this.state.contextMenuPartId = partId;
    const { baseId } = parsePartId(partId);
    const preset = this.getCurrentPreset();
    const isBody = baseId === "body";
    const hasAccessories = (preset.parts?.length ?? 0) > 0 || Boolean(preset.hasSnowmanFinishing);
    const hasVisibleAccessory = this.state.visiblePartIds.size > 0 || this.state.showFinishing;
    const hasPattern = isBody || Boolean(preset.parts?.some((p) => p.id === baseId));

    this.refs.ctxMenuTitle.textContent = this.getPartDisplayLabel(partId);
    this.refs.ctxSoloBtn.style.display = hasAccessories ? "flex" : "none";
    this.refs.ctxExitSoloBtn.style.display = this.state.soloPartId !== null ? "flex" : "none";
    this.refs.ctxHideBtn.style.display = !isBody || hasVisibleAccessory ? "flex" : "none";
    this.refs.ctxPatternBtn.style.display = hasPattern ? "flex" : "none";
    this.refs.ctxResetPoseBtn.style.display = !isBody && this.state.soloPartId === null ? "flex" : "none";

    const menu = this.refs.partContextMenu;
    menu.style.display = "flex";
    const rect = this.refs.viewport3d.getBoundingClientRect();
    const menuW = menu.offsetWidth || 184;
    const menuH = menu.offsetHeight || 168;
    const pad = 10;
    const localX = clientX - rect.left;
    const localY = clientY - rect.top;
    const clampedX = Math.max(pad, Math.min(rect.width - menuW - pad, localX));
    const clampedY = Math.max(pad, Math.min(rect.height - menuH - pad, localY));
    menu.style.left = `${Math.round(clampedX)}px`;
    menu.style.top = `${Math.round(clampedY)}px`;
  }

  private closePartContextMenu(): void {
    if (this.state.contextMenuPartId === null && this.refs.partContextMenu.style.display === "none") {
      return;
    }
    this.state.contextMenuPartId = null;
    this.refs.partContextMenu.style.display = "none";
  }

  private renderSoloBanner(): void {
    const soloId = this.state.soloPartId;
    if (!soloId) {
      this.refs.soloBanner.style.display = "none";
      return;
    }
    this.refs.soloBanner.style.display = "inline-flex";
    const sep = this.state.lang === "zh" ? "：" : ": ";
    this.refs.soloBannerLabel.textContent = `${this.t("soloBannerPrefix")}${sep}${this.getPartDisplayLabel(soloId)} · ${this.t("soloBannerTip")}`;
  }

  private soloPart(partId: string): void {
    this.closePartContextMenu();
    if (this.state.soloPartId === null) {
      this.state.preSoloSnapshot = {
        visiblePartIds: new Set(this.state.visiblePartIds),
        showFinishing: this.state.showFinishing,
        bodyVisible: this.state.bodyVisible
      };
    }
    this.state.soloPartId = partId;
    this.state.selected3DPartId = null;
    this.scene3d.setSoloInspectMode(true);

    const { baseId } = parsePartId(partId);
    if (baseId === "body") {
      this.state.bodyVisible = true;
      this.state.visiblePartIds.clear();
      this.state.showFinishing = false;
      if (this.state.selectedStitch && this.state.selectedStitch.partId !== "body") {
        this.clearStitchSelection();
      }
    } else if (baseId === "finishing") {
      this.state.bodyVisible = false;
      this.state.visiblePartIds.clear();
      this.state.showFinishing = true;
      if (this.state.selectedStitch) this.clearStitchSelection();
    } else {
      this.state.bodyVisible = false;
      this.state.visiblePartIds = new Set([baseId]);
      this.state.showFinishing = false;
      if (this.state.selectedStitch && this.state.selectedStitch.partId !== baseId) {
        this.clearStitchSelection();
      }
    }

    const targetPatternPart = baseId === "body" ? "body" : baseId;
    const hasWrittenPattern =
      targetPatternPart === "body" ||
      Boolean(this.getCurrentPreset().parts?.some((p) => p.id === targetPatternPart));
    if (hasWrittenPattern) {
      this.state.patternEditMode = false;
      this.state.leftPanelTab = "text";
      this.selectActivePart(targetPatternPart, false);
    }

    this.scene3d.setBodyVisible(this.state.bodyVisible);
    this.scene3d.setAccessoryAssembly(
      this.state.compiledParts,
      this.state.visiblePartIds,
      this.state.showFinishing,
      this.state.partTransforms
    );
    this.scene3d.focusOnPart(partId);
    this.renderGizmoBar();
    this.renderPartPoseControls();
    this.renderPartsBar();
    this.renderSoloBanner();
    this.refs.stageHint.textContent = this.getStageHintForMode(this.state.interactMode);
  }

  private exitSoloMode(restoreSnapshot = true): void {
    this.closePartContextMenu();
    const snap = this.state.preSoloSnapshot;
    this.state.soloPartId = null;
    this.state.preSoloSnapshot = null;
    this.scene3d.setSoloInspectMode(false);
    if (restoreSnapshot && snap) {
      this.state.visiblePartIds = new Set(snap.visiblePartIds);
      this.state.showFinishing = snap.showFinishing;
      this.state.bodyVisible = true;
    } else {
      this.state.bodyVisible = true;
    }
    this.scene3d.setBodyVisible(this.state.bodyVisible);
    this.scene3d.setAccessoryAssembly(
      this.state.compiledParts,
      this.state.visiblePartIds,
      this.state.showFinishing,
      this.state.partTransforms
    );
    if (restoreSnapshot) {
      this.syncHoodOverlayPhysics();
      this.scene3d.fitCamera(this.state.presetId.startsWith("disc-"));
    }
    this.renderGizmoBar();
    this.renderPartPoseControls();
    this.renderPartsBar();
    this.renderSoloBanner();
    this.refs.stageHint.textContent = this.getStageHintForMode(this.state.interactMode);
  }

  private hidePartFromContextMenu(partId: string): void {
    this.closePartContextMenu();
    const { baseId } = parsePartId(partId);
    if (baseId === "body") {
      if (this.state.visiblePartIds.size === 0 && !this.state.showFinishing) return;
      this.state.bodyVisible = false;
      this.scene3d.setBodyVisible(false);
      if (this.state.selectedStitch?.partId === "body") this.clearStitchSelection();
      this.renderPartsBar();
      return;
    }
    if (baseId === "finishing") {
      this.state.showFinishing = false;
      if (this.state.selected3DPartId === "finishing") this.handleSelect3DPart(null, false);
    } else {
      this.state.visiblePartIds.delete(baseId);
      if (
        this.state.selected3DPartId &&
        parsePartId(this.state.selected3DPartId).baseId === baseId
      ) {
        this.handleSelect3DPart(null, false);
      }
      if (this.state.selectedStitch && this.state.selectedStitch.partId === baseId) {
        this.clearStitchSelection();
      }
    }
    if (this.state.soloPartId && parsePartId(this.state.soloPartId).baseId === baseId) {
      this.exitSoloMode(true);
      return;
    }
    this.scene3d.setAccessoryAssembly(
      this.state.compiledParts,
      this.state.visiblePartIds,
      this.state.showFinishing,
      this.state.partTransforms
    );
    const part = this.getCurrentPreset().parts?.find((p) => p.id === baseId);
    if (part?.mount === "snowman-hood") {
      this.syncHoodOverlayPhysics();
    }
    this.renderPartsBar();
  }

  private handleSelect3DPart(partId: string | null, syncChart = false): void {
    if (this.state.soloPartId !== null) {
      this.state.selected3DPartId = null;
      this.scene3d.setSelectedPart(null);
      this.renderGizmoBar();
      return;
    }
    const resolved = partId ? this.resolveSelectablePartId(partId) : null;
    this.state.selected3DPartId = resolved;
    this.scene3d.setSelectedPart(resolved);
    if (resolved) {
      const { baseId, side } = parsePartId(resolved);
      if (side !== 0) this.state.lastSideByBase[baseId] = side;
      this.state.activePosePartId = resolved;
      this.renderPartPoseControls();
      if (syncChart && baseId !== "finishing" && this.state.activePartId !== baseId) {
        this.selectActivePart(baseId, false);
      }
    }
    this.renderGizmoBar();
  }

  private handleSelect3DStitch(partId: string | null, nodeId: number | null): void {
    if (!partId || nodeId === null || nodeId < 0) {
      this.state.selectedStitch = null;
      this.scene3d.setSelectedStitch(null);
      this.renderStitchLocatorCard();
      this.renderPatternHighlightView(false);
      return;
    }

    const baseId = partId === "body" ? "body" : parsePartId(partId).baseId;
    if (this.state.activePartId !== baseId) {
      this.selectActivePart(baseId, false, true);
    }

    const graph = baseId === "body" ? this.state.graph : this.state.editorGraph;
    const loc = graph ? describeStitchLocation(graph, nodeId) : null;
    this.state.selectedStitch = { partId: baseId, nodeId };
    this.state.selectedRound = loc ? loc.roundIndex : -1;
    this.state.patternEditMode = false;
    this.state.leftPanelTab = "text";

    this.scene3d.setSelectedStitch(this.state.selectedStitch);
    this.syncLeftPanelMode();
    this.syncSelectionViews();
    this.renderStitchLocatorCard();
    this.renderPatternHighlightView(true);
    this.scrollActiveRoundRowIntoView();
  }

  private clearStitchSelection(): void {
    if (!this.state.selectedStitch) return;
    this.state.selectedStitch = null;
    this.scene3d.setSelectedStitch(null);
    this.renderStitchLocatorCard();
    this.renderPatternHighlightView(false);
  }

  private getActiveStitchLocation(): StitchLocationInfo | null {
    const sel = this.state.selectedStitch;
    if (!sel || sel.partId !== this.state.activePartId) return null;
    const graph = sel.partId === "body" ? this.state.graph : this.state.editorGraph;
    if (!graph) return null;
    return describeStitchLocation(graph, sel.nodeId);
  }

  private renderStitchLocatorCard(): void {
    const sel = this.state.selectedStitch;
    const loc = this.getActiveStitchLocation();
    if (!sel || !loc) {
      this.refs.stitchLocatorCard.style.display = "none";
      return;
    }
    this.refs.stitchLocatorCard.style.display = "flex";
    const partLabel =
      sel.partId === "body" ? this.t("partBody") : this.getPartDisplayLabel(sel.partId);
    this.refs.stitchLocatorPart.textContent = partLabel;
    this.refs.stitchLocatorPos.textContent =
      this.state.lang === "zh"
        ? `${loc.roundLabel} · 第 ${loc.stitchIndex1Based} / ${loc.roundStitchCount} 针`
        : `${loc.roundLabel} · St ${loc.stitchIndex1Based} / ${loc.roundStitchCount}`;
    const baseSummary = this.state.lang === "zh" ? loc.summaryZh : loc.summaryEn;
    const multiCount = sel.groupNodeIds && sel.groupNodeIds.length > 1 ? sel.groupNodeIds.length : 0;
    this.refs.stitchLocatorDetail.textContent =
      multiCount > 0
        ? `${baseSummary} · ${this.t("locatorMultiCount")}: ${multiCount}`
        : baseSummary;
  }

  private renderPatternHighlightView(scrollToActive = false): void {
    const raw = this.refs.patternInput.value;
    const loc = this.getActiveStitchLocation();

    const lines: Array<{ lineIndex: number; start: number; end: number; text: string }> = [];
    let pos = 0;
    let lineIndex = 0;
    while (pos <= raw.length) {
      const nl = raw.indexOf("\n", pos);
      const hasNl = nl !== -1;
      let end = hasNl ? nl : raw.length;
      const nextPos = hasNl ? nl + 1 : raw.length + 1;
      if (end > pos && raw[end - 1] === "\r") end--;
      lines.push({ lineIndex, start: pos, end, text: raw.slice(pos, end) });
      lineIndex++;
      pos = nextPos;
    }

    const htmlParts: string[] = [];
    for (const line of lines) {
      const isActiveLine = Boolean(
        loc &&
          (loc.sourceLineIndex === line.lineIndex ||
            (loc.sourceCharStart >= line.start && loc.sourceCharStart < line.end))
      );

      let tokS = -1;
      let tokE = -1;
      let grpS = -1;
      let grpE = -1;
      if (isActiveLine && loc) {
        if (loc.sourceCharEnd > loc.sourceCharStart) {
          tokS = Math.max(line.start, Math.min(line.end, loc.sourceCharStart));
          tokE = Math.max(tokS, Math.min(line.end, loc.sourceCharEnd));
        }
        if (
          loc.repeatGroupStart !== undefined &&
          loc.repeatGroupEnd !== undefined &&
          loc.repeatGroupEnd > loc.repeatGroupStart
        ) {
          grpS = Math.max(line.start, Math.min(line.end, loc.repeatGroupStart));
          grpE = Math.max(grpS, Math.min(line.end, loc.repeatGroupEnd));
        }
      }

      const cuts = new Set<number>([line.start, line.end]);
      if (tokE > tokS) {
        cuts.add(tokS);
        cuts.add(tokE);
      }
      if (grpE > grpS) {
        cuts.add(grpS);
        cuts.add(grpE);
      }

      const tokenRe = /[0-9a-zA-Z\u4e00-\u9fff\[\]]+/g;
      let m: RegExpExecArray | null;
      while ((m = tokenRe.exec(line.text)) !== null) {
        cuts.add(line.start + m.index);
        cuts.add(line.start + m.index + m[0].length);
      }

      const sorted = Array.from(cuts).sort((a, b) => a - b);
      let lineHtml = "";
      for (let i = 0; i < sorted.length - 1; i++) {
        const a = sorted[i];
        const b = sorted[i + 1];
        if (b <= a) continue;
        const seg = raw.slice(a, b);
        const esc = escapeHtml(seg);
        const inTok = tokE > tokS && a >= tokS && b <= tokE;
        const inGrp = grpE > grpS && a >= grpS && b <= grpE;
        const clickable = /\S/.test(seg);
        if (inTok) {
          lineHtml += `<mark class="pat-tok-hit pat-seg" data-start="${a}">${esc}</mark>`;
        } else if (inGrp) {
          lineHtml += clickable
            ? `<span class="pat-group-hit pat-seg" data-start="${a}">${esc}</span>`
            : `<span class="pat-group-hit">${esc}</span>`;
        } else if (clickable) {
          lineHtml += `<span class="pat-seg" data-start="${a}">${esc}</span>`;
        } else {
          lineHtml += esc;
        }
      }

      htmlParts.push(
        `<div class="pat-line${isActiveLine ? " is-active-line" : ""}" data-line-index="${line.lineIndex}" data-line-start="${line.start}"><span class="pat-line-num">${line.lineIndex + 1}</span><span class="pat-line-code">${lineHtml || "&nbsp;"}</span></div>`
      );
    }

    this.refs.patternHighlightView.innerHTML = htmlParts.join("");

    if (scrollToActive) {
      const activeEl = this.refs.patternHighlightView.querySelector<HTMLElement>(".pat-line.is-active-line");
      activeEl?.scrollIntoView({ block: "center", behavior: "smooth" });
    }
  }

  private scrollActiveRoundRowIntoView(): void {
    const activeRow = this.refs.roundList.querySelector<HTMLElement>(".round-row.is-selected");
    activeRow?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }

  private setPatternEditMode(editing: boolean, focusTextarea = false): void {
    this.state.patternEditMode = editing;
    this.refs.patternInput.style.display = editing ? "block" : "none";
    this.refs.patternHighlightView.style.display = editing ? "none" : "block";
    this.refs.togglePatternEditBtn.textContent = editing
      ? this.t("btnDoneEdit")
      : this.t("btnEditPattern");
    this.refs.togglePatternEditBtn.classList.toggle("is-active", editing);
    if (editing && focusTextarea) {
      this.refs.patternInput.focus();
    } else if (!editing) {
      this.renderPatternHighlightView(false);
    }
  }

  private syncLeftPanelMode(): void {
    const activeGraph = this.state.editorGraph ?? this.state.graph;
    const isFlat = activeGraph?.mode === "flat";
    if (!isFlat && this.state.leftPanelTab !== "text") {
      this.state.leftPanelTab = "text";
    }
    this.refs.leftModeTabs.style.display = isFlat ? "inline-flex" : "none";
    this.refs.exportSvgBtn.style.display = isFlat ? "inline-flex" : "none";
    this.refs.leftTabTextBtn.classList.toggle("is-active", this.state.leftPanelTab === "text");
    this.refs.leftTabChartBtn.classList.toggle("is-active", this.state.leftPanelTab === "chart");

    const showFlatChart = isFlat && this.state.leftPanelTab === "chart";
    this.refs.patternViewShell.style.display = showFlatChart ? "none" : "flex";
    this.refs.quickTokensBar.style.display = showFlatChart ? "none" : "flex";
    this.refs.leftFlatChartWrap.style.display = showFlatChart ? "flex" : "none";
    this.setPatternEditMode(this.state.patternEditMode, false);
    if (showFlatChart) {
      this.renderLeftFlatChart();
    }
  }

  private setSymmetryEnabled(enabled: boolean): void {
    this.state.symmetryEnabled = enabled;
    this.scene3d.setSymmetryEnabled(enabled);
    this.refs.gizmoSymmetryBtn.classList.toggle("is-active", enabled);
    this.refs.poseSymmetryBtn.classList.toggle("is-active", enabled);
  }

  private centerAlignActivePair(): void {
    const targetId = this.state.selected3DPartId ?? this.state.activePosePartId;
    if (!targetId || !isBilateralAccessory(targetId)) return;
    const resolved = this.resolveSelectablePartId(targetId);
    this.state.partTransforms = centerAlignSymmetryPair(this.state.partTransforms, resolved);
    this.scene3d.setAccessoryAssembly(
      this.state.compiledParts,
      this.state.visiblePartIds,
      this.state.showFinishing,
      this.state.partTransforms
    );
    this.syncPoseSlidersFromState();
    this.showToast(this.t("toastCenterAligned"));
  }

  private renderGizmoBar(): void {
    const id = this.state.selected3DPartId;
    if (!id || this.state.interactMode !== "orbit" || this.state.soloPartId !== null) {
      this.refs.gizmoBar.style.display = "none";
      return;
    }
    this.refs.gizmoBar.style.display = "flex";
    this.refs.gizmoPartLabel.textContent = `${this.t("gizmoSelected")}：${this.getPartDisplayLabel(id)}`;
    document.querySelectorAll<HTMLButtonElement>("[data-gizmo-mode]").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.gizmoMode === this.state.gizmoMode);
    });
    const bilateral = isBilateralAccessory(id);
    this.refs.gizmoSymGroup.style.display = bilateral ? "inline-flex" : "none";
    this.refs.gizmoSymmetryBtn.classList.toggle("is-active", this.state.symmetryEnabled);
  }

  private formatHoleLabel(hole: StitchHoleRef): string {
    return this.state.lang === "zh"
      ? `R${hole.round + 1} · 第${hole.indexInRound + 1}针`
      : `R${hole.round + 1} · #${hole.indexInRound + 1}`;
  }

  private updateCraftHoleBadge(): void {
    const hole = this.state.hoverStitchHole;
    if (!hole) {
      this.refs.craftHoleBadge.textContent = this.t("craftHoverIdle");
      this.refs.craftHoleBadge.classList.add("is-idle");
    } else {
      this.refs.craftHoleBadge.textContent = this.formatHoleLabel(hole);
      this.refs.craftHoleBadge.classList.remove("is-idle");
    }
  }

  private buildCraftSwatches(): void {
    this.refs.craftEmbSwatches.innerHTML = "";
    for (const c of EMBROIDERY_COLORS) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className =
        "craft-swatch" +
        (c.hex.toLowerCase() === this.state.embroideryColor.toLowerCase() ? " is-active" : "");
      btn.style.background = c.hex;
      btn.title = this.state.lang === "zh" ? c.nameZh : c.nameEn;
      btn.setAttribute("aria-label", btn.title);
      btn.addEventListener("click", () => {
        this.state.embroideryColor = c.hex;
        this.scene3d.setEmbroideryTool({
          color: this.state.embroideryColor,
          plies: this.state.embroideryPlies,
          symmetric: this.state.embroiderySymmetric
        });
        this.renderCraftBar();
      });
      this.refs.craftEmbSwatches.appendChild(btn);
    }

    this.refs.craftBlushSwatches.innerHTML = "";
    for (const c of BLUSH_COLORS) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className =
        "craft-swatch" +
        (c.hex.toLowerCase() === this.state.blushColor.toLowerCase() ? " is-active" : "");
      btn.style.background = c.hex;
      btn.title = this.state.lang === "zh" ? c.nameZh : c.nameEn;
      btn.setAttribute("aria-label", btn.title);
      btn.addEventListener("click", () => {
        this.state.blushColor = c.hex;
        this.scene3d.setBlushTool({
          color: this.state.blushColor,
          radius: this.state.blushRadius,
          opacity: this.state.blushOpacity,
          symmetric: this.state.blushSymmetric
        });
        this.renderCraftBar();
      });
      this.refs.craftBlushSwatches.appendChild(btn);
    }
  }

  private renderCraftBar(): void {
    const mode = this.state.interactMode;
    const showCraft = mode === "embroidery" || mode === "blush" || mode === "link";
    this.refs.craftBar.style.display = showCraft ? "flex" : "none";
    if (!showCraft) return;

    this.refs.craftEmbroideryPanel.style.display = mode === "embroidery" ? "flex" : "none";
    this.refs.craftBlushPanel.style.display = mode === "blush" ? "flex" : "none";
    this.refs.craftLinkPanel.style.display = mode === "link" ? "flex" : "none";
    if (mode !== "link") {
      this.buildCraftSwatches();
    }

    if (mode === "link") {
      this.updateLinkSnapBadge();
      this.refs.linkKindSeamBtn.classList.toggle("is-active", this.state.linkKind === "seam");
      this.refs.linkKindBridgeBtn.classList.toggle("is-active", this.state.linkKind === "quad-bridge");
      this.refs.linkSpreadBtn.classList.toggle("is-active", this.state.linkVisualSpread);
      const hasMulti = Boolean(this.state.graph?.hasBranchJoin);
      this.refs.linkSpreadBtn.style.display = hasMulti ? "inline-flex" : "none";
      this.refs.linkShiftMinusBtn.style.display = hasMulti ? "inline-flex" : "none";
      this.refs.linkShiftPlusBtn.style.display = hasMulti ? "inline-flex" : "none";
      this.refs.linkUndoBtn.disabled =
        this.state.linkPendingFromNode < 0 && this.state.pendingJoinLinks.length === 0;
      this.refs.linkClearBtn.disabled = this.state.pendingJoinLinks.length === 0;
      this.renderLinkChipStrip();
      return;
    }

    if (mode === "embroidery") {
      this.updateCraftHoleBadge();
      this.refs.craftEmbSymBtn.classList.toggle("is-active", this.state.embroiderySymmetric);
      this.refs.craftPlies2Btn.classList.toggle("is-active", this.state.embroideryPlies === 2);
      this.refs.craftPlies4Btn.classList.toggle("is-active", this.state.embroideryPlies === 4);
      this.refs.craftFinishStrokeBtn.disabled = this.state.pendingEmbroideryPoints.length < 2;
      this.refs.craftEmbUndoBtn.disabled =
        this.state.pendingEmbroideryPoints.length === 0 &&
        this.state.surfaceCraft.embroidery.length === 0;

      const lines = formatEmbroideryRecipe(this.state.surfaceCraft.embroidery, this.state.lang);
      if (this.state.pendingEmbroideryPoints.length > 0) {
        const pendingLine = this.state.pendingEmbroideryPoints
          .map((pt) => `R${pt.round + 1}#${pt.indexInRound + 1}`)
          .join(" → ");
        lines.push(`${pendingLine} ...`);
      }
      this.refs.craftRecipeText.textContent =
        lines.length > 0 ? lines.join("  |  ") : this.t("craftRecipeEmpty");
    } else {
      this.refs.craftBlushSymBtn.classList.toggle("is-active", this.state.blushSymmetric);
      this.refs.craftBlushRadiusSlider.value = String(this.state.blushRadius);
      this.refs.craftBlushRadiusVal.textContent = this.state.blushRadius.toFixed(2);
      const pct = Math.round(this.state.blushOpacity * 100);
      this.refs.craftBlushOpacitySlider.value = String(pct);
      this.refs.craftBlushOpacityVal.textContent = `${pct}%`;
      const hasDabs = this.state.surfaceCraft.blushDabs.length > 0;
      this.refs.craftBlushUndoBtn.disabled = !hasDabs;
      this.refs.craftBlushClearBtn.disabled = !hasDabs;
    }
  }

  private handleEmbroideryClickHole(hole: StitchHoleRef): void {
    const pending = this.state.pendingEmbroideryPoints;
    if (pending.length > 0) {
      const last = pending[pending.length - 1];
      if (last.round === hole.round && last.indexInRound === hole.indexInRound) {
        if (pending.length >= 2) {
          this.commitPendingEmbroideryStroke();
        } else {
          this.cancelPendingEmbroideryStroke();
        }
        return;
      }
    }
    this.state.pendingEmbroideryPoints = [
      ...pending,
      { round: hole.round, indexInRound: hole.indexInRound }
    ];
    this.scene3d.setPendingEmbroideryPoints(this.state.pendingEmbroideryPoints);
    this.renderCraftBar();
  }

  private commitPendingEmbroideryStroke(silent = false): void {
    if (this.state.pendingEmbroideryPoints.length < 2) {
      this.cancelPendingEmbroideryStroke();
      return;
    }
    const stroke: EmbroideryStroke = {
      id: `emb-${this.craftStrokeSeq++}`,
      color: this.state.embroideryColor,
      plies: this.state.embroideryPlies,
      symmetric: this.state.embroiderySymmetric,
      points: this.state.pendingEmbroideryPoints.map((pt) => ({
        round: pt.round,
        indexInRound: pt.indexInRound
      }))
    };
    this.state.surfaceCraft = {
      ...this.state.surfaceCraft,
      embroidery: [...this.state.surfaceCraft.embroidery, stroke]
    };
    this.state.pendingEmbroideryPoints = [];
    this.scene3d.setPendingEmbroideryPoints([]);
    this.scene3d.setSurfaceCraft(this.state.surfaceCraft);
    this.renderCraftBar();
    if (!silent) this.showToast(this.t("toastStrokeCommitted"));
  }

  private cancelPendingEmbroideryStroke(): void {
    if (this.state.pendingEmbroideryPoints.length === 0) return;
    this.state.pendingEmbroideryPoints = [];
    this.scene3d.setPendingEmbroideryPoints([]);
    this.renderCraftBar();
  }

  private handleBlushDab(hole: StitchHoleRef): void {
    const dab: BlushDab = {
      id: `blush-${this.craftStrokeSeq++}`,
      anchor: { round: hole.round, indexInRound: hole.indexInRound },
      color: this.state.blushColor,
      radius: this.state.blushRadius,
      opacity: this.state.blushOpacity,
      symmetric: this.state.blushSymmetric
    };
    this.state.surfaceCraft = {
      ...this.state.surfaceCraft,
      blushDabs: [...this.state.surfaceCraft.blushDabs, dab]
    };
    this.scene3d.setSurfaceCraft(this.state.surfaceCraft);
    this.renderCraftBar();
  }

  private undoEmbroidery(): void {
    if (this.state.pendingEmbroideryPoints.length > 0) {
      this.state.pendingEmbroideryPoints = this.state.pendingEmbroideryPoints.slice(0, -1);
      this.scene3d.setPendingEmbroideryPoints(this.state.pendingEmbroideryPoints);
      this.renderCraftBar();
      return;
    }
    if (this.state.surfaceCraft.embroidery.length === 0) return;
    this.state.surfaceCraft = {
      ...this.state.surfaceCraft,
      embroidery: this.state.surfaceCraft.embroidery.slice(0, -1)
    };
    this.scene3d.setSurfaceCraft(this.state.surfaceCraft);
    this.renderCraftBar();
  }

  private undoBlush(): void {
    if (this.state.surfaceCraft.blushDabs.length === 0) return;
    this.state.surfaceCraft = {
      ...this.state.surfaceCraft,
      blushDabs: this.state.surfaceCraft.blushDabs.slice(0, -1)
    };
    this.scene3d.setSurfaceCraft(this.state.surfaceCraft);
    this.renderCraftBar();
  }

  private resetCraftToDefault(scope: "embroidery" | "blush"): void {
    this.state.pendingEmbroideryPoints = [];
    this.scene3d.setPendingEmbroideryPoints([]);
    if (
      (this.state.presetId === "snowman-body" || this.state.presetId === "twin-ear-bunny") &&
      this.state.graph &&
      this.latestBodyPositions
    ) {
      const defaults =
        this.state.presetId === "twin-ear-bunny"
          ? createDefaultBunnyCraft(this.state.graph, this.latestBodyPositions)
          : createDefaultSnowmanCraft(this.state.graph, this.latestBodyPositions);
      this.state.surfaceCraft =
        scope === "embroidery"
          ? { ...this.state.surfaceCraft, embroidery: defaults.embroidery }
          : { ...this.state.surfaceCraft, blushDabs: defaults.blushDabs };
      this.scene3d.setSurfaceCraft(this.state.surfaceCraft);
      this.renderCraftBar();
      this.showToast(this.t("toastCraftReset"));
      return;
    }
    this.state.surfaceCraft =
      scope === "embroidery"
        ? { ...this.state.surfaceCraft, embroidery: [] }
        : { ...this.state.surfaceCraft, blushDabs: [] };
    this.scene3d.setSurfaceCraft(this.state.surfaceCraft);
    this.renderCraftBar();
  }

  private syncLinkOverlay(): void {
    this.scene3d.setLinkEditorState({
      links: this.state.pendingJoinLinks,
      pendingFromNode: this.state.linkPendingFromNode,
      linkKind: this.state.linkKind,
      visualSpread: this.state.linkVisualSpread
    });
  }

  private updateLinkSnapBadge(): void {
    const g = this.state.graph;
    if (!g) {
      this.refs.linkSnapBadge.textContent = this.t("linkSnapIdle");
      this.refs.linkSnapBadge.classList.add("is-idle");
      return;
    }
    if (this.state.linkHoverWireId && this.state.linkPendingFromNode < 0) {
      this.refs.linkSnapBadge.textContent = this.t("linkDeleteHint");
      this.refs.linkSnapBadge.classList.remove("is-idle");
      return;
    }
    const fromId = this.state.linkPendingFromNode;
    const snapId = this.state.linkHoverNode;
    if (fromId >= 0) {
      const fromLbl = formatStitchNodeShortLabel(g, fromId, this.state.lang);
      if (snapId !== null && snapId >= 0 && snapId !== fromId) {
        const toLbl = formatStitchNodeShortLabel(g, snapId, this.state.lang);
        this.refs.linkSnapBadge.textContent = `${fromLbl} ↔ ${toLbl}`;
      } else {
        this.refs.linkSnapBadge.textContent = `${this.t("linkFromPrefix")}：${fromLbl}`;
      }
      this.refs.linkSnapBadge.classList.remove("is-idle");
      return;
    }
    if (snapId !== null && snapId >= 0) {
      const lbl = formatStitchNodeShortLabel(g, snapId, this.state.lang);
      this.refs.linkSnapBadge.textContent = `${this.t("linkSnapPrefix")}：${lbl}`;
      this.refs.linkSnapBadge.classList.remove("is-idle");
    } else {
      this.refs.linkSnapBadge.textContent = this.t("linkSnapIdle");
      this.refs.linkSnapBadge.classList.add("is-idle");
    }
  }

  private renderLinkChipStrip(): void {
    const strip = this.refs.linkChipStrip;
    strip.innerHTML = "";
    const g = this.state.graph;
    if (!g) return;

    const quadCount = buildLinkDerivedQuads(g, this.state.pendingJoinLinks).length;
    const quadBadge = document.createElement("span");
    quadBadge.className = "link-quad-badge";
    quadBadge.textContent = `${this.t("linkQuadsLabel")}: ${quadCount}`;
    strip.appendChild(quadBadge);

    for (const ln of this.state.pendingJoinLinks) {
      const chip = document.createElement("span");
      chip.className = `link-pair-chip ${ln.kind === "seam" ? "is-seam" : "is-bridge"}`;
      const aLbl = formatStitchNodeShortLabel(g, ln.nodeA, this.state.lang);
      const bLbl = formatStitchNodeShortLabel(g, ln.nodeB, this.state.lang);
      const tag = ln.kind === "seam" ? this.t("linkKindSeam") : this.t("linkKindBridge");
      const txt = document.createElement("span");
      txt.textContent = `${aLbl} ↔ ${bLbl} · ${tag}`;
      const del = document.createElement("button");
      del.type = "button";
      del.className = "link-del-btn";
      del.textContent = "×";
      del.title = this.t("linkDeleteHint");
      del.addEventListener("click", () => this.removePendingLinkById(ln.id));
      chip.append(txt, del);
      strip.appendChild(chip);
    }
  }

  private handleLinkCommitPair(nodeA: number, nodeB: number): void {
    if (nodeA === nodeB) {
      this.state.linkPendingFromNode = -1;
      this.syncLinkOverlay();
      this.renderCraftBar();
      return;
    }
    const lo = Math.min(nodeA, nodeB);
    const hi = Math.max(nodeA, nodeB);
    // Replace existing pair if user re-links the same 2 vertices (e.g. changing seam <-> quad-bridge)
    const filtered = this.state.pendingJoinLinks.filter(
      (l) => !(Math.min(l.nodeA, l.nodeB) === lo && Math.max(l.nodeA, l.nodeB) === hi)
    );
    const nextLink = createUserStitchLink(nodeA, nodeB, this.state.linkKind, this.craftStrokeSeq++);
    this.state.pendingJoinLinks = [...filtered, nextLink];
    this.state.linkPendingFromNode = -1;
    this.syncLinkOverlay();
    this.renderCraftBar();
  }

  private removePendingLinkById(linkId: string): void {
    this.state.pendingJoinLinks = this.state.pendingJoinLinks.filter((l) => l.id !== linkId);
    if (this.state.linkHoverWireId === linkId) {
      this.state.linkHoverWireId = null;
    }
    this.syncLinkOverlay();
    this.renderCraftBar();
  }

  private applyPendingJoinLinksAndGenerate(): void {
    if (!this.state.graph) return;
    const nextGraph = applyJoinLinksToGraph(this.state.graph, this.state.pendingJoinLinks);
    this.state.graph = nextGraph;
    if (this.state.activePartId === "body") {
      this.state.editorGraph = nextGraph;
    }
    this.state.linkPendingFromNode = -1;
    this.state.linkHoverNode = null;
    this.state.linkHoverWireId = null;

    // Exit Link Edit mode cleanly and restore user's preferred 3D view (e.g. 3D Yarn!)
    const restoreStyle = this.state.preLinkRenderStyle ?? "yarn";
    this.state.preLinkRenderStyle = null;
    this.state.interactMode = "orbit";
    this.state.renderStyle = restoreStyle;
    this.refs.orbitModeBtn.classList.add("is-active");
    this.refs.embroideryModeBtn.classList.remove("is-active");
    this.refs.blushModeBtn.classList.remove("is-active");
    this.refs.tugModeBtn.classList.remove("is-active");
    this.refs.linkModeBtn.classList.remove("is-active");
    document.querySelectorAll<HTMLButtonElement>("[data-render]").forEach((b) => {
      b.classList.toggle("is-active", b.dataset.render === restoreStyle);
    });

    this.scene3d.setInteractMode("orbit");
    this.scene3d.setTopology(nextGraph);
    this.scene3d.setRenderStyle(restoreStyle);
    this.settledFrames = 0;
    this.postPhysics({
      type: "load",
      graph: nextGraph,
      params: this.state.physics,
      activeRoundLimit: this.state.activeRoundLimit,
      hoodGraph: this.getActiveHoodOverlayGraph(),
      hoodTransform: this.getActiveHoodTransform()
    });
    this.refs.stageHint.textContent = this.getStageHintForMode("orbit");
    this.renderGizmoBar();
    this.renderCraftBar();
    this.showToast(this.t("toastLinksApplied"));
  }

  private getStageHintForMode(mode: InteractMode): string {
    switch (mode) {
      case "embroidery":
        return this.t("hintEmbroidery");
      case "blush":
        return this.t("hintBlush");
      case "tug":
        return this.t("hintTug");
      case "link":
        return this.t("hintLink");
      default:
        return this.state.soloPartId !== null ? this.t("hintSoloInspect") : this.t("hintOrbit");
    }
  }

  private setGizmoMode(mode: GizmoMode): void {
    this.state.gizmoMode = mode;
    this.scene3d.setGizmoMode(mode);
    this.renderGizmoBar();
  }

  private startPhysicsPump(): void {
    // Smart idle sleep: runs briskly at 32ms while settling or interacting, then sleeps automatically
    // once converged (0% idle CPU / battery friendly on mobile!), waking instantaneously on any edit or slider move!
    this.stepTimer = window.setInterval(() => {
      if (!this.state.graph || this.state.graph.nodes.length === 0) return;
      if (this.state.interactMode === "link") return;
      if (!this.isGrabbing && this.settledFrames > 28) return;
      this.postPhysics({ type: "step", substeps: 2 });
    }, 32);
  }

  private formatShapeVerdict(shape: ShapeDiagnosis): { text: string; cls: string } {
    switch (shape.verdict) {
      case "flat":
        return { text: this.t("verdictFlat"), cls: "is-good" };
      case "cupping":
        return {
          text: `${this.t("verdictCup")} (${shape.cupDepth.toFixed(1)}H)`,
          cls: ""
        };
      case "ruffling":
        return {
          text: `${this.t("verdictRuffle")} (±${shape.rimWaveAmp.toFixed(1)}H)`,
          cls: "is-alert"
        };
      case "closed3d":
        return { text: this.t("verdictClosed"), cls: "" };
      case "pouch":
        return { text: this.t("verdictPouch"), cls: "is-good" };
      case "swatch":
        return { text: this.t("verdictSwatch"), cls: "is-good" };
    }
  }

  private handlePhysicsFrame(
    positions: Float32Array,
    strain: Float32Array,
    gapRisk: Float32Array,
    telemetry: SolverTelemetry,
    hoodPositions?: Float32Array
  ): void {
    this.scene3d.updatePhysicsFrame(
      positions,
      strain,
      gapRisk,
      this.state.activeRoundLimit,
      hoodPositions
    );
    if (this.state.graph && positions.length === this.state.graph.nodes.length * 3) {
      this.latestBodyPositions = positions;
      if (
        !this.craftInitializedForPreset &&
        (this.state.presetId === "snowman-body" || this.state.presetId === "twin-ear-bunny")
      ) {
        this.craftInitializedForPreset = true;
        this.state.surfaceCraft =
          this.state.presetId === "twin-ear-bunny"
            ? createDefaultBunnyCraft(this.state.graph, positions)
            : createDefaultSnowmanCraft(this.state.graph, positions);
        this.scene3d.setSurfaceCraft(this.state.surfaceCraft);
        this.renderCraftBar();
      }
    }
    if (telemetry.converged && !this.isGrabbing) {
      this.settledFrames++;
    } else {
      this.settledFrames = 0;
    }
    const v = this.formatShapeVerdict(telemetry.shape);
    this.refs.statShapeVal.textContent = v.text;
    this.refs.statShapeVal.className = v.cls;
    this.refs.statCapsulesVal.textContent = String(telemetry.capsuleContacts);
    this.refs.statStrainVal.textContent = `${Math.round(telemetry.peakStrain * 100)}%`;
    this.refs.statMsVal.textContent = `${telemetry.iterationMs.toFixed(1)}ms`;
  }

  private loadPreset(id: string, preserveStyle = false): void {
    const preset = PATTERN_PRESETS.find((p) => p.id === id) ?? PATTERN_PRESETS[0];
    this.state.presetId = preset.id;
    this.state.baseColor = preset.baseColor;
    if (!preserveStyle) {
      this.state.yarnStyle = preset.yarnStyle;
    }
    this.state.physics = { ...preset.physics, yarnStyle: this.state.yarnStyle };
    this.state.notation = "cn";
    this.state.leftPanelTab = "text";
    this.state.patternEditMode = false;
    this.state.selectedRound = -1;
    this.state.selectedStitch = null;
    this.state.growthStitchCount = undefined;
    this.state.activePartId = "body";
    this.state.bodyPatternText = preset.patternCn;
    this.state.partPatterns = {};
    this.state.visiblePartIds = new Set<string>();
    this.state.showFinishing = Boolean(preset.hasSnowmanFinishing);
    this.state.bodyVisible = true;
    this.state.soloPartId = null;
    this.state.preSoloSnapshot = null;
    this.closePartContextMenu();
    this.state.compiledParts = [];
    this.state.partTransforms = {};
    this.state.lastSideByBase = {};
    this.state.activePosePartId = preset.parts?.[0]?.id ?? "hood";
    this.state.selected3DPartId = null;
    this.state.surfaceCraft = { embroidery: [], blushDabs: [] };
    this.state.pendingEmbroideryPoints = [];
    this.state.hoverStitchHole = null;
    this.latestBodyPositions = null;
    this.craftInitializedForPreset = preset.id !== "snowman-body";
    this.scene3d.setSoloInspectMode(false);
    this.scene3d.setBodyVisible(true);
    this.scene3d.setSelectedPart(null);
    this.scene3d.setSelectedStitch(null);
    this.scene3d.setPendingEmbroideryPoints([]);
    this.scene3d.setSurfaceCraft(this.state.surfaceCraft);
    if (preset.parts && preset.parts.length > 0) {
      for (const part of preset.parts) {
        this.state.partPatterns[part.id] = part.patternCn;
        if (part.defaultVisible) this.state.visiblePartIds.add(part.id);
      }
      this.recompileAllAccessories(false);
    } else {
      this.scene3d.setAccessoryAssembly([], new Set(), false, {});
    }

    this.refs.presetSelect.value = preset.id;
    this.refs.patternInput.value = preset.patternCn;
    this.syncSlidersFromState();
    this.syncYarnStyleButtons();
    this.syncDiscPillButtons();
    this.buildPalette();
    this.renderPartsBar();
    this.renderPartPoseControls();
    this.renderGizmoBar();
    this.renderCraftBar();
    this.renderSoloBanner();
    document.querySelectorAll<HTMLButtonElement>(".notation-pills button").forEach((b) => {
      b.classList.toggle("is-active", b.dataset.notation === "cn");
    });

    this.scene3d.setYarnStyle(this.state.yarnStyle);
    const isDisc = preset.id.startsWith("disc-");
    this.rebuildFromEditor(true, isDisc);
    this.updatePresetBlurb();
  }

  private getCurrentPreset() {
    return PATTERN_PRESETS.find((p) => p.id === this.state.presetId) ?? PATTERN_PRESETS[0];
  }

  private getActiveHoodOverlayGraph(): TopologyGraph | null {
    const hoodCompiled = this.state.compiledParts.find(
      (cp) => cp.part.mount === "snowman-hood" && this.state.visiblePartIds.has(cp.part.id)
    );
    return hoodCompiled ? hoodCompiled.graph : null;
  }

  private getActiveHoodTransform(): PartTransform | undefined {
    const hoodCompiled = this.state.compiledParts.find(
      (cp) => cp.part.mount === "snowman-hood"
    );
    return hoodCompiled ? this.state.partTransforms[hoodCompiled.part.id] : undefined;
  }

  private defaultPartTransform(): PartTransform {
    return {
      offsetX: 0,
      offsetY: 0,
      offsetZ: 0,
      pitchDeg: 0,
      yawDeg: 0,
      rollDeg: 0,
      scale: 1,
      openDeg: 0
    };
  }

  private getPartTransform(id: string): PartTransform {
    const { baseId, side } = parsePartId(id);
    if (side !== 0) {
      return resolveSideTransform(this.state.partTransforms, baseId, side);
    }
    return this.state.partTransforms[id] ?? this.defaultPartTransform();
  }

  private syncHoodOverlayPhysics(): void {
    if (!this.state.graph) return;
    this.postPhysics({
      type: "hoodOverlay",
      hoodGraph: this.getActiveHoodOverlayGraph(),
      hoodTransform: this.getActiveHoodTransform()
    });
  }

  private renderPartPoseControls(): void {
    const preset = this.getCurrentPreset();
    const parts = preset.parts ?? [];
    if (parts.length === 0 || this.state.soloPartId !== null) {
      this.refs.partPoseSection.style.display = "none";
      return;
    }
    this.refs.partPoseSection.style.display = "flex";

    const validIds = [...parts.map((p) => p.id), ...(preset.hasSnowmanFinishing ? ["finishing"] : [])];
    const parsedPose = parsePartId(this.state.activePosePartId);
    if (!validIds.includes(parsedPose.baseId)) {
      this.state.activePosePartId = this.resolveSelectablePartId(validIds[0]);
    } else if (isBilateralAccessory(parsedPose.baseId) && parsedPose.side === 0) {
      this.state.activePosePartId = this.resolveSelectablePartId(parsedPose.baseId);
    }
    const activeParsed = parsePartId(this.state.activePosePartId);

    this.refs.posePartPills.innerHTML = "";
    const addPill = (id: string, label: string, hex: string) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "pose-pill" + (activeParsed.baseId === id ? " is-active" : "");
      btn.innerHTML = `<span class="color-dot" style="background:${hex}"></span><span>${label}</span>`;
      btn.addEventListener("click", () => {
        const resolved = this.resolveSelectablePartId(id);
        this.state.activePosePartId = resolved;
        this.renderPartPoseControls();
        this.handleSelect3DPart(resolved, false);
      });
      this.refs.posePartPills.appendChild(btn);
    };

    for (const part of parts) {
      addPill(part.id, this.state.lang === "zh" ? part.shortZh : part.shortEn, part.baseColor);
    }
    if (preset.hasSnowmanFinishing) {
      addPill("finishing", this.t("partFinishing"), "#5c4033");
    }

    const bilateral = isBilateralAccessory(activeParsed.baseId);
    this.refs.poseSymmetryRow.style.display = bilateral ? "flex" : "none";
    if (bilateral) {
      this.refs.poseSideLBtn.classList.toggle("is-active", activeParsed.side === -1);
      this.refs.poseSideRBtn.classList.toggle("is-active", activeParsed.side !== -1);
      this.refs.poseSymmetryBtn.classList.toggle("is-active", this.state.symmetryEnabled);
    }

    this.syncPoseSlidersFromState();
  }

  private syncPoseSlidersFromState(): void {
    const preset = this.getCurrentPreset();
    const id = this.state.activePosePartId;
    const { baseId } = parsePartId(id);
    const tf = this.getPartTransform(id);
    const activePart = preset.parts?.find((p) => p.id === baseId);
    const isHood = activePart?.mount === "snowman-hood";

    this.refs.poseYSlider.value = String(tf.offsetY);
    this.refs.poseZSlider.value = String(tf.offsetZ);
    this.refs.poseXSlider.value = String(tf.offsetX);
    this.refs.posePitchSlider.value = String(tf.pitchDeg);
    this.refs.poseYawSlider.value = String(tf.yawDeg ?? 0);
    this.refs.poseRollSlider.value = String(tf.rollDeg ?? 0);
    this.refs.poseScaleSlider.value = String(tf.scale);
    this.refs.poseOpenSlider.value = String(tf.openDeg ?? 0);
    this.refs.poseOpenRow.style.display = isHood ? "flex" : "none";

    const fmtSigned = (v: number) => (v > 0 ? `+${v.toFixed(2)}` : v.toFixed(2));
    const fmtDeg = (v: number) => (v > 0 ? `+${Math.round(v)}°` : `${Math.round(v)}°`);
    this.refs.poseYVal.textContent = fmtSigned(tf.offsetY);
    this.refs.poseZVal.textContent = fmtSigned(tf.offsetZ);
    this.refs.poseXVal.textContent = fmtSigned(tf.offsetX);
    this.refs.posePitchVal.textContent = fmtDeg(tf.pitchDeg);
    this.refs.poseYawVal.textContent = fmtDeg(tf.yawDeg ?? 0);
    this.refs.poseRollVal.textContent = fmtDeg(tf.rollDeg ?? 0);
    this.refs.poseScaleVal.textContent = `${tf.scale.toFixed(2)}×`;
    this.refs.poseOpenVal.textContent = fmtDeg(tf.openDeg ?? 0);
  }

  private recompileAllAccessories(syncPhysics = true): void {
    const preset = this.getCurrentPreset();
    if (!preset.parts || preset.parts.length === 0) {
      this.state.compiledParts = [];
      this.scene3d.setAccessoryAssembly([], new Set(), false, this.state.partTransforms);
      if (syncPhysics) this.syncHoodOverlayPhysics();
      return;
    }
    this.state.compiledParts = preset.parts.map((part) =>
      compileAccessoryPart(
        { ...part, patternCn: this.state.partPatterns[part.id] ?? part.patternCn },
        this.state.yarnStyle
      )
    );
    this.scene3d.setAccessoryAssembly(
      this.state.compiledParts,
      this.state.visiblePartIds,
      this.state.showFinishing,
      this.state.partTransforms
    );
    if (syncPhysics) this.syncHoodOverlayPhysics();
  }

  private selectActivePart(partId: string, sync3D = true, preserveStitch = false): void {
    const preset = this.getCurrentPreset();
    this.state.activePartId = partId;
    this.state.notation = "cn";
    this.state.selectedRound = -1;
    if (!preserveStitch) {
      this.state.selectedStitch = null;
      this.scene3d.setSelectedStitch(null);
    }
    document.querySelectorAll<HTMLButtonElement>(".notation-pills button").forEach((b) => {
      b.classList.toggle("is-active", b.dataset.notation === "cn");
    });

    if (partId === "body") {
      this.refs.patternInput.value = this.state.bodyPatternText;
      this.state.editorParsed = this.state.parsed;
      this.state.editorGraph = this.state.graph;
      if (sync3D) this.handleSelect3DPart(null, false);
    } else {
      const part = preset.parts?.find((p) => p.id === partId);
      if (part) {
        const resolved3D = this.resolveSelectablePartId(part.id);
        this.state.activePosePartId = resolved3D;
        const text = this.state.partPatterns[part.id] ?? part.patternCn;
        this.refs.patternInput.value = text;
        const parsed = validateParsedPattern(parsePattern(text, "cn", part.baseColor));
        this.state.editorParsed = parsed;
        this.state.editorGraph = buildTopology(parsed);
        if (sync3D) this.handleSelect3DPart(resolved3D, false);
      }
    }
    this.renderPartsBar();
    this.renderPartPoseControls();
    this.syncLeftPanelMode();
    this.renderStitchLocatorCard();
    this.renderPatternHighlightView(false);
    this.syncSelectionViews();
  }

  private renderPartsBar(): void {
    const preset = this.getCurrentPreset();
    const parts = preset.parts ?? [];
    if (parts.length === 0) {
      this.refs.partsPanel.style.display = "none";
      return;
    }
    this.refs.partsPanel.style.display = "flex";
    this.refs.partsChipList.innerHTML = "";

    const makeChip = (
      id: string,
      label: string,
      swatchHex: string,
      isSelected: boolean,
      isVisible: boolean,
      canSelect: boolean,
      onToggle?: () => void
    ) => {
      const chip = document.createElement("div");
      chip.className =
        "part-chip" +
        (isSelected ? " is-selected" : "") +
        (!isVisible ? " is-hidden" : "");

      const dot = document.createElement("button");
      dot.type = "button";
      dot.className = "part-dot" + (isVisible ? " is-on" : "");
      dot.style.background = isVisible ? swatchHex : "transparent";
      dot.style.borderColor = swatchHex === "#f8f6f1" ? "#b8ad9f" : swatchHex;
      dot.title = isVisible ? "隐藏/脱下该部件" : "显示/穿上该部件";
      if (onToggle) {
        dot.addEventListener("click", (ev) => {
          ev.stopPropagation();
          onToggle();
        });
      } else {
        dot.disabled = true;
      }

      const textBtn = document.createElement("button");
      textBtn.type = "button";
      textBtn.className = "part-label";
      textBtn.textContent = label;
      textBtn.addEventListener("click", () => {
        if (canSelect) this.selectActivePart(id);
        else if (onToggle) onToggle();
      });

      chip.appendChild(dot);
      chip.appendChild(textBtn);
      return chip;
    };

    // 1. Primary Body chip
    this.refs.partsChipList.appendChild(
      makeChip(
        "body",
        this.t("partBody"),
        this.state.baseColor,
        this.state.activePartId === "body",
        this.state.bodyVisible,
        true,
        () => {
          const nextVis = !this.state.bodyVisible;
          if (!nextVis && this.state.visiblePartIds.size === 0 && !this.state.showFinishing) return;
          this.state.bodyVisible = nextVis;
          this.scene3d.setBodyVisible(nextVis);
          if (!nextVis && this.state.selectedStitch?.partId === "body") {
            this.clearStitchSelection();
          }
          this.renderPartsBar();
        }
      )
    );

    // 2. Crocheted Accessory Parts
    for (const part of parts) {
      const label = this.state.lang === "zh" ? part.shortZh : part.shortEn;
      const isVis = this.state.visiblePartIds.has(part.id);
      this.refs.partsChipList.appendChild(
        makeChip(
          part.id,
          label,
          part.baseColor,
          this.state.activePartId === part.id,
          isVis,
          true,
          () => {
            if (this.state.visiblePartIds.has(part.id)) this.state.visiblePartIds.delete(part.id);
            else this.state.visiblePartIds.add(part.id);
            if (
              !this.state.visiblePartIds.has(part.id) &&
              this.state.selected3DPartId &&
              parsePartId(this.state.selected3DPartId).baseId === part.id
            ) {
              this.handleSelect3DPart(null, false);
            }
            if (
              !this.state.visiblePartIds.has(part.id) &&
              this.state.selectedStitch &&
              this.state.selectedStitch.partId === part.id
            ) {
              this.clearStitchSelection();
            }
            this.scene3d.setAccessoryAssembly(
              this.state.compiledParts,
              this.state.visiblePartIds,
              this.state.showFinishing,
              this.state.partTransforms
            );
            if (part.mount === "snowman-hood") {
              this.syncHoodOverlayPhysics();
            }
            this.renderPartsBar();
          }
        )
      );
    }

    // 3. Finishing Details chip (Scarf + Wood Buttons + Face Embroidery)
    if (preset.hasSnowmanFinishing) {
      this.refs.partsChipList.appendChild(
        makeChip(
          "finishing",
          this.t("partFinishing"),
          "#5c4033",
          false,
          this.state.showFinishing,
          false,
          () => {
            this.state.showFinishing = !this.state.showFinishing;
            if (!this.state.showFinishing && this.state.selected3DPartId === "finishing") {
              this.handleSelect3DPart(null, false);
            }
            this.scene3d.setAccessoryAssembly(
              this.state.compiledParts,
              this.state.visiblePartIds,
              this.state.showFinishing,
              this.state.partTransforms
            );
            this.renderPartsBar();
          }
        )
      );
    }

    // Active part craft note
    if (this.state.activePartId === "body") {
      this.refs.partsNote.textContent = this.t("partHint");
    } else {
      const part = parts.find((p) => p.id === this.state.activePartId);
      this.refs.partsNote.textContent = part
        ? this.state.lang === "zh"
          ? `${part.nameZh}：${part.noteZh ?? ""}`
          : `${part.nameEn}: ${part.noteEn ?? ""}`
        : this.t("partHint");
    }
  }

  private syncDiscPillButtons(): void {
    document.querySelectorAll<HTMLButtonElement>("[data-disc-preset]").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.discPreset === this.state.presetId);
    });
  }

  private updatePresetBlurb(): void {
    const preset = PATTERN_PRESETS.find((p) => p.id === this.state.presetId);
    if (!preset) return;
    this.refs.presetBlurb.textContent =
      this.state.lang === "zh" ? preset.descriptionZh : preset.descriptionEn;
  }

  private rebuildFromEditor(fitCam = false, topDownBias = false): void {
    const raw = this.refs.patternInput.value;
    const preset = this.getCurrentPreset();

    // If user is currently viewing/editing an accessory part, update THAT part live on the 3D snowman!
    if (this.state.activePartId !== "body") {
      const part = preset.parts?.find((p) => p.id === this.state.activePartId);
      if (part) {
        this.state.partPatterns[part.id] = raw;
        const parsed = validateParsedPattern(parsePattern(raw, this.state.notation, part.baseColor));
        const graph = buildTopology(parsed);
        this.state.editorParsed = parsed;
        this.state.editorGraph = graph;
        if (this.state.selectedStitch && this.state.selectedStitch.partId === part.id) {
          this.state.selectedStitch = null;
          this.scene3d.setSelectedStitch(null);
        }
        this.recompileAllAccessories();
        this.syncLeftPanelMode();
        this.renderStitchLocatorCard();
        this.renderPatternHighlightView(false);
        this.renderEditorDiagnosticsAndRounds();
        this.renderLeftFlatChart();
        return;
      }
    }

    this.state.bodyPatternText = raw;
    const parsed = validateParsedPattern(parsePattern(raw, this.state.notation, this.state.baseColor));
    const graph = buildTopology(parsed);
    this.state.parsed = parsed;
    this.state.graph = graph;
    this.state.editorParsed = parsed;
    this.state.editorGraph = graph;
    this.state.linkPhaseShiftB = 0;
    this.state.linkPendingFromNode = -1;
    this.state.linkHoverNode = null;
    this.state.linkHoverWireId = null;
    this.state.pendingJoinLinks = extractDefaultJoinLinks(graph, 0);
    this.state.linkVisualSpread = Boolean(graph.hasBranchJoin);
    this.syncLinkOverlay();

    const maxR = Math.max(1, graph.roundRanges.length);
    this.state.activeRoundLimit = maxR;
    this.state.growthStitchCount = undefined;
    if (this.state.selectedRound >= maxR) this.state.selectedRound = -1;
    this.state.selectedStitch = null;

    this.refs.growthSlider.max = String(maxR);
    this.refs.growthSlider.value = String(maxR);

    this.settledFrames = 0;
    this.state.pendingEmbroideryPoints = [];
    this.state.hoverStitchHole = null;
    if (this.craftInitializedForPreset) {
      this.state.surfaceCraft = {
        embroidery: this.state.surfaceCraft.embroidery
          .map((s) => ({
            ...s,
            points: s.points.filter((pt) => getStitchNodeId(graph, pt) >= 0)
          }))
          .filter((s) => s.points.length >= 2),
        blushDabs: this.state.surfaceCraft.blushDabs.filter(
          (d) => getStitchNodeId(graph, d.anchor) >= 0
        )
      };
    }
    this.scene3d.setTopology(graph);
    this.scene3d.setSelectedStitch(null);
    this.scene3d.setPendingEmbroideryPoints([]);
    this.scene3d.setSurfaceCraft(this.state.surfaceCraft);
    this.scene3d.setSelection(
      this.state.selectedRound,
      maxR,
      this.state.physics.yarnPlumpness,
      undefined,
      this.state.physics.drawstring,
      this.state.physics.stuffing,
      this.state.activePartId
    );
    this.postPhysics({
      type: "load",
      graph,
      params: this.state.physics,
      activeRoundLimit: maxR,
      hoodGraph: this.getActiveHoodOverlayGraph(),
      hoodTransform: this.getActiveHoodTransform()
    });

    if (fitCam) {
      setTimeout(() => this.scene3d.fitCamera(topDownBias), 80);
    }

    this.syncLeftPanelMode();
    this.renderStitchLocatorCard();
    this.renderPatternHighlightView(false);
    this.renderEditorDiagnosticsAndRounds();
    this.renderLeftFlatChart();
    this.updateScrubberLabel();
    this.renderCraftBar();
  }

  private renderEditorDiagnosticsAndRounds(): void {
    const parsed = this.state.editorParsed ?? this.state.parsed;
    if (!parsed) return;

    this.refs.modeBadge.textContent =
      parsed.mode === "flat" ? this.t("modeFlat") : this.t("modeRound");

    const errors = parsed.diagnostics.filter((d) => d.severity === "error");
    const warns = parsed.diagnostics.filter((d) => d.severity === "warning");

    this.refs.lintSummary.classList.toggle("has-error", errors.length > 0);
    this.refs.lintSummary.classList.toggle("has-warn", errors.length === 0 && warns.length > 0);

    if (errors.length > 0) {
      this.refs.lintMessage.textContent = `${errors.length} ${this.t("lintErrPrefix")}`;
    } else if (warns.length > 0) {
      this.refs.lintMessage.textContent = `${warns.length} ${this.t("lintWarnPrefix")}`;
    } else {
      this.refs.lintMessage.textContent = this.t("lintOk");
    }

    this.refs.stitchTotalText.textContent = `${parsed.totalStitches} ${this.t("stitchesUnit")}`;

    this.refs.diagList.innerHTML = parsed.diagnostics
      .slice(0, 4)
      .map(
        (d) =>
          `<div class="diag-item is-${d.severity}">${
            this.state.lang === "zh" ? d.messageZh : d.messageEn
          }</div>`
      )
      .join("");

    const doneSet = new Set(this.state.doneRounds[this.state.presetId] ?? []);
    const errorRounds = new Set(errors.map((e) => e.roundIndex));

    this.refs.roundList.innerHTML = "";
    parsed.rounds.forEach((rd, idx) => {
      const isDone = doneSet.has(idx);
      const isErr = errorRounds.has(idx);
      const isSel = this.state.selectedRound === idx;

      const row = document.createElement("div");
      row.className =
        "round-row" +
        (isSel ? " is-selected" : "") +
        (isErr ? " is-error" : "") +
        (isDone ? " is-done" : "");
      row.style.cursor = "pointer";

      const compact = formatOpsCompact(rd.ops, this.state.notation);
      const loopSuffix = rd.defaultLoopMod !== "both" ? ` [${rd.defaultLoopMod.toUpperCase()}]` : "";

      row.innerHTML = `
        <span class="round-num">${rd.label}</span>
        <span class="round-expr">${compact}${loopSuffix}</span>
        <span class="round-count"><span class="color-dot" style="background:${rd.color}"></span>${rd.outCount}</span>
        <button class="follow-check ${isDone ? "is-checked" : ""}" type="button" aria-label="${this.t("progressDone")}">${ICONS.check}</button>
      `;

      row.addEventListener("click", (ev) => {
        const target = ev.target as HTMLElement;
        if (target.closest(".follow-check")) {
          if (doneSet.has(idx)) doneSet.delete(idx);
          else doneSet.add(idx);
          this.state.doneRounds[this.state.presetId] = Array.from(doneSet);
          saveProgress(this.state.doneRounds);
          this.renderEditorDiagnosticsAndRounds();
          return;
        }
        this.state.selectedRound = this.state.selectedRound === idx ? -1 : idx;
        this.state.selectedStitch = null;
        this.scene3d.setSelectedStitch(null);
        this.renderStitchLocatorCard();
        this.renderPatternHighlightView(false);
        this.syncSelectionViews();
      });

      this.refs.roundList.appendChild(row);
    });
  }

  private renderLeftFlatChart(): void {
    const graph = this.state.editorGraph ?? this.state.graph;
    if (!graph || graph.mode !== "flat") {
      this.refs.leftFlatChartCanvas.innerHTML = "";
      return;
    }
    const isAccessory = this.state.activePartId !== "body";
    const preset = this.getCurrentPreset();
    const activePart = isAccessory ? preset.parts?.find((p) => p.id === this.state.activePartId) : null;
    const baseTitle = this.t("chartTitleFlat");
    this.refs.leftFlatChartTitle.textContent = activePart
      ? `${this.state.lang === "zh" ? activePart.nameZh : activePart.nameEn} · ${baseTitle}`
      : baseTitle;
    const limit = isAccessory ? graph.roundRanges.length : this.state.activeRoundLimit;
    this.refs.leftFlatChartMeta.textContent = `${limit} ${this.t("rowsUnit")} · ${graph.nodes.length} ${this.t("stitchesUnit")}`;

    const svgStr = generateJisChartSvg(graph, {
      activeRoundLimit: limit,
      selectedRound: this.state.selectedRound,
      lang: this.state.lang,
      showLegend: true,
      mode: "full"
    });
    this.refs.leftFlatChartCanvas.innerHTML = svgStr;

    this.refs.leftFlatChartCanvas.querySelectorAll<SVGGElement>("g[data-round]").forEach((g) => {
      g.addEventListener("click", () => {
        const r = parseInt(g.dataset.round ?? "-1", 10);
        if (r >= 0) {
          this.state.selectedRound = this.state.selectedRound === r ? -1 : r;
          this.state.selectedStitch = null;
          this.scene3d.setSelectedStitch(null);
          this.renderStitchLocatorCard();
          this.renderPatternHighlightView(false);
          this.syncSelectionViews();
        }
      });
    });
  }

  private syncSelectionViews(): void {
    this.scene3d.setSelection(
      this.state.selectedRound,
      this.state.activeRoundLimit,
      this.state.physics.yarnPlumpness,
      this.state.growthStitchCount,
      this.state.physics.drawstring,
      this.state.physics.stuffing,
      this.state.activePartId
    );
    this.renderEditorDiagnosticsAndRounds();
    this.renderLeftFlatChart();
  }

  private buildPalette(): void {
    this.refs.paletteGrid.innerHTML = "";
    YARN_DYE_LOTS.forEach((lot) => {
      const btn = document.createElement("button");
      btn.className =
        "swatch" + (lot.hex.toLowerCase() === this.state.baseColor.toLowerCase() ? " is-active" : "");
      btn.style.background = lot.hex;
      btn.title = this.state.lang === "zh" ? lot.nameZh : lot.nameEn;
      btn.setAttribute("aria-label", btn.title);
      btn.addEventListener("click", () => {
        this.state.baseColor = lot.hex;
        this.buildPalette();
        this.rebuildFromEditor(false);
      });
      this.refs.paletteGrid.appendChild(btn);
    });
  }

  private syncSlidersFromState(): void {
    const p = this.state.physics;
    this.refs.couplingSlider.value = String(p.strandCoupling);
    this.refs.tensionSlider.value = String(p.tension);
    this.refs.stuffingSlider.value = String(Math.round(p.stuffing * 100));
    this.refs.elasticitySlider.value = String(Math.round((p.yarnElasticity ?? 0.5) * 100));
    this.refs.drawstringSlider.value = String(Math.round(p.drawstring * 100));
    this.refs.plumpSlider.value = String(p.yarnPlumpness);
    this.refs.bloSlider.value = String(p.bloTorque);
    this.refs.stiffSlider.value = String(p.bendingStiffness);
    this.syncSliderReadouts();
  }

  private syncSliderReadouts(): void {
    const p = this.state.physics;
    this.refs.couplingVal.textContent = p.strandCoupling.toFixed(2);
    this.refs.tensionVal.textContent = p.tension.toFixed(2);
    this.refs.stuffingVal.textContent = `${Math.round(p.stuffing * 100)}%`;
    this.refs.elasticityVal.textContent = `${Math.round((p.yarnElasticity ?? 0.5) * 100)}%`;
    this.refs.drawstringVal.textContent = `${Math.round(p.drawstring * 100)}%`;
    this.refs.plumpVal.textContent = `${p.yarnPlumpness.toFixed(2)}×`;
    this.refs.bloVal.textContent = p.bloTorque.toFixed(2);
    this.refs.stiffVal.textContent = p.bendingStiffness.toFixed(2);
  }

  private syncYarnStyleButtons(): void {
    document.querySelectorAll<HTMLButtonElement>("[data-yarn-style]").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.yarnStyle === this.state.yarnStyle);
    });
  }

  private updateScrubberLabel(): void {
    const max = Math.max(1, this.state.graph?.roundRanges.length ?? 1);
    const cur = this.state.activeRoundLimit;
    const isFlat = this.state.graph?.mode === "flat";
    if (this.state.growthStitchCount !== undefined && this.state.graph) {
      this.refs.scrubberLabel.textContent =
        this.state.lang === "zh"
          ? `第 ${this.state.growthStitchCount} / ${this.state.graph.nodes.length} 针`
          : `St ${this.state.growthStitchCount} / ${this.state.graph.nodes.length}`;
      return;
    }
    if (this.state.lang === "zh") {
      this.refs.scrubberLabel.textContent = isFlat
        ? `显示至第 ${cur} / ${max} 行`
        : `显示至第 ${cur} / ${max} 圈`;
    } else {
      this.refs.scrubberLabel.textContent = isFlat ? `Row ${cur} / ${max}` : `Round ${cur} / ${max}`;
    }
  }

  private applyI18n(): void {
    document.querySelectorAll<HTMLElement>("[data-i18n]").forEach((el) => {
      const key = el.dataset.i18n;
      if (key) el.textContent = this.t(key);
    });

    Array.from(this.refs.presetSelect.options).forEach((opt, i) => {
      const p = PATTERN_PRESETS[i];
      if (!p) return;
      opt.textContent =
        this.state.lang === "zh" ? `${p.nameZh} · ${p.tagZh}` : `${p.nameEn} · ${p.tagEn}`;
    });

    this.refs.layoutToggleText.textContent = this.state.twoCol
      ? this.t("layout2Col")
      : this.t("layout3Col");
    this.refs.stageHint.textContent = this.getStageHintForMode(this.state.interactMode);

    this.updatePresetBlurb();
    this.updateScrubberLabel();
    this.buildPalette();
    this.renderPartsBar();
    this.renderPartPoseControls();
    this.renderGizmoBar();
    this.renderCraftBar();
    this.renderSoloBanner();
    this.syncLeftPanelMode();
    this.renderStitchLocatorCard();
    this.renderPatternHighlightView(false);
    this.syncSelectionViews();
  }

  private showToast(msg: string): void {
    this.refs.toast.textContent = msg;
    this.refs.toast.classList.add("is-open");
    window.clearTimeout((this.showToast as unknown as { _t?: number })._t);
    (this.showToast as unknown as { _t?: number })._t = window.setTimeout(() => {
      this.refs.toast.classList.remove("is-open");
    }, 2200);
  }

  private bindEvents(): void {
    this.refs.presetSelect.addEventListener("change", () => {
      this.stopGrowthPlayback();
      this.loadPreset(this.refs.presetSelect.value);
    });

    document.querySelectorAll<HTMLButtonElement>("[data-disc-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.stopGrowthPlayback();
        const id = btn.dataset.discPreset;
        if (id) this.loadPreset(id, id.startsWith("disc-") && this.state.presetId.startsWith("disc-"));
      });
    });

    let editTimer = 0;
    this.refs.patternInput.addEventListener("input", () => {
      window.clearTimeout(editTimer);
      editTimer = window.setTimeout(() => this.rebuildFromEditor(false), 220);
    });

    this.refs.leftTabTextBtn.addEventListener("click", () => {
      this.state.leftPanelTab = "text";
      this.syncLeftPanelMode();
    });
    this.refs.leftTabChartBtn.addEventListener("click", () => {
      const g = this.state.editorGraph ?? this.state.graph;
      if (g?.mode !== "flat") return;
      this.state.leftPanelTab = "chart";
      this.syncLeftPanelMode();
    });

    this.refs.togglePatternEditBtn.addEventListener("click", () => {
      this.setPatternEditMode(!this.state.patternEditMode, !this.state.patternEditMode);
    });

    this.refs.stitchLocatorClearBtn.addEventListener("click", () => {
      this.clearStitchSelection();
    });

    this.refs.patternHighlightView.addEventListener("click", (ev) => {
      const target = ev.target as HTMLElement | null;
      const seg = target?.closest<HTMLElement>(".pat-seg");
      const lineEl = target?.closest<HTMLElement>(".pat-line");
      const offsetRaw = seg?.dataset.start ?? lineEl?.dataset.lineStart;
      if (offsetRaw === undefined) return;
      const charOffset = parseInt(offsetRaw, 10);
      const graph = this.state.activePartId === "body" ? this.state.graph : this.state.editorGraph;
      if (!graph || !Number.isFinite(charOffset)) return;
      const hit = findNodesForSourceOffset(graph, charOffset);
      if (!hit || hit.nodeIds.length === 0) return;

      const partId = this.state.activePartId;
      this.state.selectedStitch = {
        partId,
        nodeId: hit.nodeIds[0],
        groupNodeIds: hit.nodeIds
      };
      this.state.selectedRound = hit.roundIndex;
      this.scene3d.setSelectedStitch(this.state.selectedStitch);
      this.syncSelectionViews();
      this.renderStitchLocatorCard();
      this.renderPatternHighlightView(false);
      this.scrollActiveRoundRowIntoView();
    });

    this.refs.patternHighlightView.addEventListener("dblclick", () => {
      this.setPatternEditMode(true, true);
    });

    document.querySelectorAll<HTMLButtonElement>(".token-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (!this.state.patternEditMode) {
          this.setPatternEditMode(true, true);
        }
        const ins = btn.dataset.insert ?? "";
        const ta = this.refs.patternInput;
        const start = ta.selectionStart;
        const end = ta.selectionEnd;
        ta.value = ta.value.slice(0, start) + ins + ta.value.slice(end);
        ta.focus();
        ta.selectionStart = ta.selectionEnd = start + ins.length;
        this.rebuildFromEditor(false);
      });
    });

    document.querySelectorAll<HTMLButtonElement>(".notation-pills button").forEach((btn) => {
      btn.addEventListener("click", () => {
        const next = btn.dataset.notation as NotationSystem;
        if (!next || next === this.state.notation) return;
        const activeParsed = this.state.editorParsed ?? this.state.parsed;
        const rounds = activeParsed?.rounds ?? [];
        const prefix = activeParsed?.mode === "flat" ? "@flat\n" : "";
        const activeColor =
          this.state.activePartId === "body"
            ? this.state.baseColor
            : this.getCurrentPreset().parts?.find((p) => p.id === this.state.activePartId)?.baseColor ??
              this.state.baseColor;
        const translated = translatePattern(rounds, next, activeColor);
        this.state.notation = next;
        document.querySelectorAll<HTMLButtonElement>(".notation-pills button").forEach((b) => {
          b.classList.toggle("is-active", b === btn);
        });
        if (translated) {
          this.refs.patternInput.value = prefix + translated;
          this.rebuildFromEditor(false);
        }
        this.showToast(`${this.t("toastTranslated")} ${next.toUpperCase()}`);
      });
    });

    this.refs.partsDressAllBtn.addEventListener("click", () => {
      const preset = this.getCurrentPreset();
      this.closePartContextMenu();
      this.state.soloPartId = null;
      this.state.preSoloSnapshot = null;
      this.state.bodyVisible = true;
      this.scene3d.setSoloInspectMode(false);
      this.scene3d.setBodyVisible(true);
      this.state.visiblePartIds = new Set((preset.parts ?? []).map((p) => p.id));
      this.state.showFinishing = Boolean(preset.hasSnowmanFinishing);
      this.scene3d.setAccessoryAssembly(
        this.state.compiledParts,
        this.state.visiblePartIds,
        this.state.showFinishing,
        this.state.partTransforms
      );
      this.syncHoodOverlayPhysics();
      this.renderPartPoseControls();
      this.renderPartsBar();
      this.renderSoloBanner();
      this.refs.stageHint.textContent = this.getStageHintForMode(this.state.interactMode);
    });

    this.refs.partsBodyOnlyBtn.addEventListener("click", () => {
      this.closePartContextMenu();
      this.state.soloPartId = null;
      this.state.preSoloSnapshot = null;
      this.state.bodyVisible = true;
      this.scene3d.setSoloInspectMode(false);
      this.scene3d.setBodyVisible(true);
      this.state.visiblePartIds.clear();
      this.state.showFinishing = false;
      this.handleSelect3DPart(null, false);
      if (this.state.selectedStitch && this.state.selectedStitch.partId !== "body") {
        this.clearStitchSelection();
      }
      this.scene3d.setAccessoryAssembly(
        this.state.compiledParts,
        this.state.visiblePartIds,
        false,
        this.state.partTransforms
      );
      this.syncHoodOverlayPhysics();
      this.renderPartPoseControls();
      this.renderPartsBar();
      this.renderSoloBanner();
      this.refs.stageHint.textContent = this.getStageHintForMode(this.state.interactMode);
    });

    this.refs.soloExitBtn.addEventListener("click", () => this.exitSoloMode(true));

    this.refs.ctxSoloBtn.addEventListener("click", () => {
      if (this.state.contextMenuPartId) this.soloPart(this.state.contextMenuPartId);
    });
    this.refs.ctxExitSoloBtn.addEventListener("click", () => this.exitSoloMode(true));
    this.refs.ctxHideBtn.addEventListener("click", () => {
      if (this.state.contextMenuPartId) this.hidePartFromContextMenu(this.state.contextMenuPartId);
    });
    this.refs.ctxPatternBtn.addEventListener("click", () => {
      const pid = this.state.contextMenuPartId;
      this.closePartContextMenu();
      if (!pid) return;
      const { baseId } = parsePartId(pid);
      this.state.leftPanelTab = "text";
      this.selectActivePart(baseId === "body" ? "body" : baseId, false);
    });
    this.refs.ctxResetPoseBtn.addEventListener("click", () => {
      const pid = this.state.contextMenuPartId;
      this.closePartContextMenu();
      if (!pid || pid === "body") return;
      const resolved = this.resolveSelectablePartId(pid);
      const { baseId } = parsePartId(resolved);
      this.state.partTransforms = applySymmetryTransform(
        this.state.partTransforms,
        resolved,
        this.defaultPartTransform(),
        this.state.symmetryEnabled
      );
      this.syncPoseSlidersFromState();
      this.scene3d.setAccessoryAssembly(
        this.state.compiledParts,
        this.state.visiblePartIds,
        this.state.showFinishing,
        this.state.partTransforms
      );
      const part = this.getCurrentPreset().parts?.find((p) => p.id === baseId);
      if (part?.mount === "snowman-hood") {
        this.settledFrames = 0;
        this.syncHoodOverlayPhysics();
      }
    });

    document.addEventListener("pointerdown", (ev) => {
      if (this.state.contextMenuPartId === null) return;
      const target = ev.target as HTMLElement | null;
      if (target && this.refs.partContextMenu.contains(target)) return;
      this.closePartContextMenu();
    });

    const onPoseSlide = () => {
      const id = this.resolveSelectablePartId(this.state.activePosePartId);
      const { baseId } = parsePartId(id);
      const nextTf: PartTransform = {
        offsetX: parseFloat(this.refs.poseXSlider.value),
        offsetY: parseFloat(this.refs.poseYSlider.value),
        offsetZ: parseFloat(this.refs.poseZSlider.value),
        pitchDeg: parseFloat(this.refs.posePitchSlider.value),
        yawDeg: parseFloat(this.refs.poseYawSlider.value),
        rollDeg: parseFloat(this.refs.poseRollSlider.value),
        scale: parseFloat(this.refs.poseScaleSlider.value),
        openDeg: parseFloat(this.refs.poseOpenSlider.value)
      };
      this.state.partTransforms = applySymmetryTransform(
        this.state.partTransforms,
        id,
        nextTf,
        this.state.symmetryEnabled
      );
      this.syncPoseSlidersFromState();

      // Auto-unhide the part if user drags its sliders so they immediately see their edits!
      const preset = this.getCurrentPreset();
      if (baseId === "finishing") {
        this.state.showFinishing = true;
      } else if (!this.state.visiblePartIds.has(baseId)) {
        this.state.visiblePartIds.add(baseId);
        this.renderPartsBar();
      }

      this.scene3d.setAccessoryAssembly(
        this.state.compiledParts,
        this.state.visiblePartIds,
        this.state.showFinishing,
        this.state.partTransforms
      );

      const part = preset.parts?.find((p) => p.id === baseId);
      if (part?.mount === "snowman-hood") {
        window.clearTimeout(this.hoodPoseTimer);
        this.hoodPoseTimer = window.setTimeout(() => {
          this.settledFrames = 0;
          this.syncHoodOverlayPhysics();
        }, 45);
      }
    };
    [
      this.refs.poseYSlider,
      this.refs.poseZSlider,
      this.refs.poseXSlider,
      this.refs.posePitchSlider,
      this.refs.poseYawSlider,
      this.refs.poseRollSlider,
      this.refs.poseScaleSlider,
      this.refs.poseOpenSlider
    ].forEach((s) => s.addEventListener("input", onPoseSlide));

    const resetActivePose = () => {
      const rawId = this.state.selected3DPartId ?? this.state.activePosePartId;
      const id = this.resolveSelectablePartId(rawId);
      const { baseId } = parsePartId(id);
      this.state.partTransforms = applySymmetryTransform(
        this.state.partTransforms,
        id,
        this.defaultPartTransform(),
        this.state.symmetryEnabled
      );
      this.syncPoseSlidersFromState();
      this.scene3d.setAccessoryAssembly(
        this.state.compiledParts,
        this.state.visiblePartIds,
        this.state.showFinishing,
        this.state.partTransforms
      );
      const part = this.getCurrentPreset().parts?.find((p) => p.id === baseId);
      if (part?.mount === "snowman-hood") {
        this.settledFrames = 0;
        this.syncHoodOverlayPhysics();
      }
    };
    this.refs.poseResetBtn.addEventListener("click", resetActivePose);
    this.refs.gizmoResetBtn.addEventListener("click", resetActivePose);
    this.refs.gizmoDeselectBtn.addEventListener("click", () => this.handleSelect3DPart(null, false));

    const toggleSymmetry = () => this.setSymmetryEnabled(!this.state.symmetryEnabled);
    this.refs.gizmoSymmetryBtn.addEventListener("click", toggleSymmetry);
    this.refs.poseSymmetryBtn.addEventListener("click", toggleSymmetry);
    this.refs.gizmoCenterAlignBtn.addEventListener("click", () => this.centerAlignActivePair());
    this.refs.poseCenterAlignBtn.addEventListener("click", () => this.centerAlignActivePair());

    const switchPoseSide = (side: -1 | 1) => {
      const { baseId } = parsePartId(this.state.activePosePartId);
      if (!isBilateralAccessory(baseId)) return;
      const sideId = makeSidePartId(baseId, side);
      this.state.lastSideByBase[baseId] = side;
      this.state.activePosePartId = sideId;
      this.renderPartPoseControls();
      this.handleSelect3DPart(sideId, false);
    };
    this.refs.poseSideLBtn.addEventListener("click", () => switchPoseSide(-1));
    this.refs.poseSideRBtn.addEventListener("click", () => switchPoseSide(1));

    // Surface Craft toolbar events (Embroidery & Blush)
    this.refs.craftEmbSymBtn.addEventListener("click", () => {
      this.state.embroiderySymmetric = !this.state.embroiderySymmetric;
      this.scene3d.setEmbroideryTool({
        color: this.state.embroideryColor,
        plies: this.state.embroideryPlies,
        symmetric: this.state.embroiderySymmetric
      });
      this.renderCraftBar();
    });
    this.refs.craftPlies2Btn.addEventListener("click", () => {
      this.state.embroideryPlies = 2;
      this.scene3d.setEmbroideryTool({
        color: this.state.embroideryColor,
        plies: 2,
        symmetric: this.state.embroiderySymmetric
      });
      this.renderCraftBar();
    });
    this.refs.craftPlies4Btn.addEventListener("click", () => {
      this.state.embroideryPlies = 4;
      this.scene3d.setEmbroideryTool({
        color: this.state.embroideryColor,
        plies: 4,
        symmetric: this.state.embroiderySymmetric
      });
      this.renderCraftBar();
    });
    this.refs.craftFinishStrokeBtn.addEventListener("click", () => this.commitPendingEmbroideryStroke());
    this.refs.craftEmbUndoBtn.addEventListener("click", () => this.undoEmbroidery());
    this.refs.craftEmbResetBtn.addEventListener("click", () => this.resetCraftToDefault("embroidery"));

    this.refs.craftBlushSymBtn.addEventListener("click", () => {
      this.state.blushSymmetric = !this.state.blushSymmetric;
      this.scene3d.setBlushTool({
        color: this.state.blushColor,
        radius: this.state.blushRadius,
        opacity: this.state.blushOpacity,
        symmetric: this.state.blushSymmetric
      });
      this.renderCraftBar();
    });
    const onBlushParamSlide = () => {
      this.state.blushRadius = parseFloat(this.refs.craftBlushRadiusSlider.value);
      this.state.blushOpacity = parseInt(this.refs.craftBlushOpacitySlider.value, 10) / 100;
      this.refs.craftBlushRadiusVal.textContent = this.state.blushRadius.toFixed(2);
      this.refs.craftBlushOpacityVal.textContent = `${Math.round(this.state.blushOpacity * 100)}%`;
      this.scene3d.setBlushTool({
        color: this.state.blushColor,
        radius: this.state.blushRadius,
        opacity: this.state.blushOpacity,
        symmetric: this.state.blushSymmetric
      });
    };
    this.refs.craftBlushRadiusSlider.addEventListener("input", onBlushParamSlide);
    this.refs.craftBlushOpacitySlider.addEventListener("input", onBlushParamSlide);
    this.refs.craftBlushUndoBtn.addEventListener("click", () => this.undoBlush());
    this.refs.craftBlushClearBtn.addEventListener("click", () => {
      if (this.state.surfaceCraft.blushDabs.length === 0) return;
      this.state.surfaceCraft = { ...this.state.surfaceCraft, blushDabs: [] };
      this.scene3d.setSurfaceCraft(this.state.surfaceCraft);
      this.renderCraftBar();
      this.showToast(this.t("toastCraftCleared"));
    });
    this.refs.craftBlushResetBtn.addEventListener("click", () => this.resetCraftToDefault("blush"));

    document.querySelectorAll<HTMLButtonElement>("[data-gizmo-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.dataset.gizmoMode as GizmoMode;
        if (mode) this.setGizmoMode(mode);
      });
    });

    window.addEventListener("keydown", (ev) => {
      const tag = (ev.target as HTMLElement | null)?.tagName;
      if (tag === "TEXTAREA" || tag === "INPUT" || tag === "SELECT") return;
      if (this.state.interactMode === "embroidery") {
        if (ev.key === "Enter" && this.state.pendingEmbroideryPoints.length >= 2) {
          ev.preventDefault();
          this.commitPendingEmbroideryStroke();
          return;
        }
        if (ev.key === "Escape") {
          this.cancelPendingEmbroideryStroke();
          return;
        }
        if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "z") {
          ev.preventDefault();
          this.undoEmbroidery();
          return;
        }
      }
      if (this.state.interactMode === "link") {
        if (ev.key === "Escape") {
          if (this.state.linkPendingFromNode >= 0) {
            this.state.linkPendingFromNode = -1;
            this.syncLinkOverlay();
            this.renderCraftBar();
          }
          return;
        }
        if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "z") {
          ev.preventDefault();
          if (this.state.linkPendingFromNode >= 0) {
            this.state.linkPendingFromNode = -1;
          } else if (this.state.pendingJoinLinks.length > 0) {
            this.state.pendingJoinLinks = this.state.pendingJoinLinks.slice(0, -1);
          }
          this.syncLinkOverlay();
          this.renderCraftBar();
          return;
        }
        if (ev.key === "Enter") {
          ev.preventDefault();
          this.applyPendingJoinLinksAndGenerate();
          return;
        }
      }
      if (this.state.interactMode === "blush") {
        if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "z") {
          ev.preventDefault();
          this.undoBlush();
          return;
        }
      }
      if (ev.key === "Escape" && this.state.contextMenuPartId !== null) {
        this.closePartContextMenu();
        return;
      }
      if (this.state.interactMode !== "orbit") return;
      if (ev.key === "Escape") {
        if (this.state.selected3DPartId) this.handleSelect3DPart(null, false);
        if (this.state.selectedStitch) this.clearStitchSelection();
        return;
      }
      if (this.state.soloPartId !== null || !this.state.selected3DPartId) return;
      const k = ev.key.toLowerCase();
      if (k === "w") this.setGizmoMode("translate");
      else if (k === "e") this.setGizmoMode("rotate");
      else if (k === "r") this.setGizmoMode("scale");
      else if (k === "p") this.setGizmoMode("pin");
    });

    // Switching YU (十字短针) <-> YO (普通短针) updates BOTH visual loop path AND true physics stitch aspect ratio!
    document.querySelectorAll<HTMLButtonElement>("[data-yarn-style]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const nextStyle = btn.dataset.yarnStyle as YarnStyle;
        if (nextStyle === this.state.yarnStyle) return;
        this.state.yarnStyle = nextStyle;
        this.state.physics = { ...this.state.physics, yarnStyle: nextStyle };
        this.settledFrames = 0;
        this.syncYarnStyleButtons();
        this.scene3d.setYarnStyle(nextStyle);
        this.recompileAllAccessories(false);
        // Re-run clean equilibrium from current graph with the new stitch width ratio!
        if (this.state.graph) {
          this.postPhysics({
            type: "load",
            graph: this.state.graph,
            params: this.state.physics,
            activeRoundLimit: this.state.activeRoundLimit,
            hoodGraph: this.getActiveHoodOverlayGraph(),
            hoodTransform: this.getActiveHoodTransform()
          });
        }
      });
    });

    document.querySelectorAll<HTMLButtonElement>("[data-render]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.state.renderStyle = btn.dataset.render as RenderViewStyle;
        document.querySelectorAll<HTMLButtonElement>("[data-render]").forEach((b) => {
          b.classList.toggle("is-active", b === btn);
        });
        this.scene3d.setRenderStyle(this.state.renderStyle);
      });
    });

    const setInteract = (mode: InteractMode) => {
      this.closePartContextMenu();
      const prevMode = this.state.interactMode;
      if (prevMode === "embroidery" && mode !== "embroidery") {
        if (this.state.pendingEmbroideryPoints.length >= 2) {
          this.commitPendingEmbroideryStroke(true);
        } else {
          this.cancelPendingEmbroideryStroke();
        }
      }
      if (mode === "link" && prevMode !== "link") {
        this.state.preLinkRenderStyle = this.state.renderStyle;
        this.state.linkPendingFromNode = -1;
        this.state.linkHoverNode = null;
        this.state.linkHoverWireId = null;
        if (this.state.graph) {
          this.state.pendingJoinLinks =
            this.state.graph.customJoinLinks !== undefined
              ? this.state.graph.customJoinLinks.map((l) => ({ ...l }))
              : extractDefaultJoinLinks(this.state.graph, this.state.linkPhaseShiftB);
          this.state.linkVisualSpread = Boolean(this.state.graph.hasBranchJoin);
        }
        this.state.renderStyle = "skeleton";
        document.querySelectorAll<HTMLButtonElement>("[data-render]").forEach((b) => {
          b.classList.toggle("is-active", b.dataset.render === "skeleton");
        });
        this.scene3d.setRenderStyle("skeleton");
        this.syncLinkOverlay();
      } else if (prevMode === "link" && mode !== "link") {
        this.state.linkPendingFromNode = -1;
        this.state.linkHoverNode = null;
        this.state.linkHoverWireId = null;
        if (this.state.preLinkRenderStyle) {
          const restore = this.state.preLinkRenderStyle;
          this.state.preLinkRenderStyle = null;
          this.state.renderStyle = restore;
          document.querySelectorAll<HTMLButtonElement>("[data-render]").forEach((b) => {
            b.classList.toggle("is-active", b.dataset.render === restore);
          });
          this.scene3d.setRenderStyle(restore);
        }
      }
      this.state.interactMode = mode;
      this.refs.orbitModeBtn.classList.toggle("is-active", mode === "orbit");
      this.refs.embroideryModeBtn.classList.toggle("is-active", mode === "embroidery");
      this.refs.blushModeBtn.classList.toggle("is-active", mode === "blush");
      this.refs.tugModeBtn.classList.toggle("is-active", mode === "tug");
      this.refs.linkModeBtn.classList.toggle("is-active", mode === "link");
      this.scene3d.setInteractMode(mode);
      this.refs.stageHint.textContent = this.getStageHintForMode(mode);
      this.renderGizmoBar();
      this.renderCraftBar();
    };
    this.refs.orbitModeBtn.addEventListener("click", () => setInteract("orbit"));
    this.refs.embroideryModeBtn.addEventListener("click", () => setInteract("embroidery"));
    this.refs.blushModeBtn.addEventListener("click", () => setInteract("blush"));
    this.refs.tugModeBtn.addEventListener("click", () => setInteract("tug"));
    this.refs.linkModeBtn.addEventListener("click", () => setInteract("link"));

    // C4D Magnetic Link Editor toolbar bindings
    this.refs.linkKindSeamBtn.addEventListener("click", () => {
      this.state.linkKind = "seam";
      this.syncLinkOverlay();
      this.renderCraftBar();
    });
    this.refs.linkKindBridgeBtn.addEventListener("click", () => {
      this.state.linkKind = "quad-bridge";
      this.syncLinkOverlay();
      this.renderCraftBar();
    });
    this.refs.linkSpreadBtn.addEventListener("click", () => {
      this.state.linkVisualSpread = !this.state.linkVisualSpread;
      this.syncLinkOverlay();
      this.renderCraftBar();
    });
    const nudgeBranchPhase = (delta: number) => {
      if (!this.state.graph) return;
      this.state.linkPhaseShiftB += delta;
      this.state.linkPendingFromNode = -1;
      this.state.pendingJoinLinks = extractDefaultJoinLinks(
        this.state.graph,
        this.state.linkPhaseShiftB
      );
      this.syncLinkOverlay();
      this.renderCraftBar();
    };
    this.refs.linkShiftMinusBtn.addEventListener("click", () => nudgeBranchPhase(-1));
    this.refs.linkShiftPlusBtn.addEventListener("click", () => nudgeBranchPhase(1));
    this.refs.linkUndoBtn.addEventListener("click", () => {
      if (this.state.linkPendingFromNode >= 0) {
        this.state.linkPendingFromNode = -1;
      } else if (this.state.pendingJoinLinks.length > 0) {
        this.state.pendingJoinLinks = this.state.pendingJoinLinks.slice(0, -1);
      }
      this.syncLinkOverlay();
      this.renderCraftBar();
    });
    this.refs.linkClearBtn.addEventListener("click", () => {
      this.state.linkPendingFromNode = -1;
      this.state.pendingJoinLinks = [];
      this.syncLinkOverlay();
      this.renderCraftBar();
    });
    this.refs.linkResetBtn.addEventListener("click", () => {
      if (!this.state.graph) return;
      this.state.linkPhaseShiftB = 0;
      this.state.linkPendingFromNode = -1;
      this.state.pendingJoinLinks = extractDefaultJoinLinks(this.state.graph, 0);
      this.syncLinkOverlay();
      this.renderCraftBar();
      this.showToast(this.t("toastLinksReset"));
    });
    this.refs.linkApplyBtn.addEventListener("click", () => {
      this.applyPendingJoinLinksAndGenerate();
    });

    this.refs.relaxBtn.addEventListener("click", () => {
      this.rebuildFromEditor(false);
      this.showToast(this.t("toastRelaxed"));
    });
    this.refs.resetCamBtn.addEventListener("click", () =>
      this.scene3d.fitCamera(this.state.presetId.startsWith("disc-"))
    );

    this.refs.layoutToggleBtn.addEventListener("click", () => {
      this.state.twoCol = !this.state.twoCol;
      this.refs.workspace.classList.toggle("is-two-col", this.state.twoCol);
      this.refs.layoutToggleBtn.classList.toggle("is-active", this.state.twoCol);
      this.refs.layoutToggleText.textContent = this.state.twoCol
        ? this.t("layout2Col")
        : this.t("layout3Col");
    });

    this.refs.langToggleBtn.addEventListener("click", () => {
      this.state.lang = this.state.lang === "zh" ? "en" : "zh";
      this.applyI18n();
    });

    const onPhysicsSlide = () => {
      this.state.physics = {
        yarnStyle: this.state.yarnStyle,
        strandCoupling: parseFloat(this.refs.couplingSlider.value),
        tension: parseFloat(this.refs.tensionSlider.value),
        stuffing: parseInt(this.refs.stuffingSlider.value, 10) / 100,
        yarnElasticity: parseInt(this.refs.elasticitySlider.value, 10) / 100,
        drawstring: parseInt(this.refs.drawstringSlider.value, 10) / 100,
        yarnPlumpness: parseFloat(this.refs.plumpSlider.value),
        bloTorque: parseFloat(this.refs.bloSlider.value),
        bendingStiffness: parseFloat(this.refs.stiffSlider.value)
      };
      this.syncSliderReadouts();
      this.settledFrames = 0;
      this.postPhysics({ type: "params", params: this.state.physics });
      this.scene3d.setSelection(
        this.state.selectedRound,
        this.state.activeRoundLimit,
        this.state.physics.yarnPlumpness,
        this.state.growthStitchCount,
        this.state.physics.drawstring,
        this.state.physics.stuffing
      );
    };
    [
      this.refs.couplingSlider,
      this.refs.tensionSlider,
      this.refs.stuffingSlider,
      this.refs.elasticitySlider,
      this.refs.drawstringSlider,
      this.refs.plumpSlider,
      this.refs.bloSlider,
      this.refs.stiffSlider
    ].forEach((s) => s.addEventListener("input", onPhysicsSlide));

    this.refs.growthSlider.addEventListener("input", () => {
      this.stopGrowthPlayback();
      const val = parseInt(this.refs.growthSlider.value, 10) || 1;
      this.state.activeRoundLimit = val;
      this.state.growthStitchCount = undefined;
      this.postPhysics({ type: "roundLimit", limit: val });
      this.scene3d.setSelection(this.state.selectedRound, val, this.state.physics.yarnPlumpness);
      this.updateScrubberLabel();
      this.renderLeftFlatChart();
    });

    // Continuous stitch-by-stitch single-yarn crawl animation!
    this.refs.playGrowthBtn.addEventListener("click", () => {
      if (this.state.playing) {
        this.stopGrowthPlayback();
        return;
      }
      const graph = this.state.graph;
      if (!graph || graph.nodes.length < 2) return;
      const totalStitches = graph.nodes.length;
      const totalRounds = graph.roundRanges.length;

      this.state.playing = true;
      this.state.activeRoundLimit = totalRounds;
      this.refs.growthSlider.value = String(totalRounds);
      this.postPhysics({ type: "roundLimit", limit: totalRounds });
      this.refs.playGrowthBtn.classList.add("is-active");
      this.refs.playGrowthBtn.innerHTML = `${ICONS.pause}<span>${this.t("btnStop")}</span>`;

      let stitchCur = 1;
      const stride = Math.max(1, Math.round(totalStitches / 95));

      this.playTimer = window.setInterval(() => {
        stitchCur = Math.min(totalStitches, stitchCur + stride);
        this.state.growthStitchCount = stitchCur;
        const curRound = (graph.nodes[stitchCur - 1]?.round ?? 0) + 1;
        this.refs.growthSlider.value = String(curRound);
        this.scene3d.setSelection(
          this.state.selectedRound,
          totalRounds,
          this.state.physics.yarnPlumpness,
          stitchCur
        );
        this.updateScrubberLabel();
        if (stitchCur >= totalStitches) {
          this.stopGrowthPlayback();
        }
      }, 45);
    });

    this.refs.exportSvgBtn.addEventListener("click", () => {
      const g = this.state.editorGraph ?? this.state.graph;
      if (!g || g.mode !== "flat") return;
      const isAccessory = this.state.activePartId !== "body";
      const svg = generateJisChartSvg(g, {
        activeRoundLimit: isAccessory ? g.roundRanges.length : this.state.activeRoundLimit,
        selectedRound: this.state.selectedRound,
        lang: this.state.lang,
        showLegend: true,
        mode: "full"
      });
      const blob = new Blob([svg], { type: "image/svg+xml;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `yarnloom-${this.state.presetId}-${this.state.activePartId}-chart.svg`;
      a.click();
      URL.revokeObjectURL(url);
      this.showToast(this.t("toastExportedSvg"));
    });

    this.refs.exportPngBtn.addEventListener("click", () => {
      const dataUrl = this.scene3d.capturePngDataUrl();
      const a = document.createElement("a");
      a.href = dataUrl;
      a.download = `yarnloom-${this.state.presetId}-3d.png`;
      a.click();
      this.showToast(this.t("toastExportedPng"));
    });

    window.addEventListener("beforeunload", () => {
      window.clearInterval(this.stepTimer);
      window.clearTimeout(this.hoodPoseTimer);
      this.stopGrowthPlayback();
      this.worker?.terminate();
      this.scene3d.dispose();
    });
  }

  private stopGrowthPlayback(): void {
    if (!this.state.playing) return;
    window.clearInterval(this.playTimer);
    this.state.playing = false;
    this.state.growthStitchCount = undefined;
    this.refs.playGrowthBtn.classList.remove("is-active");
    this.refs.playGrowthBtn.innerHTML = `${ICONS.play}<span>${this.t("btnPlay")}</span>`;
    if (this.state.graph) {
      this.scene3d.setSelection(
        this.state.selectedRound,
        this.state.activeRoundLimit,
        this.state.physics.yarnPlumpness,
        undefined
      );
      this.updateScrubberLabel();
    }
  }
}

const appRoot = document.getElementById("app");
if (appRoot) {
  new YarnLoomStudio(appRoot);
}
