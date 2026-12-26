export type NotationSystem = "cn" | "us" | "uk";
export type LoopModifier = "both" | "blo" | "flo";
export type ConstructionMode = "round" | "flat";
export type YarnStyle = "yu" | "yo";
export type StitchArchetype = "sc" | "hdc" | "dc" | "fpdc" | "bpdc" | "tr" | "sl" | "ch" | "puff";
export type StitchLinkKind = "seam" | "quad-bridge";

export interface StitchLink {
  id: string;
  nodeA: number;
  nodeB: number;
  kind: StitchLinkKind;
  /** Optional rest distance multiplier relative to base stitch height */
  restFactor?: number;
  /** True when auto-proposed by the system default linker */
  auto?: boolean;
}

export type StitchCode =
  | "X"
  | "V"
  | "W"
  | "A"
  | "M"
  | "T"
  | "TV"
  | "TA"
  | "F"
  | "FV"
  | "FA"
  | "FPDC"
  | "BPDC"
  | "E"
  | "EV"
  | "SL"
  | "CH"
  | "K"
  | "SPK"
  | "PUFF"
  | "PUFFA";

export type StitchKind = StitchCode;

export interface PatternSourceSpan {
  lineIndex: number;
  charStart: number;
  charEnd: number;
  tokenText: string;
  rawLine: string;
}

export interface RepeatGroupSpan {
  index: number;
  total: number;
  groupStart: number;
  groupEnd: number;
  groupText: string;
}

export interface StitchSpec {
  code: StitchCode;
  archetype: StitchArchetype;
  inCount: number;
  outCount: number;
  height: number;
  widthFactor: number;
  postStiffness: number;
  /** Radial relief offset for post stitches: +1 Front-Post (outward rib), -1 Back-Post (recessed waffle pocket), 0 standard */
  postOffset: -1 | 0 | 1;
  /** True for tall yarn-over stitches (F/FPDC/BPDC/E) whose width does not narrow under SC YU/YO toggle */
  independentWidth?: boolean;
  /** How many rounds down this stitch anchors its parent post (1 = normal previous round, 2 = spike stitch `下拉短针`) */
  parentRoundDelta?: number;
  cn: string;
  us: string;
  uk: string;
  labelZh: string;
  labelEn: string;
}

export interface StitchOp {
  code: StitchCode;
  loopMod: LoopModifier;
  color?: string;
  /** Non-zero group ID when multiple ops are worked into the SAME single parent stitch / chain-space (Shell Cluster) */
  shellGroupId?: number;
  source?: PatternSourceSpan;
  repeatGroup?: RepeatGroupSpan;
}

export interface RoundBranchInfo {
  branchId: string;
  branchIndex: number;
  branchSiblingCount: number;
  localRoundIndex: number;
  isBranchStart: boolean;
  /** Round indices (in `rounds[]`) of each source tube's terminal rim merged into this round */
  joinSourceRounds?: number[];
  /** Optional chain bridge stitches inserted between joined tubes */
  joinBridgeChains?: number;
}

export interface ParsedLine {
  lineIndex: number;
  roundIndex: number;
  label: string;
  rawText: string;
  sourceLineIndex?: number;
  sourceRawLine?: string;
  sourceLineStart?: number;
  sourceLineEnd?: number;
  ops: StitchOp[];
  inCount: number;
  outCount: number;
  color: string;
  turningChains: number;
  isJoined: boolean;
  isDrawstringRound: boolean;
  isTurnedPartial?: boolean;
  defaultLoopMod: LoopModifier;
  branch?: RoundBranchInfo;
  /** Initial starting parent cursor shift (e.g. `引拔过渡到第二针` -> 1) */
  startParentOffset?: number;
  /** Chain-ring start size when R1 starts with `8ch引拔成环` (preserves open center ring hole!) */
  chainRingSize?: number;
  /** Oval foundation chain length (e.g. `5ch（回到倒数第二个单山钩）` -> oval stadium ring!) */
  ovalChainLength?: number;
  /** Secondary surface edge round attached to an earlier round's leftover loops (e.g. `在R3留下的半针钩一圈引拔`) */
  surfaceAttachRound?: number;
  surfaceAttachLoop?: LoopModifier;
}

export type ParsedRound = ParsedLine;

export interface Diagnostic {
  lineIndex: number;
  roundIndex: number;
  severity: "error" | "warning";
  code:
    | "STITCH_MISMATCH"
    | "UNKNOWN_TOKEN"
    | "UNBALANCED_PARENS"
    | "EMPTY_PATTERN"
    | "HIGH_CURVATURE_WARN";
  messageZh: string;
  messageEn: string;
}

export interface ParseResult {
  mode: ConstructionMode;
  rounds: ParsedLine[];
  diagnostics: Diagnostic[];
  totalStitches: number;
  drawstringRound: number; // -1 if none
}

export interface StitchNode {
  id: number;
  round: number;
  indexInRound: number;
  code: StitchCode;
  archetype: StitchArchetype;
  height: number;
  widthFactor: number;
  postStiffness: number;
  postOffset: -1 | 0 | 1;
  independentWidth: boolean;
  loopMod: LoopModifier;
  color: string;
  parents: number[];
  opIndex: number;
  opIndexInRound?: number;
  siblingIndex: number;
  siblingCount: number;
  rowDirection: 1 | -1;
  /** True for spike stitches (`下拉短针`) whose post anchors 2 rounds below over the outer face */
  isSpike?: boolean;
  /** Shared cluster id for stitches worked into the same parent stitch/chain-space */
  shellGroupId?: number;
  sourceLineIndex?: number;
  sourceCharStart?: number;
  sourceCharEnd?: number;
  sourceTokenText?: string;
  repeatIndex?: number;
  repeatTotal?: number;
  repeatGroupStart?: number;
  repeatGroupEnd?: number;
}

export interface TopologyGraph {
  mode: ConstructionMode;
  nodes: StitchNode[];
  rounds: ParsedLine[];
  roundRanges: Array<{ start: number; count: number }>;
  strandOrder: number[];
  drawstringRound: number; // -1 if none
  hasBranchJoin?: boolean;
  /** Maps a joined round index -> ordered list of source terminal round indices */
  branchJoinMap?: Record<number, number[]>;
  /** Seam-aligned ordered parent stitch IDs for each joined round */
  joinOrderedParents?: Record<number, number[]>;
  /** Seam stitch pairs [nodeA, nodeB] stitched together at multi-tube junctions */
  joinSeamPairs?: Array<[number, number]>;
  /** User-editable / system-proposed point-to-point stitch links (C4D Stitch-and-Sew / Bridge workflow) */
  customJoinLinks?: StitchLink[];
}

export interface PhysicsParams {
  yarnStyle: YarnStyle;
  tension: number;
  yarnPlumpness: number;
  stuffing: number;
  drawstring: number;
  bendingStiffness: number;
  strandCoupling: number;
  bloTorque: number;
  yarnElasticity?: number;
}

export type ShapeVerdict = "cupping" | "flat" | "ruffling" | "closed3d" | "pouch" | "swatch";

export interface ShapeDiagnosis {
  verdict: ShapeVerdict;
  cupDepth: number;
  rimWaveAmp: number;
  outerDiameter: number;
}

export interface SolverTelemetry {
  activeNodes: number;
  peakStrain: number;
  meanStrain: number;
  gapRiskCount: number;
  capsuleContacts: number;
  iterationMs: number;
  converged: boolean;
  shape: ShapeDiagnosis;
}

export type AssemblyMountKind =
  | "snowman-hood"
  | "snowman-nose"
  | "snowman-earmuffs"
  | "snowman-goggles"
  | "snowman-arms";

export interface PartTransform {
  offsetX: number; // Left/right shift (or symmetric spacing delta for paired parts)
  offsetY: number; // Up/down shift
  offsetZ: number; // Front/back shift
  pitchDeg: number; // Tilt angle in degrees (X-axis rotation)
  yawDeg?: number; // Y-axis rotation (-90..+90 deg; outward-mirrored for :L/:R)
  rollDeg?: number; // Z-axis rotation (-90..+90 deg; outward-mirrored for :L/:R)
  scale: number; // Multiplier around 1.0
  openDeg?: number; // Hood face opening width adjustment (degrees)
}

export interface PatternPart {
  id: string;
  nameZh: string;
  nameEn: string;
  shortZh: string;
  shortEn: string;
  mount: AssemblyMountKind;
  baseColor: string;
  secondaryColor?: string;
  yarnScale: number; // 1.0 = standard 4-ply, ~0.55 = 拆两股 (2-ply split yarn)
  count: number; // 1 for hood/nose, 2 for earmuffs/goggles/arms
  defaultVisible: boolean;
  patternCn: string;
  noteZh?: string;
  noteEn?: string;
}

export interface PatternPreset {
  id: string;
  nameZh: string;
  nameEn: string;
  tagZh: string;
  tagEn: string;
  descriptionZh: string;
  descriptionEn: string;
  mode: ConstructionMode;
  baseColor: string;
  yarnStyle: YarnStyle;
  physics: PhysicsParams;
  patternCn: string;
  parts?: PatternPart[];
  hasSnowmanFinishing?: boolean;
}
