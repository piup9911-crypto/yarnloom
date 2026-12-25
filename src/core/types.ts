export type NotationSystem = "cn" | "us" | "uk";
export type LoopModifier = "both" | "blo" | "flo";
export type ConstructionMode = "round" | "flat";
export type YarnStyle = "yu" | "yo";
export type StitchArchetype = "sc" | "hdc" | "dc" | "fpdc" | "bpdc" | "tr" | "sl" | "ch";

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
  | "CH";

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
