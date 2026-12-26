import type { NotationSystem, StitchCode, StitchSpec } from "./types";

export const STITCH_CATALOG: Record<StitchCode, StitchSpec> = {
  X: {
    code: "X",
    archetype: "sc",
    inCount: 1,
    outCount: 1,
    height: 1.0,
    widthFactor: 1.0,
    postStiffness: 0.92,
    postOffset: 0,
    cn: "X",
    us: "sc",
    uk: "dc",
    labelZh: "短针",
    labelEn: "Single Crochet"
  },
  V: {
    code: "V",
    archetype: "sc",
    inCount: 1,
    outCount: 2,
    height: 1.0,
    widthFactor: 1.0,
    postStiffness: 0.90,
    postOffset: 0,
    cn: "V",
    us: "inc",
    uk: "inc",
    labelZh: "短针加针",
    labelEn: "Increase (2 sc)"
  },
  W: {
    code: "W",
    archetype: "sc",
    inCount: 1,
    outCount: 3,
    height: 1.04,
    widthFactor: 0.94,
    postStiffness: 0.88,
    postOffset: 0,
    cn: "W",
    us: "inc3",
    uk: "inc3",
    labelZh: "短针三合一加针",
    labelEn: "3-in-1 Increase"
  },
  A: {
    code: "A",
    archetype: "sc",
    inCount: 2,
    outCount: 1,
    height: 1.0,
    widthFactor: 1.04,
    postStiffness: 0.95,
    postOffset: 0,
    cn: "A",
    us: "dec",
    uk: "dec",
    labelZh: "短针减针",
    labelEn: "Decrease (sc2tog)"
  },
  M: {
    code: "M",
    archetype: "sc",
    inCount: 3,
    outCount: 1,
    height: 1.04,
    widthFactor: 1.10,
    postStiffness: 0.96,
    postOffset: 0,
    cn: "M",
    us: "dec3",
    uk: "dec3",
    labelZh: "短针三并一减针",
    labelEn: "3-to-1 Decrease"
  },
  T: {
    code: "T",
    archetype: "hdc",
    inCount: 1,
    outCount: 1,
    height: 1.46,
    widthFactor: 1.02,
    postStiffness: 0.78,
    postOffset: 0,
    cn: "T",
    us: "hdc",
    uk: "htr",
    labelZh: "中长针",
    labelEn: "Half Double Crochet"
  },
  TV: {
    code: "TV",
    archetype: "hdc",
    inCount: 1,
    outCount: 2,
    height: 1.46,
    widthFactor: 1.0,
    postStiffness: 0.76,
    postOffset: 0,
    cn: "TV",
    us: "hdc-inc",
    uk: "htr-inc",
    labelZh: "中长针加针",
    labelEn: "HDC Increase"
  },
  TA: {
    code: "TA",
    archetype: "hdc",
    inCount: 2,
    outCount: 1,
    height: 1.46,
    widthFactor: 1.06,
    postStiffness: 0.80,
    postOffset: 0,
    cn: "TA",
    us: "hdc-dec",
    uk: "htr-dec",
    labelZh: "中长针减针",
    labelEn: "HDC Decrease"
  },
  // Double crochet: H = 1.92, W = 1.005 -> 2π * 1.92 / 1.005 = 12.00 sts/round (exact 12F flat circle!)
  F: {
    code: "F",
    archetype: "dc",
    inCount: 1,
    outCount: 1,
    height: 1.92,
    widthFactor: 1.005,
    postStiffness: 0.68,
    postOffset: 0,
    independentWidth: true,
    cn: "F",
    us: "dc",
    uk: "tr",
    labelZh: "长针",
    labelEn: "Double Crochet"
  },
  FV: {
    code: "FV",
    archetype: "dc",
    inCount: 1,
    outCount: 2,
    height: 1.92,
    widthFactor: 1.005,
    postStiffness: 0.66,
    postOffset: 0,
    independentWidth: true,
    cn: "FV",
    us: "dc-inc",
    uk: "tr-inc",
    labelZh: "长针加针",
    labelEn: "DC Increase"
  },
  FA: {
    code: "FA",
    archetype: "dc",
    inCount: 2,
    outCount: 1,
    height: 1.92,
    widthFactor: 1.05,
    postStiffness: 0.70,
    postOffset: 0,
    independentWidth: true,
    cn: "FA",
    us: "dc-dec",
    uk: "tr-dec",
    labelZh: "长针减针",
    labelEn: "DC Decrease"
  },
  // Front-Post Double Crochet (外钩长针): wraps around front of parent post -> pulls slightly tighter vertically & protrudes outward!
  // Front-Post Double Crochet (外钩长针): hooks around mid-post of parent below -> shorter vertical advance (~1.18) & tighter waffle gauge!
  FPDC: {
    code: "FPDC",
    archetype: "fpdc",
    inCount: 1,
    outCount: 1,
    height: 1.18,
    widthFactor: 0.86,
    postStiffness: 0.84,
    postOffset: 1,
    independentWidth: true,
    cn: "外F",
    us: "fpdc",
    uk: "fptr",
    labelZh: "外钩长针",
    labelEn: "Front-Post DC"
  },
  // Back-Post Double Crochet (内钩长针): hooks around back of parent post -> recessed pocket + same compact waffle vertical pitch (~1.18)!
  BPDC: {
    code: "BPDC",
    archetype: "bpdc",
    inCount: 1,
    outCount: 1,
    height: 1.18,
    widthFactor: 0.86,
    postStiffness: 0.84,
    postOffset: -1,
    independentWidth: true,
    cn: "内F",
    us: "bpdc",
    uk: "bptr",
    labelZh: "内钩长针",
    labelEn: "Back-Post DC"
  },
  E: {
    code: "E",
    archetype: "tr",
    inCount: 1,
    outCount: 1,
    height: 2.55,
    widthFactor: 1.06,
    postStiffness: 0.56,
    postOffset: 0,
    independentWidth: true,
    cn: "E",
    us: "tr",
    uk: "dtr",
    labelZh: "长长针",
    labelEn: "Treble Crochet"
  },
  EV: {
    code: "EV",
    archetype: "tr",
    inCount: 1,
    outCount: 2,
    height: 2.55,
    widthFactor: 1.02,
    postStiffness: 0.54,
    postOffset: 0,
    independentWidth: true,
    cn: "EV",
    us: "tr-inc",
    uk: "dtr-inc",
    labelZh: "长长针加针",
    labelEn: "TR Increase"
  },
  SL: {
    code: "SL",
    archetype: "sl",
    inCount: 1,
    outCount: 1,
    height: 0.42,
    widthFactor: 0.94,
    postStiffness: 0.98,
    postOffset: 0,
    cn: "SL",
    us: "sl",
    uk: "sl",
    labelZh: "引拔针",
    labelEn: "Slip Stitch"
  },
  CH: {
    code: "CH",
    archetype: "ch",
    inCount: 0,
    outCount: 1,
    height: 0.55,
    widthFactor: 0.98,
    postStiffness: 0.85,
    postOffset: 0,
    cn: "CH",
    us: "ch",
    uk: "ch",
    labelZh: "锁针",
    labelEn: "Chain Stitch"
  },
  // Skip stitch (空针 / k / sk): consumes 1 parent stitch and emits 0 stitches — creates star valleys & lace gaps!
  K: {
    code: "K",
    archetype: "ch",
    inCount: 1,
    outCount: 0,
    height: 0,
    widthFactor: 0,
    postStiffness: 1.0,
    postOffset: 0,
    cn: "K",
    us: "sk",
    uk: "miss",
    labelZh: "空针",
    labelEn: "Skip Stitch"
  },
  // Spike Single Crochet (下拉短针 / 长腿短针): hooks down into R-2 over the outer surface!
  SPK: {
    code: "SPK",
    archetype: "sc",
    inCount: 1,
    outCount: 1,
    height: 1.0,
    widthFactor: 1.0,
    postStiffness: 0.92,
    postOffset: 0,
    parentRoundDelta: 2,
    cn: "下拉X",
    us: "spike-sc",
    uk: "spike-dc",
    labelZh: "下拉短针",
    labelEn: "Spike Single Crochet"
  },
  // Puff / Bobble / Cluster Stitch (枣形针 / 泡芙针): plump 3-strand raised berry cluster!
  PUFF: {
    code: "PUFF",
    archetype: "puff",
    inCount: 1,
    outCount: 1,
    height: 1.44,
    widthFactor: 1.24,
    postStiffness: 0.86,
    postOffset: 0,
    independentWidth: true,
    cn: "枣",
    us: "puff",
    uk: "puff",
    labelZh: "枣形针",
    labelEn: "Puff / Bobble Stitch"
  },
  // 2-stitch Puff Decrease (2针并1枣形针, e.g. cat paw toes: 2 stitches worked into 1 plump bobble)
  PUFFA: {
    code: "PUFFA",
    archetype: "puff",
    inCount: 2,
    outCount: 1,
    height: 1.44,
    widthFactor: 1.30,
    postStiffness: 0.88,
    postOffset: 0,
    independentWidth: true,
    cn: "枣A",
    us: "puff2tog",
    uk: "puff2tog",
    labelZh: "两针枣形针",
    labelEn: "2-St Puff Cluster"
  }
};

export const YARN_DYE_LOTS: Array<{ id: string; nameZh: string; nameEn: string; hex: string }> = [
  { id: "snow", nameZh: "01 纯白雪妃尔", nameEn: "Snow White", hex: "#f8f6f1" },
  { id: "cream", nameZh: "溯原米白", nameEn: "Raw Cream Wool", hex: "#faf3e3" },
  { id: "tangerine", nameZh: "暖橘金线", nameEn: "Tangerine Gold", hex: "#e5841d" },
  { id: "terracotta", nameZh: "陶土砖红", nameEn: "Terracotta", hex: "#b85337" },
  { id: "sage", nameZh: "鼠尾草绿", nameEn: "Sage Moss", hex: "#5f7f64" },
  { id: "denim", nameZh: "丹宁灰蓝", nameEn: "Slate Denim", hex: "#4f6d84" },
  { id: "ochre", nameZh: "42 奶棕", nameEn: "Milk Caramel", hex: "#b88248" },
  { id: "cocoa", nameZh: "32 咖啡", nameEn: "Espresso Cocoa", hex: "#5c4033" }
];

export const NAMED_COLORS: Record<string, string> = {
  纯白: "#f8f6f1",
  雪白: "#f8f6f1",
  米白: "#faf3e3",
  奶油: "#faf3e3",
  奶棕: "#b88248",
  咖啡: "#5c4033",
  暖橘: "#e5841d",
  橘黄: "#e5841d",
  橘红: "#d9632c",
  雾蓝: "#7e9fb5",
  陶土: "#b85337",
  砖红: "#b85337",
  燕麦: "#e5dccb",
  鼠尾草: "#5f7f64",
  苔绿: "#5f7f64",
  丹宁: "#4f6d84",
  灰蓝: "#4f6d84",
  姜黄: "#c78b3b",
  焦糖: "#c78b3b",
  玫瑰: "#b7747d",
  雾粉: "#b7747d",
  可可: "#5c4033"
};

export function resolveStitchToken(raw: string, notation: NotationSystem): StitchCode | null {
  const s = raw.trim().toLowerCase().replace(/\s+/g, "");
  if (!s) return null;

  // Front-Post & Back-Post Double Crochet (外钩长针 / 内钩长针)
  if (
    s === "fpdc" ||
    s === "fptr" ||
    s === "fp" ||
    s === "外f" ||
    s === "外钩" ||
    s === "外钩长针" ||
    s === "前拉长针" ||
    s === "前钩长针"
  ) {
    return "FPDC";
  }
  if (
    s === "bpdc" ||
    s === "bptr" ||
    s === "bp" ||
    s === "内f" ||
    s === "内钩" ||
    s === "内钩长针" ||
    s === "后拉长针" ||
    s === "后钩长针"
  ) {
    return "BPDC";
  }

  if (s === "x" || s === "短针") return "X";
  if (s === "v" || s === "加针" || s === "短针加针" || s === "inc" || s === "sc-inc" || s === "2sc" || s === "scinc") return "V";
  if (s === "w" || s === "三针加针" || s === "inc3" || s === "3sc" || s === "w加") return "W";
  if (s === "a" || s === "减针" || s === "短针减针" || s === "dec" || s === "sc2tog" || s === "invdec") return "A";
  if (s === "m" || s === "三并一" || s === "dec3" || s === "sc3tog") return "M";

  if (s === "t" || s === "中长针" || s === "hdc" || s === "htr") return "T";
  if (s === "tv" || s === "中长针加针" || s === "hdc-inc" || s === "htr-inc" || s === "hdcinc" || s === "htrinc") return "TV";
  if (s === "ta" || s === "中长针减针" || s === "hdc-dec" || s === "htr-dec" || s === "hdc2tog" || s === "htr2tog") return "TA";

  if (s === "f" || s === "长针") return "F";
  if (s === "fv" || s === "长针加针" || s === "dc-inc" || s === "tr-inc" || s === "dcinc" || s === "trinc") {
    return notation === "uk" && (s === "dc-inc" || s === "dcinc") ? "V" : "FV";
  }
  if (s === "fa" || s === "长针减针" || s === "dc-dec" || s === "tr-dec" || s === "dc2tog" || s === "tr2tog") {
    return notation === "uk" && (s === "dc-dec" || s === "dc2tog") ? "A" : "FA";
  }

  if (s === "e" || s === "长长针" || s === "dtr") return "E";
  if (s === "ev" || s === "长长针加针" || s === "tr-inc" || s === "dtr-inc" || s === "trinc" || s === "dtrinc") {
    return notation === "uk" && (s === "tr-inc" || s === "trinc") ? "FV" : "EV";
  }

  if (s === "sl" || s === "slst" || s === "ss" || s === "s" || s === "引拔" || s === "引拔针") return "SL";
  if (s === "ch" || s === "锁针" || s === "辫子针" || s === "立针") return "CH";
  if (s === "k" || s === "sk" || s === "skip" || s === "miss" || s === "空" || s === "空针") return "K";
  if (s === "spk" || s === "spike" || s === "下拉短针" || s === "下拉x" || s === "长腿短针" || s === "长短针") {
    return "SPK";
  }
  if (s === "puff" || s === "bobble" || s === "popcorn" || s === "枣形针" || s === "枣针" || s === "泡芙针" || s === "爆米花针") {
    return "PUFF";
  }
  if (s === "puffa" || s === "puff2tog" || s === "两针枣形针" || s === "枣形减针") {
    return "PUFFA";
  }

  if (s === "sc") return "X";
  if (s === "dc") return notation === "uk" ? "X" : "F";
  if (s === "tr") return notation === "uk" ? "F" : "E";

  return null;
}

export function formatStitchCode(code: StitchCode, notation: NotationSystem): string {
  return STITCH_CATALOG[code][notation];
}
