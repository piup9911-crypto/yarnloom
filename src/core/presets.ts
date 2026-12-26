import type { PatternPreset } from "./types";

function buildRoundDiscPattern(startStitches: number, rounds: number): string {
  const lines: string[] = [`R1: 环起 ${startStitches}X`, `R2: ${startStitches}V`];
  for (let r = 3; r <= rounds; r++) {
    const xCount = r - 2;
    if (r % 2 === 0 && xCount >= 2) {
      const half = Math.floor(xCount / 2);
      const rest = xCount - half;
      const leftTok = half === 1 ? "X" : `${half}X`;
      const rightTok = rest === 1 ? "X" : `${rest}X`;
      lines.push(`R${r}: (${leftTok}, V, ${rightTok})*${startStitches}`);
    } else {
      const xToken = xCount === 1 ? "X" : `${xCount}X`;
      lines.push(`R${r}: (${xToken}, V)*${startStitches}`);
    }
  }
  return lines.join("\n");
}

export const PATTERN_PRESETS: PatternPreset[] = [
  {
    id: "snowman-body",
    nameZh: "可爱小雪人 · 全套多部件组装（真实图解）",
    nameEn: "Cute Snowman · Full Multi-Part Assembly",
    tagZh: "十字短针 · 6大部件拼装",
    tagEn: "YU Amigurumi · 6 Parts",
    descriptionZh:
      "真实小红书 `@一只小爪爪` 胖嘟嘟小雪人全套图解：主体 26 圈 714 针 + 奶棕飞行员头套（12 圈含翻转片钩）+ 拆两股橘红胡萝卜鼻子 + 纯白毛绒双耳罩 + 双色护目镜 + 拆两股咖啡树枝小手。点上方部件标签可逐一查看/编辑每个部件的文字图解与 2D JIS 符号图！",
    descriptionEn:
      "Complete real multi-part YU amigurumi Snowman: 26-round 714-st body + caramel aviator hood (12 rds w/ turned face opening) + 2-ply carrot nose + white earmuffs (×2) + blue/cocoa aviator goggles (×2) + 2-ply twig arms (×2).",
    mode: "round",
    baseColor: "#f8f6f1",
    yarnStyle: "yu",
    physics: {
      yarnStyle: "yu",
      tension: 0.96,
      yarnPlumpness: 1.06,
      stuffing: 0.80,
      drawstring: 0,
      bendingStiffness: 0.48,
      strandCoupling: 0.58,
      bloTorque: 0.78,
      yarnElasticity: 0.56
    },
    hasSnowmanFinishing: true,
    patternCn: [
      "R1: 6x",
      "R2: 6v",
      "R3: 6(x, v)",
      "R4: 6(x, v, x)",
      "R5: 24x",
      "R6: 6(3x, v)",
      "R7-R9: 30x",
      "R10: 6(3x, a)",
      "R11: 6(x, a, x)",
      "R12: 外半针 6(x, v, x)",
      "R13: 6(3x, v)",
      "R14: 6(2x, v, 2x)",
      "R15: 6(5x, v)",
      "R16-20: 42x",
      "R21: 6(5x, a)",
      "R22: 6(2x, a, 2x)",
      "R23: 6(3x, a)",
      "R24: 6(x, a, x)",
      "R25: 6(x, a)",
      "R26: 6a"
    ].join("\n"),
    parts: [
      {
        id: "hood",
        nameZh: "飞行员头套（42奶棕 · 12圈）",
        nameEn: "Aviator Hood (Caramel · 12 Rds)",
        shortZh: "头套",
        shortEn: "Hood",
        mount: "snowman-hood",
        baseColor: "#b88248",
        yarnScale: 1.0,
        count: 1,
        defaultVisible: true,
        noteZh: "R6 留 4 针不钩翻转片钩出露脸窗口，最后起 9ch 与 R12 第一针引拔连接下巴系带",
        noteEn: "R6 leaves 4 sts unworked & turns for the face window; finish with 9 ch chin strap",
        patternCn: [
          "R1: 8x",
          "R2: 4(x, v)",
          "R3: 6(x, v)",
          "R4: 6(x, v, x)",
          "R5: 4(5x, v)",
          "R6: 24x, 翻转片钩",
          "R7-R11: 24x",
          "R12: 4(2x, a, 2x)"
        ].join("\n")
      },
      {
        id: "nose",
        nameZh: "雪人胡萝卜鼻子（拆两股 · 4圈）",
        nameEn: "Carrot Nose (2-Ply Split · 4 Rds)",
        shortZh: "鼻子",
        shortEn: "Nose",
        mount: "snowman-nose",
        baseColor: "#d9632c",
        yarnScale: 0.52,
        count: 1,
        defaultVisible: true,
        noteZh: "四股棉拆两股细线钩织，小巧立体圆锥固定在脸部正中",
        noteEn: "Split to 2-ply yarn for a crisp petite carrot cone mounted center-face",
        patternCn: [
          "R1: 4x",
          "R2: 2(x, v)",
          "R3: 2(x, v, x)",
          "R4: 8x"
        ].join("\n")
      },
      {
        id: "earmuffs",
        nameZh: "毛绒耳罩 ×2（01纯白 · 2圈）",
        nameEn: "Fluffy Earmuffs ×2 (Snow White · 2 Rds)",
        shortZh: "耳罩 ×2",
        shortEn: "Earmuffs",
        mount: "snowman-earmuffs",
        baseColor: "#f8f6f1",
        yarnScale: 0.86,
        count: 2,
        defaultVisible: true,
        noteZh: "钩两个圆片分别缝合在飞行员头套左右耳侧",
        noteEn: "Crochet two matching plush discs and sew onto both sides of the hood",
        patternCn: [
          "R1: 6x",
          "R2: 6v"
        ].join("\n")
      },
      {
        id: "goggles",
        nameZh: "护目镜 ×2（雾蓝镜片 + 32咖啡镜框）",
        nameEn: "Aviator Goggles ×2 (Sky Lens + Cocoa Rim)",
        shortZh: "护目镜 ×2",
        shortEn: "Goggles",
        mount: "snowman-goggles",
        baseColor: "#7e9fb5",
        secondaryColor: "#5c4033",
        yarnScale: 0.62,
        count: 2,
        defaultVisible: true,
        noteZh: "原图起 4ch 倒二钩 2x, w, x, v（椭圆形 8 针），外圈换咖啡色包边并用 2ch 鼻梁连接两个镜片",
        noteEn: "Oval 8-st sky-blue lens (ch 4, 2sc, inc3, sc, inc) trimmed in cocoa & joined with 2 ch bridge",
        patternCn: [
          "R1: 环起 2x, w, x, v",
          "R2: 换色咖啡 2x, 3v, 2x, v"
        ].join("\n")
      },
      {
        id: "arms",
        nameZh: "雪人树枝小手 ×2（拆两股 · 32咖啡）",
        nameEn: "Twig Arms ×2 (2-Ply Split · Cocoa)",
        shortZh: "树枝手 ×2",
        shortEn: "Arms",
        mount: "snowman-arms",
        baseColor: "#5c4033",
        yarnScale: 0.56,
        count: 2,
        defaultVisible: true,
        noteZh: "原图：起6ch倒二钩2sl，(起4ch倒二钩3sl)，(起3ch倒二钩2sl)，剩余针目钩3sl，钩两只分叉小树枝",
        noteEn: "Ch 6, 2 sl st, (ch 4, 3 sl st), (ch 3, 2 sl st), 3 sl st down stem — make 2 twig arms",
        patternCn: [
          "@flat",
          "Row 1: 6ch",
          "Row 2: 2sl, 4ch, 3sl, 3ch, 2sl, 3sl"
        ].join("\n")
      }
    ]
  },
  {
    id: "twin-ear-bunny",
    nameZh: "双耳一体连钩小兔（多筒汇合 · 原创演示）",
    nameEn: "Twin-Ear Joined Bunny (Multi-Tube Join)",
    tagZh: "多筒连钩 · 零缝合双耳",
    tagEn: "Multi-Tube Pair-of-Pants Join",
    descriptionZh:
      "YarnLoom 原创多筒汇合拓扑演示：先独立钩出两只 12 针长兔耳，在汇合圈引拔相连成 24 针无缝一体大圆头，支持真实塞棉撑圆、穿针绣小叉叉嘴，以及在「揪线拉扯」模式直接揪起两只耳朵弹动！",
    descriptionEn:
      "Original multi-tube join demonstration: two 12-st bunny ears merge via slip-stitch into a 24-st continuous round head with stuffed XPBD fullness, embroidered cross-mouth, and live ear tugging.",
    mode: "round",
    baseColor: "#faf6ef",
    yarnStyle: "yu",
    physics: {
      yarnStyle: "yu",
      tension: 0.96,
      yarnPlumpness: 1.06,
      stuffing: 0.78,
      drawstring: 0,
      bendingStiffness: 0.50,
      strandCoupling: 0.58,
      bloTorque: 0.72,
      yarnElasticity: 0.54
    },
    patternCn: [
      "从耳朵钩起",
      "R1: 环起 6X",
      "R2: 6V",
      "R3-R7: 12X",
      "断线",
      "重复R1-R7，从第一个耳朵第一针引拔相连",
      "R8: 24X",
      "R9: 6(3X, V)",
      "R10: 6(2X, V, 2X)",
      "R11: 6(5X, V)",
      "R12-R16: 42X",
      "R17: 6(5X, A)",
      "R18: 18A",
      "塞棉",
      "R19: 6(X, A)",
      "R20: 6A"
    ].join("\n")
  },
  {
    id: "star-basket",
    nameZh: "五角星立体收纳筐（花样针簇 · 原创演示）",
    nameEn: "Five-Point Star Basket (Shells & Spikes)",
    tagZh: "花样针簇 · 下拉短针 · 二次补边",
    tagEn: "Star Shells · Spike Wall · Rim Trim",
    descriptionZh:
      "YarnLoom 原创立体花样收纳筐演示：8 锁针中空环起，通过同针目花样针簇 (F, 1ch, E, 1ch, F)、锁针洞 3F 与空两针 k2 自然长出五角星底座；R4 挑远离自己的半针 90° 立起星形直壁，R5–R8 短针/下拉短针交错织出竖纹肌理，双色奶油包边并在 R3 遗留外半针补钩一圈星形引拔！",
    descriptionEn:
      "Original 5-point star trinket basket: 8-ch open center ring, same-stitch star shells (F, 1ch, E, 1ch, F), chain-space 3F + k2 star valleys, 90-degree BLO vertical star walls, alternating spike-stitch woven texture, contrast cream rim, and secondary R3 FLO slip-stitch base trim.",
    mode: "round",
    baseColor: "#f2d58b",
    yarnStyle: "yu",
    physics: {
      yarnStyle: "yu",
      tension: 0.98,
      yarnPlumpness: 1.14,
      stuffing: 0,
      drawstring: 0,
      bendingStiffness: 0.88,
      strandCoupling: 0.50,
      bloTorque: 0.94,
      yarnElasticity: 0.28
    },
    patternCn: [
      "R1: 8ch引拔成环，环内钩15F",
      "R2: 5【Fv, (F, 1ch, E, 1ch, F), Fv】",
      "R3: 引拔过渡到第二针，【2F, 锁针洞3F, 1ch, E, 1ch, 锁针洞3F, 2F, k2】重复5次",
      "R4: 1ch翻转，远离自己的半针钩一圈x",
      "R5: (短针, 下拉短针) 循环",
      "R6: (下拉短针, 短针) 循环",
      "R7-8: 重复R5-6",
      "R9: 65X #faf3e3",
      "R10: 引拔一圈 #faf3e3",
      "在R3留下的半针钩一圈引拔"
    ].join("\n")
  },
  {
    id: "waffle-pouch",
    nameZh: "华夫格耳机束口包（真实图解 · 600 针）",
    nameEn: "Waffle Drawstring Pouch (Real Pattern)",
    tagZh: "外钩/内钩长针 · 束口褶皱",
    tagEn: "FPDC / BPDC Waffle + Drawstring",
    descriptionZh:
      "米白溯原羊毛线真实教程：R1–R4 长针 12 起平圆包底，R5 起墙，R6–R12 外钩/内钩长针交替形成凹凸华夫格，R13 穿双抽绳束口起褶，R14 短针收口。拉动右侧「束口抽绳」滑块可实时体验抽绳收紧起褶！",
    descriptionEn:
      "Real 14-round waffle earphone pouch: 12-DC flat circular base (R1–R4), raised FPDC & recessed BPDC waffle ribs (R6–R12), drawstring eyelets (R13) with live pleated cinching, and SC cuff (R14).",
    mode: "round",
    baseColor: "#faf3e3",
    yarnStyle: "yo",
    physics: {
      yarnStyle: "yo",
      tension: 1.0,
      yarnPlumpness: 1.12,
      stuffing: 0.62,
      drawstring: 0.72,
      bendingStiffness: 0.48,
      strandCoupling: 0.56,
      bloTorque: 0.72
    },
    patternCn: [
      "R1: 环起 12F",
      "R2: 12FV",
      "R3: (F, FV)*12",
      "R4: (2F, FV)*12",
      "R5: 48F",
      "R6: (外F, 2F)*16",
      "R7: (F, 2内F)*16",
      "R8: (外F, 2F)*16",
      "R9: (F, 2内F)*16",
      "R10: (外F, 2F)*16",
      "R11: (F, 2内F)*16",
      "R12: (外F, 2F)*16",
      "R13: 48F [抽绳]",
      "R14: 48X"
    ].join("\n")
  },
  {
    id: "disc-7x-8r",
    nameZh: "7X 起针圆片 · 8 圈（252 针）",
    nameEn: "7-sc Flat Disc · 8 Rounds",
    tagZh: "十字短针平铺基准",
    tagEn: "YU Flat Benchmark",
    descriptionZh:
      "十字短针（YU）单针较窄硬（宽≈0.90高），每圈 +7 针且偶数圈错开加针，8 圈自然挺括平整；一键切普通短针（YO）则会开始起波浪。",
    descriptionEn:
      "Staggered 7-sc Yarn-Under disc (~0.90 aspect) settles dead-flat; switch to Yarn-Over (YO) to observe natural waving.",
    mode: "round",
    baseColor: "#e5841d",
    yarnStyle: "yu",
    physics: {
      yarnStyle: "yu",
      tension: 1.0,
      yarnPlumpness: 1.06,
      stuffing: 0,
      drawstring: 0,
      bendingStiffness: 0.58,
      strandCoupling: 0.62,
      bloTorque: 0.72
    },
    patternCn: buildRoundDiscPattern(7, 8)
  },
  {
    id: "disc-6x-8r",
    nameZh: "6X 起针圆片 · 8 圈（216 针）",
    nameEn: "6-sc Disc · 8 Rounds",
    tagZh: "YU 微兜碗 · YO 刚好平",
    tagEn: "YU Cups · YO Flat",
    descriptionZh:
      "同样 6X 错开加针钩 8 圈：用紧致的十字短针（YU）外圈周长偏短，真实受力向上兜成浅碗；切普通短针（YO）反而刚好摊平。",
    descriptionEn:
      "Staggered 6-sc over 8 rounds: tight YU X-stitches curl into a shallow bowl, while wider YO V-stitches settle flat.",
    mode: "round",
    baseColor: "#e5841d",
    yarnStyle: "yu",
    physics: {
      yarnStyle: "yu",
      tension: 1.0,
      yarnPlumpness: 1.06,
      stuffing: 0,
      drawstring: 0,
      bendingStiffness: 0.58,
      strandCoupling: 0.62,
      bloTorque: 0.72
    },
    patternCn: buildRoundDiscPattern(6, 8)
  },
  {
    id: "disc-8x-8r",
    nameZh: "8X 起针圆片 · 8 圈（288 针）",
    nameEn: "8-sc Disc · 8 Rounds",
    tagZh: "外圈挤推自然起浪",
    tagEn: "Capsule Crowding Wave",
    descriptionZh:
      "每圈 +8 针超过平面周长极限，1D 线段胶囊碰撞把多余的圆毛线挤出平面，外圈自然起浪。",
    descriptionEn:
      "+8 sts/round exceeds Euclidean circumference; 1D capsule crowding pushes the rim into organic 3D waves.",
    mode: "round",
    baseColor: "#e5841d",
    yarnStyle: "yu",
    physics: {
      yarnStyle: "yu",
      tension: 1.0,
      yarnPlumpness: 1.08,
      stuffing: 0,
      drawstring: 0,
      bendingStiffness: 0.50,
      strandCoupling: 0.62,
      bloTorque: 0.72
    },
    patternCn: buildRoundDiscPattern(8, 8)
  },
  {
    id: "amigurumi-ball",
    nameZh: "经典玩偶圆球",
    nameEn: "Amigurumi Sphere",
    tagZh: "正曲率 · 闭合球体",
    tagEn: "Closed Plushie Sphere",
    descriptionZh: "经典 6 针环起 10 圈闭合玩偶头，体验体积饱满撑型与线间张力传导。",
    descriptionEn: "Classic 6-stitch amigurumi head with volumetric fullness and inter-yarn tension coupling.",
    mode: "round",
    baseColor: "#b85337",
    yarnStyle: "yu",
    physics: {
      yarnStyle: "yu",
      tension: 0.96,
      yarnPlumpness: 1.08,
      stuffing: 0.72,
      drawstring: 0,
      bendingStiffness: 0.46,
      strandCoupling: 0.58,
      bloTorque: 0.7
    },
    patternCn: [
      "R1: 环起 6X",
      "R2: 6V",
      "R3: (X, V)*6",
      "R4: (2X, V)*6",
      "R5: 24X",
      "R6: 24X",
      "R7: 24X",
      "R8: (2X, A)*6",
      "R9: (X, A)*6",
      "R10: 6A"
    ].join("\n")
  },
  {
    id: "blo-basket",
    nameZh: "BLO 折角收纳小碗",
    nameEn: "BLO Ridge Basket",
    tagZh: "后半针 90° 折角",
    tagEn: "BLO 90° Crease Wall",
    descriptionZh: "第 5 圈使用 [BLO] 只钩后半针，偏心弯矩让平圆碗底干脆折出 90 度直壁。",
    descriptionEn: "Round 5 works Back-Loop-Only [BLO], generating an off-center crease hinge lifting the flat base vertically.",
    mode: "round",
    baseColor: "#5f7f64",
    yarnStyle: "yu",
    physics: {
      yarnStyle: "yu",
      tension: 0.96,
      yarnPlumpness: 1.12,
      stuffing: 0.12,
      drawstring: 0,
      bendingStiffness: 0.66,
      strandCoupling: 0.54,
      bloTorque: 0.92
    },
    patternCn: [
      "R1: 环起 7X",
      "R2: 7V",
      "R3: (X, V)*7",
      "R4: (2X, V)*7",
      "R5: 28X [BLO]",
      "R6: 28X",
      "R7: 28X",
      "R8: 28X #f1e8d6",
      "R9: 28X #f1e8d6"
    ].join("\n")
  },
  {
    id: "ruffle-flower",
    nameZh: "双曲波浪小花",
    nameEn: "Hyperbolic Ruffle",
    tagZh: "长针密集加针波浪",
    tagEn: "DC Hyperbolic Ruffles",
    descriptionZh: "密集加针搭配中长针（T）与长针加针（FV），线径胶囊挤推自然绽出立体波浪花瓣。",
    descriptionEn: "Rapid HDC/DC increases buckle into dramatic organic ruffles via 1D capsule crowding.",
    mode: "round",
    baseColor: "#b7747d",
    yarnStyle: "yo",
    physics: {
      yarnStyle: "yo",
      tension: 1.0,
      yarnPlumpness: 1.18,
      stuffing: 0,
      drawstring: 0,
      bendingStiffness: 0.34,
      strandCoupling: 0.54,
      bloTorque: 0.5
    },
    patternCn: [
      "R1: 环起 6X #c78b3b",
      "R2: 6V #c78b3b",
      "R3: 12V #b7747d",
      "R4: (T, FV)*12 #b7747d",
      "R5: (F, FV)*18 #f1e8d6"
    ].join("\n")
  },
  {
    id: "flat-swatch",
    nameZh: "往返片钩肌理样片",
    nameEn: "Turned Flat Swatch",
    tagZh: "片钩翻面 · 奇偶往返",
    tagEn: "Flat Rows · Turning Chains",
    descriptionZh: "演示片钩模式：自下而上奇偶行交替翻面（右→左、左→右），混织短针、中长针与长针。",
    descriptionEn: "Flat back-and-forth swatch with alternating row directions, turning chains, and mixed stitch bands.",
    mode: "flat",
    baseColor: "#f1e8d6",
    yarnStyle: "yo",
    physics: {
      yarnStyle: "yo",
      tension: 1.0,
      yarnPlumpness: 1.06,
      stuffing: 0,
      drawstring: 0,
      bendingStiffness: 0.62,
      strandCoupling: 0.54,
      bloTorque: 0.5
    },
    patternCn: [
      "@flat",
      "Row 1: 12CH #f1e8d6",
      "Row 2: 1CH, 12X #f1e8d6",
      "Row 3: 1CH, 12X #5f7f64",
      "Row 4: 2CH, 12T #5f7f64",
      "Row 5: 3CH, 12F #c78b3b",
      "Row 6: 1CH, 12X #f1e8d6",
      "Row 7: 1CH, 12X #b85337"
    ].join("\n")
  }
];
