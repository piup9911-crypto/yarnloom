import { describe, expect, it } from "vitest";
import { parsePattern } from "../src/core/parser";
import { formatOpsCompact, translatePattern } from "../src/core/translator";

describe("Multi-notation crochet parser & translator", () => {
  it("parses Chinese shorthand with nested repeats, BLO modifiers, and colors", () => {
    const input = [
      "R1: 环起 6X #c78b3b",
      "R2: 6V",
      "R3: (X, V)*6",
      "R4: (2X, V)*6 [BLO] #5f7f64"
    ].join("\n");

    const res = parsePattern(input, "cn", "#b85337");
    expect(res.mode).toBe("round");
    expect(res.rounds).toHaveLength(4);
    expect(res.rounds[0].outCount).toBe(6);
    expect(res.rounds[0].color).toBe("#c78b3b");
    expect(res.rounds[1].inCount).toBe(6);
    expect(res.rounds[1].outCount).toBe(12);
    expect(res.rounds[2].outCount).toBe(18);
    expect(res.rounds[3].outCount).toBe(24);
    expect(res.rounds[3].defaultLoopMod).toBe("blo");
    expect(res.rounds[3].ops.every((o) => o.loopMod === "blo")).toBe(true);
    expect(res.rounds[3].color).toBe("#5f7f64");
  });

  it("distinguishes US dc (Tall F) vs UK dc (Short X) accurately", () => {
    const usRes = parsePattern("R1: 6 sc\nR2: 6 dc", "us");
    expect(usRes.rounds[0].ops[0].code).toBe("X");
    expect(usRes.rounds[1].ops[0].code).toBe("F");

    const ukRes = parsePattern("R1: 6 dc\nR2: 6 tr", "uk");
    expect(ukRes.rounds[0].ops[0].code).toBe("X");
    expect(ukRes.rounds[1].ops[0].code).toBe("F");
  });

  it("detects flat construction mode and turning chains cleanly", () => {
    const flat = parsePattern(
      "@flat\nRow 1: 10CH\nRow 2: 1CH, 10X\nRow 3: 3CH, 10F",
      "cn"
    );
    expect(flat.mode).toBe("flat");
    expect(flat.rounds).toHaveLength(3);
    expect(flat.rounds[1].turningChains).toBe(1);
    expect(flat.rounds[1].outCount).toBe(10);
    expect(flat.rounds[2].turningChains).toBe(3);
    expect(flat.rounds[2].ops[0].code).toBe("F");
  });

  it("round-trips lossless CN -> US -> UK -> CN translation with compact repeat grouping", () => {
    const src = "R1: 6X\nR2: 6V\nR3: (X, V)*6\nR4: (2X, V)*6 [BLO]\nR5: 24F";
    const cn1 = parsePattern(src, "cn", "#b85337");
    const usText = translatePattern(cn1.rounds, "us", "#b85337");
    expect(usText).toContain("(sc, inc) x 6");
    expect(usText).toContain("[BLO]");
    expect(usText).toContain("24 dc");

    const usParsed = parsePattern(usText, "us", "#b85337");
    const ukText = translatePattern(usParsed.rounds, "uk", "#b85337");
    expect(ukText).toContain("(dc, inc) x 6");
    expect(ukText).toContain("24 tr");

    const ukParsed = parsePattern(ukText, "uk", "#b85337");
    const cnBack = parsePattern(translatePattern(ukParsed.rounds, "cn", "#b85337"), "cn", "#b85337");

    expect(cnBack.rounds.map((r) => r.outCount)).toEqual(cn1.rounds.map((r) => r.outCount));
    expect(cnBack.rounds[4].ops[0].code).toBe("F");
    expect(formatOpsCompact(cnBack.rounds[2].ops, "cn")).toBe("(X, V)*6");
  });
});
