import { formatStitchCode } from "./stitches";
import type { NotationSystem, ParsedLine, StitchOp } from "./types";

function formatRun(ops: StitchOp[], notation: NotationSystem): string {
  if (ops.length === 0) return "";
  const tokens: string[] = [];
  let i = 0;
  while (i < ops.length) {
    let j = i + 1;
    while (j < ops.length && ops[j].code === ops[i].code) j++;
    const count = j - i;
    const sym = formatStitchCode(ops[i].code, notation);
    if (count > 1) {
      tokens.push(notation === "cn" ? `${count}${sym}` : `${count} ${sym}`);
    } else {
      tokens.push(sym);
    }
    i = j;
  }
  return tokens.join(", ");
}

/**
 * Compresses periodic repeating motifs like `X, V, X, V, ...` -> `(X, V)*6`
 * so translated patterns stay idiomatic and readable for real crocheters.
 */
export function formatOpsCompact(ops: StitchOp[], notation: NotationSystem): string {
  const n = ops.length;
  if (n === 0) return "";

  // Check if entire round is a single repeated code
  if (ops.every((o) => o.code === ops[0].code)) {
    return formatRun(ops, notation);
  }

  // Try factoring clean periodic repeats (period 2..12 dividing n evenly with count >= 3)
  for (let period = 2; period <= Math.min(12, Math.floor(n / 3)); period++) {
    if (n % period !== 0) continue;
    const reps = n / period;
    let matches = true;
    for (let idx = period; idx < n; idx++) {
      if (ops[idx].code !== ops[idx % period].code) {
        matches = false;
        break;
      }
    }
    if (matches) {
      const motif = formatRun(ops.slice(0, period), notation);
      return notation === "cn" ? `(${motif})*${reps}` : `(${motif}) x ${reps}`;
    }
  }

  return formatRun(ops, notation);
}

export function translatePattern(
  rounds: ParsedLine[],
  targetNotation: NotationSystem,
  baseColor: string
): string {
  return rounds
    .map((rd, idx) => {
      const expr = formatOpsCompact(rd.ops, targetNotation);
      const loopTag =
        rd.defaultLoopMod === "blo"
          ? " [BLO]"
          : rd.defaultLoopMod === "flo"
          ? " [FLO]"
          : "";
      const prevColor = idx === 0 ? baseColor : rounds[idx - 1].color;
      const colorTag =
        rd.color.toLowerCase() !== prevColor.toLowerCase() ? ` ${rd.color}` : "";
      const turnPrefix =
        rd.turningChains > 0
          ? targetNotation === "cn"
            ? `${rd.turningChains}CH, `
            : `ch ${rd.turningChains}, `
          : "";
      const dsTag = rd.isDrawstringRound
        ? targetNotation === "cn"
          ? " [抽绳]"
          : " [drawstring]"
        : "";
      return `${rd.label}: ${turnPrefix}${expr}${loopTag}${dsTag}${colorTag}`;
    })
    .join("\n");
}
