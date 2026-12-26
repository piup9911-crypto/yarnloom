import { formatOpsCompact } from "../core/translator";
import type { LoopModifier, StitchCode, TopologyGraph } from "../core/types";

export interface ChartRenderOptions {
  activeRoundLimit: number;
  selectedRound: number;
  lang: "zh" | "en";
  showLegend?: boolean;
  /** "full" = traditional full flat/radial JIS chart (default for backwards compatibility); "layer" = amigurumi vertical silhouette + zoomed active-layer ring; "auto" = smart switch by 3D vs flat */
  mode?: "auto" | "full" | "layer";
}

export function shouldUseLayeredAmigurumiChart(graph: TopologyGraph): boolean {
  if (graph.mode !== "round") return false;
  const totalR = graph.roundRanges.length;
  if (totalR >= 11) return true;
  if (totalR >= 8) {
    let maxCnt = 0;
    for (let r = 0; r < totalR; r++) maxCnt = Math.max(maxCnt, graph.roundRanges[r].count);
    const lastCnt = graph.roundRanges[totalR - 1]?.count ?? 0;
    if (lastCnt < maxCnt * 0.72) return true;
  }
  return false;
}

interface Point2D {
  x: number;
  y: number;
}

function escapeXml(text: string): string {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function drawCrossGlyph(cx: number, cy: number, size: number, angleDeg: number): string {
  const s = size * 0.44;
  return `<g transform="translate(${cx.toFixed(1)},${cy.toFixed(1)}) rotate(${angleDeg.toFixed(1)})"><path d="M ${-s.toFixed(1)} ${-s.toFixed(1)} L ${s.toFixed(1)} ${s.toFixed(1)} M ${s.toFixed(1)} ${-s.toFixed(1)} L ${-s.toFixed(1)} ${s.toFixed(1)}" /></g>`;
}

/**
 * Draws a JIS crochet stitch symbol anchored between exact base point(s) on the
 * previous round/row and top head point(s) on the current round/row.
 *
 * - SC (X): authentic cross/plus
 * - INC (V / W): true branching legs fanning out from the exact shared parent socket
 * - DEC (A / M): true converging legs rising from adjacent parent sockets to one top lock
 * - HDC (T) / DC (F) / TR (E): T-bar stems with 0 / 1 / 2 diagonal cross-slashes
 * - BLO / FLO: authentic JIS curved arc under the stitch base
 */
function drawStemSymbol(
  base: Point2D,
  head: Point2D,
  code: StitchCode,
  loopMod: LoopModifier,
  isPartOfMulti = false
): string {
  const dx = head.x - base.x;
  const dy = head.y - base.y;
  const len = Math.hypot(dx, dy) || 1;
  const ux = dx / len;
  const uy = dy / len;
  // Perpendicular to stem
  const px = -uy;
  const py = ux;
  const angleDeg = (Math.atan2(dy, dx) * 180) / Math.PI + 90;

  const parts: string[] = [];

  // Optional JIS BLO/FLO crescent right above parent anchor
  if (loopMod !== "both" && !isPartOfMulti) {
    const mx = base.x + ux * (len * 0.16);
    const my = base.y + uy * (len * 0.16);
    const arcW = 4.2;
    const arcBend = loopMod === "blo" ? -3.0 : 3.0;
    const p1x = mx - px * arcW, p1y = my - py * arcW;
    const p2x = mx + px * arcW, p2y = my + py * arcW;
    const cpx = mx + ux * arcBend, cpy = my + uy * arcBend;
    parts.push(
      `<path d="M ${p1x.toFixed(1)} ${p1y.toFixed(1)} Q ${cpx.toFixed(1)} ${cpy.toFixed(1)} ${p2x.toFixed(1)} ${p2y.toFixed(1)}" stroke-width="1.2" />`
    );
  }

  if (code === "SL") {
    const cx = base.x + dx * 0.55;
    const cy = base.y + dy * 0.55;
    parts.push(`<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="2.7" fill="currentColor" stroke="none" />`);
    return parts.join("");
  }

  if (code === "CH") {
    const cx = base.x + dx * 0.5;
    const cy = base.y + dy * 0.5;
    parts.push(
      `<ellipse cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" rx="4.4" ry="2.5" transform="rotate(${(angleDeg - 90).toFixed(1)} ${cx.toFixed(1)} ${cy.toFixed(1)})" />`
    );
    return parts.join("");
  }

  if (code === "PUFF" || code === "PUFFA") {
    const sx = base.x + ux * 2.0;
    const sy = base.y + uy * 2.0;
    const ex = head.x - ux * 1.8;
    const ey = head.y - uy * 1.8;
    const mx = 0.5 * (sx + ex);
    const my = 0.5 * (sy + ey);
    const bulge = 4.6;
    parts.push(`<line x1="${sx.toFixed(1)}" y1="${sy.toFixed(1)}" x2="${ex.toFixed(1)}" y2="${ey.toFixed(1)}" />`);
    parts.push(
      `<path d="M ${sx.toFixed(1)} ${sy.toFixed(1)} Q ${(mx - px * bulge).toFixed(1)} ${(my - py * bulge).toFixed(1)} ${ex.toFixed(1)} ${ey.toFixed(1)}" />`
    );
    parts.push(
      `<path d="M ${sx.toFixed(1)} ${sy.toFixed(1)} Q ${(mx + px * bulge).toFixed(1)} ${(my + py * bulge).toFixed(1)} ${ex.toFixed(1)} ${ey.toFixed(1)}" />`
    );
    return parts.join("");
  }

  if (code === "X" || code === "V" || code === "W" || code === "A" || code === "M" || code === "SPK") {
    if (isPartOfMulti || code === "SPK") {
      // Branching/converging leg or elongated spike leg + cross on stem
      const sx = base.x + ux * 2.5;
      const sy = base.y + uy * 2.5;
      const ex = head.x - ux * 2.0;
      const ey = head.y - uy * 2.0;
      parts.push(`<line x1="${sx.toFixed(1)}" y1="${sy.toFixed(1)}" x2="${ex.toFixed(1)}" y2="${ey.toFixed(1)}" />`);
      const cx = base.x + dx * (code === "SPK" ? 0.68 : 0.58);
      const cy = base.y + dy * (code === "SPK" ? 0.68 : 0.58);
      parts.push(drawCrossGlyph(cx, cy, Math.min(8.5, len * 0.42), angleDeg));
    } else {
      const cx = base.x + dx * 0.52;
      const cy = base.y + dy * 0.52;
      parts.push(drawCrossGlyph(cx, cy, Math.min(10.5, len * 0.56), angleDeg));
    }
    return parts.join("");
  }

  // Tall stitches: T (0 slash), F (1 slash), E (2 slashes)
  const sx = base.x + ux * 2.2;
  const sy = base.y + uy * 2.2;
  const ex = head.x - ux * 1.6;
  const ey = head.y - uy * 1.6;
  parts.push(`<line x1="${sx.toFixed(1)}" y1="${sy.toFixed(1)}" x2="${ex.toFixed(1)}" y2="${ey.toFixed(1)}" />`);

  // Top horizontal T-cap
  const capHalf = isPartOfMulti ? 3.2 : 4.6;
  parts.push(
    `<line x1="${(ex - px * capHalf).toFixed(1)}" y1="${(ey - py * capHalf).toFixed(1)}" x2="${(ex + px * capHalf).toFixed(1)}" y2="${(ey + py * capHalf).toFixed(1)}" />`
  );

  const slashCount =
    code === "F" || code === "FV" || code === "FA" || code === "FPDC" || code === "BPDC"
      ? 1
      : code === "E" || code === "EV"
      ? 2
      : 0;

  // Authentic JIS curved post-hook at base for Front-Post (FPDC -> right hook) & Back-Post (BPDC -> left hook)
  if (code === "FPDC" || code === "BPDC") {
    const dir = code === "FPDC" ? 1 : -1;
    const hx = base.x + ux * 3.0;
    const hy = base.y + uy * 3.0;
    const p1x = hx + px * (dir * 3.8);
    const p1y = hy + py * (dir * 3.8);
    const cpx = hx + px * (dir * 5.2) - ux * 3.8;
    const cpy = hy + py * (dir * 5.2) - uy * 3.8;
    const p2x = hx - ux * 2.8;
    const p2y = hy - uy * 2.8;
    parts.push(
      `<path d="M ${p2x.toFixed(1)} ${p2y.toFixed(1)} Q ${cpx.toFixed(1)} ${cpy.toFixed(1)} ${p1x.toFixed(1)} ${p1y.toFixed(1)}" stroke-width="1.35" />`
    );
  }

  if (slashCount > 0) {
    const slashHalf = 3.8;
    const offsets = slashCount === 1 ? [0.52] : [0.42, 0.64];
    for (const t of offsets) {
      const mx = base.x + dx * t;
      const my = base.y + dy * t;
      const x1 = mx - px * slashHalf - ux * 1.4;
      const y1 = my - py * slashHalf - uy * 1.4;
      const x2 = mx + px * slashHalf + ux * 1.4;
      const y2 = my + py * slashHalf + uy * 1.4;
      parts.push(`<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" />`);
    }
  }

  return parts.join("");
}

/**
 * Generates an authentic JIS-standard 2D Japanese Crochet Symbol Chart SVG string:
 * - Round mode: Magic Ring (わ) center, counter-clockwise progression, turning chains & branching inc/dec
 * - Flat mode: Bottom-to-top alternating R->L (RS) and L->R (WS) rows with directional arrows
 */
export function generateJisChartSvg(graph: TopologyGraph, options: ChartRenderOptions): string {
  const limit = Math.max(1, Math.min(graph.roundRanges.length, options.activeRoundLimit));
  const showLegend = options.showLegend ?? true;

  if (graph.nodes.length === 0) {
    return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 560 560"></svg>`;
  }

  if (graph.mode === "flat") {
    return renderFlatJisSvg(graph, limit, options, showLegend);
  }

  const mode = options.mode ?? "full";
  if (mode === "layer" || (mode === "auto" && shouldUseLayeredAmigurumiChart(graph))) {
    return renderAmigurumiLayerFocusSvg(graph, limit, options, showLegend);
  }
  return renderRoundJisSvg(graph, limit, options, showLegend);
}

/**
 * Interactive Layer-by-Layer Amigurumi Chart for 3D Dolls / Hoods / Pouches:
 * - Left column: Vertical cross-section silhouette of every round R1..Rn (click any layer to focus & highlight in 3D!)
 * - Right canvas: Crystal-clear zoomed JIS symbol ring (or open turned arc for `翻转片钩` hoods!) showing ONLY
 *   the selected layer `Rn` hooking into its exact parent sockets on `Rn-1`!
 */
function renderAmigurumiLayerFocusSvg(
  graph: TopologyGraph,
  limit: number,
  options: ChartRenderOptions,
  showLegend: boolean
): string {
  const W = 740;
  const H = showLegend ? 548 : 504;
  const totalR = limit;
  const focusRound =
    options.selectedRound >= 0 && options.selectedRound < totalR ? options.selectedRound : 0;

  let maxCount = 6;
  let maxIdx = 0;
  for (let r = 0; r < totalR; r++) {
    if (graph.roundRanges[r].count > maxCount) {
      maxCount = graph.roundRanges[r].count;
      maxIdx = r;
    }
  }
  const lastCnt = graph.roundRanges[totalR - 1]?.count ?? 0;
  const isTopDown = totalR >= 10 && lastCnt <= maxCount * 0.5 && maxIdx > totalR * 0.45;
  const hasTurnedPartial = graph.rounds.some((rd) => rd.isTurnedPartial);

  const svgParts: string[] = [];

  // Background & divider between Silhouette Picker (left) and Zoomed Active Layer Ring (right)
  svgParts.push(`<rect x="0" y="0" width="${W}" height="${H}" fill="#fcfaf5" />`);
  svgParts.push(`<rect x="14" y="14" width="218" height="${H - (showLegend ? 62 : 28)}" rx="10" fill="#f5f0e6" stroke="#e4dccf" stroke-width="1" />`);
  svgParts.push(
    `<text x="123" y="34" text-anchor="middle" font-size="11.5" font-weight="600" fill="#5c5248" font-family="sans-serif">${
      options.lang === "zh" ? "纵剖分层（点选高亮该层）" : "Silhouette Layers (Click Layer)"
    }</text>`
  );

  // --- Left Zone: Vertical Cross-Section Silhouette ---
  const silTop = 46;
  const silBottom = H - (showLegend ? 60 : 26);
  const silH = Math.max(120, silBottom - silTop);
  const rowStep = silH / Math.max(1, totalR);
  const barH = Math.max(6, Math.min(18, rowStep - 2.4));
  const silCenterX = 124;
  const maxBarHalfW = 66;

  for (let r = 0; r < totalR; r++) {
    const rd = graph.rounds[r];
    const cnt = graph.roundRanges[r].count;
    const prevCnt = r > 0 ? graph.roundRanges[r - 1].count : 0;
    const displaySlot = isTopDown || hasTurnedPartial ? r : totalR - 1 - r;
    const cy = silTop + (displaySlot + 0.5) * rowStep;
    const halfW = Math.max(12, (cnt / maxCount) * maxBarHalfW);
    const isSel = r === focusRound;
    const isPickedIn3D = options.selectedRound === r;

    const deltaTag =
      r === 0
        ? ""
        : rd.isTurnedPartial
        ? "↩"
        : rd.defaultLoopMod === "flo"
        ? "外"
        : rd.defaultLoopMod === "blo"
        ? "内"
        : cnt > prevCnt
        ? "+"
        : cnt < prevCnt
        ? "−"
        : "";

    const fillCol = isSel ? "#c65d3d" : cnt > prevCnt ? "#e6d8c3" : cnt < prevCnt ? "#ded7cc" : "#ebe4d8";
    const strokeCol = isSel ? "#9c3e23" : "#cfc4b2";
    const labelCol = isSel ? "#b85337" : "#6f655c";

    svgParts.push(
      `<g data-round="${r}" style="cursor:pointer">
        <rect x="20" y="${(cy - rowStep * 0.5).toFixed(1)}" width="206" height="${rowStep.toFixed(1)}" fill="transparent" />
        <text x="26" y="${(cy + 3.5).toFixed(1)}" font-size="${totalR > 20 ? "9.5" : "10.5"}" font-weight="${
          isSel ? "700" : "500"
        }" fill="${labelCol}" font-family="monospace">${escapeXml(rd.label)}</text>
        <rect x="${(silCenterX - halfW).toFixed(1)}" y="${(cy - barH * 0.5).toFixed(1)}" width="${(
          halfW * 2
        ).toFixed(1)}" height="${barH.toFixed(1)}" rx="${(barH * 0.45).toFixed(1)}" fill="${fillCol}" stroke="${strokeCol}" stroke-width="${
          isSel ? "1.6" : "0.9"
        }" />
        ${
          deltaTag
            ? `<text x="${silCenterX}" y="${(cy + 3.2).toFixed(1)}" text-anchor="middle" font-size="8.5" font-weight="700" fill="${
                isSel ? "#fffaf2" : "#786c5f"
              }" font-family="sans-serif">${deltaTag}</text>`
            : ""
        }
        <text x="220" y="${(cy + 3.5).toFixed(1)}" text-anchor="end" font-size="${totalR > 20 ? "9.5" : "10.5"}" font-weight="${
          isSel ? "700" : "400"
        }" fill="${labelCol}" font-family="monospace">${cnt}</text>
        ${
          isPickedIn3D
            ? `<polygon points="227,${(cy - 4.5).toFixed(1)} 235,${cy.toFixed(1)} 227,${(cy + 4.5).toFixed(1)}" fill="#b85337" />`
            : ""
        }
      </g>`
    );
  }

  // --- Right Zone: Zoomed Active Layer JIS Ring / Open Turned Arc ---
  const ringCx = 492;
  const ringCy = 274;
  const outerR = 166;
  const innerR = 110;

  const rd = graph.rounds[focusRound];
  const curRange = graph.roundRanges[focusRound];
  const prevRange = focusRound > 0 ? graph.roundRanges[focusRound - 1] : null;
  const compactExpr = formatOpsCompact(rd.ops, options.lang === "zh" ? "cn" : "us");
  const modLabel =
    rd.defaultLoopMod === "flo"
      ? options.lang === "zh"
        ? " · 外半针 [FLO]"
        : " · FLO"
      : rd.defaultLoopMod === "blo"
      ? options.lang === "zh"
        ? " · 内半针 [BLO]"
        : " · BLO"
      : rd.isTurnedPartial
      ? options.lang === "zh"
        ? " · 翻转片钩（留露脸口）"
        : " · Turned Partial Row"
      : "";

  // Top Header Banner for Selected Layer
  svgParts.push(
    `<g>
      <rect x="252" y="14" width="474" height="52" rx="10" fill="#ffffff" stroke="#e4dccf" stroke-width="1" />
      <rect x="262" y="23" width="44" height="22" rx="6" fill="#b85337" />
      <text x="284" y="38" text-anchor="middle" font-size="12" font-weight="700" fill="#fffaf2" font-family="monospace">${escapeXml(
        rd.label
      )}</text>
      <text x="316" y="38" font-size="13" font-weight="700" fill="#2e2722" font-family="monospace">${escapeXml(
        compactExpr
      )}${escapeXml(modLabel)}</text>
      <text x="716" y="38" text-anchor="end" font-size="12" font-weight="600" fill="#b85337" font-family="sans-serif">${
        curRange.count
      } ${options.lang === "zh" ? "针" : "sts"}</text>
      <text x="316" y="56" font-size="10.8" fill="#7c7166" font-family="sans-serif">${
        focusRound === 0
          ? options.lang === "zh"
            ? "环形起针（わ） · 逆时针钩织 · 底部拉紧无洞"
            : "Magic Ring (わ) · Counter-clockwise · Pull tight"
          : options.lang === "zh"
          ? `内圈淡灰为上一层 ${graph.rounds[focusRound - 1].label}（${prevRange?.count ?? 0} 针），亮橙为当前层 ${rd.label} 对应针脚`
          : `Inner ghost: parent ${graph.rounds[focusRound - 1].label} (${prevRange?.count ?? 0} sts) · Highlighted: ${rd.label}`
      }</text>
    </g>`
  );

  // Detect whether this round is an open partial turned row (e.g. Hood R6..R12 leaving 4 unworked chin stitches)
  let firstPartialIdx = totalR;
  for (let r = 1; r < totalR; r++) {
    if (graph.rounds[r].isTurnedPartial) {
      firstPartialIdx = r;
      break;
    }
  }
  const isOpenArc = focusRound >= firstPartialIdx;
  const skippedCount =
    isOpenArc && prevRange && prevRange.count > rd.inCount ? prevRange.count - rd.inCount : 0;

  // Map angles: closed round = full 2π CCW from 12 o'clock; open turned arc = symmetric ~305° leaving bottom open!
  const arcSpan = isOpenArc ? Math.PI * 1.68 : Math.PI * 2;
  const angleFor = (idx: number, total: number, isPrevParent: boolean): number => {
    if (!isOpenArc) {
      return -Math.PI / 2 - ((idx + 0.5) / Math.max(1, total)) * Math.PI * 2;
    }
    if (isPrevParent && skippedCount > 0) {
      // Spread parent stitches around full circle with skipped stitches centered at the bottom (+PI/2)
      const startA = Math.PI / 2 + ((skippedCount / total) * Math.PI);
      const activeSpan = Math.PI * 2 * (1 - skippedCount / total);
      if (idx < rd.inCount) {
        return startA + ((idx + 0.5) / Math.max(1, rd.inCount)) * activeSpan;
      }
      const skipIdx = idx - rd.inCount;
      const skipStart = Math.PI / 2 - ((skippedCount / total) * Math.PI);
      return skipStart + ((skipIdx + 0.5) / Math.max(1, skippedCount)) * (Math.PI * 2 - activeSpan);
    }
    const startA = Math.PI / 2 + (Math.PI * 2 - arcSpan) * 0.5;
    return startA + ((idx + 0.5) / Math.max(1, total)) * arcSpan;
  };

  // Guide rings (outer active layer + inner parent socket reference)
  if (!isOpenArc) {
    svgParts.push(
      `<circle cx="${ringCx}" cy="${ringCy}" r="${outerR}" fill="none" stroke="#e4b5a5" stroke-width="1.3" stroke-dasharray="4 3" />`
    );
    if (focusRound > 0) {
      svgParts.push(
        `<circle cx="${ringCx}" cy="${ringCy}" r="${innerR}" fill="none" stroke="#d9d0c1" stroke-width="1.2" stroke-dasharray="3 3" />`
      );
    }
  } else {
    // Open arc guides for turned partial rows
    const aStart = Math.PI / 2 + (Math.PI * 2 - arcSpan) * 0.5;
    const aEnd = aStart + arcSpan;
    const arcPath = (rad: number) => {
      const x1 = ringCx + Math.cos(aStart) * rad, y1 = ringCy + Math.sin(aStart) * rad;
      const x2 = ringCx + Math.cos(aEnd) * rad, y2 = ringCy + Math.sin(aEnd) * rad;
      return `M ${x1.toFixed(1)} ${y1.toFixed(1)} A ${rad} ${rad} 0 1 1 ${x2.toFixed(1)} ${y2.toFixed(1)}`;
    };
    svgParts.push(`<path d="${arcPath(outerR)}" fill="none" stroke="#e4b5a5" stroke-width="1.4" stroke-dasharray="4 3" />`);
    svgParts.push(`<path d="${arcPath(innerR)}" fill="none" stroke="#d9d0c1" stroke-width="1.2" stroke-dasharray="3 3" />`);
    svgParts.push(
      `<text x="${ringCx}" y="${ringCy + innerR + 36}" text-anchor="middle" font-size="11" font-weight="600" fill="#a8743e" font-family="sans-serif">${
        options.lang === "zh"
          ? skippedCount > 0
            ? `开口留空 ${skippedCount} 针（露脸窗口 · 非闭合）`
            : "翻转片钩开口边（露脸窗口 · 非闭合）"
          : "Open Front Edge (Unclosed Face Window)"
      }</text>`
    );
  }

  // Compute exact 2D coordinates of parent ring sockets & active ring heads
  const parentPts = new Map<number, Point2D>();
  if (focusRound === 0) {
    // Authentic Magic Ring center
    svgParts.push(
      `<g stroke="#6f655c" fill="none">
        <circle cx="${ringCx}" cy="${ringCy}" r="34" stroke-width="2" />
        <circle cx="${ringCx}" cy="${ringCy}" r="28" stroke-width="1.1" stroke-dasharray="4 3" />
        <text x="${ringCx}" y="${ringCy + 7}" text-anchor="middle" font-size="20" font-weight="600" fill="#5c534a" stroke="none" font-family="serif">わ</text>
      </g>`
    );
  } else if (prevRange) {
    for (let k = 0; k < prevRange.count; k++) {
      const pid = prevRange.start + k;
      const a = angleFor(k, prevRange.count, true);
      const pt = { x: ringCx + Math.cos(a) * innerR, y: ringCy + Math.sin(a) * innerR };
      parentPts.set(pid, pt);
      const isSkipped = isOpenArc && skippedCount > 0 && k >= rd.inCount;
      svgParts.push(
        `<circle cx="${pt.x.toFixed(1)}" cy="${pt.y.toFixed(1)}" r="${isSkipped ? "3.2" : "3.6"}" fill="${
          isSkipped ? "#f5e3cc" : "#dfd6c7"
        }" stroke="${isSkipped ? "#b88248" : "#9c9184"}" stroke-width="1.1" ${
          isSkipped ? 'stroke-dasharray="2 1.5"' : ""
        } />`
      );
      if (prevRange.count <= 30 || k % 3 === 0) {
        const lx = ringCx + Math.cos(a) * (innerR - 14);
        const ly = ringCy + Math.sin(a) * (innerR - 14) + 3;
        svgParts.push(
          `<text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="middle" font-size="8.5" fill="#9a8f82" font-family="monospace">${
            k + 1
          }</text>`
        );
      }
    }
    // Center round badge inside inner ring
    svgParts.push(
      `<g>
        <text x="${ringCx}" y="${ringCy - 6}" text-anchor="middle" font-size="22" font-weight="700" fill="#b85337" font-family="monospace">${escapeXml(
          rd.label
        )}</text>
        <text x="${ringCx}" y="${ringCy + 14}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#6f655c" font-family="sans-serif">${
          curRange.count
        } ${options.lang === "zh" ? "针" : "sts"}</text>
        <text x="${ringCx}" y="${ringCy + 31}" text-anchor="middle" font-size="10" fill="#9a8f82" font-family="sans-serif">${
          options.lang === "zh" ? `基准：${graph.rounds[focusRound - 1].label}` : `On ${graph.rounds[focusRound - 1].label}`
        }</text>
      </g>`
    );
  }

  // Draw highlighted active-layer JIS stitch symbols!
  const activeElems: string[] = [];
  const labelEvery = curRange.count <= 18 ? 1 : curRange.count <= 30 ? 2 : 3;
  for (let k = 0; k < curRange.count; k++) {
    const id = curRange.start + k;
    const nd = graph.nodes[id];
    const a = angleFor(k, curRange.count, false);
    const head: Point2D = { x: ringCx + Math.cos(a) * outerR, y: ringCy + Math.sin(a) * outerR };

    if (focusRound === 0) {
      const base: Point2D = { x: ringCx + Math.cos(a) * 40, y: ringCy + Math.sin(a) * 40 };
      activeElems.push(drawStemSymbol(base, head, nd.code, nd.loopMod, false));
    } else if (nd.parents.length > 1) {
      for (const pid of nd.parents) {
        const bp = parentPts.get(pid);
        if (bp) activeElems.push(drawStemSymbol(bp, head, nd.code, nd.loopMod, true));
      }
    } else if (nd.parents.length === 1) {
      const bp = parentPts.get(nd.parents[0]);
      if (bp) activeElems.push(drawStemSymbol(bp, head, nd.code, nd.loopMod, nd.siblingCount > 1));
    }

    // Outer stitch index numbers + Start Stitch marker (#1)
    if (k === 0 || (k + 1) % labelEvery === 0) {
      const lx = ringCx + Math.cos(a) * (outerR + 18);
      const ly = ringCy + Math.sin(a) * (outerR + 18) + 3.5;
      svgParts.push(
        `<text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="middle" font-size="${
          k === 0 ? "10.5" : "9"
        }" font-weight="${k === 0 ? "700" : "500"}" fill="${k === 0 ? "#b85337" : "#7c7166"}" font-family="monospace">${
          k === 0 ? "①" : k + 1
        }</text>`
      );
    }
  }

  svgParts.push(
    `<g stroke="#b85337" color="#b85337" stroke-width="2.0" stroke-linecap="round" stroke-linejoin="round" fill="none">${activeElems.join(
      ""
    )}</g>`
  );

  const legendSvg = showLegend ? buildLegendStrip(16, H - 44, W - 32, options.lang) : "";

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}">
    ${svgParts.join("\n")}
    ${legendSvg}
  </svg>`;
}

function renderRoundJisSvg(
  graph: TopologyGraph,
  limit: number,
  options: ChartRenderOptions,
  showLegend: boolean
): string {
  const ringRadii: number[] = [];
  const innerR = 26;
  let rAcc = innerR;

  // Compute radial ring layout proportional to each round's average stitch height
  const rawSteps: number[] = [];
  for (let r = 0; r < limit; r++) {
    const { start, count } = graph.roundRanges[r];
    let avgH = 1.0;
    if (count > 0) {
      let sum = 0;
      for (let k = 0; k < count; k++) sum += graph.nodes[start + k].height;
      avgH = sum / count;
    }
    rawSteps.push(Math.max(0.95, avgH));
  }
  const totalUnits = rawSteps.reduce((a, b) => a + b, 0);
  const maxOuter = 212;
  const pxPerUnit = Math.min(28, (maxOuter - innerR) / Math.max(1, totalUnits));

  for (let r = 0; r < limit; r++) {
    rAcc += rawSteps[r] * pxPerUnit;
    ringRadii.push(rAcc);
  }

  // Precompute exact 2D head positions for every stitch (counter-clockwise from 12 o'clock!)
  const nodePos: Point2D[] = new Array(graph.nodes.length);
  for (let r = 0; r < limit; r++) {
    const { start, count } = graph.roundRanges[r];
    const radius = ringRadii[r];
    for (let k = 0; k < count; k++) {
      // Counter-clockwise starting just left of 12 o'clock (-PI/2 - delta) matching authentic JIS charts
      const angle = -Math.PI / 2 - ((k + 0.5) / Math.max(1, count)) * Math.PI * 2;
      nodePos[start + k] = {
        x: Math.cos(angle) * radius,
        y: Math.sin(angle) * radius
      };
    }
  }

  const layers: string[] = [];

  // Subtle concentric guide rings
  for (let r = 0; r < limit; r++) {
    const rad = ringRadii[r];
    const isSel = options.selectedRound === r;
    layers.push(
      `<circle cx="0" cy="0" r="${rad.toFixed(1)}" fill="none" stroke="${
        isSel ? "#b85337" : "#dfd7c8"
      }" stroke-width="${isSel ? 1.5 : 0.85}" ${isSel ? "" : 'stroke-dasharray="2.5 3"'} />`
    );
  }

  // Authentic Magic Ring center with Japanese character わ
  layers.push(
    `<g class="jis-magic-ring" stroke="#6f655c" fill="none">
      <circle cx="0" cy="0" r="${(innerR - 4).toFixed(1)}" stroke-width="1.5" />
      <circle cx="0" cy="0" r="${(innerR - 7.5).toFixed(1)}" stroke-width="0.9" stroke-dasharray="3 2.5" />
      <text x="0" y="4.5" text-anchor="middle" font-size="12" font-weight="600" fill="#5c534a" stroke="none" font-family="serif">わ</text>
    </g>`
  );

  // Counter-clockwise direction indicator arc at top-left
  layers.push(
    `<g stroke="#8a7f74" fill="none" stroke-width="1.2">
      <path d="M -14 -${(ringRadii[limit - 1] + 15).toFixed(1)} A ${(ringRadii[limit - 1] + 15).toFixed(1)} ${(ringRadii[limit - 1] + 15).toFixed(1)} 0 0 0 -42 -${(ringRadii[limit - 1] + 10).toFixed(1)}" />
      <path d="M -38 -${(ringRadii[limit - 1] + 14).toFixed(1)} L -43 -${(ringRadii[limit - 1] + 10).toFixed(1)} L -37 -${(ringRadii[limit - 1] + 6).toFixed(1)}" />
    </g>`
  );

  // Draw stitches grouped by round & op (so V/W branch from exact parent & A/M converge at exact head!)
  for (let r = 0; r < limit; r++) {
    const rd = graph.rounds[r];
    const { start, count } = graph.roundRanges[r];
    const isSel = options.selectedRound === r;
    const isDim = options.selectedRound >= 0 && !isSel;
    const strokeCol = isSel ? "#b85337" : rd.color;
    const innerRingR = r === 0 ? innerR - 4 : ringRadii[r - 1];
    const outerRingR = ringRadii[r];

    const roundElems: string[] = [];

    // Round index badge along 12 o'clock axis + starting turning chain oval
    const badgeY = -(innerRingR + outerRingR) * 0.5 + 3.5;
    roundElems.push(
      `<text x="9" y="${badgeY.toFixed(1)}" font-size="9.5" font-family="monospace" font-weight="${
        isSel ? "700" : "600"
      }" fill="${isSel ? "#b85337" : "#7d7268"}" stroke="none">${r + 1}</text>`
    );

    // Turning chain oval right on the start axis
    const chY = -(innerRingR + outerRingR) * 0.5;
    roundElems.push(
      `<ellipse cx="0" cy="${chY.toFixed(1)}" rx="2.1" ry="3.4" fill="#fcfaf5" stroke="${strokeCol}" stroke-width="1.15" />`
    );

    // Group sibling nodes by opIndex so V/W/FV fan cleanly from their shared parent
    let k = 0;
    while (k < count) {
      const nd = graph.nodes[start + k];
      const sibCount = nd.siblingCount;
      const headNodes = [];
      for (let s = 0; s < sibCount && k + s < count; s++) {
        headNodes.push(graph.nodes[start + k + s]);
      }

      if (nd.parents.length === 0) {
        // Round 1 anchored directly on the magic ring circumference
        for (const hn of headNodes) {
          const head = nodePos[hn.id];
          const ang = Math.atan2(head.y, head.x);
          const base = { x: Math.cos(ang) * (innerR - 4), y: Math.sin(ang) * (innerR - 4) };
          roundElems.push(drawStemSymbol(base, head, hn.code, hn.loopMod, false));
        }
      } else if (headNodes.length > 1) {
        // Increase (V / W / TV / FV / EV): multiple symbols branching from ONE shared parent socket!
        const parentPt = nodePos[nd.parents[0]];
        for (const hn of headNodes) {
          roundElems.push(drawStemSymbol(parentPt, nodePos[hn.id], hn.code, hn.loopMod, true));
        }
      } else if (nd.parents.length > 1) {
        // Decrease (A / M / TA / FA): multiple legs rising from adjacent parents to ONE top vertex!
        const headPt = nodePos[nd.id];
        for (const pid of nd.parents) {
          roundElems.push(drawStemSymbol(nodePos[pid], headPt, nd.code, nd.loopMod, true));
        }
        // Top join cap locking the decrease together
        roundElems.push(
          `<circle cx="${headPt.x.toFixed(1)}" cy="${headPt.y.toFixed(1)}" r="1.9" fill="${strokeCol}" stroke="none" />`
        );
      } else {
        // Single 1-to-1 stitch
        roundElems.push(
          drawStemSymbol(nodePos[nd.parents[0]], nodePos[nd.id], nd.code, nd.loopMod, false)
        );
      }

      k += headNodes.length;
    }

    layers.push(
      `<g data-round="${r}" style="cursor:pointer" opacity="${isDim ? "0.24" : "1"}" color="${strokeCol}" stroke="${strokeCol}" stroke-width="${
        isSel ? "2.0" : "1.45"
      }" stroke-linecap="round" stroke-linejoin="round" fill="none">${roundElems.join("")}</g>`
    );
  }

  const legendH = showLegend ? 46 : 0;
  const viewH = 520 + legendH;
  const legendSvg = showLegend ? buildLegendStrip(-250, 258, 500, options.lang) : "";

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="-260 -260 520 ${viewH}">
    <rect x="-260" y="-260" width="520" height="${viewH}" fill="#fcfaf5" />
    ${layers.join("\n")}
    ${legendSvg}
  </svg>`;
}

function renderFlatJisSvg(
  graph: TopologyGraph,
  limit: number,
  options: ChartRenderOptions,
  showLegend: boolean
): string {
  let maxCols = 1;
  for (let r = 0; r < limit; r++) {
    maxCols = Math.max(maxCols, graph.roundRanges[r].count);
  }

  const colStep = Math.min(34, 420 / Math.max(1, maxCols));
  const rowStepBase = 34;

  // Compute row Y baselines from bottom to top (standard JIS flat reading order!)
  const rowY: number[] = [];
  let yCursor = 0;
  for (let r = 0; r < limit; r++) {
    const { start, count } = graph.roundRanges[r];
    let avgH = 1;
    if (count > 0) {
      let s = 0;
      for (let k = 0; k < count; k++) s += graph.nodes[start + k].height;
      avgH = s / count;
    }
    if (r > 0) yCursor -= Math.max(28, avgH * rowStepBase);
    rowY.push(yCursor);
  }

  const topY = rowY[limit - 1] - 48;
  const bottomY = 48;
  const width = Math.max(480, maxCols * colStep + 140);
  const halfW = width * 0.5;

  // Precompute stitch coordinates
  const nodePos: Point2D[] = new Array(graph.nodes.length);
  for (let r = 0; r < limit; r++) {
    const { start, count } = graph.roundRanges[r];
    const rowW = (count - 1) * colStep;
    const dir = count > 0 ? graph.nodes[start].rowDirection : 1;
    for (let k = 0; k < count; k++) {
      // RS (even index 0,2..): right-to-left; WS (odd index 1,3..): left-to-right
      const x = dir === 1 ? rowW * 0.5 - k * colStep : -rowW * 0.5 + k * colStep;
      nodePos[start + k] = { x, y: rowY[r] };
    }
  }

  const layers: string[] = [];

  for (let r = 0; r < limit; r++) {
    const rd = graph.rounds[r];
    const { start, count } = graph.roundRanges[r];
    if (count === 0) continue;
    const isSel = options.selectedRound === r;
    const isDim = options.selectedRound >= 0 && !isSel;
    const strokeCol = isSel ? "#b85337" : rd.color;
    const dir = graph.nodes[start].rowDirection;

    const elems: string[] = [];
    const y = rowY[r];
    const rowHalfW = ((count - 1) * colStep) * 0.5;

    // Subtle baseline
    elems.push(
      `<line x1="${(-rowHalfW - 18).toFixed(1)}" y1="${y.toFixed(1)}" x2="${(rowHalfW + 18).toFixed(
        1
      )}" y2="${y.toFixed(1)}" stroke="${isSel ? "#b85337" : "#e5ddd0"}" stroke-width="${
        isSel ? 1.2 : 0.8
      }" stroke-dasharray="3 3" />`
    );

    // Row number + directional arrow on the starting side
    const labelX = dir === 1 ? rowHalfW + 34 : -rowHalfW - 34;
    const arrowText = dir === 1 ? `← ${r + 1}` : `${r + 1} →`;
    elems.push(
      `<text x="${labelX.toFixed(1)}" y="${(y + 4).toFixed(1)}" text-anchor="middle" font-size="11" font-family="monospace" font-weight="${
        isSel ? "700" : "600"
      }" fill="${isSel ? "#b85337" : "#7d7268"}" stroke="none">${escapeXml(arrowText)}</text>`
    );

    // Turning chains stacked vertically on the row-start edge
    if (rd.turningChains > 0 && r > 0) {
      const chX = dir === 1 ? rowHalfW + 14 : -rowHalfW - 14;
      const prevY = rowY[r - 1];
      for (let c = 0; c < rd.turningChains; c++) {
        const t = (c + 0.5) / rd.turningChains;
        const cy = prevY + (y - prevY) * t;
        elems.push(
          `<ellipse cx="${chX.toFixed(1)}" cy="${cy.toFixed(1)}" rx="2.4" ry="4.0" fill="#fcfaf5" stroke="${strokeCol}" stroke-width="1.2" />`
        );
      }
    }

    for (let k = 0; k < count; k++) {
      const nd = graph.nodes[start + k];
      const head = nodePos[nd.id];
      if (nd.parents.length === 0) {
        const base = { x: head.x, y: head.y + 16 };
        elems.push(drawStemSymbol(base, head, nd.code, nd.loopMod, false));
      } else if (nd.parents.length > 1) {
        for (const pid of nd.parents) {
          elems.push(drawStemSymbol(nodePos[pid], head, nd.code, nd.loopMod, true));
        }
      } else {
        elems.push(drawStemSymbol(nodePos[nd.parents[0]], head, nd.code, nd.loopMod, nd.siblingCount > 1));
      }
    }

    layers.push(
      `<g data-round="${r}" style="cursor:pointer" opacity="${isDim ? "0.24" : "1"}" color="${strokeCol}" stroke="${strokeCol}" stroke-width="${
        isSel ? "2.1" : "1.5"
      }" stroke-linecap="round" stroke-linejoin="round" fill="none">${elems.join("")}</g>`
    );
  }

  const legendH = showLegend ? 48 : 0;
  const totalH = bottomY - topY + legendH;
  const legendSvg = showLegend ? buildLegendStrip(-halfW + 12, bottomY - 4, width - 24, options.lang) : "";

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="${(-halfW).toFixed(1)} ${topY.toFixed(
    1
  )} ${width.toFixed(1)} ${totalH.toFixed(1)}">
    <rect x="${(-halfW).toFixed(1)}" y="${topY.toFixed(1)}" width="${width.toFixed(1)}" height="${totalH.toFixed(
    1
  )}" fill="#fcfaf5" />
    ${layers.join("\n")}
    ${legendSvg}
  </svg>`;
}

function buildLegendStrip(x: number, y: number, w: number, lang: "zh" | "en"): string {
    const items =
    lang === "zh"
      ? [
          { label: "× 短针", sym: "x" },
          { label: "T 中长", sym: "t" },
          { label: "Ŧ 长针", sym: "f" },
          { label: "Ŧ↪ 外钩", sym: "fpdc" },
          { label: "Ŧ↩ 内钩", sym: "bpdc" },
          { label: "わ 环起", sym: "mr" }
        ]
      : [
          { label: "× sc", sym: "x" },
          { label: "T hdc", sym: "t" },
          { label: "Ŧ dc", sym: "f" },
          { label: "Ŧ↪ fpdc", sym: "fpdc" },
          { label: "Ŧ↩ bpdc", sym: "bpdc" },
          { label: "わ MR", sym: "mr" }
        ];

  const step = w / items.length;
  const entries = items
    .map((it, idx) => {
      const cx = x + step * (idx + 0.5);
      return `<text x="${cx.toFixed(1)}" y="${(y + 24).toFixed(
        1
      )}" text-anchor="middle" font-size="10.5" font-family="sans-serif" fill="#6f655c">${escapeXml(
        it.label
      )}</text>`;
    })
    .join("");

  return `<g>
    <line x1="${x.toFixed(1)}" y1="${(y + 4).toFixed(1)}" x2="${(x + w).toFixed(1)}" y2="${(
    y + 4
  ).toFixed(1)}" stroke="#dfd7c8" stroke-width="1" />
    ${entries}
  </g>`;
}
