# YarnLoom · Cloud Continuation Handoff

> Last verified checkpoint: **2026-12-25** — `tsc --noEmit` (exit 0), `vitest run` (**13/13 files, 77/77 tests passing**), `vite build` (exit 0).

## 1. What Is Already Built & Verified

- **Core Compiler & Stitch Provenance (`src/core/`)**
  - Bilingual CN/US/UK parser, stitch count linter, repeat compressor, and exact global `charStart..charEnd` provenance on every `StitchOp` / `StitchNode` (`tests/parser.test.ts`, `tests/stitch-provenance.test.ts`).
- **Generic Multi-Layer Physics (`src/physics/`)**
  - `solver.ts`: XPBD continuous-strand crochet solver + `getHoodClearance()` backed by `computeLayerThicknessProfile` + `minLayerSeparation`.
  - `collision-shell.ts`: 100% doll-agnostic multi-layer outward-displaced triangulated shell with Y-slice CSR grid & Ericson closest-point-on-triangle (`tests/collision-shell.test.ts`).
  - `hood-coupling.ts`: Coupled open-seam turned hood with Newton's 3rd Law head squeeze, aligned `R1..R5` crown (zero angular inversions, `|windingTurns| === 1`, symmetric face opening), and strict `minLayerSeparation(R_body, R_hood)` clearance.
  - `scarf-arms-physics.ts`: XPBD forked twig arms + 24-node striped collar & draped scarf tails with 3-height vertical band clearance (`~103ms` warm, zero penetration, `tests/scarf-arms-physics.test.ts`).
- **Red-Core + Yellow-Halo Thickness Law & Mode A / B / C Engines (`src/render/`)**
  - `knit-surface-mesh.ts` (`tests/knit-surface-mesh.test.ts`, 9/9 tests):
    - `computeLayerThicknessProfile(yarnPlumpness)` (`body`, `hood`, `scarf`, `earmuff`, `goggle`, `nose`, `arm`)
    - `clampStitchNormalScale(targetSlabRadius, measuredOuter)` & `minLayerSeparation(rA, rB, pressEps)`
    - `createKnitStitchTextures(yarnStyle)` (cached 256×256 procedural 4-ply `yu`/`yo` albedo, bump, Sobel normal, roughness maps; Node-test safe)
    - `buildContinuousKnitSurface(opts)` (generic 1-stitch-per-tile `[0,1]×[0,1]` UV quad mesh with vertex colors, blush tinting, highlight, strain, and `mesh.userData.triToNodeId` raycast picking)
    - `buildYellowHaloShellMesh(...)` (translucent `#f2b824` thickness envelope) & `buildScarfKnitBandMesh(...)`
  - `snowman-assembly.ts` (`tests/snowman.test.ts`, `tests/symmetry.test.ts`):
    - Mode B (`"yarn"`): all instanced 3D stitch normal extents clamped `<= R_slab + 1e-4`.
    - Mode A (`"knit-mesh"`): continuous knit surfaces + striped scarf band with `triToNodeId` stitch picking.
    - Mode C (`"skeleton"`): Red-Core `#d9483b` 1D wireframes + non-blocking translucent `#f2b824` Yellow Halo shells (`showYellowHalo`).
    - Bilateral `:L`/`:R` symmetry, 3-axis XYZ Euler transforms, surface-craft embroidery & blush (`src/render/surface-craft.ts`, `tests/surface-craft.test.ts`).
- **Studio UI & Viewport (`src/render/scene3d.ts`, `src/main.ts`, `src/styles/studio.css`, `src/i18n/strings.ts`)**
  - Full-stage 3D viewport, unified left pattern panel (JIS 2D chart only for `@flat`), bidirectional 3D ⇄ Written Pattern stitch pinpointing, C4D `TransformControls`, long-press/right-click context menu, and gizmo-free Solo Pattern Inspection mode.

---

## 2. Immediate Next Step (1-Step Finish for Mode A / B / C Live Switcher)

The core engines in `src/render/knit-surface-mesh.ts` and `src/render/snowman-assembly.ts` are **already complete and tested**. Only the UI + body-renderer wiring remains:

1. **`src/core/types.ts` / `src/render/scene3d.ts`**:
   - Extend `RenderViewStyle` to include `"knit-mesh"` alongside `"yarn"`, `"strain"`, `"skeleton"`, `"follow"`.
   - In **Mode B (`"yarn"`)**: clamp body stitch `tmpN` length using `computeClampedNormalScale` / `clampStitchNormalScale(profile.body, measured.outer)` so body stitches stay strictly `<= profile.body` inside Body's Yellow Halo.
   - In **Mode A (`"knit-mesh"`)**: render the body mesh with `buildContinuousKnitSurface(...)` (passing live `blushTintMap`, `selectedRound`, `selectedStitchIndex`, `yarnStyle`, `slabRadius: profile.body`, `surfaceOffset: 0.85 * profile.body`), wire raycast `hit.faceIndex -> mesh.userData.triToNodeId[hit.faceIndex]` into stitch picking, and pass `{ renderMode: "knit-mesh", yarnPlumpness, selectedStitch }` into `buildSnowmanAssemblySceneGroup(...)`.
   - In **Mode C (`"skeleton"`)**: render body Red-Core 1D wireframes + `buildYellowHaloShellMesh(graph, positions, profile.body)` (`raycast = () => {}`) alongside `{ renderMode: "skeleton", showYellowHalo: true, yarnPlumpness }` for accessories.
   - Dispose all Mode A knit meshes and Yellow Halo meshes cleanly in `rebuild()` and `dispose()` (zero WebGL leaks).
2. **`src/main.ts`, `src/i18n/strings.ts`, `src/styles/studio.css`**:
   - Add a crisp one-click style switcher card for **Mode A (`连续针织贴图` / `Knit Mesh`)** next to **Mode B (`3D 立体毛线 · 黄壳限厚` / `3D Yarn (Clamped)`)** and **Mode C (`红芯黄壳线网` / `Red-Core + Halo`)**.
   - Keep zero emojis in all UI labels/HTML/CSS.
3. **Verify**:
   - Run `npm run typecheck`, `npm test`, and `npm run build`.

---

## 3. Planned Next Milestones (Backlog)

1. **Tapestry / Inline Multi-Color Crochet**:
   - Per-stitch inline color runs (e.g., `蓝2X, 绿6X, 黄11X`) in `parser.ts` + interactive 3D single-stitch color paintbrush that auto-generates color-run written patterns.
2. **General Multi-Part Doll Assembly**:
   - Move beyond the snowman physics testbench to a fully generic `+ Add Part` composer supporting 3 universal mount modes: `Free / Bilateral Symmetry`, `Wrap / Ring` (any target round for scarves, belts, headbands), and `Cap / Drape` (any round range for hats, hoods, vests).

---

## 4. Design Constraints

- **100% Doll-Agnostic Physics**: never hardcode snowman/head/belly/neck coordinates inside generic physics or collision modules.
- **Zero Emojis in UI**: maintain the warm tactile Yarn Atelier visual system (`#f7f3ec` linen, `#b85337` terracotta, `#3f6b56` sage).
- **Zero External Runtime Assets**: all yarn/knit textures remain procedurally generated offline.
