# YarnLoom · Cloud & Multi-Device Handoff

> Last verified checkpoint: **2026-12-25 (v2 Physics & High-Detail 3D Yarn Milestone)** — `tsc --noEmit` (exit 0), `vitest run` (**15/15 files, 82/82 tests passing in ~3.6s on Apple M5**), `vite build` (exit 0).

## 1. What Is Built & Verified

- **Core Compiler & Stitch Provenance (`src/core/`)**
  - Bilingual CN/US/UK parser, stitch count linter, repeat compressor, and exact global `charStart..charEnd` provenance on every `StitchOp` / `StitchNode` (`tests/parser-translator.test.ts`, `tests/stitch-provenance.test.ts`).
- **Unified Worm-Swarm Collision Substrate (`src/physics/cloth-world.ts`)**
  - `VoxelSDF`: lazy-cached 3D trilinearly-interpolated Signed Distance Field over any host cloth shell (C1-smooth normals, O(1) lookup, eliminates triangle-seam snapping).
  - `SpatialParticleGrid`: O(N) uniform 3D spatial hash grid for multi-layer particle/strand separation.
  - `computePartYarnSlab(yarnScale, yarnPlumpness)` & `computeSoftLayerContact(rParent, rChild, softNesting = 0.26)`: universal yarn-weight-driven thickness & soft-wool-nesting contact formula (26% fiber compression eliminates bloated air walls without clipping).
- **Inter-Yarn Coupled XPBD Physics (`src/physics/`)**
  - `solver.ts`: XPBD continuous-strand crochet solver + viscous micro-tremor convergence sleep (`converged` locks cleanly in <1s, eliminating scarf twitching).
  - `collision-shell.ts`, `hood-coupling.ts`, `scarf-arms-physics.ts`: smooth open-front hood coupling, 3-band neck scarf & forked twig arms, all hugging snugly via soft-wool nesting.
- **High-Detail 3D Yarn Renderer & Surface Craft (`src/render/`)**
  - **Default `3D 立体毛线` (`yarn`)**: upgraded smooth **12-sided circular yarn tubes** (`stitch-geometry.ts`, single `InstancedMesh` draw call per archetype) + Retina DPR 2.0 + `2048×2048` soft shadow map + Yellow-Halo normal clamping.
  - **Dynamic Yarn-Thickness Surface Craft (`surface-craft.ts`)**: stitch-hole embroidery and powdery blush decals dynamically seat onto `hostSlabRadius` (no floating wire arches under the nose at any yarn weight).
  - **Flush Sewn Accessories (`snowman-assembly.ts`)**: zero fake inner cotton spheres inside flat 2-round earmuffs; zeroed `z = 0` bases seated smoothly via `VoxelSDF`.
  - **1D Red-Core + Yellow-Halo Inspector (`skeleton`)** and **Watertight Cloth Shell Lab (`knit-mesh`, `solid-knit-cloth.ts`)** with T-junction zipper sealing and `triToNodeId` stitch picking.
- **Studio UX (`src/main.ts`, `src/render/scene3d.ts`)**
  - Full-stage 3D viewport, unified left written pattern + flat-only JIS 2D chart, bidirectional 3D ⇄ pattern stitch pinpointing, C4D 3-axis XYZ `TransformControls`, long-press/right-click context menu, and gizmo-free Solo Pattern Inspection mode.

---

## 2. Planned Next Milestones

1. **Interactive General Scarf / Ribbon / Belt Wrapping**:
   - Allow users on any doll (no reference photo needed) to draw/select a wrap ring path on the host `VoxelSDF`, pick a knot template (crossover, slip knot, bow, double wrap) + knot side, or drag ribbon tails interactively while XPBD + gravity + `VoxelSDF` settle the final draped shape based on actual written pattern stitch count.
2. **Per-Part Yarn Weight Selector & Adaptive Quality LOD**:
   - Expose per-part yarn weight presets (`2-ply split`, `4-ply milk cotton`, `5-ply cotton`, `chunky chenille`, `lace`) driving `computePartYarnSlab` live, plus Desktop High-Detail (`12-14` radial segs, `2048` shadows) vs Mobile Lightweight (`8` radial segs, `1024` shadows) quality toggle.
3. **Tapestry / Inline Multi-Color Crochet**:
   - Per-stitch inline color runs (`蓝2X, 绿6X, 黄11X`) + 3D single-stitch color paintbrush that auto-generates color-run written patterns.
4. **General Multi-Part Doll Composer (`+ Add Part`)**:
   - Universal mount modes (`Sewn Flush`, `Wrap / Ring`, `Cap / Drape`) for arbitrary multi-part amigurumi & garments.

---

## 3. Design Constraints

- **100% Doll-Agnostic Physics**: never hardcode doll-specific coordinates inside generic physics, SDF, or collision modules.
- **Zero Emojis in UI**: maintain the warm tactile Yarn Atelier visual system (`#f7f3ec` linen, `#b85337` terracotta, `#3f6b56` sage).
- **License**: GNU AGPL-3.0-only (see `LICENSE`).
