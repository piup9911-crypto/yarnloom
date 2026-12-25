# YarnLoom · 织光

**Bilingual 3D Crochet Physics Simulator & Interactive Pattern Studio**  
纯前端离线 · 中/美/英三语图解编译器 · 红芯黄壳防穿模 XPBD 3D 物理引擎 · JIS 标准日式 2D 符号图

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](./LICENSE)

---

## Core Capabilities

1. **Multi-Notation Crochet Compiler, Linter & Stitch Provenance (`src/core/`)**
   - Native support for **Chinese shorthand** (`R1: 环起 6X`, `6V`, `(X, V)*6`, `T/F/E/A/W/M/BLO/FLO`, hex & named yarn colors), **US**, and **UK** crochet terminology.
   - Real-time stitch count linting (`consumed vs produced` per round/row) + lossless `CN ⇄ US ⇄ UK` translation with automatic repeat compression.
   - Exact source-offset provenance on every stitch node for **bidirectional 3D ⇄ Written Pattern pinpointing** (click any stitch on the 3D model to locate and highlight its exact instruction in the written pattern, or click the text to focus the 3D stitch).
   - Supports both **In-the-Round** (magic ring / spiral / joined / open turned hoods) and **Flat Turned Rows** (`@flat`, with JIS 2D symbol chart tab).

2. **Generic Multi-Layer XPBD Physics & Red-Core / Yellow-Halo Thickness Law (`src/physics/`)**
   - Dedicated **Web Worker** solver running off the main thread for responsive 60 FPS interaction.
   - **Continuous-strand tension transfer**, anisotropic course/post stiffness, `[BLO]`/`[FLO]` hinge crease torque, volumetric stuffing fullness, and direct interactive **Tug Yarn** pulling.
   - **Generic Multi-Layer Triangulated `CollisionShell`** (`src/physics/collision-shell.ts`): 100% doll-agnostic outward-displaced triangle skin with spatial Y-slice indexing and exact closest-point-on-triangle projection (`~0.05 ms/query`).
   - **Red-Core + Yellow-Halo Thickness Law** (`src/render/knit-surface-mesh.ts` + `src/physics/hood-coupling.ts` + `src/physics/scarf-arms-physics.ts`): every yarn layer carries an explicit half-thickness `R_slab` (`LayerThicknessProfile`); inter-layer red-core separation satisfies `dist >= R_A + R_B - pressEps`, and Mode B 3D yarn normal extents are mathematically clamped `<= R_slab` for zero inter-layer clipping.
   - **XPBD Forked Twig Arms & Knitted Neck Scarf**: real multi-node Cosserat/XPBD accessories layered over body + hood with 3-height vertical band clearance and zero penetration.

3. **3D Stitch Renderer, Assembly & Surface Craft (`src/render/`)**
   - Procedural 4-ply twisted yarn Albedo, Bump, Normal, and matte Roughness textures (zero external asset downloads).
   - **Mode B (3D Instanced Yarn, Yellow-Halo Clamped)**: switch between **Yarn-Under (YU · 十字 X 短针)** and **Yarn-Over (YO · 标准 V 短针)**, plus `HDC` / `DC` / `TR` posts, top braids, and wrong-side ridges.
   - **Mode A (Continuous Knit-Surface Mesh, `src/render/knit-surface-mesh.ts`)**: watertight 1-stitch-per-tile `[0,1]×[0,1]` UV quad mesh with high-relief procedural normal/bump/AO maps, vertex colors, blush tinting, and `triToNodeId` raycast stitch picking.
   - **Mode C (1D Red-Core + Translucent Yellow-Halo Skeleton)**: full-assembly 1D capsule wireframe & thickness envelope inspection across body and all accessories.
   - **C4D-Style Direct Part Editing & Solo Inspection**: click-to-select bilateral symmetric parts with 3-axis XYZ `TransformControls` (`W`/`E`/`R`/`P`), long-press / right-click context menu, gizmo-free Solo Pattern Inspection mode, real stitch-hole embroidery, and 3D powdery blush painting.

4. **Authentic JIS 2D Symbol Chart (`src/chart2d/`)**
   - Available for flat crochet pieces (`@flat`), rising bottom-to-top with alternating `←` (RS) and `→` (WS) directional arrows and one-click watermark-free **SVG Chart** and **3D PNG Snapshot** export.

---

## Local Development

```bash
npm install
npm run dev       # Start local studio at http://127.0.0.1:5178
npm test          # Run Vitest unit & physics invariant suite (77 tests)
npm run build     # Type-check & build static production bundle (dist/)
```

---

## Continuation & Roadmap

See [`HANDOFF.md`](./HANDOFF.md) for current milestone status and the exact next steps for continuing development in the cloud.

---

## License

Copyright (C) 2026 piup9911-crypto

This program is free software: you can redistribute it and/or modify it under the terms of the **GNU Affero General Public License v3.0** as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

See [`LICENSE`](./LICENSE) for the full license text.
