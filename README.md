# blood-gltf-viewer

100% pure-Blood, zero-FFI, zero-`unsafe`, zero-WASM-import **glTF 2.0 / GLB viewer** powered by a pure-Blood CPU PBR software rasterizer (`render/`) and a thin browser host (`web/`).

**Live demo (GitHub Pages):** https://ton14.github.io/blood-gltf-viewer/ (drag & drop any `.glb` or `.gltf` + `.bin`/textures)

Built on:
- [`TON14/blood-gltf`](https://github.com/TON14/blood-gltf) `v0.6.0` (with built-in pure-Blood [`TON14/blood-meshopt`](https://github.com/TON14/blood-meshopt) `v0.1.0` decompression)
- Blood `0.0.25` first-party `math` and `image` packages

## Workspace Layout

- `render/` (package `gltf_render`, `caps: []`, no `test_caps`): CPU PBR rasterizer (perspective camera, near-plane clipping, backface culling, negative-scale winding, z-buffer, bilinear/nearest sampling, `KHR_texture_transform` incl. `texCoord` override, normal mapping with mirrored-scale & cotangent-frame handedness, Cook-Torrance GGX metallic-roughness + AO + emissive + hemisphere/environment bounce + ACES filmic tone map, `OPAQUE`/`MASK`/`BLEND` linear-space compositing, skinning, keyframe animations, `KHR_node_visibility` subtree propagation, `BSVN` v1 packed-scene zero-copy atlas rendering, PNG export).
- `web/` (package `gltf-web-viewer`, `caps: []`): `wasm32-unknown-unknown --emit cdylib --export-memory` module (**0 imports**) + minimal HTML/JS `<canvas>` UI (drag-and-drop `.glb` or multi-file `.gltf` + `.bin` + textures, orbit/zoom, play/pause animation, `PBR ↔ Unlit` toggle, resolution selector, live stats).

*(Native `desktop/` host via `pkg/ui` + `pkg/ui.app` is deferred to a separate milestone.)*

## Build, Test & Run Locally

```sh
blood check
blood lint
blood test
blood build gltf-web-viewer --target wasm32-unknown-unknown --emit cdylib --release --opt z -o web/gltf_web_viewer.wasm
python3 -m http.server 8765 --directory web
# open http://127.0.0.1:8765/ (or ?demo=relative/path.glb)
```

## Verification (`v0.1.0`)

### Blender 5.1.2 Headless Visual Oracle (`320×240`, release CPU)

| Model | Silhouette IoU vs Blender | BBox err | Pixels (Blood / Blender) | Render Time (CPU) |
|---|---:|---:|---:|---:|
| `BoxTextured.glb` | **0.9999** | **0 px** | `33,760 / 33,760` | **6.59 ms** |
| `Duck.glb` | **0.9997** | **0 px** | `18,462 / 18,460` | **4.43 ms** |
| `DamagedHelmet.glb` (5× 2K PBR) | **0.9995** | **0 px** | `17,254 / 17,252` | **26.54 ms** |
| `CesiumMan.glb` (`t = 0.0`) | **0.9964** | **0 px** | `1,928 / 1,927` | **1.20 ms** |
| `CesiumMan.glb` (`t = 0.5`) | **0.9177** | **4 px** | `2,057 / 2,112` | **1.36 ms** |
| `BrainStem/glTF-Meshopt/BrainStem.gltf` (61.7k tris, vs uncompressed Blender) | **0.9825** | **0 px** | `4,951 / 5,007` | **7.92 ms** |
| `CesiumMan` motion (`t0` vs `t1`) | Blood **0.4438** vs Blender **0.4399** | — | — | — |

### Browser (`gltf_web_viewer.wasm`, `398.7 KB` gzip, **0 imports**, zero console errors)

- `DamagedHelmet.glb` (`480×360` PBR): **45.4 ms (22 fps)**, Unlit: **17.2 ms (58 fps)**
- `CesiumMan.glb` (`480×360` skinned + animated): **8.2–9.1 ms (110–122 fps)**, `25.1 MB WASM`

### Quality & Scope

- `blood check`: 0 errors | `blood lint` (`{"lexicon": true}`): 0 findings | `blood test`: **12 / 12 PASS** (hermetic, `caps: []`)
- **Known limits (honest scope):**
  - CPU software rasterizer targets typical interactive scenes at `320×240`–`800×600`; multi-million-triangle 4K/60 FPS requires a future thin hardware GPU backend.
  - `KHR_draco_mesh_compression`, `KHR_texture_basisu` (KTX2), `KHR_lights_punctual` shading, `EXT_texture_webp`, morph target weights, IBL `.hdr` environments, and `Lines`/`Points` primitives are not yet implemented.
  - `web/` keeps no global mutable state or `unsafe`, so assets exceeding the `16 MiB` initial packed buffer retry once on load and unpack geometry headers per frame while sampling the RGBA8 texture atlas zero-copy in place.

## License

MIT
