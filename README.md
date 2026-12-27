# blood-gltf-viewer

100% pure-Blood, zero-FFI, zero-`unsafe`, zero-WASM-import **glTF 2.0 / GLB viewer** powered by a pure-Blood CPU PBR software rasterizer (`render/`) and a thin browser host (`web/`).

**Live demo (GitHub Pages):** https://ton14.github.io/blood-gltf-viewer/ (drag & drop any `.glb` or `.gltf` + `.bin`/textures)

Built on:
- [`TON14/blood-gltf`](https://github.com/TON14/blood-gltf) `v0.6.0` (with built-in pure-Blood [`TON14/blood-meshopt`](https://github.com/TON14/blood-meshopt) `v0.1.0` decompression)
- [`TON14/blood-hdr`](https://github.com/TON14/blood-hdr) `v0.1.0` (Radiance `.hdr` decoding + `SH9` diffuse irradiance + GGX prefiltered specular IBL)
- [`TON14/blood-ktx`](https://github.com/TON14/blood-ktx) `v0.2.0` (`KHR_texture_basisu` KTX2 `UASTC+Zstd` and `ETC1S/BasisLZ` decoding)
- Blood `0.0.25` first-party `math` and `image` packages

## Workspace Layout

- `render/` (package `gltf_render`, `caps: []`, no `test_caps`): CPU PBR rasterizer (perspective camera, near-plane clipping, backface culling, negative-scale winding, z-buffer, bilinear/nearest sampling, `KHR_texture_transform` incl. `texCoord` override, `KHR_texture_basisu` KTX2 decode with auto-mip atlas budgeting, normal mapping with mirrored-scale & cotangent-frame handedness, Cook-Torrance GGX metallic-roughness + AO + emissive + `BIBL` v1 `SH9` & trilinear GGX prefiltered HDR IBL + ACES filmic tone map, `OPAQUE`/`MASK`/`BLEND` linear-space compositing, skinning, keyframe animations, `KHR_node_visibility` subtree propagation, `BSVN` v1 packed-scene zero-copy atlas rendering, PNG export).
- `web/` (package `gltf-web-viewer`, `caps: []`): `wasm32-unknown-unknown --emit cdylib --export-memory` module (**0 imports**) + minimal HTML/JS `<canvas>` UI (drag-and-drop `.glb`, multi-file `.gltf` + `.bin` + `.ktx2`/textures, and `.hdr` IBL environments with `Clear IBL`, orbit/zoom, play/pause animation, `PBR ↔ Unlit` toggle, resolution selector, live stats, `?demo=` / `?env=` same-origin URL params).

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

## Verification (`v0.2.0`)

### Blender 5.1.2 Headless Visual Oracle (`320×240`, release CPU)

| Model | Silhouette IoU vs Blender | BBox err | Pixels (Blood / Blender) | Render Time (CPU) |
|---|---:|---:|---:|---:|
| `BoxTextured.glb` | **0.9999** | **0 px** | `33,760 / 33,760` | **6.2 ms** |
| `Duck.glb` | **0.9997** | **0 px** | `18,462 / 18,460` | **4.1 ms** |
| `DamagedHelmet.glb` (5× 2K PBR) | **0.9995** | **0 px** | `17,254 / 17,252` | **24.7 ms** |
| `DamagedHelmet.glb` + `hdr_sun_rle.hdr` (`env=0.25`, vs Cycles) | **0.9992** | **0 px** | `17,254 / 17,258` (`luma_r +0.7585`, `MAE 37.0`) | **29.6 ms** (+`23.1 ms` bake) |
| `AnisotropyBarnLamp` (`glTF-KTX-BasisU`, vs uncompressed ref) | **0.9994** | **0 px** | `10,611 / 10,613` (`tex 4/0`) | **13.4 ms** |
| `StainedGlassLamp` (`glTF-KTX-BasisU`, incl. `ETC1S RGBA dfd=60`) | **0.9797** | **0 px** | `8,797 / 8,854` (`tex 19/0`) | **14.5 ms** |
| `FlightHelmet` (`glTF-KTX-BasisU`, auto-mip `L0 204 MiB → L1 51 MiB`) | **0.9986** | **0 px** | `12,090 / 12,089` (`tex 15/0`) | **20.8 ms** |
| `CesiumMan.glb` (`t = 0.0`) | **0.9964** | **0 px** | `1,928 / 1,927` | **1.0 ms** |
| `CesiumMan.glb` (`t = 0.5`) | **0.9177** | **4 px** | `2,057 / 2,112` | **1.0 ms** |
| `BrainStem/glTF-Meshopt/BrainStem.gltf` (61.7k tris, vs uncompressed ref) | **0.9825** | **0 px** | `4,951 / 5,007` | **6.6 ms** |
| `CesiumMan` motion (`t0` vs `t1`) | Blood **0.4438** vs Blender **0.4399** | — | — | — |

### WASM Build (`gltf_web_viewer.wasm`, `1,260,836 B` raw / **`460,284 B` gzip**, **0 imports**)

- `viewer_bake_hdr` (`hdr_sun_rle.hdr` → `392,956 B` `BIBL` v1): **`39–41 ms`** in WASM (with `8 MP` / `~96 MiB` decode cap)
- `AnisotropyBarnLamp` (`glTF-KTX-BasisU`): pack `64.4 MiB`, render `6.6 ms` with IBL (`9.3 ms` without)
- `StainedGlassLamp` (`glTF-KTX-BasisU`): pack `75.5 MiB`, render `9.1 ms` with IBL (`13.3 ms` without)
- `FlightHelmet` (`glTF-KTX-BasisU`, auto-mip `L1`): pack `54.6 MiB`, render `19.6 ms` with IBL (`19.7 ms` without)
- `ChronographWatch` (`KHR_materials_transmission`) & `CarConcept` (`KHR_draco_mesh_compression`): fail loudly with unsupported required extension errors

### Quality & Scope

- `blood check`: 0 errors | `blood lint` (`{"lexicon": true}`): 0 findings | `blood test`: **15 / 15 PASS** (hermetic, `caps: []`) | Round-2 adversarial review: **`PASS`** (0 High, 0 Medium)
- **Known limits (honest scope):**
  - CPU software rasterizer targets typical interactive scenes at `320×240`–`800×600`; multi-million-triangle 4K/60 FPS requires a future thin hardware GPU backend.
  - `KHR_draco_mesh_compression`, `KHR_materials_transmission`, `KHR_materials_anisotropy`, `KHR_lights_punctual` shading, `EXT_texture_webp`, morph target weights, and `Lines`/`Points` primitives are not yet implemented.
  - Hard-coded studio directional key/fill lights currently remain layered on top of active IBL (`render/raster.blood`); calibrate `ibl_intensity` accordingly.
  - `web/` keeps no global mutable state or `unsafe`, so assets exceeding the `16 MiB` initial packed buffer retry once on load and unpack geometry headers per frame while sampling the RGBA8 texture atlas zero-copy in place.

## License

MIT
