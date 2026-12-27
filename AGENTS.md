# blood-gltf-viewer

Pure-Blood glTF 2.0 / GLB viewer workspace (`render/` = `gltf_render`, `web/` = `gltf-web-viewer`).
Both packages keep `caps: []`, zero FFI, zero `unsafe`, and zero WASM imports.

## Checks

- `blood check && blood lint && blood test`
- `blood build gltf-web-viewer --target wasm32-unknown-unknown --emit cdylib --release --opt z -o web/gltf_web_viewer.wasm`
