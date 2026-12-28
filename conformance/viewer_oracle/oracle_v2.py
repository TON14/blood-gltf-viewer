#!/usr/bin/env python3
"""Extended Blender 5.1.2 visual oracle (v2) for blood-gltf-viewer (KTX2 + HDR IBL).

Cases:
  1. anisotropy_barn_lamp_ktx  -- KTX2 BasisU model (falls back to glTF/ if Blender lacks KHR_texture_basisu)
  2. stained_glass_lamp_ktx    -- KTX2 BasisU model (falls back to glTF/ if Blender lacks KHR_texture_basisu)
  3. flight_helmet_ktx         -- KTX2 BasisU model (falls back to glTF/ if Blender lacks KHR_texture_basisu)
  4. damaged_helmet_hdr        -- DamagedHelmet.glb lit by equirectangular HDR world env via Cycles CPU

If --hdr-dir is omitted, hdr_sun_rle.hdr is generated deterministically in Python using the
exact Radiance RGBE formula from blood-hdr's oracle.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import oracle  # noqa: E402


def write_rgbe_raw(path: str, rgb: np.ndarray, rle: bool = True) -> None:
    """Writes float32 RGB (H, W, 3) to Radiance .hdr (new-style RLE or flat)."""
    h, w, _ = rgb.shape
    c = np.maximum(rgb, 0.0)
    maxc = c.max(axis=2)
    rgbe = np.zeros((h, w, 4), dtype=np.uint8)
    nz = maxc >= 1e-32
    m, e = np.frexp(maxc[nz])
    scale = (m * 256.0) / maxc[nz]
    rgbe[nz, 0] = np.clip(c[nz, 0] * scale, 0, 255).astype(np.uint8)
    rgbe[nz, 1] = np.clip(c[nz, 1] * scale, 0, 255).astype(np.uint8)
    rgbe[nz, 2] = np.clip(c[nz, 2] * scale, 0, 255).astype(np.uint8)
    rgbe[nz, 3] = np.clip(e + 128, 0, 255).astype(np.uint8)
    with open(path, "wb") as f:
        f.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n")
        f.write(f"-Y {h} +X {w}\n".encode("ascii"))
        if not rle or w < 8 or w > 0x7FFF:
            f.write(rgbe.tobytes())
        else:
            for y in range(h):
                f.write(bytes([2, 2, (w >> 8) & 0xFF, w & 0xFF]))
                for ch in range(4):
                    row = rgbe[y, :, ch]
                    i = 0
                    while i < w:
                        j = i + 1
                        while j < w and j - i < 127 and row[j] == row[i]:
                            j += 1
                        if j - i >= 4:
                            f.write(bytes([128 + (j - i), int(row[i])]))
                            i = j
                        else:
                            k = i
                            while k < w and k - i < 128:
                                r2 = k + 1
                                while r2 < w and r2 - k < 4 and row[r2] == row[k]:
                                    r2 += 1
                                if r2 - k >= 4:
                                    break
                                k += 1
                            if k == i:
                                k = min(i + 1, w)
                            f.write(bytes([k - i]))
                            f.write(row[i:k].tobytes())
                            i = k


def generate_hdr_sun_rle(out_path: str) -> str:
    """Deterministically synthesizes hdr_sun_rle.hdr (32x64 float32 gradient + sun spot)."""
    h, w = 32, 64
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / w
    v = yy / h
    grad = np.zeros((h, w, 3), dtype=np.float32)
    grad[:, :, 0] = 0.05 + 2.5 * u
    grad[:, :, 1] = 0.08 + 1.8 * (1.0 - v)
    grad[:, :, 2] = 0.25 + 4.0 * ((1.0 - v) ** 2)
    sun = np.exp(-((u - 0.3) ** 2 + (v - 0.25) ** 2) / 0.002) * 120.0
    grad[:, :, 0] += sun * 1.0
    grad[:, :, 1] += sun * 0.92
    grad[:, :, 2] += sun * 0.75
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    write_rgbe_raw(out_path, grad, rle=True)
    return out_path


def resolve_env_hdr(hdr_dir: str, work_dir: str) -> str:
    if hdr_dir:
        p = os.path.join(hdr_dir, "hdr_sun_rle.hdr")
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing hdr_sun_rle.hdr in --hdr-dir: {hdr_dir}")
        return os.path.abspath(p)
    return generate_hdr_sun_rle(os.path.join(work_dir, "hdr_sun_rle.hdr"))


def build_case_specs_v2(models_dir: str, env_hdr_path: str) -> list[dict]:
    m = models_dir
    return [
        {
            "id": "anisotropy_barn_lamp_ktx",
            "path": os.path.join(m, "AnisotropyBarnLamp", "glTF-KTX-BasisU", "AnisotropyBarnLamp.gltf"),
            "ref_path": os.path.join(m, "AnisotropyBarnLamp", "glTF", "AnisotropyBarnLamp.gltf"),
            "time": 0.0,
            "anim": -1,
            "yaw": 0.5,
            "pitch": 0.2,
            "dist_scale": 2.3,
            "render_engine": "BLENDER_WORKBENCH",
        },
        {
            "id": "stained_glass_lamp_ktx",
            "path": os.path.join(m, "StainedGlassLamp", "glTF-KTX-BasisU", "StainedGlassLamp.gltf"),
            "ref_path": os.path.join(m, "StainedGlassLamp", "glTF", "StainedGlassLamp.gltf"),
            "time": 0.0,
            "anim": -1,
            "yaw": 0.45,
            "pitch": 0.15,
            "dist_scale": 2.3,
            "render_engine": "BLENDER_WORKBENCH",
        },
        {
            "id": "flight_helmet_ktx",
            "path": os.path.join(m, "FlightHelmet", "glTF-KTX-BasisU", "FlightHelmet.gltf"),
            "ref_path": os.path.join(m, "FlightHelmet", "glTF", "FlightHelmet.gltf"),
            "time": 0.0,
            "anim": -1,
            "yaw": 0.55,
            "pitch": 0.15,
            "dist_scale": 2.65,
            "render_engine": "BLENDER_WORKBENCH",
        },
        {
            "id": "damaged_helmet_hdr",
            "path": os.path.join(m, "DamagedHelmet", "glTF-Binary", "DamagedHelmet.glb"),
            "time": 0.0,
            "anim": -1,
            "yaw": 0.45,
            "pitch": 0.15,
            "dist_scale": 2.2,
            "render_engine": "CYCLES",
            "env_hdr": env_hdr_path,
            "env_strength": 0.25,
            "cycles_samples": 32,
        },
    ]


BLENDER_SCRIPT_V2 = r"""
import bpy, json, math, os, sys
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
spec = json.loads(argv[0])
out_png = argv[1]
out_json = argv[2]

bpy.ops.wm.read_factory_settings(use_empty=True)

primary_path = spec["path"]
fallback_path = spec.get("ref_path")
used_path = primary_path
ktx2_native_import = None
import_fallback_reason = ""

def scene_stats():
    depsgraph = bpy.context.evaluated_depsgraph_get()
    pts = []
    verts = 0
    polys = 0
    meshes = 0
    for o in bpy.context.scene.objects:
        if o.type == 'MESH':
            eo = o.evaluated_get(depsgraph)
            me = eo.to_mesh()
            meshes += 1
            verts += len(me.vertices)
            polys += len(me.polygons)
            mw = eo.matrix_world
            for v in me.vertices:
                pts.append(mw @ v.co)
            eo.to_mesh_clear()
    missing = [
        img.name for img in bpy.data.images
        if not img.packed_file and img.source == 'FILE' and img.size[0] == 0
    ]
    empty_images = [
        img.name for img in bpy.data.images
        if img.name not in ("Render Result", "Viewer Node") and (img.size[0] == 0 or img.size[1] == 0)
    ]
    return pts, meshes, verts, polys, missing, empty_images


if fallback_path and fallback_path != primary_path:
    try:
        bpy.ops.import_scene.gltf(filepath=primary_path)
        pts, meshes, verts, polys, missing_images, empty_images = scene_stats()
        if meshes == 0 or verts == 0:
            raise RuntimeError(f"Native import produced empty geometry (meshes={meshes}, verts={verts})")
        if missing_images or empty_images:
            raise RuntimeError(f"Native import had unreadable images: {sorted(set(missing_images + empty_images))}")
        ktx2_native_import = True
    except Exception as e:
        ktx2_native_import = False
        import_fallback_reason = str(e).strip().splitlines()[0] if str(e).strip() else repr(e)
        print(f"ORACLE_V2_FALLBACK: {spec['id']} native import failed ({import_fallback_reason}); using {fallback_path}")
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=fallback_path)
        used_path = fallback_path
        pts, meshes, verts, polys, missing_images, empty_images = scene_stats()
else:
    bpy.ops.import_scene.gltf(filepath=primary_path)
    pts, meshes, verts, polys, missing_images, empty_images = scene_stats()

scene = bpy.context.scene

mat_features = {"anisotropy": [], "transmission": [], "clearcoat": [], "alpha_linked": [], "emission": []}
for m in bpy.data.materials:
    nt = m.node_tree
    bsdf = nt.nodes.get("Principled BSDF") if nt else None
    if not bsdf:
        continue
    def is_active(sock_name):
        if sock_name not in bsdf.inputs:
            return False
        s = bsdf.inputs[sock_name]
        return bool(s.is_linked or (isinstance(s.default_value, (int, float)) and s.default_value > 0.0))
    if is_active("Anisotropic"):
        mat_features["anisotropy"].append(m.name)
    if is_active("Transmission Weight"):
        mat_features["transmission"].append(m.name)
    if is_active("Coat Weight"):
        mat_features["clearcoat"].append(m.name)
    if "Alpha" in bsdf.inputs and bsdf.inputs["Alpha"].is_linked:
        mat_features["alpha_linked"].append(m.name)
    if is_active("Emission Strength"):
        mat_features["emission"].append(m.name)

if pts:
    blo = [min(p[i] for p in pts) for i in range(3)]
    bhi = [max(p[i] for p in pts) for i in range(3)]
else:
    blo = [0.0, 0.0, 0.0]
    bhi = [0.0, 0.0, 0.0]

if "camera" in spec:
    cam = spec["camera"]
    eye_g = cam["eye"]
    tgt_g = cam["target"]
    yfov_rad = cam["yfov"]
else:
    glo = [blo[0], blo[2], -bhi[1]]
    ghi = [bhi[0], bhi[2], -blo[1]]
    tgt_g = [(glo[i] + ghi[i]) * 0.5 for i in range(3)]
    dx, dy, dz = ghi[0] - glo[0], ghi[1] - glo[1], ghi[2] - glo[2]
    radius = max(0.5 * math.sqrt(dx * dx + dy * dy + dz * dz), 0.05)
    yfov_rad = math.radians(spec["yfov_deg"])
    dist = radius * spec["dist_scale"]
    yaw = spec["yaw"]
    pitch = spec["pitch"]
    cp = math.cos(pitch)
    eye_g = [
        tgt_g[0] + dist * cp * math.sin(yaw),
        tgt_g[1] + dist * math.sin(pitch),
        tgt_g[2] + dist * cp * math.cos(yaw),
    ]

eye_b = Vector((eye_g[0], -eye_g[2], eye_g[1]))
tgt_b = Vector((tgt_g[0], -tgt_g[2], tgt_g[1]))

cam_data = bpy.data.cameras.new("Cam")
cam_data.sensor_fit = 'VERTICAL'
cam_data.angle_y = yfov_rad
cam_data.clip_start = 0.01
cam_data.clip_end = 1000.0
cam_obj = bpy.data.objects.new("Cam", cam_data)
scene.collection.objects.link(cam_obj)
cam_obj.location = eye_b
direction = tgt_b - eye_b
cam_obj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
scene.camera = cam_obj

scene.render.resolution_x = spec["w"]
scene.render.resolution_y = spec["h"]
scene.render.resolution_percentage = 100
scene.render.film_transparent = True
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGBA'
scene.view_settings.view_transform = 'Standard'

engine = spec.get("render_engine", "BLENDER_WORKBENCH")
if engine == "CYCLES":
    world = bpy.data.worlds.new("HdrWorld")
    scene.world = world
    nt = world.node_tree
    nt.nodes.clear()
    env_node = nt.nodes.new("ShaderNodeTexEnvironment")
    env_img = bpy.data.images.load(spec["env_hdr"], check_existing=True)
    env_node.image = env_img
    env_node.projection = 'EQUIRECTANGULAR'
    env_node.interpolation = 'Linear'
    bg_node = nt.nodes.new("ShaderNodeBackground")
    bg_node.inputs["Strength"].default_value = float(spec.get("env_strength", 1.0))
    out_node = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(env_node.outputs["Color"], bg_node.inputs["Color"])
    nt.links.new(bg_node.outputs["Background"], out_node.inputs["Surface"])

    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = int(spec.get("cycles_samples", 32))
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.seed = 42
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 4
    scene.cycles.transparent_max_bounces = 4
else:
    scene.render.engine = 'BLENDER_WORKBENCH'
    scene.display.shading.light = 'FLAT'
    scene.display.shading.color_type = 'TEXTURE'

scene.render.filepath = out_png
bpy.ops.render.render(write_still=True)

# Re-check images after render so a corrupt CYCLES env_hdr (0x0) fails loudly.
missing_images = [
    img.name for img in bpy.data.images
    if not img.packed_file and img.source == 'FILE' and img.size[0] == 0
]
empty_images = [
    img.name for img in bpy.data.images
    if img.name not in ("Render Result", "Viewer Node") and (img.size[0] == 0 or img.size[1] == 0)
]

glo_out = [blo[0], blo[2], -bhi[1]]
ghi_out = [bhi[0], bhi[2], -blo[1]]
with open(out_json, "w") as f:
    json.dump({
        "blender_version": bpy.app.version_string,
        "render_engine": scene.render.engine,
        "used_path": used_path,
        "ktx2_native_import": ktx2_native_import,
        "import_fallback_reason": import_fallback_reason,
        "meshes": meshes,
        "verts": verts,
        "polys": polys,
        "gltf_lo": glo_out,
        "gltf_hi": ghi_out,
        "mat_features": mat_features,
        "missing_images": missing_images,
        "empty_images": empty_images,
        "camera": {
            "eye": eye_g,
            "target": tgt_g,
            "up": [0.0, 1.0, 0.0],
            "yfov": yfov_rad,
            "znear": 0.01,
            "zfar": 1000.0,
        },
    }, f, indent=2)
"""


def run_blender_v2(blender: str, spec: dict, out_png: str, out_json: str) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(BLENDER_SCRIPT_V2)
        script_p = tf.name
    try:
        r = subprocess.run(
            [blender, "--background", "--python", script_p, "--", json.dumps(spec), out_png, out_json],
            capture_output=True, text=True, timeout=300,
        )
        for line in r.stdout.splitlines():
            if "ORACLE_V2_FALLBACK:" in line or "OpenColorIO Error" in line:
                print(f"  [blender] {line}")
        if r.returncode != 0 or not os.path.exists(out_png) or not os.path.exists(out_json):
            raise RuntimeError(f"Blender failed rc={r.returncode}: {(r.stderr or r.stdout)[-800:]}")
        with open(out_json, "r") as f:
            info = json.load(f)
        info["ocio_fallback"] = "OpenColorIO Error" in (r.stdout + r.stderr)
        return info
    finally:
        if os.path.exists(script_p):
            os.unlink(script_p)


def generate_refs_v2(models_dir: str, hdr_dir: str, ref_dir: str, work_dir: str, blender: str) -> dict:
    env_hdr_path = resolve_env_hdr(hdr_dir, work_dir)
    os.makedirs(ref_dir, exist_ok=True)
    cases = []
    for s in build_case_specs_v2(models_dir, env_hdr_path):
        spec = dict(s)
        spec["w"] = oracle.W
        spec["h"] = oracle.H
        spec["yfov_deg"] = oracle.YFOV_DEG
        out_png = os.path.join(ref_dir, f"{s['id']}.png")
        out_json = os.path.join(ref_dir, f"{s['id']}.json")
        print(f"Rendering Blender v2 ref: {s['id']} ({s['render_engine']}) ...")
        info = run_blender_v2(blender, spec, out_png, out_json)
        arr = oracle.read_rgba(out_png)
        fg_mask = arr[:, :, 3] > 127
        fg = int(fg_mask.sum())
        if info["meshes"] == 0 or info["verts"] == 0:
            raise RuntimeError(f"v2 ref {s['id']} produced empty geometry (meshes={info['meshes']}, verts={info['verts']})")
        if info.get("missing_images") or info.get("empty_images"):
            raise RuntimeError(
                f"v2 ref {s['id']} had unreadable images: "
                f"missing={info.get('missing_images')} empty={info.get('empty_images')}"
            )
        if fg == 0:
            raise RuntimeError(f"v2 ref {s['id']} rendered zero foreground pixels")
        bb = oracle.bbox_2d(fg_mask)
        fg_rgb_mean = arr[fg_mask, :3].mean(axis=0).round(1).tolist()
        fg_rgb_std = arr[fg_mask, :3].std(axis=0).round(1).tolist()
        print(
            f"  ok meshes={info['meshes']} verts={info['verts']} polys={info['polys']} "
            f"fg_px={fg} bbox={bb} rgb_mean={fg_rgb_mean} rgb_std={fg_rgb_std}"
        )
        if info["ktx2_native_import"] is False:
            print(f"  NOTE ktx2 fallback: {info['import_fallback_reason']} -> {info['used_path']}")
        entry = {
            "id": s["id"],
            "path": s["path"],
            "time": s["time"],
            "anim": s["anim"],
            "w": oracle.W,
            "h": oracle.H,
            "render_engine": info["render_engine"],
            "camera": info["camera"],
            "ref_png": out_png,
            "meshes": info["meshes"],
            "verts": info["verts"],
            "polys": info["polys"],
            "gltf_lo": info["gltf_lo"],
            "gltf_hi": info["gltf_hi"],
            "ref_fg_px": fg,
            "ref_bbox": bb,
            "fg_rgb_mean": fg_rgb_mean,
            "fg_rgb_std": fg_rgb_std,
            "mat_features": info["mat_features"],
            "missing_images": info["missing_images"],
            "empty_images": info.get("empty_images", []),
            "blender_version": info["blender_version"],
            "ocio_fallback": info["ocio_fallback"],
        }
        if "ref_path" in s:
            entry["ref_path"] = s["ref_path"]
            entry["used_ref_path"] = info["used_path"]
            entry["ktx2_native_import"] = info["ktx2_native_import"]
            entry["import_fallback_reason"] = info["import_fallback_reason"]
        if "env_hdr" in s:
            entry["env_hdr"] = s["env_hdr"]
            entry["env_strength"] = s["env_strength"]
            entry["cycles_samples"] = s["cycles_samples"]
        cases.append(entry)

    out_doc = {"schema": "viewer_oracle_v2", "cases": cases}
    cases_path = os.path.join(ref_dir, "cases_v2.json")
    with open(cases_path, "w") as f:
        json.dump(out_doc, f, indent=2)
    print(f"Wrote {cases_path}")
    return out_doc


def load_refs_v2(models_dir: str, env_hdr_path: str, ref_dir: str) -> dict:
    cases = []
    for s in build_case_specs_v2(models_dir, env_hdr_path):
        ref_png = os.path.join(ref_dir, f"{s['id']}.png")
        ref_json = os.path.join(ref_dir, f"{s['id']}.json")
        if not os.path.exists(ref_png) or not os.path.exists(ref_json):
            raise FileNotFoundError(f"Missing v2 ref for {s['id']} in {ref_dir}")
        with open(ref_json, "r") as f:
            info = json.load(f)
        entry = {
            "id": s["id"],
            "path": s["path"],
            "time": s["time"],
            "anim": s["anim"],
            "w": oracle.W,
            "h": oracle.H,
            "render_engine": info.get("render_engine", s["render_engine"]),
            "camera": info["camera"],
            "ref_png": ref_png,
            "meshes": info["meshes"],
            "verts": info["verts"],
            "polys": info["polys"],
        }
        if "env_hdr" in s:
            entry["env_hdr"] = env_hdr_path
            entry["env_strength"] = s["env_strength"]
            entry["cycles_samples"] = s["cycles_samples"]
        cases.append(entry)
    return {"schema": "viewer_oracle_v2", "cases": cases}


def main() -> int:
    ap = argparse.ArgumentParser(description="Blender 5.1.2 visual oracle v2 (KTX2 + HDR)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pg = sub.add_parser("generate")
    pg.add_argument("--models-dir", default="")
    pg.add_argument("--hdr-dir", default="")
    pg.add_argument("--ref-dir", default="")
    pg.add_argument("--work-dir", default="")
    pg.add_argument("--blender", default="")
    args = ap.parse_args()

    models_dir = oracle.resolve_models_dir(args.models_dir)
    blender = oracle.resolve_blender(args.blender)
    owned_tmp = None
    work_dir = args.work_dir
    if not work_dir and (not args.ref_dir or not args.hdr_dir):
        owned_tmp = tempfile.TemporaryDirectory(prefix="viewer-oracle-v2-")
        work_dir = owned_tmp.name
    try:
        ref_dir = args.ref_dir or os.path.join(work_dir, "ref_v2")
        generate_refs_v2(models_dir, args.hdr_dir, ref_dir, work_dir, blender)
        return 0
    finally:
        if owned_tmp is not None:
            owned_tmp.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
