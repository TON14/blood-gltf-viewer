#!/usr/bin/env python3
"""Extended Blender 5.1.2 visual oracle (v3) for blood-gltf-viewer Draco models.

Cases:
  1. a_beautiful_game_draco -- ABeautifulGame GLB (Draco + KTX2 ETC1S) -> fallback to glTF/ if needed
  2. car_concept_draco      -- CarConcept glTF (Draco + KTX2 BasisU) -> fallback to glTF/ if needed
  3. avocado_draco          -- Avocado glTF (Draco) -> fallback to glTF/ if needed
  4. morph_primitives_draco -- MorphPrimitivesTest glTF (Draco) -> fallback to glTF/ if needed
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


def build_case_specs_v3(models_dir: str) -> list[dict]:
    m = models_dir
    return [
        {
            "id": "a_beautiful_game_draco",
            "path": os.path.join(m, "ABeautifulGame", "glTF-Binary-KTX-ETC1S-Draco", "ABeautifulGame.glb"),
            "ref_path": os.path.join(m, "ABeautifulGame", "glTF", "ABeautifulGame.gltf"),
            "time": 0.0,
            "anim": -1,
            "yaw": 0.6,
            "pitch": 0.50,
            "dist_scale": 2.55,
            "render_engine": "BLENDER_WORKBENCH",
        },
        {
            "id": "car_concept_draco",
            "path": os.path.join(m, "CarConcept", "glTF-KTX-BasisU-Draco", "CarConcept.gltf"),
            "ref_path": os.path.join(m, "CarConcept", "glTF", "CarConcept.gltf"),
            "time": 0.0,
            "anim": -1,
            "yaw": 0.65,
            "pitch": 0.22,
            "dist_scale": 2.15,
            "render_engine": "BLENDER_WORKBENCH",
        },
        {
            "id": "avocado_draco",
            "path": os.path.join(m, "Avocado", "glTF-Draco", "Avocado.gltf"),
            "ref_path": os.path.join(m, "Avocado", "glTF", "Avocado.gltf"),
            "time": 0.0,
            "anim": -1,
            "yaw": 0.45,
            "pitch": 0.18,
            "dist_scale": 2.2,
            "render_engine": "BLENDER_WORKBENCH",
        },
        {
            "id": "morph_primitives_draco",
            "path": os.path.join(m, "MorphPrimitivesTest", "glTF-Draco", "MorphPrimitivesTest.gltf"),
            "ref_path": os.path.join(m, "MorphPrimitivesTest", "glTF", "MorphPrimitivesTest.gltf"),
            "time": 0.0,
            "anim": -1,
            "yaw": 0.45,
            "pitch": 0.22,
            "dist_scale": 2.2,
            "render_engine": "BLENDER_WORKBENCH",
        },
    ]


BLENDER_SCRIPT_V3 = r"""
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
native_import = None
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
        pts, meshes, verts, polys, missing, empty_images = scene_stats()
        if meshes == 0 or verts == 0:
            raise RuntimeError(f"Native import produced empty geometry (meshes={meshes}, verts={verts})")
        if missing or empty_images:
            raise RuntimeError(f"Native import had unreadable images: {sorted(set(missing + empty_images))}")
        native_import = True
    except Exception as e:
        native_import = False
        import_fallback_reason = str(e).strip().splitlines()[0] if str(e).strip() else repr(e)
        print(f"ORACLE_V3_FALLBACK: {spec['id']} native import failed ({import_fallback_reason}); using {fallback_path}")
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=fallback_path)
        used_path = fallback_path
        pts, meshes, verts, polys, missing, empty_images = scene_stats()
else:
    bpy.ops.import_scene.gltf(filepath=primary_path)
    pts, meshes, verts, polys, missing, empty_images = scene_stats()
    native_import = True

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
scene.render.engine = 'BLENDER_WORKBENCH'
scene.display.shading.light = 'FLAT'
scene.display.shading.color_type = 'TEXTURE'

scene.render.filepath = out_png
bpy.ops.render.render(write_still=True)

glo_out = [blo[0], blo[2], -bhi[1]]
ghi_out = [bhi[0], bhi[2], -blo[1]]
with open(out_json, "w") as f:
    json.dump({
        "blender_version": bpy.app.version_string,
        "render_engine": scene.render.engine,
        "used_path": used_path,
        "native_import": native_import,
        "import_fallback_reason": import_fallback_reason,
        "meshes": meshes,
        "verts": verts,
        "polys": polys,
        "gltf_lo": glo_out,
        "gltf_hi": ghi_out,
        "mat_features": mat_features,
        "missing_images": missing,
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


def run_blender_v3(blender: str, spec: dict, out_png: str, out_json: str) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(BLENDER_SCRIPT_V3)
        script_p = tf.name
    try:
        r = subprocess.run(
            [blender, "--background", "--python", script_p, "--", json.dumps(spec), out_png, out_json],
            capture_output=True, text=True, timeout=300,
        )
        for line in r.stdout.splitlines():
            if "ORACLE_V3_FALLBACK:" in line or "OpenColorIO Error" in line:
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


def generate_refs_v3(models_dir: str, ref_dir: str, blender: str) -> dict:
    os.makedirs(ref_dir, exist_ok=True)
    cases = []
    for s in build_case_specs_v3(models_dir):
        spec = dict(s)
        spec["w"] = oracle.W
        spec["h"] = oracle.H
        spec["yfov_deg"] = oracle.YFOV_DEG
        out_png = os.path.join(ref_dir, f"{s['id']}.png")
        out_json = os.path.join(ref_dir, f"{s['id']}.json")
        print(f"Rendering Blender v3 ref: {s['id']} ({s['render_engine']}) ...")
        info = run_blender_v3(blender, spec, out_png, out_json)
        arr = oracle.read_rgba(out_png)
        fg_mask = arr[:, :, 3] > 127
        fg = int(fg_mask.sum())
        if info["meshes"] == 0 or info["verts"] == 0:
            raise RuntimeError(f"v3 ref {s['id']} produced empty geometry (meshes={info['meshes']}, verts={info['verts']})")
        if info.get("missing_images") or info.get("empty_images"):
            raise RuntimeError(
                f"v3 ref {s['id']} had unreadable images: "
                f"missing={info.get('missing_images')} empty={info.get('empty_images')}"
            )
        if fg == 0:
            raise RuntimeError(f"v3 ref {s['id']} rendered zero foreground pixels")
        bb = oracle.bbox_2d(fg_mask)
        fg_rgb_mean = arr[fg_mask, :3].mean(axis=0).round(1).tolist()
        fg_rgb_std = arr[fg_mask, :3].std(axis=0).round(1).tolist()
        used_kind = "path" if info["used_path"] == s["path"] else "ref_path"
        print(
            f"  ok used={used_kind} meshes={info['meshes']} verts={info['verts']} polys={info['polys']} "
            f"fg_px={fg} bbox={bb} rgb_mean={fg_rgb_mean} rgb_std={fg_rgb_std}"
        )
        print(
            f"     gltf_lo={[round(x, 4) for x in info['gltf_lo']]} "
            f"gltf_hi={[round(x, 4) for x in info['gltf_hi']]}"
        )
        if info["native_import"] is False:
            print(f"  NOTE fallback: {info['import_fallback_reason']} -> {info['used_path']}")
        cases.append({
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
            "empty_images": info["empty_images"],
            "blender_version": info["blender_version"],
            "ocio_fallback": info["ocio_fallback"],
            "ref_path": s["ref_path"],
            "used_ref_path": info["used_path"],
            "used_source": used_kind,
            "native_import": info["native_import"],
            "import_fallback_reason": info["import_fallback_reason"],
        })

    out_doc = {"schema": "viewer_oracle_v3", "cases": cases}
    cases_path = os.path.join(ref_dir, "cases_v3.json")
    with open(cases_path, "w") as f:
        json.dump(out_doc, f, indent=2)
    print(f"Wrote {cases_path}")
    return out_doc


def load_refs_v3(models_dir: str, ref_dir: str) -> dict:
    cases = []
    for s in build_case_specs_v3(models_dir):
        ref_png = os.path.join(ref_dir, f"{s['id']}.png")
        ref_json = os.path.join(ref_dir, f"{s['id']}.json")
        if not os.path.exists(ref_png) or not os.path.exists(ref_json):
            raise FileNotFoundError(f"Missing v3 ref for {s['id']} in {ref_dir}")
        with open(ref_json, "r") as f:
            info = json.load(f)
        used_path = info.get("used_path", s["path"])
        used_source = "path" if os.path.basename(os.path.dirname(used_path)) == os.path.basename(os.path.dirname(s["path"])) else "ref_path"
        cases.append({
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
            "native_import": info.get("native_import"),
            "used_source": used_source,
        })
    return {"schema": "viewer_oracle_v3", "cases": cases}


def main() -> int:
    ap = argparse.ArgumentParser(description="Blender 5.1.2 visual oracle v3 (Draco)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pg = sub.add_parser("generate")
    pg.add_argument("--models-dir", default="")
    pg.add_argument("--ref-dir", default="")
    pg.add_argument("--work-dir", default="")
    pg.add_argument("--blender", default="")
    args = ap.parse_args()

    models_dir = oracle.resolve_models_dir(args.models_dir)
    blender = oracle.resolve_blender(args.blender)
    owned_tmp = None
    work_dir = args.work_dir
    if not work_dir and not args.ref_dir:
        owned_tmp = tempfile.TemporaryDirectory(prefix="viewer-oracle-v3-")
        work_dir = owned_tmp.name
    try:
        ref_dir = args.ref_dir or os.path.join(work_dir, "ref_v3")
        generate_refs_v3(models_dir, ref_dir, blender)
        return 0
    finally:
        if owned_tmp is not None:
            owned_tmp.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
