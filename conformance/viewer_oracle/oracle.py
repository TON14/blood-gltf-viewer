#!/usr/bin/env python3
"""Blender 5.1.2 visual oracle (v1) for blood-gltf-viewer.

Modes:
  generate  -- renders reference silhouette/albedo PNGs and writes <id>.json + cases.json
  compare   -- runs headless blood renderer CLI on each case and checks IoU,
               bbox projection, skipped textures, animation delta, and negative controls.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

W = 320
H = 240
YFOV_DEG = 45.0


def build_case_specs(models_dir: str) -> list[dict]:
    m = models_dir
    return [
        {
            "id": "box_textured",
            "path": os.path.join(m, "BoxTextured", "glTF-Binary", "BoxTextured.glb"),
            "time": 0.0, "anim": -1, "yaw": 0.7, "pitch": 0.45, "dist_scale": 2.4,
            "require_tex": True,
        },
        {
            "id": "duck",
            "path": os.path.join(m, "Duck", "glTF-Binary", "Duck.glb"),
            "time": 0.0, "anim": -1, "yaw": 0.6, "pitch": 0.25, "dist_scale": 2.3,
            "require_tex": True,
        },
        {
            "id": "damaged_helmet",
            "path": os.path.join(m, "DamagedHelmet", "glTF-Binary", "DamagedHelmet.glb"),
            "time": 0.0, "anim": -1, "yaw": 0.45, "pitch": 0.15, "dist_scale": 2.2,
            "require_tex": True,
        },
        {
            "id": "cesium_man_t0",
            "path": os.path.join(m, "CesiumMan", "glTF-Binary", "CesiumMan.glb"),
            "time": 0.0, "anim": 0, "yaw": 0.55, "pitch": 0.2, "dist_scale": 2.2,
            "require_tex": True,
        },
        {
            "id": "cesium_man_t1",
            "path": os.path.join(m, "CesiumMan", "glTF-Binary", "CesiumMan.glb"),
            "time": 0.5, "anim": 0, "yaw": 0.55, "pitch": 0.2, "dist_scale": 2.2,
            "require_tex": True,
        },
        # Blender 5.1.2 lacks KHR_meshopt_compression, so render the identical uncompressed glTF as reference
        # while feeding glTF-Meshopt to blood-gltf-viewer.
        {
            "id": "brainstem_meshopt",
            "path": os.path.join(m, "BrainStem", "glTF-Meshopt", "BrainStem.gltf"),
            "ref_path": os.path.join(m, "BrainStem", "glTF", "BrainStem.gltf"),
            "time": 0.0, "anim": 0, "yaw": 0.55, "pitch": 0.2, "dist_scale": 2.2,
            "require_tex": False,
        },
    ]


BLENDER_SCRIPT = r"""
import bpy, json, math, os, sys
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
spec = json.loads(argv[0])
out_png = argv[1]
out_json = argv[2]

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=spec["path"])

scene = bpy.context.scene
if spec["anim"] >= 0 and bpy.data.actions:
    fps = float(scene.render.fps) / float(scene.render.fps_base)
    # glTF 2.0 sampler timestamps are absolute seconds from t=0.0 (Blender places
    # CesiumMan's first keyframe t=0.04167s at frame 1, so adding act.frame_range[0]
    # shifts every non-zero sample forward by 1 full frame).
    frame = spec["time"] * fps
    fi = int(math.floor(frame))
    scene.frame_set(fi, subframe=frame - float(fi))
    bpy.context.view_layer.update()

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

# Blender world is Z-up (x_b = x_g, y_b = -z_g, z_b = y_g)
if pts:
    blo = [min(p[i] for p in pts) for i in range(3)]
    bhi = [max(p[i] for p in pts) for i in range(3)]
else:
    blo = [0.0, 0.0, 0.0]
    bhi = [0.0, 0.0, 0.0]

# Use caller-provided fixed camera if present (keeps CesiumMan t0/t1 aligned)
if "camera" in spec:
    cam = spec["camera"]
    eye_g = cam["eye"]
    tgt_g = cam["target"]
    yfov_rad = cam["yfov"]
else:
    # Convert Blender Z-up bbox back to glTF Y-up: (x, z, -y)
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

# Convert glTF (x, y, z) -> Blender (x, -z, y)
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

scene.render.engine = 'BLENDER_WORKBENCH'
scene.render.resolution_x = spec["w"]
scene.render.resolution_y = spec["h"]
scene.render.resolution_percentage = 100
scene.render.film_transparent = True
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGBA'
scene.display.shading.light = 'FLAT'
scene.display.shading.color_type = 'TEXTURE'
scene.view_settings.view_transform = 'Standard'
scene.render.filepath = out_png
bpy.ops.render.render(write_still=True)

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
        "meshes": meshes,
        "verts": verts,
        "polys": polys,
        "gltf_lo": glo_out,
        "gltf_hi": ghi_out,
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


def parse_cli_stats(stdout: str) -> dict:
    stats = {}
    for m in re.finditer(r"([a-z_]+)=([-0-9.eE+]+)", stdout):
        k, v = m.group(1), m.group(2)
        try:
            stats[k] = float(v) if ("." in v or "e" in v.lower()) else int(v)
        except ValueError:
            stats[k] = v
    return stats


def resolve_models_dir(arg: str) -> str:
    val = arg or os.environ.get("MODELS_DIR", "")
    if not val:
        raise SystemExit("ERROR: --models-dir (or MODELS_DIR env) is required")
    if not os.path.isdir(val):
        raise SystemExit(f"ERROR: models directory not found: {val}")
    return os.path.abspath(val)


def resolve_blender(arg: str) -> str:
    return arg or os.environ.get("BLENDER", "blender")


def run_blender(blender: str, spec: dict, out_png: str, out_json: str) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(BLENDER_SCRIPT)
        script_p = tf.name
    try:
        r = subprocess.run(
            [blender, "--background", "--python", script_p, "--", json.dumps(spec), out_png, out_json],
            capture_output=True, text=True, timeout=180,
        )
        if r.returncode != 0 or not os.path.exists(out_png) or not os.path.exists(out_json):
            raise RuntimeError(f"Blender failed rc={r.returncode}: {(r.stderr or r.stdout)[-800:]}")
        with open(out_json, "r") as f:
            return json.load(f)
    finally:
        if os.path.exists(script_p):
            os.unlink(script_p)


def bbox_2d(mask):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def read_rgba(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGBA"))


def make_negative_controls(got_rgba: np.ndarray) -> dict[str, np.ndarray]:
    blank = np.zeros_like(got_rgba)
    flat = got_rgba.copy()
    mask = flat[:, :, 3] > 127
    if mask.any():
        mean_rgb = np.round(flat[mask, :3].mean(axis=0)).astype(np.uint8)
        flat[mask, :3] = mean_rgb
    else:
        flat[:, :, :3] = 128
        flat[:, :, 3] = 255
    shifted = np.roll(got_rgba, shift=(got_rgba.shape[0] // 2, got_rgba.shape[1] // 2), axis=(0, 1))
    return {"blank": blank, "flat_mean": flat, "shifted": shifted}


def compare_pair(ref_rgba, got_rgba):
    ref_m = ref_rgba[:, :, 3] > 127
    got_m = got_rgba[:, :, 3] > 127
    inter = int(np.logical_and(ref_m, got_m).sum())
    union = int(np.logical_or(ref_m, got_m).sum())
    iou = (inter / union) if union > 0 else 0.0
    rbb = bbox_2d(ref_m)
    gbb = bbox_2d(got_m)
    bbox_err = max(abs(a - b) for a, b in zip(rbb, gbb)) if (rbb and gbb) else 9999
    corr = 0.0
    color_mae = 255.0
    if inter > 10:
        rr = ref_rgba[ref_m & got_m, :3].astype(np.float64)
        gg = got_rgba[ref_m & got_m, :3].astype(np.float64)
        color_mae = float(np.abs(rr - gg).mean())
        rl = rr @ np.array([0.2126, 0.7152, 0.0722])
        gl = gg @ np.array([0.2126, 0.7152, 0.0722])
        rl_flat = rl.std() <= 1e-3
        gl_flat = gl.std() <= 1e-3
        if not rl_flat and not gl_flat:
            corr = float(np.corrcoef(rl, gl)[0, 1])
        elif rl_flat and gl_flat:
            corr = 1.0 if abs(rl.mean() - gl.mean()) < 40.0 else 0.0
        else:
            corr = 0.0
    return {
        "iou": round(iou, 4),
        "ref_px": int(ref_m.sum()),
        "got_px": int(got_m.sum()),
        "ref_bbox": rbb,
        "got_bbox": gbb,
        "bbox_err_px": int(bbox_err),
        "fg_color_mae": round(color_mae, 2),
        "fg_luma_corr": round(corr, 4),
    }


def evaluate_v1_case(m: dict, stats: dict, *, require_tex: bool) -> list[str]:
    reasons = []
    if m["ref_px"] <= 500:
        reasons.append(f"ref_px={m['ref_px']}<=500")
    if m["iou"] < 0.98:
        reasons.append(f"iou={m['iou']:.4f}<0.98")
    if m["bbox_err_px"] > 2:
        reasons.append(f"bbox_err={m['bbox_err_px']}>2")
    if m["got_px"] <= 500:
        reasons.append(f"got_px={m['got_px']}<=500")
    if m["fg_luma_corr"] < 0.15:
        reasons.append(f"luma_r={m['fg_luma_corr']:.4f}<0.15")
    tex_skipped = int(stats.get("tex_skipped", -1))
    if tex_skipped != 0:
        reasons.append(f"tex_skipped={tex_skipped}")
    if require_tex and int(stats.get("tex", 0)) <= 0:
        reasons.append(f"tex={stats.get('tex', 0)}<=0")
    return reasons


def load_refs_from_dir(specs: list[dict], ref_dir: str) -> dict:
    cases = []
    for s in specs:
        ref_png = os.path.join(ref_dir, f"{s['id']}.png")
        ref_json = os.path.join(ref_dir, f"{s['id']}.json")
        if not os.path.exists(ref_png) or not os.path.exists(ref_json):
            raise FileNotFoundError(f"Missing v1 ref for {s['id']} in {ref_dir}")
        with open(ref_json, "r") as f:
            info = json.load(f)
        arr = read_rgba(ref_png)
        fg = int((arr[:, :, 3] > 127).sum())
        cases.append({
            "id": s["id"],
            "path": s["path"],
            "time": s["time"],
            "anim": s["anim"],
            "require_tex": s.get("require_tex", True),
            "w": W,
            "h": H,
            "camera": info["camera"],
            "ref_png": ref_png,
            "meshes": info["meshes"],
            "verts": info["verts"],
            "polys": info["polys"],
            "gltf_lo": info["gltf_lo"],
            "gltf_hi": info["gltf_hi"],
            "ref_fg_px": fg,
        })
    c0 = read_rgba(os.path.join(ref_dir, "cesium_man_t0.png"))
    c1 = read_rgba(os.path.join(ref_dir, "cesium_man_t1.png"))
    return {"cases": cases, "blender_cesium_t0_t1": compare_pair(c0, c1)}


def generate_refs(models_dir: str, ref_dir: str, blender: str) -> dict:
    os.makedirs(ref_dir, exist_ok=True)
    specs = build_case_specs(models_dir)
    cases = []
    saved_cams = {}
    for s in specs:
        spec = dict(s)
        spec["path"] = s.get("ref_path", s["path"])
        if not os.path.exists(spec["path"]):
            raise FileNotFoundError(f"Missing reference model file: {spec['path']}")
        spec["w"] = W
        spec["h"] = H
        spec["yfov_deg"] = YFOV_DEG
        if s["id"] == "cesium_man_t1" and "cesium_man_t0" in saved_cams:
            spec["camera"] = saved_cams["cesium_man_t0"]
        out_png = os.path.join(ref_dir, f"{s['id']}.png")
        out_json = os.path.join(ref_dir, f"{s['id']}.json")
        print(f"Rendering Blender v1 ref: {s['id']} ...")
        info = run_blender(blender, spec, out_png, out_json)
        saved_cams[s["id"]] = info["camera"]
        arr = read_rgba(out_png)
        fg = int((arr[:, :, 3] > 127).sum())
        if info["meshes"] == 0 or info["verts"] == 0:
            raise RuntimeError(f"v1 ref {s['id']} produced empty geometry (meshes={info['meshes']}, verts={info['verts']})")
        if info.get("missing_images") or info.get("empty_images"):
            raise RuntimeError(
                f"v1 ref {s['id']} had unreadable images: "
                f"missing={info.get('missing_images')} empty={info.get('empty_images')}"
            )
        if fg == 0:
            raise RuntimeError(f"v1 ref {s['id']} rendered zero foreground pixels")
        print(
            f"  ok meshes={info['meshes']} verts={info['verts']} polys={info['polys']} "
            f"fg_px={fg} bbox={bbox_2d(arr[:, :, 3] > 127)}"
        )
        cases.append({
            "id": s["id"],
            "path": s["path"],
            "time": s["time"],
            "anim": s["anim"],
            "w": W,
            "h": H,
            "camera": info["camera"],
            "ref_png": out_png,
            "meshes": info["meshes"],
            "verts": info["verts"],
            "polys": info["polys"],
            "gltf_lo": info["gltf_lo"],
            "gltf_hi": info["gltf_hi"],
            "ref_fg_px": fg,
        })
    c0 = read_rgba(os.path.join(ref_dir, "cesium_man_t0.png"))
    c1 = read_rgba(os.path.join(ref_dir, "cesium_man_t1.png"))
    anim_cmp = compare_pair(c0, c1)
    print(f"Blender CesiumMan t0 vs t1: iou={anim_cmp['iou']}")
    doc = {"cases": cases, "blender_cesium_t0_t1": anim_cmp}
    cases_path = os.path.join(ref_dir, "cases.json")
    with open(cases_path, "w") as f:
        json.dump(doc, f, indent=2)
    print(f"Wrote {cases_path}")
    return doc


def write_summary(path: str, results: list[dict], cesium_motion: dict):
    lines = [
        "### Blender Visual Oracle v1",
        "",
        "| Case | Status | IoU | BBox err | Pixels (Blood/Ref) | MAE | Luma r | Tex (ok/skip) | Render |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        if "metrics" not in r:
            lines.append(f"| `{r['id']}` | FAIL | - | - | - | - | - | - | - |")
            continue
        m = r["metrics"]
        st = r.get("stats", {})
        status = "PASS" if r["ok"] else "FAIL"
        lines.append(
            f"| `{r['id']}` | {status} | {m['iou']:.4f} | {m['bbox_err_px']} px | "
            f"{m['got_px']}/{m['ref_px']} | {m['fg_color_mae']:.1f} | {m['fg_luma_corr']:+.3f} | "
            f"{st.get('tex', '?')}/{st.get('tex_skipped', '?')} | {st.get('render_ms', 0):.1f} ms |"
        )
    lines.append(
        f"| `cesium_motion` | {'PASS' if cesium_motion['ok'] else 'FAIL'} | "
        f"{cesium_motion['blood_iou']:.4f} (ref {cesium_motion['blender_iou']:.4f}) | - | - | - | - | - | - |"
    )
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def cmd_compare(
    cli_bin: str,
    models_dir: str,
    ref_dir: str,
    out_dir: str,
    report_json: str,
    summary_md: str,
) -> int:
    specs = build_case_specs(models_dir)
    data = load_refs_from_dir(specs, ref_dir)
    cases = data["cases"]
    if not cases:
        print("ERROR: zero v1 cases loaded", file=sys.stderr)
        return 1

    os.makedirs(out_dir, exist_ok=True)
    results = []
    fails = 0
    false_accepts = 0
    for c in cases:
        if not os.path.exists(c["path"]):
            print(f"  FAIL {c['id']}: missing model {c['path']}")
            fails += 1
            results.append({"id": c["id"], "ok": False, "error": f"missing model: {c['path']}"})
            continue
        out_png = os.path.join(out_dir, f"{c['id']}.png")
        cam = c["camera"]
        cmd = [
            cli_bin, c["path"], out_png,
            str(c["w"]), str(c["h"]),
            str(c["anim"]), str(c["time"]),
            str(cam["eye"][0]), str(cam["eye"][1]), str(cam["eye"][2]),
            str(cam["target"][0]), str(cam["target"][1]), str(cam["target"][2]),
            str(cam["yfov"]), str(cam["znear"]), str(cam["zfar"]),
        ]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        except subprocess.TimeoutExpired:
            print(f"  FAIL {c['id']}: cli timed out after 120s")
            fails += 1
            results.append({"id": c["id"], "ok": False, "error": "cli timed out after 120s"})
            continue
        if r.returncode != 0 or not os.path.exists(out_png):
            print(f"  FAIL {c['id']}: cli rc={r.returncode} {(r.stdout + r.stderr).strip()}")
            fails += 1
            results.append({"id": c["id"], "ok": False, "error": (r.stdout + r.stderr).strip()})
            continue
        ref = read_rgba(c["ref_png"])
        got = read_rgba(out_png)
        m = compare_pair(ref, got)
        stats = parse_cli_stats(r.stdout.strip())
        require_tex = c.get("require_tex", True)
        reasons = evaluate_v1_case(m, stats, require_tex=require_tex)
        neg_controls = make_negative_controls(got)
        neg_accepted = []
        neg_metrics = {}
        for neg_name, neg_img in neg_controls.items():
            nm = compare_pair(ref, neg_img)
            neg_r = evaluate_v1_case(nm, stats, require_tex=require_tex)
            neg_metrics[neg_name] = {"iou": nm["iou"], "luma_r": nm["fg_luma_corr"], "rejected": len(neg_r) > 0}
            if not neg_r:
                neg_accepted.append(neg_name)
        neg_ok = len(neg_accepted) == 0
        if not neg_ok:
            false_accepts += 1
            reasons.append(f"neg_accepted={neg_accepted}")
        ok = len(reasons) == 0
        if not ok:
            fails += 1
        vflip_m = compare_pair(ref, got[::-1, :, :])
        reason_s = f" [{', '.join(reasons)}]" if reasons else ""
        print(
            f"  {'PASS' if ok else 'FAIL'} {c['id']:20s} iou={m['iou']:.4f} "
            f"bbox_err={m['bbox_err_px']:2d}px px={m['got_px']}/{m['ref_px']} "
            f"mae={m['fg_color_mae']:5.1f} luma_r={m['fg_luma_corr']:+.3f} "
            f"tex={stats.get('tex', '?')}/{stats.get('tex_skipped', '?')} "
            f"(neg blank={neg_metrics['blank']['iou']:.3f} flat_r={neg_metrics['flat_mean']['luma_r']:.3f} "
            f"shift={neg_metrics['shifted']['iou']:.3f} vflip={vflip_m['iou']:.3f}){reason_s}"
        )
        results.append({
            "id": c["id"],
            "ok": ok,
            "neg_ok": neg_ok,
            "neg_accepted": neg_accepted,
            "neg_controls": neg_metrics,
            "fail_reasons": reasons,
            "metrics": m,
            "stats": stats,
            "neg_blank_iou": neg_metrics["blank"]["iou"],
            "neg_vflip_iou": vflip_m["iou"],
            "stdout": r.stdout.strip(),
        })

    p0 = os.path.join(out_dir, "cesium_man_t0.png")
    p1 = os.path.join(out_dir, "cesium_man_t1.png")
    anim_ok = False
    anim_iou = 1.0
    if os.path.exists(p0) and os.path.exists(p1):
        a0 = read_rgba(p0)
        a1 = read_rgba(p1)
        am = compare_pair(a0, a1)
        anim_iou = am["iou"]
        anim_ok = anim_iou < 0.96 and am["got_px"] > 500
        print(
            f"  {'PASS' if anim_ok else 'FAIL'} {'cesium_motion':20s} "
            f"blood_iou={anim_iou:.4f} blender_iou={data['blender_cesium_t0_t1']['iou']:.4f}"
        )
        if not anim_ok:
            fails += 1
    else:
        fails += 1

    motion_doc = {
        "ok": anim_ok,
        "blood_iou": anim_iou,
        "blender_iou": data["blender_cesium_t0_t1"]["iou"],
    }
    if report_json:
        os.makedirs(os.path.dirname(os.path.abspath(report_json)), exist_ok=True)
        with open(report_json, "w") as f:
            json.dump(
                {
                    "schema": "viewer_oracle_v1",
                    "fails": fails,
                    "false_accepts": false_accepts,
                    "results": results,
                    "cesium_motion": motion_doc,
                },
                f,
                indent=2,
            )
    if summary_md:
        write_summary(summary_md, results, motion_doc)
    return 1 if fails else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Blender 5.1.2 visual oracle v1")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pg = sub.add_parser("generate")
    pg.add_argument("--models-dir", default="")
    pg.add_argument("--ref-dir", default="")
    pg.add_argument("--work-dir", default="")
    pg.add_argument("--blender", default="")

    pc = sub.add_parser("compare")
    pc.add_argument("cli_bin")
    pc.add_argument("--models-dir", default="")
    pc.add_argument("--ref-dir", default="")
    pc.add_argument("--out-dir", default="")
    pc.add_argument("--work-dir", default="")
    pc.add_argument("--blender", default="")
    pc.add_argument("--report", "--report-json", dest="report_json", default="")
    pc.add_argument("--summary", default="")

    args = ap.parse_args()
    models_dir = resolve_models_dir(args.models_dir)
    blender = resolve_blender(args.blender)

    owned_tmp = None
    work_dir = args.work_dir
    if not work_dir and (not args.ref_dir or (args.cmd == "compare" and not args.out_dir)):
        owned_tmp = tempfile.TemporaryDirectory(prefix="viewer-oracle-v1-")
        work_dir = owned_tmp.name

    try:
        ref_dir = args.ref_dir or os.path.join(work_dir, "ref")
        if args.cmd == "generate":
            generate_refs(models_dir, ref_dir, blender)
            return 0
        out_dir = args.out_dir or os.path.join(work_dir, "blood_out")
        return cmd_compare(
            args.cli_bin,
            models_dir,
            ref_dir,
            out_dir,
            args.report_json,
            args.summary,
        )
    finally:
        if owned_tmp is not None:
            owned_tmp.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
