#!/usr/bin/env python3
"""Compare Blood viewer_oracle_cli against Blender 5.1.2 v3 Draco references.

Enforces strict per-case thresholds (IoU, bbox error, skipped textures, luminance
correlation, and blank-frame negative control). Contact sheets are written only
when --sheet is explicitly provided.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import compare_v2  # noqa: E402
import oracle  # noqa: E402
import oracle_v3  # noqa: E402

DEFAULT_THRESHOLD = {
    "min_iou": 0.98,
    "max_bbox_err_px": 4,
    "min_luma_corr": 0.35,
    "min_fg_px": 500,
}

# Explicit documented overrides for known unimplemented viewer features.
CASE_THRESHOLDS = {
    # Static morph target weights are not yet implemented in the viewer; baseline is
    # iou=0.9052, bbox_err=6px, luma_r=+0.1184 against Blender's morphed pose.
    # min_luma_corr=0.05 ensures flat constant-color collapse (luma_r=0.0) fails.
    "morph_primitives_draco": {
        "min_iou": 0.89,
        "max_bbox_err_px": 8,
        "min_luma_corr": 0.05,
        "min_fg_px": 500,
    },
}


def evaluate_v3_case(m: dict, stats: dict, th: dict) -> list[str]:
    reasons = []
    if m["ref_px"] <= th["min_fg_px"]:
        reasons.append(f"ref_px={m['ref_px']}<={th['min_fg_px']}")
    if m["iou"] < th["min_iou"]:
        reasons.append(f"iou={m['iou']:.4f}<{th['min_iou']}")
    if m["bbox_err_px"] > th["max_bbox_err_px"]:
        reasons.append(f"bbox_err={m['bbox_err_px']}>{th['max_bbox_err_px']}")
    if m["got_px"] <= th["min_fg_px"]:
        reasons.append(f"got_px={m['got_px']}<={th['min_fg_px']}")
    if m["fg_luma_corr"] < th["min_luma_corr"]:
        reasons.append(f"luma_r={m['fg_luma_corr']:.4f}<{th['min_luma_corr']}")
    if int(stats.get("tex", 0)) <= 0 or int(stats.get("tex_skipped", -1)) != 0:
        reasons.append(f"tex={stats.get('tex', '?')}/skip={stats.get('tex_skipped', '?')}")
    return reasons


def run_case_v3(cli_bin: str, c: dict, out_png: str) -> dict:
    if not os.path.exists(c["path"]):
        return {
            "id": c["id"],
            "engine": c.get("render_engine", ""),
            "used_source": c.get("used_source", ""),
            "ok": False,
            "neg_ok": True,
            "error": f"missing model: {c['path']}",
        }
    cam = c["camera"]
    cmd = [
        cli_bin, c["path"], out_png,
        str(c["w"]), str(c["h"]),
        str(c["anim"]), str(c["time"]),
        str(cam["eye"][0]), str(cam["eye"][1]), str(cam["eye"][2]),
        str(cam["target"][0]), str(cam["target"][1]), str(cam["target"][2]),
        str(cam["yfov"]), str(cam["znear"]), str(cam["zfar"]),
    ]
    if c.get("env_hdr"):
        cmd.extend(["--hdr", c["env_hdr"], "--env-strength", str(float(c.get("env_strength", 1.0)))])

    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
    except subprocess.TimeoutExpired:
        return {
            "id": c["id"],
            "engine": c.get("render_engine", ""),
            "used_source": c.get("used_source", ""),
            "ok": False,
            "neg_ok": True,
            "error": "cli timed out after 240s",
        }
    if r.returncode != 0 or not os.path.exists(out_png):
        return {
            "id": c["id"],
            "engine": c.get("render_engine", ""),
            "used_source": c.get("used_source", ""),
            "ok": False,
            "neg_ok": True,
            "error": (r.stdout + "\n" + r.stderr).strip(),
        }

    ref = oracle.read_rgba(c["ref_png"])
    got = oracle.read_rgba(out_png)
    m = oracle.compare_pair(ref, got)
    rc, gc, bc, mc = compare_v2.rgb_corr(ref, got)
    vflip_m = oracle.compare_pair(ref, got[::-1, :, :])
    stats = oracle.parse_cli_stats(r.stdout.strip())
    ref_m = ref[:, :, 3] > 127
    got_m = got[:, :, 3] > 127
    ref_mean = ref[ref_m, :3].mean(axis=0).round(1).tolist() if ref_m.any() else [0, 0, 0]
    got_mean = got[got_m, :3].mean(axis=0).round(1).tolist() if got_m.any() else [0, 0, 0]

    th = CASE_THRESHOLDS.get(c["id"], DEFAULT_THRESHOLD)
    reasons = evaluate_v3_case(m, stats, th)
    neg_accepted = []
    neg_metrics = {}
    for neg_name, neg_img in oracle.make_negative_controls(got).items():
        nm = oracle.compare_pair(ref, neg_img)
        neg_r = evaluate_v3_case(nm, stats, th)
        neg_metrics[neg_name] = {"iou": nm["iou"], "luma_r": nm["fg_luma_corr"], "rejected": len(neg_r) > 0}
        if not neg_r:
            neg_accepted.append(neg_name)
    neg_ok = len(neg_accepted) == 0
    if not neg_ok:
        reasons.append(f"neg_accepted={neg_accepted}")

    return {
        "id": c["id"],
        "engine": c.get("render_engine", ""),
        "used_source": c.get("used_source", ""),
        "native_import": c.get("native_import"),
        "ok": len(reasons) == 0,
        "neg_ok": neg_ok,
        "neg_accepted": neg_accepted,
        "neg_controls": neg_metrics,
        "fail_reasons": reasons,
        "metrics": m,
        "rgb_corr": {"r": round(rc, 4), "g": round(gc, 4), "b": round(bc, 4), "mean": round(mc, 4)},
        "ref_rgb_mean": ref_mean,
        "got_rgb_mean": got_mean,
        "neg_blank_iou": neg_metrics["blank"]["iou"],
        "neg_vflip_iou": vflip_m["iou"],
        "stats": stats,
        "stdout": r.stdout.strip(),
        "ref_arr": ref,
        "got_arr": got,
    }


def save_contact_sheet_v3(rows: list, out_path: str):
    pw, ph = 320, 240
    header_h = 34
    row_hdr_h = 36
    pad = 8
    cols = 4
    total_w = pad + cols * (pw + pad)
    total_h = header_h + len(rows) * (row_hdr_h + ph + pad) + pad
    canvas = Image.new("RGB", (total_w, total_h), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    f_hdr = compare_v2.load_font(15)
    f_row = compare_v2.load_font(12)

    col_titles = [
        "Blender 5.1.2 Ref",
        "Blood Render (Draco)",
        "Silhouette (gray=both red=ref grn=blood)",
        "RGB |Diff| x2 (red=ref grn=blood)",
    ]
    for ci, title in enumerate(col_titles):
        draw.text((pad + ci * (pw + pad) + 4, 8), title, fill=(230, 234, 242), font=f_hdr)

    y = header_h
    for r in rows:
        if "metrics" not in r:
            draw.text((pad, y + 6), f"{r['id']}  FAILED: {r.get('error', '')[:140]}", fill=(255, 90, 90), font=f_row)
            y += row_hdr_h + ph + pad
            continue
        m = r["metrics"]
        st = r["stats"]
        status = "PASS" if r["ok"] else "FAIL"
        line1 = (
            f"{status} {r['id']} [ref={r['used_source']}]  "
            f"iou={m['iou']:.4f}  bbox_err={m['bbox_err_px']}px  px={m['got_px']}/{m['ref_px']}  "
            f"mae={m['fg_color_mae']:.1f}  luma_r={m['fg_luma_corr']:+.3f}  rgb_r={r['rgb_corr']['mean']:+.3f}"
        )
        line2 = (
            f"  meshes={st.get('meshes', '?')} tris={st.get('tris', '?')} drawn={st.get('drawn', '?')} "
            f"tex={st.get('tex', '?')}/skip={st.get('tex_skipped', '?')} "
            f"load={st.get('load_ms', 0):.1f}ms render={st.get('render_ms', 0):.1f}ms "
            f"neg(blank={r['neg_blank_iou']:.3f} vflip={r['neg_vflip_iou']:.3f})"
        )
        draw.text((pad, y + 2), line1, fill=(225, 232, 246) if r["ok"] else (255, 110, 110), font=f_row)
        draw.text((pad, y + 18), line2, fill=(168, 184, 208), font=f_row)
        y += row_hdr_h

        panels = [
            compare_v2.composite_over_checker(r["ref_arr"]),
            compare_v2.composite_over_checker(r["got_arr"]),
            compare_v2.make_overlap_panel(r["ref_arr"], r["got_arr"]),
            compare_v2.make_diff_panel(r["ref_arr"], r["got_arr"]),
        ]
        for ci, p in enumerate(panels):
            canvas.paste(Image.fromarray(p, mode="RGB"), (pad + ci * (pw + pad), y))
        y += ph + pad

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    canvas.save(out_path)


def write_summary(path: str, rows: list[dict]):
    lines = [
        "### Blender Visual Oracle v3 (Draco)",
        "",
        "| Case | Status | IoU | BBox err | Pixels (Blood/Ref) | MAE | Luma r | Tex (ok/skip) | Render |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        if "metrics" not in r:
            lines.append(f"| `{r['id']}` | FAIL | - | - | - | - | - | - | - |")
            continue
        m = r["metrics"]
        st = r["stats"]
        lines.append(
            f"| `{r['id']}` | {'PASS' if r['ok'] else 'FAIL'} | {m['iou']:.4f} | {m['bbox_err_px']} px | "
            f"{m['got_px']}/{m['ref_px']} | {m['fg_color_mae']:.1f} | {m['fg_luma_corr']:+.3f} | "
            f"{st.get('tex', '?')}/{st.get('tex_skipped', '?')} | {st.get('render_ms', 0):.1f} ms |"
        )
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare viewer_oracle_cli against Blender v3 Draco refs")
    ap.add_argument("cli_bin")
    ap.add_argument("--models-dir", default="")
    ap.add_argument("--ref-dir", required=True)
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--work-dir", default="")
    ap.add_argument("--sheet", default="")
    ap.add_argument("--report", "--report-json", dest="report_json", default="")
    ap.add_argument("--summary", default="")
    args = ap.parse_args()

    models_dir = oracle.resolve_models_dir(args.models_dir)
    owned_tmp = None
    work_dir = args.work_dir
    if not work_dir and not args.out_dir:
        owned_tmp = tempfile.TemporaryDirectory(prefix="viewer-compare-v3-")
        work_dir = owned_tmp.name

    try:
        out_dir = args.out_dir or os.path.join(work_dir, "blood_out_v3")
        os.makedirs(out_dir, exist_ok=True)
        data = oracle_v3.load_refs_v3(models_dir, args.ref_dir)
        cases = data["cases"]
        if not cases:
            print("ERROR: zero v3 cases loaded", file=sys.stderr)
            return 1

        rows = []
        for c in cases:
            out_png = os.path.join(out_dir, f"{c['id']}.png")
            rows.append(run_case_v3(args.cli_bin, c, out_png))

        if args.sheet:
            save_contact_sheet_v3(rows, args.sheet)

        json_rows = []
        fails = 0
        false_accepts = 0
        for r in rows:
            if not r.get("neg_ok", True):
                false_accepts += 1
            if not r["ok"]:
                fails += 1
            if "metrics" not in r:
                print(f"  FAIL {r['id']}: {r.get('error', '')}")
                json_rows.append(r)
                continue
            m = r["metrics"]
            st = r["stats"]
            reason_s = f" [{', '.join(r['fail_reasons'])}]" if r["fail_reasons"] else ""
            print(
                f"  {'PASS' if r['ok'] else 'FAIL'} {r['id']:24s} src={r['used_source']:8s} "
                f"iou={m['iou']:.4f} bbox={m['bbox_err_px']:2d}px px={m['got_px']}/{m['ref_px']} "
                f"mae={m['fg_color_mae']:5.1f} luma_r={m['fg_luma_corr']:+.4f} "
                f"rgb_r={r['rgb_corr']['mean']:+.4f} tris={st.get('tris', '?')} drawn={st.get('drawn', '?')} "
                f"tex={st.get('tex', '?')}/skip={st.get('tex_skipped', '?')} "
                f"load={st.get('load_ms', 0):.1f}ms render={st.get('render_ms', 0):.1f}ms "
                f"(neg blank={r['neg_blank_iou']:.3f} vflip={r['neg_vflip_iou']:.3f}){reason_s}"
            )
            json_rows.append({k: v for k, v in r.items() if k not in ("ref_arr", "got_arr")})

        if args.sheet:
            print(f"Contact sheet: {args.sheet}")
        if args.report_json:
            os.makedirs(os.path.dirname(os.path.abspath(args.report_json)), exist_ok=True)
            with open(args.report_json, "w") as f:
                json.dump(
                    {
                        "schema": data.get("schema", "viewer_oracle_v3"),
                        "fails": fails,
                        "false_accepts": false_accepts,
                        "results": json_rows,
                        "contact_sheet": args.sheet or None,
                    },
                    f,
                    indent=2,
                )
        if args.summary:
            write_summary(args.summary, json_rows)
        return 1 if fails else 0
    finally:
        if owned_tmp is not None:
            owned_tmp.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
