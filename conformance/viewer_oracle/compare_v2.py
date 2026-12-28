#!/usr/bin/env python3
"""Compare Blood viewer_oracle_cli against Blender 5.1.2 v2 references (KTX2 + HDR).

Enforces real pass/fail thresholds (IoU, bbox error, texture counts, luminance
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
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import oracle  # noqa: E402
import oracle_v2  # noqa: E402


def rgb_corr(ref_rgba: np.ndarray, got_rgba: np.ndarray) -> tuple:
    mask = (ref_rgba[:, :, 3] > 127) & (got_rgba[:, :, 3] > 127)
    if int(mask.sum()) <= 10:
        return (0.0, 0.0, 0.0, 0.0)
    rr = ref_rgba[mask, :3].astype(np.float64)
    gg = got_rgba[mask, :3].astype(np.float64)
    cs = []
    for c in range(3):
        r_flat = rr[:, c].std() <= 1e-3
        g_flat = gg[:, c].std() <= 1e-3
        if not r_flat and not g_flat:
            cs.append(float(np.corrcoef(rr[:, c], gg[:, c])[0, 1]))
        elif r_flat and g_flat:
            cs.append(1.0 if abs(rr[:, c].mean() - gg[:, c].mean()) < 40.0 else 0.0)
        else:
            cs.append(0.0)
    return (cs[0], cs[1], cs[2], float(sum(cs) / 3.0))


def mean_luma_fg(rgba: np.ndarray) -> float:
    mask = rgba[:, :, 3] > 127
    if not mask.any():
        return 0.0
    rgb = rgba[mask, :3].astype(np.float64)
    return float((rgb @ np.array([0.2126, 0.7152, 0.0722])).mean())


def evaluate_v2_case(m: dict, stats: dict, *, is_hdr: bool) -> list[str]:
    min_luma = 0.65 if is_hdr else 0.40
    reasons = []
    if m["ref_px"] <= 500:
        reasons.append(f"ref_px={m['ref_px']}<=500")
    if m["iou"] < 0.95:
        reasons.append(f"iou={m['iou']:.4f}<0.95")
    if m["bbox_err_px"] > 4:
        reasons.append(f"bbox_err={m['bbox_err_px']}>4")
    if m["got_px"] <= 500:
        reasons.append(f"got_px={m['got_px']}<=500")
    if m["fg_luma_corr"] < min_luma:
        reasons.append(f"luma_r={m['fg_luma_corr']:.4f}<{min_luma}")
    if int(stats.get("tex", 0)) <= 0 or int(stats.get("tex_skipped", -1)) != 0:
        reasons.append(f"tex={stats.get('tex', '?')}/skip={stats.get('tex_skipped', '?')}")
    return reasons


def evaluate_env_sensitivity(ref_rgba: np.ndarray, base_rgba: np.ndarray, got_rgba: np.ndarray, stats: dict) -> tuple[list[str], dict]:
    m = oracle.compare_pair(ref_rgba, got_rgba)
    vs_base = oracle.compare_pair(base_rgba, got_rgba)
    reasons = []
    if m["ref_px"] <= 500:
        reasons.append(f"ref_px={m['ref_px']}<=500")
    if m["iou"] < 0.95:
        reasons.append(f"iou={m['iou']:.4f}<0.95")
    if m["bbox_err_px"] > 4:
        reasons.append(f"bbox_err={m['bbox_err_px']}>4")
    if m["got_px"] <= 500:
        reasons.append(f"got_px={m['got_px']}<=500")
    if m["fg_luma_corr"] < 0.40:
        reasons.append(f"luma_r={m['fg_luma_corr']:.4f}<0.40")
    if vs_base["fg_luma_corr"] < 0.50:
        reasons.append(f"luma_r_vs_025={vs_base['fg_luma_corr']:.4f}<0.50")
    if int(stats.get("tex", 0)) <= 0 or int(stats.get("tex_skipped", -1)) != 0:
        reasons.append(f"tex={stats.get('tex', '?')}/skip={stats.get('tex_skipped', '?')}")

    base_luma = mean_luma_fg(base_rgba)
    got_luma = mean_luma_fg(got_rgba)
    luma_delta = got_luma - base_luma
    both = (base_rgba[:, :, 3] > 127) & (got_rgba[:, :, 3] > 127)
    rgb_mae_vs_base = (
        float(np.abs(got_rgba[both, :3].astype(np.float64) - base_rgba[both, :3].astype(np.float64)).mean())
        if both.any() else 0.0
    )
    if luma_delta < 15.0:
        reasons.append(f"luma_delta={luma_delta:.2f}<15.0")
    if rgb_mae_vs_base < 15.0:
        reasons.append(f"rgb_mae_vs_025={rgb_mae_vs_base:.2f}<15.0")
    info = {
        "ref_case": "damaged_helmet_hdr",
        "luma_env_025": round(base_luma, 2),
        "luma_env_100": round(got_luma, 2),
        "luma_delta": round(luma_delta, 2),
        "rgb_mae_vs_025": round(rgb_mae_vs_base, 2),
        "luma_corr_vs_ref": m["fg_luma_corr"],
        "luma_corr_vs_025": vs_base["fg_luma_corr"],
        "ok": (
            luma_delta >= 15.0
            and rgb_mae_vs_base >= 15.0
            and m["fg_luma_corr"] >= 0.40
            and vs_base["fg_luma_corr"] >= 0.50
        ),
    }
    return reasons, info


def checker_bg(w: int, h: int, cell: int = 12) -> np.ndarray:
    yy, xx = np.indices((h, w))
    grid = ((xx // cell) + (yy // cell)) % 2
    bg = np.where(grid[:, :, None] == 0, 38, 62).astype(np.uint8)
    return np.repeat(bg, 3, axis=2)


def composite_over_checker(rgba: np.ndarray) -> np.ndarray:
    h, w, _ = rgba.shape
    bg = checker_bg(w, h).astype(np.float32)
    a = rgba[:, :, 3:4].astype(np.float32) / 255.0
    rgb = rgba[:, :, :3].astype(np.float32)
    return np.clip(rgb * a + bg * (1.0 - a), 0, 255).astype(np.uint8)


def make_diff_panel(ref_rgba: np.ndarray, got_rgba: np.ndarray) -> np.ndarray:
    ref_m = ref_rgba[:, :, 3] > 127
    got_m = got_rgba[:, :, 3] > 127
    both = ref_m & got_m
    ref_only = ref_m & ~got_m
    got_only = got_m & ~ref_m
    out = np.full((ref_rgba.shape[0], ref_rgba.shape[1], 3), 20, dtype=np.uint8)
    diff = np.abs(ref_rgba[:, :, :3].astype(np.int16) - got_rgba[:, :, :3].astype(np.int16)).mean(axis=2)
    heat = np.clip(diff * 2.0, 0, 255).astype(np.uint8)
    out[both, 0] = heat[both]
    out[both, 1] = np.clip(40 + heat[both] // 2, 0, 255)
    out[both, 2] = np.clip(200 - heat[both] // 2, 0, 255)
    out[ref_only] = [255, 50, 50]
    out[got_only] = [50, 255, 120]
    return out


def make_overlap_panel(ref_rgba: np.ndarray, got_rgba: np.ndarray) -> np.ndarray:
    ref_m = ref_rgba[:, :, 3] > 127
    got_m = got_rgba[:, :, 3] > 127
    out = np.full((ref_rgba.shape[0], ref_rgba.shape[1], 3), 20, dtype=np.uint8)
    out[ref_m & got_m] = [180, 180, 180]
    out[ref_m & ~got_m] = [255, 60, 60]
    out[got_m & ~ref_m] = [60, 255, 120]
    return out


def load_font(size: int):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
        "/usr/share/fonts/dejavu/DejaVuSansMono.ttf",
    ):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                pass
    return ImageFont.load_default()


def run_case(cli_bin: str, c: dict, out_png: str, env_override=None, label_suffix="", base_rgba=None) -> dict:
    case_id = c["id"] + label_suffix
    if not os.path.exists(c["path"]):
        return {
            "id": case_id,
            "ok": False,
            "neg_ok": True,
            "error": f"missing model: {c['path']}",
            "env_strength": env_override,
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
    used_env = None
    if c.get("env_hdr"):
        used_env = float(c.get("env_strength", 1.0) if env_override is None else env_override)
        cmd.extend(["--hdr", c["env_hdr"], "--env-strength", str(used_env)])

    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        return {
            "id": case_id,
            "ok": False,
            "neg_ok": True,
            "error": "cli timed out after 180s",
            "env_strength": used_env,
        }
    if r.returncode != 0 or not os.path.exists(out_png):
        return {
            "id": case_id,
            "ok": False,
            "neg_ok": True,
            "error": (r.stdout + "\n" + r.stderr).strip(),
            "env_strength": used_env,
        }

    ref = oracle.read_rgba(c["ref_png"])
    got = oracle.read_rgba(out_png)
    m = oracle.compare_pair(ref, got)
    rc, gc, bc, mc = rgb_corr(ref, got)
    vflip_m = oracle.compare_pair(ref, got[::-1, :, :])
    stats = oracle.parse_cli_stats(r.stdout.strip())
    ref_m = ref[:, :, 3] > 127
    got_m = got[:, :, 3] > 127
    ref_mean = ref[ref_m, :3].mean(axis=0).round(1).tolist() if ref_m.any() else [0, 0, 0]
    got_mean = got[got_m, :3].mean(axis=0).round(1).tolist() if got_m.any() else [0, 0, 0]

    env_sensitivity = None
    compared_against_ref = f"{c['id']} ({c.get('render_engine', '')})"
    neg_accepted = []
    neg_metrics = {}
    if env_override is not None and base_rgba is not None:
        compared_against_ref = f"{c['id']} (env={c.get('env_strength', 1.0)} ref; checks --env-strength sensitivity)"
        reasons, env_sensitivity = evaluate_env_sensitivity(ref, base_rgba, got, stats)
        base_neg = oracle.make_negative_controls(got)
        flat_white = got.copy()
        fg_mask = flat_white[:, :, 3] > 127
        if fg_mask.any():
            flat_white[fg_mask] = [255, 255, 255, 255]
        else:
            flat_white[:, :] = [255, 255, 255, 255]
        neg_set = {
            **base_neg,
            "flat_white": flat_white,
            "copy_of_025": base_rgba.copy(),
        }
        for neg_name, neg_img in neg_set.items():
            neg_r, _ = evaluate_env_sensitivity(ref, base_rgba, neg_img, stats)
            nm = oracle.compare_pair(ref, neg_img)
            neg_metrics[neg_name] = {"iou": nm["iou"], "luma_r": nm["fg_luma_corr"], "rejected": len(neg_r) > 0}
            if not neg_r:
                neg_accepted.append(neg_name)
    else:
        is_hdr = bool(c.get("env_hdr"))
        reasons = evaluate_v2_case(m, stats, is_hdr=is_hdr)
        for neg_name, neg_img in oracle.make_negative_controls(got).items():
            nm = oracle.compare_pair(ref, neg_img)
            neg_r = evaluate_v2_case(nm, stats, is_hdr=is_hdr)
            neg_metrics[neg_name] = {"iou": nm["iou"], "luma_r": nm["fg_luma_corr"], "rejected": len(neg_r) > 0}
            if not neg_r:
                neg_accepted.append(neg_name)

    neg_ok = len(neg_accepted) == 0
    if not neg_ok:
        reasons.append(f"neg_accepted={neg_accepted}")

    out = {
        "id": case_id,
        "engine": c.get("render_engine", ""),
        "compared_against_ref": compared_against_ref,
        "env_strength": used_env,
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
    if env_sensitivity is not None:
        out["env_sensitivity"] = env_sensitivity
    return out


def save_contact_sheet(rows: list, out_path: str):
    pw, ph = 320, 240
    header_h = 34
    row_hdr_h = 24
    pad = 8
    cols = 4
    total_w = pad + cols * (pw + pad)
    total_h = header_h + len(rows) * (row_hdr_h + ph + pad) + pad
    canvas = Image.new("RGB", (total_w, total_h), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    f_hdr = load_font(15)
    f_row = load_font(12)

    col_titles = [
        "Blender 5.1.2 Ref",
        "Blood Render",
        "Silhouette (gray=both red=ref grn=blood)",
        "RGB |Diff| x2 (red=ref grn=blood)",
    ]
    for ci, title in enumerate(col_titles):
        draw.text((pad + ci * (pw + pad) + 4, 8), title, fill=(230, 234, 242), font=f_hdr)

    y = header_h
    for r in rows:
        if "metrics" not in r:
            txt = f"{r['id']}  FAILED: {r.get('error', '')[:120]}"
            draw.text((pad, y + 4), txt, fill=(255, 90, 90), font=f_row)
            y += row_hdr_h + ph + pad
            continue
        m = r["metrics"]
        st = r["stats"]
        env_tag = f" env={r['env_strength']}" if r["env_strength"] is not None else ""
        status = "PASS" if r["ok"] else "FAIL"
        txt = (
            f"{status} {r['id']}{env_tag} [{r['engine']}]  "
            f"iou={m['iou']:.4f} bbox_err={m['bbox_err_px']}px px={m['got_px']}/{m['ref_px']} "
            f"mae={m['fg_color_mae']:.1f} luma_r={m['fg_luma_corr']:+.3f} rgb_r={r['rgb_corr']['mean']:+.3f} "
            f"tex={st.get('tex', '?')}/skip={st.get('tex_skipped', '?')} "
            f"render={st.get('render_ms', 0):.1f}ms bake={st.get('bake_ms', 0):.1f}ms"
        )
        draw.text((pad, y + 4), txt, fill=(215, 224, 240) if r["ok"] else (255, 110, 110), font=f_row)
        y += row_hdr_h

        panels = [
            composite_over_checker(r["ref_arr"]),
            composite_over_checker(r["got_arr"]),
            make_overlap_panel(r["ref_arr"], r["got_arr"]),
            make_diff_panel(r["ref_arr"], r["got_arr"]),
        ]
        for ci, p in enumerate(panels):
            canvas.paste(Image.fromarray(p, mode="RGB"), (pad + ci * (pw + pad), y))
        y += ph + pad

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    canvas.save(out_path)


def write_summary(path: str, rows: list[dict]):
    lines = [
        "### Blender Visual Oracle v2 (KTX2 + HDR IBL)",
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
    ap = argparse.ArgumentParser(description="Compare viewer_oracle_cli against Blender v2 refs")
    ap.add_argument("cli_bin")
    ap.add_argument("--models-dir", default="")
    ap.add_argument("--hdr-dir", default="")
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
    if not work_dir and (not args.out_dir or not args.hdr_dir):
        owned_tmp = tempfile.TemporaryDirectory(prefix="viewer-compare-v2-")
        work_dir = owned_tmp.name

    try:
        out_dir = args.out_dir or os.path.join(work_dir, "blood_out_v2")
        os.makedirs(out_dir, exist_ok=True)
        env_hdr_path = oracle_v2.resolve_env_hdr(args.hdr_dir, work_dir)
        data = oracle_v2.load_refs_v2(models_dir, env_hdr_path, args.ref_dir)
        cases = data["cases"]
        if not cases:
            print("ERROR: zero v2 cases loaded", file=sys.stderr)
            return 1

        rows = []
        for c in cases:
            out_png = os.path.join(out_dir, f"{c['id']}.png")
            base_row = run_case(args.cli_bin, c, out_png)
            rows.append(base_row)
            if c.get("env_hdr") and c.get("env_strength", 1.0) != 1.0:
                out_png_1 = os.path.join(out_dir, f"{c['id']}_env1.png")
                base_arr = base_row.get("got_arr")
                if base_arr is None:
                    rows.append({
                        "id": f"{c['id']}_env1.0",
                        "ok": False,
                        "neg_ok": True,
                        "error": f"baseline {c['id']} failed; cannot verify env sensitivity",
                    })
                else:
                    rows.append(run_case(
                        args.cli_bin, c, out_png_1,
                        env_override=1.0, label_suffix="_env1.0", base_rgba=base_arr,
                    ))

        if args.sheet:
            save_contact_sheet(rows, args.sheet)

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
            env_tag = ""
            if "env_sensitivity" in r:
                es = r["env_sensitivity"]
                env_tag = f" [dluma={es['luma_delta']:+.1f} dmae={es['rgb_mae_vs_025']:.1f} lr025={es['luma_corr_vs_025']:+.3f}]"
            reason_s = f" [{', '.join(r['fail_reasons'])}]" if r["fail_reasons"] else ""
            print(
                f"  {'PASS' if r['ok'] else 'FAIL'} {r['id']:28s} env={str(r['env_strength']):4s} "
                f"iou={m['iou']:.4f} bbox={m['bbox_err_px']:2d}px px={m['got_px']}/{m['ref_px']} "
                f"mae={m['fg_color_mae']:5.1f} luma_r={m['fg_luma_corr']:+.4f} "
                f"rgb_r={r['rgb_corr']['mean']:+.4f} tex={st.get('tex', '?')}/{st.get('tex_skipped', '?')} "
                f"load={st.get('load_ms', 0):.1f}ms bake={st.get('bake_ms', 0):.1f}ms "
                f"render={st.get('render_ms', 0):.1f}ms "
                f"(neg blank={r['neg_blank_iou']:.3f} vflip={r['neg_vflip_iou']:.3f}){env_tag}{reason_s}"
            )
            json_rows.append({k: v for k, v in r.items() if k not in ("ref_arr", "got_arr")})

        if args.sheet:
            print(f"Contact sheet: {args.sheet}")
        if args.report_json:
            os.makedirs(os.path.dirname(os.path.abspath(args.report_json)), exist_ok=True)
            with open(args.report_json, "w") as f:
                json.dump(
                    {
                        "schema": data.get("schema", "viewer_oracle_v2"),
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
