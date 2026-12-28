#!/usr/bin/env python3
"""One-command conformance orchestrator for blood-gltf-viewer.

Runs:
  1. WASM build (live web/) + zero-import binary verification
  2. Node.js WASM smoke test (live web/gl_backend.js parseBsvn + viewer_eval_pose on 18 Draco + core models)
  3. Blender 5.1.2 visual oracle suites v1 (core + skinning + meshopt), v2 (KTX2 + HDR IBL), v3 (Draco)

External model assets are pinned in conformance/pinned-commits.json and fetched
on demand with --fetch (shallow --filter=blob:none + sparse-checkout + exact SHA check).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_REPO_ROOT = os.path.abspath(os.path.join(HERE, ".."))
PINS_PATH = os.path.join(HERE, "pinned-commits.json")


def run(cmd: list[str], cwd: str | None = None, capture: bool = False) -> subprocess.CompletedProcess:
    print(f"+ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=capture, check=False)


def get_version_line(cmd: list[str]) -> str:
    try:
        r = subprocess.run(cmd, text=True, capture_output=True, check=False)
    except (OSError, subprocess.SubprocessError):
        return "unavailable"
    if r.returncode != 0:
        return "unavailable"
    text = (r.stdout or r.stderr).strip()
    return text.splitlines()[0] if text else "unknown"


def get_git_commit(repo_root: str) -> str:
    try:
        r = subprocess.run(
            ["git", "-C", repo_root, "rev-parse", "HEAD"],
            text=True, capture_output=True, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return r.stdout.strip() if r.returncode == 0 else "unknown"


def fetch_gltf_samples(cache_dir: str, pin: dict) -> str:
    url = pin["url"]
    commit = pin["commit"]
    sparse_paths = pin["sparse_paths"]
    models_subdir = pin.get("models_subdir", "Models")
    dest = os.path.join(cache_dir, "glTF-Sample-Assets")
    models_dir = os.path.join(dest, models_subdir)

    if os.path.isdir(os.path.join(dest, ".git")):
        head = get_git_commit(dest)
        all_present = all(os.path.isdir(os.path.join(dest, p)) for p in sparse_paths)
        if head == commit and all_present:
            print(f"Using cached glTF-Sample-Assets at {commit[:12]}")
            return models_dir
        shutil.rmtree(dest)

    os.makedirs(cache_dir, exist_ok=True)
    r = run(["git", "init", dest])
    if r.returncode != 0:
        raise RuntimeError("git init failed for glTF-Sample-Assets")
    if run(["git", "-C", dest, "remote", "add", "origin", url]).returncode != 0:
        raise RuntimeError("git remote add failed")
    if run(["git", "-C", dest, "sparse-checkout", "init", "--cone"]).returncode != 0:
        raise RuntimeError("git sparse-checkout init failed")
    if run(["git", "-C", dest, "sparse-checkout", "set", *sparse_paths]).returncode != 0:
        raise RuntimeError("git sparse-checkout set failed")
    if run(["git", "-C", dest, "fetch", "--depth", "1", "--filter=blob:none", "origin", commit]).returncode != 0:
        raise RuntimeError(f"git fetch failed for {commit}")
    if run(["git", "-C", dest, "checkout", "--detach", commit]).returncode != 0:
        raise RuntimeError(f"git checkout failed for {commit}")

    got = get_git_commit(dest)
    if got != commit:
        raise RuntimeError(f"glTF-Sample-Assets SHA mismatch: got {got}, expected {commit}")
    missing = [p for p in sparse_paths if not os.path.isdir(os.path.join(dest, p))]
    if missing:
        raise RuntimeError(f"sparse checkout missing paths: {missing}")
    return models_dir


def copy_render_sources(src_render: str, dst_render: str) -> None:
    ignore = shutil.ignore_patterns(
        ".blood-cache", "target", "__pycache__", "*.pyc", "*.wasm", "*.o", "*.so", "*.dylib", "*.a",
        "bench", "*_bench.blood",
    )
    shutil.copytree(src_render, dst_render, ignore=ignore)


def build_oracle_cli(repo_root: str, work_dir: str) -> str:
    ws_dir = os.path.join(work_dir, "oracle_ws")
    if os.path.exists(ws_dir):
        shutil.rmtree(ws_dir)
    os.makedirs(ws_dir)
    with open(os.path.join(ws_dir, "workspace.blood"), "w") as f:
        f.write('Workspace {\n    members: ["render", "cli"]\n}\n')
    copy_render_sources(os.path.join(repo_root, "render"), os.path.join(ws_dir, "render"))
    shutil.copytree(
        os.path.join(HERE, "viewer_oracle", "cli"),
        os.path.join(ws_dir, "cli"),
    )
    lock_src = os.path.join(repo_root, "package.lock")
    if os.path.exists(lock_src):
        shutil.copy2(lock_src, os.path.join(ws_dir, "package.lock"))
    fr = run(["blood", "pkg", "fetch"], cwd=ws_dir)
    if fr.returncode != 0:
        raise RuntimeError(f"Failed to fetch dependencies for viewer_oracle_cli (rc={fr.returncode})")
    cli_out = os.path.join(work_dir, "viewer_oracle_cli")
    r = run(["blood", "build", "--release", "-o", cli_out], cwd=os.path.join(ws_dir, "cli"))
    if r.returncode != 0 or not os.path.exists(cli_out):
        raise RuntimeError(f"Failed to build viewer_oracle_cli (rc={r.returncode})")
    return cli_out


def write_summary_md(path: str, report: dict) -> None:
    t = report["totals"]
    lines = [
        f"## blood-gltf-viewer Conformance — **{report['overall_status']}**",
        "",
        f"- Commit: `{report['commit']}`",
        f"- Blood: `{report['blood_version']}`",
        f"- Blender: `{report['blender_version']}`",
        f"- Totals: **{t['passed']} / {t['total']} passed**, {t['failed']} failed, {t['skipped']} skipped, {t['false_accepts']} false accepts",
        "",
        "| Suite | Status | Passed / Total | Failed | False Accepts | Notes |",
        "|---|---|---:|---:|---:|---|",
    ]
    for name, s in report["suites"].items():
        lines.append(
            f"| `{name}` | **{s['status']}** | {s['passed']} / {s['total']} | "
            f"{s['failed']} | {s['false_accepts']} | {s.get('notes', '')} |"
        )
    if report.get("error"):
        lines.extend(["", f"Error: `{report['error']}`"])
    out_abs = os.path.abspath(path)
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)
    gh_summary = os.environ.get("GITHUB_STEP_SUMMARY", "")
    append = bool(gh_summary and out_abs == os.path.abspath(gh_summary))
    with open(out_abs, "a" if append else "w") as f:
        if append:
            f.write("\n")
        f.write("\n".join(lines) + "\n")


def clear_stale_work_outputs(work_dir: str) -> None:
    for fname in ("wasm_smoke.json", "report_v1.json", "report_v2.json", "report_v3.json", "gltf_web_viewer.wasm", "viewer_oracle_cli"):
        p = os.path.join(work_dir, fname)
        if os.path.exists(p):
            os.unlink(p)
    for dname in ("blood_out_v1", "blood_out_v2", "blood_out_v3"):
        p = os.path.join(work_dir, dname)
        if os.path.isdir(p):
            shutil.rmtree(p)


def write_report(report_path: str, summary_path: str, report: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    if summary_path:
        write_summary_md(summary_path, report)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run full blood-gltf-viewer conformance suite")
    ap.add_argument("--repo-root", default=DEFAULT_REPO_ROOT)
    ap.add_argument("--models-dir", default="")
    ap.add_argument("--fetch", action="store_true", help="Fetch pinned glTF-Sample-Assets sparse checkout")
    ap.add_argument("--cache-dir", default=os.path.join(HERE, ".cache"))
    ap.add_argument("--hdr-dir", default="", help="Optional dir containing hdr_sun_rle.hdr (else generated)")
    ap.add_argument("--blender", default=os.environ.get("BLENDER", "blender"))
    ap.add_argument("--ref-v1", default="")
    ap.add_argument("--ref-v2", default="")
    ap.add_argument("--ref-v3", default="")
    ap.add_argument("--work-dir", default="")
    ap.add_argument("--sheet-dir", default="", help="Optional directory to write v2/v3 contact sheets")
    ap.add_argument("--skip-blender", action="store_true", help="Opt-in: skip Blender visual oracle suites")
    ap.add_argument("--quick", action="store_true", help="Run quick subset in wasm_smoke.mjs")
    ap.add_argument("--report", default="conformance-report.json")
    ap.add_argument("--summary", default="")
    args = ap.parse_args()

    repo_root = os.path.abspath(args.repo_root)
    with open(PINS_PATH, "r") as f:
        pins = json.load(f)

    blood_version = get_version_line(["blood", "--version"])
    blender_version = "skipped" if args.skip_blender else get_version_line([args.blender, "--version"])
    suites: dict[str, dict] = {}
    totals = {"total": 0, "passed": 0, "failed": 0, "skipped": 0, "false_accepts": 0}

    def fail_report(msg: str, rc: int = 1) -> int:
        print(f"ERROR: {msg}", file=sys.stderr)
        totals["failed"] += 1
        totals["total"] += 1
        report = {
            "schema": "blood-conformance-report-v1",
            "repo": "TON14/blood-gltf-viewer",
            "commit": get_git_commit(repo_root),
            "blood_version": blood_version,
            "blender_version": blender_version,
            "pinned_commits": pins,
            "suites": suites,
            "totals": totals,
            "overall_status": "FAIL",
            "error": msg,
        }
        write_report(args.report, args.summary, report)
        return rc

    if args.models_dir:
        models_dir = os.path.abspath(args.models_dir)
    elif args.fetch:
        try:
            models_dir = fetch_gltf_samples(os.path.abspath(args.cache_dir), pins["upstreams"]["glTF-Sample-Assets"])
        except Exception as exc:
            return fail_report(f"fetch failed: {exc}")
    else:
        return fail_report("provide --models-dir or --fetch", rc=2)

    if not os.path.isdir(models_dir):
        return fail_report(f"models directory does not exist: {models_dir}", rc=2)

    owned_tmp = None
    work_dir = os.path.abspath(args.work_dir) if args.work_dir else ""
    if not work_dir:
        owned_tmp = tempfile.TemporaryDirectory(prefix="blood-viewer-conf-")
        work_dir = owned_tmp.name
    os.makedirs(work_dir, exist_ok=True)
    clear_stale_work_outputs(work_dir)

    oracle_dir = os.path.join(HERE, "viewer_oracle")

    def record(name: str, passed: int, failed: int, skipped: int = 0, false_accepts: int = 0, notes: str = "", details=None):
        total = passed + failed
        status = "PASS" if (failed == 0 and false_accepts == 0 and total > 0) else "FAIL"
        suites[name] = {
            "status": status,
            "total": total,
            "passed": passed,
            "failed": failed,
            "skipped": skipped,
            "false_accepts": false_accepts,
            "notes": notes,
        }
        if details is not None:
            suites[name]["details"] = details
        totals["total"] += total
        totals["passed"] += passed
        totals["failed"] += failed
        totals["skipped"] += skipped
        totals["false_accepts"] += false_accepts

    try:
        # 1. Build WASM + verify 0 imports
        wasm_path = os.path.join(work_dir, "gltf_web_viewer.wasm")
        r = run(
            [
                "blood", "build", "gltf-web-viewer",
                "--target", "wasm32-unknown-unknown",
                "--emit", "cdylib",
                "--release", "--opt", "z",
                "-o", wasm_path,
            ],
            cwd=repo_root,
        )
        if r.returncode != 0 or not os.path.exists(wasm_path):
            record("wasm_imports", 0, 1, notes="WASM build failed")
        else:
            imp_r = run(
                [sys.executable, os.path.join(HERE, "check_wasm_imports.py"), "--json", wasm_path],
                capture=True,
            )
            if imp_r.returncode == 0:
                imp_info = json.loads(imp_r.stdout)
                record(
                    "wasm_imports", 1, 0,
                    notes=f"raw={imp_info['raw_bytes']} B, gzip={imp_info['gzip_bytes']} B, imports=0",
                    details=imp_info,
                )
            else:
                sys.stderr.write(imp_r.stderr)
                record("wasm_imports", 0, 1, notes="WASM import verification failed")

            # 2. Node.js WASM smoke test
            smoke_json = os.path.join(work_dir, "wasm_smoke.json")
            smoke_cmd = [
                "node", os.path.join(oracle_dir, "wasm_smoke.mjs"),
                "--wasm", wasm_path,
                "--gl-backend", os.path.join(repo_root, "web", "gl_backend.js"),
                "--models-dir", models_dir,
                "--report", smoke_json,
            ]
            if args.quick:
                smoke_cmd.append("--quick")
            sr = run(smoke_cmd)
            if os.path.exists(smoke_json):
                with open(smoke_json, "r") as f:
                    sd = json.load(f)
                p_cnt = sum(1 for x in sd["results"] if x["status"] in ("pass", "expected_reject_pass"))
                f_cnt = sum(1 for x in sd["results"] if x["status"] == "fail")
                sk_cnt = sum(1 for x in sd["results"] if x["status"] == "skipped")
                if sr.returncode != 0 and f_cnt == 0:
                    f_cnt = 1
                record(
                    "wasm_smoke", p_cnt, f_cnt, sk_cnt, int(sd.get("false_accepts", 0)),
                    notes=f"draco={sd['draco_passed']}/{sd['draco_total']} (+{sd['draco_expected_reject']} expected EXT_texture_webp reject)",
                    details=sd,
                )
            else:
                record("wasm_smoke", 0, 1, notes=f"smoke exited rc={sr.returncode} without report")

        # 3. Blender visual oracle suites (v1, v2, v3)
        if not args.skip_blender:
            cli_bin = build_oracle_cli(repo_root, work_dir)
            py = sys.executable

            # v1
            ref_v1 = os.path.abspath(args.ref_v1) if args.ref_v1 else os.path.join(work_dir, "ref_v1")
            v1_ok_gen = True
            if not args.ref_v1:
                if os.path.isdir(ref_v1):
                    shutil.rmtree(ref_v1)
                gr1 = run([
                    py, os.path.join(oracle_dir, "oracle.py"), "generate",
                    "--models-dir", models_dir, "--ref-dir", ref_v1, "--blender", args.blender,
                ])
                v1_ok_gen = gr1.returncode == 0
            if not v1_ok_gen:
                record("blender_oracle_v1", 0, 1, notes="v1 ref generation failed")
            else:
                v1_json = os.path.join(work_dir, "report_v1.json")
                cr1 = run([
                    py, os.path.join(oracle_dir, "oracle.py"), "compare", cli_bin,
                    "--models-dir", models_dir, "--ref-dir", ref_v1,
                    "--out-dir", os.path.join(work_dir, "blood_out_v1"),
                    "--report", v1_json,
                ])
                if os.path.exists(v1_json):
                    with open(v1_json, "r") as f:
                        d1 = json.load(f)
                    res1 = d1["results"]
                    p1 = sum(1 for x in res1 if x["ok"]) + (1 if d1["cesium_motion"]["ok"] else 0)
                    f1 = sum(1 for x in res1 if not x["ok"]) + (0 if d1["cesium_motion"]["ok"] else 1)
                    if cr1.returncode != 0 and f1 == 0:
                        f1 = 1
                    record(
                        "blender_oracle_v1", p1, f1, 0, int(d1.get("false_accepts", 0)),
                        notes=f"cesium_motion blood={d1['cesium_motion']['blood_iou']:.4f} vs ref={d1['cesium_motion']['blender_iou']:.4f}",
                        details=d1,
                    )
                else:
                    record("blender_oracle_v1", 0, 1, notes=f"v1 compare exited rc={cr1.returncode}")

            # v2 (KTX2 + HDR IBL)
            ref_v2 = os.path.abspath(args.ref_v2) if args.ref_v2 else os.path.join(work_dir, "ref_v2")
            hdr_args = ["--hdr-dir", os.path.abspath(args.hdr_dir)] if args.hdr_dir else []
            v2_ok_gen = True
            if not args.ref_v2:
                if os.path.isdir(ref_v2):
                    shutil.rmtree(ref_v2)
                gr2 = run([
                    py, os.path.join(oracle_dir, "oracle_v2.py"), "generate",
                    "--models-dir", models_dir, *hdr_args,
                    "--ref-dir", ref_v2, "--work-dir", work_dir, "--blender", args.blender,
                ])
                v2_ok_gen = gr2.returncode == 0
            if not v2_ok_gen:
                record("blender_oracle_v2", 0, 1, notes="v2 ref generation failed")
            else:
                v2_json = os.path.join(work_dir, "report_v2.json")
                sheet2 = ["--sheet", os.path.join(args.sheet_dir, "viewer_v2_contact_sheet.png")] if args.sheet_dir else []
                cr2 = run([
                    py, os.path.join(oracle_dir, "compare_v2.py"), cli_bin,
                    "--models-dir", models_dir, *hdr_args,
                    "--ref-dir", ref_v2, "--out-dir", os.path.join(work_dir, "blood_out_v2"),
                    "--work-dir", work_dir, *sheet2, "--report", v2_json,
                ])
                if os.path.exists(v2_json):
                    with open(v2_json, "r") as f:
                        d2 = json.load(f)
                    p2 = sum(1 for x in d2["results"] if x["ok"])
                    f2 = sum(1 for x in d2["results"] if not x["ok"])
                    if cr2.returncode != 0 and f2 == 0:
                        f2 = 1
                    record(
                        "blender_oracle_v2", p2, f2, 0, int(d2.get("false_accepts", 0)),
                        notes="KTX2 BasisU + Cycles HDR IBL (env=1.0 checks sensitivity vs env=0.25)",
                        details=d2,
                    )
                else:
                    record("blender_oracle_v2", 0, 1, notes=f"v2 compare exited rc={cr2.returncode}")

            # v3 (Draco)
            ref_v3 = os.path.abspath(args.ref_v3) if args.ref_v3 else os.path.join(work_dir, "ref_v3")
            v3_ok_gen = True
            if not args.ref_v3:
                if os.path.isdir(ref_v3):
                    shutil.rmtree(ref_v3)
                gr3 = run([
                    py, os.path.join(oracle_dir, "oracle_v3.py"), "generate",
                    "--models-dir", models_dir, "--ref-dir", ref_v3, "--blender", args.blender,
                ])
                v3_ok_gen = gr3.returncode == 0
            if not v3_ok_gen:
                record("blender_oracle_v3", 0, 1, notes="v3 ref generation failed")
            else:
                v3_json = os.path.join(work_dir, "report_v3.json")
                sheet3 = ["--sheet", os.path.join(args.sheet_dir, "viewer_v3_contact_sheet.png")] if args.sheet_dir else []
                cr3 = run([
                    py, os.path.join(oracle_dir, "compare_v3.py"), cli_bin,
                    "--models-dir", models_dir, "--ref-dir", ref_v3,
                    "--out-dir", os.path.join(work_dir, "blood_out_v3"),
                    "--work-dir", work_dir, *sheet3, "--report", v3_json,
                ])
                if os.path.exists(v3_json):
                    with open(v3_json, "r") as f:
                        d3 = json.load(f)
                    p3 = sum(1 for x in d3["results"] if x["ok"])
                    f3 = sum(1 for x in d3["results"] if not x["ok"])
                    if cr3.returncode != 0 and f3 == 0:
                        f3 = 1
                    record(
                        "blender_oracle_v3", p3, f3, 0, int(d3.get("false_accepts", 0)),
                        notes="Draco visual oracle (all cases enforce >=0.98 IoU, <=4px bbox, >=0.35 luma_r)",
                        details=d3,
                    )
                else:
                    record("blender_oracle_v3", 0, 1, notes=f"v3 compare exited rc={cr3.returncode}")
        else:
            totals["skipped"] += 3

        overall = "PASS" if (totals["failed"] == 0 and totals["false_accepts"] == 0 and totals["total"] > 0) else "FAIL"
        report = {
            "schema": "blood-conformance-report-v1",
            "repo": "TON14/blood-gltf-viewer",
            "commit": get_git_commit(repo_root),
            "blood_version": blood_version,
            "blender_version": blender_version,
            "pinned_commits": pins,
            "suites": suites,
            "totals": totals,
            "overall_status": overall,
        }
        write_report(args.report, args.summary, report)

        print(
            f"\nOVERALL: {overall} ({totals['passed']}/{totals['total']} passed, "
            f"{totals['failed']} failed, {totals['skipped']} skipped, {totals['false_accepts']} false_accepts)"
        )
        return 0 if overall == "PASS" else 1
    except Exception as exc:
        return fail_report(f"unhandled error: {exc}")
    finally:
        if owned_tmp is not None:
            owned_tmp.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
