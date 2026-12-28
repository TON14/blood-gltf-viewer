#!/usr/bin/env python3
"""Pure-stdlib binary WebAssembly import verifier and size reporter.

Validates the WASM binary header and section framing, verifies section 2 (Import)
is absent or has count == 0, and reports raw and gzip -9 byte sizes.
"""
import argparse
import gzip
import json
import sys

WASM_MAGIC = b"\x00asm"
WASM_VERSION = b"\x01\x00\x00\x00"


def read_uleb128(data: bytes, pos: int, end: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        if pos >= end:
            raise ValueError("truncated LEB128 integer")
        byte = data[pos]
        pos += 1
        if shift == 28 and (byte & 0xF0) != 0:
            raise ValueError("LEB128 u32 overflow")
        result |= (byte & 0x7F) << shift
        if (byte & 0x80) == 0:
            return result, pos
        shift += 7
        if shift > 28:
            raise ValueError("LEB128 u32 too long")


def skip_sleb128(data: bytes, pos: int, end: int) -> int:
    count = 0
    while True:
        if pos >= end:
            raise ValueError("truncated signed LEB128")
        byte = data[pos]
        pos += 1
        count += 1
        if count > 5:
            raise ValueError("signed LEB128 too long")
        if (byte & 0x80) == 0:
            return pos


def read_name(data: bytes, pos: int, end: int) -> tuple[str, int]:
    n, pos = read_uleb128(data, pos, end)
    if pos + n > end:
        raise ValueError("truncated UTF-8 name in import section")
    raw = data[pos:pos + n]
    return raw.decode("utf-8"), pos + n


def parse_imports(payload: bytes) -> list[str]:
    end = len(payload)
    count, pos = read_uleb128(payload, 0, end)
    found: list[str] = []
    for _ in range(count):
        mod, pos = read_name(payload, pos, end)
        field, pos = read_name(payload, pos, end)
        if pos >= end:
            raise ValueError("truncated import descriptor kind")
        kind = payload[pos]
        pos += 1
        if kind == 0x00:  # func: typeidx
            _, pos = read_uleb128(payload, pos, end)
        elif kind == 0x01:  # table: reftype + limits
            if pos >= end:
                raise ValueError("truncated table import reftype")
            pos += 1
            flags, pos = read_uleb128(payload, pos, end)
            _, pos = read_uleb128(payload, pos, end)
            if flags & 0x01:
                _, pos = read_uleb128(payload, pos, end)
        elif kind == 0x02:  # mem: limits
            flags, pos = read_uleb128(payload, pos, end)
            _, pos = read_uleb128(payload, pos, end)
            if flags & 0x01:
                _, pos = read_uleb128(payload, pos, end)
        elif kind == 0x03:  # global: valtype + mut
            if pos + 2 > end:
                raise ValueError("truncated global import type")
            pos += 2
        elif kind == 0x04:  # tag: attribute + typeidx
            if pos >= end:
                raise ValueError("truncated tag import attribute")
            pos += 1
            _, pos = read_uleb128(payload, pos, end)
        else:
            raise ValueError(f"unknown import descriptor kind 0x{kind:02x}")
        found.append(f"{mod}.{field} (kind={kind})")
    if pos != end:
        raise ValueError(f"trailing bytes in import section: {end - pos}")
    return found


def inspect_wasm(data: bytes) -> dict:
    if len(data) < 8:
        raise ValueError(f"file too small to be WASM ({len(data)} bytes)")
    if data[:4] != WASM_MAGIC:
        raise ValueError("invalid WASM magic header")
    if data[4:8] != WASM_VERSION:
        raise ValueError(f"unsupported WASM version {data[4:8]!r}")

    pos = 8
    total = len(data)
    imports: list[str] = []
    import_sections = 0
    sections = 0
    while pos < total:
        sec_id = data[pos]
        pos += 1
        if sec_id > 13:
            raise ValueError(f"invalid WASM section id {sec_id} at offset {pos - 1}")
        sec_size, pos = read_uleb128(data, pos, total)
        sec_end = pos + sec_size
        if sec_end > total:
            raise ValueError(
                f"section {sec_id} truncated (declared {sec_size} bytes, {total - pos} remaining)"
            )
        if sec_id == 2:
            import_sections += 1
            if import_sections > 1:
                raise ValueError("duplicate WASM import section (id=2)")
            imports = parse_imports(data[pos:sec_end])
        sections += 1
        pos = sec_end

    if pos != total:
        raise ValueError(f"WASM framing mismatch: pos={pos} != len={total}")

    gzip_bytes = len(gzip.compress(data, compresslevel=9, mtime=0))
    return {
        "raw_bytes": total,
        "gzip_bytes": gzip_bytes,
        "sections": sections,
        "import_sections": import_sections,
        "import_count": len(imports),
        "imports": imports,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify a WASM binary has zero imports.")
    ap.add_argument("wasm_path", help="Path to .wasm file")
    ap.add_argument("--json", action="store_true", help="Emit JSON summary")
    args = ap.parse_args()

    try:
        with open(args.wasm_path, "rb") as f:
            data = f.read()
        info = inspect_wasm(data)
    except (OSError, ValueError, UnicodeDecodeError) as exc:
        print(f"FAIL {args.wasm_path}: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps({"path": args.wasm_path, **info}, indent=2))
    else:
        status = "OK" if info["import_count"] == 0 else "FAIL"
        print(
            f"{status} {args.wasm_path}: raw={info['raw_bytes']} B, "
            f"gzip={info['gzip_bytes']} B, imports={info['import_count']}, "
            f"sections={info['sections']}"
        )

    if info["import_count"] > 0:
        for imp in info["imports"]:
            print(f"  forbidden import: {imp}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
