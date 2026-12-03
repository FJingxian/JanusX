from __future__ import annotations

import argparse
import array
import io
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

from ._common.binsidecar import (
    BIN01_MAGIC,
    BIN_SITE_MAGIC,
    LEGACY_BSITE_HEADER_SIZE,
    LEGACY_BSITE_MAGIC,
    LEGACY_BSITE_VERSION,
)
from ._common.cli_core import CliArgumentParser, cli_help_formatter, minimal_help_epilog
from ._common.pathcheck import safe_expanduser

_ALLELE_2 = tuple(
    "".join("ATCGN"[(b >> s) & 0x0F] if ((b >> s) & 0x0F) < 5 else "N" for s in (0, 4))
    for b in range(256)
)

_JHIBD_MAGICS = {
    b"JHIBD02\x00": 2,
    b"JHIBD03\x00": 3,
    b"JHIBD04\x00": 4,
    b"JHIBD05\x00": 5,
}
_JHIBD_MODE_NAMES = {
    0: "PairwiseIbd",
    1: "MultiParentAncestry",
}
_ANCESTRY_SEG_STRUCT = struct.Struct("<IBHQQffIBfHI")  # 46 bytes
_DIVERGENT_SEG_STRUCT = struct.Struct("<IBHQQffI")  # 35 bytes
_IBD_SEG_HEAD_STRUCT = struct.Struct("<IBIB")  # sample1, hap1, sample2, hap2
_IBD_SEG_TAIL_STRUCT = struct.Struct("<HQQffBIf")  # chrom_idx, start_bp, end_bp, start_cm, end_cm, ibd_type, n_markers, mismatch_rate


def _read_exact(handle, n: int) -> bytes:
    data = handle.read(int(n))
    if len(data) != int(n):
        raise RuntimeError(f"Unexpected EOF while reading {int(n)} bytes.")
    return data


def _is_v2_jxmodel_zip(path: Path) -> bool:
    if not zipfile.is_zipfile(path):
        return False
    try:
        with zipfile.ZipFile(path, mode="r") as zf:
            if "manifest.json" not in zf.namelist():
                return False
            manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
            return (
                isinstance(manifest, dict)
                and str(manifest.get("format", "")).strip() == "janusx.gs.jxmodel.v2"
            )
    except Exception:
        return False


def _detect_file_kind(path: Path) -> str:
    """Auto-detect JanusX container kind by magic bytes (like samtools view).

    Rejects unrecognized files instead of falling through to legacy pickle loaders.
    Legacy text/pickle .jxmodel files require explicit `-model`.
    """
    with path.open("rb") as f:
        magic = f.read(8)
    if magic in _JHIBD_MAGICS:
        return "jhibd"
    if magic == b"JHIBD01\x00":
        raise RuntimeError(
            f"Legacy JHIBD01 file '{path}' is not supported by `jx view` (expected JHIBD02..JHIBD05)."
        )
    if magic == LEGACY_BSITE_MAGIC:
        return "legacy_bsite"
    if magic == BIN01_MAGIC:
        raise RuntimeError(
            f"Deprecated JXBIN001 file in '{path}'. `jx view` no longer supports legacy `.bin`; "
            "please migrate to PLINK 2 pfile outputs."
        )
    if magic == BIN_SITE_MAGIC:
        raise RuntimeError(
            f"Deprecated JXBSITE1 file in '{path}'. `jx view` no longer supports legacy "
            "`.bin.site`; please migrate to PLINK 2 pfile outputs."
        )
    if _is_v2_jxmodel_zip(path):
        return "model"
    raise RuntimeError(
        f"Unrecognized file format for '{path}'. Expected .jhibd (JHIBD02..05), "
        "v2 .jxmodel, or legacy .bsite. For legacy .jxmodel files, pass `-model` explicitly."
    )


def _dump_legacy_model(path: Path, *, include_header: bool = True, header_only: bool = False) -> None:
    """Read legacy text/v1 models without changing the new export format."""
    try:
        import pandas as pd

        table = pd.read_csv(path, sep="\t")
        if int(table.shape[1]) <= 1:
            table = pd.read_csv(path, sep=None, engine="python")
        columns = {str(c).strip().lower() for c in table.columns}
        if {"chr", "pos", "beta"}.issubset(columns):
            out = sys.stdout
            if include_header or header_only:
                out.write("##format=janusx.gs.jxmodel.legacy-text\n")
                out.write("##container=plain-text\n")
                out.write(f"##marker_count={int(table.shape[0])}\n")
            if header_only:
                return
            out.write("\t".join(str(c) for c in table.columns) + "\n")
            table.to_csv(out, sep="\t", index=False, header=False, lineterminator="\n")
            return
    except BrokenPipeError:
        raise
    except Exception:
        pass

    try:
        from janusx.gs.workflow import (
            _build_method_effect_table,
            _load_jxmodel,
        )

        payload = _load_jxmodel(str(path))
        state = payload.get("model_state", None)
        if not isinstance(state, dict) or len(state) == 0:
            raise RuntimeError("legacy model has no model_state")
        prefix_hint = payload.get(
            "genotype_prefix_hint",
            state.get("genotype_prefix_hint", state.get("source_prefix", None)),
        )
        fallback_count = payload.get("fallback_marker_count", None)
        table, _meta = _build_method_effect_table(
            model_state=dict(state),
            packed_ctx=None,
            genotype_prefix_hint=(None if prefix_hint is None else str(prefix_hint)),
            fallback_marker_count=(None if fallback_count is None else int(fallback_count)),
        )
        out = sys.stdout
        if include_header or header_only:
            out.write(f"##format={payload.get('format', 'legacy')}\n")
            out.write("##container=legacy-pickle\n")
            for key in ("trait", "method", "method_display", "pve_final"):
                if key in payload and payload[key] is not None:
                    out.write(f"##{key}={payload[key]}\n")
            out.write(f"##marker_count={int(table.shape[0])}\n")
        if header_only:
            return
        out.write("\t".join(str(c) for c in table.columns) + "\n")
        table.to_csv(out, sep="\t", index=False, header=False, lineterminator="\n")
    except BrokenPipeError:
        raise
    except Exception as exc:
        raise RuntimeError(
            f"Cannot decode legacy .jxmodel '{path}'. "
            "Re-export it with the current `jx gs -save-model`."
        ) from exc


def _dump_model(
    path: Path,
    *,
    include_header: bool = True,
    header_only: bool = False,
    allow_legacy: bool = False,
) -> None:
    """Decode a GS model, streaming v2 metadata without loading its payload."""
    if not zipfile.is_zipfile(path):
        if not allow_legacy:
            raise RuntimeError(
                f"'{path}' is not a v2 .jxmodel container. "
                "Pass `-model` explicitly to inspect legacy text/pickle .jxmodel files."
            )
        _dump_legacy_model(path, include_header=include_header, header_only=header_only)
        return
    with zipfile.ZipFile(path, mode="r") as archive:
        try:
            manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
        except KeyError as exc:
            raise RuntimeError(f"Missing manifest.json in model: {path}") from exc
        if not isinstance(manifest, dict):
            raise RuntimeError(f"Invalid model manifest in: {path}")
        if str(manifest.get("format", "")).strip() != "janusx.gs.jxmodel.v2":
            raise RuntimeError(
                f"Unsupported GS model format: {manifest.get('format', '')!r}"
            )

        out = sys.stdout
        if include_header or header_only:
            scalar_keys = (
                "format",
                "container",
                "trait",
                "method",
                "model_state_kind",
                "n_markers",
                "created_at_unix",
            )
            for key in scalar_keys:
                if key not in manifest or manifest[key] is None:
                    continue
                out.write(f"##{key}={manifest[key]}\n")
            if "n_markers" not in manifest and manifest.get("marker_count") is not None:
                out.write(f"##n_markers={manifest['marker_count']}\n")
            training_config = manifest.get("training", manifest.get("training_config", None))
            if isinstance(training_config, dict):
                out.write(
                    "##training="
                    + json.dumps(training_config, sort_keys=True, separators=(",", ":"))
                    + "\n"
                )
        if header_only:
            return

        marker_name = "markers.tsv"
        if marker_name not in archive.namelist():
            if include_header:
                out.write("##markers=none\n")
            return
        with archive.open(marker_name, mode="r") as marker_handle:
            first = marker_handle.readline().decode("utf-8", errors="replace")
            if first == "":
                if include_header:
                    out.write("##markers=empty\n")
                return
            header = first.rstrip("\r\n").split("\t")
            header_map = {
                "allele0": "ALLELE0",
                "allele1": "ALLELE1",
                "ref": "REF",
                "alt": "ALT",
                "effect_allele": "EFFECT_ALLELE",
                "train_af": "AF",
                "train_miss": "MISS",
                "train_het": "HET",
                "row_flip": "ROW_FLIP",
                "impute": "IMPUTE",
                "row_mean": "ROW_MEAN",
                "row_inv_sd": "ROW_INV_SD",
                "af": "AF",
                "inv_sd": "INV_SD",
                "beta": "BETA",
                "imp": "IMP",
                "importance": "IMP",
                "pip": "PIP",
            }
            pretty_header = [header_map.get(str(name).lower(), str(name)) for name in header]
            prefix = "#" if include_header else ""
            out.write(prefix + "\t".join(pretty_header) + "\n")
            while True:
                block = marker_handle.read(1024 * 1024)
                if not block:
                    break
                out.write(block.decode("utf-8", errors="replace"))


def _decode_allele_nibbles(packed: bytes, n_chars: int) -> str:
    if int(n_chars) <= 0:
        return "N"
    pieces: list[str] = []
    remaining = int(n_chars)
    for byte in packed:
        pair = _ALLELE_2[int(byte)]
        if remaining >= 2:
            pieces.append(pair)
            remaining -= 2
        else:
            pieces.append(pair[0])
            remaining = 0
            break
    return "".join(pieces) if pieces else "N"


def _dump_legacy_bsite(path: Path) -> None:
    out = sys.stdout
    write = out.write
    with path.open("rb") as f:
        hdr = _read_exact(f, LEGACY_BSITE_HEADER_SIZE)
        if hdr[:8] != LEGACY_BSITE_MAGIC:
            raise RuntimeError(f"Invalid legacy BSITE magic in '{path}'.")
        version = struct.unpack("<H", hdr[8:10])[0]
        if int(version) != int(LEGACY_BSITE_VERSION):
            raise RuntimeError(f"Unsupported legacy BSITE version in '{path}': {version}.")
        n_sites = struct.unpack("<Q", hdr[12:20])[0]
        n_chrom = struct.unpack("<I", hdr[20:24])[0]
        dict_offset = struct.unpack("<Q", hdr[24:32])[0]
        file_size = path.stat().st_size
        if int(dict_offset) < LEGACY_BSITE_HEADER_SIZE or int(dict_offset) > int(file_size):
            raise RuntimeError(f"Invalid legacy BSITE dictionary offset in '{path}'.")

        body_offset = int(f.tell())
        f.seek(int(dict_offset))
        chrom_names: list[str] = []
        while len(chrom_names) < int(n_chrom):
            n_raw = _read_exact(f, 2)
            n = struct.unpack("<H", n_raw)[0]
            chrom_names.append(_read_exact(f, int(n)).decode("utf-8", errors="replace"))

        f.seek(body_offset)
        for i in range(int(n_sites)):
            raw = _read_exact(f, 13)
            chrom_code, strand, cm, bp = struct.unpack("<IBfi", raw)

            a0_len = struct.unpack("<H", _read_exact(f, 2))[0]
            a0_nbytes = 0 if int(a0_len) <= 0 else (int(a0_len) + 1) // 2
            a0 = _decode_allele_nibbles(_read_exact(f, a0_nbytes), int(a0_len))

            a1_len = struct.unpack("<H", _read_exact(f, 2))[0]
            a1_nbytes = 0 if int(a1_len) <= 0 else (int(a1_len) + 1) // 2
            a1 = _decode_allele_nibbles(_read_exact(f, a1_nbytes), int(a1_len))

            if int(f.tell()) > int(dict_offset):
                raise RuntimeError(f"Truncated legacy BSITE body in '{path}' at row {i + 1}.")
            if chrom_code < 0 or chrom_code >= len(chrom_names):
                raise RuntimeError(f"Invalid legacy BSITE chromosome code in '{path}': {chrom_code}.")
            chrom = chrom_names[chrom_code]
            strand_txt = "-" if int(strand) == 0 else "+"
            write(f"{chrom}\t{strand_txt}\t{cm}\t{bp}\t{a0}\t{a1}\n")


# ---------------------------------------------------------------------------
# `.jhibd` streaming viewer: Rust native primary + pure-Python fallback
# ---------------------------------------------------------------------------

def _try_rust_jhibd_view(
    path: Path,
    *,
    mode: str,
    include_header: bool,
    region: str | None,
    samples: list[str] | None,
    min_dosage: float,
) -> bool:
    """Use compiled Rust `haploid_ibd_view_stream` if available in the active wheel."""
    try:
        from janusx import janusx as rust_mod  # type: ignore[attr-defined]

        fn = getattr(rust_mod, "haploid_ibd_view_stream", None)
        if fn is None:
            return False
    except Exception:
        return False
    sys.stdout.flush()
    fn(str(path), mode, bool(include_header), region, samples, float(min_dosage))
    return True


class _BincodeReader:
    """Minimal little-endian bincode reader over a bytes/memoryview buffer."""

    __slots__ = ("buf", "pos", "end")

    def __init__(self, data: bytes | memoryview, offset: int = 0) -> None:
        self.buf = memoryview(data)
        self.pos = int(offset)
        self.end = len(self.buf)

    def _take(self, n: int) -> memoryview:
        end = self.pos + int(n)
        if end > self.end:
            raise RuntimeError(f"Unexpected EOF while decoding .jhibd payload (need {n} bytes).")
        view = self.buf[self.pos : end]
        self.pos = end
        return view

    def u8(self) -> int:
        v = self.buf[self.pos]
        self.pos += 1
        return int(v)

    def u16(self) -> int:
        v = struct.unpack_from("<H", self.buf, self.pos)[0]
        self.pos += 2
        return int(v)

    def u32(self) -> int:
        v = struct.unpack_from("<I", self.buf, self.pos)[0]
        self.pos += 4
        return int(v)

    def u64(self) -> int:
        v = struct.unpack_from("<Q", self.buf, self.pos)[0]
        self.pos += 8
        return int(v)

    def vec_array(self, typecode: str) -> array.array:
        n = self.u64()
        arr = array.array(typecode)
        raw = self._take(n * arr.itemsize)
        arr.frombytes(raw)
        if sys.byteorder != "little" and arr.itemsize > 1:
            arr.byteswap()
        return arr

    def skip_bytes(self, n: int) -> None:
        _ = self._take(n)


def _decompress_zstd_bytes(data: bytes) -> bytes:
    try:
        from compression import zstd as stdlib_zstd  # type: ignore[import-not-found]

        return stdlib_zstd.decompress(data)
    except ImportError:
        pass
    try:
        import zstandard as zstd_mod  # type: ignore

        dctx = zstd_mod.ZstdDecompressor()
        with dctx.stream_reader(io.BytesIO(data), read_across_frames=True) as reader:
            return reader.read()
    except ImportError:
        pass
    zstd_bin = shutil.which("zstd")
    if zstd_bin:
        proc = subprocess.run([zstd_bin, "-d", "-c"], input=data, capture_output=True)
        if proc.returncode != 0:
            err_txt = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"zstd decompression failed: {err_txt}")
        return proc.stdout
    raise RuntimeError(
        "Decoding compressed .jhibd payloads requires the compiled JanusX Rust extension, "
        "Python 3.14+ 'compression.zstd', the 'zstandard' package, or the 'zstd' CLI."
    )


def _norm_chrom(name: str) -> str:
    s = str(name).strip()
    return s[3:].lower() if s.lower().startswith("chr") else s.lower()


def _parse_region(region: str | None) -> tuple[str, int | None, int | None] | None:
    if region is None or str(region).strip() == "":
        return None
    text = str(region).strip()
    if ":" not in text:
        return (_norm_chrom(text), None, None)
    chrom_part, coord_part = text.split(":", 1)
    chrom_norm = _norm_chrom(chrom_part)
    coord_clean = coord_part.replace(",", "").strip()
    if "-" in coord_clean:
        s_str, e_str = coord_clean.split("-", 1)
        start_bp = int(s_str) if s_str.strip() else 1
        end_bp = int(e_str) if e_str.strip() else (1 << 62)
    else:
        pos_bp = int(coord_clean)
        start_bp, end_bp = pos_bp, pos_bp
    if end_bp < start_bp:
        raise RuntimeError(f"Invalid region '{region}': end_bp ({end_bp}) < start_bp ({start_bp}).")
    return (chrom_norm, start_bp, end_bp)


def _read_jhibd_header(handle) -> tuple[int, dict[str, object]]:
    magic = handle.read(8)
    if magic not in _JHIBD_MAGICS:
        raise RuntimeError(
            f"Unsupported .jhibd magic header {magic!r}; expected JHIBD02..JHIBD05."
        )
    fmt_ver = _JHIBD_MAGICS[magic]

    def _u32() -> int:
        return int(struct.unpack("<I", _read_exact(handle, 4))[0])

    def _u64() -> int:
        return int(struct.unpack("<Q", _read_exact(handle, 8))[0])

    def _str_vec() -> list[str]:
        n = _u64()
        out_list: list[str] = []
        for _ in range(n):
            slen = _u64()
            out_list.append(_read_exact(handle, slen).decode("utf-8", errors="replace"))
        return out_list

    version = _u32()
    mode_code = _u32()
    target_ids = _str_vec()
    ref_ids = _str_vec()
    chrom_names = _str_vec()
    n_inbred = _u64()
    inbred_raw = _read_exact(handle, n_inbred)
    n_bins = _u64()

    meta: dict[str, object] = {
        "format_version": fmt_ver,
        "version": version,
        "mode_code": mode_code,
        "mode": _JHIBD_MODE_NAMES.get(mode_code, f"Unknown({mode_code})"),
        "target_ids": target_ids,
        "ref_ids": ref_ids,
        "chrom_names": chrom_names,
        "n_inbred": sum(1 for b in inbred_raw if b != 0),
        "n_bins": n_bins,
    }
    return fmt_ver, meta


_F32_STRUCT = struct.Struct("<f")


def _f32(x: float) -> float:
    return _F32_STRUCT.unpack(_F32_STRUCT.pack(float(x)))[0]


def _checked_archive_id(ids: list[str], idx: int, field: str, record_label: str) -> str:
    if idx < 0 or idx >= len(ids):
        raise RuntimeError(
            f"corrupted .jhibd archive: {record_label} has out-of-range "
            f"{field}={idx} (expected < {len(ids)})"
        )
    return ids[idx]


def _dump_jhibd_python_fallback(
    path: Path,
    *,
    mode: str = "auto",
    include_header: bool = False,
    region: str | None = None,
    samples: list[str] | None = None,
    min_dosage: float = 0.0,
) -> None:
    if not math.isfinite(min_dosage):
        raise RuntimeError(f"invalid --min-dosage value: {min_dosage!r} (must be finite)")
    min_dosage_f32 = _f32(min_dosage)
    reg = _parse_region(region)
    sample_filter: set[str] | None = set(samples) if samples else None

    out = sys.stdout
    write = out.write
    with path.open("rb") as fh:
        fmt_ver, meta = _read_jhibd_header(fh)
        target_ids: list[str] = meta["target_ids"]  # type: ignore[assignment]
        ref_ids: list[str] = meta["ref_ids"]  # type: ignore[assignment]
        chrom_names: list[str] = meta["chrom_names"]  # type: ignore[assignment]

        if mode == "summary" or include_header:
            write(f"##format=janusx.ibd.jhibd.v{fmt_ver}\n")
            write(f"##file={path.name}\n")
            write(f"##mode={meta['mode']}\n")
            write(f"##n_targets={len(target_ids)}\n")
            write(f"##n_references={len(ref_ids)}\n")
            write(f"##n_chroms={len(chrom_names)}\n")
            write(f"##n_bins={meta['n_bins']}\n")
            write(f"##n_inbred={meta['n_inbred']}\n")
            if chrom_names:
                write("##chroms=" + ",".join(chrom_names) + "\n")
            if ref_ids:
                preview = ref_ids if len(ref_ids) <= 40 else ref_ids[:40] + [f"...(+{len(ref_ids)-40})"]
                write("##references=" + ",".join(preview) + "\n")

        if mode == "summary":
            return

        eff_mode = mode
        if eff_mode == "auto":
            eff_mode = "segments" if (meta["mode_code"] == 0 or fmt_ver < 4) else "posterior"

        if meta["mode_code"] == 0 and eff_mode != "segments":
            raise RuntimeError(
                f"Archive '{path}' is PairwiseIbd; mode '{eff_mode}' only applies to "
                "MultiParentAncestry (use -m segments or -H)."
            )
        if eff_mode == "posterior" and fmt_ver < 4:
            raise RuntimeError(
                f"Archive '{path}' is JHIBD0{fmt_ver} (hard segments only, no soft posterior bins). "
                "Use `-m segments` or `-H`."
            )
        if eff_mode == "mass" and fmt_ver < 5:
            raise RuntimeError(
                f"Archive '{path}' is JHIBD0{fmt_ver}; mass-conservation audit (-m mass) requires JHIBD05."
            )

        compressed_payload = fh.read()

    payload_raw = _decompress_zstd_bytes(compressed_payload)
    pr = _BincodeReader(payload_raw)
    variant = pr.u32()

    keep_sample_idx: set[int] | None = None
    if sample_filter is not None:
        keep_sample_idx = {i for i, sid in enumerate(target_ids) if sid in sample_filter}

    reg_chr = reg[0] if reg is not None else None
    reg_s = reg[1] if reg is not None else None
    reg_e = reg[2] if reg is not None else None

    if variant == 0:
        write(
            "sample1\thap1\tsample2\thap2\tibd2_hap1\tibd2_hap2\t"
            "chrom\tstart_bp\tend_bp\tstart_cm\tend_cm\tibd_type\tn_markers\tmismatch_rate\n"
        )
        n_segs = pr.u64()
        for seg_i in range(n_segs):
            s1, h1, s2, h2 = _IBD_SEG_HEAD_STRUCT.unpack_from(pr.buf, pr.pos)
            pr.pos += _IBD_SEG_HEAD_STRUCT.size
            has_t2 = pr.u8()
            t2_a = t2_b = None
            if has_t2:
                t2_a = pr.u8()
                t2_b = pr.u8()
            c_idx, s_bp, e_bp, s_cm, e_cm, ibd_t, n_mk, mmr = _IBD_SEG_TAIL_STRUCT.unpack_from(pr.buf, pr.pos)
            pr.pos += _IBD_SEG_TAIL_STRUCT.size
            rec_label = f"IbdSegment[{seg_i}]"
            s1_name = _checked_archive_id(target_ids, s1, "sample1", rec_label)
            s2_name = _checked_archive_id(target_ids, s2, "sample2", rec_label)
            ch_name = _checked_archive_id(chrom_names, c_idx, "chrom_idx", rec_label)
            if keep_sample_idx is not None and (s1 not in keep_sample_idx and s2 not in keep_sample_idx):
                continue
            if reg_chr is not None:
                if _norm_chrom(ch_name) != reg_chr:
                    continue
                if reg_s is not None and e_bp < reg_s:
                    continue
                if reg_e is not None and s_bp > reg_e:
                    continue
            t2_str = f"{t2_a}\t{t2_b}" if has_t2 else ".\t."
            write(
                f"{s1_name}\t{h1}\t{s2_name}\t{h2}\t{t2_str}\t{ch_name}\t"
                f"{s_bp}\t{e_bp}\t{s_cm:.4f}\t{e_cm:.4f}\t{ibd_t}\t{n_mk}\t{mmr:.6f}\n"
            )
        return

    if variant != 1:
        raise RuntimeError(f"Unexpected payload variant={variant} in '{path}'.")

    n_segs = pr.u64()
    if eff_mode == "segments":
        write(
            "target\thap\tchrom\tstart_bp\tend_bp\tstart_cm\tend_cm\t"
            "parent\tparent_hap\tconfidence\tambiguous_parents\tn_markers\n"
        )
        seg_view = pr._take(n_segs * _ANCESTRY_SEG_STRUCT.size)
        unpack = _ANCESTRY_SEG_STRUCT.unpack_from
        step = _ANCESTRY_SEG_STRUCT.size
        for seg_i, off in enumerate(range(0, len(seg_view), step)):
            (t_idx, hap, c_idx, s_bp, e_bp, s_cm, e_cm, p_idx, p_hap, conf, amb, n_mk) = unpack(seg_view, off)
            rec_label = f"AncestrySegment[{seg_i}]"
            t_name = _checked_archive_id(target_ids, t_idx, "target_sample", rec_label)
            p_name = _checked_archive_id(ref_ids, p_idx, "parent_sample", rec_label)
            ch_name = _checked_archive_id(chrom_names, c_idx, "chrom_idx", rec_label)
            if keep_sample_idx is not None and t_idx not in keep_sample_idx:
                continue
            if reg_chr is not None:
                if _norm_chrom(ch_name) != reg_chr:
                    continue
                if reg_s is not None and e_bp < reg_s:
                    continue
                if reg_e is not None and s_bp > reg_e:
                    continue
            write(
                f"{t_name}\t{hap}\t{ch_name}\t{s_bp}\t{e_bp}\t"
                f"{s_cm:.4f}\t{e_cm:.4f}\t{p_name}\t{p_hap}\t"
                f"{conf:.4f}\t{amb}\t{n_mk}\n"
            )
        return

    pr.skip_bytes(n_segs * _ANCESTRY_SEG_STRUCT.size)
    n_divs = pr.u64()
    pr.skip_bytes(n_divs * _DIVERGENT_SEG_STRUCT.size)

    n_chrom_bins = pr.u64()
    has_mass = fmt_ver >= 5
    if eff_mode == "mass":
        write("chrom\tstart_bp\tend_bp\tsample\tkept_mass\tunknown_mass\tpruned_mass\tmissing_mass\n")
    elif has_mass:
        write("chrom\tstart_bp\tend_bp\tsample\tparent\tdosage\tunknown_mass\tpruned_mass\tmissing_mass\n")
    else:
        write("chrom\tstart_bp\tend_bp\tsample\tparent\tdosage\n")

    for cb_i in range(n_chrom_bins):
        chrom_idx = pr.u16()
        n_target_samples = pr.u64()
        _n_parents = pr.u64()
        bin_starts_bp = pr.vec_array("Q")
        bin_ends_bp = pr.vec_array("Q")
        _bin_starts_cm = pr.vec_array("f")
        _bin_ends_cm = pr.vec_array("f")
        bin_ptr = pr.vec_array("Q")
        sample_idx = pr.vec_array("I")
        parent_idx = pr.vec_array("I")

        enc_tag = 0
        dosages_f32: array.array | None = None
        shares_u8: array.array | None = None
        kept_u16: array.array | None = None
        unk_u16: array.array | None = None
        prn_u16: array.array | None = None
        mis_u16: array.array | None = None

        if fmt_ver == 4:
            dosages_f32 = pr.vec_array("f")
        else:
            enc_tag = pr.u32()
            if enc_tag == 0:
                dosages_f32 = pr.vec_array("f")
            elif enc_tag == 1:
                shares_u8 = pr.vec_array("B")
                kept_u16 = pr.vec_array("H")
            else:
                raise RuntimeError(f"Unknown JHIBD05 dosage encoding tag: {enc_tag}")
            unk_u16 = pr.vec_array("H")
            prn_u16 = pr.vec_array("H")
            mis_u16 = pr.vec_array("H")

        cb_label = f"chrom_bins[{cb_i}]"
        ch_name = _checked_archive_id(chrom_names, chrom_idx, "chrom_idx", cb_label)
        if reg_chr is not None and _norm_chrom(ch_name) != reg_chr:
            continue

        n_b = len(bin_starts_bp)
        if n_target_samples > len(target_ids):
            raise RuntimeError(
                f"corrupted .jhibd archive: {cb_label} has n_target_samples={n_target_samples} "
                f"(expected <= {len(target_ids)})"
            )
        if len(bin_ends_bp) != n_b or len(bin_ptr) != n_b + 1:
            raise RuntimeError(
                f"corrupted .jhibd archive: {cb_label} has inconsistent bin metadata lengths "
                f"(starts={n_b}, ends={len(bin_ends_bp)}, ptr={len(bin_ptr)})"
            )
        nnz = len(sample_idx)
        if len(parent_idx) != nnz:
            raise RuntimeError(
                f"corrupted .jhibd archive: {cb_label} has mismatched sparse vector lengths "
                f"(sample_idx={nnz}, parent_idx={len(parent_idx)})"
            )
        if enc_tag == 0:
            assert dosages_f32 is not None
            if len(dosages_f32) != nnz:
                raise RuntimeError(
                    f"corrupted .jhibd archive: {cb_label} has mismatched F32 dosage length={len(dosages_f32)} "
                    f"(expected {nnz})"
                )
        else:
            assert shares_u8 is not None and kept_u16 is not None
            if len(shares_u8) != nnz:
                raise RuntimeError(
                    f"corrupted .jhibd archive: {cb_label} has mismatched U8 shares length={len(shares_u8)} "
                    f"(expected {nnz})"
                )
        expected_cells = n_b * n_target_samples
        if fmt_ver >= 5:
            assert unk_u16 is not None and prn_u16 is not None and mis_u16 is not None
            if enc_tag == 1:
                assert kept_u16 is not None
                if len(kept_u16) != expected_cells:
                    raise RuntimeError(
                        f"corrupted .jhibd archive: {cb_label} has invalid kept_mass_u16 length={len(kept_u16)} "
                        f"(expected n_bins * n_samples = {expected_cells})"
                    )
            if len(unk_u16) != expected_cells:
                raise RuntimeError(
                    f"corrupted .jhibd archive: {cb_label} has invalid unknown_mass_u16 length={len(unk_u16)} "
                    f"(expected n_bins * n_samples = {expected_cells})"
                )
            if len(prn_u16) != expected_cells:
                raise RuntimeError(
                    f"corrupted .jhibd archive: {cb_label} has invalid pruned_mass_u16 length={len(prn_u16)} "
                    f"(expected n_bins * n_samples = {expected_cells})"
                )
            if len(mis_u16) != expected_cells:
                raise RuntimeError(
                    f"corrupted .jhibd archive: {cb_label} has invalid missing_mass_u16 length={len(mis_u16)} "
                    f"(expected n_bins * n_samples = {expected_cells})"
                )
        if bin_ptr[0] != 0 or bin_ptr[n_b] != nnz:
            raise RuntimeError(
                f"corrupted .jhibd archive: {cb_label} has invalid bin_ptr boundaries "
                f"(start={bin_ptr[0]}, end={bin_ptr[n_b]}, expected 0..={nnz})"
            )
        for b in range(n_b):
            lo_chk = bin_ptr[b]
            hi_chk = bin_ptr[b + 1]
            if lo_chk > hi_chk or hi_chk > nnz:
                raise RuntimeError(
                    f"corrupted .jhibd archive: {cb_label} bin[{b}] has out-of-range "
                    f"bin_ptr=({lo_chk}, {hi_chk}) (expected <= {nnz})"
                )

        if eff_mode == "mass":
            assert unk_u16 is not None and prn_u16 is not None and mis_u16 is not None
            for b in range(n_b):
                s_bp = bin_starts_bp[b]
                e_bp = bin_ends_bp[b]
                if reg_s is not None and e_bp < reg_s:
                    continue
                if reg_e is not None and s_bp > reg_e:
                    continue
                lo = bin_ptr[b]
                hi = bin_ptr[b + 1]
                if lo > hi or hi > nnz:
                    raise RuntimeError(
                        f"corrupted .jhibd archive: {cb_label} bin[{b}] has out-of-range "
                        f"bin_ptr=({lo}, {hi}) (expected <= {nnz})"
                    )
                base = b * n_target_samples
                kept_arr = [0.0] * n_target_samples
                if enc_tag == 1:
                    assert kept_u16 is not None
                    for s_i in range(n_target_samples):
                        kept_arr[s_i] = _f32(float(kept_u16[base + s_i]) / 65535.0)
                else:
                    assert dosages_f32 is not None
                    for idx in range(lo, hi):
                        s_i = sample_idx[idx]
                        if s_i >= n_target_samples:
                            raise RuntimeError(
                                f"corrupted .jhibd archive: {cb_label} entry[{idx}] has out-of-range "
                                f"sample_idx={s_i} (expected < {n_target_samples})"
                            )
                        kept_arr[s_i] = _f32(kept_arr[s_i] + dosages_f32[idx])
                for s_i in range(n_target_samples):
                    if keep_sample_idx is not None and s_i not in keep_sample_idx:
                        continue
                    s_name = _checked_archive_id(target_ids, s_i, "sample_idx", cb_label)
                    cell = base + s_i
                    u_m = _f32(float(unk_u16[cell]) / 65535.0)
                    p_m = _f32(float(prn_u16[cell]) / 65535.0)
                    m_m = _f32(float(mis_u16[cell]) / 65535.0)
                    write(
                        f"{ch_name}\t{s_bp}\t{e_bp}\t{s_name}\t"
                        f"{kept_arr[s_i]:.6f}\t{u_m:.6f}\t{p_m:.6f}\t{m_m:.6f}\n"
                    )
            continue

        for b in range(n_b):
            s_bp = bin_starts_bp[b]
            e_bp = bin_ends_bp[b]
            if reg_s is not None and e_bp < reg_s:
                continue
            if reg_e is not None and s_bp > reg_e:
                continue
            lo = bin_ptr[b]
            hi = bin_ptr[b + 1]
            if lo > hi or hi > nnz:
                raise RuntimeError(
                    f"corrupted .jhibd archive: {cb_label} bin[{b}] has out-of-range "
                    f"bin_ptr=({lo}, {hi}) (expected <= {nnz})"
                )
            if lo == hi:
                continue
            base = b * n_target_samples
            for idx in range(lo, hi):
                s_i = sample_idx[idx]
                p_i = parent_idx[idx]
                entry_label = f"{cb_label} entry[{idx}]"
                s_name = _checked_archive_id(target_ids, s_i, "sample_idx", entry_label)
                p_name = _checked_archive_id(ref_ids, p_i, "parent_idx", entry_label)
                if keep_sample_idx is not None and s_i not in keep_sample_idx:
                    continue
                if enc_tag == 0:
                    assert dosages_f32 is not None
                    dos = dosages_f32[idx]
                else:
                    assert shares_u8 is not None and kept_u16 is not None
                    tot_f32 = _f32(float(kept_u16[base + s_i]) / 65535.0)
                    share_f32 = _f32(float(shares_u8[idx]) / 255.0)
                    dos = _f32(tot_f32 * share_f32)
                if dos < min_dosage_f32:
                    continue
                if has_mass:
                    assert unk_u16 is not None and prn_u16 is not None and mis_u16 is not None
                    cell = base + s_i
                    u_m = _f32(float(unk_u16[cell]) / 65535.0)
                    p_m = _f32(float(prn_u16[cell]) / 65535.0)
                    m_m = _f32(float(mis_u16[cell]) / 65535.0)
                    write(
                        f"{ch_name}\t{s_bp}\t{e_bp}\t{s_name}\t{p_name}\t"
                        f"{dos:.6f}\t{u_m:.6f}\t{p_m:.6f}\t{m_m:.6f}\n"
                    )
                else:
                    write(
                        f"{ch_name}\t{s_bp}\t{e_bp}\t{s_name}\t{p_name}\t"
                        f"{dos:.6f}\n"
                    )


def _dump_jhibd(
    path: Path,
    *,
    mode: str = "auto",
    include_header: bool = False,
    region: str | None = None,
    samples: list[str] | None = None,
    min_dosage: float = 0.0,
) -> None:
    if _try_rust_jhibd_view(
        path,
        mode=mode,
        include_header=include_header,
        region=region,
        samples=samples,
        min_dosage=min_dosage,
    ):
        return
    _dump_jhibd_python_fallback(
        path,
        mode=mode,
        include_header=include_header,
        region=region,
        samples=samples,
        min_dosage=min_dosage,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = CliArgumentParser(
        prog="jx view",
        add_help=False,
        formatter_class=cli_help_formatter(),
        epilog=minimal_help_epilog(
            [
                "jx view ancestry.jhibd | head -n 20",
                "jx view -H ancestry.jhibd",
                "jx view -h -r chr7:131000000-132000000 -d 0.01 ancestry.jhibd | less -S",
                "jx view -m segments ancestry.jhibd | gzip > ancestry.segments.tsv.gz",
                "jx view -m mass ancestry.jhibd | awk '$8 > 0.5' | head",
                "jx view test.gs.model/trait.BayesA.jxmodel | less -S",
            ]
        ),
        description=(
            "Stream JanusX binary containers (.jhibd, .jxmodel, legacy .bsite) to stdout as clean TSV "
            "(aligned with samtools view conventions). File type is auto-detected by magic header."
        ),
    )
    parser.add_argument(
        "files",
        nargs="*",
        help="Input binary file(s) (.jhibd, .jxmodel, or legacy .bsite); format auto-detected.",
    )
    opts = parser.add_argument_group("View options (samtools-aligned)")
    opts.add_argument(
        "-H",
        "--header-only",
        action="store_true",
        help="Output ## metadata header only (<1 ms for .jhibd without decompressing payload).",
    )
    opts.add_argument(
        "-h",
        "--with-header",
        action="store_true",
        help="Include ## metadata header lines before the TSV table (default: pure TSV for pipes).",
    )
    opts.add_argument(
        "-m",
        "--mode",
        choices=("auto", "posterior", "segments", "mass"),
        default="auto",
        help=(
            "Record view for .jhibd: auto (default: posterior for JHIBD04/05, segments for JHIBD02/03 & Pairwise), "
            "posterior (non-zero dosages), segments (exact --write-tsv schema; with the Rust extension, streams "
            "segments only and exits without reading trailing kinship/bin frames, whereas the Python fallback "
            "decompresses the full payload first), or mass (all bin x sample masses)."
        ),
    )
    opts.add_argument(
        "-r",
        "--region",
        default=None,
        help="Genomic region filter for .jhibd (e.g. chr7 or chr7:131000000-132000000).",
    )
    opts.add_argument(
        "-S",
        "--samples",
        default=None,
        help="Comma-separated target sample IDs to include for .jhibd.",
    )
    opts.add_argument(
        "-d",
        "--min-dosage",
        type=float,
        default=0.0,
        help="Minimum posterior dosage threshold in posterior mode (default: 0.0).",
    )
    opts.add_argument(
        "--help",
        action="help",
        help="Show this help message and exit.",
    )
    compat = parser.add_argument_group("Legacy explicit input flags (optional)")
    compat.add_argument("-ibd", "--ibd", nargs="+", default=None, help="Explicit .jhibd input file(s).")
    compat.add_argument("-model", "--model", nargs="+", default=None, help="Explicit .jxmodel input file(s).")
    compat.add_argument("-bin", "--bin", nargs="+", default=None, help="Explicit legacy .bsite input file(s).")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    explicit_items: list[tuple[str | None, Path]] = []
    for raw in args.files or []:
        explicit_items.append((None, safe_expanduser(str(raw)).resolve()))
    for raw in args.ibd or []:
        explicit_items.append(("jhibd", safe_expanduser(str(raw)).resolve()))
    for raw in args.model or []:
        explicit_items.append(("model", safe_expanduser(str(raw)).resolve()))
    for raw in args.bin or []:
        explicit_items.append(("legacy_bsite", safe_expanduser(str(raw)).resolve()))

    # `jx view` or `jx view -h` with no files prints help (ergonomic for both CLI and samtools users)
    if not explicit_items:
        parser.print_help(sys.stdout if args.with_header else sys.stderr)
        return 0 if args.with_header else 2

    min_dosage_val = float(args.min_dosage)
    if not math.isfinite(min_dosage_val):
        parser.error(f"--min-dosage must be a finite number (got {args.min_dosage!r}).")

    for _forced, p in explicit_items:
        if not p.is_file():
            parser.error(f"Input file not found: {p}")

    sample_list: list[str] | None = None
    if args.samples is not None and str(args.samples).strip() != "":
        sample_list = [s.strip() for s in str(args.samples).split(",") if s.strip()]

    ibd_mode = "summary" if args.header_only else str(args.mode)

    try:
        for forced_kind, p in explicit_items:
            kind = forced_kind or _detect_file_kind(p)
            if kind == "jhibd":
                _dump_jhibd(
                    p,
                    mode=ibd_mode,
                    include_header=bool(args.with_header),
                    region=args.region,
                    samples=sample_list,
                    min_dosage=min_dosage_val,
                )
            elif kind == "model":
                # Keep legacy `-model` header-on default and restrict legacy pickle loader to explicit `-model`
                is_explicit_model = forced_kind == "model"
                inc_hdr = True if (is_explicit_model and not args.header_only) else bool(args.with_header)
                _dump_model(
                    p,
                    include_header=inc_hdr,
                    header_only=bool(args.header_only),
                    allow_legacy=is_explicit_model,
                )
            elif kind == "legacy_bsite":
                _dump_legacy_bsite(p)
            else:
                raise RuntimeError(f"Unsupported file type for '{p}'.")
        return 0
    except BrokenPipeError:
        try:
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, sys.stdout.fileno())
        except Exception:
            pass
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    from janusx.script._common.interrupt import install_interrupt_handlers

    install_interrupt_handlers()
    raise SystemExit(main())
