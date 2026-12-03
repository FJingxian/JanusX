from __future__ import annotations

import argparse
import json
import os
import struct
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


def _read_exact(handle, n: int) -> bytes:
    data = handle.read(int(n))
    if len(data) != int(n):
        raise RuntimeError(f"Unexpected EOF while reading {int(n)} bytes.")
    return data


def _detect_bin_kind(path: Path) -> str:
    with path.open("rb") as f:
        magic = f.read(8)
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
    if magic == LEGACY_BSITE_MAGIC:
        return "legacy_bsite"
    raise RuntimeError(
        f"Unsupported binary header in '{path}'. "
        "Expected JXBSIT02 (legacy .bsite)."
    )


def _dump_legacy_model(path: Path) -> None:
    """Read legacy text/v1 models without changing the new export format."""
    try:
        import pandas as pd

        table = pd.read_csv(path, sep="\t")
        if int(table.shape[1]) <= 1:
            table = pd.read_csv(path, sep=None, engine="python")
        columns = {str(c).strip().lower() for c in table.columns}
        if {"chr", "pos", "beta"}.issubset(columns):
            out = sys.stdout
            out.write("##format=janusx.gs.jxmodel.legacy-text\n")
            out.write("##container=plain-text\n")
            out.write(f"##marker_count={int(table.shape[0])}\n")
            out.write("#" + "\t".join(str(c) for c in table.columns) + "\n")
            table.to_csv(out, sep="\t", index=False, lineterminator="\n")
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
        out.write(f"##format={payload.get('format', 'legacy')}\n")
        out.write("##container=legacy-pickle\n")
        for key in ("trait", "method", "method_display", "pve_final"):
            if key in payload and payload[key] is not None:
                out.write(f"##{key}={payload[key]}\n")
        out.write(f"##marker_count={int(table.shape[0])}\n")
        out.write("#" + "\t".join(str(c) for c in table.columns) + "\n")
        table.to_csv(out, sep="\t", index=False, lineterminator="\n")
    except BrokenPipeError:
        raise
    except Exception as exc:
        raise RuntimeError(
            f"Cannot decode legacy .jxmodel '{path}'. "
            "Re-export it with the current `jx gs -save-model`."
        ) from exc


def _dump_model(path: Path) -> None:
    """Decode a GS model, streaming v2 metadata without loading its payload."""
    if not zipfile.is_zipfile(path):
        _dump_legacy_model(path)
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

        scalar_keys = (
            "format",
            "container",
            "trait",
            "method",
            "model_state_kind",
            "n_markers",
            "created_at_unix",
        )
        out = sys.stdout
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

        marker_name = "markers.tsv"
        if marker_name not in archive.namelist():
            out.write("##markers=none\n")
            return
        with archive.open(marker_name, mode="r") as marker_handle:
            first = marker_handle.readline().decode("utf-8", errors="replace")
            if first == "":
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
            out.write("#" + "\t".join(pretty_header) + "\n")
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


def build_parser() -> argparse.ArgumentParser:
    parser = CliArgumentParser(
        prog="jx view",
        formatter_class=cli_help_formatter(),
        epilog=minimal_help_epilog(
            [
                "jx view -model test.gs.model/trait.BayesA.jxmodel | less -S",
            ]
        ),
        description=(
            "View JanusX binary files and GS model containers as plain text. "
        "Model output includes metadata and the embedded marker table. "
        "Legacy .jxmodel files are read-only compatible."
        ),
    )
    required = parser.add_argument_group("Required arguments")
    source = required.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "-bin",
        "--bin",
        nargs="+",
        help="Input legacy .bsite file(s).",
    )
    source.add_argument(
        "-model",
        "--model",
        nargs="+",
        help="GS .jxmodel file(s); v2 files include embedded metadata and marker tables.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.model is not None:
        files = [safe_expanduser(str(x)).resolve() for x in args.model]
        for p in files:
            if not p.is_file():
                parser.error(f"Input model not found: {p}")
        try:
            for p in files:
                _dump_model(p)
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

    files = [safe_expanduser(str(x)).resolve() for x in args.bin]
    for p in files:
        if not p.is_file():
            parser.error(f"Input file not found: {p}")

    try:
        for p in files:
            kind = _detect_bin_kind(p)
            if kind == "legacy_bsite":
                _dump_legacy_bsite(p)
            else:
                raise RuntimeError(f"Unsupported file type for '{p}'.")
        return 0
    except BrokenPipeError:
        # Avoid "Exception ignored while flushing sys.stdout" on pipe close.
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
