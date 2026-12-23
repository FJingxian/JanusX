"""Helpers for keeping PLINK 1 and PLINK 2 input selection explicit."""

from __future__ import annotations

import io
import os
from contextlib import contextmanager
from typing import Iterator, TextIO


_BFILE_SUFFIXES = (".bed", ".bim", ".fam")
_PFILE_SUFFIXES = (".pgen", ".pvar.zst", ".pvar", ".psam")


def explicit_plink_kind(path_or_prefix: str) -> str | None:
    """Return the PLINK family named by an explicit sidecar suffix."""
    low = str(path_or_prefix).strip().lower()
    if low.endswith(_PFILE_SUFFIXES):
        return "pfile"
    if low.endswith(_BFILE_SUFFIXES):
        return "bfile"
    return None


def normalize_plink_prefix(path_or_prefix: str) -> str:
    """Remove a recognized BED/BIM/FAM/PGEN/PVAR/PSAM suffix."""
    raw = str(path_or_prefix).strip()
    low = raw.lower()
    for suffix in (*_BFILE_SUFFIXES, *_PFILE_SUFFIXES):
        if low.endswith(suffix):
            return raw[: -len(suffix)]
    return raw


def canonical_plink_input_path(path_or_prefix: str, kind: str) -> str:
    """Return an explicit `.bed` or `.pgen` path for the requested family."""
    key = str(kind).strip().lower()
    if key in {"pgen", "pfile"}:
        key = "pfile"
        suffix = ".pgen"
    elif key in {"bed", "bfile"}:
        key = "bfile"
        suffix = ".bed"
    else:
        raise ValueError(f"Unknown PLINK input kind: {kind!r}")

    explicit_kind = explicit_plink_kind(path_or_prefix)
    if explicit_kind is not None and explicit_kind != key:
        raise ValueError(
            f"PLINK input suffix selects {explicit_kind}, but the requested option selects {key}: "
            f"{path_or_prefix}"
        )
    return f"{normalize_plink_prefix(path_or_prefix)}{suffix}"


def detect_existing_plink_kind(path_or_prefix: str) -> tuple[str, str] | None:
    """Resolve a PLINK prefix when its family is explicit or unambiguous.

    A bare prefix with both complete PLINK families is ambiguous and raises
    instead of silently selecting BED. Callers can disambiguate with `.bed`
    or `.pgen`.
    """
    explicit_kind = explicit_plink_kind(path_or_prefix)
    prefix = normalize_plink_prefix(path_or_prefix)
    if prefix == "":
        return None

    bfile_complete = all(
        os.path.isfile(f"{prefix}{suffix}") for suffix in _BFILE_SUFFIXES
    )
    pfile_complete = (
        os.path.isfile(f"{prefix}.pgen")
        and (os.path.isfile(f"{prefix}.pvar") or os.path.isfile(f"{prefix}.pvar.zst"))
        and os.path.isfile(f"{prefix}.psam")
    )
    if explicit_kind is not None:
        return (explicit_kind, prefix)
    if bfile_complete and pfile_complete:
        raise ValueError(
            f"Ambiguous PLINK prefix has both BED and PGEN files: {prefix}; "
            "pass a `.bed` or `.pgen` path to select the input family."
        )
    if pfile_complete:
        return "pfile", prefix
    if bfile_complete:
        return "bfile", prefix
    return None


def pvar_path_for_prefix(prefix: str) -> str:
    """Return the existing zstd or plain PVAR sidecar for a pfile prefix."""
    normalized = normalize_plink_prefix(str(prefix))
    compressed = f"{normalized}.pvar.zst"
    if os.path.isfile(compressed):
        return compressed
    return f"{normalized}.pvar"


def is_existing_bed_prefix(path_or_prefix: str) -> bool:
    """Return True when path_or_prefix resolves to a complete on-disk BED trio."""
    resolved = detect_existing_plink_kind(str(path_or_prefix))
    if resolved is None or resolved[0] != "bfile":
        return False
    prefix = resolved[1]
    return all(os.path.isfile(f"{prefix}{suffix}") for suffix in _BFILE_SUFFIXES)


def is_existing_pgen_prefix(path_or_prefix: str) -> bool:
    """Return True when path_or_prefix resolves to a complete on-disk PGEN trio."""
    resolved = detect_existing_plink_kind(str(path_or_prefix))
    if resolved is None or resolved[0] != "pfile":
        return False
    prefix = resolved[1]
    return (
        os.path.isfile(f"{prefix}.pgen")
        and (os.path.isfile(f"{prefix}.pvar") or os.path.isfile(f"{prefix}.pvar.zst"))
        and os.path.isfile(f"{prefix}.psam")
    )


def is_existing_plink_prefix(path_or_prefix: str) -> bool:
    """Return True when path_or_prefix resolves to a complete on-disk BED or PGEN trio."""
    resolved = detect_existing_plink_kind(str(path_or_prefix))
    if resolved is None:
        return False
    kind, prefix = resolved
    if kind == "pfile":
        return (
            os.path.isfile(f"{prefix}.pgen")
            and (os.path.isfile(f"{prefix}.pvar") or os.path.isfile(f"{prefix}.pvar.zst"))
            and os.path.isfile(f"{prefix}.psam")
        )
    return all(os.path.isfile(f"{prefix}{suffix}") for suffix in _BFILE_SUFFIXES)


def is_pgen_source(path_or_prefix: str) -> bool:
    """Return True when path_or_prefix explicitly names or resolves to a PGEN source."""
    explicit_kind = explicit_plink_kind(str(path_or_prefix))
    if explicit_kind is not None:
        return explicit_kind == "pfile"
    resolved = detect_existing_plink_kind(str(path_or_prefix))
    return resolved is not None and resolved[0] == "pfile"


def resolve_existing_plink_prefix(
    path_or_prefix: str, *, normpath: bool = False
) -> str | None:
    """Resolve an existing/explicit PLINK source to its bare prefix, or None."""
    text = str(path_or_prefix).strip()
    if text == "":
        return None
    if normpath:
        text = os.path.normpath(text)
    resolved = detect_existing_plink_kind(text)
    return resolved[1] if resolved is not None else None


def resolve_existing_plink_input_path(path_or_prefix: str) -> str | None:
    """Resolve a PLINK source while retaining its BED/PGEN family explicitly."""
    text = str(path_or_prefix).strip()
    if text == "":
        return None
    resolved = detect_existing_plink_kind(text)
    if resolved is None:
        return None
    return canonical_plink_input_path(text, resolved[0])


class _RustZstdRawIO(io.RawIOBase):
    """RawIOBase adapter over Rust's streaming `ZstdFileReader`."""

    def __init__(self, reader: object) -> None:
        super().__init__()
        self._reader = reader

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        if self.closed:
            raise ValueError("I/O operation on closed file.")
        if size is None or size < 0:
            return bytes(self._reader.read(None))
        if size == 0:
            return b""
        return bytes(self._reader.read(int(size)))

    def readinto(self, b) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n

    def close(self) -> None:
        if not self.closed:
            try:
                self._reader.close()
            finally:
                super().close()


def _open_zstd_raw(path: str):
    """Open a zstd stream via the bundled Rust extension (or optional zstandard fallback)."""
    try:
        from janusx.janusx import ZstdFileReader  # type: ignore[attr-defined]
    except Exception:
        ZstdFileReader = None
    if ZstdFileReader is not None:
        return io.BufferedReader(_RustZstdRawIO(ZstdFileReader(str(path))))
    try:
        import zstandard  # type: ignore[import-not-found]
    except Exception as exc:
        raise RuntimeError(
            "Reading .zst files requires the Rust ZstdFileReader extension "
            "(rebuild JanusX native extension) or optional `zstandard`."
        ) from exc
    raw = open(path, "rb")
    try:
        return zstandard.ZstdDecompressor().stream_reader(
            raw, read_across_frames=True, closefd=True
        )
    except Exception:
        raw.close()
        raise


@contextmanager
def open_text_auto(
    path: str,
    *,
    encoding: str = "utf-8",
    errors: str = "strict",
    buffering: int = -1,
) -> Iterator[TextIO]:
    """Open plain or zstd-compressed text with the same streaming interface."""
    if str(path).lower().endswith(".zst"):
        with _open_zstd_raw(str(path)) as decoder:
            with io.TextIOWrapper(
                decoder, encoding=encoding, errors=errors
            ) as text:
                yield text
        return
    with open(
        path, "r", encoding=encoding, errors=errors, buffering=buffering
    ) as text:
        yield text
