//! Streaming zstd file reader exposed to Python via PyO3.
//!
//! Replaces the external Python `zstandard` C-extension dependency by reusing
//! the `zstd` crate already bundled into the JanusX native extension.

use std::fs::File;
use std::io::{BufReader, Read};

use pyo3::exceptions::PyOSError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// Streaming zstd decompressor backed by `zstd::stream::read::Decoder`.
///
/// Transparently decodes concatenated RFC 8878 zstd frames, matching
/// `zstandard.ZstdDecompressor().stream_reader(..., read_across_frames=True)`.
#[pyclass]
pub struct ZstdFileReader {
    decoder: Option<zstd::stream::read::Decoder<'static, BufReader<File>>>,
}

#[pymethods]
impl ZstdFileReader {
    #[new]
    fn new(path: &str) -> PyResult<Self> {
        let file = File::open(path)
            .map_err(|err| PyOSError::new_err(format!("failed to open {path}: {err}")))?;
        let decoder = zstd::stream::read::Decoder::new(file).map_err(|err| {
            PyOSError::new_err(format!(
                "failed to initialize zstd decoder for {path}: {err}"
            ))
        })?;
        Ok(Self {
            decoder: Some(decoder),
        })
    }

    #[pyo3(signature = (size = None))]
    fn read<'py>(&mut self, py: Python<'py>, size: Option<isize>) -> PyResult<Bound<'py, PyBytes>> {
        let Some(decoder) = self.decoder.as_mut() else {
            return Ok(PyBytes::new(py, &[]));
        };
        match size {
            Some(n) if n == 0 => Ok(PyBytes::new(py, &[])),
            Some(n) if n > 0 => {
                let target = n as usize;
                let mut buf = vec![0u8; target];
                let mut filled = 0usize;
                while filled < target {
                    let got = decoder
                        .read(&mut buf[filled..])
                        .map_err(|err| PyOSError::new_err(format!("zstd read error: {err}")))?;
                    if got == 0 {
                        break;
                    }
                    filled += got;
                }
                buf.truncate(filled);
                Ok(PyBytes::new(py, &buf))
            }
            _ => {
                let mut buf = Vec::new();
                decoder
                    .read_to_end(&mut buf)
                    .map_err(|err| PyOSError::new_err(format!("zstd read error: {err}")))?;
                Ok(PyBytes::new(py, &buf))
            }
        }
    }

    fn close(&mut self) {
        self.decoder = None;
    }

    #[getter]
    fn closed(&self) -> bool {
        self.decoder.is_none()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn decodes_concatenated_zstd_frames() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!(
            "janusx_zstd_reader_test_{}.zst",
            std::process::id()
        ));
        let frame1 = zstd::bulk::compress(b"#CHROM\tPOS\n1\t100\n", 1).expect("compress frame1");
        let frame2 = zstd::bulk::compress(b"1\t200\n2\t300\n", 1).expect("compress frame2");
        {
            let mut f = File::create(&path).expect("create temp zst");
            f.write_all(&frame1).expect("write frame1");
            f.write_all(&frame2).expect("write frame2");
        }
        let file = File::open(&path).expect("open temp zst");
        let mut dec = zstd::stream::read::Decoder::new(file).expect("decoder");
        let mut out = String::new();
        dec.read_to_string(&mut out).expect("read_to_string");
        let _ = std::fs::remove_file(&path);
        assert_eq!(out, "#CHROM\tPOS\n1\t100\n1\t200\n2\t300\n");
    }
}
