use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

#[pyfunction]
#[pyo3(signature = (models, traits, include_farmcpu=false))]
pub fn gwas_trait_model_schedule<'py>(
    py: Python<'py>,
    models: Vec<String>,
    traits: Vec<String>,
    include_farmcpu: bool,
) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    if traits.is_empty() {
        return Ok(out);
    }

    let mut model_list: Vec<String> = models
        .into_iter()
        .map(|m| m.trim().to_ascii_lowercase())
        .filter(|m| !m.is_empty())
        .collect();
    if include_farmcpu {
        model_list.push("farmcpu".to_string());
    }
    if model_list.is_empty() {
        return Ok(out);
    }

    let trait_total = traits.len();
    let model_last = model_list.len() - 1;
    for (trait_idx, trait_name_raw) in traits.iter().enumerate() {
        let trait_name = trait_name_raw.trim().to_string();
        for (model_idx, model_name) in model_list.iter().enumerate() {
            let item = PyDict::new(py);
            item.set_item("model", model_name.as_str())?;
            item.set_item("trait", trait_name.as_str())?;
            item.set_item("trait_idx", trait_idx)?;
            item.set_item("model_idx", model_idx)?;
            item.set_item("emit_trait_header", model_idx == 0)?;
            item.set_item(
                "emit_blank_after",
                model_idx == model_last && (trait_idx + 1) < trait_total,
            )?;
            item.set_item("is_farmcpu", model_name == "farmcpu")?;
            out.append(item)?;
        }
    }
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (models, traits, include_farmcpu=false))]
pub fn gwas_trait_model_dispatch_v2<'py>(
    py: Python<'py>,
    models: Vec<String>,
    traits: Vec<String>,
    include_farmcpu: bool,
) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    if traits.is_empty() {
        return Ok(out);
    }

    let mut model_list: Vec<String> = Vec::new();
    for raw in models {
        let mk = raw.trim().to_ascii_lowercase();
        let norm = match mk.as_str() {
            "lm" => Some("lm"),
            "lmm" => Some("lmm"),
            "lmm2" => Some("lmm2"),
            "fvlmm" => Some("fvlmm"),
            "algwas" => Some("algwas"),
            "splmm" => Some("splmm"),
            "mflmm" => Some("mflmm"),
            _ => None,
        };
        if let Some(v) = norm {
            model_list.push(v.to_string());
        }
    }
    if include_farmcpu {
        model_list.push("farmcpu".to_string());
    }
    if model_list.is_empty() {
        return Ok(out);
    }

    let trait_total = traits.len();
    let model_last = model_list.len() - 1;
    for (trait_idx, trait_name_raw) in traits.iter().enumerate() {
        let trait_name = trait_name_raw.trim().to_string();
        for (model_idx, model_name) in model_list.iter().enumerate() {
            let route = match model_name.as_str() {
                "lm" => "lm_stream",
                "lmm" => "lmm_stream",
                "lmm2" => "lmm2_stream",
                "fvlmm" => "fvlmm_stream",
                "farmcpu" => "farmcpu",
                "algwas" => "algwas",
                "splmm" => "splmm",
                "mflmm" => "mflmm",
                _ => "unknown",
            };
            let item = PyDict::new(py);
            item.set_item("model", model_name.as_str())?;
            item.set_item("route", route)?;
            item.set_item("trait", trait_name.as_str())?;
            item.set_item("trait_idx", trait_idx)?;
            item.set_item("model_idx", model_idx)?;
            item.set_item("emit_trait_header", model_idx == 0)?;
            item.set_item(
                "emit_blank_after",
                model_idx == model_last && (trait_idx + 1) < trait_total,
            )?;
            item.set_item("is_farmcpu", model_name == "farmcpu")?;
            out.append(item)?;
        }
    }
    Ok(out)
}
