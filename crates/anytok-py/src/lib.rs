//! Native PyO3 Python SDK for `anytok` (ABI3 `cp38+` universal wheel, GIL-free SIMD + `rayon` execution).

use std::path::Path;

use anytok_core::{
    CostOptions, FitOptions, ImageDetail, NormalizedPayload, XraySession as CoreXraySession,
    audit_directory,
    bpe::{count_model_tokens_with_special, count_text_tokens, preload_all_exact_tables},
    compare, count, fit_json_payload, global_registry, is_exact_model as core_is_exact_model,
    resolve_model_fast, version as core_version, xray, xray_fast_json_bytes,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBool, PyDict, PyFloat, PyInt, PyList, PyString};
use rayon::prelude::*;
use serde_json::{Value, json};

fn value_to_py<'py>(py: Python<'py>, val: &Value) -> PyResult<Bound<'py, PyAny>> {
    match val {
        Value::Null => Ok(py.None().into_bound(py)),
        Value::Bool(b) => Ok(PyBool::new(py, *b).to_owned().into_any()),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(i.into_pyobject(py)?.into_any())
            } else if let Some(u) = n.as_u64() {
                Ok(u.into_pyobject(py)?.into_any())
            } else {
                Ok((n.as_f64().unwrap_or(0.0)).into_pyobject(py)?.into_any())
            }
        }
        Value::String(s) => Ok(PyString::new(py, s).into_any()),
        Value::Array(arr) => {
            let items: Vec<Bound<'py, PyAny>> = arr
                .iter()
                .map(|x| value_to_py(py, x))
                .collect::<PyResult<_>>()?;
            Ok(PyList::new(py, items)?.into_any())
        }
        Value::Object(map) => {
            let dict = PyDict::new(py);
            for (k, v) in map {
                dict.set_item(k, value_to_py(py, v)?)?;
            }
            Ok(dict.into_any())
        }
    }
}

fn py_to_value(obj: &Bound<'_, PyAny>) -> PyResult<Value> {
    if obj.is_none() {
        return Ok(Value::Null);
    }
    if let Ok(b) = obj.downcast::<PyBool>() {
        return Ok(Value::Bool(b.is_true()));
    }
    if let Ok(s) = obj.downcast::<PyString>() {
        return Ok(Value::String(s.to_cow()?.into_owned()));
    }
    if let Ok(i) = obj.downcast::<PyInt>() {
        if let Ok(v) = i.extract::<i64>() {
            return Ok(json!(v));
        }
        if let Ok(v) = i.extract::<u64>() {
            return Ok(json!(v));
        }
    }
    if let Ok(f) = obj.downcast::<PyFloat>() {
        return Ok(json!(f.value()));
    }
    if let Ok(list) = obj.downcast::<PyList>() {
        let mut out = Vec::with_capacity(list.len());
        for item in list.iter() {
            out.push(py_to_value(&item)?);
        }
        return Ok(Value::Array(out));
    }
    if let Ok(dict) = obj.downcast::<PyDict>() {
        let mut map = serde_json::Map::with_capacity(dict.len());
        for (k, v) in dict.iter() {
            let key = k.extract::<String>()?;
            map.insert(key, py_to_value(&v)?);
        }
        return Ok(Value::Object(map));
    }
    // Fallback via Python's `json.dumps` for custom Mapping/dataclass objects
    let py = obj.py();
    let json_mod = py.import("json")?;
    let dumped: String = json_mod.call_method1("dumps", (obj,))?.extract()?;
    serde_json::from_str(&dumped).map_err(|e| PyValueError::new_err(format!("Invalid JSON payload: {e}")))
}

fn parse_payload_input(payload: &Bound<'_, PyAny>) -> PyResult<(NormalizedPayload, Option<Value>)> {
    if let Ok(s) = payload.downcast::<PyString>() {
        let text_cow = s.to_cow()?;
        let text = text_cow.as_ref();
        if let Ok(v) = serde_json::from_str::<Value>(text)
            && v.is_object()
        {
            let norm = NormalizedPayload::from_json_value(&v);
            return Ok((norm, Some(v)));
        }
        return Ok((NormalizedPayload::from_plain_text(text.to_owned()), None));
    }
    let val = py_to_value(payload)?;
    let norm = NormalizedPayload::from_json_value(&val);
    Ok((norm, Some(val)))
}

/// Exact GIL-free raw text token count on any of the 809 models (OpenRouter, Ollama, Bedrock, Vertex, Azure, RAG).
#[pyfunction]
#[pyo3(signature = (text, model="openai/gpt-4o", special_tokens=false))]
fn count_raw(py: Python<'_>, text: &str, model: &str, special_tokens: bool) -> PyResult<usize> {
    let spec = resolve_model_fast(model)
        .ok_or_else(|| PyValueError::new_err(format!("Unknown model '{model}'")))?;
    let fam = spec.tokenizer;
    let can_id = spec.id.as_str();
    Ok(py.allow_threads(|| {
        if special_tokens {
            count_model_tokens_with_special(text, model, can_id, fam)
        } else {
            count_text_tokens(text, fam)
        }
    }))
}

/// Multi-core `rayon` parallel batch token counting (`list[str] -> list[int]`), releasing the Python GIL.
#[pyfunction]
#[pyo3(signature = (texts, model="openai/gpt-4o", special_tokens=false))]
fn count_batch(
    py: Python<'_>,
    texts: Vec<String>,
    model: &str,
    special_tokens: bool,
) -> PyResult<Vec<usize>> {
    let spec = resolve_model_fast(model)
        .ok_or_else(|| PyValueError::new_err(format!("Unknown model '{model}'")))?;
    let fam = spec.tokenizer;
    let can_id = spec.id.as_str();
    Ok(py.allow_threads(|| {
        if special_tokens {
            texts
                .par_iter()
                .map(|t| count_model_tokens_with_special(t, model, can_id, fam))
                .collect()
        } else {
            texts
                .par_iter()
                .map(|t| count_text_tokens(t, fam))
                .collect()
        }
    }))
}

/// Returns `True` if `model` uses an embedded official open vocabulary (`100%` exact),
/// or `False` for closed proprietary server-only tokenizers (`Claude`, `Gemini`, `Nova`, `Grok-3/4`).
#[pyfunction]
#[pyo3(signature = (model="openai/gpt-4o"))]
fn is_exact_model(model: &str) -> PyResult<bool> {
    core_is_exact_model(model)
        .ok_or_else(|| PyValueError::new_err(format!("Unknown model '{model}'")))
}

/// Pre-flight multimodal & chat token count + cost estimation (accepts `dict` or JSON/plain `str`).
#[pyfunction]
#[pyo3(signature = (payload, model=None, output_tokens=0, batch_mode=false))]
fn py_count<'py>(
    py: Python<'py>,
    payload: &Bound<'py, PyAny>,
    model: Option<&str>,
    output_tokens: usize,
    batch_mode: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let (norm, _) = parse_payload_input(payload)?;
    let opts = CostOptions {
        expected_output_tokens: output_tokens,
        batch_mode,
        ..CostOptions::default()
    };
    let res = py
        .allow_threads(|| count(&norm, model, opts))
        .map_err(PyValueError::new_err)?;
    let val = serde_json::to_value(res).map_err(|e| PyValueError::new_err(e.to_string()))?;
    value_to_py(py, &val)
}

/// Full multimodal + MCP Prompt X-Ray with automatic Prompt-Cache Buster & oversized image detection.
#[pyfunction]
#[pyo3(signature = (payload, model=None, output_tokens=0))]
fn py_xray<'py>(
    py: Python<'py>,
    payload: &Bound<'py, PyAny>,
    model: Option<&str>,
    output_tokens: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let (norm, _) = parse_payload_input(payload)?;
    let opts = CostOptions {
        expected_output_tokens: output_tokens,
        ..CostOptions::default()
    };
    let rep = py
        .allow_threads(|| xray(&norm, model, opts))
        .map_err(PyValueError::new_err)?;
    let val = serde_json::to_value(rep).map_err(|e| PyValueError::new_err(e.to_string()))?;
    value_to_py(py, &val)
}

/// Multi-provider comparison matrix across flagship or all 809 models.
#[pyfunction]
#[pyo3(signature = (payload, models=None, all_models=false, output_tokens=0))]
fn py_compare<'py>(
    py: Python<'py>,
    payload: &Bound<'py, PyAny>,
    models: Option<Vec<String>>,
    all_models: bool,
    output_tokens: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let (norm, _) = parse_payload_input(payload)?;
    let explicit: Option<Vec<String>> = if models.is_some() {
        models
    } else if all_models {
        Some(
            global_registry()
                .all_models()
                .iter()
                .map(|m| m.id.clone())
                .collect(),
        )
    } else {
        None
    };
    let opts = CostOptions {
        expected_output_tokens: output_tokens,
        ..CostOptions::default()
    };
    let rows = py.allow_threads(|| compare(&norm, explicit.as_deref(), opts));
    let val = serde_json::to_value(rows).map_err(|e| PyValueError::new_err(e.to_string()))?;
    value_to_py(py, &val)
}

/// Scan a repository directory for CLAUDE.md, AGENTS.md, SKILL.md, .cursorrules, and mcp.json bloat.
#[pyfunction]
#[pyo3(signature = (directory=".", model=None))]
fn audit<'py>(
    py: Python<'py>,
    directory: &str,
    model: Option<&str>,
) -> PyResult<Bound<'py, PyAny>> {
    let rep = py
        .allow_threads(|| audit_directory(Path::new(directory), model))
        .map_err(PyValueError::new_err)?;
    let val = serde_json::to_value(rep).map_err(|e| PyValueError::new_err(e.to_string()))?;
    value_to_py(py, &val)
}

/// AST-safe context budget trimmer: fits within `max_input_tokens` or `max_cost_usd` without orphaning tool calls.
#[pyfunction]
#[pyo3(signature = (payload, model="openai/gpt-4o", max_input_tokens=None, max_cost_usd=None, reserve_output_tokens=0))]
fn fit<'py>(
    py: Python<'py>,
    payload: &Bound<'py, PyAny>,
    model: &str,
    max_input_tokens: Option<usize>,
    max_cost_usd: Option<f64>,
    reserve_output_tokens: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let (_, val_opt) = parse_payload_input(payload)?;
    let val = val_opt.ok_or_else(|| {
        PyValueError::new_err("`fit` expects a chat JSON dict or serialized JSON object string")
    })?;
    let opts = FitOptions {
        model: model.to_owned(),
        max_input_tokens,
        max_cost_usd,
        reserve_output_tokens,
        max_old_tool_result_chars: 1200,
    };
    let rep = py
        .allow_threads(|| fit_json_payload(val, &opts))
        .map_err(PyValueError::new_err)?;
    let out = serde_json::to_value(rep).map_err(|e| PyValueError::new_err(e.to_string()))?;
    value_to_py(py, &out)
}

/// Pre-warm all 49 embedded official vocabularies into zero-copy POSIX `mmap` tables (`0` network calls).
#[pyfunction]
fn sync(py: Python<'_>) {
    py.allow_threads(preload_all_exact_tables);
}

/// List all 809 canonical model specifications embedded in `anytok`.
#[pyfunction]
fn list_models<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
    let models = global_registry().all_models();
    let val = serde_json::to_value(models).map_err(|e| PyValueError::new_err(e.to_string()))?;
    value_to_py(py, &val)
}

/// Zero-DOM streaming JSON X-Ray returning granular token counts and `%` shares (`instructions`, `tools`,
/// `user_messages`, `last_user`, `assistant_messages`, `reasoning`, `tool_calls`, `tool_results`, `media`, `framing_overhead`).
#[pyfunction]
#[pyo3(signature = (payload_json, model=None, output_tokens=0, batch_mode=false))]
fn xray_fast<'py>(
    py: Python<'py>,
    payload_json: &str,
    model: Option<&str>,
    output_tokens: usize,
    batch_mode: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let opts = CostOptions {
        expected_output_tokens: output_tokens,
        batch_mode,
        ..CostOptions::default()
    };
    let rep = py
        .allow_threads(|| xray_fast_json_bytes(payload_json.as_bytes(), model, opts))
        .map_err(PyValueError::new_err)?;
    let val = serde_json::to_value(rep).map_err(|e| PyValueError::new_err(e.to_string()))?;
    value_to_py(py, &val)
}

/// Incremental nanosecond 1,000,000+ token context X-Ray session (`100%` exact, `0%` collision risk).
#[pyclass]
struct XraySession {
    inner: CoreXraySession,
}

#[pymethods]
impl XraySession {
    #[new]
    #[pyo3(signature = (model="openai/gpt-4o"))]
    fn new(model: &str) -> PyResult<Self> {
        let inner = CoreXraySession::new(model).map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn model_id(&self) -> &str {
        self.inner.model_id()
    }

    #[getter]
    fn is_exact_tokenizer(&self) -> bool {
        self.inner.is_exact_tokenizer()
    }

    fn set_instructions(&mut self, instructions: &str) {
        self.inner.set_instructions(instructions);
    }

    fn add_instructions(&mut self, instructions: &str) {
        self.inner.add_instructions(instructions);
    }

    fn clear_tools(&mut self) {
        self.inner.clear_tools();
    }

    #[pyo3(signature = (name, description="", property_count=0, enum_items=0, schema_fragments=None))]
    fn add_tool(
        &mut self,
        name: &str,
        description: &str,
        property_count: usize,
        enum_items: usize,
        schema_fragments: Option<Vec<String>>,
    ) -> usize {
        let frags = schema_fragments.unwrap_or_default();
        let refs: Vec<&str> = frags.iter().map(String::as_str).collect();
        self.inner
            .add_tool(name, description, property_count, enum_items, &refs)
    }

    fn add_tools_json(&mut self, tools_json: &str) -> PyResult<usize> {
        self.inner
            .add_tools_json(tools_json)
            .map_err(PyValueError::new_err)
    }

    fn append_user(&mut self, text: &str) -> usize {
        self.inner.append_user(text)
    }

    fn append_assistant(&mut self, text: &str) -> usize {
        self.inner.append_assistant(text)
    }

    fn append_reasoning(&mut self, thinking_text: &str) -> usize {
        self.inner.append_reasoning(thinking_text)
    }

    #[pyo3(signature = (id, name, arguments_json="{}"))]
    fn append_tool_call(&mut self, id: &str, name: &str, arguments_json: &str) -> usize {
        self.inner.append_tool_call(id, name, arguments_json)
    }

    fn append_tool_result(&mut self, tool_call_id: &str, content_text: &str) -> usize {
        self.inner.append_tool_result(tool_call_id, content_text)
    }

    #[pyo3(signature = (width, height, detail="auto"))]
    fn append_image(&mut self, width: u32, height: u32, detail: &str) -> usize {
        let det = match detail {
            "low" => ImageDetail::Low,
            "high" => ImageDetail::High,
            _ => ImageDetail::Auto,
        };
        self.inner.append_image(width, height, det)
    }

    fn append_pdf_pages(&mut self, pages: u32) -> usize {
        self.inner.append_pdf_pages(pages)
    }

    fn pop_last(&mut self) -> bool {
        self.inner.pop_last()
    }

    fn trim_oldest_to_fit(&mut self, max_input_tokens: usize) -> usize {
        self.inner.trim_oldest_to_fit(max_input_tokens)
    }

    fn total_input_tokens(&self) -> usize {
        self.inner.total_input_tokens()
    }

    #[pyo3(signature = (output_tokens=0, batch_mode=false))]
    fn report<'py>(
        &self,
        py: Python<'py>,
        output_tokens: usize,
        batch_mode: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let rep = self.inner.report(CostOptions {
            expected_output_tokens: output_tokens,
            batch_mode,
            ..CostOptions::default()
        });
        let val = serde_json::to_value(rep).map_err(|e| PyValueError::new_err(e.to_string()))?;
        value_to_py(py, &val)
    }

    fn top_tools<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let val = serde_json::to_value(self.inner.top_tools())
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        value_to_py(py, &val)
    }
}

#[pyfunction]
fn version() -> &'static str {
    core_version()
}

#[pymodule]
fn _anytok(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", core_version())?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(count_raw, m)?)?;
    m.add_function(wrap_pyfunction!(count_batch, m)?)?;
    m.add_function(wrap_pyfunction!(is_exact_model, m)?)?;
    m.add_function(wrap_pyfunction!(py_count, m)?)?;
    m.add_function(wrap_pyfunction!(py_xray, m)?)?;
    m.add_function(wrap_pyfunction!(xray_fast, m)?)?;
    m.add_class::<XraySession>()?;
    m.add_function(wrap_pyfunction!(py_compare, m)?)?;
    m.add_function(wrap_pyfunction!(audit, m)?)?;
    m.add_function(wrap_pyfunction!(fit, m)?)?;
    m.add_function(wrap_pyfunction!(sync, m)?)?;
    m.add_function(wrap_pyfunction!(list_models, m)?)?;
    Ok(())
}
