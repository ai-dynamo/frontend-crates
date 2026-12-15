// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The installed vLLM's own multimodal processor, for models the crate has no
//! native family for. Model rules stay in vLLM; this wrapper owns the Python
//! calls and the exports, and consumers own scheduling and engine conversion.
//! Inputs are RGB images, encoded video and mono PCM. vLLM's loader for the
//! model picks the video frames and calls back into [`NativeVideoDecoder`].
//!
//! Outputs are vLLM-native: [`VllmPreparedItem::kwargs_msgpack`] is what vLLM's
//! `MsgpackEncoder` writes for one item, and only the vLLM version that wrote
//! it can read it. Errors: a decoder error keeps its kind through vLLM; else a
//! Python `ValueError` or `TypeError` is the request's fault
//! ([`MmError::InvalidInput`]) and anything else is internal.

mod types;
pub use types::*;

use crate::video_decode::{self, Video, VideoDecodeLimits};
use crate::{MmError, Result};
use pyo3::{
    exceptions::{PyAttributeError, PyImportError, PyRuntimeError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyByteArray, PyBytes, PyDict, PyList, PyModule},
};
use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, Mutex},
};

use exceptions::{MediaInvalid, MediaLimitExceeded, MediaUnsupported};

/// Decoder error kinds; `from_py` finds them again however vLLM wraps them.
// pyo3 0.22's macro checks a `gil-refs` cfg this crate does not declare.
#[allow(unexpected_cfgs)]
mod exceptions {
    use pyo3::exceptions::{PyRuntimeError, PyValueError};
    pyo3::create_exception!(dynamo_multimodal_vllm, MediaInvalid, PyValueError);
    pyo3::create_exception!(dynamo_multimodal_vllm, MediaUnsupported, PyRuntimeError);
    pyo3::create_exception!(dynamo_multimodal_vllm, MediaLimitExceeded, PyValueError);
}

/// The vLLM release this wrapper is tested with. It also uses vLLM internals
/// (listed in `vllm_python.py`), so another release may fail at `load`.
pub const TESTED_VLLM_VERSION: &str = "0.35.0";

#[derive(Clone)]
pub struct VllmPythonProcessor {
    processor: Arc<Mutex<Py<PyAny>>>,
    metadata: VllmProcessorMetadata,
}

type ItemExport = (String, usize, usize, usize, Option<Vec<bool>>, Vec<u8>);

impl VllmPythonProcessor {
    /// Load the processor for `engine_args`: vLLM `EngineArgs` keyword
    /// arguments, including `model`, that must match the engine's. Blocks
    /// while vLLM imports and builds the processor; as for `prepare`, callers
    /// must not hold the GIL.
    ///
    /// Errors: [`MmError::Unsupported`] when vLLM has no multimodal processor
    /// for the model, or none of its image, video and audio inputs is enabled;
    /// [`MmError::InvalidInput`] for arguments vLLM rejects;
    /// [`MmError::Internal`] when vLLM is missing or lacks an internal this
    /// wrapper uses.
    pub fn load(engine_args: &serde_json::Map<String, serde_json::Value>) -> Result<Self> {
        let engine_args = serde_json::Value::Object(engine_args.clone()).to_string();
        let module = wrapper_module()?;
        Python::with_gil(|py| {
            let module = module.bind(py);
            let processor = module
                .getattr("PythonProcessor")
                .and_then(|class| class.call1((engine_args,)))
                .map_err(|error| load_error(py, Some(module), error))?;
            let metadata: String = processor
                .getattr("metadata")
                .and_then(|metadata| metadata.extract())
                .map_err(|error| load_error(py, None, error))?;
            let metadata = serde_json::from_str(&metadata)
                .map_err(|e| MmError::internal(format!("vLLM processor metadata: {e}")))?;
            Ok(Self {
                processor: Arc::new(Mutex::new(processor.unbind())),
                metadata,
            })
        })
    }

    pub fn metadata(&self) -> &VllmProcessorMetadata {
        &self.metadata
    }

    /// Process the whole request. Validate input support before entering Python.
    /// The mutex is acquired before the GIL; callers must not hold the GIL while
    /// invoking this blocking API. The caller decodes images and audio; vLLM's
    /// loader samples video and its parser resamples audio to the model rate.
    pub fn prepare(&self, request: VllmProcessorRequest<'_>) -> Result<VllmPreparedOutput> {
        let mut expected = HashMap::new();
        for input in request.media {
            let modality = match input {
                MediaInput::Image(image) => {
                    validate_rgb(image)?;
                    "image"
                }
                MediaInput::Video(video) => {
                    if video.bytes.is_empty()
                        || video.fps.is_some_and(|fps| !fps.is_finite() || fps <= 0.)
                    {
                        return Err(MmError::invalid_input(
                            "Expected video bytes and a positive fps",
                        ));
                    }
                    "video"
                }
                MediaInput::Audio(audio) => {
                    if audio.samples.is_empty()
                        || audio.sample_rate == 0
                        || audio.channels != 1
                        || audio.samples.iter().any(|sample| !sample.is_finite())
                    {
                        return Err(MmError::invalid_input(
                            "Expected finite mono PCM with a nonzero sample rate",
                        ));
                    }
                    "audio"
                }
            };
            let count = expected.entry(modality.to_owned()).or_insert(0usize);
            *count += 1;
            let maximum = self.metadata.capabilities.get(modality).ok_or_else(|| {
                MmError::unsupported(format!("Processor does not support {modality}"))
            })?;
            if maximum.is_some_and(|maximum| *count > maximum) {
                return Err(MmError::limit_exceeded(format!(
                    "Processor {modality} item limit exceeded"
                )));
            }
        }
        // A panic in an earlier call leaves the Python object usable.
        let processor = self
            .processor
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (prompt_token_ids, exports) = Python::with_gil(|py| -> PyResult<_> {
            let media = PyList::empty_bound(py);
            for input in request.media {
                let item = PyDict::new_bound(py);
                item.set_item("modality", input.modality())?;
                match input {
                    MediaInput::Image(image) => pack_rgb(&item, image)?,
                    MediaInput::Video(video) => {
                        item.set_item("data", PyBytes::new_bound(py, video.bytes))?;
                        item.set_item("fps", video.fps)?;
                    }
                    MediaInput::Audio(audio) => {
                        let bytes: Vec<u8> =
                            audio.samples.iter().flat_map(|s| s.to_le_bytes()).collect();
                        item.set_item("samples", PyBytes::new_bound(py, &bytes))?;
                        item.set_item("sample_rate", audio.sample_rate)?;
                    }
                }
                media.append(item)?;
            }
            let output = processor
                .bind(py)
                .call_method1("prepare", (request.prompt_token_ids.to_vec(), media))?;
            let prompt: Vec<u32> = output.get_item(0)?.extract()?;
            let exports: Vec<ItemExport> = output.get_item(1)?.extract()?;
            Ok((prompt, exports))
        })
        .map_err(|e| from_py(e, "vLLM Python processor processing"))?;
        Ok(VllmPreparedOutput {
            prompt_token_ids,
            items: decode_exports(exports, &expected)?,
        })
    }
}

fn pack_rgb(item: &Bound<'_, PyDict>, image: &RgbImageInput<'_>) -> PyResult<()> {
    item.set_item("width", image.width)?;
    item.set_item("height", image.height)?;
    item.set_item("pixels", PyBytes::new_bound(item.py(), image.pixels))
}

fn validate_rgb(image: &RgbImageInput<'_>) -> Result<()> {
    let bytes = (image.width as usize)
        .checked_mul(image.height as usize)
        .and_then(|n| n.checked_mul(3));
    if image.width == 0 || image.height == 0 || bytes != Some(image.pixels.len()) {
        return Err(MmError::invalid_input(
            "RGB dimensions do not match packed pixel storage",
        ));
    }
    Ok(())
}

fn decode_exports(
    exports: Vec<ItemExport>,
    expected: &HashMap<String, usize>,
) -> Result<Vec<VllmPreparedItem>> {
    if exports.len() != expected.values().sum::<usize>() {
        return Err(MmError::internal("vLLM returned a different item count"));
    }
    let mut seen = HashSet::new();
    exports
        .into_iter()
        .map(
            |(modality, item_index, offset, length, is_embed, kwargs_msgpack)| {
                if expected
                    .get(&modality)
                    .is_none_or(|count| item_index >= *count)
                    || !seen.insert((modality.clone(), item_index))
                {
                    return Err(MmError::internal(
                        "vLLM returned an unknown or duplicate item",
                    ));
                }
                Ok(VllmPreparedItem {
                    modality,
                    item_index,
                    offset,
                    length,
                    is_embed,
                    kwargs_msgpack,
                })
            },
        )
        .collect()
}

/// The wrapper module, run once per process: running it again would reset the
/// decoder backend that loaded processors use. The lock is taken without the
/// GIL, which importing vLLM releases.
fn wrapper_module() -> Result<Py<PyModule>> {
    static MODULE: Mutex<Option<Py<PyModule>>> = Mutex::new(None);
    let mut module = MODULE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    Python::with_gil(|py| {
        if let Some(module) = module.as_ref() {
            return Ok(module.clone_ref(py));
        }
        let created = PyModule::from_code_bound(
            py,
            include_str!("vllm_python.py"),
            "dynamo_multimodal_vllm.py",
            "dynamo_multimodal_vllm",
        )
        .and_then(|created| {
            created.call_method1("register_backend", (NativeVideoDecoder::default(),))?;
            Ok(created.unbind())
        })
        .map_err(|error| load_error(py, None, error))?;
        *module = Some(created.clone_ref(py));
        Ok(created)
    })
}

/// The crate's video decoder, called from the "dynamo" vLLM decoder backend.
/// Both calls release the GIL while they read the container or decode.
#[pyclass(frozen, module = "dynamo_multimodal_vllm")]
#[derive(Default)]
pub struct NativeVideoDecoder {
    limits: VideoDecodeLimits,
}

#[pymethods]
impl NativeVideoDecoder {
    /// `(frame_count, fps, width, height)` of the first video track.
    fn probe(&self, py: Python<'_>, data: &[u8]) -> PyResult<(u64, f64, u32, u32)> {
        py.allow_threads(|| Video::open(&data, &self.limits).map(|video| video.info()))
            .map(|info| (info.frame_count, info.fps, info.width, info.height))
            .map_err(to_py)
    }

    /// Packed RGB (writable, for numpy) of the frames at `indices`, in that
    /// order and with its repeats, with `(frames, height, width)`.
    fn decode<'py>(
        &self,
        py: Python<'py>,
        data: &[u8],
        indices: Vec<u64>,
    ) -> PyResult<(Bound<'py, PyByteArray>, usize, usize, usize)> {
        let (distinct, order) = decode_order(&indices);
        let frames = py
            .allow_threads(|| video_decode::decode_frames(data, &distinct, None, &self.limits))
            .map_err(to_py)?;
        let (height, width) = (frames.height(), frames.width());
        let rgb = match order {
            None => PyByteArray::new_bound(py, frames.rgb()),
            Some(order) => {
                let size = height * width * 3;
                PyByteArray::new_bound_with(py, order.len() * size, |out| {
                    for (chunk, &i) in out.chunks_exact_mut(size).zip(&order) {
                        chunk.copy_from_slice(&frames.rgb()[i * size..(i + 1) * size]);
                    }
                    Ok(())
                })?
            }
        };
        Ok((rgb, indices.len(), height, width))
    }
}

/// The distinct `indices` in stream order, each decoded once, and the position
/// in those of each requested index; `None` when they are already the request.
fn decode_order(indices: &[u64]) -> (Vec<u64>, Option<Vec<usize>>) {
    let mut distinct = indices.to_vec();
    distinct.sort_unstable();
    distinct.dedup();
    if distinct == indices {
        return (distinct, None);
    }
    let order = indices
        .iter()
        .map(|index| distinct.binary_search(index).expect("from indices"))
        .collect();
    (distinct, Some(order))
}

/// Request faults cross Python as `ValueError`, faults here as `RuntimeError`.
fn to_py(error: MmError) -> PyErr {
    let message = error.to_string();
    match error {
        MmError::InvalidInput { .. } => MediaInvalid::new_err(message),
        MmError::LimitExceeded { .. } => MediaLimitExceeded::new_err(message),
        MmError::Unsupported { .. } => MediaUnsupported::new_err(message),
        MmError::Internal { .. } => PyRuntimeError::new_err(message),
    }
}

/// Classify a failure of [`VllmPythonProcessor::load`]; `module` is set once
/// the wrapper module, and so its `UnsupportedModel`, exists.
fn load_error(py: Python<'_>, module: Option<&Bound<'_, PyModule>>, error: PyErr) -> MmError {
    let context = "vLLM Python processor initialization";
    let unsupported = module
        .and_then(|module| module.getattr("UnsupportedModel").ok())
        .is_some_and(|class| error.is_instance_bound(py, &class));
    if unsupported {
        return MmError::unsupported(format!("{context}: {}", error.value_bound(py)));
    }
    if !(error.is_instance_of::<PyImportError>(py) || error.is_instance_of::<PyAttributeError>(py))
    {
        return from_py(error, context);
    }
    let installed = py
        .import_bound("vllm")
        .and_then(|vllm| vllm.getattr("__version__")?.extract::<String>())
        .unwrap_or_else(|_| "not installed".to_owned());
    // Before `module` exists the failure is the wrapper's own vLLM imports;
    // after, it may be the model's processor, with vLLM compatible.
    MmError::internal(match module {
        None => format!(
            "{context}: vLLM {installed} is not compatible (tested with \
             {TESTED_VLLM_VERSION}): {error}"
        ),
        Some(_) => {
            format!("{context}: {error} (vLLM {installed}, tested with {TESTED_VLLM_VERSION})")
        }
    })
}

/// A decoder error keeps its kind through any exception that wraps it; else,
/// as vLLM's server maps them, `ValueError`/`TypeError` are the request's
/// fault and any other exception is a fault here.
fn from_py(error: PyErr, context: &str) -> MmError {
    let message = format!("{context}: {error}");
    Python::with_gil(|py| {
        let mut link = Some(error.value_bound(py).clone().into_any());
        // Chains are short; the bound guards against a cycle.
        for _ in 0..16 {
            let Some(current) = link else { break };
            if current.is_instance_of::<MediaInvalid>() {
                return MmError::invalid_input(message);
            }
            if current.is_instance_of::<MediaUnsupported>() {
                return MmError::unsupported(message);
            }
            if current.is_instance_of::<MediaLimitExceeded>() {
                return MmError::limit_exceeded(message);
            }
            link = linked_exception(&current);
        }
        if error.is_instance_of::<PyValueError>(py) || error.is_instance_of::<PyTypeError>(py) {
            MmError::invalid_input(message)
        } else {
            MmError::internal(message)
        }
    })
}

/// The exception Python's traceback shows next: `__cause__`, else an
/// unsuppressed `__context__`.
fn linked_exception<'py>(error: &Bound<'py, PyAny>) -> Option<Bound<'py, PyAny>> {
    let linked = |name| error.getattr(name).ok().filter(|value| !value.is_none());
    linked("__cause__").or_else(|| {
        let suppressed = error
            .getattr("__suppress_context__")
            .and_then(|value| value.is_truthy())
            .unwrap_or(false);
        if suppressed {
            None
        } else {
            linked("__context__")
        }
    })
}

#[cfg(test)]
mod tests;
