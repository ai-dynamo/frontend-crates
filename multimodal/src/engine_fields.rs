// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Engine fields: the inputs that one processed item gives the model, each
//! named as the model reads it, with how an engine batches it and where it
//! stays. A family binds each item in
//! [`MmFamilyProcessor::engine_fields`](crate::processor::MmFamilyProcessor::engine_fields),
//! so a host lowers every family with one loop. The names and layouts follow
//! vLLM's model inputs; an engine that reads a name differently maps it (for
//! example, SGLang's Gemma 4 reads `image_position_ids`).

use crate::processor::{Modality, ProcessedItem, Tensor, TensorData};
use crate::{MmError, Result};

/// How an engine combines one field over the items of a batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FieldLayout {
    /// One value per item. An engine stacks the values on a new first axis
    /// when their shapes match, and keeps them as a list when they do not
    /// (LLaVA-NeXT images differ in tile count).
    Batched,
    /// The rows of this item, joined on axis 0 with the rows of the other
    /// items.
    Flat,
    /// One integer value per item, which the engine keeps as a list of plain
    /// integers and never stacks: a scalar is an int, a vector a list of ints
    /// (Nemotron VL `imgs_sizes`).
    List,
}

/// One input of one item. A host casts float data to the model's dtype and
/// sends integer data as it is.
#[non_exhaustive]
pub struct EngineField {
    /// The name that the model reads.
    pub name: &'static str,
    pub value: Tensor,
    pub layout: FieldLayout,
    /// The engine keeps the value on the CPU.
    pub keep_on_cpu: bool,
}

pub(crate) fn batched(name: &'static str, keep_on_cpu: bool, value: Tensor) -> EngineField {
    EngineField {
        name,
        value,
        layout: FieldLayout::Batched,
        keep_on_cpu,
    }
}

pub(crate) fn flat(name: &'static str, keep_on_cpu: bool, value: Tensor) -> EngineField {
    EngineField {
        name,
        value,
        layout: FieldLayout::Flat,
        keep_on_cpu,
    }
}

pub(crate) fn list(name: &'static str, keep_on_cpu: bool, value: Tensor) -> EngineField {
    EngineField {
        name,
        value,
        layout: FieldLayout::List,
        keep_on_cpu,
    }
}

pub(crate) fn take_aux(item: &mut ProcessedItem, name: &str) -> Result<Tensor> {
    let index = (item.aux.iter().position(|(key, _)| key == name))
        .ok_or_else(|| MmError::internal(format!("processed item has no `{name}` tensor")))?;
    Ok(item.aux.swap_remove(index).1)
}

pub(crate) fn scalar(value: usize) -> Tensor {
    Tensor {
        shape: Vec::new(),
        data: TensorData::I64(vec![value as i64]),
    }
}

pub(crate) fn ints(values: Vec<i64>) -> Tensor {
    Tensor {
        shape: vec![values.len()],
        data: TensorData::I64(values),
    }
}

pub(crate) fn int_scalar(tensor: &Tensor) -> Result<i64> {
    match &tensor.data {
        TensorData::I64(values) if values.len() == 1 => Ok(values[0]),
        _ => Err(MmError::internal("expected an int64 scalar")),
    }
}

pub(crate) fn rows(tensor: &Tensor) -> usize {
    tensor.shape.first().copied().unwrap_or(1)
}

/// `tensor` without a leading axis of length 1: a batch of one item.
pub(crate) fn unbatch(mut tensor: Tensor) -> Tensor {
    if tensor.shape.first() == Some(&1) {
        tensor.shape.remove(0);
    }
    tensor
}

/// A Qwen-VL or GLM item: flat patches sized by its grid, with the image or
/// video names by its modality.
pub(crate) fn grid_patches(mut item: ProcessedItem) -> Result<Vec<EngineField>> {
    let (grid, patches, pixels) = match item.modality {
        Modality::Video => ("video_grid_thw", "patches_per_video", "pixel_values_videos"),
        _ => ("image_grid_thw", "patches_per_image", "pixel_values"),
    };
    Ok(vec![
        batched(grid, true, take_aux(&mut item, grid)?),
        batched(patches, false, scalar(rows(&item.feature))),
        flat(pixels, false, item.feature),
    ])
}

/// A LLaVA-NeXT or Phi-3-Vision item: its size, and its own tiles.
pub(crate) fn sized_image(mut item: ProcessedItem) -> Result<Vec<EngineField>> {
    let sizes = unbatch(take_aux(&mut item, "image_sizes")?);
    Ok(vec![
        batched("image_sizes", true, sizes),
        batched("pixel_values", false, item.feature),
    ])
}
