// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! OpenEngine v1 (`openengine.v1.Inference` + `openengine.v1.Control`) gRPC server
//! for direct and sidecar integration with Dynamo.

pub mod service;

pub use service::{OpenEngineService, openengine_control_server, openengine_inference_server};
