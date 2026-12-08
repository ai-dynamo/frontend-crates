// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Production Tonic gRPC server serving OpenEngine v1 (`Inference` + `Control`) and `grpc.health.v1.Health`.

pub mod server;

pub use server::{
    GrpcServer, GrpcServerConfig, build_grpc_routes, merge_grpc_into_http_router,
    spawn_health_status_watcher,
};
