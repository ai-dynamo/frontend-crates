// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Production HTTP server and OpenAI/Anthropic/operational route handlers.

pub mod handlers;
pub mod server;
pub mod write_timeout;

pub use handlers::build_router;
pub use server::{HttpServer, HttpServerConfig, bind_listener, listen_socket_addr};
