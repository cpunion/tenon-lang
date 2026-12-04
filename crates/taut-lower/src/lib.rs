//! Shared backend-agnostic lowering passes and runtime ABI metadata for Taut.
//!
//! Consumed by both Cranelift JIT (`taut-codegen`) and LLVM AOT / WASM (`taut-llvm`),
//! keeping zero dependency on Cranelift, LLVM, or GPU shader compilers (`naga`).

pub mod async_cfg;
pub mod common;
pub mod linear_graph;
pub mod lower_interfaces;

pub use common::*;
