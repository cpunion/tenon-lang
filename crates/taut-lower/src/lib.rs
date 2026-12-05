//! Shared backend-agnostic lowering passes, canonical ABI layouts, overflow RC bitmaps,
//! and unified ownership/POD plans for Taut.
//!
//! Consumed identically by Cranelift JIT (`taut-codegen`), LLVM AOT (`taut-llvm`),
//! and LLVM WASM32 (`taut-llvm::wasm_llvm`), keeping zero dependency on Cranelift,
//! LLVM, or GPU shader compilers (`naga`).

pub mod async_cfg;
pub mod common;
pub mod layout;
pub mod linear_graph;
pub mod lower_interfaces;
pub mod ownership;
pub mod ssa_ir;

pub use common::*;
pub use layout::{
    EnumVariantLayout, FieldLayout, FnMeta, LayoutTable, RcBitmap, RecordLayout,
};
pub use ownership::OwnershipPlan;
pub use ssa_ir::{
    LoweredBlock, LoweredBlockId, LoweredFn, LoweredInst, LoweredModule, LoweredType,
    lower_to_ssa_ir, verify_lowered_fn, verify_lowered_module,
};
