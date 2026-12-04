//! Taut host runtime crate (`taut-rt`).
//!
//! Shares the single C11 Perceus RC core (`c/taut_perceus_core.c`) with LLVM AOT (`taut-llvm`)
//! via [`PERCEUS_CORE_C_SRC`] so Cranelift JIT and LLVM AOT execute the exact same RC,
//! overflow-bitmap, COW, Weak, Text, List, Cell, and AsyncFrame runtime.

/// Authoritative C11 Perceus RC core source shared between JIT (`build.rs`) and LLVM AOT.
pub const PERCEUS_CORE_C_SRC: &str = include_str!("../c/taut_perceus_core.c");

pub mod perceus;
pub mod syscalls;
pub mod systems;
