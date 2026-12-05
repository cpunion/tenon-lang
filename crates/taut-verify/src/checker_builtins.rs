/// Builtin surface tiers:
/// - `Core`: minimal universal language primitives (~11 total; zero math helpers like `min`/`max`/`round`!).
/// - `GpuKernel`: `@gpu.kernel` shader intrinsics (`gpu_*`).
/// - `StdIntrinsic`: low-level runtime/OS/bytes/SIMD/concurrency primitives backing `std.*`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuiltinTier {
    Core,
    GpuKernel,
    StdIntrinsic,
}

pub(crate) struct BuiltinSig {
    pub name: &'static str,
    pub arity: usize,
    pub is_pure: bool,
    pub allocates: bool,
    pub param_types: &'static [&'static str],
    pub ret_type: &'static str,
}

/// Returns the strictly minimal Core language builtins available without imports.
/// Math/utility helpers (`min`, `max`, `round`, `floor`, `ceil`, `abs`, `clamp`, `sqrt`, `sum`)
/// live in `std.math` rather than the compiler builtin table.
pub fn core_builtin_names() -> &'static [&'static str] {
    &[
        "print",
        "len",
        "push",
        "panic",
        "Ok",
        "Err",
        "Some",
        "size_of",
        "align_of",
        "offset_of",
        "is_finite",
    ]
}

pub fn builtin_tier(name: &str) -> Option<BuiltinTier> {
    if lookup_builtin(name).is_none() {
        return None;
    }
    if core_builtin_names().contains(&name) {
        Some(BuiltinTier::Core)
    } else if name.starts_with("gpu_") {
        Some(BuiltinTier::GpuKernel)
    } else {
        Some(BuiltinTier::StdIntrinsic)
    }
}

pub(crate) const BUILTIN_SIGS: &[BuiltinSig] = &[
    // Minimal Core language builtins (note: `print` is variadic: 1+ args of Int/Float/Bool/Text;
    // `min`/`max`/`round`/`abs`/`floor`/`ceil`/`clamp`/`sqrt` live strictly in `std.math`!)
    BuiltinSig { name: "print", arity: 1, is_pure: false, allocates: false, param_types: &["Any"], ret_type: "Unit" },
    BuiltinSig { name: "len", arity: 1, is_pure: true, allocates: false, param_types: &["Any"], ret_type: "Int" },
    BuiltinSig { name: "push", arity: 2, is_pure: true, allocates: true, param_types: &["Any", "Any"], ret_type: "List[Any]" },
    BuiltinSig { name: "list_filled", arity: 2, is_pure: true, allocates: true, param_types: &["Int", "Any"], ret_type: "List[Any]" },
    BuiltinSig { name: "list_pop_shrink", arity: 1, is_pure: true, allocates: true, param_types: &["Any"], ret_type: "List[Any]" },
    BuiltinSig { name: "yield_val", arity: 1, is_pure: false, allocates: true, param_types: &["Any"], ret_type: "Any" },
    BuiltinSig { name: "block_on", arity: 1, is_pure: false, allocates: true, param_types: &["Any"], ret_type: "Any" },
    BuiltinSig { name: "async_task", arity: 1, is_pure: false, allocates: true, param_types: &["Any"], ret_type: "Future[Any]" },
    BuiltinSig { name: "future_poll", arity: 1, is_pure: false, allocates: false, param_types: &["Any"], ret_type: "Bool" },
    BuiltinSig { name: "future_result", arity: 1, is_pure: false, allocates: false, param_types: &["Any"], ret_type: "Any" },
    BuiltinSig { name: "future_wait_hint", arity: 1, is_pure: false, allocates: false, param_types: &["Any"], ret_type: "Int" },
    BuiltinSig { name: "panic", arity: 1, is_pure: true, allocates: false, param_types: &["Text"], ret_type: "Any" },
    // Polymorphic Option / Result constructors
    BuiltinSig { name: "Ok", arity: 1, is_pure: true, allocates: true, param_types: &["Any"], ret_type: "Result[Any, Any]" },
    BuiltinSig { name: "Err", arity: 1, is_pure: true, allocates: true, param_types: &["Any"], ret_type: "Result[Any, Any]" },
    BuiltinSig { name: "Some", arity: 1, is_pure: true, allocates: true, param_types: &["Any"], ret_type: "Option[Any]" },
    // 4 Minimal core byte / text primitives (pure)
    BuiltinSig { name: "byte_at", arity: 2, is_pure: true, allocates: false, param_types: &["Text", "Int"], ret_type: "Int" },
    BuiltinSig { name: "str_slice", arity: 3, is_pure: true, allocates: true, param_types: &["Text", "Int", "Int"], ret_type: "Text" },
    BuiltinSig { name: "byte_to_text", arity: 1, is_pure: true, allocates: true, param_types: &["Int"], ret_type: "Text" },
    BuiltinSig { name: "str_concat", arity: 2, is_pure: true, allocates: true, param_types: &["Text", "Text"], ret_type: "Text" },
    // 6 Minimal IEEE-754 Float64 primitives (pure)
    BuiltinSig { name: "int_to_float", arity: 1, is_pure: true, allocates: false, param_types: &["Int"], ret_type: "Float" },
    BuiltinSig { name: "float_to_int", arity: 1, is_pure: true, allocates: false, param_types: &["Float"], ret_type: "Int" },
    BuiltinSig { name: "float_to_text", arity: 1, is_pure: true, allocates: true, param_types: &["Float"], ret_type: "Text" },
    BuiltinSig { name: "parse_float", arity: 1, is_pure: true, allocates: false, param_types: &["Text"], ret_type: "Float" },
    BuiltinSig { name: "float_is_nan", arity: 1, is_pure: true, allocates: false, param_types: &["Float"], ret_type: "Bool" },
    BuiltinSig { name: "is_finite", arity: 1, is_pure: true, allocates: false, param_types: &["Float"], ret_type: "Bool" },
    BuiltinSig { name: "float_bits", arity: 1, is_pure: true, allocates: false, param_types: &["Float"], ret_type: "Int" },
    // 4 O(n) Byte buffer primitives (pure)
    BuiltinSig { name: "buf_new", arity: 0, is_pure: true, allocates: true, param_types: &[], ret_type: "Int" },
    BuiltinSig { name: "buf_push_str", arity: 2, is_pure: true, allocates: true, param_types: &["Int", "Text"], ret_type: "Int" },
    BuiltinSig { name: "buf_push_slice", arity: 4, is_pure: true, allocates: false, param_types: &["Int", "Text", "AnyInt", "AnyInt"], ret_type: "Int" },
    BuiltinSig { name: "buf_push_byte", arity: 2, is_pure: true, allocates: true, param_types: &["Int", "Int"], ret_type: "Int" },
    BuiltinSig { name: "buf_finish", arity: 1, is_pure: true, allocates: true, param_types: &["Int"], ret_type: "Text" },
    // 10 Minimal OS / I/O / FS / Process syscalls (impure)
    BuiltinSig { name: "sys_write_stdout", arity: 1, is_pure: false, allocates: false, param_types: &["Text"], ret_type: "Int" },
    BuiltinSig { name: "sys_write_stderr", arity: 1, is_pure: false, allocates: false, param_types: &["Text"], ret_type: "Int" },
    BuiltinSig { name: "sys_read_line", arity: 0, is_pure: false, allocates: true, param_types: &[], ret_type: "Text" },
    BuiltinSig { name: "sys_is_eof", arity: 0, is_pure: false, allocates: false, param_types: &[], ret_type: "Bool" },
    BuiltinSig { name: "sys_env", arity: 1, is_pure: false, allocates: true, param_types: &["Text"], ret_type: "Text" },
    BuiltinSig { name: "sys_set_env", arity: 2, is_pure: false, allocates: false, param_types: &["Text", "Text"], ret_type: "Bool" },
    BuiltinSig { name: "sys_cwd", arity: 0, is_pure: false, allocates: true, param_types: &[], ret_type: "Text" },
    BuiltinSig { name: "sys_read_file", arity: 1, is_pure: false, allocates: true, param_types: &["Text"], ret_type: "Text" },
    BuiltinSig { name: "sys_file_ok", arity: 0, is_pure: false, allocates: false, param_types: &[], ret_type: "Bool" },
    BuiltinSig { name: "sys_write_file", arity: 2, is_pure: false, allocates: false, param_types: &["Text", "Text"], ret_type: "Bool" },
    BuiltinSig { name: "sys_exec", arity: 1, is_pure: false, allocates: true, param_types: &["Text"], ret_type: "Text" },
    BuiltinSig { name: "sys_exec_args", arity: 2, is_pure: false, allocates: true, param_types: &["Text", "Any"], ret_type: "Text" },
    BuiltinSig { name: "sys_exec_stderr", arity: 0, is_pure: false, allocates: true, param_types: &[], ret_type: "Text" },
    BuiltinSig { name: "sys_exec_exit_code", arity: 0, is_pure: false, allocates: false, param_types: &[], ret_type: "Int" },
    BuiltinSig { name: "sys_fs_open", arity: 2, is_pure: false, allocates: false, param_types: &["Text", "Text"], ret_type: "Int" },
    BuiltinSig { name: "sys_fs_read_bytes", arity: 2, is_pure: false, allocates: true, param_types: &["AnyInt", "AnyInt"], ret_type: "Bytes" },
    BuiltinSig { name: "sys_fs_write_bytes", arity: 2, is_pure: false, allocates: false, param_types: &["AnyInt", "Any"], ret_type: "Int" },
    BuiltinSig { name: "sys_fs_seek", arity: 3, is_pure: false, allocates: false, param_types: &["AnyInt", "AnyInt", "AnyInt"], ret_type: "Int" },
    BuiltinSig { name: "sys_fs_flush", arity: 1, is_pure: false, allocates: false, param_types: &["AnyInt"], ret_type: "Bool" },
    BuiltinSig { name: "sys_fs_close", arity: 1, is_pure: false, allocates: false, param_types: &["AnyInt"], ret_type: "Bool" },
    BuiltinSig { name: "sys_fs_read_file_bytes", arity: 1, is_pure: false, allocates: true, param_types: &["Text"], ret_type: "Bytes" },
    BuiltinSig { name: "sys_fs_write_file_bytes", arity: 2, is_pure: false, allocates: false, param_types: &["Text", "Any"], ret_type: "Bool" },
    BuiltinSig { name: "sys_fs_exists", arity: 1, is_pure: false, allocates: false, param_types: &["Text"], ret_type: "Bool" },
    BuiltinSig { name: "sys_fs_is_dir", arity: 1, is_pure: false, allocates: false, param_types: &["Text"], ret_type: "Bool" },
    BuiltinSig { name: "sys_fs_is_file", arity: 1, is_pure: false, allocates: false, param_types: &["Text"], ret_type: "Bool" },
    BuiltinSig { name: "sys_fs_file_size", arity: 1, is_pure: false, allocates: false, param_types: &["Text"], ret_type: "Int" },
    BuiltinSig { name: "sys_fs_mtime_ms", arity: 1, is_pure: false, allocates: false, param_types: &["Text"], ret_type: "Int" },
    BuiltinSig { name: "sys_fs_mkdir_all", arity: 1, is_pure: false, allocates: false, param_types: &["Text"], ret_type: "Bool" },
    BuiltinSig { name: "sys_fs_remove_file", arity: 1, is_pure: false, allocates: false, param_types: &["Text"], ret_type: "Bool" },
    BuiltinSig { name: "sys_fs_remove_dir_all", arity: 1, is_pure: false, allocates: false, param_types: &["Text"], ret_type: "Bool" },
    BuiltinSig { name: "sys_fs_rename", arity: 2, is_pure: false, allocates: false, param_types: &["Text", "Text"], ret_type: "Bool" },
    BuiltinSig { name: "sys_fs_read_dir", arity: 1, is_pure: false, allocates: true, param_types: &["Text"], ret_type: "List[Text]" },
    // 6 Minimal Raw HTTPS Line-Stream transport syscalls (impure)
    BuiltinSig { name: "sys_http_open", arity: 4, is_pure: false, allocates: false, param_types: &["Text", "Text", "Text", "Text"], ret_type: "Int" },
    BuiltinSig { name: "sys_http_sse_open", arity: 3, is_pure: false, allocates: false, param_types: &["Text", "Text", "Text"], ret_type: "Int" },
    BuiltinSig { name: "sys_http_sse_next_line", arity: 1, is_pure: false, allocates: true, param_types: &["Int"], ret_type: "Text" },
    BuiltinSig { name: "sys_http_sse_eof", arity: 1, is_pure: false, allocates: false, param_types: &["Int"], ret_type: "Bool" },
    BuiltinSig { name: "sys_http_sse_error", arity: 1, is_pure: false, allocates: true, param_types: &["Int"], ret_type: "Text" },
    BuiltinSig { name: "sys_http_sse_close", arity: 1, is_pure: false, allocates: false, param_types: &["Int"], ret_type: "Int" },
    // S1: Hardware bit intrinsics, wrapping/saturating arithmetic, Float32 text ops
    BuiltinSig { name: "clz", arity: 1, is_pure: true, allocates: false, param_types: &["AnyInt"], ret_type: "Int" },
    BuiltinSig { name: "ctz", arity: 1, is_pure: true, allocates: false, param_types: &["AnyInt"], ret_type: "Int" },
    BuiltinSig { name: "popcnt", arity: 1, is_pure: true, allocates: false, param_types: &["AnyInt"], ret_type: "Int" },
    BuiltinSig { name: "bswap16", arity: 1, is_pure: true, allocates: false, param_types: &["AnyInt"], ret_type: "UInt16" },
    BuiltinSig { name: "bswap32", arity: 1, is_pure: true, allocates: false, param_types: &["AnyInt"], ret_type: "UInt32" },
    BuiltinSig { name: "bswap64", arity: 1, is_pure: true, allocates: false, param_types: &["AnyInt"], ret_type: "UInt64" },
    BuiltinSig { name: "rotl64", arity: 2, is_pure: true, allocates: false, param_types: &["AnyInt", "AnyInt"], ret_type: "UInt64" },
    BuiltinSig { name: "rotr64", arity: 2, is_pure: true, allocates: false, param_types: &["AnyInt", "AnyInt"], ret_type: "UInt64" },
    BuiltinSig { name: "wrapping_add", arity: 2, is_pure: true, allocates: false, param_types: &["AnyInt", "AnyInt"], ret_type: "Int" },
    BuiltinSig { name: "wrapping_sub", arity: 2, is_pure: true, allocates: false, param_types: &["AnyInt", "AnyInt"], ret_type: "Int" },
    BuiltinSig { name: "wrapping_mul", arity: 2, is_pure: true, allocates: false, param_types: &["AnyInt", "AnyInt"], ret_type: "Int" },
    BuiltinSig { name: "saturating_add", arity: 2, is_pure: true, allocates: false, param_types: &["AnyInt", "AnyInt"], ret_type: "Int" },
    BuiltinSig { name: "saturating_sub", arity: 2, is_pure: true, allocates: false, param_types: &["AnyInt", "AnyInt"], ret_type: "Int" },
    BuiltinSig { name: "f32_to_text", arity: 1, is_pure: true, allocates: true, param_types: &["Float32"], ret_type: "Text" },
    BuiltinSig { name: "parse_f32", arity: 1, is_pure: true, allocates: false, param_types: &["Text"], ret_type: "Float32" },
    // S1: Compact 1-byte `Bytes` + zero-copy `BytesSlice` + endian I/O
    BuiltinSig { name: "bytes_new", arity: 1, is_pure: true, allocates: true, param_types: &["AnyInt"], ret_type: "Bytes" },
    BuiltinSig { name: "bytes_filled", arity: 2, is_pure: true, allocates: true, param_types: &["AnyInt", "AnyInt"], ret_type: "Bytes" },
    BuiltinSig { name: "bytes_len", arity: 1, is_pure: true, allocates: false, param_types: &["Bytes"], ret_type: "Int" },
    BuiltinSig { name: "bytes_get", arity: 2, is_pure: true, allocates: false, param_types: &["Bytes", "AnyInt"], ret_type: "UInt8" },
    BuiltinSig { name: "bytes_set", arity: 3, is_pure: true, allocates: true, param_types: &["Bytes", "AnyInt", "AnyInt"], ret_type: "Bytes" },
    BuiltinSig { name: "bytes_push", arity: 2, is_pure: true, allocates: true, param_types: &["Bytes", "AnyInt"], ret_type: "Bytes" },
    BuiltinSig { name: "bytes_read_u16_le", arity: 2, is_pure: true, allocates: false, param_types: &["Bytes", "AnyInt"], ret_type: "UInt16" },
    BuiltinSig { name: "bytes_read_u16_be", arity: 2, is_pure: true, allocates: false, param_types: &["Bytes", "AnyInt"], ret_type: "UInt16" },
    BuiltinSig { name: "bytes_read_u32_le", arity: 2, is_pure: true, allocates: false, param_types: &["Bytes", "AnyInt"], ret_type: "UInt32" },
    BuiltinSig { name: "bytes_read_u32_be", arity: 2, is_pure: true, allocates: false, param_types: &["Bytes", "AnyInt"], ret_type: "UInt32" },
    BuiltinSig { name: "bytes_read_u64_le", arity: 2, is_pure: true, allocates: false, param_types: &["Bytes", "AnyInt"], ret_type: "UInt64" },
    BuiltinSig { name: "bytes_read_u64_be", arity: 2, is_pure: true, allocates: false, param_types: &["Bytes", "AnyInt"], ret_type: "UInt64" },
    BuiltinSig { name: "bytes_write_u16_le", arity: 3, is_pure: true, allocates: true, param_types: &["Bytes", "AnyInt", "AnyInt"], ret_type: "Bytes" },
    BuiltinSig { name: "bytes_write_u16_be", arity: 3, is_pure: true, allocates: true, param_types: &["Bytes", "AnyInt", "AnyInt"], ret_type: "Bytes" },
    BuiltinSig { name: "bytes_write_u32_le", arity: 3, is_pure: true, allocates: true, param_types: &["Bytes", "AnyInt", "AnyInt"], ret_type: "Bytes" },
    BuiltinSig { name: "bytes_write_u32_be", arity: 3, is_pure: true, allocates: true, param_types: &["Bytes", "AnyInt", "AnyInt"], ret_type: "Bytes" },
    BuiltinSig { name: "bytes_write_u64_le", arity: 3, is_pure: true, allocates: true, param_types: &["Bytes", "AnyInt", "AnyInt"], ret_type: "Bytes" },
    BuiltinSig { name: "bytes_write_u64_be", arity: 3, is_pure: true, allocates: true, param_types: &["Bytes", "AnyInt", "AnyInt"], ret_type: "Bytes" },
    BuiltinSig { name: "bytes_slice", arity: 3, is_pure: true, allocates: true, param_types: &["Any", "AnyInt", "AnyInt"], ret_type: "BytesSlice" },
    BuiltinSig { name: "slice_len", arity: 1, is_pure: true, allocates: false, param_types: &["BytesSlice"], ret_type: "Int" },
    BuiltinSig { name: "slice_get", arity: 2, is_pure: true, allocates: false, param_types: &["BytesSlice", "AnyInt"], ret_type: "UInt8" },
    BuiltinSig { name: "bytes_to_text", arity: 1, is_pure: true, allocates: true, param_types: &["Bytes"], ret_type: "Text" },
    BuiltinSig { name: "text_to_bytes", arity: 1, is_pure: true, allocates: true, param_types: &["Text"], ret_type: "Bytes" },
    BuiltinSig { name: "bytes_ptr", arity: 1, is_pure: true, allocates: false, param_types: &["Bytes"], ret_type: "Ptr[UInt8]" },
    BuiltinSig { name: "list_data_ptr", arity: 1, is_pure: true, allocates: false, param_types: &["Any"], ret_type: "Ptr[UInt8]" },
    BuiltinSig { name: "gpu_global_id_x", arity: 0, is_pure: true, allocates: false, param_types: &[], ret_type: "Int" },
    BuiltinSig { name: "gpu_global_id_y", arity: 0, is_pure: true, allocates: false, param_types: &[], ret_type: "Int" },
    BuiltinSig { name: "gpu_global_id_z", arity: 0, is_pure: true, allocates: false, param_types: &[], ret_type: "Int" },
    BuiltinSig { name: "gpu_local_id_x", arity: 0, is_pure: true, allocates: false, param_types: &[], ret_type: "Int" },
    BuiltinSig { name: "gpu_local_id_y", arity: 0, is_pure: true, allocates: false, param_types: &[], ret_type: "Int" },
    BuiltinSig { name: "gpu_local_id_z", arity: 0, is_pure: true, allocates: false, param_types: &[], ret_type: "Int" },
    BuiltinSig { name: "gpu_group_id_x", arity: 0, is_pure: true, allocates: false, param_types: &[], ret_type: "Int" },
    BuiltinSig { name: "gpu_group_id_y", arity: 0, is_pure: true, allocates: false, param_types: &[], ret_type: "Int" },
    BuiltinSig { name: "gpu_group_id_z", arity: 0, is_pure: true, allocates: false, param_types: &[], ret_type: "Int" },
    BuiltinSig { name: "gpu_lane_id", arity: 0, is_pure: true, allocates: false, param_types: &[], ret_type: "Int" },
    BuiltinSig { name: "gpu_simdgroup_id", arity: 0, is_pure: true, allocates: false, param_types: &[], ret_type: "Int" },
    BuiltinSig { name: "gpu_simd_sum", arity: 1, is_pure: true, allocates: false, param_types: &["Float32"], ret_type: "Float32" },
    BuiltinSig { name: "gpu_simd_max", arity: 1, is_pure: true, allocates: false, param_types: &["Float32"], ret_type: "Float32" },
    BuiltinSig { name: "gpu_u16_bits_to_f32", arity: 1, is_pure: true, allocates: false, param_types: &["AnyInt"], ret_type: "Float32" },
    BuiltinSig { name: "gpu_u16_bits_to_f16", arity: 1, is_pure: true, allocates: false, param_types: &["AnyInt"], ret_type: "Float16" },
    BuiltinSig { name: "gpu_u8_to_i8_f32", arity: 1, is_pure: true, allocates: false, param_types: &["AnyInt"], ret_type: "Float32" },
    BuiltinSig { name: "gpu_fma", arity: 3, is_pure: true, allocates: false, param_types: &["Float32", "Float32", "Float32"], ret_type: "Float32" },
    BuiltinSig { name: "gpu_mma_zero", arity: 1, is_pure: false, allocates: false, param_types: &["AnyInt"], ret_type: "Int" },
    BuiltinSig { name: "gpu_mma_load_a", arity: 5, is_pure: false, allocates: false, param_types: &["AnyInt", "Any", "AnyInt", "AnyInt", "AnyInt"], ret_type: "Int" },
    BuiltinSig { name: "gpu_mma_load_b", arity: 5, is_pure: false, allocates: false, param_types: &["AnyInt", "Any", "AnyInt", "AnyInt", "AnyInt"], ret_type: "Int" },
    BuiltinSig { name: "gpu_mma_load_c", arity: 4, is_pure: false, allocates: false, param_types: &["AnyInt", "Any", "AnyInt", "AnyInt"], ret_type: "Int" },
    BuiltinSig { name: "gpu_mma_mad", arity: 3, is_pure: false, allocates: false, param_types: &["AnyInt", "AnyInt", "AnyInt"], ret_type: "Int" },
    BuiltinSig { name: "gpu_mma_store_sh", arity: 4, is_pure: false, allocates: false, param_types: &["AnyInt", "Any", "AnyInt", "AnyInt"], ret_type: "Int" },
    BuiltinSig { name: "gpu_barrier", arity: 0, is_pure: false, allocates: false, param_types: &[], ret_type: "Int" },
    BuiltinSig { name: "gpu_simd_barrier", arity: 0, is_pure: false, allocates: false, param_types: &[], ret_type: "Int" },
    BuiltinSig { name: "gpu_shared_f32", arity: 1, is_pure: true, allocates: false, param_types: &["AnyInt"], ret_type: "List[Float32]" },
    BuiltinSig { name: "gpu_shared_f16", arity: 1, is_pure: true, allocates: false, param_types: &["AnyInt"], ret_type: "List[Float16]" },
    BuiltinSig { name: "gpu_exp", arity: 1, is_pure: true, allocates: false, param_types: &["Float32"], ret_type: "Float32" },
    BuiltinSig { name: "gpu_sqrt", arity: 1, is_pure: true, allocates: false, param_types: &["Float32"], ret_type: "Float32" },
    BuiltinSig { name: "gpu_rsqrt", arity: 1, is_pure: true, allocates: false, param_types: &["Float32"], ret_type: "Float32" },
    BuiltinSig { name: "gpu_cos", arity: 1, is_pure: true, allocates: false, param_types: &["Float32"], ret_type: "Float32" },
    BuiltinSig { name: "gpu_sin", arity: 1, is_pure: true, allocates: false, param_types: &["Float32"], ret_type: "Float32" },
    BuiltinSig { name: "gpu_pow", arity: 2, is_pure: true, allocates: false, param_types: &["Float32", "Float32"], ret_type: "Float32" },
    BuiltinSig { name: "gpu_tanh", arity: 1, is_pure: true, allocates: false, param_types: &["Float32"], ret_type: "Float32" },
    BuiltinSig { name: "gpu_embedded_msl", arity: 0, is_pure: true, allocates: false, param_types: &[], ret_type: "Text" },
    BuiltinSig { name: "gpu_embedded_wgsl", arity: 0, is_pure: true, allocates: false, param_types: &[], ret_type: "Text" },
    BuiltinSig { name: "gpu_embedded_cuda", arity: 0, is_pure: true, allocates: false, param_types: &[], ret_type: "Text" },
    BuiltinSig { name: "gpu_embedded_stablehlo", arity: 0, is_pure: true, allocates: false, param_types: &[], ret_type: "Text" },
    BuiltinSig { name: "gpu_embedded_plan", arity: 0, is_pure: true, allocates: false, param_types: &[], ret_type: "Text" },
    BuiltinSig { name: "gpu_embedded_msl_opt", arity: 1, is_pure: true, allocates: false, param_types: &["Text"], ret_type: "Text" },
    BuiltinSig { name: "gpu_embedded_plan_opt", arity: 1, is_pure: true, allocates: false, param_types: &["Text"], ret_type: "Text" },
    BuiltinSig { name: "gpu_embedded_cuda_opt", arity: 1, is_pure: true, allocates: false, param_types: &["Text"], ret_type: "Text" },
    BuiltinSig { name: "gpu_embedded_stablehlo_opt", arity: 1, is_pure: true, allocates: false, param_types: &["Text"], ret_type: "Text" },
    BuiltinSig { name: "tg_host_unsupported", arity: 1, is_pure: true, allocates: false, param_types: &["Text"], ret_type: "Int" },
    BuiltinSig { name: "text_cstr_ptr", arity: 1, is_pure: true, allocates: false, param_types: &["Text"], ret_type: "Ptr[UInt8]" },
    BuiltinSig { name: "cstr_to_text", arity: 1, is_pure: false, allocates: true, param_types: &["Any"], ret_type: "Text" },
    // S2: Layout intrinsics, raw pointers & unsafe memory ops
    BuiltinSig { name: "size_of", arity: 0, is_pure: true, allocates: false, param_types: &[], ret_type: "USize" },
    BuiltinSig { name: "align_of", arity: 0, is_pure: true, allocates: false, param_types: &[], ret_type: "USize" },
    BuiltinSig { name: "offset_of", arity: 2, is_pure: true, allocates: false, param_types: &["Any", "Text"], ret_type: "USize" },
    BuiltinSig { name: "null_ptr", arity: 0, is_pure: true, allocates: false, param_types: &[], ret_type: "MutPtr[Any]" },
    BuiltinSig { name: "ptr_is_null", arity: 1, is_pure: true, allocates: false, param_types: &["Any"], ret_type: "Bool" },
    BuiltinSig { name: "ptr_of", arity: 1, is_pure: true, allocates: false, param_types: &["Any"], ret_type: "Ptr[Any]" },
    BuiltinSig { name: "mut_ptr_of", arity: 1, is_pure: true, allocates: false, param_types: &["Any"], ret_type: "MutPtr[Any]" },
    BuiltinSig { name: "ptr_add", arity: 2, is_pure: false, allocates: false, param_types: &["Any", "AnyInt"], ret_type: "Any" },
    BuiltinSig { name: "ptr_read", arity: 1, is_pure: false, allocates: false, param_types: &["Any"], ret_type: "Any" },
    BuiltinSig { name: "ptr_write", arity: 2, is_pure: false, allocates: false, param_types: &["Any", "Any"], ret_type: "Int" },
    BuiltinSig { name: "c_fn_ptr", arity: 1, is_pure: true, allocates: false, param_types: &["Any"], ret_type: "Ptr[CVoid]" },
    BuiltinSig { name: "volatile_read", arity: 1, is_pure: false, allocates: false, param_types: &["Any"], ret_type: "Any" },
    BuiltinSig { name: "volatile_write", arity: 2, is_pure: false, allocates: false, param_types: &["Any", "Any"], ret_type: "Int" },
    BuiltinSig { name: "raw_alloc", arity: 1, is_pure: false, allocates: true, param_types: &["AnyInt"], ret_type: "MutPtr[UInt8]" },
    BuiltinSig { name: "raw_free", arity: 2, is_pure: false, allocates: false, param_types: &["Any", "AnyInt"], ret_type: "Int" },
    BuiltinSig { name: "raw_memcpy", arity: 3, is_pure: false, allocates: false, param_types: &["Any", "Any", "AnyInt"], ret_type: "MutPtr[UInt8]" },
    BuiltinSig { name: "raw_memset", arity: 3, is_pure: false, allocates: false, param_types: &["Any", "AnyInt", "AnyInt"], ret_type: "MutPtr[UInt8]" },
    BuiltinSig { name: "raw_memcmp", arity: 3, is_pure: false, allocates: false, param_types: &["Any", "Any", "AnyInt"], ret_type: "Int" },
    // S3: OS Threads, Atomics, Mutex, Channel
    BuiltinSig { name: "thread_spawn", arity: 1, is_pure: false, allocates: true, param_types: &["Any"], ret_type: "Int" },
    BuiltinSig { name: "thread_join", arity: 1, is_pure: false, allocates: false, param_types: &["AnyInt"], ret_type: "Int" },
    BuiltinSig { name: "thread_sleep_ms", arity: 1, is_pure: false, allocates: false, param_types: &["AnyInt"], ret_type: "Int" },
    BuiltinSig { name: "thread_hw_concurrency", arity: 0, is_pure: false, allocates: false, param_types: &[], ret_type: "Int" },
    // M:N Preemptive Stackless Coroutine Work-Stealing Scheduler (zero cgo overhead!)
    BuiltinSig { name: "task_spawn", arity: 1, is_pure: false, allocates: true, param_types: &["Any"], ret_type: "Int" },
    BuiltinSig { name: "task_join", arity: 1, is_pure: false, allocates: false, param_types: &["AnyInt"], ret_type: "Int" },
    BuiltinSig { name: "task_yield", arity: 0, is_pure: false, allocates: false, param_types: &[], ret_type: "Int" },
    BuiltinSig { name: "sched_workers", arity: 0, is_pure: false, allocates: false, param_types: &[], ret_type: "Int" },
    BuiltinSig { name: "sched_preemptions", arity: 0, is_pure: false, allocates: false, param_types: &[], ret_type: "Int" },
    BuiltinSig { name: "sched_steals", arity: 0, is_pure: false, allocates: false, param_types: &[], ret_type: "Int" },
    BuiltinSig { name: "sched_tasks_completed", arity: 0, is_pure: false, allocates: false, param_types: &[], ret_type: "Int" },
    BuiltinSig { name: "atomic_new", arity: 1, is_pure: false, allocates: true, param_types: &["AnyInt"], ret_type: "AtomicInt" },
    BuiltinSig { name: "atomic_load", arity: 2, is_pure: false, allocates: false, param_types: &["AtomicInt", "AnyInt"], ret_type: "Int" },
    BuiltinSig { name: "atomic_store", arity: 3, is_pure: false, allocates: false, param_types: &["AtomicInt", "AnyInt", "AnyInt"], ret_type: "Int" },
    BuiltinSig { name: "atomic_fetch_add", arity: 3, is_pure: false, allocates: false, param_types: &["AtomicInt", "AnyInt", "AnyInt"], ret_type: "Int" },
    BuiltinSig { name: "atomic_fetch_sub", arity: 3, is_pure: false, allocates: false, param_types: &["AtomicInt", "AnyInt", "AnyInt"], ret_type: "Int" },
    BuiltinSig { name: "atomic_cas", arity: 4, is_pure: false, allocates: false, param_types: &["AtomicInt", "AnyInt", "AnyInt", "AnyInt"], ret_type: "Bool" },
    BuiltinSig { name: "atomic_swap", arity: 3, is_pure: false, allocates: false, param_types: &["AtomicInt", "AnyInt", "AnyInt"], ret_type: "Int" },
    BuiltinSig { name: "mutex_new", arity: 1, is_pure: false, allocates: true, param_types: &["Any"], ret_type: "Mutex[Any]" },
    BuiltinSig { name: "mutex_lock", arity: 1, is_pure: false, allocates: false, param_types: &["Any"], ret_type: "Int" },
    BuiltinSig { name: "mutex_unlock", arity: 1, is_pure: false, allocates: false, param_types: &["Any"], ret_type: "Int" },
    BuiltinSig { name: "mutex_get", arity: 1, is_pure: false, allocates: false, param_types: &["Any"], ret_type: "Any" },
    BuiltinSig { name: "mutex_set", arity: 2, is_pure: false, allocates: false, param_types: &["Any", "Any"], ret_type: "Int" },
    BuiltinSig { name: "chan_new", arity: 0, is_pure: false, allocates: true, param_types: &[], ret_type: "Channel[Any]" },
    BuiltinSig { name: "chan_bounded", arity: 1, is_pure: false, allocates: true, param_types: &["AnyInt"], ret_type: "Channel[Any]" },
    BuiltinSig { name: "chan_send", arity: 2, is_pure: false, allocates: false, param_types: &["Any", "Any"], ret_type: "Bool" },
    BuiltinSig { name: "chan_try_send", arity: 2, is_pure: false, allocates: false, param_types: &["Any", "Any"], ret_type: "Bool" },
    BuiltinSig { name: "chan_recv", arity: 1, is_pure: false, allocates: true, param_types: &["Any"], ret_type: "Option[Any]" },
    BuiltinSig { name: "chan_try_recv", arity: 1, is_pure: false, allocates: true, param_types: &["Any"], ret_type: "Option[Any]" },
    BuiltinSig { name: "chan_close", arity: 1, is_pure: false, allocates: false, param_types: &["Any"], ret_type: "Int" },
    // Weak non-owning RC references (cycle-breaking)
    BuiltinSig { name: "weak_new", arity: 1, is_pure: false, allocates: true, param_types: &["Any"], ret_type: "Weak[Any]" },
    BuiltinSig { name: "weak_upgrade", arity: 1, is_pure: false, allocates: true, param_types: &["Any"], ret_type: "Option[Any]" },
    BuiltinSig { name: "weak_is_alive", arity: 1, is_pure: false, allocates: false, param_types: &["Any"], ret_type: "Bool" },
    // S3: Non-blocking TCP networking
    BuiltinSig { name: "net_tcp_listen", arity: 1, is_pure: false, allocates: false, param_types: &["Text"], ret_type: "Int" },
    BuiltinSig { name: "net_tcp_local_port", arity: 1, is_pure: false, allocates: false, param_types: &["AnyInt"], ret_type: "Int" },
    BuiltinSig { name: "net_tcp_accept", arity: 1, is_pure: false, allocates: false, param_types: &["AnyInt"], ret_type: "Int" },
    BuiltinSig { name: "net_tcp_connect", arity: 1, is_pure: false, allocates: false, param_types: &["Text"], ret_type: "Int" },
    BuiltinSig { name: "net_set_nonblocking", arity: 2, is_pure: false, allocates: false, param_types: &["AnyInt", "Bool"], ret_type: "Bool" },
    BuiltinSig { name: "net_set_nodelay", arity: 2, is_pure: false, allocates: false, param_types: &["AnyInt", "Bool"], ret_type: "Bool" },
    BuiltinSig { name: "net_last_would_block", arity: 0, is_pure: false, allocates: false, param_types: &[], ret_type: "Bool" },
    BuiltinSig { name: "net_read", arity: 2, is_pure: false, allocates: true, param_types: &["AnyInt", "AnyInt"], ret_type: "Bytes" },
    BuiltinSig { name: "net_read_text", arity: 2, is_pure: false, allocates: true, param_types: &["AnyInt", "AnyInt"], ret_type: "Text" },
    BuiltinSig { name: "net_write", arity: 2, is_pure: false, allocates: false, param_types: &["AnyInt", "Any"], ret_type: "Int" },
    BuiltinSig { name: "net_write_text", arity: 2, is_pure: false, allocates: false, param_types: &["AnyInt", "Text"], ret_type: "Int" },
    BuiltinSig { name: "net_close", arity: 1, is_pure: false, allocates: false, param_types: &["AnyInt"], ret_type: "Int" },
    BuiltinSig { name: "net_udp_bind", arity: 1, is_pure: false, allocates: false, param_types: &["Text"], ret_type: "Int" },
    BuiltinSig { name: "net_udp_local_port", arity: 1, is_pure: false, allocates: false, param_types: &["AnyInt"], ret_type: "Int" },
    BuiltinSig { name: "net_udp_send_to", arity: 3, is_pure: false, allocates: false, param_types: &["AnyInt", "Any", "Text"], ret_type: "Int" },
    BuiltinSig { name: "net_udp_recv_from", arity: 2, is_pure: false, allocates: true, param_types: &["AnyInt", "AnyInt"], ret_type: "Bytes" },
    BuiltinSig { name: "net_udp_last_peer", arity: 0, is_pure: false, allocates: true, param_types: &[], ret_type: "Text" },
    BuiltinSig { name: "net_dns_lookup", arity: 1, is_pure: false, allocates: true, param_types: &["Text"], ret_type: "List[Text]" },
    BuiltinSig { name: "net_unix_listen", arity: 1, is_pure: false, allocates: false, param_types: &["Text"], ret_type: "Int" },
    BuiltinSig { name: "net_unix_accept", arity: 1, is_pure: false, allocates: false, param_types: &["AnyInt"], ret_type: "Int" },
    BuiltinSig { name: "net_unix_connect", arity: 1, is_pure: false, allocates: false, param_types: &["Text"], ret_type: "Int" },
    // OS Event Reactor (kqueue/epoll) & Monotonic Clock
    BuiltinSig { name: "reactor_new", arity: 0, is_pure: false, allocates: false, param_types: &[], ret_type: "Int" },
    BuiltinSig { name: "reactor_add", arity: 4, is_pure: false, allocates: false, param_types: &["AnyInt", "AnyInt", "AnyInt", "AnyInt"], ret_type: "Bool" },
    BuiltinSig { name: "reactor_del", arity: 2, is_pure: false, allocates: false, param_types: &["AnyInt", "AnyInt"], ret_type: "Bool" },
    BuiltinSig { name: "reactor_wait", arity: 3, is_pure: false, allocates: true, param_types: &["AnyInt", "AnyInt", "AnyInt"], ret_type: "List[Int]" },
    BuiltinSig { name: "reactor_close", arity: 1, is_pure: false, allocates: false, param_types: &["AnyInt"], ret_type: "Int" },
    BuiltinSig { name: "time_now_ms", arity: 0, is_pure: false, allocates: false, param_types: &[], ret_type: "Int" },
    BuiltinSig { name: "time_now_ns", arity: 0, is_pure: false, allocates: false, param_types: &[], ret_type: "Int" },
    BuiltinSig { name: "time_unix_secs", arity: 0, is_pure: false, allocates: false, param_types: &[], ret_type: "Int" },
    BuiltinSig { name: "time_local_offset_secs", arity: 0, is_pure: false, allocates: false, param_types: &[], ret_type: "Int" },
    // S3: SIMD vector primitives
    BuiltinSig { name: "simd_f32x4_new", arity: 4, is_pure: true, allocates: false, param_types: &["Float32", "Float32", "Float32", "Float32"], ret_type: "Float32x4" },
    BuiltinSig { name: "simd_f32x4_splat", arity: 1, is_pure: true, allocates: false, param_types: &["Float32"], ret_type: "Float32x4" },
    BuiltinSig { name: "simd_f32x4_lane", arity: 2, is_pure: true, allocates: false, param_types: &["Float32x4", "AnyInt"], ret_type: "Float32" },
    BuiltinSig { name: "simd_f32x4_binop", arity: 3, is_pure: true, allocates: false, param_types: &["Float32x4", "Float32x4", "AnyInt"], ret_type: "Float32x4" },
    BuiltinSig { name: "simd_f32x4_fma", arity: 3, is_pure: true, allocates: false, param_types: &["Float32x4", "Float32x4", "Float32x4"], ret_type: "Float32x4" },
    BuiltinSig { name: "simd_f32x4_reduce_sum", arity: 1, is_pure: true, allocates: false, param_types: &["Float32x4"], ret_type: "Float32" },
    BuiltinSig { name: "simd_f32x4_dot", arity: 2, is_pure: true, allocates: false, param_types: &["Float32x4", "Float32x4"], ret_type: "Float32" },
    BuiltinSig { name: "simd_f64x4_new", arity: 4, is_pure: true, allocates: false, param_types: &["Float", "Float", "Float", "Float"], ret_type: "Float64x4" },
    BuiltinSig { name: "simd_f64x4_splat", arity: 1, is_pure: true, allocates: false, param_types: &["Float"], ret_type: "Float64x4" },
    BuiltinSig { name: "simd_f64x4_lane", arity: 2, is_pure: true, allocates: false, param_types: &["Float64x4", "AnyInt"], ret_type: "Float" },
    BuiltinSig { name: "simd_f64x4_binop", arity: 3, is_pure: true, allocates: false, param_types: &["Float64x4", "Float64x4", "AnyInt"], ret_type: "Float64x4" },
    BuiltinSig { name: "simd_f64x4_fma", arity: 3, is_pure: true, allocates: false, param_types: &["Float64x4", "Float64x4", "Float64x4"], ret_type: "Float64x4" },
    BuiltinSig { name: "simd_f64x4_reduce_sum", arity: 1, is_pure: true, allocates: false, param_types: &["Float64x4"], ret_type: "Float" },
    BuiltinSig { name: "simd_f64x4_dot", arity: 2, is_pure: true, allocates: false, param_types: &["Float64x4", "Float64x4"], ret_type: "Float" },
    BuiltinSig { name: "simd_i32x4_new", arity: 4, is_pure: true, allocates: false, param_types: &["Int32", "Int32", "Int32", "Int32"], ret_type: "Int32x4" },
    BuiltinSig { name: "simd_i32x4_splat", arity: 1, is_pure: true, allocates: false, param_types: &["Int32"], ret_type: "Int32x4" },
    BuiltinSig { name: "simd_i32x4_lane", arity: 2, is_pure: true, allocates: false, param_types: &["Int32x4", "AnyInt"], ret_type: "Int32" },
    BuiltinSig { name: "simd_i32x4_binop", arity: 3, is_pure: true, allocates: false, param_types: &["Int32x4", "Int32x4", "AnyInt"], ret_type: "Int32x4" },
    BuiltinSig { name: "simd_i32x4_reduce_sum", arity: 1, is_pure: true, allocates: false, param_types: &["Int32x4"], ret_type: "Int32" },
    BuiltinSig { name: "simd_i64x4_new", arity: 4, is_pure: true, allocates: false, param_types: &["Int", "Int", "Int", "Int"], ret_type: "Int64x4" },
    BuiltinSig { name: "simd_i64x4_splat", arity: 1, is_pure: true, allocates: false, param_types: &["Int"], ret_type: "Int64x4" },
    BuiltinSig { name: "simd_i64x4_lane", arity: 2, is_pure: true, allocates: false, param_types: &["Int64x4", "AnyInt"], ret_type: "Int" },
    BuiltinSig { name: "simd_i64x4_binop", arity: 3, is_pure: true, allocates: false, param_types: &["Int64x4", "Int64x4", "AnyInt"], ret_type: "Int64x4" },
    BuiltinSig { name: "simd_i64x4_reduce_sum", arity: 1, is_pure: true, allocates: false, param_types: &["Int64x4"], ret_type: "Int" },
    BuiltinSig { name: "simd_u8x16_splat", arity: 1, is_pure: true, allocates: false, param_types: &["UInt8"], ret_type: "UInt8x16" },
    BuiltinSig { name: "simd_u8x16_lane", arity: 2, is_pure: true, allocates: false, param_types: &["UInt8x16", "AnyInt"], ret_type: "UInt8" },
    BuiltinSig { name: "simd_u8x16_set_lane", arity: 3, is_pure: true, allocates: false, param_types: &["UInt8x16", "AnyInt", "UInt8"], ret_type: "UInt8x16" },
    BuiltinSig { name: "simd_u8x16_binop", arity: 3, is_pure: true, allocates: false, param_types: &["UInt8x16", "UInt8x16", "AnyInt"], ret_type: "UInt8x16" },
    BuiltinSig { name: "simd_u8x16_reduce_sum", arity: 1, is_pure: true, allocates: false, param_types: &["UInt8x16"], ret_type: "Int" },
    // Zero-alloc direct-memory 16-byte SIMD bitmask probes (Text & Bytes)
    BuiltinSig { name: "simd_bytes_cmpeq_mask16", arity: 3, is_pure: true, allocates: false, param_types: &["Any", "AnyInt", "AnyInt"], ret_type: "Int" },
    BuiltinSig { name: "simd_bytes_cmplt_mask16", arity: 3, is_pure: true, allocates: false, param_types: &["Any", "AnyInt", "AnyInt"], ret_type: "Int" },
    BuiltinSig { name: "simd_bytes_cmpgt_mask16", arity: 3, is_pure: true, allocates: false, param_types: &["Any", "AnyInt", "AnyInt"], ret_type: "Int" },
    // UInt8x16 loads, comparisons, bitmasks, and PSHUFB/TBL shuffle
    BuiltinSig { name: "simd_u8x16_load_bytes", arity: 2, is_pure: true, allocates: false, param_types: &["Any", "AnyInt"], ret_type: "UInt8x16" },
    BuiltinSig { name: "simd_u8x16_cmpeq_mask", arity: 2, is_pure: true, allocates: false, param_types: &["UInt8x16", "AnyInt"], ret_type: "Int" },
    BuiltinSig { name: "simd_u8x16_cmpeq_vec_mask", arity: 2, is_pure: true, allocates: false, param_types: &["UInt8x16", "UInt8x16"], ret_type: "Int" },
    BuiltinSig { name: "simd_u8x16_cmplt_mask", arity: 2, is_pure: true, allocates: false, param_types: &["UInt8x16", "AnyInt"], ret_type: "Int" },
    BuiltinSig { name: "simd_u8x16_shuffle", arity: 2, is_pure: true, allocates: false, param_types: &["UInt8x16", "UInt8x16"], ret_type: "UInt8x16" },
    // Float32x4 / Float64x4 direct memory loads & lane-mask select
    BuiltinSig { name: "simd_f32x4_load", arity: 2, is_pure: true, allocates: false, param_types: &["Any", "AnyInt"], ret_type: "Float32x4" },
    BuiltinSig { name: "simd_f64x4_load", arity: 2, is_pure: true, allocates: false, param_types: &["Any", "AnyInt"], ret_type: "Float64x4" },
    BuiltinSig { name: "simd_f32x4_select", arity: 3, is_pure: true, allocates: false, param_types: &["AnyInt", "Float32x4", "Float32x4"], ret_type: "Float32x4" },
    BuiltinSig { name: "simd_f64x4_select", arity: 3, is_pure: true, allocates: false, param_types: &["AnyInt", "Float64x4", "Float64x4"], ret_type: "Float64x4" },
    // 256-bit Float32x8 (<8 x float>, AVX2 / dual-NEON)
    BuiltinSig { name: "simd_f32x8_splat", arity: 1, is_pure: true, allocates: false, param_types: &["Float32"], ret_type: "Float32x8" },
    BuiltinSig { name: "simd_f32x8_from_halves", arity: 2, is_pure: true, allocates: false, param_types: &["Float32x4", "Float32x4"], ret_type: "Float32x8" },
    BuiltinSig { name: "simd_f32x8_load", arity: 2, is_pure: true, allocates: false, param_types: &["Any", "AnyInt"], ret_type: "Float32x8" },
    BuiltinSig { name: "simd_f32x8_lane", arity: 2, is_pure: true, allocates: false, param_types: &["Float32x8", "AnyInt"], ret_type: "Float32" },
    BuiltinSig { name: "simd_f32x8_binop", arity: 3, is_pure: true, allocates: false, param_types: &["Float32x8", "Float32x8", "AnyInt"], ret_type: "Float32x8" },
    BuiltinSig { name: "simd_f32x8_fma", arity: 3, is_pure: true, allocates: false, param_types: &["Float32x8", "Float32x8", "Float32x8"], ret_type: "Float32x8" },
    BuiltinSig { name: "simd_f32x8_reduce_sum", arity: 1, is_pure: true, allocates: false, param_types: &["Float32x8"], ret_type: "Float32" },
    BuiltinSig { name: "simd_f32x8_dot", arity: 2, is_pure: true, allocates: false, param_types: &["Float32x8", "Float32x8"], ret_type: "Float32" },
    BuiltinSig { name: "simd_f32x8_select", arity: 3, is_pure: true, allocates: false, param_types: &["AnyInt", "Float32x8", "Float32x8"], ret_type: "Float32x8" },
];

pub(crate) fn is_unsafe_builtin(name: &str) -> bool {
    matches!(
        name,
        "ptr_read"
            | "ptr_write"
            | "ptr_add"
            | "volatile_read"
            | "volatile_write"
            | "raw_alloc"
            | "raw_free"
            | "raw_memcpy"
            | "raw_memset"
            | "raw_memcmp"
            | "cstr_to_text"
    )
}

pub(crate) fn lookup_builtin(name: &str) -> Option<&'static BuiltinSig> {
    BUILTIN_SIGS.iter().find(|b| b.name == name)
}

