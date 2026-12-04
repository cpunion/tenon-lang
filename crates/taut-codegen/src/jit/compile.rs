use super::*;

impl JitProgram {
    pub fn compile(program: &Program) -> Result<Self, String> {
        let prepared = prepare_program_for_codegen(program)?;
        let program = &prepared.program;
        let check_host_errors = program_calls_builtin(program, "tg_host_unsupported")
            || program_calls_builtin(program, "panic");
        let dyn_interfaces = &prepared.dyn_interfaces;
        let vtable_ifaces: BTreeMap<String, String> = prepared
            .vtables
            .iter()
            .map(|v| (v.sym_name.clone(), v.interface.clone()))
            .collect();

        let mut flag_builder = settings::builder();
        flag_builder
            .set("use_colocated_libcalls", "false")
            .map_err(|e| e.to_string())?;
        flag_builder
            .set("is_pic", "false")
            .map_err(|e| e.to_string())?;
        let isa_builder = cranelift_native::builder().map_err(|e| e.to_string())?;
        let isa = isa_builder
            .finish(settings::Flags::new(flag_builder))
            .map_err(|e| e.to_string())?;

        let mut jit_builder = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());
        // On AArch64 (especially macOS ARM64 with ASLR/libmalloc zones), `SystemMemoryProvider`
        // allocates each JIT function via a separate `alloc::alloc`, which can place two colocated
        // `Linkage::Export` functions > 128 MiB apart and trip Cranelift's `Reloc::Arm64Call`
        // distance assertion. Reserve a single contiguous arena (< 128 MiB) so every intra-module
        // `BL` relocation is mathematically guaranteed in range!
        #[cfg(target_os = "windows")]
        let arena_bytes: usize = 16 * 1024 * 1024;
        #[cfg(not(target_os = "windows"))]
        let arena_bytes: usize = 64 * 1024 * 1024;
        if let Ok(arena) = cranelift_jit::ArenaMemoryProvider::new_with_size(arena_bytes) {
            jit_builder.memory_provider(Box::new(arena));
        }
        jit_builder.symbol("taut_rt_assert_fail", taut_rt_assert_fail as *const u8);
        jit_builder.symbol("taut_rt_panic", perceus::taut_rt_panic as *const u8);
        jit_builder.symbol("taut_rt_overflow_trap", perceus::taut_rt_overflow_trap as *const u8);
        jit_builder.symbol("taut_trace_push", perceus::taut_trace_push as *const u8);
        jit_builder.symbol("taut_trace_pop", perceus::taut_trace_pop as *const u8);
        jit_builder.symbol("taut_rt_has_host_error", perceus::taut_rt_has_host_error as *const u8);
        jit_builder.symbol("taut_rt_print_int", taut_rt_print_int as *const u8);
        jit_builder.symbol("taut_rt_print_float", taut_rt_print_float as *const u8);
        jit_builder.symbol("taut_rt_print_bool", taut_rt_print_bool as *const u8);
        jit_builder.symbol("taut_rt_print_text", taut_rt_print_text as *const u8);
        jit_builder.symbol("taut_rt_print_int_part", taut_rt_print_int_part as *const u8);
        jit_builder.symbol("taut_rt_print_float_part", taut_rt_print_float_part as *const u8);
        jit_builder.symbol("taut_rt_print_bool_part", taut_rt_print_bool_part as *const u8);
        jit_builder.symbol("taut_rt_print_text_part", taut_rt_print_text_part as *const u8);
        jit_builder.symbol("taut_rc_alloc", taut_rc_alloc as *const u8);
        jit_builder.symbol("taut_rc_alloc_overflow", taut_rc_alloc_overflow as *const u8);
        jit_builder.symbol("taut_rc_set_rc_mask", taut_rc_set_rc_mask as *const u8);
        jit_builder.symbol("taut_rc_inc", taut_rc_inc as *const u8);
        jit_builder.symbol("taut_rc_dec", taut_rc_dec as *const u8);
        jit_builder.symbol("taut_rc_ensure_unique", taut_rc_ensure_unique as *const u8);
        jit_builder.symbol("taut_rc_get_field", taut_rc_get_field as *const u8);
        jit_builder.symbol("taut_rc_set_field", taut_rc_set_field as *const u8);
        jit_builder.symbol("taut_rc_set_field_raw", taut_rc_set_field_raw as *const u8);
        jit_builder.symbol("taut_rc_get_tag", taut_rc_get_tag as *const u8);
        jit_builder.symbol("taut_rc_get_len", taut_rc_get_len as *const u8);
        jit_builder.symbol("taut_text_new", taut_text_new as *const u8);
        jit_builder.symbol("taut_text_eq", taut_text_eq as *const u8);
        jit_builder.symbol("taut_list_push", taut_list_push as *const u8);
        jit_builder.symbol("taut_list_filled", taut_list_filled as *const u8);
        jit_builder.symbol("taut_list_pop_shrink", taut_list_pop_shrink as *const u8);
        jit_builder.symbol("taut_async_frame_alloc", taut_async_frame_alloc as *const u8);
        jit_builder.symbol(
            "taut_async_frame_alloc_overflow",
            taut_async_frame_alloc_overflow as *const u8,
        );
        jit_builder.symbol("taut_async_yield_create", taut_async_yield_create as *const u8);
        jit_builder.symbol("taut_async_poll_frame", taut_async_poll_frame as *const u8);
        jit_builder.symbol("taut_async_block_on", taut_async_block_on as *const u8);
        jit_builder.symbol("taut_async_take_result", taut_async_take_result as *const u8);
        jit_builder.symbol("taut_async_wait_hint", taut_async_wait_hint as *const u8);

        jit_builder.symbol("taut_byte_at", syscalls::taut_byte_at as *const u8);
        jit_builder.symbol("taut_str_slice", syscalls::taut_str_slice as *const u8);
        jit_builder.symbol("taut_byte_to_text", syscalls::taut_byte_to_text as *const u8);
        jit_builder.symbol("taut_str_concat", syscalls::taut_str_concat as *const u8);
        jit_builder.symbol("taut_buf_new", syscalls::taut_buf_new as *const u8);
        jit_builder.symbol("taut_buf_push_str", syscalls::taut_buf_push_str as *const u8);
        jit_builder.symbol("taut_buf_push_byte", syscalls::taut_buf_push_byte as *const u8);
        jit_builder.symbol("taut_buf_finish", syscalls::taut_buf_finish as *const u8);
        jit_builder.symbol("taut_int_to_float", syscalls::taut_int_to_float as *const u8);
        jit_builder.symbol("taut_float_to_int", syscalls::taut_float_to_int as *const u8);
        jit_builder.symbol("taut_float_to_text", syscalls::taut_float_to_text as *const u8);
        jit_builder.symbol("taut_parse_float", syscalls::taut_parse_float as *const u8);
        jit_builder.symbol("taut_float_is_nan", syscalls::taut_float_is_nan as *const u8);
        jit_builder.symbol("taut_float_is_finite", syscalls::taut_float_is_finite as *const u8);
        jit_builder.symbol("taut_float_bits", syscalls::taut_float_bits as *const u8);
        jit_builder.symbol("taut_sys_write_stdout", syscalls::taut_sys_write_stdout as *const u8);
        jit_builder.symbol("taut_sys_write_stderr", syscalls::taut_sys_write_stderr as *const u8);
        jit_builder.symbol("taut_sys_read_line", syscalls::taut_sys_read_line as *const u8);
        jit_builder.symbol("taut_sys_is_eof", syscalls::taut_sys_is_eof as *const u8);
        jit_builder.symbol("taut_sys_env", syscalls::taut_sys_env as *const u8);
        jit_builder.symbol("taut_sys_set_env", syscalls::taut_sys_set_env as *const u8);
        jit_builder.symbol("taut_sys_cwd", syscalls::taut_sys_cwd as *const u8);
        jit_builder.symbol("taut_sys_read_file", syscalls::taut_sys_read_file as *const u8);
        jit_builder.symbol("taut_sys_file_ok", syscalls::taut_sys_file_ok as *const u8);
        jit_builder.symbol("taut_sys_write_file", syscalls::taut_sys_write_file as *const u8);
        jit_builder.symbol("taut_sys_exec", syscalls::taut_sys_exec as *const u8);
        jit_builder.symbol("taut_sys_exec_args", syscalls::taut_sys_exec_args as *const u8);
        jit_builder.symbol("taut_sys_exec_stderr", syscalls::taut_sys_exec_stderr as *const u8);
        jit_builder.symbol("taut_sys_exec_exit_code", syscalls::taut_sys_exec_exit_code as *const u8);
        jit_builder.symbol("taut_sys_fs_open", syscalls::taut_sys_fs_open as *const u8);
        jit_builder.symbol("taut_sys_fs_read_bytes", syscalls::taut_sys_fs_read_bytes as *const u8);
        jit_builder.symbol("taut_sys_fs_write_bytes", syscalls::taut_sys_fs_write_bytes as *const u8);
        jit_builder.symbol("taut_sys_fs_seek", syscalls::taut_sys_fs_seek as *const u8);
        jit_builder.symbol("taut_sys_fs_flush", syscalls::taut_sys_fs_flush as *const u8);
        jit_builder.symbol("taut_sys_fs_close", syscalls::taut_sys_fs_close as *const u8);
        jit_builder.symbol("taut_sys_fs_read_file_bytes", syscalls::taut_sys_fs_read_file_bytes as *const u8);
        jit_builder.symbol("taut_sys_fs_write_file_bytes", syscalls::taut_sys_fs_write_file_bytes as *const u8);
        jit_builder.symbol("taut_sys_fs_exists", syscalls::taut_sys_fs_exists as *const u8);
        jit_builder.symbol("taut_sys_fs_is_dir", syscalls::taut_sys_fs_is_dir as *const u8);
        jit_builder.symbol("taut_sys_fs_is_file", syscalls::taut_sys_fs_is_file as *const u8);
        jit_builder.symbol("taut_sys_fs_file_size", syscalls::taut_sys_fs_file_size as *const u8);
        jit_builder.symbol("taut_sys_fs_mtime_ms", syscalls::taut_sys_fs_mtime_ms as *const u8);
        jit_builder.symbol("taut_sys_fs_mkdir_all", syscalls::taut_sys_fs_mkdir_all as *const u8);
        jit_builder.symbol("taut_sys_fs_remove_file", syscalls::taut_sys_fs_remove_file as *const u8);
        jit_builder.symbol("taut_sys_fs_remove_dir_all", syscalls::taut_sys_fs_remove_dir_all as *const u8);
        jit_builder.symbol("taut_sys_fs_rename", syscalls::taut_sys_fs_rename as *const u8);
        jit_builder.symbol("taut_sys_fs_read_dir", syscalls::taut_sys_fs_read_dir as *const u8);
        jit_builder.symbol("taut_sys_http_open", syscalls::taut_sys_http_open as *const u8);
        jit_builder.symbol("taut_sys_http_sse_open", syscalls::taut_sys_http_sse_open as *const u8);
        jit_builder.symbol("taut_sys_http_sse_next_line", syscalls::taut_sys_http_sse_next_line as *const u8);
        jit_builder.symbol("taut_sys_http_sse_eof", syscalls::taut_sys_http_sse_eof as *const u8);
        jit_builder.symbol("taut_sys_http_sse_error", syscalls::taut_sys_http_sse_error as *const u8);
        jit_builder.symbol("taut_sys_http_sse_close", syscalls::taut_sys_http_sse_close as *const u8);

        // Systems programming runtime symbols (S1 + S2 + S3)
        jit_builder.symbol("taut_clz", systems::taut_clz as *const u8);
        jit_builder.symbol("taut_ctz", systems::taut_ctz as *const u8);
        jit_builder.symbol("taut_popcnt", systems::taut_popcnt as *const u8);
        jit_builder.symbol("taut_bswap16", systems::taut_bswap16 as *const u8);
        jit_builder.symbol("taut_bswap32", systems::taut_bswap32 as *const u8);
        jit_builder.symbol("taut_bswap64", systems::taut_bswap64 as *const u8);
        jit_builder.symbol("taut_rotl64", systems::taut_rotl64 as *const u8);
        jit_builder.symbol("taut_rotr64", systems::taut_rotr64 as *const u8);
        jit_builder.symbol("taut_f32_to_text", systems::taut_f32_to_text as *const u8);
        jit_builder.symbol("taut_parse_f32", systems::taut_parse_f32 as *const u8);
        jit_builder.symbol("taut_bytes_new", systems::taut_bytes_new as *const u8);
        jit_builder.symbol("taut_bytes_filled", systems::taut_bytes_filled as *const u8);
        jit_builder.symbol("taut_bytes_len", systems::taut_bytes_len as *const u8);
        jit_builder.symbol("taut_bytes_get", systems::taut_bytes_get as *const u8);
        jit_builder.symbol("taut_bytes_set", systems::taut_bytes_set as *const u8);
        jit_builder.symbol("taut_bytes_push", systems::taut_bytes_push as *const u8);
        jit_builder.symbol("taut_bytes_read_u16_le", systems::taut_bytes_read_u16_le as *const u8);
        jit_builder.symbol("taut_bytes_read_u16_be", systems::taut_bytes_read_u16_be as *const u8);
        jit_builder.symbol("taut_bytes_read_u32_le", systems::taut_bytes_read_u32_le as *const u8);
        jit_builder.symbol("taut_bytes_read_u32_be", systems::taut_bytes_read_u32_be as *const u8);
        jit_builder.symbol("taut_bytes_read_u64_le", systems::taut_bytes_read_u64_le as *const u8);
        jit_builder.symbol("taut_bytes_read_u64_be", systems::taut_bytes_read_u64_be as *const u8);
        jit_builder.symbol("taut_bytes_write_u16_le", systems::taut_bytes_write_u16_le as *const u8);
        jit_builder.symbol("taut_bytes_write_u16_be", systems::taut_bytes_write_u16_be as *const u8);
        jit_builder.symbol("taut_bytes_write_u32_le", systems::taut_bytes_write_u32_le as *const u8);
        jit_builder.symbol("taut_bytes_write_u32_be", systems::taut_bytes_write_u32_be as *const u8);
        jit_builder.symbol("taut_bytes_write_u64_le", systems::taut_bytes_write_u64_le as *const u8);
        jit_builder.symbol("taut_bytes_write_u64_be", systems::taut_bytes_write_u64_be as *const u8);
        jit_builder.symbol("taut_bytes_slice", systems::taut_bytes_slice as *const u8);
        jit_builder.symbol("taut_slice_len", systems::taut_slice_len as *const u8);
        jit_builder.symbol("taut_slice_get", systems::taut_slice_get as *const u8);
        jit_builder.symbol("taut_bytes_to_text", systems::taut_bytes_to_text as *const u8);
        jit_builder.symbol("taut_text_to_bytes", systems::taut_text_to_bytes as *const u8);
        jit_builder.symbol("taut_bytes_ptr", systems::taut_bytes_ptr as *const u8);
        jit_builder.symbol("taut_list_data_ptr", systems::taut_list_data_ptr as *const u8);
        jit_builder.symbol("taut_gpu_gid_x", systems::taut_gpu_gid_x as *const u8);
        jit_builder.symbol("taut_gpu_gid_y", systems::taut_gpu_gid_y as *const u8);
        jit_builder.symbol("taut_gpu_gid_z", systems::taut_gpu_gid_z as *const u8);
        jit_builder.symbol("taut_gpu_lid_x", systems::taut_gpu_lid_x as *const u8);
        jit_builder.symbol("taut_gpu_lid_y", systems::taut_gpu_lid_y as *const u8);
        jit_builder.symbol("taut_gpu_lid_z", systems::taut_gpu_lid_z as *const u8);
        jit_builder.symbol("taut_gpu_wgid_x", systems::taut_gpu_wgid_x as *const u8);
        jit_builder.symbol("taut_gpu_wgid_y", systems::taut_gpu_wgid_y as *const u8);
        jit_builder.symbol("taut_gpu_wgid_z", systems::taut_gpu_wgid_z as *const u8);
        jit_builder.symbol("taut_gpu_lane_id", systems::taut_gpu_lane_id as *const u8);
        jit_builder.symbol("taut_gpu_sg_id", systems::taut_gpu_sg_id as *const u8);
        jit_builder.symbol("taut_gpu_simd_sum", systems::taut_gpu_simd_sum as *const u8);
        jit_builder.symbol("taut_gpu_simd_max", systems::taut_gpu_simd_max as *const u8);
        jit_builder.symbol("taut_gpu_u16_bits_to_f32", systems::taut_gpu_u16_bits_to_f32 as *const u8);
        jit_builder.symbol("taut_gpu_u16_bits_to_f16", systems::taut_gpu_u16_bits_to_f16 as *const u8);
        jit_builder.symbol("taut_gpu_u8_to_i8_f32", systems::taut_gpu_u8_to_i8_f32 as *const u8);
        jit_builder.symbol("taut_gpu_fma", systems::taut_gpu_fma as *const u8);
        jit_builder.symbol("taut_gpu_mma_zero", systems::taut_gpu_mma_zero as *const u8);
        jit_builder.symbol("taut_gpu_mma_load_a", systems::taut_gpu_mma_load_a as *const u8);
        jit_builder.symbol("taut_gpu_mma_load_b", systems::taut_gpu_mma_load_b as *const u8);
        jit_builder.symbol("taut_gpu_mma_load_c", systems::taut_gpu_mma_load_c as *const u8);
        jit_builder.symbol("taut_gpu_mma_mad", systems::taut_gpu_mma_mad as *const u8);
        jit_builder.symbol("taut_gpu_mma_store_sh", systems::taut_gpu_mma_store_sh as *const u8);
        jit_builder.symbol("taut_gpu_barrier", systems::taut_gpu_barrier as *const u8);
        jit_builder.symbol("taut_gpu_simd_barrier", systems::taut_gpu_simd_barrier as *const u8);
        jit_builder.symbol("taut_gpu_shared_f32", systems::taut_gpu_shared_f32 as *const u8);
        jit_builder.symbol("taut_gpu_shared_f16", systems::taut_gpu_shared_f16 as *const u8);
        jit_builder.symbol("taut_tg_host_unsupported", perceus::taut_tg_host_unsupported as *const u8);
        jit_builder.symbol("taut_gpu_exp", systems::taut_gpu_exp as *const u8);
        jit_builder.symbol("taut_gpu_sqrt", systems::taut_gpu_sqrt as *const u8);
        jit_builder.symbol("taut_gpu_rsqrt", systems::taut_gpu_rsqrt as *const u8);
        jit_builder.symbol("taut_gpu_cos", systems::taut_gpu_cos as *const u8);
        jit_builder.symbol("taut_gpu_sin", systems::taut_gpu_sin as *const u8);
        jit_builder.symbol("taut_gpu_pow", systems::taut_gpu_pow as *const u8);
        jit_builder.symbol("taut_gpu_tanh", systems::taut_gpu_tanh as *const u8);
        jit_builder.symbol("taut_text_cstr_ptr", systems::taut_text_cstr_ptr as *const u8);
        jit_builder.symbol("taut_cstr_to_text", systems::taut_cstr_to_text as *const u8);
        jit_builder.symbol("taut_cstruct_alloc", systems::taut_cstruct_alloc as *const u8);
        jit_builder.symbol("taut_cstruct_data_ptr", systems::taut_cstruct_data_ptr as *const u8);
        jit_builder.symbol("taut_raw_alloc", systems::taut_raw_alloc as *const u8);
        jit_builder.symbol("taut_raw_free", systems::taut_raw_free as *const u8);
        jit_builder.symbol("taut_raw_memcpy", systems::taut_raw_memcpy as *const u8);
        jit_builder.symbol("taut_raw_memset", systems::taut_raw_memset as *const u8);
        jit_builder.symbol("taut_raw_memcmp", systems::taut_raw_memcmp as *const u8);
        jit_builder.symbol("taut_volatile_read", systems::taut_volatile_read as *const u8);
        jit_builder.symbol("taut_volatile_write", systems::taut_volatile_write as *const u8);
        jit_builder.symbol("taut_f64_to_f16", systems::taut_f64_to_f16 as *const u8);
        jit_builder.symbol("taut_f16_to_f64", systems::taut_f16_to_f64 as *const u8);
        jit_builder.symbol("taut_f64_to_bf16", systems::taut_f64_to_bf16 as *const u8);
        jit_builder.symbol("taut_bf16_to_f64", systems::taut_bf16_to_f64 as *const u8);
        jit_builder.symbol("taut_thread_spawn", systems::taut_thread_spawn as *const u8);
        jit_builder.symbol("taut_thread_join", systems::taut_thread_join as *const u8);
        jit_builder.symbol("taut_thread_sleep_ms", systems::taut_thread_sleep_ms as *const u8);
        jit_builder.symbol("taut_thread_hw_concurrency", systems::taut_thread_hw_concurrency as *const u8);
        jit_builder.symbol("taut_sched_spawn", systems::taut_sched_spawn as *const u8);
        jit_builder.symbol("taut_sched_join", systems::taut_sched_join as *const u8);
        jit_builder.symbol("taut_sched_yield", systems::taut_sched_yield as *const u8);
        jit_builder.symbol("taut_sched_workers", systems::taut_sched_workers as *const u8);
        jit_builder.symbol("taut_sched_preemptions", systems::taut_sched_preemptions as *const u8);
        jit_builder.symbol("taut_sched_steals", systems::taut_sched_steals as *const u8);
        jit_builder.symbol("taut_sched_tasks_completed", systems::taut_sched_tasks_completed as *const u8);
        jit_builder.symbol("taut_atomic_new", systems::taut_atomic_new as *const u8);
        jit_builder.symbol("taut_atomic_load", systems::taut_atomic_load as *const u8);
        jit_builder.symbol("taut_atomic_store", systems::taut_atomic_store as *const u8);
        jit_builder.symbol("taut_atomic_fetch_add", systems::taut_atomic_fetch_add as *const u8);
        jit_builder.symbol("taut_atomic_fetch_sub", systems::taut_atomic_fetch_sub as *const u8);
        jit_builder.symbol("taut_atomic_cas", systems::taut_atomic_cas as *const u8);
        jit_builder.symbol("taut_atomic_swap", systems::taut_atomic_swap as *const u8);
        jit_builder.symbol("taut_mutex_new", systems::taut_mutex_new as *const u8);
        jit_builder.symbol("taut_mutex_lock", systems::taut_mutex_lock as *const u8);
        jit_builder.symbol("taut_mutex_unlock", systems::taut_mutex_unlock as *const u8);
        jit_builder.symbol("taut_mutex_get", systems::taut_mutex_get as *const u8);
        jit_builder.symbol("taut_mutex_set", systems::taut_mutex_set as *const u8);
        jit_builder.symbol("taut_cell_new", perceus::taut_cell_new as *const u8);
        jit_builder.symbol("taut_cell_get", perceus::taut_cell_get as *const u8);
        jit_builder.symbol("taut_cell_set", perceus::taut_cell_set as *const u8);
        jit_builder.symbol("taut_rc_register_drop", perceus::taut_rc_register_drop as *const u8);
        jit_builder.symbol("taut_weak_new", perceus::taut_weak_new as *const u8);
        jit_builder.symbol("taut_weak_upgrade", perceus::taut_weak_upgrade as *const u8);
        jit_builder.symbol("taut_weak_is_alive", perceus::taut_weak_is_alive as *const u8);
        jit_builder.symbol("taut_chan_new", systems::taut_chan_new as *const u8);
        jit_builder.symbol("taut_chan_bounded", systems::taut_chan_bounded as *const u8);
        jit_builder.symbol("taut_chan_send", systems::taut_chan_send as *const u8);
        jit_builder.symbol("taut_chan_try_send", systems::taut_chan_try_send as *const u8);
        jit_builder.symbol("taut_chan_recv", systems::taut_chan_recv as *const u8);
        jit_builder.symbol("taut_chan_try_recv", systems::taut_chan_try_recv as *const u8);
        jit_builder.symbol("taut_chan_close", systems::taut_chan_close as *const u8);
        jit_builder.symbol("taut_net_tcp_listen", systems::taut_net_tcp_listen as *const u8);
        jit_builder.symbol("taut_net_tcp_local_port", systems::taut_net_tcp_local_port as *const u8);
        jit_builder.symbol("taut_net_tcp_accept", systems::taut_net_tcp_accept as *const u8);
        jit_builder.symbol("taut_net_tcp_connect", systems::taut_net_tcp_connect as *const u8);
        jit_builder.symbol("taut_net_set_nonblocking", systems::taut_net_set_nonblocking as *const u8);
        jit_builder.symbol("taut_net_set_nodelay", systems::taut_net_set_nodelay as *const u8);
        jit_builder.symbol("taut_net_last_would_block", systems::taut_net_last_would_block as *const u8);
        jit_builder.symbol("taut_net_read", systems::taut_net_read as *const u8);
        jit_builder.symbol("taut_net_read_text", systems::taut_net_read_text as *const u8);
        jit_builder.symbol("taut_net_write", systems::taut_net_write as *const u8);
        jit_builder.symbol("taut_net_write_text", systems::taut_net_write_text as *const u8);
        jit_builder.symbol("taut_net_close", systems::taut_net_close as *const u8);
        jit_builder.symbol("taut_net_udp_bind", systems::taut_net_udp_bind as *const u8);
        jit_builder.symbol("taut_net_udp_local_port", systems::taut_net_udp_local_port as *const u8);
        jit_builder.symbol("taut_net_udp_send_to", systems::taut_net_udp_send_to as *const u8);
        jit_builder.symbol("taut_net_udp_recv_from", systems::taut_net_udp_recv_from as *const u8);
        jit_builder.symbol("taut_net_udp_last_peer", systems::taut_net_udp_last_peer as *const u8);
        jit_builder.symbol("taut_net_dns_lookup", systems::taut_net_dns_lookup as *const u8);
        jit_builder.symbol("taut_net_unix_listen", systems::taut_net_unix_listen as *const u8);
        jit_builder.symbol("taut_net_unix_accept", systems::taut_net_unix_accept as *const u8);
        jit_builder.symbol("taut_net_unix_connect", systems::taut_net_unix_connect as *const u8);
        jit_builder.symbol("taut_reactor_new", systems::taut_reactor_new as *const u8);
        jit_builder.symbol("taut_reactor_add", systems::taut_reactor_add as *const u8);
        jit_builder.symbol("taut_reactor_del", systems::taut_reactor_del as *const u8);
        jit_builder.symbol("taut_reactor_wait", systems::taut_reactor_wait as *const u8);
        jit_builder.symbol("taut_reactor_close", systems::taut_reactor_close as *const u8);
        jit_builder.symbol("taut_time_now_ms", systems::taut_time_now_ms as *const u8);
        jit_builder.symbol("taut_time_now_ns", systems::taut_time_now_ns as *const u8);
        jit_builder.symbol("taut_time_unix_secs", systems::taut_time_unix_secs as *const u8);
        jit_builder.symbol("taut_time_local_offset_secs", systems::taut_time_local_offset_secs as *const u8);
        jit_builder.symbol("taut_simd_f32x4_new", systems::taut_simd_f32x4_new as *const u8);
        jit_builder.symbol("taut_simd_f32x4_splat", systems::taut_simd_f32x4_splat as *const u8);
        jit_builder.symbol("taut_simd_f32x4_lane", systems::taut_simd_f32x4_lane as *const u8);
        jit_builder.symbol("taut_simd_f32x4_binop", systems::taut_simd_f32x4_binop as *const u8);
        jit_builder.symbol("taut_simd_f32x4_fma", systems::taut_simd_f32x4_fma as *const u8);
        jit_builder.symbol("taut_simd_f32x4_reduce_sum", systems::taut_simd_f32x4_reduce_sum as *const u8);
        jit_builder.symbol("taut_simd_f32x4_dot", systems::taut_simd_f32x4_dot as *const u8);
        jit_builder.symbol("taut_simd_f64x4_new", systems::taut_simd_f64x4_new as *const u8);
        jit_builder.symbol("taut_simd_f64x4_splat", systems::taut_simd_f64x4_splat as *const u8);
        jit_builder.symbol("taut_simd_f64x4_lane", systems::taut_simd_f64x4_lane as *const u8);
        jit_builder.symbol("taut_simd_f64x4_binop", systems::taut_simd_f64x4_binop as *const u8);
        jit_builder.symbol("taut_simd_f64x4_fma", systems::taut_simd_f64x4_fma as *const u8);
        jit_builder.symbol("taut_simd_f64x4_reduce_sum", systems::taut_simd_f64x4_reduce_sum as *const u8);
        jit_builder.symbol("taut_simd_f64x4_dot", systems::taut_simd_f64x4_dot as *const u8);
        jit_builder.symbol("taut_simd_i32x4_new", systems::taut_simd_i32x4_new as *const u8);
        jit_builder.symbol("taut_simd_i32x4_splat", systems::taut_simd_i32x4_splat as *const u8);
        jit_builder.symbol("taut_simd_i32x4_lane", systems::taut_simd_i32x4_lane as *const u8);
        jit_builder.symbol("taut_simd_i32x4_binop", systems::taut_simd_i32x4_binop as *const u8);
        jit_builder.symbol("taut_simd_i32x4_reduce_sum", systems::taut_simd_i32x4_reduce_sum as *const u8);
        jit_builder.symbol("taut_simd_i64x4_new", systems::taut_simd_i64x4_new as *const u8);
        jit_builder.symbol("taut_simd_i64x4_splat", systems::taut_simd_i64x4_splat as *const u8);
        jit_builder.symbol("taut_simd_i64x4_lane", systems::taut_simd_i64x4_lane as *const u8);
        jit_builder.symbol("taut_simd_i64x4_binop", systems::taut_simd_i64x4_binop as *const u8);
        jit_builder.symbol("taut_simd_i64x4_reduce_sum", systems::taut_simd_i64x4_reduce_sum as *const u8);
        jit_builder.symbol("taut_simd_u8x16_splat", systems::taut_simd_u8x16_splat as *const u8);
        jit_builder.symbol("taut_simd_u8x16_lane", systems::taut_simd_u8x16_lane as *const u8);
        jit_builder.symbol("taut_simd_u8x16_set_lane", systems::taut_simd_u8x16_set_lane as *const u8);
        jit_builder.symbol("taut_simd_u8x16_binop", systems::taut_simd_u8x16_binop as *const u8);
        jit_builder.symbol("taut_simd_u8x16_reduce_sum", systems::taut_simd_u8x16_reduce_sum as *const u8);

        // Register dynamic C `extern "C"` symbols via dlsym / lazy `@ffi.link` dlopen!
        let mut extern_fns: BTreeMap<String, ExternFnDecl> = BTreeMap::new();
        let mut resolved_externs: BTreeSet<String> = BTreeSet::new();
        for item in &program.items {
            if let Item::ExternFn(ef) = item {
                extern_fns.insert(ef.name.clone(), ef.clone());
                let mut resolved_addr = match ef.name.as_str() {
                    "tn_linear_backend_status" => Some(systems::tn_linear_backend_status as *const u8),
                    "tn_linear_graph_run" => Some(systems::tn_linear_graph_run as *const u8),
                    "tn_linear_relu_last" => Some(systems::tn_linear_relu_last as *const u8),
                    "tn_linear_relu_record" => Some(systems::tn_linear_relu_record as *const u8),
                    "tn_linear_relu_metal_status" => Some(systems::tn_linear_relu_metal_status as *const u8),
                    "tn_linear_relu_metal_run" => Some(systems::tn_linear_relu_metal_run as *const u8),
                    _ => systems::lookup_c_symbol_with_lib(&ef.name, ef.link_lib.as_deref()),
                };
                if resolved_addr.is_none() {
                    for lib in taut_syntax::layout::extract_link_libs(&ef.attrs) {
                        if let Some(addr) =
                            systems::lookup_c_symbol_with_lib(&ef.name, Some(lib.as_str()))
                        {
                            resolved_addr = Some(addr);
                            break;
                        }
                    }
                }
                if let Some(addr) = resolved_addr {
                    jit_builder.symbol(&ef.name, addr);
                    resolved_externs.insert(ef.name.clone());
                }
            }
        }

        let mut module = JITModule::new(jit_builder);

        let rt = declare_runtime_funcs(&mut module)?;
        let print_int_id = declare_sig(&mut module, "taut_rt_print_int", 1, true)?;
        let print_float_id = declare_sig(&mut module, "taut_rt_print_float", 1, true)?;
        let print_bool_id = declare_sig(&mut module, "taut_rt_print_bool", 1, true)?;
        let print_text_id = declare_sig(&mut module, "taut_rt_print_text", 1, true)?;
        let print_int_part_id = declare_sig(&mut module, "taut_rt_print_int_part", 1, true)?;
        let print_float_part_id = declare_sig(&mut module, "taut_rt_print_float_part", 1, true)?;
        let print_bool_part_id = declare_sig(&mut module, "taut_rt_print_bool_part", 1, true)?;
        let print_text_part_id = declare_sig(&mut module, "taut_rt_print_text_part", 1, true)?;

        // Collect type aliases (bases & predicates)
        let mut alias_preds: BTreeMap<String, Expr> = BTreeMap::new();
        let mut alias_bases: BTreeMap<String, TypeExpr> = BTreeMap::new();
        for item in &program.items {
            if let Item::TypeAlias(ta) = item {
                alias_bases.insert(ta.name.clone(), ta.base.clone());
                if let Some(p) = &ta.predicate {
                    alias_preds.insert(ta.name.clone(), p.clone());
                }
            }
        }

        let layout_engine = LayoutEngine::from_program(program);
        let record_names: BTreeSet<String> = program
            .items
            .iter()
            .filter_map(|i| match i {
                Item::Record(r) if r.type_params.is_empty() => Some(r.name.clone()),
                Item::Union(u) => Some(u.name.clone()),
                _ => None,
            })
            .collect();
        let enum_names: BTreeSet<String> = program
            .items
            .iter()
            .filter_map(|i| match i {
                Item::Enum(e) => Some(e.name.clone()),
                _ => None,
            })
            .collect();

        // Collect Records, Unions & Enums (with full C byte layouts + variant payload types!)
        let mut records: BTreeMap<String, RecordLayout> = BTreeMap::new();
        let mut field_to_idx: BTreeMap<String, usize> = BTreeMap::new();
        let mut enum_tags: BTreeMap<String, i64> = BTreeMap::new();
        let mut enum_variants: BTreeMap<String, EnumVariantLayout> = BTreeMap::new();
        enum_tags.insert("Err".into(), TAG_ERR);
        enum_tags.insert("Ok".into(), TAG_OK);
        enum_tags.insert("None".into(), TAG_NONE);
        enum_tags.insert("Some".into(), TAG_SOME);

        let mut next_rec_tag = TAG_RECORD_BASE;
        let mut next_enum_tag = TAG_ENUM_BASE;
        let mut overflow_rc_masks: Vec<Box<[u64]>> = Vec::new();
        for item in &program.items {
            match item {
                Item::Record(r) if r.type_params.is_empty() => {
                    let c_layout = if is_c_layout_attrs(&r.attrs) {
                        layout_engine.struct_layout(&r.name)
                    } else {
                        None
                    };
                    let mut fields = Vec::new();
                    let mut rc_mask = 0u64;
                    let mut rc_indices: Vec<usize> = Vec::new();
                    for (idx, f) in r.fields.iter().enumerate() {
                        let tname = f.ty.display_name();
                        let mut preds = Vec::new();
                        if let Some(ap) = alias_preds.get(&tname) {
                            preds.push(ap.clone());
                        }
                        if let Some(fp) = &f.predicate {
                            preds.push(fp.clone());
                        }
                        let is_rc = c_layout.is_none()
                            && is_rc_type_expr(&f.ty, &alias_bases, &record_names, &enum_names);
                        if is_rc {
                            rc_indices.push(idx);
                            if idx < 64 {
                                rc_mask |= 1u64 << idx;
                            }
                        }
                        fields.push(FieldLayout {
                            name: f.name.clone(),
                            ty: f.ty.clone(),
                            preds,
                            is_rc,
                        });
                        field_to_idx.entry(f.name.clone()).or_insert(idx);
                    }
                    let has_overflow = rc_indices.iter().any(|&i| i >= 64);
                    let rc_mask_ptr = if has_overflow {
                        let num_words = r.fields.len().div_ceil(64).max(1);
                        let mut words = vec![0u64; num_words];
                        for idx in rc_indices {
                            words[idx >> 6] |= 1u64 << (idx & 63);
                        }
                        let boxed: Box<[u64]> = words.into_boxed_slice();
                        let ptr = boxed.as_ptr() as usize as i64;
                        overflow_rc_masks.push(boxed);
                        ptr
                    } else {
                        0
                    };
                    records.insert(
                        r.name.clone(),
                        RecordLayout {
                            tag: next_rec_tag,
                            fields,
                            rc_mask: if has_overflow {
                                RC_MASK_OVERFLOW as i64
                            } else {
                                rc_mask as i64
                            },
                            rc_mask_ptr,
                            where_clauses: r.where_clauses.clone(),
                            c_layout,
                        },
                    );
                    next_rec_tag += 1;
                }
                Item::Union(u) => {
                    let c_layout = layout_engine.union_layout(&u.name);
                    let mut fields = Vec::new();
                    for (idx, f) in u.fields.iter().enumerate() {
                        fields.push(FieldLayout {
                            name: f.name.clone(),
                            ty: f.ty.clone(),
                            preds: Vec::new(),
                            is_rc: false,
                        });
                        field_to_idx.entry(f.name.clone()).or_insert(idx);
                    }
                    records.insert(
                        u.name.clone(),
                        RecordLayout {
                            tag: TAG_CSTRUCT,
                            fields,
                            rc_mask: 0,
                            rc_mask_ptr: 0,
                            where_clauses: Vec::new(),
                            c_layout,
                        },
                    );
                }
                Item::Enum(e) => {
                    for v in &e.variants {
                        let payload_tys: Vec<TypeExpr> =
                            v.fields.iter().map(|f| f.ty.clone()).collect();
                        let vl = EnumVariantLayout {
                            enum_name: e.name.clone(),
                            payload_tys,
                        };
                        enum_tags.insert(v.name.clone(), next_enum_tag);
                        enum_tags.insert(format!("{}.{}", e.name, v.name), next_enum_tag);
                        enum_variants.insert(v.name.clone(), vl.clone());
                        enum_variants.insert(format!("{}.{}", e.name, v.name), vl);
                        next_enum_tag += 1;
                    }
                }
                _ => {}
            }
        }

        let fns: Vec<&FnDecl> = program
            .items
            .iter()
            .filter_map(|i| match i {
                Item::Fn(f) if !f.is_async && f.type_params.is_empty() => Some(f),
                _ => None,
            })
            .collect();
        let async_fns: Vec<&FnDecl> = program
            .items
            .iter()
            .filter_map(|i| match i {
                Item::Fn(f) if f.is_async && f.type_params.is_empty() => Some(f),
                _ => None,
            })
            .collect();

        let mut func_ids = BTreeMap::new();
        let mut fn_metas: BTreeMap<String, FnMeta> = BTreeMap::new();
        func_ids.insert("__print_int".into(), print_int_id);
        func_ids.insert("__print_float".into(), print_float_id);
        func_ids.insert("__print_bool".into(), print_bool_id);
        func_ids.insert("__print_text".into(), print_text_id);
        func_ids.insert("__print_int_part".into(), print_int_part_id);
        func_ids.insert("__print_float_part".into(), print_float_part_id);
        func_ids.insert("__print_bool_part".into(), print_bool_part_id);
        func_ids.insert("__print_text_part".into(), print_text_part_id);
        for (pname, pty) in [
            ("__print_int", "Int"),
            ("__print_float", "Float"),
            ("__print_bool", "Bool"),
            ("__print_text", "Text"),
            ("__print_int_part", "Int"),
            ("__print_float_part", "Float"),
            ("__print_bool_part", "Bool"),
            ("__print_text_part", "Text"),
        ] {
            fn_metas.insert(
                pname.to_string(),
                FnMeta {
                    params_inout: vec![false],
                    param_tys: vec![named_ty(pty)],
                    ret_ty: Some(named_ty("Unit")),
                    returns_rc: false,
                },
            );
        }
        declare_core_syscalls(&mut module, rt.str_concat, rt.raw_memcpy, &mut func_ids, &mut fn_metas)?;

        // Declare resolved `extern "C"` functions with exact C ABI Cranelift signatures
        // (including by-value `@ffi.repr(C)` structs: AAPCS64 HFA/16B/sret, SysV x86_64 eightbyte pairs/byval/sret, Win64)!
        let mut extern_func_ids: BTreeMap<String, FuncId> = BTreeMap::new();
        for (ename, ef) in &extern_fns {
            let ret_cstruct = ef.ret_ty.as_ref().and_then(|rt| {
                jit_c_struct_layout_of_ty(rt, &alias_bases, &layout_engine)
            });
            if resolved_externs.contains(ename) {
                let mut sig = module.make_signature();
                if let Some(ref rlay) = ret_cstruct {
                    match jit_classify_c_struct_abi(rlay, &alias_bases, &layout_engine) {
                        JitCStructAbi::Direct(ref rtys) => {
                            for &t in rtys {
                                sig.returns.push(AbiParam::new(t));
                            }
                        }
                        JitCStructAbi::Indirect { .. } => {
                            sig.params.push(AbiParam::special(types::I64, ArgumentPurpose::StructReturn));
                        }
                    }
                } else if let Some(rt_ty) = &ef.ret_ty {
                    let rb = resolve_alias_ty(rt_ty, &alias_bases);
                    if !matches!(&rb, TypeExpr::Named { name, .. } if name == "CVoid") {
                        sig.returns.push(AbiParam::new(c_abi_clif_type(&rb, &alias_bases)));
                    }
                }
                for p in &ef.params {
                    if let Some(play) = jit_c_struct_layout_of_ty(&p.ty, &alias_bases, &layout_engine) {
                        match jit_classify_c_struct_abi(&play, &alias_bases, &layout_engine) {
                            JitCStructAbi::Direct(ref ptys) => {
                                for &t in ptys {
                                    sig.params.push(AbiParam::new(t));
                                }
                            }
                            JitCStructAbi::Indirect { size, use_byval, .. } => {
                                if use_byval {
                                    let aligned = ((size + 7) & !7).max(8) as u32;
                                    sig.params.push(AbiParam::special(
                                        types::I64,
                                        ArgumentPurpose::StructArgument(aligned),
                                    ));
                                } else {
                                    sig.params.push(AbiParam::new(types::I64));
                                }
                            }
                        }
                    } else {
                        sig.params.push(AbiParam::new(c_abi_clif_type(&p.ty, &alias_bases)));
                    }
                }
                let fid = module
                    .declare_function(ename, Linkage::Import, &sig)
                    .map_err(|e| e.to_string())?;
                extern_func_ids.insert(ename.clone(), fid);
            }
            fn_metas.insert(
                ename.clone(),
                FnMeta {
                    params_inout: vec![false; ef.params.len()],
                    param_tys: ef.params.iter().map(|p| p.ty.clone()).collect(),
                    ret_ty: ef.ret_ty.clone(),
                    returns_rc: ret_cstruct.is_some(),
                },
            );
        }

        for f in &async_fns {
            let mut create_sig = module.make_signature();
            for _ in &f.params {
                create_sig.params.push(AbiParam::new(types::I64));
            }
            create_sig.returns.push(AbiParam::new(types::I64));
            let create_id = module
                .declare_function(&f.name, Linkage::Export, &create_sig)
                .map_err(|e| e.to_string())?;
            func_ids.insert(f.name.clone(), create_id);
            fn_metas.insert(
                f.name.clone(),
                FnMeta {
                    params_inout: vec![false; f.params.len()],
                    param_tys: f.params.iter().map(|p| p.ty.clone()).collect(),
                    ret_ty: f.ret_ty.clone(),
                    returns_rc: true,
                },
            );

            let poll_name = format!("{}__poll", f.name);
            let mut poll_sig = module.make_signature();
            poll_sig.params.push(AbiParam::new(types::I64));
            poll_sig.returns.push(AbiParam::new(types::I64));
            let poll_id = module
                .declare_function(&poll_name, Linkage::Export, &poll_sig)
                .map_err(|e| e.to_string())?;
            func_ids.insert(poll_name, poll_id);
        }

        for f in &fns {
            let mut sig = module.make_signature();
            let mut params_inout = Vec::new();
            for p in &f.params {
                sig.params.push(AbiParam::new(types::I64));
                params_inout.push(p.is_inout);
            }
            sig.returns.push(AbiParam::new(types::I64));
            let id = module
                .declare_function(&f.name, Linkage::Export, &sig)
                .map_err(|e| e.to_string())?;
            func_ids.insert(f.name.clone(), id);
            fn_metas.insert(
                f.name.clone(),
                FnMeta {
                    params_inout,
                    param_tys: f.params.iter().map(|p| p.ty.clone()).collect(),
                    ret_ty: f.ret_ty.clone(),
                    returns_rc: f.ret_ty.as_ref().is_some_and(|t| {
                        is_rc_type_expr(t, &alias_bases, &record_names, &enum_names)
                    }),
                },
            );
        }

        let mut derived_parsers = Vec::new();
        for (rname, layout) in &records {
            if layout.fields.is_empty() || layout.c_layout.is_some() {
                continue;
            }
            let pname = format!("{}__parse", rname);
            let mut sig = module.make_signature();
            for _ in &layout.fields {
                sig.params.push(AbiParam::new(types::I64));
            }
            sig.returns.push(AbiParam::new(types::I64));
            let id = module
                .declare_function(&pname, Linkage::Export, &sig)
                .map_err(|e| e.to_string())?;
            func_ids.insert(pname.clone(), id);
            fn_metas.insert(
                pname.clone(),
                FnMeta {
                    params_inout: vec![false; layout.fields.len()],
                    param_tys: layout.fields.iter().map(|f| f.ty.clone()).collect(),
                    ret_ty: Some(generic_ty("Result", vec![named_ty(rname), named_ty("Int")])),
                    returns_rc: true,
                },
            );
            derived_parsers.push(pname);
        }

        // Build static read-only Cranelift data objects for every `dyn` vtable!
        let mut vtable_data_ids: BTreeMap<String, DataId> = BTreeMap::new();
        for vt in &prepared.vtables {
            let did = module
                .declare_data(&vt.sym_name, Linkage::Local, false, false)
                .map_err(|e| e.to_string())?;
            let mut dd = DataDescription::new();
            dd.define_zeroinit(vt.fn_names.len() * 8);
            for (slot, fn_name) in vt.fn_names.iter().enumerate() {
                let fid = *func_ids
                    .get(fn_name)
                    .ok_or_else(|| format!("vtable `{}` missing function `{}`", vt.sym_name, fn_name))?;
                let fref = module.declare_func_in_data(fid, &mut dd);
                dd.write_function_addr((slot * 8) as u32, fref);
            }
            module.define_data(did, &dd).map_err(|e| e.to_string())?;
            vtable_data_ids.insert(vt.sym_name.clone(), did);
        }

        let mut interned_strings: Vec<Box<[u8]>> = Vec::new();
        let mut ctx = module.make_context();
        let mut fb_ctx = FunctionBuilderContext::new();
        let mut compiled_fns = Vec::new();

        // Synthesize C-ABI callback trampolines (`__taut_ccb_<fn>`) for every `c_fn_ptr(fn)` target!
        let mut c_callback_ids: BTreeMap<String, FuncId> = BTreeMap::new();
        for cb_name in &prepared.c_callbacks {
            let Some(fdecl) = fns.iter().find(|f| &f.name == cb_name) else {
                continue;
            };
            let Some(&target_fid) = func_ids.get(cb_name) else {
                continue;
            };
            let mut csig = module.make_signature();
            for p in &fdecl.params {
                let pb = resolve_alias_ty(&p.ty, &alias_bases);
                let cty = match scalar_kind_of_ty(&pb, &alias_bases) {
                    Some(ScalarKind::I8 | ScalarKind::U8) => types::I8,
                    Some(ScalarKind::I16 | ScalarKind::U16 | ScalarKind::F16 | ScalarKind::BF16) => types::I16,
                    Some(ScalarKind::I32 | ScalarKind::U32) => types::I32,
                    Some(ScalarKind::F32) => types::F32,
                    Some(ScalarKind::F64) => types::F64,
                    _ if matches!(&pb, TypeExpr::Named { name, .. } if name == "Bool") => types::I8,
                    _ => types::I64,
                };
                csig.params.push(AbiParam::new(cty));
            }
            if let Some(rt) = &fdecl.ret_ty {
                let rb = resolve_alias_ty(rt, &alias_bases);
                if !matches!(&rb, TypeExpr::Named { name, .. } if name == "CVoid") {
                    let cty = match scalar_kind_of_ty(&rb, &alias_bases) {
                        Some(ScalarKind::I8 | ScalarKind::U8) => types::I8,
                        Some(ScalarKind::I16 | ScalarKind::U16 | ScalarKind::F16 | ScalarKind::BF16) => types::I16,
                        Some(ScalarKind::I32 | ScalarKind::U32) => types::I32,
                        Some(ScalarKind::F32) => types::F32,
                        Some(ScalarKind::F64) => types::F64,
                        _ if matches!(&rb, TypeExpr::Named { name, .. } if name == "Bool") => types::I8,
                        _ => types::I64,
                    };
                    csig.returns.push(AbiParam::new(cty));
                }
            }
            let ccb_sym = format!("__taut_ccb_{}", cb_name);
            let ccb_fid = module
                .declare_function(&ccb_sym, Linkage::Local, &csig)
                .map_err(|e| e.to_string())?;
            ctx.func.signature = csig;
            {
                let mut builder = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
                let entry_block = builder.create_block();
                builder.append_block_params_for_function_params(entry_block);
                builder.switch_to_block(entry_block);
                builder.seal_block(entry_block);
                let raw_params: Vec<Value> = builder.block_params(entry_block).to_vec();
                let mut tn_args = Vec::with_capacity(fdecl.params.len());
                for (p, &pv) in fdecl.params.iter().zip(raw_params.iter()) {
                    let pb = resolve_alias_ty(&p.ty, &alias_bases);
                    let v64 = match scalar_kind_of_ty(&pb, &alias_bases) {
                        Some(ScalarKind::I8 | ScalarKind::I16 | ScalarKind::I32) => {
                            builder.ins().sextend(types::I64, pv)
                        }
                        Some(ScalarKind::U8 | ScalarKind::U16 | ScalarKind::U32 | ScalarKind::F16 | ScalarKind::BF16) => {
                            builder.ins().uextend(types::I64, pv)
                        }
                        Some(ScalarKind::F32) => {
                            let i32v = builder.ins().bitcast(types::I32, MemFlags::new(), pv);
                            builder.ins().uextend(types::I64, i32v)
                        }
                        Some(ScalarKind::F64) => builder.ins().bitcast(types::I64, MemFlags::new(), pv),
                        _ if matches!(&pb, TypeExpr::Named { name, .. } if name == "Bool") => {
                            builder.ins().uextend(types::I64, pv)
                        }
                        _ => pv,
                    };
                    tn_args.push(v64);
                }
                let local_target = module.declare_func_in_func(target_fid, builder.func);
                let call = builder.ins().call(local_target, &tn_args);
                let raw_ret = builder.inst_results(call)[0];
                if let Some(rt) = &fdecl.ret_ty {
                    let rb = resolve_alias_ty(rt, &alias_bases);
                    if matches!(&rb, TypeExpr::Named { name, .. } if name == "CVoid") {
                        builder.ins().return_(&[]);
                    } else {
                        let cret = match scalar_kind_of_ty(&rb, &alias_bases) {
                            Some(ScalarKind::I8 | ScalarKind::U8) => builder.ins().ireduce(types::I8, raw_ret),
                            Some(ScalarKind::I16 | ScalarKind::U16 | ScalarKind::F16 | ScalarKind::BF16) => builder.ins().ireduce(types::I16, raw_ret),
                            Some(ScalarKind::I32 | ScalarKind::U32) => builder.ins().ireduce(types::I32, raw_ret),
                            Some(ScalarKind::F32) => {
                                let i32v = builder.ins().ireduce(types::I32, raw_ret);
                                builder.ins().bitcast(types::F32, MemFlags::new(), i32v)
                            }
                            Some(ScalarKind::F64) => builder.ins().bitcast(types::F64, MemFlags::new(), raw_ret),
                            _ if matches!(&rb, TypeExpr::Named { name, .. } if name == "Bool") => {
                                builder.ins().ireduce(types::I8, raw_ret)
                            }
                            _ => raw_ret,
                        };
                        builder.ins().return_(&[cret]);
                    }
                } else {
                    builder.ins().return_(&[]);
                }
                builder.finalize();
            }
            module
                .define_function(ccb_fid, &mut ctx)
                .map_err(|e| format!("Cranelift C callback trampoline failed for `{}`: {}", cb_name, e))?;
            module.clear_context(&mut ctx);
            c_callback_ids.insert(cb_name.clone(), ccb_fid);
        }

        for f in &fns {
            let id = func_ids[&f.name];
            ctx.func.signature = module
                .declarations()
                .get_function_decl(id)
                .signature
                .clone();

            {
                let mut builder = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
                let entry_block = builder.create_block();
                builder.append_block_params_for_function_params(entry_block);
                builder.switch_to_block(entry_block);
                builder.seal_block(entry_block);

                let mut vars = BTreeMap::new();
                let mut var_types = BTreeMap::new();
                let mut inout_vars = BTreeSet::new();
                let mut borrowed_rc_vars = BTreeSet::new();

                for (idx, p) in f.params.iter().enumerate() {
                    let var = builder.declare_var(types::I64);
                    let val = builder.block_params(entry_block)[idx];
                    builder.def_var(var, val);
                    vars.insert(p.name.clone(), var);
                    var_types.insert(p.name.clone(), p.ty.clone());
                    if is_rc_type_expr(&p.ty, &alias_bases, &record_names, &enum_names) {
                        borrowed_rc_vars.insert(p.name.clone());
                    }
                    if p.is_inout {
                        inout_vars.insert(p.name.clone());
                    }
                }

                let fn_returns_rc = fn_metas.get(&f.name).is_some_and(|m| m.returns_rc);

                let mut lower = FnLower {
                    module: &mut module,
                    builder: &mut builder,
                    rt,
                    func_ids: &func_ids,
                    fn_metas: &fn_metas,
                    alias_bases: &alias_bases,
                    records: &records,
                    record_names: &record_names,
                    enum_names: &enum_names,
                    field_to_idx: &field_to_idx,
                    enum_tags: &enum_tags,
                    enum_variants: &enum_variants,
                    dyn_interfaces,
                    vtable_data_ids: &vtable_data_ids,
                    vtable_ifaces: &vtable_ifaces,
                    layout_engine: &layout_engine,
                    extern_fns: &extern_fns,
                    extern_func_ids: &extern_func_ids,
                    c_callback_ids: &c_callback_ids,
                    interned_strings: &mut interned_strings,
                    overflow_rc_masks: &mut overflow_rc_masks,
                    source_files: &program.source_files,
                    trace_active: !f.name.starts_with("__"),
                    vars,
                    var_types,
                    inout_vars,
                    owned_rc_vars: BTreeSet::new(),
                    borrowed_rc_vars,
                    rc_scopes: Vec::new(),
                    temp_rc_scopes: Vec::new(),
                    loop_stack: Vec::new(),
                    fn_returns_rc,
                    fn_ret_ty: f.ret_ty.clone(),
                    self_var: None,
                    check_host_errors,
                    terminated: false,
                };
                if lower.trace_active {
                    lower.emit_trace_push(&f.name, f.span);
                }
                let ret_val = lower.lower_block(&f.body, fn_returns_rc, f.ret_ty.as_ref())?;
                if !lower.terminated {
                    if lower.trace_active {
                        lower.call_rt_0_void(lower.rt.trace_pop);
                    }
                    lower.builder.ins().return_(&[ret_val]);
                }
                builder.finalize();
            }

            module
                .define_function(id, &mut ctx)
                .map_err(|e| format!("Cranelift codegen failed for `{}`: {}", f.name, e))?;
            module.clear_context(&mut ctx);
            compiled_fns.push(f.name.clone());
        }

        // Auto-derived `<Record>__parse`
        for (rname, layout) in &records {
            if layout.fields.is_empty() || layout.c_layout.is_some() {
                continue;
            }
            let pname = format!("{}__parse", rname);
            let id = func_ids[&pname];
            ctx.func.signature = module
                .declarations()
                .get_function_decl(id)
                .signature
                .clone();

            {
                let mut builder = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
                let entry_block = builder.create_block();
                builder.append_block_params_for_function_params(entry_block);
                builder.switch_to_block(entry_block);
                builder.seal_block(entry_block);

                let mut vars = BTreeMap::new();
                let mut var_types = BTreeMap::new();
                let mut borrowed_rc_vars = BTreeSet::new();
                for (idx, fl) in layout.fields.iter().enumerate() {
                    let var = builder.declare_var(types::I64);
                    let val = builder.block_params(entry_block)[idx];
                    builder.def_var(var, val);
                    vars.insert(fl.name.clone(), var);
                    var_types.insert(fl.name.clone(), fl.ty.clone());
                    if fl.is_rc {
                        borrowed_rc_vars.insert(fl.name.clone());
                    }
                }

                let mut lower = FnLower {
                    module: &mut module,
                    builder: &mut builder,
                    rt,
                    func_ids: &func_ids,
                    fn_metas: &fn_metas,
                    alias_bases: &alias_bases,
                    records: &records,
                    record_names: &record_names,
                    enum_names: &enum_names,
                    field_to_idx: &field_to_idx,
                    enum_tags: &enum_tags,
                    enum_variants: &enum_variants,
                    dyn_interfaces,
                    vtable_data_ids: &vtable_data_ids,
                    vtable_ifaces: &vtable_ifaces,
                    layout_engine: &layout_engine,
                    extern_fns: &extern_fns,
                    extern_func_ids: &extern_func_ids,
                    c_callback_ids: &c_callback_ids,
                    interned_strings: &mut interned_strings,
                    overflow_rc_masks: &mut overflow_rc_masks,
                    source_files: &program.source_files,
                    trace_active: false,
                    vars,
                    var_types,
                    inout_vars: BTreeSet::new(),
                    owned_rc_vars: BTreeSet::new(),
                    borrowed_rc_vars,
                    rc_scopes: Vec::new(),
                    temp_rc_scopes: Vec::new(),
                    loop_stack: Vec::new(),
                    fn_returns_rc: true,
                    fn_ret_ty: None,
                    self_var: None,
                    check_host_errors,
                    terminated: false,
                };

                for (idx, fl) in layout.fields.iter().enumerate() {
                    for pred in &fl.preds {
                        lower.self_var = Some(fl.name.clone());
                        let mut temps = Vec::new();
                        let cond_val = lower.lower_expr_borrowed(pred, &mut temps)?;
                        lower.flush_temps(&temps);
                        lower.self_var = None;
                        let zero = lower.builder.ins().iconst(types::I64, 0);
                        let ok = lower.builder.ins().icmp(IntCC::NotEqual, cond_val, zero);
                        let fail_b = lower.builder.create_block();
                        let next_b = lower.builder.create_block();
                        lower.builder.ins().brif(ok, next_b, &[], fail_b, &[]);

                        lower.builder.switch_to_block(fail_b);
                        lower.builder.seal_block(fail_b);
                        let err_obj = lower.call_rt_2(rt.rc_alloc, TAG_ERR, 1);
                        let code_val = lower.builder.ins().iconst(types::I64, (idx + 1) as i64);
                        lower.call_rt_3_void(rt.rc_set_field, err_obj, 0, code_val);
                        lower.builder.ins().return_(&[err_obj]);

                        lower.builder.switch_to_block(next_b);
                        lower.builder.seal_block(next_b);
                    }
                }

                let rec_field_names: BTreeSet<String> =
                    layout.fields.iter().map(|f| f.name.clone()).collect();
                for wc in &layout.where_clauses {
                    let rewritten_wc = rewrite_self_fields_to_idents(wc, &rec_field_names);
                    let mut temps = Vec::new();
                    let cond_val = lower.lower_expr_borrowed(&rewritten_wc, &mut temps)?;
                    lower.flush_temps(&temps);
                    let zero = lower.builder.ins().iconst(types::I64, 0);
                    let ok = lower.builder.ins().icmp(IntCC::NotEqual, cond_val, zero);
                    let fail_b = lower.builder.create_block();
                    let next_b = lower.builder.create_block();
                    lower.builder.ins().brif(ok, next_b, &[], fail_b, &[]);

                    lower.builder.switch_to_block(fail_b);
                    lower.builder.seal_block(fail_b);
                    let err_obj = lower.call_rt_2(rt.rc_alloc, TAG_ERR, 1);
                    let code_val = lower.builder.ins().iconst(types::I64, 99);
                    lower.call_rt_3_void(rt.rc_set_field, err_obj, 0, code_val);
                    lower.builder.ins().return_(&[err_obj]);

                    lower.builder.switch_to_block(next_b);
                    lower.builder.seal_block(next_b);
                }

                let rec_obj = if layout.rc_mask_ptr != 0 {
                    let tv = lower.builder.ins().iconst(types::I64, layout.tag);
                    let lv = lower.builder.ins().iconst(types::I64, layout.fields.len() as i64);
                    let bv = lower.builder.ins().iconst(types::I64, layout.rc_mask_ptr);
                    lower.call_rt_3(rt.rc_alloc_overflow, tv, lv, bv)
                } else {
                    let obj = lower.call_rt_2(rt.rc_alloc, layout.tag, layout.fields.len() as i64);
                    if layout.rc_mask != 0 {
                        let mv = lower.builder.ins().iconst(types::I64, layout.rc_mask);
                        lower.call_rt_2_void(rt.rc_set_rc_mask, obj, mv);
                    }
                    obj
                };
                for (idx, fl) in layout.fields.iter().enumerate() {
                    let mut v = lower.builder.use_var(lower.vars[&fl.name]);
                    if fl.is_rc {
                        v = lower.call_rt_1(rt.rc_inc, v);
                    }
                    lower.call_rt_3_void(rt.rc_set_field, rec_obj, idx as i64, v);
                }
                let ok_obj = lower.call_rt_2(rt.rc_alloc, TAG_OK, 1);
                let one = lower.builder.ins().iconst(types::I64, 1);
                lower.call_rt_2_void(rt.rc_set_rc_mask, ok_obj, one);
                lower.call_rt_3_void(rt.rc_set_field, ok_obj, 0, rec_obj);
                lower.builder.ins().return_(&[ok_obj]);
                builder.finalize();
            }

            module
                .define_function(id, &mut ctx)
                .map_err(|e| format!("Cranelift codegen failed for derived `{}`: {}", pname, e))?;
            module.clear_context(&mut ctx);
            compiled_fns.push(pname);
        }

        // Stackless `async fn` CFG state machines (supports `await` inside while/for/if/match)
        let fn_ret_tys: BTreeMap<String, Option<TypeExpr>> = fn_metas
            .iter()
            .map(|(k, m)| (k.clone(), m.ret_ty.clone()))
            .collect();
        for f in &async_fns {
            let poll_name = format!("{}__poll", f.name);
            let create_id = func_ids[&f.name];
            let poll_id = func_ids[&poll_name];

            let cfg = async_cfg::build_async_cfg(
                f,
                &alias_bases,
                &record_names,
                &enum_names,
                &enum_tags,
                &fn_ret_tys,
            );
            let fn_returns_rc = f
                .ret_ty
                .as_ref()
                .is_some_and(|t| is_rc_type_expr(t, &alias_bases, &record_names, &enum_names));

            ctx.func.signature = module
                .declarations()
                .get_function_decl(create_id)
                .signature
                .clone();
            {
                let mut builder = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
                let entry = builder.create_block();
                builder.append_block_params_for_function_params(entry);
                builder.switch_to_block(entry);
                builder.seal_block(entry);

                let poll_local = module.declare_func_in_func(poll_id, builder.func);
                let poll_ptr = builder.ins().func_addr(types::I64, poll_local);
                let slots_v = builder.ins().iconst(types::I64, cfg.total_slots);
                let frame = if !cfg.rc_mask_words.is_empty() {
                    let boxed: Box<[u64]> = cfg.rc_mask_words.clone().into_boxed_slice();
                    let bm_ptr = boxed.as_ptr() as usize as i64;
                    overflow_rc_masks.push(boxed);
                    let bm_v = builder.ins().iconst(types::I64, bm_ptr);
                    let alloc_callee =
                        module.declare_func_in_func(rt.async_frame_alloc_overflow, builder.func);
                    let call = builder.ins().call(alloc_callee, &[slots_v, poll_ptr, bm_v]);
                    builder.inst_results(call)[0]
                } else {
                    let alloc_callee =
                        module.declare_func_in_func(rt.async_frame_alloc, builder.func);
                    let call = builder.ins().call(alloc_callee, &[slots_v, poll_ptr]);
                    let fr = builder.inst_results(call)[0];
                    if cfg.rc_mask != 0 {
                        let mask_v = builder.ins().iconst(types::I64, cfg.rc_mask as i64);
                        let mask_callee =
                            module.declare_func_in_func(rt.rc_set_rc_mask, builder.func);
                        builder.ins().call(mask_callee, &[fr, mask_v]);
                    }
                    fr
                };

                let set_callee = module.declare_func_in_func(rt.rc_set_field_raw, builder.func);
                let inc_callee = module.declare_func_in_func(rt.rc_inc, builder.func);
                for (idx, p) in f.params.iter().enumerate() {
                    let pv = builder.block_params(entry)[idx];
                    if cfg.rc_vars.contains(&p.name) {
                        builder.ins().call(inc_callee, &[pv]);
                    }
                    let slot = builder.ins().iconst(types::I64, cfg.frame_slots[&p.name]);
                    builder.ins().call(set_callee, &[frame, slot, pv]);
                }
                builder.ins().return_(&[frame]);
                builder.finalize();
            }
            module
                .define_function(create_id, &mut ctx)
                .map_err(|e| format!("Cranelift async ctor failed for `{}`: {}", f.name, e))?;
            module.clear_context(&mut ctx);

            ctx.func.signature = module
                .declarations()
                .get_function_decl(poll_id)
                .signature
                .clone();
            {
                let mut builder = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
                let entry = builder.create_block();
                builder.append_block_params_for_function_params(entry);
                builder.switch_to_block(entry);
                let frame = builder.block_params(entry)[0];

                let mut vars = BTreeMap::new();
                let mut lower = FnLower {
                    module: &mut module,
                    builder: &mut builder,
                    rt,
                    func_ids: &func_ids,
                    fn_metas: &fn_metas,
                    alias_bases: &alias_bases,
                    records: &records,
                    record_names: &record_names,
                    enum_names: &enum_names,
                    field_to_idx: &field_to_idx,
                    enum_tags: &enum_tags,
                    enum_variants: &enum_variants,
                    dyn_interfaces,
                    vtable_data_ids: &vtable_data_ids,
                    vtable_ifaces: &vtable_ifaces,
                    layout_engine: &layout_engine,
                    extern_fns: &extern_fns,
                    extern_func_ids: &extern_func_ids,
                    c_callback_ids: &c_callback_ids,
                    interned_strings: &mut interned_strings,
                    overflow_rc_masks: &mut overflow_rc_masks,
                    source_files: &program.source_files,
                    trace_active: false,
                    vars: BTreeMap::new(),
                    var_types: cfg.var_types.clone(),
                    inout_vars: BTreeSet::new(),
                    owned_rc_vars: cfg.rc_vars.clone(),
                    borrowed_rc_vars: BTreeSet::new(),
                    rc_scopes: Vec::new(),
                    temp_rc_scopes: Vec::new(),
                    loop_stack: Vec::new(),
                    fn_returns_rc,
                    fn_ret_ty: f.ret_ty.clone(),
                    self_var: None,
                    check_host_errors,
                    terminated: false,
                };

                let z0 = lower.builder.ins().iconst(types::I64, 0);
                let cur_state = lower.call_rt_2_vals(rt.rc_get_field, frame, z0);
                for (vname, &slot) in &cfg.frame_slots {
                    let sv = lower.builder.ins().iconst(types::I64, slot);
                    let val = lower.call_rt_2_vals(rt.rc_get_field, frame, sv);
                    let var = lower.builder.declare_var(types::I64);
                    lower.builder.def_var(var, val);
                    lower.vars.insert(vname.clone(), var);
                    vars.insert(vname.clone(), var);
                }

                let mut bb_blocks: Vec<ClifBlock> = Vec::with_capacity(cfg.blocks.len());
                for _ in 0..cfg.blocks.len() {
                    bb_blocks.push(lower.builder.create_block());
                }
                let mut poll_blocks: BTreeMap<usize, (i64, ClifBlock)> = BTreeMap::new();
                let mut next_poll_state = 1i64;
                for (bi, blk) in cfg.blocks.iter().enumerate() {
                    if matches!(blk.term, async_cfg::AsyncCfgTerm::Await { .. }) {
                        poll_blocks.insert(bi, (next_poll_state, lower.builder.create_block()));
                        next_poll_state += 1;
                    }
                }
                let done_block = lower.builder.create_block();

                let st0 = lower.builder.ins().iconst(types::I64, 0);
                let cmp0 = lower.builder.ins().icmp(IntCC::Equal, cur_state, st0);
                let mut next_chk = lower.builder.create_block();
                lower.builder.ins().brif(cmp0, bb_blocks[0], &[], next_chk, &[]);
                lower.builder.switch_to_block(next_chk);
                for &(pstate, pblk) in poll_blocks.values() {
                    let sv = lower.builder.ins().iconst(types::I64, pstate);
                    let cmp = lower.builder.ins().icmp(IntCC::Equal, cur_state, sv);
                    next_chk = lower.builder.create_block();
                    lower.builder.ins().brif(cmp, pblk, &[], next_chk, &[]);
                    lower.builder.switch_to_block(next_chk);
                }
                lower.builder.ins().jump(done_block, &[]);

                lower.builder.switch_to_block(done_block);
                let done_ret = lower.builder.ins().iconst(types::I64, 1);
                lower.builder.ins().return_(&[done_ret]);

                for (bi, blk) in cfg.blocks.iter().enumerate() {
                    lower.builder.switch_to_block(bb_blocks[bi]);
                    lower.terminated = false;
                    let sync_blk = Block {
                        stmts: blk.stmts.clone(),
                        tail: None,
                        span: f.span,
                    };
                    let _ = lower.lower_block(&sync_blk, false, None)?;
                    if lower.terminated {
                        continue;
                    }
                    match &blk.term {
                        async_cfg::AsyncCfgTerm::Goto(target) => {
                            lower.builder.ins().jump(bb_blocks[*target], &[]);
                        }
                        async_cfg::AsyncCfgTerm::Branch {
                            cond,
                            then_bb,
                            else_bb,
                        } => {
                            let mut ctemps = Vec::new();
                            let cv = lower.lower_expr_borrowed(cond, &mut ctemps)?;
                            if !lower.terminated {
                                lower.flush_temps(&ctemps);
                                let zero = lower.builder.ins().iconst(types::I64, 0);
                                let is_t = lower.builder.ins().icmp(IntCC::NotEqual, cv, zero);
                                lower.builder.ins().brif(
                                    is_t,
                                    bb_blocks[*then_bb],
                                    &[],
                                    bb_blocks[*else_bb],
                                    &[],
                                );
                            }
                        }
                        async_cfg::AsyncCfgTerm::Await {
                            child_expr,
                            bind_var,
                            next_bb,
                        } => {
                            let (pstate, pblk) = poll_blocks[&bi];
                            for (vname, &slot) in &cfg.frame_slots {
                                let cur_v = lower.builder.use_var(vars[vname]);
                                lower.call_rt_3_void(rt.rc_set_field_raw, frame, slot, cur_v);
                            }
                            let child_frame = lower.lower_expr_owned(child_expr, None)?;
                            if lower.terminated {
                                continue;
                            }
                            lower.call_rt_3_void(rt.rc_set_field_raw, frame, 3, child_frame);
                            let ps_v = lower.builder.ins().iconst(types::I64, pstate);
                            lower.call_rt_3_void(rt.rc_set_field_raw, frame, 0, ps_v);
                            lower.builder.ins().jump(pblk, &[]);

                            lower.builder.switch_to_block(pblk);
                            lower.terminated = false;
                            let slot3 = lower.builder.ins().iconst(types::I64, 3);
                            let cframe = lower.call_rt_2_vals(rt.rc_get_field, frame, slot3);
                            let ready = lower.call_rt_1(rt.async_poll_frame, cframe);
                            let zero = lower.builder.ins().iconst(types::I64, 0);
                            let is_ready = lower.builder.ins().icmp(IntCC::NotEqual, ready, zero);
                            let resume_b = lower.builder.create_block();
                            let pending_b = lower.builder.create_block();
                            lower.builder.ins().brif(is_ready, resume_b, &[], pending_b, &[]);

                            lower.builder.switch_to_block(pending_b);
                            let pend_ret = lower.builder.ins().iconst(types::I64, 0);
                            lower.builder.ins().return_(&[pend_ret]);

                            lower.builder.switch_to_block(resume_b);
                            let slot2 = lower.builder.ins().iconst(types::I64, 2);
                            let child_res = lower.call_rt_2_vals(rt.rc_get_field, cframe, slot2);
                            lower.call_rt_1_void(rt.rc_dec, cframe);
                            let zclear = lower.builder.ins().iconst(types::I64, 0);
                            lower.call_rt_3_void(rt.rc_set_field_raw, frame, 3, zclear);
                            if let Some(bname) = bind_var {
                                let slot = cfg.frame_slots[bname];
                                if cfg.rc_vars.contains(bname) {
                                    let old_v = lower.builder.use_var(vars[bname]);
                                    lower.call_rt_3_void(rt.rc_set_field_raw, frame, slot, child_res);
                                    lower.builder.def_var(vars[bname], child_res);
                                    lower.call_rt_1_void(rt.rc_dec, old_v);
                                } else {
                                    lower.call_rt_3_void(rt.rc_set_field_raw, frame, slot, child_res);
                                    lower.builder.def_var(vars[bname], child_res);
                                }
                            }
                            lower.builder.ins().jump(bb_blocks[*next_bb], &[]);
                        }
                        async_cfg::AsyncCfgTerm::Return(val_opt) => {
                            let final_val = match val_opt {
                                Some(e) => {
                                    if fn_returns_rc {
                                        lower.lower_expr_owned(e, f.ret_ty.as_ref())?
                                    } else {
                                        let mut temps = Vec::new();
                                        let v = lower.lower_expr_borrowed(e, &mut temps)?;
                                        if !lower.terminated {
                                            lower.flush_temps(&temps);
                                        }
                                        v
                                    }
                                }
                                None => lower.builder.ins().iconst(types::I64, 0),
                            };
                            if lower.terminated {
                                continue;
                            }
                            for (vname, &slot) in &cfg.frame_slots {
                                let cur_v = lower.builder.use_var(vars[vname]);
                                lower.call_rt_3_void(rt.rc_set_field_raw, frame, slot, cur_v);
                            }
                            lower.call_rt_3_void(rt.rc_set_field_raw, frame, 2, final_val);
                            let done_st = lower.builder.ins().iconst(types::I64, -1);
                            lower.call_rt_3_void(rt.rc_set_field_raw, frame, 0, done_st);
                            let ready_ret = lower.builder.ins().iconst(types::I64, 1);
                            lower.builder.ins().return_(&[ready_ret]);
                        }
                    }
                }

                lower.builder.seal_all_blocks();
                builder.finalize();
            }
            module
                .define_function(poll_id, &mut ctx)
                .map_err(|e| format!("Cranelift async poll failed for `{}`: {}", f.name, e))?;
            module.clear_context(&mut ctx);
            compiled_fns.push(f.name.clone());
            compiled_fns.push(poll_name);
        }

        module.finalize_definitions().map_err(|e| e.to_string())?;
        let mut func_ptrs = BTreeMap::new();
        for name in &compiled_fns {
            if let Some(fid) = func_ids.get(name) {
                func_ptrs.insert(name.clone(), module.get_finalized_function(*fid) as usize);
            }
        }
        let mut drop_registrations = Vec::new();
        for ds in &prepared.drop_impls {
            let Some(&fn_addr) = func_ptrs.get(&ds.fn_name) else {
                continue;
            };
            if let Some(rl) = records.get(&ds.target_type) {
                if rl.c_layout.is_none() {
                    drop_registrations.push((rl.tag, fn_addr, ds.is_inout_self));
                }
            }
            for (vname, vl) in &enum_variants {
                if !vname.contains('.') && vl.enum_name == ds.target_type {
                    if let Some(&vtag) = enum_tags.get(vname) {
                        drop_registrations.push((vtag, fn_addr, ds.is_inout_self));
                    }
                }
            }
        }
        let record_runtime_fields: BTreeMap<String, Vec<String>> = records
            .iter()
            .map(|(name, rl)| {
                (
                    name.clone(),
                    rl.fields.iter().map(|f| f.name.clone()).collect(),
                )
            })
            .collect();
        let arena = std::sync::Arc::new(JitModuleArena {
            module: Some(module),
            _interned_strings: interned_strings,
            _overflow_rc_masks: overflow_rc_masks,
        });
        Ok(Self {
            arena,
            func_ptrs,
            drop_registrations,
            compiled_fns,
            derived_parsers,
            record_runtime_fields,
        })
    }

    pub fn runtime_record_fields(&self, name: &str) -> Option<&[String]> {
        self.record_runtime_fields.get(name).map(|v| v.as_slice())
    }

    pub fn call_0(&self, name: &str) -> Result<i64, String> {
        perceus::clear_assert_failed();
        perceus::clear_runtime_error();
        let addr = *self
            .func_ptrs
            .get(name)
            .ok_or_else(|| format!("function `{}` not compiled", name))?;
        let _jit_guard = systems::enter_jit_owner(self.arena.clone());
        let exec_state = perceus::new_jit_exec();
        for &(tag, fn_addr, is_inout) in &self.drop_registrations {
            exec_state.register_drop(tag, fn_addr as i64, is_inout);
        }
        let _exec_guard = perceus::enter_jit_exec(exec_state.clone());
        let f: extern "C" fn() -> i64 = unsafe { std::mem::transmute(addr) };
        let res = f();
        if let Some(err) = exec_state.take_error().or_else(perceus::last_runtime_error) {
            return Err(err);
        }
        let failed = perceus::last_assert_failed();
        if failed != 0 {
            return Err(format!("assertion failed at line {}", failed));
        }
        Ok(res)
    }

    pub fn call_2(&self, name: &str, a: i64, b: i64) -> Result<i64, String> {
        perceus::clear_assert_failed();
        perceus::clear_runtime_error();
        let addr = *self
            .func_ptrs
            .get(name)
            .ok_or_else(|| format!("function `{}` not compiled", name))?;
        let _jit_guard = systems::enter_jit_owner(self.arena.clone());
        let exec_state = perceus::new_jit_exec();
        for &(tag, fn_addr, is_inout) in &self.drop_registrations {
            exec_state.register_drop(tag, fn_addr as i64, is_inout);
        }
        let _exec_guard = perceus::enter_jit_exec(exec_state.clone());
        let f: extern "C" fn(i64, i64) -> i64 = unsafe { std::mem::transmute(addr) };
        let res = f(a, b);
        if let Some(err) = exec_state.take_error().or_else(perceus::last_runtime_error) {
            return Err(err);
        }
        let failed = perceus::last_assert_failed();
        if failed != 0 {
            return Err(format!("assertion failed at line {}", failed));
        }
        Ok(res)
    }

    pub fn last_printed() -> i64 {
        perceus::last_printed()
    }
}

pub(super) fn declare_sig(
    module: &mut JITModule,
    name: &str,
    n_params: usize,
    has_ret: bool,
) -> Result<FuncId, String> {
    let mut sig = module.make_signature();
    for _ in 0..n_params {
        sig.params.push(AbiParam::new(types::I64));
    }
    if has_ret {
        sig.returns.push(AbiParam::new(types::I64));
    }
    module
        .declare_function(name, Linkage::Import, &sig)
        .map_err(|e| e.to_string())
}

pub(super) fn declare_runtime_funcs(module: &mut JITModule) -> Result<RtFuncs, String> {
    Ok(RtFuncs {
        assert_fail: declare_sig(module, "taut_rt_assert_fail", 1, false)?,
        rt_panic: declare_sig(module, "taut_rt_panic", 3, true)?,
        trace_push: declare_sig(module, "taut_trace_push", 3, false)?,
        trace_pop: declare_sig(module, "taut_trace_pop", 0, false)?,
        has_host_error: declare_sig(module, "taut_rt_has_host_error", 0, true)?,
        rc_alloc: declare_sig(module, "taut_rc_alloc", 2, true)?,
        rc_alloc_overflow: declare_sig(module, "taut_rc_alloc_overflow", 3, true)?,
        rc_set_rc_mask: declare_sig(module, "taut_rc_set_rc_mask", 2, false)?,
        rc_inc: declare_sig(module, "taut_rc_inc", 1, true)?,
        rc_dec: declare_sig(module, "taut_rc_dec", 1, false)?,
        rc_ensure_unique: declare_sig(module, "taut_rc_ensure_unique", 1, true)?,
        rc_get_field: declare_sig(module, "taut_rc_get_field", 2, true)?,
        rc_set_field: declare_sig(module, "taut_rc_set_field", 3, false)?,
        rc_set_field_raw: declare_sig(module, "taut_rc_set_field_raw", 3, false)?,
        rc_get_tag: declare_sig(module, "taut_rc_get_tag", 1, true)?,
        rc_get_len: declare_sig(module, "taut_rc_get_len", 1, true)?,
        text_new: declare_sig(module, "taut_text_new", 2, true)?,
        text_eq: declare_sig(module, "taut_text_eq", 2, true)?,
        str_concat: declare_sig(module, "taut_str_concat", 2, true)?,
        list_push: declare_sig(module, "taut_list_push", 2, true)?,
        list_filled: declare_sig(module, "taut_list_filled", 3, true)?,
        list_pop_shrink: declare_sig(module, "taut_list_pop_shrink", 1, true)?,
        async_frame_alloc: declare_sig(module, "taut_async_frame_alloc", 2, true)?,
        async_frame_alloc_overflow: declare_sig(module, "taut_async_frame_alloc_overflow", 3, true)?,
        async_yield_create: declare_sig(module, "taut_async_yield_create", 1, true)?,
        async_poll_frame: declare_sig(module, "taut_async_poll_frame", 1, true)?,
        async_block_on: declare_sig(module, "taut_async_block_on", 1, true)?,
        async_take_result: declare_sig(module, "taut_async_take_result", 1, true)?,
        async_wait_hint: declare_sig(module, "taut_async_wait_hint", 1, true)?,
        cstruct_alloc: declare_sig(module, "taut_cstruct_alloc", 1, true)?,
        cstruct_data_ptr: declare_sig(module, "taut_cstruct_data_ptr", 1, true)?,
        raw_memcpy: declare_sig(module, "taut_raw_memcpy", 3, true)?,
        volatile_read: declare_sig(module, "taut_volatile_read", 2, true)?,
        volatile_write: declare_sig(module, "taut_volatile_write", 3, true)?,
        f64_to_f16: declare_sig(module, "taut_f64_to_f16", 1, true)?,
        f16_to_f64: declare_sig(module, "taut_f16_to_f64", 1, true)?,
        f64_to_bf16: declare_sig(module, "taut_f64_to_bf16", 1, true)?,
        bf16_to_f64: declare_sig(module, "taut_bf16_to_f64", 1, true)?,
    })
}

pub(super) fn c_abi_clif_type(ty: &TypeExpr, aliases: &BTreeMap<String, TypeExpr>) -> Type {
    match resolve_alias_ty(ty, aliases) {
        TypeExpr::Named { name, .. } => match ScalarKind::from_name(&name) {
            Some(ScalarKind::I8 | ScalarKind::U8) => types::I8,
            Some(ScalarKind::I16 | ScalarKind::U16 | ScalarKind::F16 | ScalarKind::BF16) => types::I16,
            Some(ScalarKind::I32 | ScalarKind::U32) => types::I32,
            Some(ScalarKind::F32) => types::F32,
            Some(ScalarKind::F64) => types::F64,
            _ if name == "Bool" => types::I8,
            _ => types::I64,
        },
        _ => types::I64,
    }
}

#[derive(Debug, Clone)]
pub(super) enum JitCStructAbi {
    Direct(Vec<Type>),
    Indirect { size: usize, use_byval: bool },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum JitCAbiLeafKind {
    Int,
    F32,
    F64,
}

pub(super) fn jit_c_struct_layout_of_ty(
    ty: &TypeExpr,
    aliases: &BTreeMap<String, TypeExpr>,
    layout_engine: &LayoutEngine,
) -> Option<StructByteLayout> {
    match resolve_alias_ty(ty, aliases) {
        TypeExpr::Named { name, args, .. } if args.is_empty() => {
            layout_engine.struct_layout(&name)
        }
        _ => None,
    }
}

pub(super) fn jit_collect_c_abi_leaves(
    ty: &TypeExpr,
    base_off: usize,
    aliases: &BTreeMap<String, TypeExpr>,
    layout_engine: &LayoutEngine,
    out: &mut Vec<(usize, usize, JitCAbiLeafKind)>,
) {
    match resolve_alias_ty(ty, aliases) {
        TypeExpr::Named { name, args, .. } => {
            if args.is_empty() {
                if let Some(sub) = layout_engine.struct_layout(&name) {
                    for f in &sub.fields {
                        jit_collect_c_abi_leaves(&f.ty, base_off + f.byte_offset, aliases, layout_engine, out);
                    }
                    return;
                }
            }
            match ScalarKind::from_name(&name) {
                Some(ScalarKind::F32) => out.push((base_off, 4, JitCAbiLeafKind::F32)),
                Some(ScalarKind::F64) => out.push((base_off, 8, JitCAbiLeafKind::F64)),
                Some(sk) => out.push((base_off, sk.byte_size(), JitCAbiLeafKind::Int)),
                None => {
                    let sz = if name == "Bool" { 1 } else { 8 };
                    out.push((base_off, sz, JitCAbiLeafKind::Int));
                }
            }
        }
        TypeExpr::Array { elem, len, .. } => {
            let esz = layout_engine.size_and_align(&elem).0.max(1);
            for i in 0..len {
                jit_collect_c_abi_leaves(&elem, base_off + i * esz, aliases, layout_engine, out);
            }
        }
        _ => out.push((base_off, 8, JitCAbiLeafKind::Int)),
    }
}

pub(super) fn jit_classify_c_struct_abi(
    lay: &StructByteLayout,
    aliases: &BTreeMap<String, TypeExpr>,
    layout_engine: &LayoutEngine,
) -> JitCStructAbi {
    let sz = lay.size.max(1);
    let mut leaves = Vec::new();
    for f in &lay.fields {
        jit_collect_c_abi_leaves(&f.ty, f.byte_offset, aliases, layout_engine, &mut leaves);
    }
    if cfg!(target_arch = "aarch64") {
        if !lay.is_packed && !lay.is_union && !leaves.is_empty() && leaves.len() <= 4 {
            if leaves.iter().all(|&(_, _, k)| k == JitCAbiLeafKind::F32) && sz == leaves.len() * 4 {
                return JitCStructAbi::Direct(vec![types::F32; leaves.len()]);
            }
            if leaves.iter().all(|&(_, _, k)| k == JitCAbiLeafKind::F64) && sz == leaves.len() * 8 {
                return JitCStructAbi::Direct(vec![types::F64; leaves.len()]);
            }
        }
        if sz <= 1 {
            JitCStructAbi::Direct(vec![types::I8])
        } else if sz <= 2 {
            JitCStructAbi::Direct(vec![types::I16])
        } else if sz <= 4 {
            JitCStructAbi::Direct(vec![types::I32])
        } else if sz <= 8 {
            JitCStructAbi::Direct(vec![types::I64])
        } else if sz <= 16 {
            JitCStructAbi::Direct(vec![types::I64, types::I64])
        } else {
            JitCStructAbi::Indirect { size: sz, use_byval: false }
        }
    } else if cfg!(target_os = "windows") {
        match sz {
            1 => JitCStructAbi::Direct(vec![types::I8]),
            2 => JitCStructAbi::Direct(vec![types::I16]),
            4 => JitCStructAbi::Direct(vec![types::I32]),
            8 => JitCStructAbi::Direct(vec![types::I64]),
            _ => JitCStructAbi::Indirect { size: sz, use_byval: false },
        }
    } else {
        // SysV x86_64
        if sz > 16 || lay.is_packed {
            return JitCStructAbi::Indirect { size: sz, use_byval: true };
        }
        let classify_eb = |eb_idx: usize| -> Type {
            let start = eb_idx * 8;
            let end = sz.min(start + 8);
            let mut any_int = false;
            let mut f32_cnt = 0usize;
            let mut f64_cnt = 0usize;
            let mut max_end = start;
            for &(off, lsz, kind) in &leaves {
                let lend = off + lsz;
                if lend > start && off < end {
                    if lend.min(end) > max_end {
                        max_end = lend.min(end);
                    }
                    match kind {
                        JitCAbiLeafKind::Int => any_int = true,
                        JitCAbiLeafKind::F32 => f32_cnt += 1,
                        JitCAbiLeafKind::F64 => f64_cnt += 1,
                    }
                }
            }
            if !any_int && (f32_cnt > 0 || f64_cnt > 0) {
                if f64_cnt > 0 || f32_cnt >= 2 {
                    types::F64
                } else {
                    types::F32
                }
            } else {
                let span = max_end.saturating_sub(start).max(1);
                if span <= 1 {
                    types::I8
                } else if span <= 2 {
                    types::I16
                } else if span <= 4 {
                    types::I32
                } else {
                    types::I64
                }
            }
        };
        let eb0 = classify_eb(0);
        if sz <= 8 {
            JitCStructAbi::Direct(vec![eb0])
        } else {
            let eb1 = classify_eb(1);
            JitCStructAbi::Direct(vec![eb0, eb1])
        }
    }
}

pub(super) fn declare_core_syscalls(
    module: &mut JITModule,
    str_concat_id: FuncId,
    raw_memcpy_id: FuncId,
    func_ids: &mut BTreeMap<String, FuncId>,
    fn_metas: &mut BTreeMap<String, FnMeta>,
) -> Result<(), String> {
    for spec in CORE_SYSCALLS {
        let fid = if spec.c_symbol == "taut_str_concat" {
            str_concat_id
        } else if spec.c_symbol == "taut_raw_memcpy" {
            raw_memcpy_id
        } else {
            declare_sig(module, spec.c_symbol, spec.arity, true)?
        };
        func_ids.insert(spec.taut_name.to_string(), fid);
        fn_metas.insert(
            spec.taut_name.to_string(),
            FnMeta {
                params_inout: vec![false; spec.arity],
                param_tys: vec![named_ty("Any"); spec.arity],
                ret_ty: Some(parse_syscall_ret_ty(spec.ret_ty)),
                returns_rc: spec.returns_rc,
            },
        );
    }
    Ok(())
}


impl<'a, 'b> FnLower<'a, 'b> {
    pub(super) fn save_lexical(&self) -> SavedLexical {
        SavedLexical {
            vars: self.vars.clone(),
            var_types: self.var_types.clone(),
            owned_rc_vars: self.owned_rc_vars.clone(),
            borrowed_rc_vars: self.borrowed_rc_vars.clone(),
        }
    }

    pub(super) fn restore_lexical(&mut self, saved: SavedLexical) {
        self.vars = saved.vars;
        self.var_types = saved.var_types;
        self.owned_rc_vars = saved.owned_rc_vars;
        self.borrowed_rc_vars = saved.borrowed_rc_vars;
    }

    pub(super) fn declare_fresh_var(&mut self, name: &str, ty: Type) -> Variable {
        let v = self.builder.declare_var(ty);
        self.vars.insert(name.to_string(), v);
        v
    }

    pub(super) fn call_rt_0(&mut self, id: FuncId) -> Value {
        let callee = self.module.declare_func_in_func(id, self.builder.func);
        let call = self.builder.ins().call(callee, &[]);
        self.builder.inst_results(call)[0]
    }

    pub(super) fn call_rt_0_void(&mut self, id: FuncId) {
        let callee = self.module.declare_func_in_func(id, self.builder.func);
        self.builder.ins().call(callee, &[]);
    }

    pub(super) fn call_rt_3(&mut self, id: FuncId, a: Value, b: Value, c: Value) -> Value {
        let callee = self.module.declare_func_in_func(id, self.builder.func);
        let call = self.builder.ins().call(callee, &[a, b, c]);
        self.builder.inst_results(call)[0]
    }

    pub(super) fn call_rt_3_vals_void(&mut self, id: FuncId, a: Value, b: Value, c: Value) {
        let callee = self.module.declare_func_in_func(id, self.builder.func);
        self.builder.ins().call(callee, &[a, b, c]);
    }

    pub(super) fn intern_cstr_ptr(&mut self, s: &str) -> Value {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        let boxed = bytes.into_boxed_slice();
        let ptr = boxed.as_ptr() as usize as i64;
        self.interned_strings.push(boxed);
        self.builder.ins().iconst(types::I64, ptr)
    }

    pub(super) fn source_file_for_span(&self, span: Span) -> &str {
        self.source_files
            .get(span.file_id as usize)
            .map(|s| s.as_str())
            .unwrap_or("<input>")
    }

    pub(super) fn emit_trace_push(&mut self, fn_name: &str, span: Span) {
        let fn_ptr = self.intern_cstr_ptr(fn_name);
        let file = self.source_file_for_span(span).to_string();
        let file_ptr = self.intern_cstr_ptr(&file);
        let line_v = self.builder.ins().iconst(types::I64, span.line as i64);
        self.call_rt_3_vals_void(self.rt.trace_push, fn_ptr, file_ptr, line_v);
    }

    pub(super) fn call_rt_1(&mut self, id: FuncId, a: Value) -> Value {
        let callee = self.module.declare_func_in_func(id, self.builder.func);
        let call = self.builder.ins().call(callee, &[a]);
        self.builder.inst_results(call)[0]
    }

    pub(super) fn call_rt_1_void(&mut self, id: FuncId, a: Value) {
        let callee = self.module.declare_func_in_func(id, self.builder.func);
        self.builder.ins().call(callee, &[a]);
    }

    pub(super) fn call_rt_2(&mut self, id: FuncId, a: i64, b: i64) -> Value {
        let va = self.builder.ins().iconst(types::I64, a);
        let vb = self.builder.ins().iconst(types::I64, b);
        self.call_rt_2_vals(id, va, vb)
    }

    pub(super) fn call_rt_2_vals(&mut self, id: FuncId, va: Value, vb: Value) -> Value {
        let callee = self.module.declare_func_in_func(id, self.builder.func);
        let call = self.builder.ins().call(callee, &[va, vb]);
        self.builder.inst_results(call)[0]
    }

    pub(super) fn call_rt_2_void(&mut self, id: FuncId, va: Value, vb: Value) {
        let callee = self.module.declare_func_in_func(id, self.builder.func);
        self.builder.ins().call(callee, &[va, vb]);
    }

    pub(super) fn call_rt_3_void(&mut self, id: FuncId, obj: Value, idx: i64, val: Value) {
        let vidx = self.builder.ins().iconst(types::I64, idx);
        let callee = self.module.declare_func_in_func(id, self.builder.func);
        self.builder.ins().call(callee, &[obj, vidx, val]);
    }

    pub(super) fn flush_temps(&mut self, temps: &[Value]) {
        for &v in temps.iter().rev() {
            self.call_rt_1_void(self.rt.rc_dec, v);
        }
    }

    pub(super) fn emit_cleanup_scopes_from(&mut self, from_depth: usize, skip_var: Option<Variable>) {
        let scopes: Vec<Vec<(String, Variable)>> = self.rc_scopes[from_depth..].to_vec();
        for scope in scopes.iter().rev() {
            for (_, var) in scope.iter().rev() {
                if skip_var == Some(*var) {
                    continue;
                }
                let handle = self.builder.use_var(*var);
                self.call_rt_1_void(self.rt.rc_dec, handle);
            }
        }
    }

    pub(super) fn emit_cleanup_temp_scopes_from(&mut self, from_depth: usize) {
        let scopes: Vec<Vec<Value>> = self.temp_rc_scopes[from_depth..].to_vec();
        for scope in scopes.iter().rev() {
            for &val in scope.iter().rev() {
                self.call_rt_1_void(self.rt.rc_dec, val);
            }
        }
    }

    /// Immediately unwinds out of the current JIT frame (cleaning up all live RC temps and locals
    /// so `live_objects == 0`) whenever a host runtime error (e.g. `tg_host_unsupported`) has been
    /// recorded on this thread or any worker thread sharing this invocation's `JitExecState`.
    pub(super) fn emit_check_host_error_abort(&mut self, ret: Value, ret_is_rc: bool) {
        if !self.check_host_errors {
            return;
        }
        let has_err = self.call_rt_0(self.rt.has_host_error);
        let zero = self.builder.ins().iconst(types::I64, 0);
        let is_err = self.builder.ins().icmp(IntCC::NotEqual, has_err, zero);
        let abort_blk = self.builder.create_block();
        let ok_blk = self.builder.create_block();
        self.builder.ins().brif(is_err, abort_blk, &[], ok_blk, &[]);
        self.builder.switch_to_block(abort_blk);
        self.builder.seal_block(abort_blk);
        if ret_is_rc {
            self.call_rt_1_void(self.rt.rc_dec, ret);
        }
        self.emit_cleanup_temp_scopes_from(0);
        self.emit_cleanup_scopes_from(0, None);
        if self.trace_active {
            self.call_rt_0_void(self.rt.trace_pop);
        }
        let ret_zero = self.builder.ins().iconst(types::I64, 0);
        self.builder.ins().return_(&[ret_zero]);
        self.builder.switch_to_block(ok_blk);
        self.builder.seal_block(ok_blk);
    }

    pub(super) fn find_owned_var_in_scopes(&self, var: Variable, from_depth: usize) -> bool {
        self.rc_scopes[from_depth..]
            .iter()
            .any(|sc| sc.iter().any(|(_, v)| *v == var))
    }

    pub(super) fn type_is_rc(&self, ty: &TypeExpr) -> bool {
        is_rc_type_expr(ty, self.alias_bases, self.record_names, self.enum_names)
    }

    pub(super) fn list_elem_ty(&self, ty: &TypeExpr) -> Option<TypeExpr> {
        let resolved = resolve_alias_ty(ty, self.alias_bases);
        match resolved {
            TypeExpr::Array { elem, .. } => Some(*elem),
            TypeExpr::Named { name, args, .. } if name == "List" && !args.is_empty() => {
                Some(args[0].clone())
            }
            _ => None,
        }
    }

    /// If `ty` is a fixed-size array `[T; N]`, returns `(elem_ty, len, elem_byte_stride, elem_is_rc)`.
    pub(super) fn array_layout(&self, ty: &TypeExpr) -> Option<(TypeExpr, usize, usize, bool)> {
        if let TypeExpr::Array { elem, len, .. } = resolve_alias_ty(ty, self.alias_bases) {
            let is_rc = self.type_is_rc(&elem) && !self.is_c_value_type(&elem);
            let stride = if is_rc {
                8
            } else {
                self.layout_engine.size_and_align(&elem).0.max(1)
            };
            return Some((*elem, len, stride, is_rc));
        }
        None
    }

    /// True if `ty` is a C-layout struct, union, or non-RC fixed array stored inline as raw bytes.
    pub(super) fn is_c_value_type(&self, ty: &TypeExpr) -> bool {
        match resolve_alias_ty(ty, self.alias_bases) {
            TypeExpr::Named { name, .. } => self
                .records
                .get(&name)
                .is_some_and(|r| r.c_layout.is_some()),
            TypeExpr::Array { elem, .. } => !self.type_is_rc(&elem) || self.is_c_value_type(&elem),
            _ => false,
        }
    }

    pub(super) fn ptr_pointee_ty(&self, ty: &TypeExpr) -> Option<TypeExpr> {
        if let TypeExpr::Named { name, args, .. } = resolve_alias_ty(ty, self.alias_bases) {
            if (name == "Ptr" || name == "MutPtr") && !args.is_empty() {
                return Some(args[0].clone());
            }
            if name == "CStr" {
                return Some(named_ty("UInt8"));
            }
        }
        None
    }

    pub(super) fn scalar_kind_of_expr(&self, expr: &Expr) -> Option<ScalarKind> {
        let ty = self.infer_expr_type(expr);
        if let Some(sk) = scalar_kind_of_ty(&ty, self.alias_bases) {
            return Some(sk);
        }
        match &expr.kind {
            ExprKind::Float(_) => Some(ScalarKind::F64),
            ExprKind::Cast { ty, .. } => scalar_kind_of_ty(ty, self.alias_bases),
            ExprKind::TryCast { .. } => None,
            ExprKind::Unary { op: UnOp::Neg | UnOp::BitNot, expr: inner } => {
                self.scalar_kind_of_expr(inner)
            }
            ExprKind::Binary { op, left, right }
                if matches!(
                    op,
                    BinOp::Add
                        | BinOp::Sub
                        | BinOp::Mul
                        | BinOp::Div
                        | BinOp::Mod
                        | BinOp::BitAnd
                        | BinOp::BitOr
                        | BinOp::BitXor
                        | BinOp::Shl
                        | BinOp::Shr
                ) =>
            {
                let lk = self.scalar_kind_of_expr(left);
                let rk = self.scalar_kind_of_expr(right);
                match (lk, rk) {
                    (Some(ScalarKind::I64), Some(k)) if k != ScalarKind::I64 && matches!(left.kind, ExprKind::Int(_)) => Some(k),
                    (Some(k), _) => Some(k),
                    (None, k) => k,
                }
            }
            _ => None,
        }
    }

    pub(super) fn normalize_scalar(&mut self, val: Value, kind: ScalarKind) -> Value {
        match kind {
            ScalarKind::I8 => {
                let t = self.builder.ins().ireduce(types::I8, val);
                self.builder.ins().sextend(types::I64, t)
            }
            ScalarKind::U8 => {
                let t = self.builder.ins().ireduce(types::I8, val);
                self.builder.ins().uextend(types::I64, t)
            }
            ScalarKind::I16 => {
                let t = self.builder.ins().ireduce(types::I16, val);
                self.builder.ins().sextend(types::I64, t)
            }
            ScalarKind::U16 => {
                let t = self.builder.ins().ireduce(types::I16, val);
                self.builder.ins().uextend(types::I64, t)
            }
            ScalarKind::I32 => {
                let t = self.builder.ins().ireduce(types::I32, val);
                self.builder.ins().sextend(types::I64, t)
            }
            ScalarKind::U32 => {
                let t = self.builder.ins().ireduce(types::I32, val);
                self.builder.ins().uextend(types::I64, t)
            }
            ScalarKind::I64 | ScalarKind::U64 | ScalarKind::F16 | ScalarKind::BF16 | ScalarKind::F32 | ScalarKind::F64 => val,
        }
    }

    pub(super) fn emit_mem_load(
        &mut self,
        base_ptr: Value,
        byte_off: i32,
        ty: &TypeExpr,
        volatile: bool,
    ) -> Result<Value, String> {
        let resolved = resolve_alias_ty(ty, self.alias_bases);
        if self.is_c_value_type(&resolved) {
            let (sz, _) = self.layout_engine.size_and_align(&resolved);
            let sz_v = self.builder.ins().iconst(types::I64, sz as i64);
            let obj = self.call_rt_1(self.rt.cstruct_alloc, sz_v);
            let dst = self.call_rt_1(self.rt.cstruct_data_ptr, obj);
            let src = if byte_off == 0 {
                base_ptr
            } else {
                let ov = self.builder.ins().iconst(types::I64, byte_off as i64);
                self.builder.ins().iadd(base_ptr, ov)
            };
            let fref = self.module.declare_func_in_func(self.rt.raw_memcpy, self.builder.func);
            self.builder.ins().call(fref, &[dst, src, sz_v]);
            return Ok(obj);
        }
        let sk = scalar_kind_of_ty(&resolved, self.alias_bases);
        if volatile {
            let ptr = if byte_off == 0 {
                base_ptr
            } else {
                let ov = self.builder.ins().iconst(types::I64, byte_off as i64);
                self.builder.ins().iadd(base_ptr, ov)
            };
            let ws: i64 = match sk {
                Some(ScalarKind::I8) => -1,
                Some(ScalarKind::U8) => 1,
                Some(ScalarKind::I16) => -2,
                Some(ScalarKind::U16 | ScalarKind::F16 | ScalarKind::BF16) => 2,
                Some(ScalarKind::I32) => -4,
                Some(ScalarKind::U32 | ScalarKind::F32) => 4,
                None if matches!(&resolved, TypeExpr::Named { name, .. } if name == "Bool") => 1,
                _ => 8,
            };
            let wv = self.builder.ins().iconst(types::I64, ws);
            return Ok(self.call_rt_2_vals(self.rt.volatile_read, ptr, wv));
        }
        let flags = MemFlags::new();
        let val = match sk {
            Some(ScalarKind::I8) => {
                let v = self.builder.ins().load(types::I8, flags, base_ptr, byte_off);
                self.builder.ins().sextend(types::I64, v)
            }
            Some(ScalarKind::U8) => {
                let v = self.builder.ins().load(types::I8, flags, base_ptr, byte_off);
                self.builder.ins().uextend(types::I64, v)
            }
            Some(ScalarKind::I16) => {
                let v = self.builder.ins().load(types::I16, flags, base_ptr, byte_off);
                self.builder.ins().sextend(types::I64, v)
            }
            Some(ScalarKind::U16 | ScalarKind::F16 | ScalarKind::BF16) => {
                let v = self.builder.ins().load(types::I16, flags, base_ptr, byte_off);
                self.builder.ins().uextend(types::I64, v)
            }
            Some(ScalarKind::I32) => {
                let v = self.builder.ins().load(types::I32, flags, base_ptr, byte_off);
                self.builder.ins().sextend(types::I64, v)
            }
            Some(ScalarKind::U32 | ScalarKind::F32) => {
                let v = self.builder.ins().load(types::I32, flags, base_ptr, byte_off);
                self.builder.ins().uextend(types::I64, v)
            }
            None if matches!(&resolved, TypeExpr::Named { name, .. } if name == "Bool") => {
                let v = self.builder.ins().load(types::I8, flags, base_ptr, byte_off);
                self.builder.ins().uextend(types::I64, v)
            }
            _ => self.builder.ins().load(types::I64, flags, base_ptr, byte_off),
        };
        Ok(val)
    }

    pub(super) fn emit_mem_store(
        &mut self,
        base_ptr: Value,
        byte_off: i32,
        val: Value,
        ty: &TypeExpr,
        volatile: bool,
    ) -> Result<(), String> {
        let resolved = resolve_alias_ty(ty, self.alias_bases);
        if self.is_c_value_type(&resolved) {
            let (sz, _) = self.layout_engine.size_and_align(&resolved);
            let sz_v = self.builder.ins().iconst(types::I64, sz as i64);
            let src = self.call_rt_1(self.rt.cstruct_data_ptr, val);
            let dst = if byte_off == 0 {
                base_ptr
            } else {
                let ov = self.builder.ins().iconst(types::I64, byte_off as i64);
                self.builder.ins().iadd(base_ptr, ov)
            };
            let fref = self.module.declare_func_in_func(self.rt.raw_memcpy, self.builder.func);
            self.builder.ins().call(fref, &[dst, src, sz_v]);
            return Ok(());
        }
        let sk = scalar_kind_of_ty(&resolved, self.alias_bases);
        if volatile {
            let ptr = if byte_off == 0 {
                base_ptr
            } else {
                let ov = self.builder.ins().iconst(types::I64, byte_off as i64);
                self.builder.ins().iadd(base_ptr, ov)
            };
            let w: i64 = match sk {
                Some(ScalarKind::I8 | ScalarKind::U8) => 1,
                Some(ScalarKind::I16 | ScalarKind::U16 | ScalarKind::F16 | ScalarKind::BF16) => 2,
                Some(ScalarKind::I32 | ScalarKind::U32 | ScalarKind::F32) => 4,
                None if matches!(&resolved, TypeExpr::Named { name, .. } if name == "Bool") => 1,
                _ => 8,
            };
            let wv = self.builder.ins().iconst(types::I64, w);
            let fref = self.module.declare_func_in_func(self.rt.volatile_write, self.builder.func);
            self.builder.ins().call(fref, &[ptr, val, wv]);
            return Ok(());
        }
        let flags = MemFlags::new();
        match sk {
            Some(ScalarKind::I8 | ScalarKind::U8) => {
                let t = self.builder.ins().ireduce(types::I8, val);
                self.builder.ins().store(flags, t, base_ptr, byte_off);
            }
            Some(ScalarKind::I16 | ScalarKind::U16 | ScalarKind::F16 | ScalarKind::BF16) => {
                let t = self.builder.ins().ireduce(types::I16, val);
                self.builder.ins().store(flags, t, base_ptr, byte_off);
            }
            Some(ScalarKind::I32 | ScalarKind::U32 | ScalarKind::F32) => {
                let t = self.builder.ins().ireduce(types::I32, val);
                self.builder.ins().store(flags, t, base_ptr, byte_off);
            }
            None if matches!(&resolved, TypeExpr::Named { name, .. } if name == "Bool") => {
                let t = self.builder.ins().ireduce(types::I8, val);
                self.builder.ins().store(flags, t, base_ptr, byte_off);
            }
            _ => {
                self.builder.ins().store(flags, val, base_ptr, byte_off);
            }
        }
        Ok(())
    }

    pub(super) fn emit_cast(&mut self, val: Value, src_ty: &TypeExpr, dst_ty: &TypeExpr) -> Value {
        let src_base = resolve_alias_ty(src_ty, self.alias_bases);
        let dst_base = resolve_alias_ty(dst_ty, self.alias_bases);
        let src_sk = scalar_kind_of_ty(&src_base, self.alias_bases);
        let dst_sk = scalar_kind_of_ty(&dst_base, self.alias_bases);

        if matches!(&dst_base, TypeExpr::Named { name, .. } if name == "Bool") {
            let zero = self.builder.ins().iconst(types::I64, 0);
            let ne = self.builder.ins().icmp(IntCC::NotEqual, val, zero);
            return self.builder.ins().uextend(types::I64, ne);
        }

        match (src_sk, dst_sk) {
            (Some(ScalarKind::F16), Some(ScalarKind::F16))
            | (Some(ScalarKind::BF16), Some(ScalarKind::BF16)) => val,
            (Some(ScalarKind::F16), Some(ScalarKind::F64)) => {
                self.call_rt_1(self.rt.f16_to_f64, val)
            }
            (Some(ScalarKind::BF16), Some(ScalarKind::F64)) => {
                self.call_rt_1(self.rt.bf16_to_f64, val)
            }
            (Some(ScalarKind::F64), Some(ScalarKind::F16)) => {
                self.call_rt_1(self.rt.f64_to_f16, val)
            }
            (Some(ScalarKind::F64), Some(ScalarKind::BF16)) => {
                self.call_rt_1(self.rt.f64_to_bf16, val)
            }
            (Some(ScalarKind::F16), Some(ScalarKind::F32)) => {
                let d64 = self.call_rt_1(self.rt.f16_to_f64, val);
                let f64v = self.builder.ins().bitcast(types::F64, MemFlags::new(), d64);
                let f32v = self.builder.ins().fdemote(types::F32, f64v);
                let i32v = self.builder.ins().bitcast(types::I32, MemFlags::new(), f32v);
                self.builder.ins().uextend(types::I64, i32v)
            }
            (Some(ScalarKind::BF16), Some(ScalarKind::F32)) => {
                let d64 = self.call_rt_1(self.rt.bf16_to_f64, val);
                let f64v = self.builder.ins().bitcast(types::F64, MemFlags::new(), d64);
                let f32v = self.builder.ins().fdemote(types::F32, f64v);
                let i32v = self.builder.ins().bitcast(types::I32, MemFlags::new(), f32v);
                self.builder.ins().uextend(types::I64, i32v)
            }
            (Some(ScalarKind::F32), Some(ScalarKind::F16)) => {
                let i32v = self.builder.ins().ireduce(types::I32, val);
                let f32v = self.builder.ins().bitcast(types::F32, MemFlags::new(), i32v);
                let f64v = self.builder.ins().fpromote(types::F64, f32v);
                let d64 = self.builder.ins().bitcast(types::I64, MemFlags::new(), f64v);
                self.call_rt_1(self.rt.f64_to_f16, d64)
            }
            (Some(ScalarKind::F32), Some(ScalarKind::BF16)) => {
                let i32v = self.builder.ins().ireduce(types::I32, val);
                let f32v = self.builder.ins().bitcast(types::F32, MemFlags::new(), i32v);
                let f64v = self.builder.ins().fpromote(types::F64, f32v);
                let d64 = self.builder.ins().bitcast(types::I64, MemFlags::new(), f64v);
                self.call_rt_1(self.rt.f64_to_bf16, d64)
            }
            (Some(ScalarKind::F16), Some(ScalarKind::BF16)) => {
                let d64 = self.call_rt_1(self.rt.f16_to_f64, val);
                self.call_rt_1(self.rt.f64_to_bf16, d64)
            }
            (Some(ScalarKind::BF16), Some(ScalarKind::F16)) => {
                let d64 = self.call_rt_1(self.rt.bf16_to_f64, val);
                self.call_rt_1(self.rt.f64_to_f16, d64)
            }
            (Some(ScalarKind::F16), Some(dk)) if dk.is_int() => {
                let d64 = self.call_rt_1(self.rt.f16_to_f64, val);
                let f64v = self.builder.ins().bitcast(types::F64, MemFlags::new(), d64);
                let iv = if dk.is_unsigned() {
                    self.builder.ins().fcvt_to_uint_sat(types::I64, f64v)
                } else {
                    self.builder.ins().fcvt_to_sint_sat(types::I64, f64v)
                };
                self.normalize_scalar(iv, dk)
            }
            (Some(ScalarKind::BF16), Some(dk)) if dk.is_int() => {
                let d64 = self.call_rt_1(self.rt.bf16_to_f64, val);
                let f64v = self.builder.ins().bitcast(types::F64, MemFlags::new(), d64);
                let iv = if dk.is_unsigned() {
                    self.builder.ins().fcvt_to_uint_sat(types::I64, f64v)
                } else {
                    self.builder.ins().fcvt_to_sint_sat(types::I64, f64v)
                };
                self.normalize_scalar(iv, dk)
            }
            (sk, Some(ScalarKind::F16)) if sk != Some(ScalarKind::F16) => {
                let f64v = if sk.is_some_and(|k| k.is_unsigned()) {
                    self.builder.ins().fcvt_from_uint(types::F64, val)
                } else {
                    self.builder.ins().fcvt_from_sint(types::F64, val)
                };
                let d64 = self.builder.ins().bitcast(types::I64, MemFlags::new(), f64v);
                self.call_rt_1(self.rt.f64_to_f16, d64)
            }
            (sk, Some(ScalarKind::BF16)) if sk != Some(ScalarKind::BF16) => {
                let f64v = if sk.is_some_and(|k| k.is_unsigned()) {
                    self.builder.ins().fcvt_from_uint(types::F64, val)
                } else {
                    self.builder.ins().fcvt_from_sint(types::F64, val)
                };
                let d64 = self.builder.ins().bitcast(types::I64, MemFlags::new(), f64v);
                self.call_rt_1(self.rt.f64_to_bf16, d64)
            }
            (Some(ScalarKind::F64), Some(ScalarKind::F32)) => {
                let f64v = self.builder.ins().bitcast(types::F64, MemFlags::new(), val);
                let f32v = self.builder.ins().fdemote(types::F32, f64v);
                let i32v = self.builder.ins().bitcast(types::I32, MemFlags::new(), f32v);
                self.builder.ins().uextend(types::I64, i32v)
            }
            (Some(ScalarKind::F32), Some(ScalarKind::F64)) => {
                let i32v = self.builder.ins().ireduce(types::I32, val);
                let f32v = self.builder.ins().bitcast(types::F32, MemFlags::new(), i32v);
                let f64v = self.builder.ins().fpromote(types::F64, f32v);
                self.builder.ins().bitcast(types::I64, MemFlags::new(), f64v)
            }
            (Some(ScalarKind::F64), Some(dk)) if dk.is_int() => {
                let f64v = self.builder.ins().bitcast(types::F64, MemFlags::new(), val);
                let iv = if dk.is_unsigned() {
                    self.builder.ins().fcvt_to_uint_sat(types::I64, f64v)
                } else {
                    self.builder.ins().fcvt_to_sint_sat(types::I64, f64v)
                };
                self.normalize_scalar(iv, dk)
            }
            (Some(ScalarKind::F32), Some(dk)) if dk.is_int() => {
                let i32v = self.builder.ins().ireduce(types::I32, val);
                let f32v = self.builder.ins().bitcast(types::F32, MemFlags::new(), i32v);
                let iv = if dk.is_unsigned() {
                    self.builder.ins().fcvt_to_uint_sat(types::I64, f32v)
                } else {
                    self.builder.ins().fcvt_to_sint_sat(types::I64, f32v)
                };
                self.normalize_scalar(iv, dk)
            }
            (sk, Some(ScalarKind::F64)) if sk != Some(ScalarKind::F64) => {
                let f64v = if sk.is_some_and(|k| k.is_unsigned()) {
                    self.builder.ins().fcvt_from_uint(types::F64, val)
                } else {
                    self.builder.ins().fcvt_from_sint(types::F64, val)
                };
                self.builder.ins().bitcast(types::I64, MemFlags::new(), f64v)
            }
            (sk, Some(ScalarKind::F32)) if sk != Some(ScalarKind::F32) => {
                let f32v = if sk.is_some_and(|k| k.is_unsigned()) {
                    self.builder.ins().fcvt_from_uint(types::F32, val)
                } else {
                    self.builder.ins().fcvt_from_sint(types::F32, val)
                };
                let i32v = self.builder.ins().bitcast(types::I32, MemFlags::new(), f32v);
                self.builder.ins().uextend(types::I64, i32v)
            }
            (_, Some(dk)) => self.normalize_scalar(val, dk),
            _ => val,
        }
    }

    pub(super) fn emit_extern_c_call(
        &mut self,
        ef: &ExternFnDecl,
        fid: FuncId,
        args: &[CallArg],
    ) -> Result<Value, String> {
        let tscope = self.temp_rc_scopes.len();
        self.temp_rc_scopes.push(Vec::new());

        let ret_cstruct = ef
            .ret_ty
            .as_ref()
            .and_then(|rt| jit_c_struct_layout_of_ty(rt, self.alias_bases, self.layout_engine));
        let ret_abi = ret_cstruct
            .as_ref()
            .map(|lay| jit_classify_c_struct_abi(lay, self.alias_bases, self.layout_engine));

        let mut c_args = Vec::with_capacity(args.len() + 2);
        let mut sret_obj: Option<Value> = None;
        if let (Some(rlay), Some(JitCStructAbi::Indirect { .. })) = (&ret_cstruct, &ret_abi) {
            let sz_v = self.builder.ins().iconst(types::I64, rlay.size.max(1) as i64);
            let out_obj = self.call_rt_1(self.rt.cstruct_alloc, sz_v);
            let out_ptr = self.call_rt_1(self.rt.cstruct_data_ptr, out_obj);
            c_args.push(out_ptr);
            sret_obj = Some(out_obj);
        }

        for (i, a) in args.iter().enumerate() {
            let mut atemps = Vec::new();
            let raw = self.lower_expr_borrowed(&a.value, &mut atemps)?;
            if self.terminated {
                self.temp_rc_scopes.pop();
                return Ok(raw);
            }
            self.temp_rc_scopes[tscope].extend(atemps);
            let pty = ef.params.get(i).map(|p| &p.ty);
            if let Some(pt) = pty {
                if let Some(play) = jit_c_struct_layout_of_ty(pt, self.alias_bases, self.layout_engine) {
                    let src_ptr = self.call_rt_1(self.rt.cstruct_data_ptr, raw);
                    let sz = play.size.max(1);
                    let padded = ((sz + 7) & !7).max(16) as u32;
                    let slot = self.builder.create_sized_stack_slot(StackSlotData::new(
                        StackSlotKind::ExplicitSlot,
                        padded,
                        3,
                    ));
                    let slot_addr = self.builder.ins().stack_addr(types::I64, slot, 0);
                    let zero64 = self.builder.ins().iconst(types::I64, 0);
                    let mut zoff = 0i32;
                    while (zoff as u32) < padded {
                        self.builder.ins().stack_store(zero64, slot, zoff);
                        zoff += 8;
                    }
                    let sz_v = self.builder.ins().iconst(types::I64, sz as i64);
                    let _ = self.call_rt_3(self.rt.raw_memcpy, slot_addr, src_ptr, sz_v);
                    match jit_classify_c_struct_abi(&play, self.alias_bases, self.layout_engine) {
                        JitCStructAbi::Direct(ref ptys) => {
                            let mut off = 0i32;
                            for &cty in ptys {
                                let v = self.builder.ins().stack_load(cty, slot, off);
                                c_args.push(v);
                                off += cty.bytes() as i32;
                            }
                        }
                        JitCStructAbi::Indirect { .. } => {
                            c_args.push(slot_addr);
                        }
                    }
                    continue;
                }
                let pb = resolve_alias_ty(pt, self.alias_bases);
                let cval = match scalar_kind_of_ty(&pb, self.alias_bases) {
                    Some(ScalarKind::I8 | ScalarKind::U8) => self.builder.ins().ireduce(types::I8, raw),
                    Some(ScalarKind::I16 | ScalarKind::U16 | ScalarKind::F16 | ScalarKind::BF16) => self.builder.ins().ireduce(types::I16, raw),
                    Some(ScalarKind::I32 | ScalarKind::U32) => self.builder.ins().ireduce(types::I32, raw),
                    Some(ScalarKind::F32) => {
                        let i32v = self.builder.ins().ireduce(types::I32, raw);
                        self.builder.ins().bitcast(types::F32, MemFlags::new(), i32v)
                    }
                    Some(ScalarKind::F64) => self.builder.ins().bitcast(types::F64, MemFlags::new(), raw),
                    _ if matches!(&pb, TypeExpr::Named { name, .. } if name == "Bool") => {
                        self.builder.ins().ireduce(types::I8, raw)
                    }
                    _ => raw,
                };
                c_args.push(cval);
            } else {
                c_args.push(raw);
            }
        }
        let temps = self.temp_rc_scopes.pop().unwrap();
        let callee = self.module.declare_func_in_func(fid, self.builder.func);
        let call = self.builder.ins().call(callee, &c_args);
        let results = self.builder.inst_results(call).to_vec();
        self.flush_temps(&temps);

        if let Some(out_obj) = sret_obj {
            return Ok(out_obj);
        }
        if let (Some(rlay), Some(JitCStructAbi::Direct(rtys))) = (&ret_cstruct, &ret_abi) {
            let sz = rlay.size.max(1);
            let padded = ((sz + 7) & !7).max(16) as u32;
            let slot = self.builder.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                padded,
                3,
            ));
            let mut off = 0i32;
            for (idx, &cty) in rtys.iter().enumerate() {
                if let Some(&rv) = results.get(idx) {
                    self.builder.ins().stack_store(rv, slot, off);
                }
                off += cty.bytes() as i32;
            }
            let sz_v = self.builder.ins().iconst(types::I64, sz as i64);
            let out_obj = self.call_rt_1(self.rt.cstruct_alloc, sz_v);
            let dst_ptr = self.call_rt_1(self.rt.cstruct_data_ptr, out_obj);
            let slot_addr = self.builder.ins().stack_addr(types::I64, slot, 0);
            let _ = self.call_rt_3(self.rt.raw_memcpy, dst_ptr, slot_addr, sz_v);
            return Ok(out_obj);
        }

        if let (Some(&rval), Some(rt)) = (results.first(), &ef.ret_ty) {
            let rb = resolve_alias_ty(rt, self.alias_bases);
            let out = match scalar_kind_of_ty(&rb, self.alias_bases) {
                Some(ScalarKind::I8 | ScalarKind::I16 | ScalarKind::I32) => {
                    self.builder.ins().sextend(types::I64, rval)
                }
                Some(ScalarKind::U8 | ScalarKind::U16 | ScalarKind::U32 | ScalarKind::F16 | ScalarKind::BF16) => {
                    self.builder.ins().uextend(types::I64, rval)
                }
                Some(ScalarKind::F32) => {
                    let i32v = self.builder.ins().bitcast(types::I32, MemFlags::new(), rval);
                    self.builder.ins().uextend(types::I64, i32v)
                }
                Some(ScalarKind::F64) => self.builder.ins().bitcast(types::I64, MemFlags::new(), rval),
                _ if matches!(&rb, TypeExpr::Named { name, .. } if name == "Bool") => {
                    self.builder.ins().uextend(types::I64, rval)
                }
                _ => rval,
            };
            Ok(out)
        } else {
            Ok(self.builder.ins().iconst(types::I64, 0))
        }
    }

    pub(super) fn infer_expr_type(&self, expr: &Expr) -> TypeExpr {
        self.infer_expr_type_with(expr, &BTreeMap::new())
    }

    pub(super) fn infer_expr_type_with(&self, expr: &Expr, extra_vars: &BTreeMap<String, TypeExpr>) -> TypeExpr {
        match &expr.kind {
            ExprKind::Int(_) => named_ty("Int"),
            ExprKind::Float(_) => named_ty("Float"),
            ExprKind::Bool(_) => named_ty("Bool"),
            ExprKind::Str(_) => named_ty("Text"),
            ExprKind::Ident(s) => {
                if s == "None" {
                    return generic_ty("Option", vec![named_ty("Any")]);
                }
                if let Some(ty) = extra_vars.get(s) {
                    return ty.clone();
                }
                if let Some(ty) = self.var_types.get(s) {
                    return ty.clone();
                }
                if let Some(vl) = self.enum_variants.get(s) {
                    return named_ty(&vl.enum_name);
                }
                named_ty("Any")
            }
            ExprKind::RecordLit { name, .. } => named_ty(name),
            ExprKind::List(elems) => {
                if let Some(first) = elems.first() {
                    generic_ty("List", vec![self.infer_expr_type_with(first, extra_vars)])
                } else {
                    generic_ty("List", vec![named_ty("Any")])
                }
            }
            ExprKind::Tuple(elems) => TypeExpr::Tuple(
                elems.iter().map(|e| self.infer_expr_type_with(e, extra_vars)).collect(),
                expr.span,
            ),
            ExprKind::TupleIndex { target, index } => {
                let tt = resolve_alias_ty(&self.infer_expr_type_with(target, extra_vars), self.alias_bases);
                if let TypeExpr::Tuple(es, _) = tt {
                    if let Some(et) = es.get(*index) {
                        return et.clone();
                    }
                }
                named_ty("Any")
            }
            ExprKind::Cast { ty, .. } => ty.clone(),
            ExprKind::TryCast { ty, .. } => generic_ty("Result", vec![ty.clone(), named_ty("Text")]),
            ExprKind::ArrayRepeat { value, len } => TypeExpr::Array {
                elem: Box::new(self.infer_expr_type_with(value, extra_vars)),
                len: *len,
                span: expr.span,
            },
            ExprKind::Unsafe(b) => self.infer_block_type_with(b, extra_vars),
            ExprKind::Binary { op: BinOp::Concat, .. } => named_ty("Text"),
            ExprKind::Binary {
                op: BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::And | BinOp::Or,
                ..
            } => named_ty("Bool"),
            ExprKind::Binary { op, left, right } => {
                let lt = self.infer_expr_type_with(left, extra_vars);
                let rt = self.infer_expr_type_with(right, extra_vars);
                if matches!(left.kind, ExprKind::Int(_) | ExprKind::Float(_))
                    && scalar_kind_of_ty(&rt, self.alias_bases).is_some()
                {
                    rt
                } else if scalar_kind_of_ty(&lt, self.alias_bases).is_some() {
                    lt
                } else if scalar_kind_of_ty(&rt, self.alias_bases).is_some() {
                    rt
                } else if matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod)
                    && (is_float_type_expr(&lt, self.alias_bases)
                        || is_float_type_expr(&rt, self.alias_bases))
                {
                    named_ty("Float")
                } else {
                    named_ty("Int")
                }
            }
            ExprKind::Unary { op: UnOp::Not, .. } => named_ty("Bool"),
            ExprKind::Unary { op: op @ (UnOp::Neg | UnOp::BitNot), expr: inner } => {
                let it = self.infer_expr_type_with(inner, extra_vars);
                if scalar_kind_of_ty(&it, self.alias_bases).is_some() {
                    it
                } else if matches!(op, UnOp::Neg) && is_float_type_expr(&it, self.alias_bases) {
                    named_ty("Float")
                } else {
                    named_ty("Int")
                }
            }
            ExprKind::Field { target, field } => {
                if let ExprKind::Ident(ename) = &target.kind {
                    if let Some(vl) = self.enum_variants.get(&format!("{}.{}", ename, field)) {
                        return named_ty(&vl.enum_name);
                    }
                }
                let obj_ty = resolve_alias_ty(&self.infer_expr_type_with(target, extra_vars), self.alias_bases);
                if let TypeExpr::Named { name: rname, .. } = obj_ty {
                    if let Some(layout) = self.records.get(&rname) {
                        if let Some(fl) = layout.fields.iter().find(|f| f.name == *field) {
                            return fl.ty.clone();
                        }
                    }
                }
                named_ty("Any")
            }
            ExprKind::Index { target, .. } => {
                let tt = self.infer_expr_type_with(target, extra_vars);
                self.list_elem_ty(&tt).unwrap_or_else(|| named_ty("Any"))
            }
            ExprKind::Call { callee, args } => match &callee.kind {
                ExprKind::Field { target, field } if field == "parse" => {
                    if let ExprKind::Ident(rname) = &target.kind {
                        return generic_ty("Result", vec![named_ty(rname), named_ty("Int")]);
                    }
                    named_ty("Any")
                }
                ExprKind::Field { target, field } => {
                    if let ExprKind::Ident(ename) = &target.kind {
                        if let Some(vl) = self.enum_variants.get(&format!("{}.{}", ename, field)) {
                            return named_ty(&vl.enum_name);
                        }
                    }
                    let recv_ty = resolve_alias_ty(
                        &self.infer_expr_type_with(target, extra_vars),
                        self.alias_bases,
                    );
                    if let TypeExpr::Dyn { interface, .. } = recv_ty {
                        if let Some(layout) = self.dyn_interfaces.get(&interface) {
                            if let Some(dm) = layout.methods.iter().find(|m| m.name == *field) {
                                return dm.ret_ty.clone().unwrap_or_else(|| named_ty("Any"));
                            }
                        }
                    }
                    named_ty("Any")
                }
                ExprKind::Ident(f) => {
                    if f == "__make_closure" {
                        if let Some(a0) = args.first() {
                            if let ExprKind::Str(csym) = &a0.value.kind {
                                if let Some(meta) = self.fn_metas.get(csym) {
                                    return TypeExpr::Fn {
                                        params: meta.param_tys.iter().skip(1).cloned().collect(),
                                        ret: meta.ret_ty.clone().map(Box::new),
                                        span: expr.span,
                                    };
                                }
                            }
                        }
                    }
                    if f == "__call_closure" {
                        if let Some(a0) = args.first() {
                            let cty = resolve_alias_ty(
                                &self.infer_expr_type_with(&a0.value, extra_vars),
                                self.alias_bases,
                            );
                            if let TypeExpr::Fn { ret, .. } = cty {
                                return ret.map(|r| *r).unwrap_or_else(|| named_ty("Any"));
                            }
                        }
                    }
                    if f == "__box_dyn" {
                        if let Some(a1) = args.get(1) {
                            if let ExprKind::Str(vsym) = &a1.value.kind {
                                if let Some(iface) = self.vtable_ifaces.get(vsym) {
                                    return TypeExpr::Dyn {
                                        interface: iface.clone(),
                                        args: vec![],
                                        span: expr.span,
                                    };
                                }
                            }
                        }
                    }
                    if f == "Ok" && args.len() == 1 && !self.fn_metas.contains_key(f) {
                        return generic_ty("Result", vec![self.infer_expr_type_with(&args[0].value, extra_vars), named_ty("Any")]);
                    }
                    if f == "Err" && args.len() == 1 && !self.fn_metas.contains_key(f) {
                        return generic_ty("Result", vec![named_ty("Any"), self.infer_expr_type_with(&args[0].value, extra_vars)]);
                    }
                    if f == "Some" && args.len() == 1 && !self.fn_metas.contains_key(f) {
                        return generic_ty("Option", vec![self.infer_expr_type_with(&args[0].value, extra_vars)]);
                    }
                    if f == "push" && args.len() == 2 {
                        let lt = self.infer_expr_type_with(&args[0].value, extra_vars);
                        if self.list_elem_ty(&lt).is_some_and(|e| e.display_name() != "Any") {
                            return lt;
                        }
                        return generic_ty("List", vec![self.infer_expr_type_with(&args[1].value, extra_vars)]);
                    }
                    if f == "list_filled" && args.len() == 2 {
                        return generic_ty("List", vec![self.infer_expr_type_with(&args[1].value, extra_vars)]);
                    }
                    if f == "list_pop_shrink" && args.len() == 1 {
                        return self.infer_expr_type_with(&args[0].value, extra_vars);
                    }
                    if f == "block_on" && args.len() == 1 {
                        return self.infer_expr_type_with(&args[0].value, extra_vars);
                    }
                    if f == "async_task" && args.len() == 1 {
                        return generic_ty("Future", vec![self.infer_expr_type_with(&args[0].value, extra_vars)]);
                    }
                    if f == "future_poll" && args.len() == 1 {
                        return named_ty("Bool");
                    }
                    if f == "future_wait_hint" && args.len() == 1 {
                        return named_ty("Int");
                    }
                    if f == "future_result" && args.len() == 1 {
                        if let TypeExpr::Named { name, args: fa, .. } =
                            resolve_alias_ty(&self.infer_expr_type_with(&args[0].value, extra_vars), self.alias_bases)
                        {
                            if name == "Future" && !fa.is_empty() {
                                return fa[0].clone();
                            }
                        }
                        return named_ty("Any");
                    }
                    if (f == "mutex_get" || f == "__cell_get") && args.len() == 1 {
                        if let TypeExpr::Named { name, args: ma, .. } =
                            resolve_alias_ty(&self.infer_expr_type_with(&args[0].value, extra_vars), self.alias_bases)
                        {
                            if (name == "Mutex" || name == "Cell") && !ma.is_empty() {
                                return ma[0].clone();
                            }
                        }
                    }
                    if (f == "chan_recv" || f == "chan_try_recv") && args.len() == 1 {
                        if let TypeExpr::Named { name, args: ca, .. } =
                            resolve_alias_ty(&self.infer_expr_type_with(&args[0].value, extra_vars), self.alias_bases)
                        {
                            if name == "Channel" && !ca.is_empty() {
                                return generic_ty("Option", vec![ca[0].clone()]);
                            }
                        }
                        return generic_ty("Option", vec![named_ty("Any")]);
                    }
                    if f == "weak_new" && args.len() == 1 {
                        return generic_ty("Weak", vec![self.infer_expr_type_with(&args[0].value, extra_vars)]);
                    }
                    if f == "weak_upgrade" && args.len() == 1 {
                        if let TypeExpr::Named { name, args: wa, .. } =
                            resolve_alias_ty(&self.infer_expr_type_with(&args[0].value, extra_vars), self.alias_bases)
                        {
                            if name == "Weak" && !wa.is_empty() {
                                return generic_ty("Option", vec![wa[0].clone()]);
                            }
                        }
                        return generic_ty("Option", vec![named_ty("Any")]);
                    }
                    if f == "weak_is_alive" && args.len() == 1 {
                        return named_ty("Bool");
                    }
                    if f == "c_fn_ptr" && args.len() == 1 {
                        return generic_ty("Ptr", vec![named_ty("CVoid")]);
                    }
                    if (f == "ptr_read" || f == "volatile_read") && args.len() == 1 {
                        let pty = self.infer_expr_type_with(&args[0].value, extra_vars);
                        if let Some(elem) = self.ptr_pointee_ty(&pty) {
                            return elem;
                        }
                    }
                    if (f == "__ptr_add" || f == "ptr_add") && !args.is_empty() {
                        return self.infer_expr_type_with(&args[0].value, extra_vars);
                    }
                    if (f == "ptr_of" || f == "mut_ptr_of") && args.len() == 1 {
                        let raw_inner = self.infer_expr_type_with(&args[0].value, extra_vars);
                        let inner = match resolve_alias_ty(&raw_inner, self.alias_bases) {
                            TypeExpr::Array { elem, .. } => *elem,
                            _ => raw_inner,
                        };
                        let pname = if f == "mut_ptr_of" { "MutPtr" } else { "Ptr" };
                        return generic_ty(pname, vec![inner]);
                    }
                    if matches!(
                        f.as_str(),
                        "wrapping_add" | "wrapping_sub" | "wrapping_mul" | "saturating_add" | "saturating_sub"
                    ) && !args.is_empty()
                    {
                        return self.infer_expr_type_with(&args[0].value, extra_vars);
                    }
                    if let Some(meta) = self.fn_metas.get(f) {
                        if let Some(rt) = &meta.ret_ty {
                            return rt.clone();
                        }
                    }
                    if let Some(vl) = self.enum_variants.get(f) {
                        return named_ty(&vl.enum_name);
                    }
                    named_ty("Any")
                }
                _ => named_ty("Any"),
            },
            ExprKind::If { then_block, else_branch, .. } => {
                let then_ty = self.infer_block_type_with(then_block, extra_vars);
                if then_ty.display_name() != "Any" {
                    return then_ty;
                }
                if let Some(eb) = else_branch {
                    return self.infer_expr_type_with(eb, extra_vars);
                }
                named_ty("Any")
            }
            ExprKind::Match { scrutinee, arms } => {
                let st = self.infer_expr_type_with(scrutinee, extra_vars);
                for arm in arms {
                    let mut arm_vars = extra_vars.clone();
                    for p in &arm.patterns {
                        self.bind_pattern_types_for_infer(&st, p, &mut arm_vars);
                    }
                    let t = self.infer_expr_type_with(&arm.body, &arm_vars);
                    if t.display_name() != "Any" {
                        return t;
                    }
                }
                named_ty("Any")
            }
            ExprKind::Block(blk) => self.infer_block_type_with(blk, extra_vars),
            _ => named_ty("Any"),
        }
    }

    pub(super) fn bind_pattern_types_for_infer(&self, sty: &TypeExpr, pat: &Pattern, out: &mut BTreeMap<String, TypeExpr>) {
        let base = resolve_alias_ty(sty, self.alias_bases);
        match pat {
            Pattern::Ident(s, _) if s != "_" => {
                out.insert(s.clone(), sty.clone());
            }
            Pattern::Tuple(ps, _) => {
                let elems = match &base {
                    TypeExpr::Tuple(es, _) => es.clone(),
                    _ => Vec::new(),
                };
                for (i, sp) in ps.iter().enumerate() {
                    let ety = elems.get(i).cloned().unwrap_or_else(|| named_ty("Any"));
                    self.bind_pattern_types_for_infer(&ety, sp, out);
                }
            }
            Pattern::Variant { name, binding: Some(b), .. } if b != "_" => {
                let ptys = self.resolve_variant_payload_tys(&base, name);
                out.insert(b.clone(), ptys.into_iter().next().unwrap_or_else(|| named_ty("Any")));
            }
            Pattern::VariantMulti { name, patterns, .. } => {
                let ptys = self.resolve_variant_payload_tys(&base, name);
                for (i, sp) in patterns.iter().enumerate() {
                    let pty = ptys.get(i).cloned().unwrap_or_else(|| named_ty("Any"));
                    self.bind_pattern_types_for_infer(&pty, sp, out);
                }
            }
            _ => {}
        }
    }

    pub(super) fn infer_block_type_with(&self, blk: &Block, extra_vars: &BTreeMap<String, TypeExpr>) -> TypeExpr {
        let mut local = extra_vars.clone();
        for s in &blk.stmts {
            if let Stmt::Let { name, ty, value, .. } = s {
                let lt = ty.clone().unwrap_or_else(|| self.infer_expr_type_with(value, &local));
                local.insert(name.clone(), lt);
            }
        }
        blk.tail
            .as_deref()
            .map(|t| self.infer_expr_type_with(t, &local))
            .unwrap_or_else(|| named_ty("Any"))
    }

    pub(super) fn resolve_field_layout(&self, obj_expr: &Expr, field: &str) -> Result<(usize, Option<FieldLayout>), String> {
        let obj_ty = resolve_alias_ty(&self.infer_expr_type(obj_expr), self.alias_bases);
        if let TypeExpr::Named { name: rname, .. } = obj_ty {
            if let Some(layout) = self.records.get(&rname) {
                if let Some((pos, fl)) = layout
                    .fields
                    .iter()
                    .enumerate()
                    .find(|(_, f)| f.name == field)
                {
                    return Ok((pos, Some(fl.clone())));
                }
            }
        }
        let idx = self
            .field_to_idx
            .get(field)
            .copied()
            .ok_or_else(|| format!("unknown record field `{}` in codegen", field))?;
        Ok((idx, None))
    }

    pub(super) fn is_rc_ident(&self, s: &str) -> bool {
        self.owned_rc_vars.contains(s)
            || self.borrowed_rc_vars.contains(s)
            || self.var_types.get(s).is_some_and(|t| self.type_is_rc(t))
    }

    pub(super) fn expr_produces_rc(&self, expr: &Expr) -> bool {
        if self.type_is_rc(&self.infer_expr_type(expr)) {
            return true;
        }
        match &expr.kind {
            ExprKind::RecordLit { .. }
            | ExprKind::List(_)
            | ExprKind::ArrayRepeat { .. }
            | ExprKind::Tuple(_)
            | ExprKind::Str(_) => true,
            ExprKind::Binary { op: BinOp::Concat, .. } => true,
            ExprKind::Ident(s) => {
                s == "None"
                    || self.is_rc_ident(s)
                    || (self.enum_tags.contains_key(s) && !self.vars.contains_key(s))
            }
            ExprKind::TupleIndex { target, index } => {
                let tt = resolve_alias_ty(&self.infer_expr_type(target), self.alias_bases);
                if let TypeExpr::Tuple(es, _) = tt {
                    es.get(*index).is_some_and(|et| self.type_is_rc(et))
                } else {
                    false
                }
            }
            ExprKind::Field { target, field } => {
                if let ExprKind::Ident(ename) = &target.kind {
                    if self.enum_tags.contains_key(&format!("{}.{}", ename, field)) {
                        return true;
                    }
                }
                if let TypeExpr::Named { name: rname, .. } =
                    resolve_alias_ty(&self.infer_expr_type(target), self.alias_bases)
                {
                    if let Some(cfl) = self
                        .records
                        .get(&rname)
                        .and_then(|rl| rl.c_layout.as_ref())
                        .and_then(|cl| cl.fields.iter().find(|f| f.name == *field))
                    {
                        return self.is_c_value_type(&cfl.ty);
                    }
                }
                if let Ok((_, Some(fl))) = self.resolve_field_layout(target, field) {
                    return fl.is_rc;
                }
                false
            }
            ExprKind::Index { target, .. } => {
                let tt = self.infer_expr_type(target);
                self.list_elem_ty(&tt).is_some_and(|et| self.type_is_rc(&et))
            }
            ExprKind::Call { callee, args } => match &callee.kind {
                ExprKind::Ident(f) => {
                    if f == "block_on" {
                        return args
                            .first()
                            .is_some_and(|a| self.type_is_rc(&self.infer_expr_type(&a.value)));
                    }
                    if f == "future_result" {
                        if let Some(a0) = args.first() {
                            if let TypeExpr::Named { name, args: fa, .. } =
                                resolve_alias_ty(&self.infer_expr_type(&a0.value), self.alias_bases)
                            {
                                if name == "Future" && !fa.is_empty() {
                                    return self.type_is_rc(&fa[0]);
                                }
                            }
                        }
                        return false;
                    }
                    if f == "mutex_get" || f == "__cell_get" {
                        if let Some(a0) = args.first() {
                            if let TypeExpr::Named { name, args: ma, .. } =
                                resolve_alias_ty(&self.infer_expr_type(&a0.value), self.alias_bases)
                            {
                                if (name == "Mutex" || name == "Cell") && !ma.is_empty() {
                                    return self.type_is_rc(&ma[0]);
                                }
                            }
                        }
                        return false;
                    }
                    if f == "ptr_read" || f == "volatile_read" {
                        if let Some(a0) = args.first() {
                            let pty = self.infer_expr_type(&a0.value);
                            if let Some(pt) = self.ptr_pointee_ty(&pty) {
                                return self.is_c_value_type(&pt);
                            }
                        }
                        return false;
                    }
                    matches!(
                        f.as_str(),
                        "Ok" | "Err" | "Some" | "push" | "list_filled" | "list_pop_shrink" | "yield_val" | "async_task" | "__box_dyn" | "__make_closure"
                    )
                        || (self.enum_tags.contains_key(f) && !self.func_ids.contains_key(f))
                        || self.fn_metas.get(f).is_some_and(|m| m.returns_rc)
                }
                ExprKind::Field { target, field } => {
                    if field == "parse"
                        || matches!(&target.kind, ExprKind::Ident(e) if self.enum_tags.contains_key(&format!("{}.{}", e, field)))
                    {
                        return true;
                    }
                    let recv_ty = resolve_alias_ty(&self.infer_expr_type(target), self.alias_bases);
                    if let TypeExpr::Dyn { interface, .. } = recv_ty {
                        if let Some(layout) = self.dyn_interfaces.get(&interface) {
                            if let Some(dm) = layout.methods.iter().find(|m| m.name == *field) {
                                return dm.returns_rc;
                            }
                        }
                    }
                    false
                }
                _ => false,
            },
            ExprKind::If { then_block, else_branch, .. } => {
                else_branch.is_some()
                    && (then_block.tail.as_deref().is_some_and(|t| self.expr_produces_rc(t))
                        || else_branch.as_deref().is_some_and(|e| self.expr_produces_rc(e)))
            }
            ExprKind::Match { arms, .. } => arms.iter().any(|a| self.expr_produces_rc(&a.body)),
            ExprKind::Block(blk) => blk.tail.as_deref().is_some_and(|t| self.expr_produces_rc(t)),
            _ => false,
        }
    }

    pub(super) fn is_text_expr(&self, expr: &Expr) -> bool {
        let ty = self.infer_expr_type(expr);
        if is_text_type_expr(&ty, self.alias_bases) {
            return true;
        }
        match &expr.kind {
            ExprKind::Str(_) | ExprKind::Binary { op: BinOp::Concat, .. } => true,
            ExprKind::If { then_block, else_branch, .. } => {
                then_block.tail.as_deref().is_some_and(|t| self.is_text_expr(t))
                    || else_branch.as_deref().is_some_and(|e| self.is_text_expr(e))
            }
            ExprKind::Match { arms, .. } => arms.iter().any(|a| self.is_text_expr(&a.body)),
            ExprKind::Block(blk) => blk.tail.as_deref().is_some_and(|t| self.is_text_expr(t)),
            _ => false,
        }
    }

    pub(super) fn is_float_expr(&self, expr: &Expr) -> bool {
        let ty = self.infer_expr_type(expr);
        if is_float_type_expr(&ty, self.alias_bases) {
            return true;
        }
        match &expr.kind {
            ExprKind::Float(_) => true,
            ExprKind::Unary { op: UnOp::Neg, expr: inner } => self.is_float_expr(inner),
            ExprKind::Binary { op, left, right }
                if matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod) =>
            {
                self.is_float_expr(left) || self.is_float_expr(right)
            }
            ExprKind::If { then_block, else_branch, .. } => {
                then_block.tail.as_deref().is_some_and(|t| self.is_float_expr(t))
                    || else_branch.as_deref().is_some_and(|e| self.is_float_expr(e))
            }
            ExprKind::Match { arms, .. } => arms.iter().any(|a| self.is_float_expr(&a.body)),
            ExprKind::Block(blk) => blk.tail.as_deref().is_some_and(|t| self.is_float_expr(t)),
            _ => false,
        }
    }

    pub(super) fn resolve_variant_payload_tys(&self, scrutinee_base: &TypeExpr, variant_name: &str) -> Vec<TypeExpr> {
        if variant_name == "Some" {
            if let TypeExpr::Named { name, args, .. } = scrutinee_base {
                if name == "Option" && !args.is_empty() {
                    return vec![args[0].clone()];
                }
            }
            return vec![named_ty("Any")];
        }
        if variant_name == "Ok" {
            if let TypeExpr::Named { name, args, .. } = scrutinee_base {
                if name == "Result" && !args.is_empty() {
                    return vec![args[0].clone()];
                }
            }
            return vec![named_ty("Any")];
        }
        if variant_name == "Err" {
            if let TypeExpr::Named { name, args, .. } = scrutinee_base {
                if name == "Result" && args.len() >= 2 {
                    return vec![args[1].clone()];
                }
            }
            return vec![named_ty("Any")];
        }
        if let Some(vl) = self.enum_variants.get(variant_name) {
            return vl.payload_tys.clone();
        }
        Vec::new()
    }

    pub(super) fn emit_compound_op(
        &mut self,
        cur: Value,
        rhs: Value,
        op: AssignOp,
        is_float: bool,
        sk: Option<ScalarKind>,
    ) -> Value {
        if matches!(sk, Some(ScalarKind::F16 | ScalarKind::BF16)) {
            let (to_f64, from_f64) = if sk == Some(ScalarKind::F16) {
                (self.rt.f16_to_f64, self.rt.f64_to_f16)
            } else {
                (self.rt.bf16_to_f64, self.rt.f64_to_bf16)
            };
            let c64 = self.call_rt_1(to_f64, cur);
            let r64 = self.call_rt_1(to_f64, rhs);
            let cf = self.builder.ins().bitcast(types::F64, MemFlags::new(), c64);
            let rf = self.builder.ins().bitcast(types::F64, MemFlags::new(), r64);
            let res = match op {
                AssignOp::AddSet => self.builder.ins().fadd(cf, rf),
                AssignOp::SubSet => self.builder.ins().fsub(cf, rf),
                AssignOp::MulSet => self.builder.ins().fmul(cf, rf),
                AssignOp::DivSet => self.builder.ins().fdiv(cf, rf),
                _ => rf,
            };
            let o64 = self.builder.ins().bitcast(types::I64, MemFlags::new(), res);
            return self.call_rt_1(from_f64, o64);
        }
        if sk == Some(ScalarKind::F32) {
            let c32 = self.builder.ins().ireduce(types::I32, cur);
            let r32 = self.builder.ins().ireduce(types::I32, rhs);
            let cf = self.builder.ins().bitcast(types::F32, MemFlags::new(), c32);
            let rf = self.builder.ins().bitcast(types::F32, MemFlags::new(), r32);
            let res = match op {
                AssignOp::AddSet => self.builder.ins().fadd(cf, rf),
                AssignOp::SubSet => self.builder.ins().fsub(cf, rf),
                AssignOp::MulSet => self.builder.ins().fmul(cf, rf),
                AssignOp::DivSet => self.builder.ins().fdiv(cf, rf),
                _ => rf,
            };
            let o32 = self.builder.ins().bitcast(types::I32, MemFlags::new(), res);
            return self.builder.ins().uextend(types::I64, o32);
        }
        if is_float {
            let cf = self.builder.ins().bitcast(types::F64, MemFlags::new(), cur);
            let rf = self.builder.ins().bitcast(types::F64, MemFlags::new(), rhs);
            let res = match op {
                AssignOp::AddSet => self.builder.ins().fadd(cf, rf),
                AssignOp::SubSet => self.builder.ins().fsub(cf, rf),
                AssignOp::MulSet => self.builder.ins().fmul(cf, rf),
                AssignOp::DivSet => self.builder.ins().fdiv(cf, rf),
                _ => rf,
            };
            return self.builder.ins().bitcast(types::I64, MemFlags::new(), res);
        }
        let is_unsigned = sk.is_some_and(|k| k.is_unsigned());
        let is_signed_narrow = matches!(sk, Some(ScalarKind::I8 | ScalarKind::I16 | ScalarKind::I32));
        let out = match op {
            AssignOp::Set => rhs,
            AssignOp::AddSet => self.builder.ins().iadd(cur, rhs),
            AssignOp::SubSet => self.builder.ins().isub(cur, rhs),
            AssignOp::MulSet => self.builder.ins().imul(cur, rhs),
            AssignOp::DivSet => {
                if is_unsigned {
                    self.builder.ins().udiv(cur, rhs)
                } else {
                    self.builder.ins().sdiv(cur, rhs)
                }
            }
            AssignOp::BitAndSet => self.builder.ins().band(cur, rhs),
            AssignOp::BitOrSet => self.builder.ins().bor(cur, rhs),
            AssignOp::BitXorSet => self.builder.ins().bxor(cur, rhs),
            AssignOp::ShlSet => self.builder.ins().ishl(cur, rhs),
            AssignOp::ShrSet => {
                if is_signed_narrow {
                    self.builder.ins().sshr(cur, rhs)
                } else {
                    self.builder.ins().ushr(cur, rhs)
                }
            }
        };
        if let Some(k) = sk {
            self.normalize_scalar(out, k)
        } else {
            out
        }
    }

    pub(super) fn infer_match_binding_type(&self, scrutinee_ty: &TypeExpr, variant_name: &str) -> TypeExpr {
        let base = resolve_alias_ty(scrutinee_ty, self.alias_bases);
        if variant_name == "Some" {
            if let TypeExpr::Named { name, args, .. } = &base {
                if name == "Option" && !args.is_empty() {
                    return args[0].clone();
                }
            }
        }
        if variant_name == "Ok" {
            if let TypeExpr::Named { name, args, .. } = &base {
                if name == "Result" && !args.is_empty() {
                    return args[0].clone();
                }
            }
        }
        if variant_name == "Err" {
            if let TypeExpr::Named { name, args, .. } = &base {
                if name == "Result" && args.len() >= 2 {
                    return args[1].clone();
                }
            }
        }
        if let Some(vl) = self.enum_variants.get(variant_name) {
            if let Some(pty) = vl.payload_tys.first() {
                return pty.clone();
            }
        }
        named_ty("Any")
    }

}
