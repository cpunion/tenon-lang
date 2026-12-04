pub(crate) const TAUT_AOT_RUNTIME_C: &str = include_str!("../runtime/c/taut_aot_core.c");

pub(crate) const TAUT_AOT_MAIN_STATS_C: &str = r#"
int main(void) {
    int64_t res = taut_fn_main();
    int64_t tot_live = taut_total_live();
    int64_t tot_allocs = taut_total_allocs();
    printf("main() => %lld\n", (long long)res);
    if (tot_allocs > 0 || g_polls > 0) {
        printf("Perceus/Async stats: allocs=%lld, unique_reuse_hits=%lld, cow_clones=%lld, live_objects=%lld, async_polls=%lld, async_suspends=%lld\n",
               (long long)tot_allocs, (long long)g_reuse, (long long)g_cow,
               (long long)tot_live, (long long)g_polls, (long long)g_suspends);
    }
    return tot_live == 0 ? 0 : 2;
}
"#;

pub(crate) const TAUT_AOT_MAIN_CLI_C: &str = r#"
int main(void) {
    int64_t res = taut_fn_main();
    if (getenv("TAUT_PRINT_STATS") != NULL) {
        int64_t tot_live = taut_total_live();
        int64_t tot_allocs = taut_total_allocs();
        printf("Perceus/Async stats: allocs=%lld, unique_reuse_hits=%lld, cow_clones=%lld, live_objects=%lld, async_polls=%lld, async_suspends=%lld\n",
               (long long)tot_allocs, (long long)g_reuse, (long long)g_cow,
               (long long)tot_live, (long long)g_polls, (long long)g_suspends);
    }
    return (int)res;
}
"#;

pub(crate) const TAUT_AOT_OS_C: &str = include_str!("../runtime/c/taut_aot_os.c");

pub(crate) const TAUT_AOT_HTTP_C: &str = include_str!("../runtime/c/taut_aot_http.c");


pub(crate) const TAUT_NONATOMIC_RC_IR_HELPERS: &str = include_str!("../runtime/ir/nonatomic_rc_helpers.ll");

pub(crate) const TAUT_INLINE_IR_HELPERS: &str = include_str!("../runtime/ir/inline_helpers.ll");

pub(crate) const TAUT_TBAA_METADATA: &str = include_str!("../runtime/ir/tbaa_metadata.ll");

