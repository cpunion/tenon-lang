/* packages/tenon-desktop/webview_linux.c
 * Linux WebKitGTK (GTK3 + WebKit2GTK 4.1) backend implementing `webview_shim.h`.
 * Uses runtime `dlopen` so binaries link cleanly on minimal Linux distros and
 * compile with zero warnings even when libwebkit2gtk-4.1-dev headers are absent.
 */
#include "webview_shim.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__linux__)
#  include <dlfcn.h>
#  include <sys/types.h>
#endif

static char* tenon_linux_strdup(const char* s) {
    if (!s) return NULL;
    size_t n = strlen(s) + 1;
    char* p = (char*)malloc(n);
    if (p) memcpy(p, s, n);
    return p;
}

typedef struct {
    char*    path;
    char*    mime;
    uint8_t* data;
    size_t   len;
} TenonLinuxAsset;

typedef struct {
    void*                gtk_lib;
    void*                webkit_lib;
    void*                window;
    void*                webview;
    tenon_webview_ipc_cb on_msg;
    void*                user_data;
    TenonLinuxAsset*     assets;
    size_t               asset_count;
} TenonLinuxWebView;

#if defined(__linux__)
typedef void  (*fn_gtk_init)(int*, char***);
typedef void* (*fn_gtk_window_new)(int);
typedef void  (*fn_gtk_window_set_title)(void*, const char*);
typedef void  (*fn_gtk_window_set_default_size)(void*, int, int);
typedef void  (*fn_gtk_window_set_resizable)(void*, int);
typedef void  (*fn_gtk_container_add)(void*, void*);
typedef void  (*fn_gtk_widget_show_all)(void*);
typedef void  (*fn_gtk_main)(void);
typedef void  (*fn_gtk_main_quit)(void);
typedef void* (*fn_webkit_web_view_new)(void);
typedef void  (*fn_webkit_web_view_load_uri)(void*, const char*);
typedef void  (*fn_webkit_web_view_evaluate_javascript)(void*, const char*, ssize_t, const char*, const char*, void*, void*, void*);
#endif

void* tenon_webview_create(TenonWebViewDesc desc, tenon_webview_ipc_cb on_msg, void* user_data) {
    TenonLinuxWebView* h = (TenonLinuxWebView*)calloc(1, sizeof(TenonLinuxWebView));
    if (!h) return NULL;
    h->on_msg = on_msg;
    h->user_data = user_data;
#if defined(__linux__)
    h->gtk_lib = dlopen("libgtk-3.so.0", RTLD_LAZY);
    h->webkit_lib = dlopen("libwebkit2gtk-4.1.so.0", RTLD_LAZY);
    if (!h->webkit_lib) h->webkit_lib = dlopen("libwebkit2gtk-4.0.so.37", RTLD_LAZY);
    if (h->gtk_lib && h->webkit_lib) {
        fn_gtk_init p_init = (fn_gtk_init)dlsym(h->gtk_lib, "gtk_init");
        fn_gtk_window_new p_win = (fn_gtk_window_new)dlsym(h->gtk_lib, "gtk_window_new");
        fn_gtk_window_set_title p_title = (fn_gtk_window_set_title)dlsym(h->gtk_lib, "gtk_window_set_title");
        fn_gtk_window_set_default_size p_size = (fn_gtk_window_set_default_size)dlsym(h->gtk_lib, "gtk_window_set_default_size");
        fn_gtk_window_set_resizable p_res = (fn_gtk_window_set_resizable)dlsym(h->gtk_lib, "gtk_window_set_resizable");
        fn_gtk_container_add p_add = (fn_gtk_container_add)dlsym(h->gtk_lib, "gtk_container_add");
        fn_gtk_widget_show_all p_show = (fn_gtk_widget_show_all)dlsym(h->gtk_lib, "gtk_widget_show_all");
        fn_webkit_web_view_new p_wv = (fn_webkit_web_view_new)dlsym(h->webkit_lib, "webkit_web_view_new");
        if (p_init && p_win && p_wv) {
            int argc = 0; char** argv = NULL;
            p_init(&argc, &argv);
            h->window = p_win(0);
            if (p_title) p_title(h->window, desc.title_utf8 ? desc.title_utf8 : "Tenon App");
            if (p_size) p_size(h->window, desc.width > 0 ? desc.width : 1024, desc.height > 0 ? desc.height : 768);
            if (p_res) p_res(h->window, desc.resizable ? 1 : 0);
            h->webview = p_wv();
            if (p_add) p_add(h->window, h->webview);
            if (p_show) p_show(h->window);
        }
    }
#else
    (void)desc;
#endif
    return h;
}

int32_t tenon_webview_register_asset(void* handle, const char* path_utf8, const char* mime_utf8,
                                     const uint8_t* bytes, size_t len) {
    if (!handle || !path_utf8 || !mime_utf8) return -1;
    TenonLinuxWebView* h = (TenonLinuxWebView*)handle;
    TenonLinuxAsset* next = (TenonLinuxAsset*)realloc(h->assets, (h->asset_count + 1) * sizeof(TenonLinuxAsset));
    if (!next) return -1;
    h->assets = next;
    TenonLinuxAsset* slot = &h->assets[h->asset_count++];
    slot->path = tenon_linux_strdup(path_utf8);
    slot->mime = tenon_linux_strdup(mime_utf8);
    slot->len = len;
    slot->data = len > 0 ? (uint8_t*)malloc(len) : NULL;
    if (len > 0 && slot->data && bytes) memcpy(slot->data, bytes, len);
    return 0;
}

int32_t tenon_webview_load_url(void* handle, const char* url_utf8) {
    if (!handle || !url_utf8) return -1;
#if defined(__linux__)
    TenonLinuxWebView* h = (TenonLinuxWebView*)handle;
    if (h->webkit_lib && h->webview) {
        fn_webkit_web_view_load_uri p_load = (fn_webkit_web_view_load_uri)dlsym(h->webkit_lib, "webkit_web_view_load_uri");
        if (p_load) { p_load(h->webview, url_utf8); return 0; }
    }
#endif
    return 0;
}

int32_t tenon_webview_eval_js(void* handle, const char* script_utf8) {
    if (!handle || !script_utf8) return -1;
#if defined(__linux__)
    TenonLinuxWebView* h = (TenonLinuxWebView*)handle;
    if (h->webkit_lib && h->webview) {
        fn_webkit_web_view_evaluate_javascript p_eval =
            (fn_webkit_web_view_evaluate_javascript)dlsym(h->webkit_lib, "webkit_web_view_evaluate_javascript");
        if (p_eval) {
            p_eval(h->webview, script_utf8, (ssize_t)strlen(script_utf8), NULL, NULL, NULL, NULL, NULL);
            return 0;
        }
    }
#endif
    return 0;
}

void tenon_webview_run_loop(void* handle) {
#if defined(__linux__)
    TenonLinuxWebView* h = (TenonLinuxWebView*)handle;
    if (h && h->gtk_lib) {
        fn_gtk_main p_main = (fn_gtk_main)dlsym(h->gtk_lib, "gtk_main");
        if (p_main) p_main();
    }
#else
    (void)handle;
#endif
}

void tenon_webview_destroy(void* handle) {
    if (!handle) return;
    TenonLinuxWebView* h = (TenonLinuxWebView*)handle;
    for (size_t i = 0; i < h->asset_count; i++) {
        free(h->assets[i].path);
        free(h->assets[i].mime);
        free(h->assets[i].data);
    }
    free(h->assets);
#if defined(__linux__)
    if (h->webkit_lib) dlclose(h->webkit_lib);
    if (h->gtk_lib) dlclose(h->gtk_lib);
#endif
    free(h);
}

int32_t tenon_dialog_alert(const char* title_utf8, const char* body_utf8) {
    fprintf(stderr, "[tenon-desktop/linux] %s: %s\n",
            title_utf8 ? title_utf8 : "Alert",
            body_utf8 ? body_utf8 : "");
    return 0;
}
