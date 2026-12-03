/* packages/taut-desktop/webview_shim.h
 * Unified C ABI contract for hybrid Native GUI + WebView shells:
 *   - macOS  : WKWebView (Objective-C / Metal host)       -> webview_macos.m
 *   - Linux  : WebKitGTK (GTK / Wayland / X11 host)       -> webview_linux.c
 *   - Windows: WebView2  (Win32 / COM host)               -> webview_windows.c
 * Packaged automatically with `taut_desktop` via `taut pkg publish`.
 */
#ifndef TAUT_WEBVIEW_SHIM_H
#define TAUT_WEBVIEW_SHIM_H

#include <stddef.h>
#include <stdint.h>

typedef void (*taut_webview_ipc_cb)(const char* json_utf8, void* user_data);

typedef struct {
    const char* title_utf8;
    int32_t     width;
    int32_t     height;
    int32_t     resizable;
    int32_t     devtools;
} TautWebViewDesc;

void*   taut_webview_create(TautWebViewDesc desc, taut_webview_ipc_cb on_msg, void* user_data);
int32_t taut_webview_register_asset(void* handle, const char* path_utf8, const char* mime_utf8,
                                     const uint8_t* bytes, size_t len);
int32_t taut_webview_load_url(void* handle, const char* url_utf8);
int32_t taut_webview_eval_js(void* handle, const char* script_utf8);
void    taut_webview_run_loop(void* handle);
void    taut_webview_destroy(void* handle);
int32_t taut_dialog_alert(const char* title_utf8, const char* body_utf8);

#endif
