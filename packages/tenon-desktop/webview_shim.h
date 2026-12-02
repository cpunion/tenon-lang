/* packages/tenon-desktop/webview_shim.h
 * Unified C ABI contract for hybrid Native GUI + WebView shells:
 *   - macOS  : WKWebView (Objective-C / Metal host)
 *   - Windows: WebView2 (Win32 / COM host)
 *   - Linux  : WebKitGTK (GTK / Wayland / X11 host)
 * Packaged automatically with `tenon_desktop` via `tenon pkg publish`.
 */
#ifndef TENON_WEBVIEW_SHIM_H
#define TENON_WEBVIEW_SHIM_H

#include <stdint.h>

typedef void (*tenon_webview_ipc_cb)(const char* json_utf8, void* user_data);

typedef struct {
    const char* title_utf8;
    int32_t     width;
    int32_t     height;
    int32_t     resizable;
    int32_t     devtools;
} TenonWebViewDesc;

void* tenon_webview_create(TenonWebViewDesc desc, tenon_webview_ipc_cb on_msg, void* user_data);
int32_t tenon_webview_load_url(void* handle, const char* url_utf8);
int32_t tenon_webview_eval_js(void* handle, const char* script_utf8);
void tenon_webview_run_loop(void* handle);
void tenon_webview_destroy(void* handle);

#endif
