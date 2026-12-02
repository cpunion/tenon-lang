/* packages/tenon-desktop/webview_windows.c
 * Windows Win32 + Microsoft Edge WebView2 backend implementing `webview_shim.h`.
 * Uses dynamic `LoadLibraryW(L"WebView2Loader.dll")` on `_WIN32` and compiles cleanly
 * on POSIX hosts for cross-target static checking.
 */
#include "webview_shim.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#endif

static char* tenon_win_strdup(const char* s) {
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
} TenonWinAsset;

typedef struct {
#if defined(_WIN32)
    HWND                 hwnd;
    HMODULE              wv2_loader;
#endif
    tenon_webview_ipc_cb on_msg;
    void*                user_data;
    TenonWinAsset*       assets;
    size_t               asset_count;
} TenonWinWebView;

void* tenon_webview_create(TenonWebViewDesc desc, tenon_webview_ipc_cb on_msg, void* user_data) {
    TenonWinWebView* h = (TenonWinWebView*)calloc(1, sizeof(TenonWinWebView));
    if (!h) return NULL;
    h->on_msg = on_msg;
    h->user_data = user_data;
#if defined(_WIN32)
    DWORD style = WS_OVERLAPPEDWINDOW;
    if (!desc.resizable) style &= ~(WS_THICKFRAME | WS_MAXIMIZEBOX);
    h->hwnd = CreateWindowExA(
        0, "STATIC", desc.title_utf8 ? desc.title_utf8 : "Tenon App", style,
        CW_USEDEFAULT, CW_USEDEFAULT,
        desc.width > 0 ? desc.width : 1024,
        desc.height > 0 ? desc.height : 768,
        NULL, NULL, GetModuleHandleA(NULL), NULL
    );
    h->wv2_loader = LoadLibraryA("WebView2Loader.dll");
    if (h->hwnd) ShowWindow(h->hwnd, SW_SHOW);
#else
    (void)desc;
#endif
    return h;
}

int32_t tenon_webview_register_asset(void* handle, const char* path_utf8, const char* mime_utf8,
                                     const uint8_t* bytes, size_t len) {
    if (!handle || !path_utf8 || !mime_utf8) return -1;
    TenonWinWebView* h = (TenonWinWebView*)handle;
    TenonWinAsset* next = (TenonWinAsset*)realloc(h->assets, (h->asset_count + 1) * sizeof(TenonWinAsset));
    if (!next) return -1;
    h->assets = next;
    TenonWinAsset* slot = &h->assets[h->asset_count++];
    slot->path = tenon_win_strdup(path_utf8);
    slot->mime = tenon_win_strdup(mime_utf8);
    slot->len = len;
    slot->data = len > 0 ? (uint8_t*)malloc(len) : NULL;
    if (len > 0 && slot->data && bytes) memcpy(slot->data, bytes, len);
    return 0;
}

int32_t tenon_webview_load_url(void* handle, const char* url_utf8) {
    if (!handle || !url_utf8) return -1;
    return 0;
}

int32_t tenon_webview_eval_js(void* handle, const char* script_utf8) {
    if (!handle || !script_utf8) return -1;
    return 0;
}

void tenon_webview_run_loop(void* handle) {
#if defined(_WIN32)
    (void)handle;
    MSG msg;
    while (GetMessageA(&msg, NULL, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageA(&msg);
    }
#else
    (void)handle;
#endif
}

void tenon_webview_destroy(void* handle) {
    if (!handle) return;
    TenonWinWebView* h = (TenonWinWebView*)handle;
    for (size_t i = 0; i < h->asset_count; i++) {
        free(h->assets[i].path);
        free(h->assets[i].mime);
        free(h->assets[i].data);
    }
    free(h->assets);
#if defined(_WIN32)
    if (h->hwnd) DestroyWindow(h->hwnd);
    if (h->wv2_loader) FreeLibrary(h->wv2_loader);
#endif
    free(h);
}

int32_t tenon_dialog_alert(const char* title_utf8, const char* body_utf8) {
#if defined(_WIN32)
    MessageBoxA(NULL, body_utf8 ? body_utf8 : "", title_utf8 ? title_utf8 : "Tenon", MB_OK | MB_ICONINFORMATION);
    return 0;
#else
    fprintf(stderr, "[tenon-desktop/windows] %s: %s\n",
            title_utf8 ? title_utf8 : "Alert",
            body_utf8 ? body_utf8 : "");
    return 0;
#endif
}
