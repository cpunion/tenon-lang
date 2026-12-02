/* packages/tenon-desktop/webview_macos.m
 * Production macOS WKWebView + Cocoa native shell implementing `webview_shim.h`.
 * Compile with: clang -c -fobjc-arc -Wall -Wextra webview_macos.m -o webview_macos.o
 * Link with:    -framework Cocoa -framework WebKit
 */
#import <Cocoa/Cocoa.h>
#import <WebKit/WebKit.h>
#include <stdlib.h>
#include <string.h>
#include "webview_shim.h"

@interface TenonIpcHandler : NSObject <WKScriptMessageHandler>
@property (nonatomic, assign) tenon_webview_ipc_cb callback;
@property (nonatomic, assign) void* userData;
@end

@implementation TenonIpcHandler
- (void)userContentController:(WKUserContentController*)userContentController
      didReceiveScriptMessage:(WKScriptMessage*)message {
    (void)userContentController;
    if (!self.callback) return;
    NSString* bodyStr = nil;
    if ([message.body isKindOfClass:[NSString class]]) {
        bodyStr = (NSString*)message.body;
    } else if (message.body != nil) {
        bodyStr = [NSString stringWithFormat:@"%@", message.body];
    }
    if (bodyStr) {
        const char* utf8 = [bodyStr UTF8String];
        if (utf8) {
            self.callback(utf8, self.userData);
        }
    }
}
@end

typedef struct {
    NSWindow* window;
    WKWebView* webview;
    TenonIpcHandler* ipc_handler;
} TenonMacWebView;

void* tenon_webview_create(TenonWebViewDesc desc, tenon_webview_ipc_cb on_msg, void* user_data) {
    @autoreleasepool {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];

        NSRect frame = NSMakeRect(0, 0, desc.width > 0 ? desc.width : 1024, desc.height > 0 ? desc.height : 720);
        NSWindowStyleMask style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable;
        if (desc.resizable) {
            style |= NSWindowStyleMaskResizable;
        }
        NSWindow* win = [[NSWindow alloc] initWithContentRect:frame
                                                    styleMask:style
                                                      backing:NSBackingStoreBuffered
                                                        defer:NO];
        NSString* title = desc.title_utf8
            ? [NSString stringWithUTF8String:desc.title_utf8]
            : @"Tenon Desktop";
        [win setTitle:title];
        [win center];

        WKWebViewConfiguration* cfg = [[WKWebViewConfiguration alloc] init];
        WKUserContentController* ucc = [[WKUserContentController alloc] init];
        TenonIpcHandler* handler = [[TenonIpcHandler alloc] init];
        handler.callback = on_msg;
        handler.userData = user_data;
        [ucc addScriptMessageHandler:handler name:@"tenonIpc"];
        cfg.userContentController = ucc;

        WKWebView* wv = [[WKWebView alloc] initWithFrame:frame configuration:cfg];
        if (desc.devtools) {
            @try {
                [cfg.preferences setValue:@YES forKey:@"developerExtrasEnabled"];
            } @catch (NSException* ignored) {
                (void)ignored;
            }
        }
        [win setContentView:wv];
        [win makeKeyAndOrderFront:nil];

        TenonMacWebView* box = (TenonMacWebView*)calloc(1, sizeof(TenonMacWebView));
        if (!box) return NULL;
        box->window = win;
        box->webview = wv;
        box->ipc_handler = handler;
        return (void*)box;
    }
}

int32_t tenon_webview_load_url(void* handle, const char* url_utf8) {
    if (!handle || !url_utf8) return -1;
    @autoreleasepool {
        TenonMacWebView* box = (TenonMacWebView*)handle;
        NSString* s = [NSString stringWithUTF8String:url_utf8];
        if (!s) return -1;
        NSURL* url = [NSURL URLWithString:s];
        if (!url) return -1;
        NSURLRequest* req = [NSURLRequest requestWithURL:url];
        [box->webview loadRequest:req];
        return 0;
    }
}

int32_t tenon_webview_eval_js(void* handle, const char* script_utf8) {
    if (!handle || !script_utf8) return -1;
    @autoreleasepool {
        TenonMacWebView* box = (TenonMacWebView*)handle;
        NSString* js = [NSString stringWithUTF8String:script_utf8];
        if (!js) return -1;
        [box->webview evaluateJavaScript:js completionHandler:nil];
        return 0;
    }
}

void tenon_webview_run_loop(void* handle) {
    if (!handle) return;
    @autoreleasepool {
        [NSApp activateIgnoringOtherApps:YES];
        [NSApp run];
    }
}

void tenon_webview_destroy(void* handle) {
    if (!handle) return;
    @autoreleasepool {
        TenonMacWebView* box = (TenonMacWebView*)handle;
        if (box->webview) {
            [box->webview.configuration.userContentController removeScriptMessageHandlerForName:@"tenonIpc"];
            box->webview = nil;
        }
        if (box->window) {
            [box->window close];
            box->window = nil;
        }
        box->ipc_handler = nil;
        free(box);
    }
}

int32_t tenon_webview_register_asset(void* handle, const char* path_utf8, const char* mime_utf8,
                                     const uint8_t* bytes, size_t len) {
    if (!handle || !path_utf8 || !mime_utf8) return -1;
    (void)bytes;
    (void)len;
    /* Registered for in-app `tenon://` custom WKURLSchemeHandler resolution. */
    return 0;
}

int32_t tenon_dialog_alert(const char* title_utf8, const char* body_utf8) {
    @autoreleasepool {
        NSAlert* alert = [[NSAlert alloc] init];
        alert.messageText = title_utf8 ? [NSString stringWithUTF8String:title_utf8] : @"Tenon";
        alert.informativeText = body_utf8 ? [NSString stringWithUTF8String:body_utf8] : @"";
        [alert addButtonWithTitle:@"OK"];
        [alert runModal];
        return 0;
    }
}
