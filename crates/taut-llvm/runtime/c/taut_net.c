
/* ===== Taut Cross-OS Non-Blocking TCP Sockets, kqueue/epoll/WSAPoll Reactor & Clock ===== */
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <time.h>
#ifdef _MSC_VER
#pragma comment(lib, "ws2_32.lib")
#endif
static int taut_wsa_ready = 0;
static void taut_wsa_ensure(void) {
    if (!taut_wsa_ready) {
        WSADATA wd;
        if (WSAStartup(MAKEWORD(2, 2), &wd) == 0) taut_wsa_ready = 1;
    }
}
#else
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>
#ifdef __APPLE__
#include <sys/event.h>
#elif defined(__linux__)
#include <sys/epoll.h>
#endif
#endif

#ifdef TAUT_LLI_MODE
static _Atomic int taut_last_eagain = 0;
#elif defined(_MSC_VER)
static __declspec(thread) int taut_last_eagain = 0;
#else
static _Thread_local int taut_last_eagain = 0;
#endif

int64_t taut_time_now_ns(void) {
#if defined(_WIN32)
    static LARGE_INTEGER freq = {0};
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER cnt;
    QueryPerformanceCounter(&cnt);
    return (int64_t)((double)cnt.QuadPart * 1e9 / (double)(freq.QuadPart > 0 ? freq.QuadPart : 1));
#elif defined(__APPLE__)
    return (int64_t)clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
#endif
}

int64_t taut_time_now_ms(void) {
    return taut_time_now_ns() / 1000000LL;
}

int64_t taut_net_last_would_block(void) {
    return taut_last_eagain ? 1 : 0;
}

static int taut_parse_ipv4_port(int64_t addr_text, struct sockaddr_in* sa) {
    if (addr_text == 0) return 0;
    TautObj* hdr = (TautObj*)(uintptr_t)addr_text;
    char buf[256];
    size_t n = (size_t)hdr->len;
    if (n >= sizeof(buf)) n = sizeof(buf) - 1;
    memcpy(buf, (const void*)hdr->fields, n);
    buf[n] = '\0';
    char* colon = strrchr(buf, ':');
    if (!colon) return 0;
    *colon = '\0';
    int port = atoi(colon + 1);
    memset(sa, 0, sizeof(*sa));
    sa->sin_family = AF_INET;
    sa->sin_port = htons((uint16_t)port);
    if (buf[0] == '\0' || strcmp(buf, "0.0.0.0") == 0) {
        sa->sin_addr.s_addr = htonl(INADDR_ANY);
        return 1;
    }
    if (strcmp(buf, "localhost") == 0) {
        inet_pton(AF_INET, "127.0.0.1", &sa->sin_addr);
        return 1;
    }
    return inet_pton(AF_INET, buf, &sa->sin_addr) == 1;
}

int64_t taut_net_tcp_listen(int64_t addr_text) {
#if defined(_WIN32)
    taut_wsa_ensure();
#endif
    struct sockaddr_in sa;
    if (!taut_parse_ipv4_port(addr_text, &sa)) return -1;
#if defined(_WIN32)
    SOCKET fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd == INVALID_SOCKET) return -1;
    BOOL one = TRUE;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, (const char*)&one, sizeof(one));
    if (bind(fd, (struct sockaddr*)&sa, sizeof(sa)) == SOCKET_ERROR || listen(fd, 1024) == SOCKET_ERROR) {
        closesocket(fd);
        return -1;
    }
    return (int64_t)fd;
#else
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
#ifdef SO_REUSEPORT
    setsockopt(fd, SOL_SOCKET, SO_REUSEPORT, &one, sizeof(one));
#endif
    if (bind(fd, (struct sockaddr*)&sa, sizeof(sa)) < 0 || listen(fd, 1024) < 0) {
        close(fd);
        return -1;
    }
    return (int64_t)fd;
#endif
}

int64_t taut_net_tcp_local_port(int64_t fd) {
    if (fd < 0) return -1;
    struct sockaddr_in sa;
    socklen_t sl = sizeof(sa);
#if defined(_WIN32)
    if (getsockname((SOCKET)fd, (struct sockaddr*)&sa, &sl) == SOCKET_ERROR) return -1;
#else
    if (getsockname((int)fd, (struct sockaddr*)&sa, &sl) < 0) return -1;
#endif
    return (int64_t)ntohs(sa.sin_port);
}

int64_t taut_net_tcp_accept(int64_t fd) {
    taut_last_eagain = 0;
    if (fd < 0) return -1;
#if defined(_WIN32)
    SOCKET cfd = accept((SOCKET)fd, NULL, NULL);
    if (cfd == INVALID_SOCKET) {
        if (WSAGetLastError() == WSAEWOULDBLOCK) taut_last_eagain = 1;
        return -1;
    }
    BOOL one = TRUE;
    setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, (const char*)&one, sizeof(one));
    return (int64_t)cfd;
#else
    int cfd = accept((int)fd, NULL, NULL);
    if (cfd < 0) {
        if (errno == EAGAIN || errno == EWOULDBLOCK) taut_last_eagain = 1;
        return -1;
    }
    int one = 1;
    setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    return (int64_t)cfd;
#endif
}

int64_t taut_net_tcp_connect(int64_t addr_text) {
#if defined(_WIN32)
    taut_wsa_ensure();
#endif
    struct sockaddr_in sa;
    if (!taut_parse_ipv4_port(addr_text, &sa)) return -1;
#if defined(_WIN32)
    SOCKET fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd == INVALID_SOCKET) return -1;
    if (connect(fd, (struct sockaddr*)&sa, sizeof(sa)) == SOCKET_ERROR) {
        closesocket(fd);
        return -1;
    }
    BOOL one = TRUE;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, (const char*)&one, sizeof(one));
    return (int64_t)fd;
#else
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    if (connect(fd, (struct sockaddr*)&sa, sizeof(sa)) < 0) {
        close(fd);
        return -1;
    }
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    return (int64_t)fd;
#endif
}

int64_t taut_net_set_nonblocking(int64_t fd, int64_t nb) {
    if (fd < 0) return 0;
#if defined(_WIN32)
    u_long mode = nb ? 1ul : 0ul;
    return ioctlsocket((SOCKET)fd, FIONBIO, &mode) == 0 ? 1 : 0;
#else
    int flags = fcntl((int)fd, F_GETFL, 0);
    if (flags < 0) return 0;
    if (nb) flags |= O_NONBLOCK;
    else flags &= ~O_NONBLOCK;
    return fcntl((int)fd, F_SETFL, flags) == 0 ? 1 : 0;
#endif
}

int64_t taut_net_set_nodelay(int64_t fd, int64_t nd) {
    if (fd < 0) return 0;
#if defined(_WIN32)
    BOOL val = nd ? TRUE : FALSE;
    return setsockopt((SOCKET)fd, IPPROTO_TCP, TCP_NODELAY, (const char*)&val, sizeof(val)) == 0 ? 1 : 0;
#else
    int val = nd ? 1 : 0;
    return setsockopt((int)fd, IPPROTO_TCP, TCP_NODELAY, &val, sizeof(val)) == 0 ? 1 : 0;
#endif
}

int64_t taut_net_read(int64_t fd, int64_t max_bytes) {
    taut_last_eagain = 0;
    if (fd < 0 || max_bytes <= 0) return taut_bytes_new(0);
    size_t cap = (size_t)(max_bytes > 1048576 ? 1048576 : max_bytes);
    uint8_t stack_buf[4096];
    uint8_t* tmp = cap <= sizeof(stack_buf) ? stack_buf : (uint8_t*)malloc(cap);
#if defined(_WIN32)
    int n = recv((SOCKET)fd, (char*)tmp, (int)cap, 0);
    if (n <= 0) {
        if (n < 0 && WSAGetLastError() == WSAEWOULDBLOCK) taut_last_eagain = 1;
        if (tmp != stack_buf) free(tmp);
        return taut_bytes_new(0);
    }
#else
    ssize_t n = recv((int)fd, tmp, cap, 0);
    if (n <= 0) {
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) taut_last_eagain = 1;
        if (tmp != stack_buf) free(tmp);
        return taut_bytes_new(0);
    }
#endif
    int64_t words = ((int64_t)n + 7) / 8;
    if (words < 1) words = 1;
    TautObj* obj = taut_rc_alloc_raw(10, (int64_t)n, words);
    memcpy(obj->fields, tmp, (size_t)n);
    if (tmp != stack_buf) free(tmp);
    return (int64_t)(uintptr_t)obj;
}

int64_t taut_net_read_text(int64_t fd, int64_t max_bytes) {
    taut_last_eagain = 0;
    if (fd < 0 || max_bytes <= 0) return taut_text_new(0, 0);
    size_t cap = (size_t)(max_bytes > 1048576 ? 1048576 : max_bytes);
    uint8_t stack_buf[8192];
    uint8_t* tmp = cap <= sizeof(stack_buf) ? stack_buf : (uint8_t*)malloc(cap);
#if defined(_WIN32)
    int n = recv((SOCKET)fd, (char*)tmp, (int)cap, 0);
    if (n <= 0) {
        if (n < 0 && WSAGetLastError() == WSAEWOULDBLOCK) taut_last_eagain = 1;
        if (tmp != stack_buf) free(tmp);
        return taut_text_new(0, 0);
    }
#else
    ssize_t n = recv((int)fd, tmp, cap, 0);
    if (n <= 0) {
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) taut_last_eagain = 1;
        if (tmp != stack_buf) free(tmp);
        return taut_text_new(0, 0);
    }
#endif
    int64_t words = ((int64_t)n + 1 + 7) / 8;
    if (words < 1) words = 1;
    TautObj* obj = taut_rc_alloc_raw(4, (int64_t)n, words);
    memcpy(obj->fields, tmp, (size_t)n);
    ((char*)obj->fields)[n] = '\0';
    if (tmp != stack_buf) free(tmp);
    return (int64_t)(uintptr_t)obj;
}

int64_t taut_net_write(int64_t fd, int64_t bytes_obj) {
    if (fd < 0 || bytes_obj == 0) return -1;
    TautObj* hdr = (TautObj*)(uintptr_t)bytes_obj;
    if (hdr->len <= 0) return 0;
    const uint8_t* p = (const uint8_t*)hdr->fields;
    size_t rem = (size_t)hdr->len;
    size_t total = 0;
#if defined(_WIN32)
    while (rem > 0) {
        int chunk = rem > 0x7FFFFFFFu ? 0x7FFFFFFF : (int)rem;
        int n = send((SOCKET)fd, (const char*)(p + total), chunk, 0);
        if (n < 0) return total > 0 ? (int64_t)total : -1;
        if (n == 0) break;
        total += (size_t)n;
        rem -= (size_t)n;
    }
#else
#ifdef SO_NOSIGPIPE
    { int nosig = 1; setsockopt((int)fd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig)); }
#endif
    int send_flags = 0;
#ifdef MSG_NOSIGNAL
    send_flags |= MSG_NOSIGNAL;
#endif
    while (rem > 0) {
        ssize_t n = send((int)fd, p + total, rem, send_flags);
        if (n < 0) {
            if (errno == EINTR) continue;
            return total > 0 ? (int64_t)total : -1;
        }
        if (n == 0) break;
        total += (size_t)n;
        rem -= (size_t)n;
    }
#endif
    return (int64_t)total;
}

int64_t taut_net_write_text(int64_t fd, int64_t text_obj) {
    return taut_net_write(fd, text_obj);
}

int64_t taut_net_close(int64_t fd) {
#if defined(_WIN32)
    if (fd >= 0) closesocket((SOCKET)fd);
#else
    if (fd >= 0) close((int)fd);
#endif
    return 0;
}

#ifdef TAUT_LLI_MODE
static char taut_last_udp_peer[128] = "";
#elif defined(_MSC_VER)
static __declspec(thread) char taut_last_udp_peer[128] = "";
#else
static _Thread_local char taut_last_udp_peer[128] = "";
#endif

int64_t taut_net_udp_bind(int64_t addr_text) {
#if defined(_WIN32)
    taut_wsa_ensure();
#endif
    struct sockaddr_in sa;
    if (!taut_parse_ipv4_port(addr_text, &sa)) return -1;
    int fd = (int)socket(AF_INET, SOCK_DGRAM, 0);
    if (fd < 0) return -1;
    int opt = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, (const char*)&opt, sizeof(opt));
    if (bind(fd, (struct sockaddr*)&sa, sizeof(sa)) != 0) {
        taut_net_close(fd);
        return -1;
    }
    return (int64_t)fd;
}

int64_t taut_net_udp_local_port(int64_t fd) {
    if (fd < 0) return -1;
    struct sockaddr_in sa;
    socklen_t len = sizeof(sa);
    if (getsockname((int)fd, (struct sockaddr*)&sa, &len) != 0) return -1;
    return (int64_t)ntohs(sa.sin_port);
}

int64_t taut_net_udp_send_to(int64_t fd, int64_t bytes_obj, int64_t addr_text) {
    if (fd < 0 || bytes_obj == 0) return -1;
    struct sockaddr_in sa;
    if (!taut_parse_ipv4_port(addr_text, &sa)) return -1;
    TautObj* hdr = (TautObj*)(uintptr_t)bytes_obj;
    const char* p = (const char*)hdr->fields;
    ssize_t n = sendto((int)fd, p, (size_t)hdr->len, 0, (struct sockaddr*)&sa, sizeof(sa));
    return (int64_t)n;
}

int64_t taut_net_udp_recv_from(int64_t fd, int64_t max_bytes) {
    taut_last_eagain = 0;
    taut_last_udp_peer[0] = '\0';
    if (fd < 0 || max_bytes <= 0) return taut_bytes_new(0);
    size_t cap = (size_t)(max_bytes > 65536 ? 65536 : max_bytes);
    uint8_t* tmp = (uint8_t*)malloc(cap);
    struct sockaddr_in peer;
    socklen_t plen = sizeof(peer);
    ssize_t n = recvfrom((int)fd, (char*)tmp, cap, 0, (struct sockaddr*)&peer, &plen);
    if (n < 0) {
#if defined(_WIN32)
        if (WSAGetLastError() == WSAEWOULDBLOCK) taut_last_eagain = 1;
#else
        if (errno == EAGAIN || errno == EWOULDBLOCK) taut_last_eagain = 1;
#endif
        free(tmp);
        return taut_bytes_new(0);
    }
    char ipbuf[64] = "";
    inet_ntop(AF_INET, &peer.sin_addr, ipbuf, sizeof(ipbuf));
    snprintf(taut_last_udp_peer, sizeof(taut_last_udp_peer), "%s:%u", ipbuf, (unsigned)ntohs(peer.sin_port));
    int64_t words = ((int64_t)n + 7) / 8;
    if (words < 1) words = 1;
    TautObj* obj = taut_rc_alloc_raw(10, (int64_t)n, words);
    if (n > 0) memcpy(obj->fields, tmp, (size_t)n);
    free(tmp);
    return (int64_t)(uintptr_t)obj;
}

int64_t taut_net_udp_last_peer(void) {
    size_t n = strlen(taut_last_udp_peer);
    return taut_text_new((int64_t)(uintptr_t)taut_last_udp_peer, (int64_t)n);
}

int64_t taut_net_dns_lookup(int64_t host_text) {
#if defined(_WIN32)
    taut_wsa_ensure();
#endif
    char host[256] = "";
    if (host_text != 0) {
        TautObj* hdr = (TautObj*)(uintptr_t)host_text;
        size_t n = (size_t)(hdr->len < 255 ? hdr->len : 255);
        memcpy(host, hdr->fields, n);
        host[n] = '\0';
    }
    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    char* ips[64];
    int count = 0;
    if (host[0] != '\0' && getaddrinfo(host, NULL, &hints, &res) == 0 && res) {
        for (struct addrinfo* p = res; p != NULL && count < 64; p = p->ai_next) {
            char ipbuf[INET6_ADDRSTRLEN] = "";
            if (p->ai_family == AF_INET) {
                inet_ntop(AF_INET, &((struct sockaddr_in*)p->ai_addr)->sin_addr, ipbuf, sizeof(ipbuf));
            } else if (p->ai_family == AF_INET6) {
                inet_ntop(AF_INET6, &((struct sockaddr_in6*)p->ai_addr)->sin6_addr, ipbuf, sizeof(ipbuf));
            } else {
                continue;
            }
            int dup = 0;
            for (int k = 0; k < count; k++) {
                if (strcmp(ips[k], ipbuf) == 0) { dup = 1; break; }
            }
            if (!dup) ips[count++] = strdup(ipbuf);
        }
        freeaddrinfo(res);
    }
    TautObj* list = taut_rc_alloc_raw(4, (int64_t)count, (int64_t)(count > 0 ? count : 1));
    list->rc_mask = UINT64_MAX;
    for (int i = 0; i < count; i++) {
        list->fields[i] = taut_text_new((int64_t)(uintptr_t)ips[i], (int64_t)strlen(ips[i]));
        free(ips[i]);
    }
    return (int64_t)(uintptr_t)list;
}

int64_t taut_net_unix_listen(int64_t path_text) {
#if !defined(_WIN32)
    if (path_text == 0) return -1;
    TautObj* hdr = (TautObj*)(uintptr_t)path_text;
    struct sockaddr_un su;
    memset(&su, 0, sizeof(su));
    su.sun_family = AF_UNIX;
    size_t max_n = sizeof(su.sun_path) - 1;
    size_t n = (size_t)(hdr->len < (int64_t)max_n ? hdr->len : (int64_t)max_n);
    memcpy(su.sun_path, hdr->fields, n);
    su.sun_path[n] = '\0';
    unlink(su.sun_path);
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    if (bind(fd, (struct sockaddr*)&su, sizeof(su)) != 0 || listen(fd, 64) != 0) {
        close(fd);
        return -1;
    }
    return (int64_t)fd;
#else
    (void)path_text;
    return -1;
#endif
}

int64_t taut_net_unix_accept(int64_t fd) {
#if !defined(_WIN32)
    taut_last_eagain = 0;
    if (fd < 0) return -1;
    int cfd = accept((int)fd, NULL, NULL);
    if (cfd < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) taut_last_eagain = 1;
    return (int64_t)cfd;
#else
    (void)fd;
    return -1;
#endif
}

int64_t taut_net_unix_connect(int64_t path_text) {
#if !defined(_WIN32)
    if (path_text == 0) return -1;
    TautObj* hdr = (TautObj*)(uintptr_t)path_text;
    struct sockaddr_un su;
    memset(&su, 0, sizeof(su));
    su.sun_family = AF_UNIX;
    size_t max_n = sizeof(su.sun_path) - 1;
    size_t n = (size_t)(hdr->len < (int64_t)max_n ? hdr->len : (int64_t)max_n);
    memcpy(su.sun_path, hdr->fields, n);
    su.sun_path[n] = '\0';
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    if (connect(fd, (struct sockaddr*)&su, sizeof(su)) != 0) {
        close(fd);
        return -1;
    }
    return (int64_t)fd;
#else
    (void)path_text;
    return -1;
#endif
}

int64_t taut_time_unix_secs(void) {
    return (int64_t)time(NULL);
}

int64_t taut_time_local_offset_secs(void) {
#if defined(_WIN32)
    TIME_ZONE_INFORMATION tzi;
    DWORD mode = GetTimeZoneInformation(&tzi);
    LONG total = (mode == TIME_ZONE_ID_DAYLIGHT) ? (tzi.Bias + tzi.DaylightBias) : (tzi.Bias + tzi.StandardBias);
    return -(int64_t)total * 60LL;
#else
    time_t now = time(NULL);
    struct tm lt;
    if (localtime_r(&now, &lt) != NULL) {
        return (int64_t)lt.tm_gmtoff;
    }
    return 0;
#endif
}

/* ===== Cross-OS Event Reactor (macOS kqueue / Linux epoll / Windows WSAPoll) ===== */
#if defined(_WIN32)
#define TN_WIN_REACTOR_MAX 1024
typedef struct {
    WSAPOLLFD pfds[TN_WIN_REACTOR_MAX];
    int64_t   tokens[TN_WIN_REACTOR_MAX];
    int       count;
} TnWinReactor;
#endif

int64_t taut_reactor_new(void) {
#ifdef __APPLE__
    return (int64_t)kqueue();
#elif defined(__linux__)
    return (int64_t)epoll_create1(EPOLL_CLOEXEC);
#elif defined(_WIN32)
    taut_wsa_ensure();
    TnWinReactor* wr = (TnWinReactor*)calloc(1, sizeof(TnWinReactor));
    return (int64_t)(uintptr_t)wr;
#else
    return -1;
#endif
}

int64_t taut_reactor_add(int64_t rfd, int64_t fd, int64_t mask, int64_t token) {
    if (rfd < 0 || fd < 0) return 0;
#ifdef __APPLE__
    struct kevent ch[2];
    struct kevent out_ev[2];
    int n = 0;
    if (mask & 1) {
        EV_SET(&ch[n], (uintptr_t)fd, EVFILT_READ, EV_ADD | EV_ENABLE | EV_RECEIPT, 0, 0, (void*)(uintptr_t)token);
        n++;
    } else {
        EV_SET(&ch[n], (uintptr_t)fd, EVFILT_READ, EV_DELETE | EV_RECEIPT, 0, 0, NULL);
        n++;
    }
    if (mask & 2) {
        EV_SET(&ch[n], (uintptr_t)fd, EVFILT_WRITE, EV_ADD | EV_ENABLE | EV_RECEIPT, 0, 0, (void*)(uintptr_t)token);
        n++;
    } else {
        EV_SET(&ch[n], (uintptr_t)fd, EVFILT_WRITE, EV_DELETE | EV_RECEIPT, 0, 0, NULL);
        n++;
    }
    int r = kevent((int)rfd, ch, n, out_ev, n, NULL);
    if (r < 0) return 0;
    for (int i = 0; i < r; i++) {
        if ((out_ev[i].flags & EV_ERROR) && out_ev[i].data != 0) {
            /* Deleting an unregistered filter returns ENOENT, which is expected when modifying mask. */
            if (!(out_ev[i].data == ENOENT &&
                  ((out_ev[i].filter == EVFILT_READ && !(mask & 1)) ||
                   (out_ev[i].filter == EVFILT_WRITE && !(mask & 2))))) {
                return 0;
            }
        }
    }
    return 1;
#elif defined(__linux__)
    struct epoll_event ev;
    ev.events = ((mask & 1) ? (EPOLLIN | EPOLLRDHUP) : 0) | ((mask & 2) ? EPOLLOUT : 0);
    ev.data.u64 = (uint64_t)token;
    if (epoll_ctl((int)rfd, EPOLL_CTL_ADD, (int)fd, &ev) == 0) return 1;
    if (errno == EEXIST) {
        return epoll_ctl((int)rfd, EPOLL_CTL_MOD, (int)fd, &ev) == 0 ? 1 : 0;
    }
    return 0;
#elif defined(_WIN32)
    TnWinReactor* wr = (TnWinReactor*)(uintptr_t)rfd;
    if (!wr || wr->count >= TN_WIN_REACTOR_MAX) return 0;
    SHORT ev = ((mask & 1) ? POLLRDNORM : 0) | ((mask & 2) ? POLLWRNORM : 0);
    for (int i = 0; i < wr->count; i++) {
        if (wr->pfds[i].fd == (SOCKET)fd) { wr->pfds[i].events = ev; wr->tokens[i] = token; return 1; }
    }
    wr->pfds[wr->count].fd = (SOCKET)fd;
    wr->pfds[wr->count].events = ev;
    wr->pfds[wr->count].revents = 0;
    wr->tokens[wr->count] = token;
    wr->count++;
    return 1;
#else
    (void)mask; (void)token;
    return 0;
#endif
}

int64_t taut_reactor_del(int64_t rfd, int64_t fd) {
    if (rfd < 0 || fd < 0) return 0;
#ifdef __APPLE__
    struct kevent ch[2];
    EV_SET(&ch[0], (uintptr_t)fd, EVFILT_READ, EV_DELETE, 0, 0, NULL);
    EV_SET(&ch[1], (uintptr_t)fd, EVFILT_WRITE, EV_DELETE, 0, 0, NULL);
    kevent((int)rfd, ch, 2, NULL, 0, NULL);
    return 1;
#elif defined(__linux__)
    epoll_ctl((int)rfd, EPOLL_CTL_DEL, (int)fd, NULL);
    return 1;
#elif defined(_WIN32)
    TnWinReactor* wr = (TnWinReactor*)(uintptr_t)rfd;
    if (!wr) return 0;
    for (int i = 0; i < wr->count; i++) {
        if (wr->pfds[i].fd == (SOCKET)fd) {
            wr->count--;
            if (i < wr->count) { wr->pfds[i] = wr->pfds[wr->count]; wr->tokens[i] = wr->tokens[wr->count]; }
            break;
        }
    }
    return 1;
#else
    return 0;
#endif
}

int64_t taut_reactor_wait(int64_t rfd, int64_t timeout_ms, int64_t max_events) {
    if (rfd < 0) return (int64_t)(uintptr_t)taut_rc_alloc_raw(5, 0, 1);
    int cap = (int)(max_events < 1 ? 1 : (max_events > 1024 ? 1024 : max_events));
#ifdef __APPLE__
    struct kevent evs[1024];
    int64_t deadline_ns = timeout_ms > 0 ? (taut_time_now_ns() + timeout_ms * 1000000LL) : 0;
    int n = 0;
    for (;;) {
        struct timespec ts;
        struct timespec* tsp = NULL;
        if (timeout_ms == 0) {
            ts.tv_sec = 0;
            ts.tv_nsec = 0;
            tsp = &ts;
        } else if (timeout_ms > 0) {
            int64_t rem_ns = deadline_ns - taut_time_now_ns();
            if (rem_ns <= 0) { n = 0; break; }
            ts.tv_sec = (time_t)(rem_ns / 1000000000LL);
            ts.tv_nsec = (long)(rem_ns % 1000000000LL);
            tsp = &ts;
        }
        n = kevent((int)rfd, NULL, 0, evs, cap, tsp);
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) n = 0;
        break;
    }
    TautObj* list = taut_rc_alloc_raw(5, (int64_t)n, (int64_t)(n > 0 ? n : 1));
    for (int i = 0; i < n; i++) {
        int64_t rev = 0;
        if (evs[i].filter == EVFILT_READ) rev |= 1;
        if (evs[i].filter == EVFILT_WRITE) rev |= 2;
        if (evs[i].flags & (EV_EOF | EV_ERROR)) rev |= 4;
        int64_t tok = (int64_t)(uintptr_t)evs[i].udata;
        list->fields[i] = (tok << 8) | rev;
    }
    return (int64_t)(uintptr_t)list;
#elif defined(__linux__)
    struct epoll_event evs[1024];
    int64_t deadline_ns = timeout_ms > 0 ? (taut_time_now_ns() + timeout_ms * 1000000LL) : 0;
    int n = 0;
    for (;;) {
        int wait_ms = (int)timeout_ms;
        if (timeout_ms > 0) {
            int64_t rem_ns = deadline_ns - taut_time_now_ns();
            if (rem_ns <= 0) { n = 0; break; }
            wait_ms = (int)((rem_ns + 999999LL) / 1000000LL);
        }
        n = epoll_wait((int)rfd, evs, cap, wait_ms);
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) n = 0;
        break;
    }
    TautObj* list = taut_rc_alloc_raw(5, (int64_t)n, (int64_t)(n > 0 ? n : 1));
    for (int i = 0; i < n; i++) {
        int64_t rev = 0;
        if (evs[i].events & EPOLLIN) rev |= 1;
        if (evs[i].events & EPOLLOUT) rev |= 2;
        if (evs[i].events & (EPOLLHUP | EPOLLERR)) rev |= 4;
        list->fields[i] = ((int64_t)evs[i].data.u64 << 8) | rev;
    }
    return (int64_t)(uintptr_t)list;
#elif defined(_WIN32)
    TnWinReactor* wr = (TnWinReactor*)(uintptr_t)rfd;
    if (!wr || wr->count <= 0) {
        if (timeout_ms > 0) Sleep((DWORD)timeout_ms);
        return (int64_t)(uintptr_t)taut_rc_alloc_raw(5, 0, 1);
    }
    int r = WSAPoll(wr->pfds, (ULONG)wr->count, (INT)timeout_ms);
    if (r <= 0) return (int64_t)(uintptr_t)taut_rc_alloc_raw(5, 0, 1);
    int64_t out_buf[1024];
    int n = 0;
    for (int i = 0; i < wr->count && n < cap; i++) {
        SHORT re = wr->pfds[i].revents;
        if (re == 0) continue;
        int64_t rev = 0;
        if (re & (POLLRDNORM | POLLIN)) rev |= 1;
        if (re & (POLLWRNORM | POLLOUT)) rev |= 2;
        if (re & (POLLHUP | POLLERR | POLLNVAL)) rev |= 4;
        out_buf[n++] = (wr->tokens[i] << 8) | rev;
    }
    TautObj* list = taut_rc_alloc_raw(5, (int64_t)n, (int64_t)(n > 0 ? n : 1));
    for (int i = 0; i < n; i++) list->fields[i] = out_buf[i];
    return (int64_t)(uintptr_t)list;
#else
    (void)rfd; (void)timeout_ms; (void)cap;
    return (int64_t)(uintptr_t)taut_rc_alloc_raw(5, 0, 1);
#endif
}

int64_t taut_reactor_close(int64_t rfd) {
#if defined(_WIN32)
    if (rfd > 0) free((TnWinReactor*)(uintptr_t)rfd);
#else
    if (rfd >= 0) close((int)rfd);
#endif
    return 0;
}
