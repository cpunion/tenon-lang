
#include <errno.h>
#include <sys/stat.h>
#if defined(_WIN32)
#  include <direct.h>
#  include <windows.h>
#  define taut_os_getcwd(buf, sz) _getcwd((buf), (int)(sz))
#  define taut_os_popen(cmd, m)   _popen((cmd), (m))
#  define taut_os_pclose(fp)      _pclose(fp)
#else
#  include <dirent.h>
#  include <sys/wait.h>
#  include <unistd.h>
#  define taut_os_getcwd(buf, sz) getcwd((buf), (sz))
#  define taut_os_popen(cmd, m)   popen((cmd), (m))
#  define taut_os_pclose(fp)      pclose(fp)
#endif

static int g_stdin_eof = 0;
static int g_file_ok = 1;
static int64_t g_exec_exit_code = 0;
static char* g_exec_stderr_buf = NULL;
static size_t g_exec_stderr_len = 0;

#define TAUT_MAX_OPEN_FILES 1024
static FILE* g_open_files[TAUT_MAX_OPEN_FILES];

static int64_t taut_os_make_bytes(const uint8_t* data, size_t n) {
    int64_t words = ((int64_t)n + 7) / 8;
    if (words < 1) words = 1;
    TautObj* obj = taut_rc_alloc_raw(10, (int64_t)n, words);
    if (n > 0 && data) memcpy(obj->fields, data, n);
    return (int64_t)(uintptr_t)obj;
}

static char* taut_cstr_copy(int64_t s) {
    if (s == 0) {
        char* empty = (char*)malloc(1);
        empty[0] = '\0';
        return empty;
    }
    TautObj* hdr = (TautObj*)(uintptr_t)s;
    size_t n = (size_t)hdr->len;
    char* out = (char*)malloc(n + 1);
    if (n > 0) memcpy(out, (const void*)hdr->fields, n);
    out[n] = '\0';
    return out;
}

int64_t taut_sys_write_stdout(int64_t s) {
    if (s == 0) return 0;
    TautObj* hdr = (TautObj*)(uintptr_t)s;
    if (hdr->len > 0) {
        fwrite((const void*)hdr->fields, 1, (size_t)hdr->len, stdout);
        fflush(stdout);
    }
    return hdr->len;
}

int64_t taut_sys_read_line(void) {
    size_t cap = 256, len = 0;
    char* buf = (char*)malloc(cap);
    int ch;
    while ((ch = fgetc(stdin)) != EOF) {
        if (ch == '\n') break;
        if (len + 1 >= cap) {
            cap *= 2;
            buf = (char*)realloc(buf, cap);
        }
        buf[len++] = (char)ch;
    }
    if (ch == EOF && len == 0) {
        g_stdin_eof = 1;
        free(buf);
        return taut_text_new(0, 0);
    }
    g_stdin_eof = 0;
    if (len > 0 && buf[len - 1] == '\r') len--;
    int64_t res = taut_text_new((int64_t)(uintptr_t)buf, (int64_t)len);
    free(buf);
    return res;
}

int64_t taut_sys_is_eof(void) { return g_stdin_eof ? 1 : 0; }

int64_t taut_sys_env(int64_t key) {
    char* k = taut_cstr_copy(key);
    const char* v = getenv(k);
    free(k);
    if (!v) return taut_text_new(0, 0);
    return taut_text_new((int64_t)(uintptr_t)v, (int64_t)strlen(v));
}

int64_t taut_sys_cwd(void) {
    char buf[4096];
    if (!taut_os_getcwd(buf, sizeof(buf))) return taut_text_new((int64_t)(uintptr_t)".", 1);
    return taut_text_new((int64_t)(uintptr_t)buf, (int64_t)strlen(buf));
}

int64_t taut_sys_read_file(int64_t path) {
    char* p = taut_cstr_copy(path);
    FILE* f = fopen(p, "rb");
    if (!f) {
        g_file_ok = 0;
        char msg[256];
        int ml = snprintf(msg, sizeof(msg), "%s", strerror(errno));
        free(p);
        return taut_text_new((int64_t)(uintptr_t)msg, (int64_t)ml);
    }
    free(p);
    size_t cap = 4096, len = 0;
    char* buf = (char*)malloc(cap);
    size_t n;
    while ((n = fread(buf + len, 1, cap - len, f)) > 0) {
        len += n;
        if (len == cap) {
            cap *= 2;
            buf = (char*)realloc(buf, cap);
        }
    }
    fclose(f);
    g_file_ok = 1;
    int64_t res = taut_text_new((int64_t)(uintptr_t)buf, (int64_t)len);
    free(buf);
    return res;
}

int64_t taut_sys_file_ok(void) { return g_file_ok ? 1 : 0; }

int64_t taut_sys_write_file(int64_t path, int64_t content) {
    char* p = taut_cstr_copy(path);
    FILE* f = fopen(p, "wb");
    free(p);
    if (!f) {
        g_file_ok = 0;
        return 0;
    }
    int ok = 1;
    if (content != 0) {
        TautObj* hdr = (TautObj*)(uintptr_t)content;
        if (hdr->len > 0) {
            ok = fwrite((const void*)hdr->fields, 1, (size_t)hdr->len, f) == (size_t)hdr->len;
        }
    }
    if (fclose(f) != 0) ok = 0;
    g_file_ok = ok;
    return ok ? 1 : 0;
}

int64_t taut_sys_exec(int64_t cmd) {
    char* c = taut_cstr_copy(cmd);
    size_t clen = strlen(c);
    char* wrapped = (char*)malloc(clen + 16);
    snprintf(wrapped, clen + 16, "%s 2>&1", c);
    free(c);
    FILE* fp = taut_os_popen(wrapped, "r");
    free(wrapped);
    if (!fp) {
        g_exec_exit_code = -1;
        return taut_text_new(0, 0);
    }
    size_t cap = 4096, len = 0;
    char* buf = (char*)malloc(cap);
    size_t n;
    while ((n = fread(buf + len, 1, cap - len, fp)) > 0) {
        len += n;
        if (len == cap) {
            cap *= 2;
            buf = (char*)realloc(buf, cap);
        }
    }
    int st = taut_os_pclose(fp);
#if defined(_WIN32)
    g_exec_exit_code = (st >= 0) ? (int64_t)st : -1;
#else
    if (WIFEXITED(st)) g_exec_exit_code = WEXITSTATUS(st);
    else g_exec_exit_code = -1;
#endif
    int64_t res = taut_text_new((int64_t)(uintptr_t)buf, (int64_t)len);
    free(buf);
    return res;
}

int64_t taut_sys_exec_exit_code(void) { return g_exec_exit_code; }

int64_t taut_sys_write_stderr(int64_t s) {
    if (s == 0) return 0;
    TautObj* hdr = (TautObj*)(uintptr_t)s;
    if (hdr->len > 0) {
        fwrite((const void*)hdr->fields, 1, (size_t)hdr->len, stderr);
        fflush(stderr);
    }
    return hdr->len;
}

int64_t taut_sys_set_env(int64_t key, int64_t val) {
    char* k = taut_cstr_copy(key);
    char* v = taut_cstr_copy(val);
    int ok = 0;
    if (k[0] != '\0' && strchr(k, '=') == NULL) {
#if defined(_WIN32)
        ok = (_putenv_s(k, v) == 0);
#else
        ok = (setenv(k, v, 1) == 0);
#endif
    }
    free(k);
    free(v);
    return ok ? 1 : 0;
}

int64_t taut_sys_exec_stderr(void) {
    if (!g_exec_stderr_buf || g_exec_stderr_len == 0) return taut_text_new(0, 0);
    return taut_text_new((int64_t)(uintptr_t)g_exec_stderr_buf, (int64_t)g_exec_stderr_len);
}

#if !defined(_WIN32)
static char* taut_read_fd_all(int fd, size_t* out_len) {
    size_t cap = 4096, len = 0;
    char* buf = (char*)malloc(cap);
    for (;;) {
        if (len == cap) { cap *= 2; buf = (char*)realloc(buf, cap); }
        ssize_t n = read(fd, buf + len, cap - len);
        if (n < 0) { if (errno == EINTR) continue; break; }
        if (n == 0) break;
        len += (size_t)n;
    }
    *out_len = len;
    return buf;
}
#endif

int64_t taut_sys_exec_args(int64_t prog, int64_t args_list) {
    char* p = taut_cstr_copy(prog);
    int64_t argc = 0;
    TautObj* lh = (TautObj*)(uintptr_t)args_list;
    if (lh) argc = lh->len;
    if (g_exec_stderr_buf) { free(g_exec_stderr_buf); g_exec_stderr_buf = NULL; g_exec_stderr_len = 0; }
#if !defined(_WIN32)
    char** argv = (char**)malloc(sizeof(char*) * (size_t)(argc + 2));
    argv[0] = p;
    for (int64_t i = 0; i < argc; i++) {
        argv[i + 1] = taut_cstr_copy(lh->fields[i]);
    }
    argv[argc + 1] = NULL;
    int out_pipe[2], err_pipe[2];
    if (pipe(out_pipe) != 0 || pipe(err_pipe) != 0) {
        g_exec_exit_code = -1;
        for (int64_t i = 0; i <= argc; i++) free(argv[i]);
        free(argv);
        return taut_text_new(0, 0);
    }
    pid_t pid = fork();
    if (pid == 0) {
        dup2(out_pipe[1], STDOUT_FILENO);
        dup2(err_pipe[1], STDERR_FILENO);
        close(out_pipe[0]); close(out_pipe[1]);
        close(err_pipe[0]); close(err_pipe[1]);
        execvp(argv[0], argv);
        _exit(127);
    }
    close(out_pipe[1]);
    close(err_pipe[1]);
    size_t out_len = 0;
    char* out_buf = taut_read_fd_all(out_pipe[0], &out_len);
    g_exec_stderr_buf = taut_read_fd_all(err_pipe[0], &g_exec_stderr_len);
    close(out_pipe[0]);
    close(err_pipe[0]);
    int st = 0;
    if (pid > 0) {
        while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
        if (WIFEXITED(st)) g_exec_exit_code = WEXITSTATUS(st);
        else g_exec_exit_code = -1;
    } else {
        g_exec_exit_code = -1;
    }
    for (int64_t i = 0; i <= argc; i++) free(argv[i]);
    free(argv);
    int64_t res = taut_text_new((int64_t)(uintptr_t)out_buf, (int64_t)out_len);
    free(out_buf);
    return res;
#else
    /* Windows fallback: quote argv and delegate to _popen */
    size_t cap = strlen(p) + 64;
    for (int64_t i = 0; i < argc; i++) {
        TautObj* a = (TautObj*)(uintptr_t)lh->fields[i];
        cap += (a ? (size_t)a->len : 0) + 4;
    }
    char* cmd = (char*)malloc(cap);
    size_t pos = (size_t)snprintf(cmd, cap, "\"%s\"", p);
    for (int64_t i = 0; i < argc; i++) {
        char* as = taut_cstr_copy(lh->fields[i]);
        pos += (size_t)snprintf(cmd + pos, cap - pos, " \"%s\"", as);
        free(as);
    }
    free(p);
    int64_t cmd_t = taut_text_new((int64_t)(uintptr_t)cmd, (int64_t)pos);
    free(cmd);
    int64_t out = taut_sys_exec(cmd_t);
    taut_rc_dec(cmd_t);
    return out;
#endif
}

static int taut_mkdir_one(const char* path) {
#if defined(_WIN32)
    return _mkdir(path);
#else
    return mkdir(path, 0755);
#endif
}

static int taut_mkdir_p(const char* path) {
    if (!path || !path[0]) return 0;
    char* tmp = strdup(path);
    size_t len = strlen(tmp);
    while (len > 1 && (tmp[len - 1] == '/' || tmp[len - 1] == '\\')) {
        tmp[--len] = '\0';
    }
    for (char* p = tmp + 1; *p; p++) {
        if (*p == '/' || *p == '\\') {
            char saved = *p;
            *p = '\0';
            if (taut_mkdir_one(tmp) != 0 && errno != EEXIST) {
                /* ignore if intermediate exists */
            }
            *p = saved;
        }
    }
    int rc = taut_mkdir_one(tmp);
    int ok = (rc == 0 || errno == EEXIST);
    free(tmp);
    return ok;
}

int64_t taut_sys_fs_open(int64_t path, int64_t mode) {
    char* p = taut_cstr_copy(path);
    char* m = taut_cstr_copy(mode);
    const char* cm = NULL;
    if (strcmp(m, "r") == 0 || strcmp(m, "rb") == 0) cm = "rb";
    else if (strcmp(m, "w") == 0 || strcmp(m, "wb") == 0) cm = "wb";
    else if (strcmp(m, "a") == 0 || strcmp(m, "ab") == 0) cm = "ab";
    else if (strcmp(m, "rw") == 0 || strcmp(m, "r+") == 0 || strcmp(m, "r+b") == 0) cm = "r+b";
    else if (strcmp(m, "c") == 0 || strcmp(m, "w+") == 0 || strcmp(m, "w+b") == 0) cm = "w+b";
    else if (strcmp(m, "rwc") == 0) cm = "r+b";
    FILE* fp = NULL;
    if (cm) {
        fp = fopen(p, cm);
        if (!fp && strcmp(m, "rwc") == 0) fp = fopen(p, "w+b");
    }
    free(p);
    free(m);
    if (!fp) return -1;
    for (int i = 1; i < TAUT_MAX_OPEN_FILES; i++) {
        if (g_open_files[i] == NULL) {
            g_open_files[i] = fp;
            return (int64_t)i;
        }
    }
    fclose(fp);
    return -1;
}

int64_t taut_sys_fs_read_bytes(int64_t fd, int64_t max_bytes) {
    if (fd < 1 || fd >= TAUT_MAX_OPEN_FILES || !g_open_files[fd] || max_bytes <= 0) {
        return taut_os_make_bytes(NULL, 0);
    }
    size_t cap = (size_t)(max_bytes > 16777216 ? 16777216 : max_bytes);
    uint8_t* buf = (uint8_t*)malloc(cap);
    size_t n = fread(buf, 1, cap, g_open_files[fd]);
    int64_t out = taut_os_make_bytes(buf, n);
    free(buf);
    return out;
}

int64_t taut_sys_fs_write_bytes(int64_t fd, int64_t data_obj) {
    if (fd < 1 || fd >= TAUT_MAX_OPEN_FILES || !g_open_files[fd] || data_obj == 0) return -1;
    TautObj* hdr = (TautObj*)(uintptr_t)data_obj;
    if (hdr->len <= 0) return 0;
    size_t n = fwrite((const void*)hdr->fields, 1, (size_t)hdr->len, g_open_files[fd]);
    return (int64_t)n;
}

int64_t taut_sys_fs_seek(int64_t fd, int64_t offset, int64_t whence) {
    if (fd < 1 || fd >= TAUT_MAX_OPEN_FILES || !g_open_files[fd]) return -1;
    int w = (whence == 0) ? SEEK_SET : ((whence == 1) ? SEEK_CUR : ((whence == 2) ? SEEK_END : -1));
    if (w < 0) return -1;
#if defined(_WIN32)
    if (_fseeki64(g_open_files[fd], offset, w) != 0) return -1;
    return (int64_t)_ftelli64(g_open_files[fd]);
#else
    if (fseeko(g_open_files[fd], (off_t)offset, w) != 0) return -1;
    return (int64_t)ftello(g_open_files[fd]);
#endif
}

int64_t taut_sys_fs_flush(int64_t fd) {
    if (fd < 1 || fd >= TAUT_MAX_OPEN_FILES || !g_open_files[fd]) return 0;
    return fflush(g_open_files[fd]) == 0 ? 1 : 0;
}

int64_t taut_sys_fs_close(int64_t fd) {
    if (fd < 1 || fd >= TAUT_MAX_OPEN_FILES || !g_open_files[fd]) return 0;
    FILE* fp = g_open_files[fd];
    g_open_files[fd] = NULL;
    return fclose(fp) == 0 ? 1 : 0;
}

int64_t taut_sys_fs_read_file_bytes(int64_t path) {
    char* p = taut_cstr_copy(path);
    FILE* f = fopen(p, "rb");
    free(p);
    if (!f) { g_file_ok = 0; return taut_os_make_bytes(NULL, 0); }
    size_t cap = 4096, len = 0;
    uint8_t* buf = (uint8_t*)malloc(cap);
    size_t n;
    while ((n = fread(buf + len, 1, cap - len, f)) > 0) {
        len += n;
        if (len == cap) { cap *= 2; buf = (uint8_t*)realloc(buf, cap); }
    }
    fclose(f);
    g_file_ok = 1;
    int64_t res = taut_os_make_bytes(buf, len);
    free(buf);
    return res;
}

int64_t taut_sys_fs_write_file_bytes(int64_t path, int64_t data_obj) {
    char* p = taut_cstr_copy(path);
    char* slash = strrchr(p, '/');
    if (slash && slash != p) {
        *slash = '\0';
        taut_mkdir_p(p);
        *slash = '/';
    }
    FILE* f = fopen(p, "wb");
    free(p);
    if (!f) { g_file_ok = 0; return 0; }
    int ok = 1;
    if (data_obj != 0) {
        TautObj* hdr = (TautObj*)(uintptr_t)data_obj;
        if (hdr->len > 0) {
            ok = fwrite((const void*)hdr->fields, 1, (size_t)hdr->len, f) == (size_t)hdr->len;
        }
    }
    if (fclose(f) != 0) ok = 0;
    g_file_ok = ok;
    return ok ? 1 : 0;
}

int64_t taut_sys_fs_exists(int64_t path) {
    char* p = taut_cstr_copy(path);
    struct stat st;
    int ok = (stat(p, &st) == 0);
    free(p);
    return ok ? 1 : 0;
}

int64_t taut_sys_fs_is_dir(int64_t path) {
    char* p = taut_cstr_copy(path);
    struct stat st;
    int ok = (stat(p, &st) == 0 && S_ISDIR(st.st_mode));
    free(p);
    return ok ? 1 : 0;
}

int64_t taut_sys_fs_is_file(int64_t path) {
    char* p = taut_cstr_copy(path);
    struct stat st;
    int ok = (stat(p, &st) == 0 && S_ISREG(st.st_mode));
    free(p);
    return ok ? 1 : 0;
}

int64_t taut_sys_fs_file_size(int64_t path) {
    char* p = taut_cstr_copy(path);
    struct stat st;
    int64_t sz = (stat(p, &st) == 0) ? (int64_t)st.st_size : -1;
    free(p);
    return sz;
}

int64_t taut_sys_fs_mtime_ms(int64_t path) {
    char* p = taut_cstr_copy(path);
    struct stat st;
    int64_t ms = (stat(p, &st) == 0) ? ((int64_t)st.st_mtime * 1000LL) : -1;
    free(p);
    return ms;
}

int64_t taut_sys_fs_mkdir_all(int64_t path) {
    char* p = taut_cstr_copy(path);
    int ok = taut_mkdir_p(p);
    free(p);
    return ok ? 1 : 0;
}

int64_t taut_sys_fs_remove_file(int64_t path) {
    char* p = taut_cstr_copy(path);
    int ok = (remove(p) == 0);
    free(p);
    return ok ? 1 : 0;
}

static int taut_rm_rf(const char* path) {
#if !defined(_WIN32)
    struct stat st;
    if (lstat(path, &st) != 0) return 0;
    if (!S_ISDIR(st.st_mode)) return unlink(path) == 0;
    DIR* d = opendir(path);
    if (!d) return 0;
    struct dirent* ent;
    int ok = 1;
    while ((ent = readdir(d)) != NULL) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
        size_t clen = strlen(path) + strlen(ent->d_name) + 2;
        char* child = (char*)malloc(clen);
        snprintf(child, clen, "%s/%s", path, ent->d_name);
        if (!taut_rm_rf(child)) ok = 0;
        free(child);
    }
    closedir(d);
    return (rmdir(path) == 0) && ok;
#else
    return _rmdir(path) == 0 || remove(path) == 0;
#endif
}

int64_t taut_sys_fs_remove_dir_all(int64_t path) {
    char* p = taut_cstr_copy(path);
    int ok = taut_rm_rf(p);
    free(p);
    return ok ? 1 : 0;
}

int64_t taut_sys_fs_rename(int64_t src, int64_t dst) {
    char* s = taut_cstr_copy(src);
    char* d = taut_cstr_copy(dst);
    int ok = (rename(s, d) == 0);
    free(s);
    free(d);
    return ok ? 1 : 0;
}

static int taut_cstr_cmp(const void* a, const void* b) {
    return strcmp(*(const char* const*)a, *(const char* const*)b);
}

int64_t taut_sys_fs_read_dir(int64_t path) {
    char* p = taut_cstr_copy(path);
    size_t cap = 16, n = 0;
    char** names = (char**)malloc(sizeof(char*) * cap);
#if !defined(_WIN32)
    DIR* d = opendir(p);
    if (d) {
        struct dirent* ent;
        while ((ent = readdir(d)) != NULL) {
            if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
            if (n == cap) { cap *= 2; names = (char**)realloc(names, sizeof(char*) * cap); }
            names[n++] = strdup(ent->d_name);
        }
        closedir(d);
    }
#endif
    free(p);
    if (n > 1) qsort(names, n, sizeof(char*), taut_cstr_cmp);
    TautObj* list = taut_rc_alloc_raw(4, (int64_t)n, (int64_t)(n > 0 ? n : 1));
    list->rc_mask = UINT64_MAX;
    for (size_t i = 0; i < n; i++) {
        list->fields[i] = taut_text_new((int64_t)(uintptr_t)names[i], (int64_t)strlen(names[i]));
        free(names[i]);
    }
    free(names);
    return (int64_t)(uintptr_t)list;
}
