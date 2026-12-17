/* Server-backed generation (M1 spike). See srvgen.h. */
#include "srvgen.h"
#include "util.h"      /* jx_get_string */
#include "backend.h"   /* backend_active — which llama-server binary to run */
#include "ggufkv.h"    /* gguf_is_ple_table — spot a standalone PLE table */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <time.h>
#include <signal.h>
#include <sys/wait.h>
#include <dirent.h>
#include <strings.h>
#include <sys/stat.h>
#include <fcntl.h>

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

static pid_t srvgen_wait_health(pid_t pid, int port, int timeout_s);

/* JSON-escape a string (no surrounding quotes). Caller frees. */
static char *json_escape(const char *s) {
    size_t n = strlen(s), cap = n * 2 + 16, k = 0;
    char *o = malloc(cap);
    if (!o) return NULL;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char) s[i];
        if (k + 8 > cap) { cap *= 2; char *t = realloc(o, cap); if (!t) { free(o); return NULL; } o = t; }
        switch (c) {
            case '"':  o[k++] = '\\'; o[k++] = '"';  break;
            case '\\': o[k++] = '\\'; o[k++] = '\\'; break;
            case '\n': o[k++] = '\\'; o[k++] = 'n';  break;
            case '\r': o[k++] = '\\'; o[k++] = 'r';  break;
            case '\t': o[k++] = '\\'; o[k++] = 't';  break;
            default:
                if (c < 0x20) k += (size_t) snprintf(o + k, 8, "\\u%04x", c);
                else o[k++] = (char) c;
        }
    }
    o[k] = 0;
    return o;
}

pid_t srvgen_spawn(const char *server_bin, const char *model_path, int ngl, int ctx,
                   const char *extra, int port, const char *logpath, int timeout_s) {
    char nglbuf[16], ctxbuf[16], portbuf[16];
    snprintf(nglbuf,  sizeof nglbuf,  "%d", ngl);
    snprintf(ctxbuf,  sizeof ctxbuf,  "%d", ctx);
    snprintf(portbuf, sizeof portbuf, "%d", port);

    /* base argv + up to 24 tokens from `extra` (space-split) */
    char *argv[48];
    int a = 0;
    argv[a++] = (char *) server_bin;
    argv[a++] = "-m";   argv[a++] = (char *) model_path;
    argv[a++] = "-ngl"; argv[a++] = nglbuf;
    argv[a++] = "-c";   argv[a++] = ctxbuf;
    argv[a++] = "--host"; argv[a++] = "127.0.0.1";
    argv[a++] = "--port"; argv[a++] = portbuf;

    char *extra_copy = extra ? strdup(extra) : NULL;
    if (extra_copy) {
        char *save = NULL, *tok = strtok_r(extra_copy, " ", &save);
        while (tok && a < 46) { argv[a++] = tok; tok = strtok_r(NULL, " ", &save); }
    }
    argv[a] = NULL;

    pid_t pid = fork();
    if (pid < 0) { free(extra_copy); return -1; }
    if (pid == 0) {
        /* child: redirect stdout+stderr to the log, then exec the server */
        int fd = open(logpath, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd >= 0) { dup2(fd, 1); dup2(fd, 2); close(fd); }
        setsid();  /* own process group so srvgen_kill can't miss it */
        execvp(server_bin, argv);
        _exit(127);
    }
    free(extra_copy);

    return srvgen_wait_health(pid, port, timeout_s);
}

/* Poll /health on 127.0.0.1:port until OK (returns pid) or the child dies /
 * timeout elapses (kills it, returns -1). Shared by both spawn paths. */
static pid_t srvgen_wait_health(pid_t pid, int port, int timeout_s) {
    char cmd[256];
    snprintf(cmd, sizeof cmd,
             "curl -sf -o /dev/null http://127.0.0.1:%d/health", port);
    for (int i = 0; i < timeout_s; i++) {
        int st; if (waitpid(pid, &st, WNOHANG) == pid) return -1;   /* child died */
        if (system(cmd) == 0) return pid;                            /* ready */
        sleep(1);
    }
    srvgen_kill(pid);
    return -1;
}

/* A vision model ships its projector as a SEPARATE gguf beside the weights, and
 * llama-server will not accept an image without it: view_image against a local
 * model failed the whole request with "image input is not supported - hint: you
 * may need to provide the mmproj", which ends the turn rather than degrading.
 * The file is always a sibling named mmproj*.gguf, so find it instead of asking
 * the user to know about it. Writes the path into `out` and returns 1 if found. */
int srvgen_find_mmproj(const char *model_path, char *out, size_t outn) {
    if (out && outn) out[0] = '\0';
    if (!model_path || !*model_path || !out) return 0;
    char dir[1024];
    snprintf(dir, sizeof dir, "%s", model_path);
    char *slash = strrchr(dir, '/');
    if (!slash) return 0;
    *slash = '\0';
    /* The model itself must not be mistaken for its own projector. */
    const char *base = slash + 1;
    if (strncasecmp(base, "mmproj", 6) == 0) return 0;

    DIR *d = opendir(dir);
    if (!d) return 0;
    int found = 0;
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        if (strncasecmp(e->d_name, "mmproj", 6) != 0) continue;
        const char *dot = strrchr(e->d_name, '.');
        if (!dot || strcasecmp(dot, ".gguf") != 0) continue;
        snprintf(out, outn, "%s/%s", dir, e->d_name);
        found = 1;
        break;
    }
    closedir(d);
    return found;
}

/* Is a part of `model_path`'s split set missing from disk? A split model is named
 * <stem>-00001-of-0000N.gguf. Qwen4 publishes its per-layer-embedding table as the
 * last part, but stores it once for every quant (in an ngram/ subfolder), so the
 * numbered part never sits next to the model: that gap is the signal to look for
 * the table. Returns 1 when some part 2..N is absent, else 0. */
static int split_part_missing(const char *model_path) {
    size_t len = strlen(model_path);
    if (len < 20 || strcmp(model_path + len - 5, ".gguf") != 0) return 0;
    /* ...-XXXXX-of-YYYYY.gguf: walk back over "YYYYY", "-of-", "XXXXX". */
    const char *end = model_path + len - 5;             /* at ".gguf" */
    const char *p = end;
    while (p > model_path && p[-1] >= '0' && p[-1] <= '9') p--;
    int wn = (int) (end - p);
    if (wn == 0 || p - model_path < 5 || strncmp(p - 4, "-of-", 4) != 0) return 0;
    const char *q = p - 4;                              /* at "-of-" */
    const char *ip = q;
    while (ip > model_path && ip[-1] >= '0' && ip[-1] <= '9') ip--;
    int wi = (int) (q - ip);
    if (wi == 0 || ip == model_path || ip[-1] != '-') return 0;
    int n = atoi(p);
    if (n < 2 || n > 999) return 0;
    for (int k = 1; k <= n; k++) {
        char part[1200];
        snprintf(part, sizeof part, "%.*s%0*d-of-%.*s.gguf",
                 (int) (ip - model_path), model_path, wi, k, wn, p);
        if (strcmp(part, model_path) == 0) continue;
        if (access(part, R_OK) != 0) return 1;
    }
    return 0;
}

/* Consider one candidate file for the PLE table; keep the largest (the table's
 * precision is the only difference between copies, and bigger = closer to the
 * checkpoint: Qwen4's card measured everything with the BF16 one). */
static void ple_consider(const char *path, const char *model_path,
                         char *out, size_t outn, off_t *best) {
    size_t l = strlen(path);
    if (l < 5 || strcasecmp(path + l - 5, ".gguf") != 0) return;
    if (strcmp(path, model_path) == 0) return;
    struct stat st;
    if (stat(path, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= *best) return;
    if (!gguf_is_ple_table(path)) return;
    *best = st.st_size;
    snprintf(out, outn, "%s", path);
}

int srvgen_find_ple(const char *model_path, char *out, size_t outn) {
    if (out && outn) out[0] = '\0';
    if (!model_path || !*model_path || !out) return 0;
    if (!split_part_missing(model_path)) return 0;
    char dir[1024];
    snprintf(dir, sizeof dir, "%s", model_path);
    char *slash = strrchr(dir, '/');
    if (!slash) return 0;
    *slash = '\0';
    off_t best = 0;
    /* The model's folder and its immediate subfolders (Qwen4: ngram/). */
    DIR *d = opendir(dir);
    if (!d) return 0;
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        if (e->d_name[0] == '.') continue;
        char p[1400];
        snprintf(p, sizeof p, "%s/%s", dir, e->d_name);
        struct stat st;
        if (stat(p, &st) != 0) continue;
        if (S_ISREG(st.st_mode)) { ple_consider(p, model_path, out, outn, &best); continue; }
        if (!S_ISDIR(st.st_mode)) continue;
        DIR *sd = opendir(p);
        if (!sd) continue;
        struct dirent *se;
        while ((se = readdir(sd)) != NULL) {
            if (se->d_name[0] == '.') continue;
            char sp[1700];
            snprintf(sp, sizeof sp, "%s/%s", p, se->d_name);
            ple_consider(sp, model_path, out, outn, &best);
        }
        closedir(sd);
    }
    closedir(d);
    return best > 0;
}

int srvgen_write_launch_script(const SrvLaunch *cfg, const char *path) {
    if (!cfg || !path) return -1;
    /* Best-effort create of the parent dir (e.g. .basi/). */
    char dir[768]; snprintf(dir, sizeof dir, "%s", path);
    char *slash = strrchr(dir, '/');
    if (slash) { *slash = 0; if (dir[0]) mkdir(dir, 0755); }   /* ignore EEXIST */

    FILE *f = fopen(path, "w");
    if (!f) return -1;
    const char *host = (cfg->host && *cfg->host) ? cfg->host : "127.0.0.1";
    const char *bin  = (cfg->server_bin && *cfg->server_bin) ? cfg->server_bin
                       : backend_active()->server_bin;
    const char *model = cfg->model_path ? cfg->model_path : "";
    fprintf(f, "#!/usr/bin/env bash\n");
    fprintf(f, "# Generated by BASI-CLI — how to run llama-server for this model.\n");
    fprintf(f, "# Edit freely and run standalone; BASI execs this to launch the server.\n");
    fprintf(f, "# Keep --host/--port matching what BASI connects to (%s:%d).\n", host, cfg->port);
    fprintf(f, "# BASI-MODEL: %s\n", model);
    /* Which declared llama-server binary this script was composed for. BASI reuses
     * the script only when BOTH markers still match, so switching backend on an
     * unchanged model regenerates instead of silently re-running the old binary. */
    if (cfg->backend_name && *cfg->backend_name)
        fprintf(f, "# BASI-BACKEND: %s\n", cfg->backend_name);
    fprintf(f, "\n");
    /* A SYCL build cannot even load outside the oneAPI env, and a desktop shell
     * rarely has it; source it here so picking SYCL just works. */
    if (backend_bin_needs_oneapi(bin))
        fprintf(f, ". /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1\n\n");
    fprintf(f, "exec \"%s\" \\\n", bin);
    fprintf(f, "  -m \"%s\" \\\n", model);
    /* ngl < 0: leave -ngl out so llama-server's --fit (on by default) picks the
     * GPU/RAM split itself — an explicit -ngl switches the fit off. */
    if (cfg->ngl >= 0) fprintf(f, "  -ngl %d -c %d \\\n", cfg->ngl, cfg->ctx);
    else               fprintf(f, "  -c %d \\\n", cfg->ctx);
    /* Vision, when the model brought a projector. Without this llama-server
     * rejects every image outright and the agent's view_image dies mid-turn. */
    {
        char mmproj[1024];
        if (srvgen_find_mmproj(model, mmproj, sizeof mmproj))
            fprintf(f, "  --mmproj \"%s\" \\\n", mmproj);
    }
    /* Per-layer-embedding table kept as its own file (Qwen4's n-gram table). It
     * stays on the SSD: llama-server reads its rows on demand (--lazy-mode auto,
     * for tensors over 4 GiB), so it costs neither VRAM nor RAM. ple_path NULL =
     * find it beside the model, "" = none, else the file the user named. */
    {
        char ple[1024];
        const char *use = NULL;
        if (cfg->ple_path) use = *cfg->ple_path ? cfg->ple_path : NULL;
        else if (srvgen_find_ple(model, ple, sizeof ple)) use = ple;
        if (use) fprintf(f, "  --ple \"%s\" \\\n", use);
    }
    /* Per-binary defaults from the backend config (e.g. "-b 2048 -ub 2048": ubatch
     * is the prefill lever, worth more on SYCL than on Vulkan). */
    if (cfg->extra_flags && *cfg->extra_flags) fprintf(f, "  %s \\\n", cfg->extra_flags);
    /* Experts to system RAM, attention layers to the GPU. Emitted for MoE models
     * because it is both faster and smaller than fitting whole layers. */
    if (cfg->cpu_moe) fprintf(f, "  --cpu-moe \\\n");
    fprintf(f, "  --host %s --port %d", host, cfg->port);
    /* --kv-unified keeps each slot at the FULL -c; without it -c is split N ways. */
    if (cfg->n_parallel > 1) fprintf(f, " \\\n  -np %d --kv-unified", cfg->n_parallel);
    if (cfg->flash_attn) fprintf(f, " \\\n  -fa on");
    else if (cfg->fa_off) fprintf(f, " \\\n  -fa off");
    if (cfg->spec_type && *cfg->spec_type)
        fprintf(f, " \\\n  --spec-type %s --spec-draft-n-max %d", cfg->spec_type, cfg->spec_nmax);
    if (cfg->jinja) fprintf(f, " \\\n  --jinja");
    if (cfg->reasoning_format && *cfg->reasoning_format)
        fprintf(f, " \\\n  --reasoning-format %s", cfg->reasoning_format);
    fprintf(f, "\n");
    fclose(f);
    chmod(path, 0755);
    return 0;
}

int srvgen_script_has_slots(const char *path, int need) {
    if (!path || need <= 1) return 1;          /* single slot: nothing required */
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    int slots = 0, unified = 0;
    char line[1024];
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '#') continue;          /* the doc comments mention the flags */
        if (strstr(line, "--kv-unified")) unified = 1;
        const char *np = strstr(line, "-np ");
        if (np) slots = atoi(np + 4);
        else if ((np = strstr(line, "--parallel ")) != NULL) slots = atoi(np + 11);
    }
    fclose(f);
    return slots >= need && unified;
}

/* Read a "# <key>: value" marker from a launch script into `out`.
 * Returns 1 if the marker exists, 0 if the file or the marker is absent. */
static int read_script_marker(const char *path, const char *key,
                              char *out, size_t outn) {
    if (out && outn) out[0] = '\0';
    if (!path || !key) return 0;
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    char line[1024]; int found = 0;
    while (fgets(line, sizeof line, f)) {
        char *m = strstr(line, key);
        if (!m) continue;
        m += strlen(key);
        while (*m == ' ') m++;
        size_t len = strlen(m);
        while (len > 0 && (m[len-1]=='\n' || m[len-1]=='\r' || m[len-1]==' ')) len--;
        if (out && outn) { if (len >= outn) len = outn - 1; memcpy(out, m, len); out[len] = '\0'; }
        found = 1;
        break;
    }
    fclose(f);
    return found;
}

int srvgen_script_matches(const char *path, const char *model_path) {
    if (!path || !model_path) return 0;
    char got[1024];
    if (!read_script_marker(path, "# BASI-MODEL:", got, sizeof got)) return 0;
    return strcmp(got, model_path) == 0;
}

int srvgen_script_backend_matches(const char *path, const char *backend_name) {
    if (!path || !backend_name || !*backend_name) return 1;
    char got[128];
    /* No marker means a hand-written script or one predating backend selection.
     * BASI's contract is that an edited script is honored, so this counts as a
     * match rather than silently overwriting the user's work. main.c warns if such
     * a script doesn't actually name the selected binary. */
    if (!read_script_marker(path, "# BASI-BACKEND:", got, sizeof got)) return 1;
    return strcmp(got, backend_name) == 0;
}

int srvgen_script_params(const char *path, int *ngl, int *ctx) {
    if (!path) return 0;
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    char line[2048];
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '#') continue;
        char *save = NULL;
        for (char *tok = strtok_r(line, " \t\r\n", &save); tok;
             tok = strtok_r(NULL, " \t\r\n", &save)) {
            int *dst = NULL;
            if (!strcmp(tok, "-ngl") || !strcmp(tok, "--gpu-layers") ||
                !strcmp(tok, "--n-gpu-layers"))                       dst = ngl;
            else if (!strcmp(tok, "-c") || !strcmp(tok, "--ctx-size")) dst = ctx;
            if (!dst) continue;
            char *val = strtok_r(NULL, " \t\r\n", &save);
            if (val) *dst = atoi(val);
        }
    }
    fclose(f);
    return 1;
}

int srvgen_script_uses_bin(const char *path, const char *server_bin) {
    if (!path || !server_bin || !*server_bin) return 1;
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    char line[1024]; int uses = 0;
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '#') continue;              /* markers/doc comments */
        if (strstr(line, server_bin)) { uses = 1; break; }
    }
    fclose(f);
    return uses;
}

pid_t srvgen_spawn_script(const char *path, int port, const char *logpath, int timeout_s) {
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        int fd = open(logpath, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd >= 0) { dup2(fd, 1); dup2(fd, 2); close(fd); }
        setsid();                       /* own group so srvgen_kill reaches it */
        execlp("bash", "bash", path, (char *) NULL);
        _exit(127);
    }
    return srvgen_wait_health(pid, port, timeout_s);
}

char *srvgen_complete(int port, const char *prompt, int n_predict,
                      const SrvSampling *samp, const char *grammar_fragment,
                      void (*emit)(const char *chunk, void *ud), void *ud,
                      double *tps, int *n_out) {
    char *esc = json_escape(prompt);
    if (!esc) return NULL;

    /* write the request body to a temp file (avoids quoting a big prompt on argv) */
    char reqpath[] = "/tmp/basi_srvreq_XXXXXX";
    int rfd = mkstemp(reqpath);
    if (rfd < 0) { free(esc); return NULL; }
    FILE *rf = fdopen(rfd, "w");
    fprintf(rf, "{\"prompt\":\"%s\",\"n_predict\":%d", esc, n_predict);
    /* Sampling knobs mirroring BASI's native chain; each omitted at its sentinel
       so the server falls back to its own default. temperature==0 => greedy, and
       we also pin top_k:1 so a sampler tail can't reintroduce randomness. */
    if (samp) {
        if (samp->temperature >= 0)   fprintf(rf, ",\"temperature\":%.3f", samp->temperature);
        if (samp->temperature == 0.0) fprintf(rf, ",\"top_k\":1");
        else if (samp->top_k > 0)     fprintf(rf, ",\"top_k\":%d", samp->top_k);
        if (samp->repeat_penalty > 1.0) {
            fprintf(rf, ",\"repeat_penalty\":%.3f", samp->repeat_penalty);
            if (samp->repeat_last_n >= 0) fprintf(rf, ",\"repeat_last_n\":%d", samp->repeat_last_n);
        }
        if (samp->min_p >= 0)                       fprintf(rf, ",\"min_p\":%.4f", samp->min_p);
        if (samp->top_p >= 0 && samp->top_p < 1.0)  fprintf(rf, ",\"top_p\":%.4f", samp->top_p);
        if (samp->seed >= 0)                        fprintf(rf, ",\"seed\":%ld", samp->seed);
    }
    /* grammar_fragment is caller-provided valid JSON, spliced verbatim, e.g.
       "grammar":"…","grammar_lazy":true,"grammar_triggers":[…]  */
    if (grammar_fragment && *grammar_fragment) fprintf(rf, ",%s", grammar_fragment);
    fprintf(rf, ",\"cache_prompt\":true,\"stream\":true}");
    fclose(rf);
    free(esc);

    char cmd[512];
    snprintf(cmd, sizeof cmd,
        "curl -N -s -X POST http://127.0.0.1:%d/completion "
        "-H 'Content-Type: application/json' --data-binary @%s", port, reqpath);

    FILE *p = popen(cmd, "r");
    if (!p) { unlink(reqpath); return NULL; }

    StringBuf out; sb_init(&out);
    char *line = NULL; size_t cap = 0; ssize_t len;
    int n_tok = 0; int done = 0;
    double t0 = now_s();
    while ((len = getline(&line, &cap, p)) != -1) {
        /* SSE frames: "data: {json}\n" */
        char *j = strstr(line, "data:");
        if (!j) continue;
        j += 5; while (*j == ' ') j++;
        char *content = jx_get_string(j, "content");
        if (content) {
            if (content[0]) { sb_append_str(&out, content); if (emit) emit(content, ud); n_tok++; }
            free(content);
        }
        if (strstr(j, "\"stop\":true")) { done = 1; break; }
    }
    free(line);
    pclose(p);
    unlink(reqpath);

    double dt = now_s() - t0;
    if (tps)   *tps = (dt > 0) ? n_tok / dt : 0.0;
    if (n_out) *n_out = n_tok;
    (void) done;
    return sb_to_str(&out);
}

void srvgen_kill(pid_t pid) {
    if (pid <= 0) return;
    kill(-pid, SIGTERM);       /* whole process group (setsid in child) */
    for (int i = 0; i < 30; i++) {
        int st; if (waitpid(pid, &st, WNOHANG) == pid) return;
        usleep(100000);
    }
    kill(-pid, SIGKILL);
    waitpid(pid, NULL, 0);
}

static void print_emit(const char *chunk, void *ud) {
    (void) ud;
    fputs(chunk, stdout); fflush(stdout);
}

void srvgen_selftest(const char *model_path, int ngl, int ctx) {
    const char *server_bin = backend_active()->server_bin;   /* honors $BASI_SERVER_BIN */
    const int port = 8181;

    /* spec flags from env: BASI_SPEC=draft-mtp BASI_SPEC_NMAX=1 -> MTP for free */
    char extra[128] = "";
    const char *spec = getenv("BASI_SPEC");
    if (spec && *spec) {
        int nmax = 1; const char *e = getenv("BASI_SPEC_NMAX"); if (e && *e) nmax = atoi(e);
        snprintf(extra, sizeof extra, "-fa on --spec-type %s --spec-draft-n-max %d", spec, nmax);
    }

    int n_predict = 128; { const char *e = getenv("BASI_SPEC_N"); if (e && *e) n_predict = atoi(e); }
    const char *prompt = getenv("BASI_SPEC_PROMPT");
    if (!prompt || !*prompt)
        prompt = "Write a C function that reverses a string in place. Explain your approach first.";

    fprintf(stderr, "\n=== server-gen self-test: ngl=%d ctx=%d spec='%s' ===\n", ngl, ctx, extra);
    fprintf(stderr, "[srv] spawning llama-server (loads the model — the ONLY copy)...\n");
    double ts0 = now_s();
    pid_t pid = srvgen_spawn(server_bin, model_path, ngl, ctx, extra[0] ? extra : NULL,
                             port, "/tmp/basi_srvgen.log", 300);
    if (pid < 0) { fprintf(stderr, "[srv] spawn/health FAILED (see /tmp/basi_srvgen.log)\n"); return; }
    fprintf(stderr, "[srv] ready in %.1fs. streaming completion:\n---\n", now_s() - ts0);

    /* optional grammar round-trip test: BASI_SRV_GRAMMAR="root ::= \"yes\" | \"no\"" */
    char *frag = NULL;
    const char *grammar = getenv("BASI_SRV_GRAMMAR");
    if (grammar && *grammar) {
        char *ge = json_escape(grammar);
        if (ge) { size_t m = strlen(ge) + 16; frag = malloc(m); snprintf(frag, m, "\"grammar\":\"%s\"", ge); free(ge); }
        fprintf(stderr, "[srv] sending grammar (%zu bytes)\n", strlen(grammar));
    }

    double tps = 0; int n = 0;
    SrvSampling greedy = { .temperature = 0.0, .repeat_penalty = 0, .repeat_last_n = -1,
                           .min_p = -1, .top_k = 0, .top_p = -1, .seed = -1 };
    char *txt = srvgen_complete(port, prompt, n_predict, &greedy, frag, print_emit, NULL, &tps, &n);
    free(frag);
    fprintf(stderr, "\n---\n[srv] %d tokens, %.2f tok/s\n", n, tps);

    free(txt);
    srvgen_kill(pid);
    fprintf(stderr, "[srv] server killed. done.\n");
}

int srvgen_script_add_oneapi(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    char *buf = NULL; size_t cap = 0, len = 0;
    char line[4096];
    int added = 0;
    while (fgets(line, sizeof line, f)) {
        size_t n = strlen(line);
        const char *ins = (!added && strncmp(line, "exec ", 5) == 0)
                          ? ". /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1\n\n" : "";
        size_t m = strlen(ins);
        if (len + n + m + 1 > cap) { cap = (len + n + m + 1) * 2; buf = (char *) realloc(buf, cap); }
        memcpy(buf + len, ins, m); len += m;
        memcpy(buf + len, line, n); len += n;
        if (m) added = 1;
    }
    fclose(f);
    if (!added) { free(buf); return -1; }
    f = fopen(path, "w");
    if (!f) { free(buf); return -1; }
    fwrite(buf, 1, len, f);
    fclose(f);
    free(buf);
    return 0;
}
