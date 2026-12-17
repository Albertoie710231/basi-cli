/* tune.c — measure the fastest MTP x flash-attention config for one model on this
 * computer and remember it. See tune.h for why this is measured, not guessed. */
#define _GNU_SOURCE
#include "tune.h"

#include "basi_types.h"
#include "chat_tmpl.h"
#include "ggufkv.h"
#include "srvchat.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* A config must beat the best MTP-off config by more than this to be chosen with
 * MTP on: speculative decoding costs VRAM, and above n-max 1 it is not byte-lossless
 * on every model, so a tie goes to off. */
#define TUNE_MTP_MARGIN 0.05

#define TUNE_MAX_CFG 4

typedef struct {
    int    spec, fa;
    int    ok;
    double tg[2];      /* median decode tok/s: [0] start depth, [1] deep */
    int    depth[2];   /* prompt tokens at each depth */
    double score;
} TuneCfg;

/* ── record file ───────────────────────────────────────────────────────────── */

static void tuned_path(char *out, size_t n) {
    const char *xdg = getenv("XDG_CONFIG_HOME"), *home = getenv("HOME");
    if (xdg && *xdg)        snprintf(out, n, "%s/basi-cli/tuned", xdg);
    else if (home && *home) snprintf(out, n, "%s/.config/basi-cli/tuned", home);
    else                    snprintf(out, n, ".basi/tuned");
}

/* The record is keyed on the file's size and mtime as well as its path: a
 * re-downloaded or re-quantized model at the same path is a different model. */
static int file_id(const char *path, long long *size, long long *mtime) {
    struct stat st;
    if (!path || stat(path, &st) != 0) return -1;
    *size = (long long) st.st_size; *mtime = (long long) st.st_mtime;
    return 0;
}

/* Line format, tab-separated (paths may hold spaces, never tabs):
 *   spec  fa  best_tps  default_tps  size  mtime  date  server_bin  model_path */
typedef struct {
    int spec, fa; double best, dflt; long long size, mtime;
    char date[32], bin[1024], model[1024];
} TuneRec;

static int parse_rec(char *line, TuneRec *r) {
    char *f[9]; int n = 0;
    for (char *p = line; n < 9; ) {
        f[n++] = p;
        char *t = strchr(p, '\t');
        if (!t) break;
        *t = '\0'; p = t + 1;
    }
    if (n != 9) return -1;
    size_t l = strlen(f[8]);
    while (l && (f[8][l-1] == '\n' || f[8][l-1] == '\r')) f[8][--l] = '\0';
    r->spec = atoi(f[0]); r->fa = atoi(f[1]);
    r->best = atof(f[2]); r->dflt = atof(f[3]);
    r->size = atoll(f[4]); r->mtime = atoll(f[5]);
    snprintf(r->date, sizeof r->date, "%s", f[6]);
    snprintf(r->bin, sizeof r->bin, "%s", f[7]);
    snprintf(r->model, sizeof r->model, "%s", f[8]);
    return 0;
}

static void tune_record(const char *model, const char *bin, int spec, int fa,
                        double best, double dflt) {
    long long size = 0, mtime = 0;
    if (file_id(model, &size, &mtime) != 0) return;
    char path[1100]; tuned_path(path, sizeof path);
    char dir[1100]; snprintf(dir, sizeof dir, "%s", path);
    char *slash = strrchr(dir, '/');
    if (slash) { *slash = '\0'; mkdir(dir, 0755); }

    char tmp[1200]; snprintf(tmp, sizeof tmp, "%s.tmp.%d", path, (int) getpid());
    FILE *out = fopen(tmp, "w");
    if (!out) return;
    fprintf(out, "# basi-cli tune: fastest llama-server config per model on this computer.\n"
                 "# spec\tfa\tbest_tps\tdefault_tps\tsize\tmtime\tdate\tserver_bin\tmodel\n");
    FILE *in = fopen(path, "r");
    if (in) {                                   /* keep every other model's record */
        char line[2600];
        while (fgets(line, sizeof line, in)) {
            if (line[0] == '#') continue;
            char copy[2600]; snprintf(copy, sizeof copy, "%s", line);
            TuneRec r;
            if (parse_rec(copy, &r) != 0) continue;
            if (strcmp(r.model, model) == 0 && strcmp(r.bin, bin) == 0) continue;
            fputs(line, out);
        }
        fclose(in);
    }
    char date[32]; time_t now = time(NULL);
    strftime(date, sizeof date, "%Y-%m-%d", localtime(&now));
    fprintf(out, "%d\t%d\t%.1f\t%.1f\t%lld\t%lld\t%s\t%s\t%s\n",
            spec, fa, best, dflt, size, mtime, date, bin, model);
    fclose(out);
    rename(tmp, path);
}

int tune_lookup(const char *model_path, const char *server_bin,
                int *spec, int *fa, char *summary, size_t summary_n) {
    long long size = 0, mtime = 0;
    if (!model_path || !server_bin || file_id(model_path, &size, &mtime) != 0) return 0;
    char path[1100]; tuned_path(path, sizeof path);
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    int found = 0;
    TuneRec best = {0};
    char line[2600];
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '#') continue;
        TuneRec r;
        if (parse_rec(line, &r) != 0) continue;
        if (strcmp(r.model, model_path) || strcmp(r.bin, server_bin)) continue;
        if (r.size != size || r.mtime != mtime) continue;   /* file changed: stale */
        best = r; found = 1;
    }
    fclose(f);
    if (!found) return 0;
    *spec = best.spec; *fa = best.fa;
    if (summary && summary_n)
        snprintf(summary, summary_n, "MTP %s, flash-attn %s: measured %.0f tok/s vs %.0f "
                 "for BASI's default (basi-cli tune, %s)",
                 best.spec ? "on" : "off", best.fa ? "on" : "off",
                 best.best, best.dflt, best.date);
    return 1;
}

int tune_model_has_mtp(const char *model_path) {
    double v = 0;
    return gguf_kv_number(model_path, ".nextn_predict_layers", &v) == 1 && v > 0;
}

/* ── workload ──────────────────────────────────────────────────────────────── */

static const char *TUNE_TASK =
    "Requests to the service are intermittently failing with HTTP 500. Before using "
    "any tool, write a numbered plan of the steps you will take to find the cause, "
    "then start with the first step.";

/* A ~12k-token tool result: a server log. Deterministic (fixed LCG), varied enough
 * that it is not a repeated string, and free of characters that need JSON escaping
 * apart from the "\n" separators written below. Attention cost depends on depth,
 * not content, so a synthetic log measures what a real one would. */
static char *make_log(int lines) {
    size_t cap = (size_t) lines * 160 + 64, len = 0;
    char *buf = malloc(cap);
    if (!buf) return NULL;
    unsigned int s = 12345u;
    static const char *paths[] = { "items", "orders", "users", "cart", "search", "auth" };
    static const char *lvl[]   = { "INFO", "INFO", "INFO", "WARN", "INFO", "ERROR" };
    for (int i = 0; i < lines; i++) {
        s = s * 1103515245u + 12345u; unsigned int a = s >> 8;
        s = s * 1103515245u + 12345u; unsigned int b = s >> 8;
        int st = (a % 23 == 0) ? 500 : (a % 7 == 0) ? 404 : 200;
        len += (size_t) snprintf(buf + len, cap - len,
            "2026-11-26T10:%02u:%02u.%03u worker-%u %s request id=%08x path=/api/v1/%s/%u "
            "status=%d dur_ms=%u db_pool=%u/32\\n",
            (a / 60) % 60, a % 60, b % 1000, b % 8, st == 500 ? "ERROR" : lvl[a % 6], a ^ b,
            paths[b % 6], b % 9973, st, 3 + a % 900, b % 33);
    }
    return buf;
}

static char *build_messages(const char *system_prompt, int deep) {
    if (!deep) {
        BasiMsg m[2] = { { "system", system_prompt }, { "user", TUNE_TASK } };
        return basi_messages_to_json(m, 2);
    }
    char *log = make_log(330);
    if (!log) return NULL;
    size_t n = strlen(log) + 128;
    char *res = malloc(n);
    if (!res) { free(log); return NULL; }
    snprintf(res, n, "{\"name\":\"read\",\"content\":\"%s\"}", log);
    free(log);
    BasiMsg m[4] = {
        { "system",      system_prompt },
        { "user",        TUNE_TASK },
        { "tool_call",   "{\"name\":\"read\",\"arguments\":{\"file\":\"logs/server.log\"}}" },
        { "tool_result", res },
    };
    char *out = basi_messages_to_json(m, 4);
    free(res);
    return out;
}

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *) a, y = *(const double *) b;
    return (x > y) - (x < y);
}

/* One fresh server for this config; one warm-up + `reps` timed requests per depth. */
static void measure(const SrvLaunch *base, const TuneOpts *o, const char *msgs[2],
                    const char *tools_json, TuneCfg *c) {
    char script[256], logp[256];
    snprintf(script, sizeof script, "/tmp/basi-tune-%d.sh",  (int) getpid());
    snprintf(logp,   sizeof logp,   "/tmp/basi-tune-%d-mtp%d-fa%d.log", (int) getpid(), c->spec, c->fa);
    SrvLaunch L = *base;
    L.port = o->port; L.n_parallel = 0;
    L.spec_type = c->spec ? "draft-mtp" : NULL; L.spec_nmax = 1;
    L.flash_attn = c->fa; L.fa_off = !c->fa;
    if (srvgen_write_launch_script(&L, script) != 0) return;

    pid_t pid = srvgen_spawn_script(script, o->port, logp, 900);
    if (pid < 0) {
        fprintf(stderr, "    server failed to start (log: %s)\n", logp);
        unlink(script);
        return;
    }
    c->ok = 1;
    for (int d = 0; d < 2 && c->ok; d++) {
        if (!msgs[d]) continue;
        double t[16]; int nt = 0;
        for (int i = 0; i <= o->reps && c->ok; i++) {
            SrvChatResult *r = srvchat_complete(o->port, msgs[d], tools_json, o->samp,
                                                o->n_gen, NULL, NULL, NULL);
            if (!r || r->tps <= 0) {
                fprintf(stderr, "    %s request %d failed: %s (server log: %s)\n",
                        d ? "deep" : "start", i,
                        !r ? "no response" : r->finish_reason ? r->finish_reason : "no timings",
                        logp);
                c->ok = 0;
            } else {
                c->depth[d] = r->prompt_tokens;
                if (i > 0 && nt < 16) t[nt++] = r->tps;   /* i == 0 is the warm-up */
            }
            srvchat_free(r);
        }
        if (c->ok && nt > 0) { qsort(t, (size_t) nt, sizeof *t, cmp_dbl); c->tg[d] = t[nt / 2]; }
    }
    srvgen_kill(pid);
    unlink(script);
}

static const char *cfg_name(const TuneCfg *c) {
    static char b[4][32]; static int k;
    char *s = b[k++ & 3];
    snprintf(s, 32, "MTP %-3s FA %-3s", c->spec ? "on" : "off", c->fa ? "on" : "off");
    return s;
}

int tune_run(const SrvLaunch *base, const char *system_prompt, const char *tools_json,
             const TuneOpts *opts) {
    TuneOpts o = *opts;
    if (o.reps  <= 0) o.reps  = 3;
    if (o.reps  > 15) o.reps  = 15;
    if (o.n_gen <= 0) o.n_gen = 128;
    if (o.port  <= 0) o.port  = 8189;

    const int has_mtp = tune_model_has_mtp(base->model_path);
    /* What BASI picks with no record: MTP from the filename, and FA forced on with it
       (otherwise the flag is omitted and llama-server's `auto` decides — usually on). */
    const char *mp = base->model_path;
    const int dflt_spec = (strstr(mp, "MTP") || strstr(mp, "mtp")) ? 1 : 0;

    TuneCfg cfg[TUNE_MAX_CFG]; int nc = 0;
    for (int spec = has_mtp ? 1 : 0; spec >= 0; spec--)
        for (int fa = 1; fa >= 0; fa--)
            cfg[nc++] = (TuneCfg) { .spec = spec, .fa = fa };

    const char *msgs[2] = { build_messages(system_prompt, 0),
                            o.quick ? NULL : build_messages(system_prompt, 1) };
    if (!msgs[0] || (!o.quick && !msgs[1])) { fprintf(stderr, "tune: out of memory\n"); return 1; }

    printf("basi-cli tune — %s\n", base->model_path);
    printf("  server  %s%s%s\n", base->server_bin,
           base->extra_flags && *base->extra_flags ? "  " : "",
           base->extra_flags ? base->extra_flags : "");
    if (base->ngl >= 0)
        printf("  model   %s MTP head; -ngl %d -c %d\n", has_mtp ? "has an" : "has no", base->ngl, base->ctx);
    else
        printf("  model   %s MTP head; offload chosen by llama-server --fit; -c %d\n",
               has_mtp ? "has an" : "has no", base->ctx);
    printf("  method  %d configs, fresh server each; per depth 1 warm-up (discarded) + "
           "median of %d; %d tokens per request\n\n", nc, o.reps, o.n_gen);

    for (int i = 0; i < nc; i++) {
        printf("  measuring %s ...\n", cfg_name(&cfg[i])); fflush(stdout);
        measure(base, &o, msgs, tools_json, &cfg[i]);
        if (cfg[i].ok)
            cfg[i].score = o.quick ? cfg[i].tg[0] : (cfg[i].tg[0] + cfg[i].tg[1]) / 2.0;
    }
    free((char *) msgs[0]); free((char *) msgs[1]);

    int best = -1, best_off = -1;
    for (int i = 0; i < nc; i++) {
        if (!cfg[i].ok) continue;
        if (best < 0 || cfg[i].score > cfg[best].score) best = i;
        if (!cfg[i].spec && (best_off < 0 || cfg[i].score > cfg[best_off].score)) best_off = i;
    }
    if (best < 0) { printf("\n  no config could be measured — nothing recorded.\n"); return 1; }
    if (cfg[best].spec && best_off >= 0 &&
        cfg[best].score < cfg[best_off].score * (1.0 + TUNE_MTP_MARGIN))
        best = best_off;                         /* MTP must win clearly */

    int dflt = -1;
    for (int i = 0; i < nc; i++)
        if (cfg[i].spec == (dflt_spec && has_mtp) && cfg[i].fa == 1) dflt = i;

    printf("\n  %-16s %12s %12s %8s\n", "config", "decode", "decode", "score");
    printf("  %-16s %9d tk %9d tk %8s\n", "", cfg[best].depth[0], o.quick ? 0 : cfg[best].depth[1], "");
    for (int i = 0; i < nc; i++) {
        if (!cfg[i].ok) { printf("  %-16s %12s\n", cfg_name(&cfg[i]), "FAILED"); continue; }
        printf("  %-16s %8.1f t/s", cfg_name(&cfg[i]), cfg[i].tg[0]);
        if (o.quick) printf(" %12s", "-"); else printf(" %8.1f t/s", cfg[i].tg[1]);
        printf(" %8.1f%s%s\n", cfg[i].score, i == best ? "  <- best" : "",
               i == dflt ? "  (BASI default)" : "");
    }
    double dscore = dflt >= 0 && cfg[dflt].ok ? cfg[dflt].score : 0;
    tune_record(base->model_path, base->server_bin, cfg[best].spec, cfg[best].fa,
                cfg[best].score, dscore);
    char p[1100]; tuned_path(p, sizeof p);
    printf("\n  chosen: %s", cfg_name(&cfg[best]));
    if (dscore > 0) printf("  (%.2fx BASI's default)", cfg[best].score / dscore);
    printf("\n  saved to %s — BASI applies it on the next launch of this model.\n", p);
    return 0;
}
