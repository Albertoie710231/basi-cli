/* /v1/chat/completions streaming client. See srvchat.h. Pure HTTP + nlohmann;
 * no libllama/ggml symbols (part of item 6 — dropping the in-process link). */
#include "srvchat.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <ctime>
#include <unistd.h>
#include <atomic>
#include <csignal>
#include <mutex>
#include <thread>
#include <poll.h>
#include <termios.h>
#include <sys/wait.h>
#include <signal.h>

#include "nlohmann/json.hpp"

#include "backend.h"   /* which llama-server binary to spawn */

using json = nlohmann::json;

/* Defined in model.c. When nonzero, a caller (study_ground) has scoped a no-think
   region: add enable_thinking=false to every request until it clears the flag. */
extern "C" int basi_srv_no_think;
extern "C" int basi_srv_think_budget;
extern "C" const char *basi_think_budget_msg_default;
/* The thinking budget the last request carried (build_request sets both), so the
 * stream can report when the server enforced it: llama-server injects the cue into
 * the reasoning text and logs nothing, so the cue is the only evidence it fired. */
static int         g_budget_n = -1;
static std::string g_budget_msg;


static double srvchat_now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

static char *dup_cstr(const std::string &s) {
    char *p = (char *) malloc(s.size() + 1);
    if (p) { memcpy(p, s.data(), s.size()); p[s.size()] = 0; }
    return p;
}

/* ── Remote (hosted) endpoint ────────────────────────────────────────────────
 * See srvchat.h. Set once at startup by main.c; read-only afterwards. */
static std::string g_rem_url, g_rem_key, g_rem_model;
static bool        g_rem_on = false;

extern "C" int srvchat_set_remote(const char *base_url, const char *api_key, const char *model) {
    if (!base_url || !*base_url || !model || !*model) return -1;
    std::string u = base_url;
    while (!u.empty() && u.back() == '/') u.pop_back();
    if (u.empty()) return -1;
    g_rem_url   = u;
    g_rem_key   = api_key ? api_key : "";
    g_rem_model = model;
    g_rem_on    = true;
    return 0;
}
extern "C" int   srvchat_remote_active(void)      { return g_rem_on ? 1 : 0; }
extern "C" const char *srvchat_remote_model(void) { return g_rem_on ? g_rem_model.c_str() : nullptr; }
extern "C" const char *srvchat_remote_base(void)  { return g_rem_on ? g_rem_url.c_str()   : nullptr; }

/* Single-quote for /bin/sh. The base URL comes from a config/env/CLI value, so it
 * reaches popen() as untrusted text: without this, one apostrophe in it would end
 * the quoted string and the rest would run as a command. */
static std::string shq(const std::string &s) {
    std::string q = "'";
    for (char c : s) { if (c == '\'') q += "'\\''"; else q += c; }
    return q + "'";
}

/* Write the bearer token to a fresh 0600 file in curl's -K config format and
 * return its path (empty when there is no key, or on failure — the caller then
 * simply sends no Authorization header). The key never goes on a command line:
 * argv is world-readable through `ps`. Caller unlinks. The key is a parameter,
 * not g_rem_key, because the /model picker lists a provider's models before any
 * remote is configured. */
static std::string write_auth_file(const std::string &key) {
    if (key.empty()) return "";
    char path[] = "/tmp/basi_srvauth_XXXXXX";
    int fd = mkstemp(path);                     /* mkstemp creates it 0600 */
    if (fd < 0) return "";
    FILE *f = fdopen(fd, "w");
    if (!f) { close(fd); unlink(path); return ""; }
    std::string k;                              /* -K syntax: quoted, backslash-escaped */
    for (char c : key) { if (c == '"' || c == '\\') k += '\\'; k += c; }
    fprintf(f, "header = \"Authorization: Bearer %s\"\n", k.c_str());
    fclose(f);
    return path;
}

/* Ask the provider what context window the configured model has, over the
 * OpenAI-standard GET <base>/models. Returns the length, or 0 when the endpoint
 * is absent, the model is not listed, or no length is reported — the caller then
 * keeps its own default. Worth one short request at startup: the alternative is a
 * hardcoded number that is wrong for most models, and being wrong LOW silently
 * compacts conversations the provider would have accepted whole. */
/* One authenticated GET, body returned as a string (empty on failure). */
static std::string http_get(const std::string &url, const std::string &key) {
    std::string auth = write_auth_file(key);
    std::string cmd = "curl -s --connect-timeout 5 --max-time 10 ";
    if (!auth.empty()) cmd += "-K " + shq(auth) + " ";
    cmd += shq(url);

    FILE *p = popen(cmd.c_str(), "r");
    if (!p) { if (!auth.empty()) unlink(auth.c_str()); return ""; }
    std::string resp;
    { char buf[65536]; size_t n; while ((n = fread(buf, 1, sizeof buf, p)) > 0) resp.append(buf, n); }
    pclose(p);
    if (!auth.empty()) unlink(auth.c_str());
    return resp;
}

/* Pull a positive context length out of one model object, across the field names
 * different providers use for the same number. */
/* Set once a provider has refused a request because the model cannot accept
 * images. Sticky for the process: capability does not come back mid-session. */
static bool g_vision_unsupported = false;
extern "C" int srvchat_vision_unsupported(void) { return g_vision_unsupported ? 1 : 0; }

static int ctxlen_of(const json &m) {
    if (!m.is_object()) return 0;
    for (const char *k : { "context_length", "context_window",
                           "max_context_length", "contextLength",
                           "max_model_len" })   /* vLLM / any OpenAI-compatible self-host */
        if (m.contains(k) && m[k].is_number_integer()) {
            long v = m[k].get<long>();
            if (v > 0 && v < (1L << 31)) return (int) v;
        }
    return 0;
}

/* The listing gives "accounts/fireworks/models/x" while the user may have passed
 * just "x" (Fireworks serves either): compare the last path segment too. */
static bool same_model_id(const std::string &listed, const std::string &wanted) {
    if (listed == wanted) return true;
    auto leaf = [](const std::string &s) {
        size_t k = s.rfind('/');
        return k == std::string::npos ? s : s.substr(k + 1);
    };
    return leaf(listed) == leaf(wanted);
}

extern "C" int srvchat_remote_context_length(void) {
    if (!g_rem_on) return 0;

    /* (1) The OpenAI-standard listing. Works anywhere it is implemented. */
    try {
        json d = json::parse(http_get(g_rem_url + "/models", g_rem_key));
        if (d.contains("data") && d["data"].is_array())
            for (const json &m : d["data"])
                if (m.is_object() && same_model_id(m.value("id", std::string()), g_rem_model)) {
                    int v = ctxlen_of(m);
                    if (v > 0) return v;
                    break;
                }
    } catch (...) { /* absent or not JSON — fall through */ }

    /* (2) Fireworks' listing is INCOMPLETE: measured 2026-07-27 it returned five
     * models, omitting kimi-k3 — which serves requests fine and really has a 1M
     * window. Its control-plane API does know, so ask that rather than fall back
     * to a default that is wrong by 8x. The model id is already the full
     * "accounts/<acct>/models/<name>" path this endpoint expects. */
    if (g_rem_url.find("fireworks.ai") != std::string::npos) {
        size_t host_end = g_rem_url.find("/", g_rem_url.find("://") + 3);
        std::string host = (host_end == std::string::npos) ? g_rem_url
                                                           : g_rem_url.substr(0, host_end);
        try {
            /* `--api-model deepseek-v4p1-flash-1214` is accepted for inference, but
             * this endpoint only knows the full path: expand a bare name. */
            std::string path = g_rem_model.find('/') == std::string::npos
                ? "accounts/fireworks/models/" + g_rem_model : g_rem_model;
            json d = json::parse(http_get(host + "/v1/" + path, g_rem_key));
            int v = ctxlen_of(d);
            if (v > 0) return v;
        } catch (...) { /* fall through to the caller's default */ }
    }
    return 0;
}

/* The name a person would say: "kimi-k3", not "accounts/fireworks/models/kimi-k3". */
static const char *id_leaf(const char *id) {
    const char *s = strrchr(id, '/');
    return s ? s + 1 : id;
}

extern "C" int srvchat_list_chat_models(const char *base_url, const char *api_key,
                                        SrvRemoteModel **out) {
    if (!out) return -1;
    *out = nullptr;
    if (!base_url || !*base_url) return -1;
    std::string u = base_url;
    while (!u.empty() && u.back() == '/') u.pop_back();

    json d;
    try { d = json::parse(http_get(u + "/models", api_key ? api_key : "")); }
    catch (...) { return -1; }
    if (!d.is_object() || !d.contains("data") || !d["data"].is_array()) return -1;

    /* -1 when the provider does not say, so the picker can print nothing rather
       than a confident "no tools" it never read. */
    auto flag = [](const json &m, const char *k) {
        return (m.contains(k) && m[k].is_boolean()) ? (m[k].get<bool>() ? 1 : 0) : -1;
    };
    std::vector<SrvRemoteModel> v;
    for (const json &m : d["data"]) {
        if (!m.is_object() || !m.contains("id") || !m["id"].is_string()) continue;
        if (m.contains("kind") && m["kind"].is_string() &&
            m["kind"].get<std::string>().find("EMBEDDING") != std::string::npos) continue;
        if (flag(m, "supports_chat") == 0) continue;
        char *id = dup_cstr(m["id"].get<std::string>());
        if (!id) continue;
        v.push_back({ id, ctxlen_of(m), flag(m, "supports_tools"), flag(m, "supports_image_input") });
    }
    std::sort(v.begin(), v.end(), [](const SrvRemoteModel &a, const SrvRemoteModel &b) {
        return strcmp(id_leaf(a.id), id_leaf(b.id)) < 0;
    });
    if (v.empty()) return 0;

    *out = (SrvRemoteModel *) malloc(v.size() * sizeof(SrvRemoteModel));
    if (!*out) { for (auto &m : v) free(m.id); return -1; }
    memcpy(*out, v.data(), v.size() * sizeof(SrvRemoteModel));
    return (int) v.size();
}

extern "C" void srvchat_free_models(SrvRemoteModel *models, int n) {
    if (!models) return;
    for (int i = 0; i < n; i++) free(models[i].id);
    free(models);
}

/* Answer-now key (Esc while the model thinks). llama-server can end a live
 * reasoning block on request: arm the completion with reasoning_control, then POST
 * {"id","action":"reasoning_end"} to /v1/chat/completions/control while it
 * streams. The server forces the end of thinking through the same sampler as the
 * thinking budget, so the wrap-up cue is injected too and the model moves on to
 * its answer. Interactive local sessions only: a hosted API has no such endpoint,
 * and with stdin not a terminal (pipes, -p under a harness) there is no key. */
extern "C" volatile sig_atomic_t generate_quiet;
extern "C" volatile sig_atomic_t generation_interrupted;
extern "C" int basi_answer_key_active;   /* model.c: the thinking box shows the hint */
static bool answer_key_wanted(void) {
    if (g_rem_on || generate_quiet || !isatty(STDIN_FILENO)) return false;
    const char *e = getenv("BASI_NO_ANSWER_KEY");
    return !(e && *e && atoi(e));
}

struct AnswerKey {
    std::atomic<bool> stop{false}, thinking{false}, sent{false}, aborted{false};
    std::atomic<pid_t> curl_pid{0};
    std::mutex        mu;
    std::string       id;
    int               port = 0;
    bool              tty = false;
    struct termios    saved{};
    std::thread       th;

    void set_id(const std::string &s) { std::lock_guard<std::mutex> g(mu); if (id.empty()) id = s; }

    void send_end() {
        std::string cid;
        { std::lock_guard<std::mutex> g(mu); cid = id; }
        if (cid.empty()) return;
        sent = true;
        json body = {{"id", cid}, {"action", "reasoning_end"}};
        char url[96];
        snprintf(url, sizeof url, "http://127.0.0.1:%d/v1/chat/completions/control", port);
        std::string cmd = std::string("curl -s -m 5 -X POST ") + shq(url) +
                          " -H 'Content-Type: application/json' -d " + shq(body.dump());
        std::string resp;
        if (FILE *p = popen(cmd.c_str(), "r")) {
            char b[512]; size_t n;
            while ((n = fread(b, 1, sizeof b, p)) > 0) resp.append(b, n);
            pclose(p);
        }
        bool ok = false; std::string why;
        try { json r = json::parse(resp); ok = r.value("success", false); why = r.value("message", ""); }
        catch (...) { why = resp.empty() ? "no reply from the server" : resp.substr(0, 120); }
        if (ok) fprintf(stderr, "\n\033[33m[answer-now] thinking stopped -- the model answers now"
                                " (Esc again: stop)\033[0m\n");
        else    fprintf(stderr, "\n\033[33m[answer-now] could not stop the thinking: %s\033[0m\n", why.c_str());
    }

    /* Drop the connection: llama-server stops generating for a closed client, and
     * the agent loop sees generation_interrupted and ends the turn. */
    void abort_stream() {
        aborted = true;
        generation_interrupted = 1;
        pid_t c = curl_pid;
        if (c > 0) kill(c, SIGTERM);
        fprintf(stderr, "\n\033[33m[stopped] response stopped\033[0m\n");
    }

    void run() {
        while (!stop) {
            struct pollfd pf = {STDIN_FILENO, POLLIN, 0};
            if (poll(&pf, 1, 100) <= 0) continue;
            unsigned char buf[64];
            ssize_t n = read(STDIN_FILENO, buf, sizeof buf);
            if (n <= 0) continue;
            /* a bare Esc only: arrow and function keys arrive as Esc + more bytes */
            if (n == 1 && buf[0] == 0x1b) {
                struct pollfd more = {STDIN_FILENO, POLLIN, 0};
                if (poll(&more, 1, 30) > 0) { (void) read(STDIN_FILENO, buf, sizeof buf); continue; }
                if (thinking && !sent) send_end();   /* 1st tap: close the thinking */
                else if (!aborted) abort_stream();   /* 2nd tap, or while answering: stop */
            }
        }
    }

    void start(int p) {
        port = p;
        if (tcgetattr(STDIN_FILENO, &saved) == 0) {
            struct termios t = saved;
            t.c_lflag &= ~(ICANON | ECHO);   /* ISIG stays: Ctrl+C still interrupts */
            t.c_cc[VMIN] = 0; t.c_cc[VTIME] = 0;
            tty = tcsetattr(STDIN_FILENO, TCSANOW, &t) == 0;
        }
        basi_answer_key_active = 1;
        th = std::thread([this] { run(); });
    }

    void finish() {
        stop = true;
        if (th.joinable()) th.join();
        if (tty) tcsetattr(STDIN_FILENO, TCSANOW, &saved);
        basi_answer_key_active = 0;
    }
};
static bool g_answer_key_req = false;   /* build_request armed reasoning_control */

/* Assemble the request body: caller messages/tools + streaming + sampling.
 * n_choices>1 asks the server for N independent continuations of ONE prefill —
 * measured at 6720 prompt tokens: n=4 returns 4 answers in 11.5s with
 * cached_tokens=6716, vs 33s for 4 separate concurrent requests that each
 * re-prefill the shared prefix. Streaming preserves per-choice indices. */
static std::string build_request(const char *messages_json, const char *tools_json,
                                 const SrvSampling *samp, int n_predict, int n_choices) {
    const bool remote = g_rem_on;
    json req;
    /* A hosted endpoint routes on `model`; llama-server serves the one it loaded
     * and has no use for the field. */
    if (remote) req["model"] = g_rem_model;
    if (n_choices > 1) req["n"] = n_choices;
    req["messages"] = json::parse(messages_json);
    if (tools_json && *tools_json) {
        json t = json::parse(tools_json);
        if (!t.empty()) { req["tools"] = std::move(t); req["tool_choice"] = "auto"; }
    }
    req["stream"] = true;
    req["stream_options"] = json{{"include_usage", true}};
    /* BASI_NO_THINK=1: suppress the model's reasoning (<think>) blocks. On a
     * reasoning-tuned model (Qwen3.x) the per-turn <think> span dominates
     * generation time; disabling it via the chat template's enable_thinking=false
     * kwarg makes the agent loop several times faster at some accuracy cost. */
    const char *nt = getenv("BASI_NO_THINK");
    bool no_think = basi_srv_no_think || (nt && *nt && atoi(nt));
    if (no_think && !remote) {
        req["chat_template_kwargs"] = json{{"enable_thinking", false}};
        req["reasoning_budget"] = 0;   /* llama-server native no-think, if supported */
    } else if (no_think) {
        /* Hosted endpoints reject the llama-server extensions above — Fireworks
         * returns HTTP 400 for chat_template_kwargs — so BASI_NO_THINK used to be
         * silently ignored on the remote path. reasoning_effort is the
         * OpenAI-standard equivalent and is what a hosted reasoning model honours.
         * BASI_API_EXTRA_JSON is merged after this and can still override it. */
        req["reasoning_effort"] = "none";
    }
    /* Thinking budget (--think-budget / BASI_THINK_BUDGET): llama-server ends the
     * reasoning block after N tokens and injects the wrap-up cue, so one turn cannot
     * deliberate until the context is full. Applies only to a template with thinking
     * tags; the server ignores it otherwise. Local only: hosted APIs reject it. */
    if (!no_think && !remote) {
        int budget = basi_srv_think_budget;
        const char *tb = getenv("BASI_THINK_BUDGET");
        if (tb && *tb) budget = atoi(tb);
        g_budget_n = budget;
        g_budget_msg.clear();
        if (budget >= 0) {
            const char *msg = getenv("BASI_THINK_BUDGET_MSG");
            g_budget_msg = (msg && *msg) ? msg : basi_think_budget_msg_default;
            req["thinking_budget_tokens"] = budget;
            req["reasoning_budget_message"] = g_budget_msg;
        }
    } else {
        g_budget_n = -1;
        g_budget_msg.clear();
    }
    g_answer_key_req = false;
    if (!no_think && answer_key_wanted()) {
        req["reasoning_control"] = true;
        if (!req.contains("reasoning_budget_message"))
            req["reasoning_budget_message"] = basi_think_budget_msg_default;
        g_answer_key_req = true;
    }
    if (n_predict > 0) req["max_tokens"] = n_predict;
    if (samp) {
        if (samp->temperature >= 0)   req["temperature"] = samp->temperature;
        if (samp->top_p >= 0 && samp->top_p < 1.0) req["top_p"] = samp->top_p;
        if (samp->seed >= 0)                       req["seed"] = samp->seed;
        /* The rest are llama-server sampler knobs, not OpenAI schema. top_k=1 as a
         * greedy stand-in is llama-specific too — a hosted provider gets
         * temperature=0 and decides for itself. Providers that DO accept these
         * (Fireworks takes top_k) can have them back via BASI_API_EXTRA_JSON. */
        if (!remote) {
            if (samp->temperature == 0.0) req["top_k"] = 1;          /* greedy */
            else if (samp->top_k > 0)     req["top_k"] = samp->top_k;
            if (samp->repeat_penalty > 1.0) {
                req["repeat_penalty"] = samp->repeat_penalty;
                if (samp->repeat_last_n >= 0) req["repeat_last_n"] = samp->repeat_last_n;
            }
            if (samp->min_p >= 0) req["min_p"] = samp->min_p;
            if (samp->presence_penalty > 0) req["presence_penalty"] = samp->presence_penalty;
        } else {
            /* A hosted endpoint is not a llama-server, but it is not OpenAI-only
             * either: top_k and min_p are widely accepted (Fireworks takes both),
             * and the vendors publish sampling settings that ASSUME they are
             * applied. Qwen3.8's model card asks for top_p 0.95 with top_k 20 and
             * names presence_penalty as the repetition knob. Sending a penalty
             * while dropping the clips that bound its tail is how a turn ends up
             * emitting "yp yp yp zp zp": the penalty pushes mass off the common
             * tokens and nothing clips where it lands. Send what the numbers
             * assume. */
            if (samp->top_k > 0)  req["top_k"] = samp->top_k;
            if (samp->min_p >= 0) req["min_p"] = samp->min_p;
        }
        if (remote && samp->repeat_penalty > 1.0) {
            /* A hosted endpoint has no repeat_penalty, so until now the remote
             * path shipped with NO repetition control at all — the very knob
             * that took agent-loop degeneration from 4/4 runs to 0/4 locally was
             * silently dropped for every --api run. Watched a turn collapse into
             * "I'll write METHOD.md." repeated until the budget ran out.
             *
             * frequency_penalty is the OpenAI-standard equivalent, but it is a
             * different shape: llama.cpp's is multiplicative over the last
             * repeat_last_n tokens, this one additive over the whole context and
             * scaling with count. Map it conservatively and cap it — a CODING
             * agent repeats tokens for good reasons (identifiers, indentation,
             * boilerplate), so an aggressive value would cost more than the
             * degeneration it prevents. 1.1 lands at 0.2, enough to break a loop
             * without taxing ordinary code. BASI_API_EXTRA_JSON is merged after
             * this and can override or clear it.
             *
             * presence_penalty, not frequency_penalty: it is the knob the model
             * cards actually name for endless repetition, and it is a flat charge
             * for a token having appeared at all rather than one that grows with
             * every use — which matters for code, where the same identifiers and
             * indentation legitimately recur on every line. */
            double pp = (samp->repeat_penalty - 1.0) * 2.0;
            if (pp > 0.5) pp = 0.5;
            req["presence_penalty"] = pp;
        }
        /* An explicit presence penalty (model profile, loop retry) beats the mapping. */
        if (remote && samp->presence_penalty > 0) req["presence_penalty"] = samp->presence_penalty;
    }
    if (!remote) req["cache_prompt"] = true;   /* llama-server KV reuse; no remote analogue */

    /* Escape hatch for provider-specific fields BASI has no opinion on
     * (top_k, presence_penalty, reasoning_effort, provider routing…). Merged last
     * so it can also OVERRIDE anything set above. Invalid JSON is ignored with a
     * warning rather than silently dropping the whole turn. */
    if (remote) {
        const char *extra = getenv("BASI_API_EXTRA_JSON");
        if (extra && *extra) {
            try {
                json e = json::parse(extra);
                if (e.is_object()) for (auto &kv : e.items()) req[kv.key()] = kv.value();
                else fprintf(stderr, "\033[33m[api] BASI_API_EXTRA_JSON is not a JSON object — ignored\033[0m\n");
            } catch (...) {
                fprintf(stderr, "\033[33m[api] BASI_API_EXTRA_JSON is not valid JSON — ignored\033[0m\n");
            }
        }
    }
    std::string out = req.dump();
    /* BASI_DUMP_REQUEST=<path>: write the outgoing body for inspection. Images
     * are the reason this exists — "did the picture actually reach the wire?"
     * is not answerable from the transcript, and a base64 payload is invisible
     * in any log that truncates. Base64 is elided so the dump stays readable. */
    if (const char *dp = getenv("BASI_DUMP_REQUEST"); dp && *dp) {
        if (FILE *df = fopen(dp, "a")) {
            std::string red = out;
            for (size_t at = red.find(";base64,"); at != std::string::npos;
                 at = red.find(";base64,", at + 1)) {
                size_t end = red.find('"', at);
                if (end == std::string::npos) break;
                size_t n = end - (at + 8);
                red.replace(at + 8, n, "<" + std::to_string(n) + " base64 chars>");
            }
            fprintf(df, "%s\n", red.c_str());
            fclose(df);
        }
    }
    return out;
}

/* One streamed tool call, accumulated across deltas (arguments arrive in pieces). */
struct AccTool { std::string id, name, args; };

/* One in-flight choice. With n=1 there is exactly one of these, which is why the
 * single-result entry point is a thin wrapper rather than a separate parser. */
struct AccChoice {
    std::string content, reasoning, finish;
    std::vector<AccTool> tools;
    size_t checked_r = 0, checked_c = 0;   /* text length at the last loop check */
    bool   budget_hit = false;             /* the thinking-budget cue showed up */
};


/* ── Degeneration check ──────────────────────────────────────────────────────
 * A model can collapse into emitting one word or phrase forever. Watched on
 * Raon-1-nano: 11,304 tokens / 130 s of the same word in one thinking turn,
 * GPU at 100%, until the user killed it. The repeat penalty did not break it,
 * and BASI's repeat detector only looks at repeated TOOL CALLS, never the text.
 *
 * Deterministic: the tail of the text is a loop when it is periodic with a short
 * period p (one unit of up to 256 chars) for at least max(480, 6p) chars — the
 * same 4-char word 120 times, or a 100-char sentence 6 times. Ordinary prose and
 * code are not periodic over that length. Returns the length of the periodic
 * tail (0 = no loop) and the period in *period. */
static size_t loop_tail(const std::string &s, size_t *period) {
    const size_t n = s.size();
    for (size_t p = 1; p <= 256; p++) {
        const size_t need = std::max<size_t>(480, 6 * p);
        if (need + p > n) break;               /* need grows with p */
        size_t run = 0, i = n;
        while (i > p && s[i - 1] == s[i - 1 - p]) {
            run++; i--;
            if (run >= need && i <= p) break;
        }
        if (run >= need) { *period = p; return run + p; }
    }
    return 0;
}

/* Check `text` if it grew by 128+ chars since the last check. On a loop, cut the
 * repeats (one copy stays, so the transcript shows what it was) and report it. */
static bool check_loop(std::string &text, size_t &checked, const char *what) {
    if (text.size() < checked + 128) return false;
    checked = text.size();
    size_t period = 0, len = loop_tail(text, &period);
    if (!len) return false;
    std::string unit = text.substr(text.size() - period);
    std::string shown;
    for (char c : unit) {
        if (shown.size() >= 40) { shown += "..."; break; }
        if (c == '\n') shown += "\\n"; else if (c == '\t') shown += ' '; else shown += c;
    }
    fprintf(stderr, "\n\033[33m[loop] the model repeated \"%s\" %zu times in its %s"
                    " -- stopped the stream\033[0m\n", shown.c_str(), len / period, what);
    text.resize(text.size() - len + period);
    return true;
}

/* The response-level usage/timings block. One per response, shared by every
 * choice, so it is accumulated during the stream and handed to each finalize. */
struct RespStats {
    int    prompt_tokens = 0, completion_tokens = 0, prompt_n = 0;
    int    cached_tokens = 0, reasoning_tokens = 0;
    double tps = 0, prompt_tps = 0, prompt_ms = 0, predicted_ms = 0;
};

/* Turn an accumulated choice into the malloc'd C result the callers free with
 * srvchat_free(). Usage/timings are per-response, so they are passed in. */
static SrvChatResult *finalize_choice(const AccChoice &ac, const RespStats &st) {
    SrvChatResult *res = (SrvChatResult *) calloc(1, sizeof *res);
    if (!res) return nullptr;
    res->content       = dup_cstr(ac.content);
    res->reasoning     = ac.reasoning.empty() ? nullptr : dup_cstr(ac.reasoning);
    res->finish_reason = ac.finish.empty()    ? nullptr : dup_cstr(ac.finish);
    res->prompt_tokens     = st.prompt_tokens;
    res->completion_tokens = st.completion_tokens;
    res->cached_tokens     = st.cached_tokens;
    res->reasoning_tokens  = st.reasoning_tokens;
    res->tps               = st.tps;
    res->prompt_tps        = st.prompt_tps;
    res->prompt_n          = st.prompt_n;
    res->prompt_ms         = st.prompt_ms;
    res->predicted_ms      = st.predicted_ms;
    if (!ac.tools.empty()) {
        res->tool_calls = (SrvToolCall *) calloc(ac.tools.size(), sizeof(SrvToolCall));
        if (res->tool_calls) {
            for (size_t i = 0; i < ac.tools.size(); i++) {
                res->tool_calls[i].id        = dup_cstr(ac.tools[i].id);
                res->tool_calls[i].name      = dup_cstr(ac.tools[i].name);
                res->tool_calls[i].arguments = dup_cstr(ac.tools[i].args.empty()
                                                        ? std::string("{}") : ac.tools[i].args);
            }
            res->n_tool_calls = (int) ac.tools.size();
        }
    }
    return res;
}

static int complete_n_once(
        int port, const char *messages_json, const char *tools_json,
        const SrvSampling *samp, int n_predict, int n_choices,
        void (*on_content)(int, const char *, void *),
        void (*on_reasoning)(int, const char *, void *),
        void *ud, SrvChatResult **out, int max_out) {

    if (!out || max_out <= 0) return -1;
    if (n_choices < 1) n_choices = 1;

    std::string body;
    try { body = build_request(messages_json, tools_json, samp, n_predict, n_choices); }
    catch (...) { return -1; }   /* caller passed invalid messages/tools JSON */

    /* Write the request to a temp file (avoids quoting a big body on the argv). */
    char reqpath[] = "/tmp/basi_srvchat_XXXXXX";
    int rfd = mkstemp(reqpath);
    if (rfd < 0) return -1;
    { FILE *rf = fdopen(rfd, "w"); if (!rf) { close(rfd); unlink(reqpath); return -1; }
      fwrite(body.data(), 1, body.size(), rf); fclose(rf); }

    /* Local: the llama-server we spawned. Remote: the configured hosted endpoint,
     * with the bearer token handed to curl through a 0600 config file rather than
     * on the argv — a command line is world-readable in `ps`. */
    std::string url, cmd, authpath;
    if (g_rem_on) {
        url = g_rem_url + "/chat/completions";
        authpath = write_auth_file(g_rem_key);
        if (authpath.empty() && !g_rem_key.empty()) { unlink(reqpath); return -1; }
    } else {
        char b[96];
        snprintf(b, sizeof b, "http://127.0.0.1:%d/v1/chat/completions", port);
        url = b;
    }

    cmd = "curl -N -s -S ";
    /* A hosted endpoint can hang or stall in ways a loopback socket cannot; an
     * agent loop that blocks forever on one turn is worse than a failed turn. */
    if (g_rem_on) cmd += "--connect-timeout 20 --max-time 1800 ";
    if (!authpath.empty()) cmd += "-K " + shq(authpath) + " ";
    cmd += "-X POST " + shq(url) +
           " -H 'Content-Type: application/json' --data-binary @" + shq(reqpath);

    /* popen() hides the child's pid, and the answer-now key's second Esc needs it to
     * drop the connection; so fork the same `sh -c` by hand. */
    int pfd[2];
    if (pipe(pfd) != 0) { unlink(reqpath); if (!authpath.empty()) unlink(authpath.c_str()); return -1; }
    pid_t cpid = fork();
    if (cpid < 0) {
        close(pfd[0]); close(pfd[1]);
        unlink(reqpath); if (!authpath.empty()) unlink(authpath.c_str()); return -1;
    }
    if (cpid == 0) {
        dup2(pfd[1], STDOUT_FILENO);
        close(pfd[0]); close(pfd[1]);
        execl("/bin/sh", "sh", "-c", cmd.c_str(), (char *) nullptr);
        _exit(127);
    }
    close(pfd[1]);
    FILE *p = fdopen(pfd[0], "r");
    if (!p) {
        close(pfd[0]); kill(cpid, SIGTERM); waitpid(cpid, nullptr, 0);
        unlink(reqpath); if (!authpath.empty()) unlink(authpath.c_str()); return -1;
    }

    /* Grown on demand: the server assigns each choice a stable `index` in every
     * chunk, so deltas route by that rather than by arrival order. */
    std::vector<AccChoice> choices(1);
    RespStats st;

    /* Anything that is not an SSE frame. On a rejected request the body is a plain
     * JSON error object, which the `data:` filter below would drop silently — the
     * turn would then come back blank with no reason given. Kept so the failure can
     * be reported verbatim. */
    std::string nonsse;
    bool saw_data = false;

    char *line = nullptr; size_t cap = 0; ssize_t len;
    bool looped = false;
    AnswerKey akey;
    const bool akey_on = g_answer_key_req;
    if (akey_on) { akey.curl_pid = cpid; akey.start(port); }
    /* Our own clock, for servers that send no llama-server `timings` block (hosted
       APIs, other OpenAI-compatible servers): without it the caller divided the tokens by the whole
       request — prompt reading included — and a short turn after a 4k prompt read
       11 tok/s from a server generating at 70+. */
    const double t_req = srvchat_now_s();
    double t_first = 0.0;
    while (!looped && (len = getline(&line, &cap, p)) != -1) {
        char *j = strstr(line, "data:");
        if (!j) {
            if (nonsse.size() < 4096) nonsse.append(line, (size_t) len);
            continue;
        }
        saw_data = true;
        j += 5; while (*j == ' ') j++;
        if (strncmp(j, "[DONE]", 6) == 0) break;

        json d;
        try { d = json::parse(j); } catch (...) { continue; }
        if (akey_on && d.contains("id") && d["id"].is_string()) akey.set_id(d["id"].get<std::string>());

        if (d.contains("choices") && d["choices"].is_array()) {
            for (const json &ch : d["choices"]) {
                size_t ci = ch.value("index", 0);
                if (ci >= choices.size()) choices.resize(ci + 1);
                AccChoice &acc = choices[ci];

                if (ch.contains("delta") && ch["delta"].is_object()) {
                    const json &delta = ch["delta"];
                    /* The first generated token ends the prompt phase: a role-only
                       opening chunk does not count, real text or a tool call does. */
                    if (t_first == 0.0 &&
                        ((delta.contains("reasoning_content") && delta["reasoning_content"].is_string() &&
                          !delta["reasoning_content"].get_ref<const std::string &>().empty()) ||
                         (delta.contains("content") && delta["content"].is_string() &&
                          !delta["content"].get_ref<const std::string &>().empty()) ||
                         (delta.contains("tool_calls") && delta["tool_calls"].is_array() &&
                          !delta["tool_calls"].empty())))
                        t_first = srvchat_now_s();
                    if (delta.contains("reasoning_content") && delta["reasoning_content"].is_string()) {
                        std::string r = delta["reasoning_content"].get<std::string>();
                        if (!r.empty()) {
                            acc.reasoning += r;
                            if (akey_on) akey.thinking = true;
                            if (on_reasoning) on_reasoning((int) ci, r.c_str(), ud);
                            if (!acc.budget_hit && !g_budget_msg.empty()) {
                                /* search only the tail the cue could straddle */
                                size_t span = g_budget_msg.size() + r.size();
                                size_t from = acc.reasoning.size() > span ? acc.reasoning.size() - span : 0;
                                if (acc.reasoning.find(g_budget_msg, from) != std::string::npos) {
                                    acc.budget_hit = true;
                                    fprintf(stderr, "\n\033[33m[think-budget] reasoning hit %d tokens"
                                                    " -- the model was told to answer now\033[0m\n", g_budget_n);
                                }
                            }
                            if (check_loop(acc.reasoning, acc.checked_r, "thinking")) {
                                acc.finish = "loop"; looped = true;
                            }
                        }
                    }
                    if (delta.contains("content") && delta["content"].is_string()) {
                        std::string c = delta["content"].get<std::string>();
                        if (!c.empty()) {
                            acc.content += c;
                            if (akey_on) akey.thinking = false;   /* the answer has begun */
                            if (on_content) on_content((int) ci, c.c_str(), ud);
                            if (check_loop(acc.content, acc.checked_c, "answer")) {
                                acc.finish = "loop"; looped = true;
                            }
                        }
                    }
                    if (delta.contains("tool_calls") && delta["tool_calls"].is_array()) {
                        for (const json &tc : delta["tool_calls"]) {
                            size_t idx = tc.value("index", 0);
                            if (idx >= acc.tools.size()) acc.tools.resize(idx + 1);
                            AccTool &at = acc.tools[idx];
                            if (tc.contains("id") && tc["id"].is_string()) at.id = tc["id"].get<std::string>();
                            if (tc.contains("function") && tc["function"].is_object()) {
                                const json &fn = tc["function"];
                                if (fn.contains("name") && fn["name"].is_string()) at.name = fn["name"].get<std::string>();
                                if (fn.contains("arguments") && fn["arguments"].is_string()) at.args += fn["arguments"].get<std::string>();
                            }
                        }
                    }
                }
                if (acc.finish != "loop" &&
                    ch.contains("finish_reason") && ch["finish_reason"].is_string())
                    acc.finish = ch["finish_reason"].get<std::string>();
            }
        }
        if (d.contains("usage") && d["usage"].is_object()) {
            const json &u = d["usage"];
            st.prompt_tokens     = u.value("prompt_tokens", 0);
            st.completion_tokens = u.value("completion_tokens", 0);
            /* OpenAI-schema breakdowns. Present on hosted providers (Fireworks sends
             * both), absent on llama-server — hence the guarded reads. */
            if (u.contains("prompt_tokens_details") && u["prompt_tokens_details"].is_object())
                st.cached_tokens = u["prompt_tokens_details"].value("cached_tokens", 0);
            if (u.contains("completion_tokens_details") && u["completion_tokens_details"].is_object())
                st.reasoning_tokens = u["completion_tokens_details"].value("reasoning_tokens", 0);
        }
        if (d.contains("timings") && d["timings"].is_object()) {
            const json &t = d["timings"];
            st.tps          = t.value("predicted_per_second", 0.0);
            st.prompt_tps   = t.value("prompt_per_second", 0.0);
            st.prompt_n     = t.value("prompt_n", 0);
            st.prompt_ms    = t.value("prompt_ms", 0.0);
            st.predicted_ms = t.value("predicted_ms", 0.0);
        }
    }
    free(line);
    /* No server timings: split the request at the first token. Decode speed is the
       tokens after it over the time after it; the prompt time is the wait for it.
       prompt_tps stays 0 — the server did not say how many prompt tokens it
       actually processed (a reused prefix is not work), so no rate is honest. */
    if (st.tps <= 0.0 && t_first > 0.0) {
        const double t_end = srvchat_now_s();
        if (st.completion_tokens > 1 && t_end > t_first)
            st.tps = (st.completion_tokens - 1) / (t_end - t_first);
        if (st.prompt_ms <= 0.0) st.prompt_ms = (t_first - t_req) * 1000.0;
    }
    if (akey_on) akey.finish();
    fclose(p);   /* after a loop: curl gets SIGPIPE, the connection drops, the server stops */
    waitpid(cpid, nullptr, 0);
    unlink(reqpath);
    if (!authpath.empty()) unlink(authpath.c_str());

    /* No SSE at all means the request never became a completion: an auth failure, an
     * unknown model id, a rate limit, a bad field. Say which, instead of handing the
     * caller an empty turn. Trimmed — provider error bodies can be long. */
    if (!saw_data && !nonsse.empty()) {
        std::string msg = nonsse;
        try {                                  /* pull out the human-readable part */
            json e = json::parse(nonsse);
            if (e.contains("error")) {
                const json &er = e["error"];
                if (er.is_string())            msg = er.get<std::string>();
                else if (er.is_object() && er.contains("message") && er["message"].is_string())
                    msg = er["message"].get<std::string>();
                else                           msg = er.dump();
            }
        } catch (...) { /* not JSON — show the raw body */ }
        while (!msg.empty() && (msg.back() == '\n' || msg.back() == '\r')) msg.pop_back();
        if (msg.size() > 600) msg.resize(600);
        /* "This model does not support image inputs" (Fireworks), "Unsupported
         * ChatMessageContent type: image_url" (gpt-oss), and llama-server's
         * "image input is not supported - hint: provide the mmproj" all mean the
         * same thing, and all of them fail the WHOLE request: no text, no tool
         * call, turn over. Measured once at 11 tool calls — a build and three
         * renders — discarded because the model could not look at the picture.
         * Record it so the caller can drop the image and carry on. */
        {
            std::string low = msg;
            for (auto &c : low) c = (char) tolower((unsigned char) c);
            if (low.find("image") != std::string::npos &&
                (low.find("not support") != std::string::npos ||
                 low.find("unsupported")  != std::string::npos))
                g_vision_unsupported = true;
        }
        fprintf(stderr, "\033[1;31m[%s] request failed:\033[0m %s\n",
                g_rem_on ? "api" : "server", msg.c_str());
    }

    /* The server reports one usage block for the whole response, so per-choice
     * completion_tokens is not available; every choice carries the same figure.
     * Since best-of-N keeps exactly one choice, that is the count that actually
     * enters the conversation, which is what the ctx meter needs. */
    int filled = 0;
    for (size_t i = 0; i < choices.size() && filled < max_out; i++) {
        SrvChatResult *r = finalize_choice(choices[i], st);
        if (!r) break;
        out[filled++] = r;
    }
    return filled;
}

/* On a loop, retry the turn ONCE with a presence penalty — the knob model cards
 * name for endless repetition (Raon-1 recommends 1.5 for this). A second loop
 * comes back as finish_reason "loop" with the repeats cut, so the turn ends
 * instead of hanging. BASI_NO_LOOP_RETRY=1 skips the retry. */
extern "C" int srvchat_complete_n(
        int port, const char *messages_json, const char *tools_json,
        const SrvSampling *samp, int n_predict, int n_choices,
        void (*on_content)(int, const char *, void *),
        void (*on_reasoning)(int, const char *, void *),
        void *ud, SrvChatResult **out, int max_out) {
    int got = complete_n_once(port, messages_json, tools_json, samp, n_predict, n_choices,
                              on_content, on_reasoning, ud, out, max_out);
    bool looped = false;
    for (int i = 0; i < got; i++)
        if (out[i] && out[i]->finish_reason && !strcmp(out[i]->finish_reason, "loop")) looped = true;
    const char *nr = getenv("BASI_NO_LOOP_RETRY");
    if (!looped || (nr && *nr && atoi(nr))) return got;

    SrvSampling s2;
    if (samp) s2 = *samp;
    else s2 = SrvSampling{ -1.0, 0.0, -1, -1.0, 0, -1.0, -1, 0.0 };
    if (s2.presence_penalty < 1.5) s2.presence_penalty = 1.5;
    fprintf(stderr, "\033[33m[loop] retrying this turn once with presence_penalty %.1f\033[0m\n",
            s2.presence_penalty);
    for (int i = 0; i < got; i++) srvchat_free(out[i]);
    return complete_n_once(port, messages_json, tools_json, &s2, n_predict, n_choices,
                           on_content, on_reasoning, ud, out, max_out);
}

/* Single-choice entry point — unchanged signature, so the five existing call
 * sites (model.c:155 and the selftests) need no edit. */
struct OneShim { void (*c)(const char *, void *); void (*r)(const char *, void *); void *ud; };
static void shim_content(int, const char *chunk, void *ud) {
    OneShim *s = (OneShim *) ud; if (s->c) s->c(chunk, s->ud);
}
static void shim_reason(int, const char *chunk, void *ud) {
    OneShim *s = (OneShim *) ud; if (s->r) s->r(chunk, s->ud);
}

extern "C" SrvChatResult *srvchat_complete(
        int port, const char *messages_json, const char *tools_json,
        const SrvSampling *samp, int n_predict,
        void (*on_content)(const char *, void *),
        void (*on_reasoning)(const char *, void *),
        void *ud) {

    OneShim shim{on_content, on_reasoning, ud};
    SrvChatResult *one = nullptr;
    int got = srvchat_complete_n(port, messages_json, tools_json, samp, n_predict, 1,
                                 on_content   ? shim_content : nullptr,
                                 on_reasoning ? shim_reason  : nullptr,
                                 &shim, &one, 1);
    return got == 1 ? one : nullptr;
}

extern "C" void srvchat_free(SrvChatResult *r) {
    if (!r) return;
    free(r->content);
    free(r->reasoning);
    free(r->finish_reason);
    for (int i = 0; i < r->n_tool_calls; i++) {
        free(r->tool_calls[i].id);
        free(r->tool_calls[i].name);
        free(r->tool_calls[i].arguments);
    }
    free(r->tool_calls);
    free(r);
}

/* ── /embedding client ───────────────────────────────────────────────────── */

extern "C" int srvchat_embed(int port, const char *text, float *out, int max_dim) {
    if (!text || !out || max_dim <= 0) return -1;

    std::string body;
    try { nlohmann::json req; req["content"] = text; body = req.dump(); }
    catch (...) { return -1; }

    char reqpath[] = "/tmp/basi_srvemb_XXXXXX";
    int rfd = mkstemp(reqpath);
    if (rfd < 0) return -1;
    { FILE *rf = fdopen(rfd, "w"); if (!rf) { close(rfd); unlink(reqpath); return -1; }
      fwrite(body.data(), 1, body.size(), rf); fclose(rf); }

    char cmd[512];
    snprintf(cmd, sizeof cmd,
        "curl -s -X POST http://127.0.0.1:%d/embedding "
        "-H 'Content-Type: application/json' --data-binary @%s", port, reqpath);

    FILE *p = popen(cmd, "r");
    if (!p) { unlink(reqpath); return -1; }
    std::string resp;
    { char buf[8192]; size_t n; while ((n = fread(buf, 1, sizeof buf, p)) > 0) resp.append(buf, n); }
    pclose(p);
    unlink(reqpath);

    try {
        nlohmann::json d = nlohmann::json::parse(resp);
        // Response is [{"index":0,"embedding":[...] or [[...]]}] (native) or
        // {"embedding":[...]} — locate the float vector, flattening one nesting level.
        const nlohmann::json *emb = nullptr;
        if (d.is_array() && !d.empty() && d[0].is_object() && d[0].contains("embedding"))
            emb = &d[0]["embedding"];
        else if (d.is_object() && d.contains("embedding"))
            emb = &d["embedding"];
        if (!emb || !emb->is_array() || emb->empty()) return -1;
        const nlohmann::json *vec = emb;
        if ((*emb)[0].is_array()) vec = &(*emb)[0];   // "embedding":[[...]] → row 0
        if (!vec->is_array()) return -1;
        int n = (int) vec->size();
        if (n > max_dim) n = max_dim;
        for (int i = 0; i < n; i++) out[i] = (*vec)[i].get<float>();
        return n;
    } catch (...) { return -1; }
}

/* Locate the float vector inside one response object, flattening the one level
 * of nesting llama-server uses ("embedding":[[...]]). Shared by both embed paths. */
static const json *embed_vec_of(const json &obj) {
    if (!obj.is_object() || !obj.contains("embedding")) return nullptr;
    const json *emb = &obj["embedding"];
    if (!emb->is_array() || emb->empty()) return nullptr;
    if ((*emb)[0].is_array()) emb = &(*emb)[0];
    return emb->is_array() ? emb : nullptr;
}

extern "C" int srvchat_embed_batch(int port, const char **texts, int n,
                                   float *out, int max_dim) {
    if (!texts || !out || n <= 0 || max_dim <= 0) return -1;

    std::string body;
    try {
        json arr = json::array();
        for (int i = 0; i < n; i++) arr.push_back(texts[i] ? texts[i] : "");
        json req; req["content"] = std::move(arr);
        /* Tool output is arbitrary fetched bytes; never let one bad sequence
         * abort serialization (same reasoning as the chat path). */
        body = req.dump(-1, ' ', false, json::error_handler_t::replace);
    } catch (...) { return -1; }

    char reqpath[] = "/tmp/basi_srvembb_XXXXXX";
    int rfd = mkstemp(reqpath);
    if (rfd < 0) return -1;
    { FILE *rf = fdopen(rfd, "w"); if (!rf) { close(rfd); unlink(reqpath); return -1; }
      fwrite(body.data(), 1, body.size(), rf); fclose(rf); }

    char cmd[512];
    snprintf(cmd, sizeof cmd,
        "curl -s -X POST http://127.0.0.1:%d/embedding "
        "-H 'Content-Type: application/json' --data-binary @%s", port, reqpath);

    FILE *p = popen(cmd, "r");
    if (!p) { unlink(reqpath); return -1; }
    std::string resp;
    { char buf[65536]; size_t k; while ((k = fread(buf, 1, sizeof buf, p)) > 0) resp.append(buf, k); }
    pclose(p);
    unlink(reqpath);

    try {
        json d = json::parse(resp);
        if (!d.is_array() || d.empty()) return -1;      /* an error object lands here too */

        int dim = 0;
        int filled = 0;
        for (const json &obj : d) {
            const json *vec = embed_vec_of(obj);
            if (!vec) continue;
            /* Route by the server's index; arrival order is not guaranteed. */
            int idx = obj.value("index", -1);
            if (idx < 0 || idx >= n) continue;
            int cnt = (int) vec->size();
            if (cnt > max_dim) cnt = max_dim;
            if (dim == 0) dim = cnt;
            else if (cnt != dim) return -1;             /* ragged: refuse rather than corrupt */
            float *dst = out + (size_t) idx * (size_t) max_dim;
            for (int i = 0; i < cnt; i++) dst[i] = (*vec)[i].get<float>();
            filled++;
        }
        /* A partial batch would silently leave stale/zero vectors behind, which
         * corrupts retrieval quality invisibly — fail loudly instead. */
        if (filled != n || dim == 0) return -1;
        return dim;
    } catch (...) { return -1; }
}

/* ── self-test ──────────────────────────────────────────────────────────── */

static void st_content(const char *c, void *) { fputs(c, stdout); fflush(stdout); }
static void st_reason(const char *c, void *)  { fprintf(stderr, "\033[90m%s\033[0m", c); fflush(stderr); }

extern "C" void srvchat_selftest(const char *model_path, int ngl, int ctx) {
    const char *server_bin = backend_active()->server_bin;   /* honors $BASI_SERVER_BIN */
    const int port = 8181;

    char extra[160] = "--jinja --reasoning-format auto";
    const char *spec = getenv("BASI_SPEC");
    if (spec && *spec) {
        int nmax = 1; const char *e = getenv("BASI_SPEC_NMAX"); if (e && *e) nmax = atoi(e);
        char sp[80]; snprintf(sp, sizeof sp, " -fa on --spec-type %s --spec-draft-n-max %d", spec, nmax);
        strncat(extra, sp, sizeof extra - strlen(extra) - 1);
    }

    fprintf(stderr, "\n=== srvchat self-test (ngl=%d ctx=%d) ===\n[srvchat] spawning llama-server…\n", ngl, ctx);
    pid_t pid = srvgen_spawn(server_bin, model_path, ngl, ctx, extra, port, "/tmp/basi_srvgen.log", 300);
    if (pid < 0) { fprintf(stderr, "[srvchat] spawn/health FAILED (see /tmp/basi_srvgen.log)\n"); return; }
    fprintf(stderr, "[srvchat] ready. streaming a chat completion (bash tool available):\n---\n");

    const char *messages = "[{\"role\":\"user\",\"content\":\"Think briefly, then list the files in the current directory.\"}]";
    const char *tools =
        "[{\"type\":\"function\",\"function\":{\"name\":\"bash\",\"description\":\"run a shell command\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\"}},\"required\":[\"command\"]}}}]";

    SrvSampling samp = { .temperature = 0.0, .repeat_penalty = 1.1, .repeat_last_n = 256,
                         .min_p = 0.05, .top_k = 0, .top_p = 1.0, .seed = -1,
                         .presence_penalty = 0.0 };

    /* BASI_SRV_CHAT_N>1 exercises the best-of-N path: one prefill, N sampled
     * continuations, deltas routed by choice index. Uses temp 0.4 (the real agent
     * default) because temp 0 forces top_k=1 above and every choice would be
     * identical, which would make the divergence check meaningless. */
    int n_choices = 1;
    if (const char *e = getenv("BASI_SRV_CHAT_N"); e && *e && atoi(e) > 1) n_choices = atoi(e);
    if (n_choices > 1) {
        samp.temperature = 0.4;
        fprintf(stderr, "[srvchat] best-of-N mode: n=%d (one prefill, %d samples)\n",
                n_choices, n_choices);
        std::vector<SrvChatResult *> outs((size_t) n_choices, nullptr);
        int got = srvchat_complete_n(port, messages, tools, &samp, 200, n_choices,
                                     nullptr, nullptr, nullptr, outs.data(), n_choices);
        fprintf(stderr, "\n---\n[srvchat] choices returned: %d (asked %d)\n", got, n_choices);
        int distinct = 0;
        for (int i = 0; i < got; i++) {
            if (!outs[i]) { fprintf(stderr, "  [%d] NULL\n", i); continue; }
            const char *c = outs[i]->content ? outs[i]->content : "";
            bool dup = false;
            for (int k = 0; k < i; k++)
                if (outs[k] && outs[k]->content && strcmp(outs[k]->content, c) == 0) { dup = true; break; }
            if (!dup) distinct++;
            fprintf(stderr, "  [%d] %zu bytes  tool_calls=%d  finish=%s  %.60s\n",
                    i, strlen(c), outs[i]->n_tool_calls,
                    outs[i]->finish_reason ? outs[i]->finish_reason : "(none)", c);
        }
        fprintf(stderr, "[srvchat] distinct=%d/%d  prompt_tokens=%d (paid ONCE)\n",
                distinct, got, got > 0 && outs[0] ? outs[0]->prompt_tokens : 0);
        for (int i = 0; i < got; i++) srvchat_free(outs[i]);
        srvgen_kill(pid);
        fprintf(stderr, "[srvchat] server killed. done.\n");
        return;
    }

    SrvChatResult *r = srvchat_complete(port, messages, tools, &samp, 200, st_content, st_reason, nullptr);
    fprintf(stderr, "\n---\n");
    if (!r) { fprintf(stderr, "[srvchat] request FAILED\n"); srvgen_kill(pid); return; }

    fprintf(stderr, "[srvchat] finish=%s  prompt_tokens=%d  completion_tokens=%d  %.2f tok/s\n",
            r->finish_reason ? r->finish_reason : "(none)", r->prompt_tokens, r->completion_tokens, r->tps);
    fprintf(stderr, "[srvchat] content bytes=%zu  reasoning bytes=%zu  tool_calls=%d\n",
            r->content ? strlen(r->content) : 0, r->reasoning ? strlen(r->reasoning) : 0, r->n_tool_calls);
    for (int i = 0; i < r->n_tool_calls; i++)
        fprintf(stderr, "[srvchat]   tool_call[%d]: %s(%s)  id=%s\n",
                i, r->tool_calls[i].name, r->tool_calls[i].arguments, r->tool_calls[i].id);

    srvchat_free(r);
    srvgen_kill(pid);
    fprintf(stderr, "[srvchat] server killed. done.\n");
}
