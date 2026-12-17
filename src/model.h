#ifndef BASI_MODEL_H
#define BASI_MODEL_H

#include <stddef.h>
#include "basi_types.h"
#include "srvgen.h"   /* SrvSampling (server-backed generation knobs) */


/* ── Launch config (returned by interactive picker) ────────────────── */
typedef struct {
    char *model_path;  /* malloc'd, caller frees */
    int   gpu_layers;
    int   ctx_size;
    float temperature;
    int   spec_draft_mtp;  /* 1 = launch llama-server with --spec-type draft-mtp (MTP models) */
    int   flash_attn;      /* 1 = -fa on */
    int   cpu_moe;         /* 1 = --cpu-moe (MoE: experts to RAM, attention to GPU) */
    /* Name of the selected llama-server binary, or NULL when the BACKEND row was
     * hidden (fewer than two declared) or untouched. Borrowed from the backend
     * module's static list — not malloc'd, and outlives the caller. */
    const char *backend;
    /* Set instead of model_path when the choice was made on the hosted tab:
     * api_model is the id to send (malloc'd, caller frees) and api_provider is
     * borrowed from the PickerRemote the picker was given. */
    char       *api_model;
    const char *api_provider;
} LaunchConfig;

/* The picker's hosted tab, beside LOCAL. main.c fills it because it owns the
 * provider table and the key lookup; model.c only lists and draws. */
typedef struct {
    const char *label;          /* tab title, e.g. "FIREWORKS AI" */
    const char *provider;       /* provider name, handed back in LaunchConfig */
    const char *base_url;       /* OpenAI-compatible base the list comes from */
    const char *api_key;        /* NULL/"" → the tab says which variable to export */
    const char *key_env;        /* that variable, for the message */
    const char *current_model;  /* hosted id in use now, or NULL. Non-NULL opens the
                                   picker on this tab with it selected. */
} PickerRemote;

/* remote may be NULL: no hosted tab, the local-only picker. */
LaunchConfig pick_model(const PickerRemote *remote);

/* Predicted VRAM in MB for `model_path` at ngl/ctx — the same figure the picker's
 * MEMORY row shows (GGUF tensor walk + per-layer KV + overhead term). Returns <0 if
 * the GGUF can't be read. Exposed so the launch path can hold the estimate up
 * against what the GPU actually reports afterwards. ngl<0 means "all layers". */
double basi_predict_vram_mb(const char *model_path, int ngl, int ctx);

/* The picker's rule, for launches that skip the picker (-m, $BASI_MODEL, the saved
 * default): an MoE whose expert weights the GGUF lists runs with --cpu-moe, experts
 * in system RAM. basi_predict_vram_mb already assumes it, so a launch without it
 * puts every expert on the GPU while the estimate says it fits. */
bool basi_model_prefers_cpu_moe(const char *model_path);

/* Scan the model search dirs for .gguf files. Fills *out with a malloc'd array
 * of malloc'd path strings (caller frees each, then the array) and returns the
 * count. Used by the /model command to resolve a name substring to a path. */
int basi_list_models(char ***out);


/* ── Generation ────────────────────────────────────────────────────── */
typedef struct {
    char  *text;          /* malloc'd, caller frees */
    size_t prompt_tokens; /* whole prompt, incl. the KV-cache-hit prefix — this is
                             context OCCUPANCY, and not the work the server did */
    size_t gen_tokens;
    size_t prompt_n;      /* prompt tokens actually EVALUATED (cache misses only) */
    double prompt_time_s; /* real seconds spent prefilling, measured by the server.
                             Do NOT reconstruct it as prompt_tokens/prompt_tps: those
                             have different denominators and the result is ~800x high
                             on a cache hit. Pair it with prompt_n, never prompt_tokens. */
    double prompt_tps;    /* server's prefill rate, over prompt_n */
    double gen_time_s;
    size_t cached_tokens; /* subset of prompt_tokens served from the provider's prompt
                             cache (hosted APIs bill these at a discount). 0 locally. */
    size_t reasoning_tokens; /* thinking tokens, already inside gen_tokens. 0 locally. */
} GenerateResult;

/* Server-backed generation: when basi_srv_port>0, generate() delegates to a
   spawned llama-server (set by main.c). basi_srv_model = a vocab_only handle for
   deriving the tool grammar. */
extern int basi_srv_port;
/* Sampling knobs for the server /completion request (filled by main.c to mirror
   the native sampler chain). */
extern SrvSampling basi_srv_sampling;
/* When nonzero, generate_server() omits the tool-call grammar (deepsearch sets it
   around its own ReAct loop so the main tool grammar can't leak in). */
extern int basi_srv_suppress_grammar;
/* When nonzero, build_request() sets chat_template_kwargs.enable_thinking=false on
   every /v1/chat/completions request — the scoped, per-request form of
   BASI_NO_THINK. study_ground sets it around its grounding ReAct loop so the model
   navigates the code without a <think> block per tool call; the hypothesis step
   leaves it 0 and keeps reasoning. Caller-scoped, always restored (never setenv). */
extern int basi_srv_no_think;

/* --think-budget N (BASI_THINK_BUDGET): reasoning-token cap per response on a local
   llama-server, -1 = none. See model.c. */
extern int basi_srv_think_budget;
extern const char *basi_think_budget_msg_default;

/* Server-chat generation (item 6b): serialize `messages` (+ registered tools) and
   drive /v1/chat/completions. Returns the answer text (res.text) + the server's
   prompt token count (res.prompt_tokens) and fills tc_out/n_tc_out with the
   STRUCTURED tool calls (caller frees via basi_free_tool_calls). */
struct BasiToolCall;
/* Reasoning text from the most recent generate_chat call, or NULL if there was
 * none. Borrowed, valid until the next call — do not free. Exists because a
 * reasoning model emitting a tool call returns empty content, so `text` alone
 * cannot tell you why the turn did what it did. */
const char *basi_last_reasoning(void);

GenerateResult generate_chat(const BasiMsg *messages, size_t msg_count,
                             struct BasiToolCall **tc_out, int *n_tc_out);

/* Locate a "<tool>...</tool>" tag in the model's output text.
 * Returns a pointer into `text` to the byte after "<tool>", with *out_len
 * set to the body length. Returns NULL if no tag is found. */
const char *extract_tool_call(const char *text, size_t *out_len);

#endif /* BASI_MODEL_H */
