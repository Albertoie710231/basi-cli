#ifndef BASI_TUNE_H
#define BASI_TUNE_H
/* `basi-cli tune` — measure which llama-server flags are fastest for one model on
 * THIS computer, and remember the answer.
 *
 * Why it has to be measured: MTP speculative decoding and flash attention are not
 * wins by rule. On Raon-1-nano (3B) over Vulkan on the B580, with BASI's real
 * request at ~4k context, decode was 46 tok/s with both on (what BASI picked
 * automatically for an "*MTP*" file) and 117 tok/s with both off — even though
 * 91% of MTP drafts were accepted. On the dense Qwen3.6-27B, MTP was a 2.25x win.
 * No metadata predicts which side a model lands on, and the loss only showed at
 * agent-sized contexts, not on a short prompt.
 *
 * The workload is BASI's own first request (real system prompt + real tool list),
 * plus a deep variant with a ~12k-token tool result, because a config can win
 * short and lose long. Each config is a fresh server launch (llama-server cannot
 * toggle either flag per request), one discarded warm-up per depth, then the
 * median of `reps` timed requests — a cold first run reads high.
 *
 * The verdict is written to ~/.config/basi-cli/tuned, keyed by model file and
 * server binary; the launch path applies it. */
#include "srvgen.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int reps;      /* timed requests per depth after the warm-up (default 3) */
    int n_gen;     /* tokens to generate per request (default 128) */
    int quick;     /* 1 = skip the deep-context workload */
    int port;      /* port for the throwaway servers (default 8189) */
    /* Sampling to time with: BASI's real agent sampling, NOT greedy — MTP drafts are
     * accepted more often at temperature 0, so greedy timing would flatter MTP.
     * A fixed seed keeps every repetition generating the same tokens. */
    const SrvSampling *samp;
} TuneOpts;

/* Run the measurement for `base` (model, binary, ngl, ctx, backend flags; its
 * spec/fa fields are ignored). Prints a table, writes the record. Returns 0 on
 * success, 1 if no config could be measured. */
int tune_run(const SrvLaunch *base, const char *system_prompt, const char *tools_json,
             const TuneOpts *opts);

/* The recorded best config for this model + server binary, if any. Returns 1 and
 * fills *spec (1 = draft-mtp) / *fa (1 = on, 0 = off) and a one-line summary;
 * 0 when not measured (or the model file changed since). */
int tune_lookup(const char *model_path, const char *server_bin,
                int *spec, int *fa, char *summary, size_t summary_n);

/* 1 if the GGUF declares an MTP head (<arch>.nextn_predict_layers > 0). */
int tune_model_has_mtp(const char *model_path);

#ifdef __cplusplus
}
#endif
#endif
