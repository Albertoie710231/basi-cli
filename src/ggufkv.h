#ifndef BASI_GGUFKV_H
#define BASI_GGUFKV_H
/* Read one numeric metadata value from a GGUF header, by key suffix.
 *
 * The model file declares facts about itself that BASI otherwise guesses from the
 * filename: whether it carries an MTP head (`<arch>.nextn_predict_layers`), and the
 * vendor's recommended sampling (`general.sampling.temp`, `.top_k`, ...). The
 * filename guess is wrong in practice — Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf has an MTP
 * head and no "MTP" in its name.
 *
 * Only the metadata block is read (arrays such as the tokenizer vocab are seeked
 * past, not loaded), so this is cheap even on a 30 GB file. */
#ifdef __cplusplus
extern "C" {
#endif

/* Find the first key that ends with `key_suffix` exactly as given (pass
 * ".nextn_predict_layers" to match any arch, or the full "general.sampling.temp").
 * Numeric and bool values only.
 * Returns 1 and sets *out when found, 0 when absent, -1 when the file is not a
 * readable GGUF. */
int gguf_kv_number(const char *path, const char *key_suffix, double *out);

/* Is `path` a standalone per-layer-embedding (PLE) table: a GGUF holding exactly
 * one tensor, per_layer_token_embd.weight? Qwen4 ships its 20B-parameter n-gram
 * table this way, as one file shared by every quant, which llama-server loads with
 * --ple and reads from the SSD. Returns 1 yes, 0 no (or not a readable GGUF). */
int gguf_is_ple_table(const char *path);

#ifdef __cplusplus
}
#endif
#endif
