/* ggufkv.c — read one numeric GGUF metadata value. See ggufkv.h. */
#define _FILE_OFFSET_BITS 64
#include "ggufkv.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/types.h>

/* GGUF value types (gguf.h). */
enum { T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_U64, T_I64, T_F64 };

static int scalar_size(uint32_t t) {
    switch (t) {
    case T_U8: case T_I8: case T_BOOL:   return 1;
    case T_U16: case T_I16:              return 2;
    case T_U32: case T_I32: case T_F32:  return 4;
    case T_U64: case T_I64: case T_F64:  return 8;
    default:                             return 0;
    }
}

static int read_scalar(FILE *f, uint32_t t, double *out) {
    unsigned char b[8];
    int n = scalar_size(t);
    if (n == 0 || fread(b, 1, (size_t) n, f) != (size_t) n) return -1;
    switch (t) {
    case T_U8:  *out = b[0]; break;
    case T_I8:  *out = (int8_t) b[0]; break;
    case T_BOOL:*out = b[0] != 0; break;
    case T_U16: { uint16_t v; memcpy(&v, b, 2); *out = v; } break;
    case T_I16: { int16_t  v; memcpy(&v, b, 2); *out = v; } break;
    case T_U32: { uint32_t v; memcpy(&v, b, 4); *out = v; } break;
    case T_I32: { int32_t  v; memcpy(&v, b, 4); *out = v; } break;
    case T_F32: { float    v; memcpy(&v, b, 4); *out = v; } break;
    case T_U64: { uint64_t v; memcpy(&v, b, 8); *out = (double) v; } break;
    case T_I64: { int64_t  v; memcpy(&v, b, 8); *out = (double) v; } break;
    case T_F64: { double   v; memcpy(&v, b, 8); *out = v; } break;
    }
    return 0;
}

/* Skip one value of type t (the type tag already consumed). */
static int skip_value(FILE *f, uint32_t t, int depth) {
    if (depth > 4) return -1;                       /* nested arrays: not in real files */
    if (t == T_STR) {
        uint64_t len;
        if (fread(&len, 8, 1, f) != 1) return -1;
        return fseeko(f, (off_t) len, SEEK_CUR);
    }
    if (t == T_ARR) {
        uint32_t at; uint64_t n;
        if (fread(&at, 4, 1, f) != 1 || fread(&n, 8, 1, f) != 1) return -1;
        int sz = scalar_size(at);
        if (sz > 0) return fseeko(f, (off_t) (n * (uint64_t) sz), SEEK_CUR);
        for (uint64_t i = 0; i < n; i++)
            if (skip_value(f, at, depth + 1) != 0) return -1;
        return 0;
    }
    int sz = scalar_size(t);
    return sz > 0 ? fseeko(f, sz, SEEK_CUR) : -1;
}

static int ends_with(const char *s, size_t sl, const char *suf) {
    size_t n = strlen(suf);
    return sl >= n && memcmp(s + sl - n, suf, n) == 0;
}

int gguf_kv_number(const char *path, const char *key_suffix, double *out) {
    if (!path || !key_suffix || !out) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    char magic[4]; uint32_t ver; uint64_t n_tensors, n_kv;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "GGUF", 4) != 0 ||
        fread(&ver, 4, 1, f) != 1 || fread(&n_tensors, 8, 1, f) != 1 ||
        fread(&n_kv, 8, 1, f) != 1) { fclose(f); return -1; }

    int rc = 0;
    char key[512];
    for (uint64_t i = 0; i < n_kv; i++) {
        uint64_t kl; uint32_t t;
        if (fread(&kl, 8, 1, f) != 1) { rc = -1; break; }
        int match = 0;
        if (kl < sizeof key) {
            if (fread(key, 1, (size_t) kl, f) != kl) { rc = -1; break; }
            match = ends_with(key, (size_t) kl, key_suffix);
        } else if (fseeko(f, (off_t) kl, SEEK_CUR) != 0) { rc = -1; break; }
        if (fread(&t, 4, 1, f) != 1) { rc = -1; break; }
        if (match && scalar_size(t) > 0) {
            rc = read_scalar(f, t, out) == 0 ? 1 : -1;
            break;
        }
        if (skip_value(f, t, 0) != 0) { rc = -1; break; }
    }
    fclose(f);
    return rc;
}

int gguf_is_ple_table(const char *path) {
    if (!path) return 0;
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    char magic[4]; uint32_t ver; uint64_t n_tensors, n_kv;
    int yes = 0;
    if (fread(magic, 1, 4, f) == 4 && memcmp(magic, "GGUF", 4) == 0 &&
        fread(&ver, 4, 1, f) == 1 && fread(&n_tensors, 8, 1, f) == 1 &&
        fread(&n_kv, 8, 1, f) == 1 && n_tensors == 1) {
        int ok = 1;
        for (uint64_t i = 0; i < n_kv && ok; i++) {      /* skip the metadata block */
            uint64_t kl; uint32_t t;
            ok = fread(&kl, 8, 1, f) == 1 && fseeko(f, (off_t) kl, SEEK_CUR) == 0 &&
                 fread(&t, 4, 1, f) == 1 && skip_value(f, t, 0) == 0;
        }
        /* first tensor info starts with its name: u64 length + bytes */
        static const char want[] = "per_layer_token_embd.weight";
        char name[sizeof want];
        uint64_t nl;
        if (ok && fread(&nl, 8, 1, f) == 1 && nl == sizeof want - 1 &&
            fread(name, 1, (size_t) nl, f) == nl)
            yes = memcmp(name, want, (size_t) nl) == 0;
    }
    fclose(f);
    return yes;
}
