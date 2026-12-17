#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <time.h>
#include <unistd.h>
#include <sys/stat.h>
#include <dirent.h>
#include <termios.h>
#include <errno.h>

#include "basi_types.h"

#include "util.h"
#include "session.h"
#include "globals.h"
#include "md.h"

/* ── Session persistence ───────────────────────────────────────────── */

/* Returns malloc'd path: ~/.local/share/basi-cli/projects/<encoded-cwd>/
 * with the directory created. NULL on failure. */
char *session_dir_path(void) {
    const char *home = getenv("HOME");
    if (!home) return NULL;
    char cwd[1024];
    if (!getcwd(cwd, sizeof(cwd))) return NULL;

    char enc[1024];
    size_t i = 0;
    for (const char *p = cwd; *p && i + 1 < sizeof(enc); p++)
        enc[i++] = (*p == '/') ? '-' : *p;
    enc[i] = '\0';

    size_t need = strlen(home) + strlen(enc) + 64;
    char *path = malloc(need);
    snprintf(path, need, "%s/.local/share/basi-cli/projects/%s", home, enc);
    if (mkdir_p(path) != 0) { free(path); return NULL; }
    return path;
}

void session_write_record(FILE *fp, const char *role, const char *content) {
    if (!fp) return;
    StringBuf sb;
    sb_init(&sb);
    sb_append_str(&sb, "{\"role\":");
    json_escape_into(&sb, role);
    sb_append_str(&sb, ",\"content\":");
    json_escape_into(&sb, content);
    sb_append_str(&sb, "}\n");
    fwrite(sb.data, 1, sb.len, fp);
    fflush(fp);
    sb_free(&sb);
}

/* Strict parser for our own writer's format: {"role":"X","content":"Y"} */
static int parse_session_line(const char *line, char **out_role, char **out_content) {
    *out_role = NULL;
    *out_content = NULL;
    const char *p = line;
    while (*p == ' ' || *p == '\t') p++;
    if (*p != '{') return -1;
    p++;

    for (int pair = 0; pair < 2; pair++) {
        while (*p == ' ' || *p == ',') p++;
        if (*p != '"') goto fail;
        p++;
        const char *kstart = p;
        while (*p && *p != '"') p++;
        if (*p != '"') goto fail;
        size_t klen = (size_t)(p - kstart);
        char key[16];
        if (klen >= sizeof(key)) goto fail;
        memcpy(key, kstart, klen);
        key[klen] = '\0';
        p++;
        while (*p == ' ' || *p == ':') p++;
        if (*p != '"') goto fail;
        p++;

        StringBuf val;
        sb_init(&val);
        while (*p && *p != '"') {
            if (*p == '\\') {
                p++;
                switch (*p) {
                    case 'n':  sb_append_char(&val, '\n'); break;
                    case 'r':  sb_append_char(&val, '\r'); break;
                    case 't':  sb_append_char(&val, '\t'); break;
                    case 'b':  sb_append_char(&val, '\b'); break;
                    case 'f':  sb_append_char(&val, '\f'); break;
                    case '"':  sb_append_char(&val, '"');  break;
                    case '\\': sb_append_char(&val, '\\'); break;
                    case '/':  sb_append_char(&val, '/');  break;
                    case 'u': {
                        if (!p[1] || !p[2] || !p[3] || !p[4]) { sb_free(&val); goto fail; }
                        char hex[5] = { p[1], p[2], p[3], p[4], 0 };
                        unsigned int code = (unsigned int)strtoul(hex, NULL, 16);
                        if (code < 0x80) {
                            sb_append_char(&val, (char)code);
                        } else if (code < 0x800) {
                            sb_append_char(&val, (char)(0xC0 | (code >> 6)));
                            sb_append_char(&val, (char)(0x80 | (code & 0x3F)));
                        } else {
                            sb_append_char(&val, (char)(0xE0 | (code >> 12)));
                            sb_append_char(&val, (char)(0x80 | ((code >> 6) & 0x3F)));
                            sb_append_char(&val, (char)(0x80 | (code & 0x3F)));
                        }
                        p += 4;
                        break;
                    }
                    default: sb_append_char(&val, *p); break;
                }
                if (*p) p++;
            } else {
                sb_append_char(&val, *p++);
            }
        }
        if (*p != '"') { sb_free(&val); goto fail; }
        p++;
        sb_ensure(&val, 1);
        val.data[val.len] = '\0';

        if (strcmp(key, "role") == 0) {
            *out_role = val.data;
        } else if (strcmp(key, "content") == 0) {
            *out_content = val.data;
        } else {
            sb_free(&val);
        }
    }

    if (!*out_role || !*out_content) goto fail;
    return 0;

fail:
    free(*out_role); *out_role = NULL;
    free(*out_content); *out_content = NULL;
    return -1;
}

typedef struct {
    char  *path;
    char  *id;
    time_t mtime;
    char  *preview;
} SessionEntry;

static int session_compare_desc(const void *a, const void *b) {
    const SessionEntry *sa = a, *sb = b;
    if (sb->mtime > sa->mtime) return 1;
    if (sb->mtime < sa->mtime) return -1;
    return 0;
}

static int session_scan(const char *dir, SessionEntry **out) {
    DIR *d = opendir(dir);
    if (!d) { *out = NULL; return 0; }

    SessionEntry *list = NULL;
    int count = 0, cap = 0;
    struct dirent *ent;
    while ((ent = readdir(d))) {
        const char *name = ent->d_name;
        size_t nlen = strlen(name);
        if (nlen < 7 || strcmp(name + nlen - 6, ".jsonl") != 0) continue;

        if (count >= cap) {
            cap = cap ? cap * 2 : 8;
            list = realloc(list, cap * sizeof(SessionEntry));
        }
        SessionEntry *e = &list[count++];
        size_t plen = strlen(dir) + nlen + 2;
        e->path = malloc(plen);
        snprintf(e->path, plen, "%s/%s", dir, name);
        e->id = malloc(nlen - 5);
        memcpy(e->id, name, nlen - 6);
        e->id[nlen - 6] = '\0';
        e->preview = NULL;
        e->mtime = 0;

        struct stat st;
        if (stat(e->path, &st) == 0) e->mtime = st.st_mtime;

        FILE *f = fopen(e->path, "r");
        if (f) {
            char *line = NULL;
            size_t line_cap = 0;
            while (getline(&line, &line_cap, f) != -1) {
                char *role = NULL, *content = NULL;
                if (parse_session_line(line, &role, &content) == 0) {
                    if (strcmp(role, "user") == 0) {
                        size_t clen = strlen(content);
                        size_t show = clen > 60 ? 60 : clen;
                        e->preview = malloc(show + 4);
                        memcpy(e->preview, content, show);
                        if (clen > 60) { strcpy(e->preview + show, "..."); }
                        else { e->preview[show] = '\0'; }
                        /* strip newlines for display */
                        for (char *q = e->preview; *q; q++)
                            if (*q == '\n' || *q == '\r' || *q == '\t') *q = ' ';
                        free(role); free(content);
                        break;
                    }
                    free(role); free(content);
                }
            }
            free(line);
            fclose(f);
        }
        if (!e->preview) e->preview = strdup("(empty)");
    }
    closedir(d);

    qsort(list, count, sizeof(SessionEntry), session_compare_desc);
    *out = list;
    return count;
}

static void session_entries_free(SessionEntry *list, int count) {
    for (int i = 0; i < count; i++) {
        free(list[i].path);
        free(list[i].id);
        free(list[i].preview);
    }
    free(list);
}

/* Returns malloc'd path of a session to load, or NULL to start a new one. */
char *session_picker(const char *dir) {
    SessionEntry *list = NULL;
    int n = session_scan(dir, &list);
    if (n == 0) return NULL;

    printf("\033[1mPrevious sessions in this directory:\033[0m\n");
    int max_show = n > 9 ? 9 : n;
    for (int i = 0; i < max_show; i++) {
        struct tm *t = localtime(&list[i].mtime);
        char ts[32];
        strftime(ts, sizeof(ts), "%Y-%m-%d %H:%M", t);
        printf("  \033[33m%d\033[0m) %s  \033[90m%s\033[0m\n",
               i + 1, ts, list[i].preview);
    }
    printf("  \033[33m0\033[0m) Start new session\n");
    printf("\nChoice [0]: ");
    fflush(stdout);

    char buf[16];
    char *result = NULL;
    if (fgets(buf, sizeof(buf), stdin)) {
        int choice = atoi(buf);
        if (choice >= 1 && choice <= max_show)
            result = strdup(list[choice - 1].path);
    }
    session_entries_free(list, n);
    return result;
}

/* Replays a session file into the messages array. Skips system records.
 * Walks newest→oldest, accumulating messages whose total content fits in
 * 30% of n_ctx tokens (estimated 4 chars per token). Caller owns the message
 * contents (each is a fresh strdup'd buffer). */
void session_load_into(
    const char *path,
    BasiMsg **messages,
    size_t *msg_count,
    size_t *msg_cap,
    int n_ctx)
{
    FILE *f = fopen(path, "r");
    if (!f) return;

    char **roles = NULL;
    char **contents = NULL;
    int count = 0, cap = 0;

    char *line = NULL;
    size_t line_cap = 0;
    while (getline(&line, &line_cap, f) != -1) {
        char *role = NULL, *content = NULL;
        if (parse_session_line(line, &role, &content) != 0) continue;
        if (strcmp(role, "system") == 0) {
            free(role); free(content);
            continue;
        }
        if (count >= cap) {
            cap = cap ? cap * 2 : 32;
            roles    = realloc(roles,    cap * sizeof(char *));
            contents = realloc(contents, cap * sizeof(char *));
        }
        roles[count] = role;
        contents[count] = content;
        count++;
    }
    free(line);
    fclose(f);

    /* 30% of n_ctx in tokens, ~4 chars per token. */
    size_t budget_chars = (size_t)((double)n_ctx * 4.0 * 0.30);
    size_t total = 0;
    int start = count;
    for (int i = count - 1; i >= 0; i--) {
        size_t clen = strlen(contents[i]);
        if (total + clen > budget_chars && start < count) break;
        total += clen;
        start = i;
    }

    int loaded = 0;
    for (int i = start; i < count; i++) {
        const char *role_lit;
        if (strcmp(roles[i], "user") == 0)           role_lit = "user";
        else if (strcmp(roles[i], "assistant") == 0) role_lit = "assistant";
        else { free(roles[i]); free(contents[i]); continue; }

        if (*msg_count >= *msg_cap) {
            *msg_cap = *msg_cap ? *msg_cap * 2 : 16;
            *messages = realloc(*messages,
                *msg_cap * sizeof(BasiMsg));
        }
        (*messages)[*msg_count].role = role_lit;
        (*messages)[*msg_count].content = contents[i];
        (*msg_count)++;
        loaded++;

        /* Re-render the turn so the human sees their prior conversation on
           resume. The model already has it in context; this is purely the
           scrollback. Match the live look: green "> " for the user turn, and
           the assistant's reply through the same markdown renderer the live
           stream uses (when active) so reloaded chats look identical. */
        if (strcmp(role_lit, "user") == 0) {
            printf("\033[32m> \033[0m%s\n", contents[i]);
        } else if (generate_markdown) {
            md_begin();
            md_feed(contents[i], strlen(contents[i]));
            md_end();
            printf("\n");
        } else {
            printf("%s\n", contents[i]);
        }

        free(roles[i]);
        contents[i] = NULL;
    }
    if (loaded > 0) printf("\n");

    for (int i = 0; i < start; i++) {
        free(roles[i]);
        free(contents[i]);
    }
    free(roles);
    free(contents);

    printf("\033[90m[Resumed: %d of %d messages, ~%zu chars (budget %zu)]\033[0m\n",
           loaded, count, total, budget_chars);
    fflush(stdout);
}

FILE *session_open_new(const char *dir, char **out_path) {
    time_t now = time(NULL);
    struct tm *t = localtime(&now);
    char id[32];
    strftime(id, sizeof(id), "%Y%m%d-%H%M%S", t);
    size_t plen = strlen(dir) + strlen(id) + 16;
    char *path = malloc(plen);
    snprintf(path, plen, "%s/%s.jsonl", dir, id);
    FILE *fp = fopen(path, "w");
    if (out_path) *out_path = path;
    else free(path);
    return fp;
}

/* ── Past sessions as documents (the agent's `sessions` tool) ───────── */

/* List entries per page. One entry is ~180 bytes, so a page stays well inside the
 * tool-result cap, which would otherwise cut the middle out of a long list. */
#define SESSION_LIST_PAGE 30

/* The first user turn opens with a "[Today's date: ...]" line the harness adds;
 * it is the same in every session, so it would push the part that tells them
 * apart out of the preview. */
static const char *skip_date_stamp(const char *s) {
    if (strncmp(s, "[Today's date:", 14) == 0) {
        const char *nl = strchr(s, '\n');
        if (nl) return nl + 1;
    }
    return s;
}

typedef struct { time_t mtime; char *line; } ListItem;

static int list_item_desc(const void *a, const void *b) {
    const ListItem *x = a, *y = b;
    return (y->mtime > x->mtime) - (y->mtime < x->mtime);
}

static void list_push(ListItem **items, int *n, int *cap, time_t mtime, const char *id,
                      const char *what, long bytes, const char *tag, const char *first) {
    char preview[124];
    size_t k = 0;
    for (const char *q = first; *q && k < 120; q++)
        preview[k++] = (*q == '\n' || *q == '\r' || *q == '\t') ? ' ' : *q;
    preview[k] = '\0';
    if (strlen(first) > 120) {           /* utf-8: back off a split sequence */
        while (k > 0 && ((unsigned char)preview[k-1] & 0xC0) == 0x80) k--;
        if (k > 0 && ((unsigned char)preview[k-1] & 0xC0) == 0xC0) k--;
        preview[k] = '\0';
        strcat(preview, "...");
    }
    char ts[32];
    strftime(ts, sizeof(ts), "%Y-%m-%d %H:%M", localtime(&mtime));
    size_t need = strlen(id) + strlen(what) + strlen(tag) + sizeof(preview) + 96;
    char *line = malloc(need);
    snprintf(line, need, "%s  %s  %s  %ld KB%s  %s\n", id, ts, what, (bytes + 1023) / 1024, tag, preview);
    if (*n >= *cap) { *cap = *cap ? *cap * 2 : 32; *items = realloc(*items, *cap * sizeof(ListItem)); }
    (*items)[(*n)++] = (ListItem){ mtime, line };
}

/* Claude Code conversations rendered by `import claude` (dream.cpp): their first
 * lines carry the message count and first user message. */
static void list_claude(const char *dir, ListItem **items, int *n, int *cap) {
    char cdir[4096];
    snprintf(cdir, sizeof(cdir), "%s/claude", dir);
    DIR *d = opendir(cdir);
    if (!d) return;
    struct dirent *ent;
    while ((ent = readdir(d))) {
        size_t nlen = strlen(ent->d_name);
        if (nlen < 4 || strcmp(ent->d_name + nlen - 3, ".md") != 0) continue;
        char path[4600];
        snprintf(path, sizeof(path), "%s/%s", cdir, ent->d_name);
        struct stat st;
        FILE *f = fopen(path, "r");
        if (!f || fstat(fileno(f), &st) != 0) { if (f) fclose(f); continue; }
        char *line = NULL; size_t lcap = 0;
        char msgs[48] = "claude", first[512] = "";
        for (int i = 0; i < 3 && getline(&line, &lcap, f) != -1; i++) {
            line[strcspn(line, "\n")] = '\0';
            const char *m = strstr(line, "messages: ");
            if (m) snprintf(msgs, sizeof(msgs), "%s msgs", m + 10);
            if (strncmp(line, "first: ", 7) == 0) snprintf(first, sizeof(first), "%s", line + 7);
        }
        free(line);
        fclose(f);
        char id[256];
        snprintf(id, sizeof(id), "%.*s", (int)(nlen - 3), ent->d_name);
        list_push(items, n, cap, st.st_mtime, id, msgs, (long)st.st_size, "  (Claude Code)",
                  first[0] ? first : "(no user message)");
    }
    closedir(d);
}

char *session_list_for_model(const char *dir, const char *current_path,
                             long start, long count) {
    SessionEntry *list = NULL;
    int n = session_scan(dir, &list);
    if (start < 1) start = 1;
    if (count <= 0 || count > SESSION_LIST_PAGE) count = SESSION_LIST_PAGE;

    ListItem *items = NULL;
    int ni = 0, icap = 0;
    for (int i = 0; i < n; i++) {
        struct stat st;
        if (stat(list[i].path, &st) != 0 || st.st_size == 0) continue;

        int msgs = 0;
        char *first_user = NULL;
        FILE *f = fopen(list[i].path, "r");
        if (f) {
            char *line = NULL;
            size_t line_cap = 0;
            while (getline(&line, &line_cap, f) != -1) {
                char *role = NULL, *content = NULL;
                if (parse_session_line(line, &role, &content) != 0) continue;
                msgs++;
                if (!first_user && strcmp(role, "user") == 0) first_user = strdup(skip_date_stamp(content));
                free(role); free(content);
            }
            free(line);
            fclose(f);
        }
        if (msgs == 0) { free(first_user); continue; }
        char what[32];
        snprintf(what, sizeof(what), "%d msgs", msgs);
        bool is_current = current_path && strcmp(current_path, list[i].path) == 0;
        list_push(&items, &ni, &icap, list[i].mtime, list[i].id, what, (long)st.st_size,
                  is_current ? "  (this session)" : "", first_user ? first_user : "(no user message)");
        free(first_user);
    }
    session_entries_free(list, n);
    list_claude(dir, &items, &ni, &icap);

    if (ni == 0) {
        free(items);
        return strdup("No past sessions in this project.");
    }
    qsort(items, ni, sizeof(ListItem), list_item_desc);

    StringBuf sb;
    sb_init(&sb);
    long shown = 0;
    for (long i = start - 1; i < ni && shown < count; i++, shown++)
        sb_append_str(&sb, items[i].line);
    for (int i = 0; i < ni; i++) free(items[i].line);
    free(items);

    char tail[256];
    long last = start + shown - 1;
    if (last < ni)
        snprintf(tail, sizeof(tail), "\nSessions %ld-%ld of %d, newest first. Read one with "
                 "sessions id=<id>; older ones: sessions start=%ld\n", start, last, ni, last + 1);
    else
        snprintf(tail, sizeof(tail), "\nSessions %ld-%ld of %d, newest first. Read one with "
                 "sessions id=<id>.\n", shown ? start : 0, last, ni);
    sb_append_str(&sb, tail);
    return sb_to_str(&sb);
}

/* Tool calls and results are stored as JSON objects inside the content string;
 * unwrap them so the transcript reads as text, not as escaped JSON. */
static void render_record(StringBuf *sb, const char *role, const char *content) {
    if (strcmp(role, "tool_call") == 0) {
        char *name = jx_get_string(content, "name");
        const char *args = strstr(content, "\"arguments\":");
        sb_append_str(sb, "## tool_call: ");
        sb_append_str(sb, name ? name : "?");
        sb_append_char(sb, '\n');
        if (args) {
            args += 12;
            size_t alen = strlen(args);
            if (alen > 0 && args[alen - 1] == '}') alen--;   /* the wrapper's brace */
            sb_append(sb, args, alen);
        } else {
            sb_append_str(sb, content);
        }
        free(name);
    } else if (strcmp(role, "tool_result") == 0) {
        char *name = jx_get_string(content, "name");
        char *body = jx_get_string(content, "content");
        sb_append_str(sb, "## tool_result: ");
        sb_append_str(sb, name ? name : "?");
        sb_append_char(sb, '\n');
        sb_append_str(sb, body ? body : content);
        free(name); free(body);
    } else {
        sb_append_str(sb, "## ");
        sb_append_str(sb, role);
        sb_append_char(sb, '\n');
        sb_append_str(sb, content);
    }
    sb_append_str(sb, "\n\n");
}

char *session_render_transcript(const char *dir, const char *id, char **err) {
    *err = NULL;
    /* A Claude Code conversation is already a transcript, rendered at import. */
    if (id && strncmp(id, "claude-", 7) == 0) {
        bool hex = id[7] != '\0';
        for (const char *q = id + 7; hex && *q; q++)
            if (!((*q >= '0' && *q <= '9') || (*q >= 'a' && *q <= 'f') || *q == '-')) hex = false;
        size_t plen = strlen(dir) + strlen(id) + 16;
        char *path = malloc(plen);
        snprintf(path, plen, "%s/claude/%s.md", dir, id);
        if (hex && access(path, R_OK) == 0) return path;
        free(path);
        *err = malloc(256);
        snprintf(*err, 256, "Error: no Claude Code session '%.80s' in this project. "
                 "Call sessions with no id to list them.", id);
        return NULL;
    }
    bool ok = id && *id;
    for (const char *q = id; ok && *q; q++)
        if (!((*q >= '0' && *q <= '9') || *q == '-')) ok = false;
    if (!ok) {
        *err = strdup("Error: sessions id must be an id from the list, e.g. 20260911-143354. "
                      "Call sessions with no id to list them.");
        return NULL;
    }

    size_t plen = strlen(dir) + strlen(id) + 32;
    char *log = malloc(plen);
    snprintf(log, plen, "%s/%s.jsonl", dir, id);
    FILE *f = fopen(log, "r");
    if (!f) {
        *err = malloc(256);
        snprintf(*err, 256, "Error: no session '%s' in this project. "
                 "Call sessions with no id to list them.", id);
        free(log);
        return NULL;
    }

    StringBuf sb;
    sb_init(&sb);
    char *line = NULL;
    size_t line_cap = 0;
    while (getline(&line, &line_cap, f) != -1) {
        char *role = NULL, *content = NULL;
        if (parse_session_line(line, &role, &content) != 0) continue;
        if (strcmp(role, "system") != 0) render_record(&sb, role, content);
        free(role); free(content);
    }
    free(line);
    fclose(f);
    free(log);

    char *tdir = malloc(plen + 16);
    snprintf(tdir, plen + 16, "%s/transcripts", dir);
    char *out = malloc(plen + 32);
    snprintf(out, plen + 32, "%s/%s.md", tdir, id);
    FILE *o = (mkdir_p(tdir) == 0) ? fopen(out, "w") : NULL;
    free(tdir);
    if (!o) {
        *err = strdup("Error: cannot write the session transcript.");
        sb_free(&sb); free(out);
        return NULL;
    }
    fwrite(sb.data ? sb.data : "", 1, sb.len, o);
    fclose(o);
    sb_free(&sb);
    return out;
}
