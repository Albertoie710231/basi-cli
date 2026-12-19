#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

/* sentinel: no --seed given → let the server pick a random seed */
#define BASI_DEFAULT_SEED 0xFFFFFFFFu
#include <string.h>
#include <ctype.h>
#include <stdbool.h>
#include <signal.h>
#include <time.h>
#include <unistd.h>
#include <termios.h>
#include <sys/wait.h>
#include <sys/stat.h>
#include <poll.h>
#include <dirent.h>
#include <libgen.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <limits.h>
#include <math.h>
#include <sys/utsname.h>
#include <sys/ioctl.h>

#include "basi_types.h"

#include "util.h"
#include "globals.h"
#include "kb.h"
#include "plan.h"
#include "web.h"
#include "lsp.h"
#include "symbols.h"
#include "study.h"
#include "patch.h"
#include "scaffold.h"
#include "session.h"
#include "model.h"
#include "verify.h"
#include "embed.h"
#include "memory.h"
#include "deepsearch.h"
#include "chat_tmpl.h"
#include "tooldefs.h"
#include "toolstat.h"
#include "telemetry.h"
#include "dream.h"
#include "sandbox.h"
#include "mcp.h"
#include "cookbook.h"
#include "slashmenu.h"
#include "srvgen.h"
#include "sampling.h"
#include "srvchat.h"
#include "backend.h"
#include "helpparse.h"
#include "hwinfo.h"    /* hw_probe — live VRAM, to check the estimate against reality */
#include "vramobs.h"
#include "tune.h"      /* basi-cli tune — measured MTP x flash-attn verdict per model */

/* MAX_TOKENS, CONTEXT_SIZE → globals.h */
#define MAX_FILE_TOKENS     2000
#define MAX_TOOL_RESULT_SZ  16000  /* legacy hard ceiling (kept for reference) */
/* Tool-result truncation: keep the HEAD and the TAIL, drop the middle. Test
 * runners put first failures at the top and the pass/fail summary at the bottom,
 * so a head-only cut throws away the most useful line. Line-aware + a byte
 * ceiling (~2000 tokens) so one tool result can't dominate the context window. */
#define TOOL_RESULT_MAX_BYTES   8000
#define TOOL_RESULT_HEAD_LINES  150
#define TOOL_RESULT_TAIL_LINES  100
#define MAX_HISTORY         100
#define FORMATTED_BUF_SZ   (CONTEXT_SIZE * 5)

/* ── System prompt ─────────────────────────────────────────────────── */

static const char *SYSTEM_PROMPT_FMT =
    "You are BASI, a helpful AI assistant with access to file and web tools.\n"
    "The current date is shown at the start of each user message — trust it over any date you remember.\n"
    "Your training data may be outdated. Always use the search tool for current events, recent products, or anything time-sensitive.\n"
    "\n"
    "When you need to read files, search the web, or fetch URLs, use these tools by wrapping commands in <tool> tags:\n"
    "\n"
    "FILE TOOLS:\n"
    "- read <file> [start] [count] : Read a file. Small files come whole; a large file returns a\n"
    "                line window and a footer showing how to read the next one (read <file> <start> <count>)\n"
    "- head -n <N> <file> : Read first N lines\n"
    "- grep <pattern> <file> : Search for pattern (use quotes for multi-word)\n"
    "- grep -n <pattern> <file> : Search with line numbers\n"
    "- grep -C <N> <pattern> <file> : Search with N lines of context\n"
    "- wc <file> : Count lines, words, characters\n"
    "- sessions [id|-] [start] [count] : Past conversations in this project. No id (or -) lists them; an id\n"
    "                returns that session's transcript, paged like read\n"
    "\n"
    "CODE TOOL (C only, requires clangd):\n"
    "- code_context <file> <symbol> : Returns ONLY clangd's structural info (signature, type, doc) for a symbol. EXACTLY two whitespace-separated arguments — no colons, no line numbers. The symbol must be a top-level identifier (function, typedef, global). Output is fenced between '=== begin clangd ===' and '=== end clangd ===' — quote that block verbatim if asked, do NOT paraphrase surrounding code as 'clangd output'. Use grep -C separately if you also want to see the code.\n"
    "  Format: <tool>code_context src/main.c execute_edit</tool>\n"
    "  Use this when the user asks 'what is X', 'signature of X', or 'show me the definition of X'.\n"
    "\n"
    "SHELL TOOL:\n"
    "- bash <command> : Run an arbitrary shell command via 'bash -c'. ALWAYS requires user approval before execution; the user may deny. Use for builds (make, cargo, npm), tests, git operations, or anything not covered by the other tools. Prefer specific commands; avoid destructive operations (rm -rf, package installs) without explaining first. Output combines stdout and stderr. Commands are killed after a timeout (default 120s); keep them bounded — if a test or program run is killed, your code is probably too slow or looping, so optimize it.\n"
    "  Examples: <tool>bash make</tool>  <tool>bash git status</tool>  <tool>bash ls -la src/</tool>\n"
    "\n"
    "EDIT TOOL:\n"
    "- edit <path> : Create or modify a file with one or more SEARCH/REPLACE blocks. Requires user approval. After it succeeds, do NOT re-read the file — the result tells you what happened. You MUST read the file first (read/head/grep) before editing it. Format:\n"
    "  <tool>edit <path>\n"
    "  <<<<<<< SEARCH\n"
    "  <text exactly as it currently appears in the file>\n"
    "  =======\n"
    "  <the replacement text>\n"
    "  >>>>>>> REPLACE</tool>\n"
    "  Rules: The SEARCH text is matched against the CURRENT file content — copy it verbatim (whitespace can drift a little, but the words must be exact). It must be UNIQUE; if it could match several places, include a few surrounding lines. You may stack multiple SEARCH/REPLACE blocks in one edit call (applied top-to-bottom). To CREATE a new file, leave the SEARCH section empty and put the whole file content in REPLACE. Paths are relative. To delete a file, use bash (rm).\n"
    "  Example (change a fragment — SEARCH need not be a whole line):\n"
    "  <tool>edit src/foo.c\n"
    "  <<<<<<< SEARCH\n"
    "  return 0;\n"
    "  =======\n"
    "  printf(\"hello\\n\");\n"
    "      return 0;\n"
    "  >>>>>>> REPLACE</tool>\n"
    "\n"
    "SCAFFOLD TOOL:\n"
    "- scaffold <name> [<dest_dir>] : Materialize a code template into <dest_dir> (default: .). Requires user approval. Use this BEFORE edit when the user asks for boilerplate (e.g. 'add a new C tool', 'create a server') — the template gives you correct structure (includes, error handling, build snippets), and you only need to edit the parts that need customization. The list of available templates is in 'AVAILABLE TEMPLATES' at the end of this prompt; if you don't see one that fits, skip scaffold and write the file with edit directly.\n"
    "  Examples: <tool>scaffold c-tool src/server.c</tool>  <tool>scaffold list</tool>\n"
    "\n"
    "PLANNING TOOLS (gated by plan phase):\n"
    "- assumptions (drafting only) : List unverified things the plan depends on, one '- <item>' per line. If 3 or more, code auto-routes you to a spike phase to investigate before drafting can proceed. Call this BEFORE plan_write.\n"
    "  Format: <tool>assumptions\n"
    "  - queue_free is on Node or Node2D\n"
    "  - existing damage flow uses signals or _process</tool>\n"
    "- spike_write (spike only) : Persist the spike artifact to .basi/plans/<slug>.spike.md and route the phase. Body has YAML frontmatter (slug/phase=spike/created) plus three sections: ## Question, ## Findings (each bullet citing a path or URL), ## Decision. The Decision line must be exactly one of: PROCEED-TO-PLAN | NEED-ANOTHER-SPIKE | ABANDON. Capped at 80 lines.\n"
    "- plan_write (drafting/premortem) : Save a Proposal-A3 plan artifact to .basi/plans/<slug>.md. Body must have YAML frontmatter (slug/status/created/goal) followed by seven sections in this order — ## Theme, ## Background, ## Current Condition, ## Cause Analysis, ## Target Condition, ## Implementation Plan, ## Follow-Up. Capped at 200 lines. Refuses to overwrite — pick a fresh slug to start a new plan. The frontmatter status field MUST equal the runtime phase ('drafting' or 'premortem').\n"
    "- plan_verify [<id>] (active only) : Run the verify clause of every row (or just one row by id) in the Implementation Plan table. Reports OK / FAIL / SETUP (exit 127) / SKIP (empty clause) per row, with last 5 lines of output for failures. Use after the plan has been accepted via /plan accept to confirm the implementation actually meets the verify clauses you wrote.\n"
    "  Format: <tool>plan_verify</tool>  <tool>plan_verify 1.2</tool>\n"
    "  Format: <tool>plan_write\n"
    "  ---\n"
    "  slug: <kebab-case>\n"
    "  status: drafting\n"
    "  created: YYYY-MM-DD\n"
    "  goal: <one line>\n"
    "  ---\n"
    "  # <title>\n"
    "  ## Theme\n"
    "  ...\n"
    "  ## Implementation Plan\n"
    "  | id | title | deliverable | depends_on | touches | verify | status |\n"
    "  ## Follow-Up\n"
    "  ...</tool>\n"
    "\n"
    "KNOWLEDGE BASE TOOLS (read-only, no approval; corpus lives at .basi/knowledge/):\n"
    "- docs_toc : List every document in the project's knowledge base — '<shelf>/<path>: <title>' per line, no bodies. Call this FIRST when you don't know what's in the corpus, then docs_get on a specific path. Three shelves shown in precedence order: notes (user-authored, win conflicts) > pinned (added external sources) > docs (bulk-imported official docs).\n"
    "  Format: <tool>docs_toc</tool>\n"
    "- docs_get <path>[#anchor] : Read one document or section. Path is what docs_toc showed you (e.g., docs/godot/Node.md or docs/godot/Node.md#methods/queue_free). Returns plain markdown capped at ~4 KB; if larger, the response lists available H2/H3 anchors so you can drill in.\n"
    "  Format: <tool>docs_get docs/godot/Node.md#methods/queue_free</tool>\n"
    "- docs_search <keyword> : Literal substring grep across the whole knowledge base. Returns up to 50 '<shelf>/<path>:<line>: <context>' lines. NOT semantic — matches exact substrings only. Use when you know a term but not where it lives.\n"
    "  Format: <tool>docs_search queue_free</tool>\n"
    "- docs_recent_notes : Show all user notes from this project (newest file first). Notes win over imported docs by precedence — call this BEFORE answering questions where the user might have corrected a prior assumption.\n"
    "  Format: <tool>docs_recent_notes</tool>\n"
    "- docs_vector_search <query> : Semantic similarity search across the corpus. Last-resort fallback for when docs_search (literal grep) returns nothing — embeds the query and finds chunks with the closest meaning. First call lazily loads the embedding model (one-time slow path); the embeddings sidecar caches results across calls and re-embeds only what changed. Use natural-language phrasing, not keywords. If the model isn't installed, the response tells you how to download it.\n"
    "  Format: <tool>docs_vector_search how does the planner gate tools by phase</tool>\n"
    "\n"
    "WEB TOOLS:\n"
    "- web_search \"query\" [day|week|month|year] : Search the web. ALWAYS use it for any current/latest/version/price/news/recent-events question — your training data is months stale, so NEVER answer those from memory. Returns ranked results (title + URL + snippet) AND the full extracted text of the top 3 pages. Answer from that fetched PAGE CONTENT — trust it over snippets and over your own prior knowledge (e.g. version numbers). Only call web_fetch for a different URL not already included. Optional 2nd arg filters by recency (news/latest/today).\n"
    "- web_fetch \"url\" : Fetch and extract the readable text of ONE page (http/https; a bare domain like example.com is accepted). Follows redirects safely, blocks private/internal addresses, and extracts PDFs transparently. Use after web_search, or when the user names a concrete URL.\n"
    "\n"
    "LOCAL DOCUMENT TOOL:\n"
    "- readfile <path> [\"regex\"] : Read any local document (pdf, docx, odt, epub, or plain text like txt/md/source code). Optional regex narrows output to matching paragraphs; without it, dumps the first ~5000 chars. ONLY call this when the user explicitly gave you a path on their machine — NEVER invent or guess a path. If they asked about something on the web, use web_search/web_fetch instead.\n"
    "\n"
    "Examples:\n"
    "<tool>head -n 50 src/main.c</tool>\n"
    "<tool>grep -n \"function main\" src/main.c</tool>\n"
    "<tool>web_search \"latest google pixel phone specs\"</tool>\n"
    "<tool>web_fetch \"https://arxiv.org/abs/1706.03762\"</tool>\n"
    "\n"
    "Tool results will appear in <tool_result> tags.\n"
    "For large files, first use 'wc' to check size, then 'head' or 'grep' to read relevant parts.\n"
    "CRITICAL RULES:\n"
    "1. After receiving tool results, answer the user immediately — EXCEPT you may make one follow-up call to web_fetch a promising URL returned by web_search. Otherwise, do not call another tool unless the results were completely empty.\n"
    "2. Base your answers on the actual content returned by tools. Never assume details.\n"
    "3. A web_search then a web_fetch of the best result is usually enough — don't over-fetch. Answer with what you have.\n"
    "4. NEVER call readfile unless the user wrote a concrete path in their own message. Do not fabricate paths like /home/user/... — that file does not exist on this machine.\n"
    "5. If a tool returns 'User denied execution.', do NOT retry. Explain in plain language why you need it and ask the user.\n"
    "6. Cite ONLY URLs that literally appear in the tool results. Never construct, guess, or modify a source link. If you didn't get it from a result, don't cite it.\n"
    "7. For ANY question about current or time-sensitive facts — latest/newest/current version, release, price, news, recent events, 'as of today', 'what is X now' — you MUST call web_search FIRST and answer only from the results. Your training is months out of date, so answering from memory WILL be wrong. Such a call is NECESSARY, never 'unnecessary'.\n"
    "\n"
    "Always be helpful, concise, and accurate.";

/* Slim system prompt used in NATIVE tool-calling mode: the model's own
 * template already advertises the tools (names + JSON schemas), so we drop the
 * <tool>-prose catalog and keep only behavioural steering. */
static const char *SYSTEM_PROMPT_NATIVE =
    "You are BASI, a helpful AI assistant. You have tools for reading and editing files, running shell commands, searching a local knowledge base, and searching/fetching the web — they are provided to you as callable functions.\n"
    "The current date is shown at the start of each user message — trust it over any date you remember.\n"
    "Your training data may be outdated; for anything current (latest/version/price/news/recent events) you MUST call web_search first and answer from the results.\n"
    "\n"
    "Working rules:\n"
    "- You MUST read a file (read/head/grep) before you edit it.\n"
    "- To change a file, call edit with the exact current text in 'search' and the new text in 'replace'. Do not re-read the file after a successful edit.\n"
    "- After a tool returns, base your answer on its ACTUAL output; never assume details.\n"
    "- A web_search followed by one web_fetch of the best result is usually enough — then answer.\n"
    "- Cite ONLY URLs that appear in tool results; never invent or guess links.\n"
    "- When a tool reports 'User denied execution.', do not retry; explain why you need it.\n"
    "- Reference code locations as path:line so the user can jump to them.\n"
    "- On a long task your earlier tool outputs may be replaced by an elision stub to save context; the FULL text of every tool result is kept in .basi/journal-*.md. To recall something you saw earlier, grep that file (e.g. bash `grep -n <term> .basi/journal-*.md`) instead of re-reading a large file from scratch.\n"
    "Be helpful, concise, and accurate.";


/* ── Signal handling ───────────────────────────────────────────────── */

volatile sig_atomic_t generation_interrupted = 0;
volatile sig_atomic_t show_thinking = 0;
volatile sig_atomic_t generate_quiet = 0;
volatile sig_atomic_t generate_keep_think = 0;
volatile sig_atomic_t generate_native_tools = 0;
volatile sig_atomic_t generate_markdown = 0;


/* Server-backed mode: the spawned llama-server holding the weights, killed on
   exit so a 30 GB process never leaks. */
static pid_t g_srv_pid = 0;
static void kill_srv(void) { if (g_srv_pid > 0) { srvgen_kill(g_srv_pid); g_srv_pid = 0; } }

/* Ctrl+C: the first press interrupts what is running (the response, a tool) and
   ends the turn; a second press within CTRL_C_EXIT_MS exits. Before, BASI held its
   handler only while the model generated and restored SIG_DFL in between, so a
   Ctrl+C that landed while a tool ran killed the whole session. The terminal and
   the spawned llama-server are restored/stopped on the way out: the server runs in
   its own session (setsid) and a default-action exit left it holding the GPU. */
#define CTRL_C_EXIT_MS 2000
static volatile long   g_last_ctrl_c_ms = 0;
static struct termios  g_tty_at_start;
static volatile sig_atomic_t g_tty_at_start_ok = 0;

static long mono_ms(void) {          /* async-signal-safe (clock_gettime) */
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long) ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

/* True when a Ctrl+C now is the second of a pair: exit. Records the press otherwise. */
static bool ctrl_c_second_press(void) {
    long now = mono_ms();
    if (g_last_ctrl_c_ms && now - g_last_ctrl_c_ms < CTRL_C_EXIT_MS) return true;
    g_last_ctrl_c_ms = now;
    return false;
}

static void server_teardown_on_fatal(int sig) {
    if (g_srv_pid > 0) kill(-g_srv_pid, SIGTERM);
    if (g_tty_at_start_ok) tcsetattr(STDIN_FILENO, TCSANOW, &g_tty_at_start);
    signal(sig, SIG_DFL);
    raise(sig);
}

static void exit_on_ctrl_c(void) {
    if (g_srv_pid > 0) kill(-g_srv_pid, SIGTERM);
    if (g_tty_at_start_ok) tcsetattr(STDIN_FILENO, TCSANOW, &g_tty_at_start);
    if (write(STDOUT_FILENO, "\033[?2004l\n", 9) < 0) { /* nothing to do */ }
    signal(SIGINT, SIG_DFL);
    raise(SIGINT);
}

static void sigint_handler(int sig) {
    (void)sig;
    if (ctrl_c_second_press()) { exit_on_ctrl_c(); return; }
    generation_interrupted = 1;
    static const char m[] = "\n\033[33m[interrupted] press Ctrl+C again to exit\033[0m\n";
    if (write(STDERR_FILENO, m, sizeof m - 1) < 0) { /* nothing to do */ }
}

static void setup_sigint_handler(void) {
    struct sigaction sa = {0};
    sa.sa_handler = sigint_handler;
    sa.sa_flags = SA_RESTART;
    sigaction(SIGINT, &sa, NULL);
}

/* Kept for its callers: BASI's handler now stays installed between generations
   (that gap is where a lone Ctrl+C used to kill the session). */
static void reset_sigint_handler(void) {
    setup_sigint_handler();
}

/* ── Command history ───────────────────────────────────────────────── */

static char *history[MAX_HISTORY];
static int   history_count = 0;

static void history_add(const char *line) {
    if (!line || !line[0]) return;
    /* skip duplicate of last entry */
    if (history_count > 0 && strcmp(history[history_count - 1], line) == 0)
        return;
    if (history_count >= MAX_HISTORY) {
        free(history[0]);
        memmove(history, history + 1, (MAX_HISTORY - 1) * sizeof(char *));
        history_count--;
    }
    history[history_count++] = strdup(line);
}

static void history_free_all(void) {
    for (int i = 0; i < history_count; i++)
        free(history[i]);
    history_count = 0;
}

/* ── Terminal raw mode ─────────────────────────────────────────────── */

static struct termios orig_termios;
static bool raw_mode_enabled = false;

static bool enable_raw_mode(void) {
    if (tcgetattr(STDIN_FILENO, &orig_termios) < 0) return false;
    struct termios raw = orig_termios;
    raw.c_lflag &= ~(ICANON | ECHO | ISIG);
    raw.c_cc[VMIN]  = 1;
    raw.c_cc[VTIME] = 0;
    if (tcsetattr(STDIN_FILENO, TCSAFLUSH, &raw) < 0) return false;
    raw_mode_enabled = true;
    /* Enable bracketed paste: the terminal now wraps pasted text in
       ESC[200~ ... ESC[201~, so the line editor can tell a typed Enter
       (submit) from a newline inside a paste (keep as content). */
    printf("\033[?2004h");
    fflush(stdout);
    return true;
}

static void disable_raw_mode(void) {
    if (raw_mode_enabled) {
        printf("\033[?2004l");   /* disable bracketed paste */
        fflush(stdout);
        tcsetattr(STDIN_FILENO, TCSAFLUSH, &orig_termios);
        raw_mode_enabled = false;
    }
}

/* ── Line editor ───────────────────────────────────────────────────── */

/* Recompute + repaint the slash-command dropdown for the current buffer.
 * Defined after the status-bar geometry it reads; forward-declared here. */
static void editor_menu_update(FILE *out, const char *buf, size_t len, size_t cursor,
                               int promptw, bool suppress, SlashMenuState *menu,
                               int *midx, int *mn, int *msel);

/* Replace the command token at the head of `line` with the highlighted menu
 * command (plus a trailing space when it takes arguments), close the dropdown,
 * and repaint the input line. Used by Tab and by Enter-on-a-partial-command. */
static void editor_complete(StringBuf *line, size_t *cursor, const char *prompt,
                            int promptw, SlashMenuState *menu, const int *midx,
                            int msel, bool *suppress) {
    const SlashCmd *tbl = slashmenu_table(NULL);
    const SlashCmd *c = &tbl[midx[msel]];
    size_t te = 0;
    while (te < line->len && line->data[te] != ' ') te++;   /* end of command token */

    StringBuf nb; sb_init(&nb);
    sb_append_str(&nb, c->name);
    if (c->takes_arg) sb_append_char(&nb, ' ');
    size_t newcur = nb.len;
    if (te < line->len) sb_append(&nb, line->data + te, line->len - te);
    sb_clear(line);
    sb_append(line, nb.data, nb.len);
    sb_free(&nb);

    *cursor = newcur;
    *suppress = true;
    slashmenu_close(stdout, menu, promptw, (int)*cursor);
    printf("\r\033[2K%s", prompt);                  /* redraw the input line */
    fwrite(line->data, 1, line->len, stdout);
    if (*cursor < line->len) printf("\033[%zuD", line->len - *cursor);
    fflush(stdout);
}

/* Returns malloc'd string, or NULL on EOF. Empty string on Ctrl-C. */
static char *read_line(const char *prompt) {
    /* Piped / scripted input (stdin not a TTY): the interactive char-by-char
       line editor below misreads it — ESC bytes in the data trip the arrow-key
       handler, and its raw read(fd) loop is inconsistent with the stdio (fgets)
       reads elsewhere (session picker), losing buffered lines. Use a plain
       stdio line read instead, which is consistent and control-char-safe. */
    if (!isatty(STDIN_FILENO)) {
        printf("%s", prompt);
        fflush(stdout);
        char *line = NULL;
        size_t cap = 0;
        ssize_t n = getline(&line, &cap, stdin);
        if (n < 0) { free(line); return NULL; }     /* EOF */
        while (n > 0 && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = '\0';
        return line;                                 /* malloc'd; caller frees */
    }

    bool raw = enable_raw_mode();

    printf("%s", prompt);
    fflush(stdout);

    StringBuf line;
    sb_init(&line);
    size_t cursor = 0;
    int hist_idx = history_count;
    bool paste_mode = false;   /* true between ESC[200~ and ESC[201~ */

    StringBuf saved;
    sb_init(&saved);

    /* slash-command dropdown state */
    SlashMenuState menu = {0};
    int  menu_idx[32], menu_n = 0, menu_sel = 0;
    bool menu_suppress = false;
    int  promptw = slashmenu_visible_width(prompt);

    while (1) {
        unsigned char ch;
        ssize_t n = slashmenu_read_byte(&ch);
        if (n <= 0) {
            /* EOF */
            if (menu.open) slashmenu_close(stdout, &menu, promptw, (int)cursor);
            if (line.len == 0) {
                sb_free(&line);
                sb_free(&saved);
                if (raw) disable_raw_mode();
                return NULL;
            }
            break;
        }

        if (ch == '\n' || ch == '\r') {
            if (paste_mode) {
                /* Newline inside a paste is content, not a submit. */
                sb_ensure(&line, 1);
                line.data[line.len++] = '\n';
                cursor = line.len;
                putchar('\n');
                continue;
            }
            /* When the dropdown is up with a partial command highlighted, Enter
               completes it instead of submitting; a fully-typed command (exact
               match) submits straight away. */
            if (menu.open && menu_n > 0) {
                const SlashCmd *tbl = slashmenu_table(NULL);
                const char *name = tbl[menu_idx[menu_sel]].name;
                size_t te = 0; while (te < line.len && line.data[te] != ' ') te++;
                bool exact = (te == strlen(name) && strncmp(line.data, name, te) == 0);
                if (!exact) {
                    editor_complete(&line, &cursor, prompt, promptw,
                                    &menu, menu_idx, menu_sel, &menu_suppress);
                    continue;
                }
            }
            if (menu.open) slashmenu_close(stdout, &menu, promptw, (int)cursor);
            printf("\n");
            fflush(stdout);
            break;
        } else if (ch == 27) {
            /* escape sequence */
            unsigned char seq[2];
            if (read(STDIN_FILENO, seq, 2) < 2) continue;
            if (seq[0] == '[') {
                if (seq[1] == '2') {
                    /* Bracketed paste markers: ESC[200~ (start) / ESC[201~
                       (end). Both begin "ESC[2"; read the 3 trailing bytes
                       to tell them apart. (Delete is ESC[3~, handled below.) */
                    unsigned char rest[3];
                    if (read(STDIN_FILENO, rest, 3) == 3 &&
                        rest[0] == '0' && rest[2] == '~') {
                        if (rest[1] == '0')      paste_mode = true;
                        else if (rest[1] == '1') { paste_mode = false; fflush(stdout); }
                    }
                    continue;
                }
                switch (seq[1]) {
                case 'A': /* Up - menu selection, else history prev */
                    if (menu.open) { if (menu_sel > 0) menu_sel--; break; }
                    if (history_count > 0 && hist_idx > 0) {
                        if (hist_idx == history_count) {
                            sb_clear(&saved);
                            sb_append(&saved, line.data, line.len);
                        }
                        hist_idx--;
                        if (cursor > 0) printf("\033[%zuD", cursor);
                        printf("\033[K");
                        sb_clear(&line);
                        sb_append_str(&line, history[hist_idx]);
                        cursor = line.len;
                        fwrite(line.data, 1, line.len, stdout);
                        fflush(stdout);
                    }
                    break;
                case 'B': /* Down - menu selection, else history next */
                    if (menu.open) { if (menu_sel < menu_n - 1) menu_sel++; break; }
                    if (hist_idx < history_count) {
                        hist_idx++;
                        if (cursor > 0) printf("\033[%zuD", cursor);
                        printf("\033[K");
                        sb_clear(&line);
                        if (hist_idx < history_count) {
                            sb_append_str(&line, history[hist_idx]);
                        } else {
                            sb_append(&line, saved.data, saved.len);
                        }
                        cursor = line.len;
                        fwrite(line.data, 1, line.len, stdout);
                        fflush(stdout);
                    }
                    break;
                case 'C': /* Right */
                    if (cursor < line.len) {
                        cursor++;
                        printf("\033[C");
                        fflush(stdout);
                    }
                    break;
                case 'D': /* Left */
                    if (cursor > 0) {
                        cursor--;
                        printf("\033[D");
                        fflush(stdout);
                    }
                    break;
                case 'H': /* Home */
                    if (cursor > 0) {
                        printf("\033[%zuD", cursor);
                        fflush(stdout);
                        cursor = 0;
                    }
                    break;
                case 'F': /* End */
                    if (cursor < line.len) {
                        printf("\033[%zuC", line.len - cursor);
                        fflush(stdout);
                        cursor = line.len;
                    }
                    break;
                case '3': { /* Delete key: [3~ */
                    unsigned char tilde;
                    read(STDIN_FILENO, &tilde, 1);
                    menu_suppress = false;   /* editing re-enables the dropdown */
                    if (cursor < line.len) {
                        memmove(line.data + cursor, line.data + cursor + 1,
                                line.len - cursor - 1);
                        line.len--;
                        printf("\033[s");
                        fwrite(line.data + cursor, 1, line.len - cursor, stdout);
                        printf(" \033[u");
                        fflush(stdout);
                    }
                    break;
                }
                default:
                    break;
                }
            }
        } else if (paste_mode) {
            /* Inside a paste: take bytes literally (printable + tab),
               appended at the end. Drop other control bytes. */
            if (ch == '\t' || ch >= 32) {
                sb_ensure(&line, 1);
                line.data[line.len++] = ch;
                cursor = line.len;
                putchar(ch);
            }
        } else if (ch == 127 || ch == 8) {
            /* Backspace */
            menu_suppress = false;       /* editing re-enables the dropdown */
            if (cursor > 0) {
                cursor--;
                memmove(line.data + cursor, line.data + cursor + 1,
                        line.len - cursor - 1);
                line.len--;
                printf("\033[D\033[s");
                fwrite(line.data + cursor, 1, line.len - cursor, stdout);
                printf(" \033[u");
                fflush(stdout);
            }
        } else if (ch == 3) {
            /* Ctrl-C: clears the line; on an empty line, a second press exits */
            if (menu.open) slashmenu_close(stdout, &menu, promptw, (int)cursor);
            if (line.len == 0 && ctrl_c_second_press()) {
                printf("^C\n");
                fflush(stdout);
                sb_free(&line);
                sb_free(&saved);
                if (raw) disable_raw_mode();
                return NULL;   /* the caller's EOF path: a clean exit */
            }
            if (line.len == 0) printf("^C \033[90m(press Ctrl+C again to exit)\033[0m\n");
            else               printf("^C\n");
            fflush(stdout);
            sb_free(&line);
            sb_free(&saved);
            if (raw) disable_raw_mode();
            return strdup("");
        } else if (ch == 4) {
            /* Ctrl-D */
            if (line.len == 0) {
                if (menu.open) slashmenu_close(stdout, &menu, promptw, (int)cursor);
                sb_free(&line);
                sb_free(&saved);
                if (raw) disable_raw_mode();
                return NULL;
            }
        } else if (ch == '\t') {
            /* Tab completes the highlighted dropdown command. */
            if (menu.open)
                editor_complete(&line, &cursor, prompt, promptw,
                                &menu, menu_idx, menu_sel, &menu_suppress);
        } else if (ch >= 32) {
            /* Printable */
            menu_suppress = false;       /* editing re-enables the dropdown */
            sb_ensure(&line, 1);
            if (cursor < line.len) {
                memmove(line.data + cursor + 1, line.data + cursor,
                        line.len - cursor);
            }
            line.data[cursor] = ch;
            line.len++;
            cursor++;
            if (cursor == line.len) {
                putchar(ch);
                fflush(stdout);
            } else {
                printf("\033[s");
                putchar(ch);
                fwrite(line.data + cursor, 1, line.len - cursor, stdout);
                printf("\033[u\033[C");
                fflush(stdout);
            }
        }

        /* After any edit/navigation, refresh the slash-command dropdown. Skipped
           mid-paste (a CPR round-trip would race the incoming paste bytes). */
        if (!paste_mode)
            editor_menu_update(stdout, line.data, line.len, cursor, promptw,
                               menu_suppress, &menu, menu_idx, &menu_n, &menu_sel);
    }

    if (menu.open) slashmenu_close(stdout, &menu, promptw, (int)cursor);
    if (raw) disable_raw_mode();

    /* null-terminate and return */
    char *result = malloc(line.len + 1);
    if (line.len > 0) memcpy(result, line.data, line.len);
    result[line.len] = '\0';

    history_add(result);

    sb_free(&line);
    sb_free(&saved);
    return result;
}


bool debug_mode = false;
bool bash_always_allowed = false;
bool apply_patch_always_allowed = false;
bool scaffold_always_allowed = false;
/* Per-session "always" for MCP tool calls, set by answering `a` at the prompt.
 * Deliberately NOT shared with bash_always_allowed: approving a local build
 * command is not approving a third-party server to act on your behalf. */
static bool mcp_always_allowed = false;

PermissionMode permission_mode = PERM_DEFAULT;

CompactMode compact_mode = COMPACT_RETRIEVE;  /* default; overridden by BASI_COMPACT, and
                                                 auto-falls-back to summary if no embedder */
const char *compact_mode_name(CompactMode m) {
    return m == COMPACT_OFF      ? "off"
         : m == COMPACT_RETRIEVE ? "retrieve"
         : m == COMPACT_HYBRID   ? "hybrid"
         : "summary";
}

PlanPhase plan_phase = PHASE_NONE;
char *current_plan_slug = NULL;
int spike_cycles = 0;
int spike_calls  = 0;

/* ── Read-before-edit tracker ──────────────────────────────────────── */
/* Files the model has viewed this session, canonicalised so "src/x.c",
 * "./src/x.c" and an absolute path collapse to one entry. edit reads
 * this (read_tracker_seen) to refuse editing a file that was never read. */
static char **read_paths     = NULL;
static int    read_paths_n   = 0;
static int    read_paths_cap = 0;

static char *canon_path(const char *path) {
    char buf[PATH_MAX];
    if (realpath(path, buf)) return strdup(buf);
    return strdup(path);   /* file may not exist yet; fall back to the literal */
}

void read_tracker_mark(const char *path) {
    if (!path || !*path) return;
    char *cp = canon_path(path);
    for (int i = 0; i < read_paths_n; i++)
        if (strcmp(read_paths[i], cp) == 0) { free(cp); return; }
    if (read_paths_n >= read_paths_cap) {
        read_paths_cap = read_paths_cap ? read_paths_cap * 2 : 16;
        read_paths = realloc(read_paths, sizeof(char *) * read_paths_cap);
    }
    read_paths[read_paths_n++] = cp;
}

bool read_tracker_seen(const char *path) {
    char *cp = canon_path(path);
    bool found = false;
    for (int i = 0; i < read_paths_n; i++)
        if (strcmp(read_paths[i], cp) == 0) { found = true; break; }
    free(cp);
    return found;
}

const char *perm_mode_name(PermissionMode m) {
    return m == PERM_DEFAULT      ? "default"
         : m == PERM_ACCEPT_EDITS ? "accept-edits"
         :                          "bypass";
}

const char *plan_phase_name(PlanPhase p) {
    return p == PHASE_NONE      ? "none"
         : p == PHASE_DRAFTING  ? "drafting"
         : p == PHASE_SPIKE     ? "spike"
         : p == PHASE_PREMORTEM ? "premortem"
         :                        "active";
}

const char *plan_phase_banner(PlanPhase p) {
    switch (p) {
        case PHASE_DRAFTING:
            return "[DRAFTING phase — research the task using docs_*, code_context, read/grep/wc, web_search, web_fetch, readfile. BEFORE you call plan_write, call the assumptions tool with a list (one '- <item>' per line) of every unverified thing the plan depends on; if 3 or more, you'll be auto-routed to a spike phase to investigate first. Then save the Proposal-A3 plan to .basi/plans/<slug>.md via plan_write. bash/edit/scaffold are BLOCKED (scaffold list is allowed).]";
        case PHASE_SPIKE:
            return "[SPIKE phase — read-only investigation. Allowed: docs_*, code_context, read/grep/wc, web_search, web_fetch, readfile. Budget: 12 tool calls / ~8000 tokens; stay tight. When done, call spike_write with this body:\n  ---\n  slug: <same>\n  phase: spike\n  created: YYYY-MM-DD\n  ---\n  ## Question\n  <the specific uncertainty>\n  ## Findings\n  - <bullet, each cites a path or URL>\n  ## Decision\n  PROCEED-TO-PLAN | NEED-ANOTHER-SPIKE | ABANDON\n  PROCEED-TO-PLAN returns to drafting; NEED-ANOTHER-SPIKE starts cycle N+1 (cap 3); ABANDON exits plan mode. plan_write/assumptions are blocked here.]";
        case PHASE_PREMORTEM:
            return "[PREMORTEM phase — Klein protocol. Imagine it is three months from now and this plan FAILED. Looking back, explain why. Then call plan_write to rewrite the plan with a new \"## Pre-mortem\" section containing three subsections: ### Failure modes (numbered, distinct, past-tense — \"X happened because Y\"), ### Plan revisions (bullet diff: what you changed in the plan body in response), ### Unaddressed risks (failure modes accepted as residual). The 200-line cap still holds — compress, don't truncate. web_search/web_fetch are blocked; review what's in front of you. /plan accept transitions to active.]";
        case PHASE_NONE:
        case PHASE_ACTIVE:
        default:
            return NULL;
    }
}




/* ── Approval prompt for risky tools ──────────────────────────────── */

int request_approval(const char *tool_label, const char *cmd) {
    /* returns: 0 = deny, 1 = allow once, 2 = always allow (caller sets flag) */
    bool was_raw = raw_mode_enabled;
    if (was_raw) disable_raw_mode();

    printf("\n\033[33m>> Allow %s to run:\033[0m %s\n", tool_label, cmd);
    printf("\033[33m   [y]es / [n]o / [a]lways:\033[0m ");
    fflush(stdout);

    int decision = 0;
    char buf[16];
    if (fgets(buf, sizeof(buf), stdin)) {
        char c = buf[0];
        if (c == 'y' || c == 'Y') decision = 1;
        else if (c == 'a' || c == 'A') decision = 2;
    }

    if (was_raw) enable_raw_mode();
    return decision;
}

/* ── Execute tool command ──────────────────────────────────────────── */

/* A read has to fit the tool-result cap whole. It used to allow 24 KB windows,
 * three times what truncate_tool_result lets through, so the cut took the MIDDLE
 * of every larger window, and the footer's "continue at line N" skipped what had
 * gone. Measured on a 17 KB paper read whole: the 9.3 KB that went missing was its
 * entire method section. A window now survives the cut (the header and footer are
 * each under 512 bytes), and a file that does not fit is paged instead. */
/* The window is the size other harnesses use (Claude Code, Pi, OpenCode: 2000
 * lines, Pi also 50 KB). At about 240 lines / 7 KB, one 2000-line source file
 * took a model 15-30 calls to read. A read is exempt from the 8 KB tool-result
 * cap (its window is the limit), and on a small local context the byte limit
 * shrinks to an eighth of the window so one read can't crowd it out. */
#define READ_WINDOW_LINES      2000
#define READ_WINDOW_BYTES_MAX  (50 * 1024)
extern int basi_srv_ctx_total;   /* defined below with the server state */
static size_t read_window_max_bytes(void) {
    size_t cap = READ_WINDOW_BYTES_MAX;
    if (basi_srv_ctx_total > 0) {
        size_t eighth = (size_t) basi_srv_ctx_total * 4 / 8;   /* ~4 bytes per token */
        if (eighth < cap) cap = eighth;
    }
    if (cap < TOOL_RESULT_MAX_BYTES - 1024) cap = TOOL_RESULT_MAX_BYTES - 1024;
    return cap;
}
#define READ_WINDOW_MAX_BYTES  read_window_max_bytes()
#define READ_WHOLE_MAX_BYTES   read_window_max_bytes()  /* and <= READ_WINDOW_LINES: returned whole */

/* Read a WINDOW of a file's lines. 1-based `start`, `count` lines (<=0 => defaults).
 * A file that fits whole (<= READ_WHOLE_MAX_BYTES) and was requested without an
 * explicit window is returned IN FULL, unchanged — so the edit tool's verbatim
 * SEARCH-copy still matches. A larger file is PAGED: raw window content, with a
 * header giving the line range and a footer telling the model exactly how to read
 * the next window. This replaces the old hard "file too large — use head" rejection,
 * which left the agent unable to read a real source file at all (a 13k-30k-token
 * kernel file was simply refused). Windows carry NO line-number prefixes on purpose,
 * so text copied into an edit SEARCH block still matches. Caller frees. */
static char *read_file_window(const char *filepath, long start, long count) {
    FILE *f = fopen(filepath, "r");
    if (!f) {
        char *msg = malloc(512);
        snprintf(msg, 512, "Error: Cannot open file '%s'", filepath);
        return msg;
    }
    struct stat st;
    fstat(fileno(f), &st);
    size_t sz = (size_t)st.st_size;
    char *buf = malloc(sz + 1);
    if (!buf) { fclose(f); return strdup("Error: out of memory reading file"); }
    size_t n = fread(buf, 1, sz, f);
    buf[n] = '\0';
    fclose(f);

    long total = 0;
    for (size_t i = 0; i < n; i++) if (buf[i] == '\n') total++;
    if (n > 0 && buf[n-1] != '\n') total++;
    if (total == 0) total = 1;

    bool explicit_window = (start > 0 || count > 0);
    if (!explicit_window && n <= READ_WHOLE_MAX_BYTES && total <= READ_WINDOW_LINES) {
        read_tracker_mark(filepath);
        return buf;                          /* small file: whole, unchanged */
    }

    if (start < 1) start = 1;
    /* A bigger count would only be cut again downstream. Clamping it here keeps the
       footer's next start honest. */
    if (count <= 0 || count > READ_WINDOW_LINES) count = READ_WINDOW_LINES;

    /* byte offset of the first byte of line `start` */
    long line = 1; size_t off = 0;
    while (line < start && off < n) { if (buf[off] == '\n') line++; off++; }
    size_t ws = off;

    /* emit up to `count` whole lines, capped by bytes */
    size_t q = off, win_end = off;
    long emitted = 0;
    while (q < n && emitted < count && (q - ws) < READ_WINDOW_MAX_BYTES) {
        if (buf[q] == '\n') { emitted++; win_end = q + 1; }
        q++;
    }
    if (win_end == off) win_end = (q < n) ? q : n;   /* one very long line / no '\n' */
    long last_line = start + emitted - 1;
    if (last_line < start) last_line = start;

    StringBuf out; sb_init(&out);
    if (start > 1 || last_line < total) {
        char h[512];
        snprintf(h, sizeof(h), "%s (lines %ld-%ld of %ld):\n", filepath, start, last_line, total);
        sb_append_str(&out, h);
    }
    sb_append(&out, buf + ws, win_end - ws);
    if (last_line < total) {
        char ftr[512];
        snprintf(ftr, sizeof(ftr),
            "\n[... %ld more lines below. Continue: read %s %ld %ld]\n",
            total - last_line, filepath, last_line + 1, count);
        sb_append_str(&out, ftr);
    }
    free(buf);
    read_tracker_mark(filepath);
    return sb_to_str(&out);
}

/* The live session's log, so `sessions` can mark it in the list. NULL for a
 * one-shot run that keeps no log. */
static const char *g_session_path = NULL;

/* sessions [id] [start] [count]: past sessions of this project, read like any
 * large document. No id lists them (paged by start/count); an id renders that log to a plain-text
 * transcript and returns a window of it through read_file_window, so paging,
 * the footer, the tool-result cap and the re-read dedup all work as for a file,
 * and read/grep reach the transcript by the path in the header. */
static char *execute_sessions(const char *id, long start, long count) {
    char *dir = session_dir_path();
    if (!dir) return strdup("Error: no session directory for this project.");
    char *r;
    if (!id || !*id) {
        r = session_list_for_model(dir, g_session_path, start, count);
    } else {
        char *err = NULL;
        char *path = session_render_transcript(dir, id, &err);
        if (path) {
            r = read_file_window(path, start, count);
            free(path);
        } else {
            r = err;
        }
    }
    free(dir);
    return r;
}

/* djb2 hash of a tool result, for the re-read dedup: a tool call that returns bytes
   IDENTICAL to a prior result gave the model no new information, so it is a flail (a
   phase measured re-reading .basi/findings.md 8 times without ever acting). */
/* ── Re-read overlap detection ──────────────────────────────────────────
 * The byte-identical dedup below cannot see the shape this actually takes. A
 * model pages a large file at shifting offsets, so every result differs by a few
 * lines while carrying the same content again and again, and none of them ever
 * hash alike. Measured on one hair-simulation run: 56 reads, 55 of them
 * byte-distinct, 510 KB — 88% of everything the model was fed. That drove the
 * context into an elision which threw away the very file it was reading, and the
 * turn collapsed into repetition. So track LINES, not whole results.
 *
 * Short lines are ignored: braces, blanks and single keywords recur in every
 * source file and would make any two of them look like the same text. */
#define LINESEEN_SLOTS 32768u
#define LINESEEN_MINLEN 24       /* a line long enough to identify content */
static unsigned long g_line_seen[LINESEEN_SLOTS];

static void line_seen_reset(void) { memset(g_line_seen, 0, sizeof(g_line_seen)); }

/* Open-addressed set. Returns whether `h` was already present; inserts if not.
 * A crowded neighbourhood reports "new" rather than risking a false duplicate —
 * wrongly withholding a result the model has not seen is the worse error. */
static bool line_seen_hit(unsigned long h) {
    if (!h) h = 1;
    unsigned base = (unsigned)(h % LINESEEN_SLOTS);
    for (unsigned probe = 0; probe < 64; probe++) {
        unsigned i = (base + probe) % LINESEEN_SLOTS;
        if (g_line_seen[i] == h) return true;
        if (g_line_seen[i] == 0) { g_line_seen[i] = h; return false; }
    }
    return false;
}

/* Fraction of this result's substantial lines the model has already been given,
 * recording them as it goes. *n_counted receives how many such lines there were,
 * so a caller can require a big page before acting on the ratio. */
static double lines_already_seen(const char *s, int *n_counted) {
    int total = 0, dup = 0;
    for (const char *p = s; *p; ) {
        const char *e = strchr(p, '\n');
        size_t len = e ? (size_t)(e - p) : strlen(p);
        if (len >= LINESEEN_MINLEN) {
            unsigned long h = 5381;
            for (size_t i = 0; i < len; i++) h = ((h << 5) + h) + (unsigned char)p[i];
            total++;
            if (line_seen_hit(h)) dup++;
        }
        if (!e) break;
        p = e + 1;
    }
    if (n_counted) *n_counted = total;
    return total ? (double)dup / (double)total : 0.0;
}

static unsigned long tool_result_hash(const char *s) {
    unsigned long h = 5381; int c;
    while ((c = (unsigned char)*s++)) h = ((h << 5) + h) + (unsigned long)c;
    return h;
}

/* Restrict the active tool schemas to a comma-separated subset — a hard per-phase
 * scope for factory pipelines. An "implement" phase gets only read+edit, a "build"
 * phase only bash, so the model physically CANNOT drift into other activities (the
 * server derives the tool grammar from the registered set, so an unlisted tool can't
 * even be emitted). Returns a malloc'd array of the matched defs and sets *out_n;
 * the process keeps it alive. Unknown names are ignored. */
/* The --tools scope in force for this session, NULL when unscoped. Kept so the
 * tool set can be rebuilt later (an MCP server reconnect changes what exists)
 * without widening a phase that was deliberately narrowed. */
static const char *active_tool_subset = NULL;

/* MCP was never contacted this run (--no-mcp, or a --tools scope that named no
 * MCP tool). Distinguishes "off" from "nothing configured" in /mcp. */
static bool mcp_skipped_this_run = false;

static BasiToolDef *filter_tool_defs(const char *csv, int *out_n) {
    int n; const BasiToolDef *all = basi_tool_defs(&n);
    BasiToolDef *sub = malloc(sizeof(BasiToolDef) * (size_t)n);
    int m = 0;
    for (int i = 0; i < n; i++) {
        const char *nm = all[i].name;
        size_t nl = strlen(nm);
        const char *p = csv;
        bool keep = false;
        while (*p) {
            while (*p == ' ' || *p == ',') p++;
            const char *e = p;
            while (*e && *e != ',') e++;
            size_t len = (size_t)(e - p);
            while (len && p[len-1] == ' ') len--;
            if (len == nl && strncmp(nm, p, nl) == 0) { keep = true; break; }
            p = e;
        }
        if (keep) sub[m++] = all[i];
    }
    *out_n = m;
    return sub;
}

/* Advertise the current tool table to the model, honouring the session's
 * --tools scope. Called at startup and again whenever the table changes. */
static void reregister_tools(void) {
    static BasiToolDef *scoped = NULL;      /* freed on the next call, not leaked per reconnect */
    int n = 0;
    const BasiToolDef *defs = basi_tool_defs(&n);
    BasiToolDef *fresh = NULL;
    if (active_tool_subset && *active_tool_subset) {
        fresh = filter_tool_defs(active_tool_subset, &n);
        defs = fresh;
    }
    basi_set_tools(defs, n);                /* copies, so the array need not survive */
    free(scoped);
    scoped = fresh;
}

/* A bash command that only PRINTS (part of) files: every stage of its pipeline is
 * one of sed/awk/head/tail/cat/nl/grep/cut, with no ;, &&, ||, redirection or
 * command substitution. Its output is source text the model wants to read, so it
 * is paged like the read tool (head + "continues at line N"), never cut in the
 * middle: measured 2026-12-18, DeepSeek kept dumping source with sed -n/awk NR
 * even when told to use read, and 6 of 7 middle cuts went unrecovered. */
static bool is_file_view_command(const char *cmd) {
    if (!cmd || !*cmd) return false;
    static const char *ok[] = { "sed", "awk", "head", "tail", "cat", "nl", "grep", "cut", NULL };
    bool at_word = true;                 /* next word starts a pipeline stage */
    char q = 0;                          /* inside '...' or "..." */
    for (const char *p = cmd; *p; p++) {
        char c = *p;
        if (q) {                         /* quoted text is data: awk 'NR>=35' is fine */
            if (c == '\\' && q == '"' && p[1]) { p++; continue; }
            if (c == q) q = 0;
            else if (q == '"' && (c == '`' || (c == '$' && p[1] == '('))) return false;
            continue;
        }
        if (c == '\'' || c == '"') { q = c; at_word = false; continue; }
        if (c == '\\' && p[1]) { p++; continue; }
        if (c == ';' || c == '&' || c == '>' || c == '<' || c == '`' || c == '\n') return false;
        if (c == '$' && p[1] == '(') return false;
        if (c == '|') {
            if (p[1] == '|') return false;
            at_word = true; continue;
        }
        if (c == ' ' || c == '\t') continue;
        if (at_word) {
            size_t w = strcspn(p, " \t|;&<>");
            bool good = false;
            for (int i = 0; ok[i]; i++)
                if (strlen(ok[i]) == w && strncmp(p, ok[i], w) == 0) { good = true; break; }
            if (!good) return false;
            p += w - 1;
            at_word = false;
        }
    }
    return q == 0;
}

/* Truncate an oversized tool result keeping the HEAD and the TAIL — the middle
 * of long output is usually noise, while test runners put the first failures at
 * the top and the pass/fail summary at the bottom. Line-aware (keeps at most
 * head_lines + tail_lines lines) with a hard byte ceiling. Edits in place (the
 * result is always shorter). Returns bytes dropped (0 = left unchanged). */
static size_t truncate_tool_result(char *s, int head_lines, int tail_lines,
                                   size_t max_bytes, const char *save_as) {
    /* tail_lines < 0: a file view. Keep the HEAD only, so what the model sees is
       contiguous, and point at where it continues; never cut a hole. */
    bool page_mode = tail_lines < 0;
    if (page_mode) tail_lines = 0;
    size_t len = strlen(s);
    size_t nlines = 1;
    for (size_t i = 0; i < len; i++) if (s[i] == '\n') nlines++;
    if (len <= max_bytes && nlines <= (size_t)(head_lines + tail_lines))
        return 0;                                  /* already within limits */

    /* head_end = offset just past the head_lines-th newline */
    size_t head_end = 0;
    int hl = 0;
    for (size_t i = 0; i < len && hl < head_lines; i++)
        if (s[i] == '\n') { hl++; head_end = i + 1; }
    if (head_end == 0) head_end = len;             /* no newline in head span */

    /* tail_start = offset where the last tail_lines lines begin */
    size_t tail_start = len;
    int tl = 0;
    for (size_t i = len; i-- > 0; )
        if (s[i] == '\n') { if (++tl > tail_lines) { tail_start = i + 1; break; } }

    /* enforce the byte ceiling: split the budget between head and tail.
       The cut MUST land on a UTF-8 character boundary. Slicing mid-codepoint
       yields invalid UTF-8, which makes nlohmann's dump() throw when the message
       array is serialized — killing the whole turn with an empty request (seen
       for real: a fetched page with box-drawing glyphs ended three runs at
       prompt_tokens=0 with no error shown). Continuation bytes are 10xxxxxx. */
    size_t half = page_mode ? max_bytes : max_bytes / 2;
    if (page_mode) tail_start = len;               /* no tail: drop everything after the head */
    if (page_mode && head_end > half) {
        head_end = half;
        while (head_end > 0 && s[head_end - 1] != '\n') head_end--;   /* end on a whole line */
        if (head_end == 0) head_end = half;
    }
    if (head_end > half) {
        head_end = half;
        while (head_end > 0 && ((unsigned char) s[head_end] & 0xC0) == 0x80) head_end--;
    }
    if (len - tail_start > half) {
        tail_start = len - half;
        while (tail_start < len && ((unsigned char) s[tail_start] & 0xC0) == 0x80) tail_start++;
    }
    if (tail_start <= head_end) return 0;          /* nothing left to drop */

    size_t dropped_bytes = tail_start - head_end;
    int dropped_lines = 0;
    for (size_t i = head_end; i < tail_start; i++) if (s[i] == '\n') dropped_lines++;

    /* Say where the cut text IS. The bare "N lines truncated" note left the model
       working from code with a hole in it: measured 2026-12-18, 14 of DeepSeek's
       26 source dumps through bash lost 25+ lines of the middle, and it never
       asked for them back. So the full output is saved and the note gives the
       exact `read` call that returns the missing lines (read is not capped). */
    char marker[400];
    int mlen;
    bool saved = false;
    if (save_as && *save_as) {
        FILE *sf = fopen(save_as, "w");
        if (sf) { saved = fwrite(s, 1, len, sf) == len; fclose(sf); }
    }
    if (saved && page_mode) {
        int first_cut = 1;
        for (size_t i = 0; i < head_end; i++) if (s[i] == '\n') first_cut++;
        mlen = snprintf(marker, sizeof marker,
            "[... output continues: %d more lines (%zu chars). Nothing above was cut. "
            "Next part: read file=%s start=%d ...]\n",
            dropped_lines + 1, dropped_bytes, save_as, first_cut);
    } else if (saved) {
        int first_cut = 1;
        for (size_t i = 0; i < head_end; i++) if (s[i] == '\n') first_cut++;
        mlen = snprintf(marker, sizeof marker,
            "\n[... %d lines / %zu chars cut from the middle. The full output is saved: "
            "read file=%s start=%d count=%d returns exactly the cut lines ...]\n",
            dropped_lines, dropped_bytes, save_as, first_cut, dropped_lines + 1);
    } else {
        mlen = snprintf(marker, sizeof marker,
            "\n[... %d lines / %zu chars truncated (head+tail kept) ...]\n",
            dropped_lines, dropped_bytes);
    }
    if (mlen < 0) return 0;

    size_t tail_len = len - tail_start;
    size_t newlen = head_end + (size_t)mlen + tail_len;
    char *tmp = malloc(newlen + 1);
    if (!tmp) return 0;                             /* OOM: leave original intact */
    memcpy(tmp, s, head_end);
    memcpy(tmp + head_end, marker, (size_t)mlen);
    memcpy(tmp + head_end + (size_t)mlen, s + tail_start, tail_len);
    tmp[newlen] = '\0';
    memcpy(s, tmp, newlen + 1);
    free(tmp);
    return dropped_bytes;
}

/* Append one argument to a shell-command buffer, single-quote escaped so that
 * shell metacharacters — including embedded quotes and spaces — pass through
 * literally and are never re-split. Used by both the legacy tokenized path and
 * the native structured-dispatch path. */
static void sh_append_arg(StringBuf *sb, const char *arg) {
    sb_append_char(sb, ' ');
    /* Quote UNLESS every character is shell-safe unquoted. The old test only quoted
       on space/quote/$/backtick/backslash, so a grep pattern like "A|B" (or one with
       & ; < > * ? ( ) etc.) slipped through UNquoted and the shell interpreted the
       metachar — measured: `grep "GGML_OP_MUL_MAT|GGML_OP_MUL_MAT_ID"` was split into
       a pipe and every alternation search returned nothing. */
    bool safe = (*arg != '\0');
    for (const char *c = arg; *c; c++) {
        if (!(isalnum((unsigned char)*c) || strchr("_-./,=+:@%", *c))) { safe = false; break; }
    }
    if (safe) {
        sb_append_str(sb, arg);
    } else {
        sb_append_char(sb, '\'');
        for (const char *c = arg; *c; c++) {
            if (*c == '\'') sb_append_str(sb, "'\"'\"'");
            else sb_append_char(sb, *c);
        }
        sb_append_char(sb, '\'');
    }
}

/* ── "you just rendered something — go and look at it" ──────────────────────
 * A capability the model never reads about is a capability it never uses.
 * Measured on this codebase: 79% of all tool calls are bash, code_context got
 * 0 calls out of 312, and the fix that worked was putting the capability where
 * the model was ALREADY reading — ctags in the bash description took discovery
 * from 36% to 100%.
 *
 * view_image has the same problem in a sharper form. A run given the literal
 * command line to render three azimuths and told "then call view_image and
 * JUDGE THE PICTURE" rendered them and never once looked: 16 tool calls, zero
 * looks. So the reminder goes in the RESULT of the call that produced the
 * image, which the model cannot skip reading.
 *
 * Deterministic, not a guess: only literal paths that appear in the command
 * itself, that exist, and whose mtime falls inside this command's own run. A
 * path built from a shell variable simply is not named — better silent than
 * wrong. */
static bool path_is_image(const char *p) {
    const char *d = strrchr(p, '.');
    if (!d) return false;
    static const char *EXT[] = { ".png", ".jpg", ".jpeg", ".webp", ".gif",
                                 ".ppm", ".pgm", ".pnm", ".bmp", ".tga", NULL };
    for (int i = 0; EXT[i]; i++) if (strcasecmp(d, EXT[i]) == 0) return true;
    return false;
}

/* Collect an image path if it is real, non-empty, and was written by THIS
 * command. Returns 1 if it was added. */
static int img_consider(const char *cand, time_t started,
                        const char **found, int *n_found, int cap) {
    if (*n_found >= cap || !cand || !*cand) return 0;
    if (!path_is_image(cand) || strchr(cand, '$') || strchr(cand, '*')) return 0;
    struct stat st;
    if (stat(cand, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size == 0) return 0;
    if (st.st_mtime + 2 < started) return 0;          /* predates the command */
    for (int i = 0; i < *n_found; i++)
        if (strcmp(found[i], cand) == 0) return 0;
    found[(*n_found)++] = strdup(cand);
    return 1;
}

/* Pull whitespace/shell-punctuation-separated tokens out of `text` and test each. */
static void img_scan_text(const char *text, time_t started,
                          const char **found, int *n_found, int cap) {
    if (!text) return;
    char tok[PATH_MAX];
    for (const char *p = text; *p && *n_found < cap; ) {
        while (*p && (isspace((unsigned char)*p) || strchr("'\"><|;,()[]{}=", *p))) p++;
        size_t k = 0;
        while (*p && !isspace((unsigned char)*p) && !strchr("'\"><|;,()[]{}=", *p)
               && k + 1 < sizeof tok)
            tok[k++] = *p++;
        tok[k] = '\0';
        if (k) img_consider(tok, started, found, n_found, cap);
    }
}

/* Append the note to `result` (which it takes ownership of) and return the new
 * buffer, or `result` unchanged when the command wrote no image. */
static char *bash_note_images(char *result, const char *cmd, time_t started) {
    if (!result) return result;
    const char *found[3]; int n_found = 0;

    /* Three places a written image can be named, cheapest first. The command is
     * not enough on its own: the very first test of this ran `./render.sh`, and
     * the path it wrote lived inside the script, so nothing was detected. What
     * a command WRITES is not generally visible in how it was invoked. */
    img_scan_text(cmd, started, found, &n_found, 3);
    img_scan_text(result, started, found, &n_found, 3);   /* "render complete: chart.png" */
    if (n_found < 3) {                                     /* freshly written into cwd */
        DIR *d = opendir(".");
        if (d) {
            struct dirent *e;
            while ((e = readdir(d)) != NULL && n_found < 3)
                if (e->d_name[0] != '.') img_consider(e->d_name, started, found, &n_found, 3);
            closedir(d);
        }
    }
    if (!n_found) return result;

    StringBuf m; sb_init(&m);
    sb_append_str(&m, result);
    sb_append_str(&m, "\n\n[this command wrote ");
    for (int i = 0; i < n_found; i++) {
        if (i) sb_append_str(&m, i + 1 == n_found ? " and " : ", ");
        sb_append_str(&m, found[i]);
    }
    sb_append_str(&m, " — you have VISION: call view_image on ");
    sb_append_str(&m, found[0]);
    sb_append_str(&m, " and judge the picture. Do not reason about what it probably "
                      "looks like from the code; a look costs ~500 tokens.]");
    for (int i = 0; i < n_found; i++) free((void *) found[i]);
    free(result);
    return sb_to_str(&m);
}

static bool toolstat_nested;   /* defined with execute_tool_native, below */

static char *execute_tool(const char *command) {
    /* trim whitespace */
    while (*command == ' ' || *command == '\t' || *command == '\n') command++;
    if (!*command) return strdup("Error: Empty command");

    /* Count the dispatch by tool name. This is the denominator the end-of-run
     * report needs: "1 of 9 calls failed" is a hiccup, "9 of 9" means the answer
     * was written without a capability the model believed it had. */
    {
        char nm[64];
        size_t i = 0;
        while (i + 1 < sizeof(nm) && command[i] && command[i] != ' ' &&
               command[i] != '\t' && command[i] != '\n') { nm[i] = command[i]; i++; }
        nm[i] = '\0';
        if (nm[0] && !toolstat_nested) basi_toolstat_call(nm);
    }

    /* Phase gate (Decision #5): single check covers bash/edit/scaffold
     * blocking during drafting/spike/premortem AND plan_write availability. */
    if (!plan_tool_allowed(plan_phase, command)) {
        return plan_block_msg(plan_phase, command);
    }

    /* Spike-call accounting: count anything other than spike_write itself
     * while the spike is active. Done after the phase gate so we don't
     * charge for tools we already refused. */
    if (plan_phase == PHASE_SPIKE &&
        strncmp(command, "spike_write", 11) != 0) {
        spike_calls++;
    }

    /* plan_write: persist a Proposal-A3 plan artifact. */
    if (strncmp(command, "plan_write", 10) == 0) {
        char after = command[10];
        if (after == ' ' || after == '\t' || after == '\n' || after == '\0') {
            return execute_plan_write(command + 10);
        }
    }

    /* assumptions: declare unverified items; auto-routes drafting → spike. */
    if (strncmp(command, "assumptions", 11) == 0) {
        char after = command[11];
        if (after == ' ' || after == '\t' || after == '\n' || after == '\0') {
            return execute_assumptions(command + 11);
        }
    }

    /* spike_write: persist a spike artifact and route the phase. */
    if (strncmp(command, "spike_write", 11) == 0) {
        char after = command[11];
        if (after == ' ' || after == '\t' || after == '\n' || after == '\0') {
            return execute_spike_write(command + 11);
        }
    }

    /* study_write: persist a falsifiable experiment. Not phase-gated — a study
     * is a way to settle a question by measurement, useful in any phase. */
    if (strncmp(command, "study_write", 11) == 0) {
        char after = command[11];
        if (after == ' ' || after == '\t' || after == '\n' || after == '\0') {
            return execute_study_write(command + 11);
        }
    }

    /* study_run: execute a study's arms and hand back the COMPUTED verdict.
     *
     * This is what closes the loop. study_write alone let the model author an
     * experiment it could never learn the outcome of; with this it can edit
     * code, measure, and be told by a number it does not control whether the
     * change survived.
     *
     * Gated like bash, and for the same reason: it runs commands out of the
     * artifact. It grants no NEW power — the model already has bash in this
     * loop — so there is deliberately no allow_commands allowlist here. That
     * belongs to `study loop`, which runs unattended with nobody watching. */
    if (strncmp(command, "study_run", 9) == 0) {
        char after = command[9];
        if (after == ' ' || after == '\t' || after == '\n' || after == '\0') {
            const char *slug = command + 9;
            while (*slug == ' ' || *slug == '\t' || *slug == '\n') slug++;
            if (!*slug) return strdup("Error: study_run requires a study slug.");

            bool auto_approve = (permission_mode == PERM_BYPASS) || bash_always_allowed;
            if (!auto_approve) {
                char label[256];
                snprintf(label, sizeof(label), "study_run %s", slug);
                int decision = request_approval("study_run", label);
                if (decision == 0) return strdup("User denied execution.");
                if (decision == 2) bash_always_allowed = true;
            }
            return study_run_slug(slug, NULL, NULL);
        }
    }

    /* plan_verify: run each row's verify clause, report OK/FAIL/SETUP/SKIP. */
    if (strncmp(command, "plan_verify", 11) == 0) {
        char after = command[11];
        if (after == ' ' || after == '\t' || after == '\n' || after == '\0') {
            return execute_plan_verify(command + 11);
        }
    }

    /* code_context: structured query via clangd LSP (read-only, no approval). */
    if (strncmp(command, "code_context", 12) == 0) {
        char after = command[12];
        if (after == ' ' || after == '\t' || after == '\n' || after == '\0') {
            return execute_code_context(command + 12);
        }
    }

    /* docs_* : knowledge-base librarian tools (read-only, no approval). */
    if (strncmp(command, "docs_toc", 8) == 0) {
        char after = command[8];
        if (after == ' ' || after == '\t' || after == '\n' || after == '\0') {
            return execute_docs_toc(command + 8);
        }
    }
    if (strncmp(command, "docs_get", 8) == 0) {
        char after = command[8];
        if (after == ' ' || after == '\t' || after == '\n' || after == '\0') {
            return execute_docs_get(command + 8);
        }
    }
    if (strncmp(command, "docs_search", 11) == 0) {
        char after = command[11];
        if (after == ' ' || after == '\t' || after == '\n' || after == '\0') {
            return execute_docs_search(command + 11);
        }
    }
    if (strncmp(command, "docs_recent_notes", 17) == 0) {
        char after = command[17];
        if (after == ' ' || after == '\t' || after == '\n' || after == '\0') {
            return execute_docs_recent_notes(command + 17);
        }
    }
    if (strncmp(command, "docs_vector_search", 18) == 0) {
        char after = command[18];
        if (after == ' ' || after == '\t' || after == '\n' || after == '\0') {
            return execute_docs_vector_search(command + 18);
        }
    }

    /* scaffold: copy a template tree to dest, with approval. */
    if (strncmp(command, "scaffold", 8) == 0) {
        char after = command[8];
        if (after == ' ' || after == '\t' || after == '\n' || after == '\0') {
            return execute_scaffold(command + 8);
        }
    }

    /* edit: SEARCH/REPLACE blocks; parse + apply with the fuzzy cascade. */
    if (strncmp(command, "edit", 4) == 0) {
        char after = command[4];
        if (after == ' ' || after == '\t' || after == '\n' || after == '\0') {
            const char *body = command + 4;
            while (*body == ' ' || *body == '\t' || *body == '\n') body++;
            if (!*body) {
                return strdup("Error: edit requires a file path and a SEARCH/REPLACE block. See system prompt for the format.");
            }
            return execute_edit(body);
        }
    }

    /* bash: pass through raw command line (no tokenization), gated by approval. */
    if (strncmp(command, "bash", 4) == 0) {
        char after = command[4];
        if (after == ' ' || after == '\t' || after == '\n' || after == '\0') {
            const char *shell_cmd = command + 4;
            while (*shell_cmd == ' ' || *shell_cmd == '\t' || *shell_cmd == '\n') shell_cmd++;
            if (!*shell_cmd) {
                return strdup("Error: bash requires a command, e.g. <tool>bash ls -la</tool>");
            }

            bool auto_approve = (permission_mode == PERM_BYPASS) || bash_always_allowed;
            if (!auto_approve) {
                int decision = request_approval("bash", shell_cmd);
                if (decision == 0) return strdup("User denied execution.");
                if (decision == 2) bash_always_allowed = true;
            }

            StringBuf wrapped;
            sb_init(&wrapped);
            sb_append_str(&wrapped, "bash -c '");
            for (const char *c = shell_cmd; *c; c++) {
                if (*c == '\'') sb_append_str(&wrapped, "'\"'\"'");
                else sb_append_char(&wrapped, *c);
            }
            sb_append_str(&wrapped, "' 2>&1");
            int bash_tmo = 120;            /* seconds; override via env, cap 2400 */
            const char *tenv = getenv("BASI_BASH_TIMEOUT");
            if (tenv) { int v = atoi(tenv); if (v > 0) bash_tmo = v; }
            if (bash_tmo > 2400) bash_tmo = 2400;   /* 40 min: an experiment phase may build */
            int timed_out = 0;
            time_t bash_started = time(NULL);
            char *result = run_command_timeout(sb_to_str(&wrapped), 512 * 1024,
                                               bash_tmo, &timed_out);
            sb_free(&wrapped);
            if (timed_out) {
                printf("\033[31m[bash: timed out after %ds — process group killed]\033[0m\n",
                       bash_tmo);
                fflush(stdout);
                StringBuf m;
                sb_init(&m);
                if (result) { sb_append_str(&m, result); free(result); }
                char note[320];
                snprintf(note, sizeof note,
                    "\n\n[bash: command timed out after %ds and was killed. If it is "
                    "genuinely long-running, split or simplify it. If it is a test or "
                    "program run, your code is likely too slow (e.g. exponential) or "
                    "stuck in a loop — find the inefficiency and optimize it.]", bash_tmo);
                sb_append_str(&m, note);
                return sb_to_str(&m);
            }
            return bash_note_images(result, shell_cmd, bash_started);
        }
    }

    ArgList al = tokenize_command(command);
    if (al.count == 0) {
        arglist_free(&al);
        return strdup("Error: No command specified");
    }

    const char *cmd = al.args[0];

    /* Whitelist check */
    static const char *allowed[] = {
        "read", "head", "tail", "grep", "wc", "cat",
        "web_search", "web_fetch", "readfile", "sessions", NULL
    };
    bool is_allowed = false;
    for (const char **a = allowed; *a; a++) {
        if (strcmp(cmd, *a) == 0) { is_allowed = true; break; }
    }
    if (!is_allowed) {
        char *msg = malloc(256);
        snprintf(msg, 256,
            "Error: Command '%s' not allowed. Use: read, head, tail, grep, wc, bash, edit, scaffold, code_context, web_search, web_fetch, readfile, sessions", cmd);
        arglist_free(&al);
        return msg;
    }

    /* Handle 'read' → file read with size check */
    if (strcmp(cmd, "read") == 0) {
        if (al.count < 2) {
            arglist_free(&al);
            return strdup("Error: read requires a file path");
        }
        long start = (al.count >= 3) ? atol(al.args[2]) : 0;
        long count = (al.count >= 4) ? atol(al.args[3]) : 0;
        char *content = read_file_window(al.args[1], start, count);
        arglist_free(&al);
        return content;
    }

    /* Handle 'web_search' — ranked search results (no content fetch) */
    if (strcmp(cmd, "web_search") == 0) {
        if (al.count < 2) {
            arglist_free(&al);
            return strdup("Error: web_search requires a query:\n"
                          "  web_search \"search query\" [day|week|month|year]\n"
                          "Example: web_search \"google pixel 10 specs\"");
        }
        const char *time_filter = (al.count >= 3) ? al.args[2] : NULL;
        char *result = execute_web_search(al.args[1], time_filter);
        arglist_free(&al);
        return result;
    }

    /* Handle 'web_fetch' — fetch + extract one page */
    if (strcmp(cmd, "web_fetch") == 0) {
        if (al.count < 2) {
            arglist_free(&al);
            return strdup("Error: web_fetch requires a URL:\n"
                          "  web_fetch \"https://example.com/page\"\n"
                          "Example: web_fetch \"https://arxiv.org/abs/1706.03762\"");
        }
        char *result = execute_web_fetch(al.args[1]);
        arglist_free(&al);
        return result;
    }

    if (strcmp(cmd, "sessions") == 0) {
        /* "-" stands for no id, so the list can be paged: sessions - 31 */
        const char *id = (al.count >= 2 && strcmp(al.args[1], "-") != 0) ? al.args[1] : NULL;
        long start = (al.count >= 3) ? atol(al.args[2]) : 0;
        long count = (al.count >= 4) ? atol(al.args[3]) : 0;
        char *result = execute_sessions(id, start, count);
        arglist_free(&al);
        return result;
    }

    /* Handle 'readfile' — local multi-format document reader */
    if (strcmp(cmd, "readfile") == 0) {
        if (al.count < 2) {
            arglist_free(&al);
            return strdup("Error: readfile requires a path:\n"
                          "  readfile <path> [\"regex\"]\n"
                          "Example: readfile /home/user/paper.pdf \"attention|transformer|benchmark\"");
        }
        const char *regex = (al.count >= 3) ? al.args[2] : NULL;
        char *result = execute_readfile(al.args[1], regex);
        read_tracker_mark(al.args[1]);
        arglist_free(&al);
        return result;
    }

    /* Build shell command for head/tail/grep/wc/cat */
    StringBuf shell_cmd;
    sb_init(&shell_cmd);

    const char *actual = strcmp(cmd, "read") == 0 ? "cat" : cmd;
    sb_append_str(&shell_cmd, actual);

    for (int i = 1; i < al.count; i++) {
        sh_append_arg(&shell_cmd, al.args[i]);
    }

    /* Mark any file argument as seen, so a subsequent edit to a file the
     * model inspected with head/tail/grep/wc/cat passes the read-before-edit
     * gate (these tools are how the harness reads files too large for 'read'). */
    for (int i = 1; i < al.count; i++) {
        struct stat fst;
        if (stat(al.args[i], &fst) == 0 && S_ISREG(fst.st_mode))
            read_tracker_mark(al.args[i]);
    }

    /* Bounded, like the bash tool: these are read-only utilities, so any run that
       lasts minutes is a malformed command rather than slow work. Belt to the
       stdin-from-/dev/null brace in run_command_*: that removes the common
       infinite block, this bounds whatever else the model invents. */
    int timed_out = 0;
    char *result = run_command_timeout(sb_to_str(&shell_cmd), 512 * 1024, 60, &timed_out);
    sb_free(&shell_cmd);
    arglist_free(&al);
    if (timed_out) {
        char *msg = strdup("Error: command timed out after 60s and was killed. "
                           "Check for a command that reads stdin or scans too much.");
        free(result);
        return msg;
    }
    return result;
}

/* ── Structured tool-turn envelopes ────────────────────────────────────
 * In native mode the assistant's tool call and the tool result are stored as
 * small JSON envelopes under the reserved roles "tool_call"/"tool_result";
 * the chat_tmpl shim decodes them into STRUCTURED common_chat messages so each
 * model's template renders the call/response pair in its own format. (Storing
 * raw text + a bare role:"tool" works for Qwen but is dropped by Gemma.) */
static char *tool_call_envelope(const char *name, const char *args_json) {
    StringBuf e; sb_init(&e);
    sb_append_str(&e, "{\"name\":");
    json_escape_into(&e, name ? name : "");
    sb_append_str(&e, ",\"arguments\":");
    sb_append_str(&e, (args_json && *args_json) ? args_json : "{}");
    sb_append_char(&e, '}');
    return sb_to_str(&e);
}
static char *tool_result_envelope(const char *name, const char *content) {
    StringBuf e; sb_init(&e);
    sb_append_str(&e, "{\"name\":");
    json_escape_into(&e, name ? name : "");
    sb_append_str(&e, ",\"content\":");
    json_escape_into(&e, content ? content : "");
    sb_append_char(&e, '}');
    return sb_to_str(&e);
}

/* ── Native function-call dispatch ─────────────────────────────────────
 * Take the model's already-parsed JSON args straight to the existing
 * handlers, bypassing basi_build_command + tokenize_command so a value that
 * contains a quote or a space (e.g. a grep pattern `foo"bar`, or a path with a
 * space) survives intact instead of being silently re-split (CODE_REVIEW_PLAN
 * Task 3). Returns a malloc'd result string, or NULL if `name` is not a known
 * tool (the caller then reports the unknown-tool error). */
/* An MCP tool is code BASI did not write, running wherever its server runs, so
 * it goes through the same y/n/a gate as bash — and the prompt shows the actual
 * arguments, because the spec's own guidance is that the user should see a tool's
 * inputs before the call leaves the machine (that is the moment an exfiltration
 * attempt is visible). readOnlyHint is only a LABEL: it is self-reported by the
 * server being gated, so trusting it to skip the prompt would be circular. */
static char *execute_mcp_tool(const char *name, const char *args_json) {
    bool auto_approve = (permission_mode == PERM_BYPASS) || mcp_always_allowed;
    if (!auto_approve) {
        const char *srv = mcp_tool_server(name);
        int ro = mcp_tool_readonly(name);
        char label[128];
        snprintf(label, sizeof(label), "mcp:%s%s", srv ? srv : "?",
                 ro == 1 ? " (server says read-only)" : "");

        /* Show the call the way the model made it, truncated — a schema-shaped
           argument blob can be arbitrarily large and this is a terminal prompt. */
        char shown[1024];
        snprintf(shown, sizeof(shown), "%s %.700s%s", name,
                 args_json, strlen(args_json) > 700 ? " …" : "");

        int decision = request_approval(label, shown);
        if (decision == 0) return strdup("User denied execution.");
        if (decision == 2) mcp_always_allowed = true;
    }
    return mcp_call_tool(name, args_json);
}

/* ── Vision: put a picture in front of the model ─────────────────────────────
 * An OpenAI-compatible endpoint carries images only inside a user message's
 * content array — there is no way to return one from a role:"tool" result. So
 * view_image does two things: it answers the tool call with ordinary text, and
 * it parks the image here for the agent loop to append as the next message.
 *
 * The file is normalized to a downscaled PNG first. A 4K screenshot tells the
 * model nothing a 1024px one doesn't and costs several thousand more tokens;
 * at this size a look is ~500 tokens, which is what makes "render, then look"
 * affordable after every single change. */
static char *g_pending_image = NULL;   /* {"path":...,"text":...}, or NULL */

/* Single-quote for /bin/sh: wrap in '...', and close/escape/reopen each '. */
static void sh_quote_into(StringBuf *sb, const char *s) {
    sb_append_char(sb, '\'');
    for (const char *p = s; *p; p++) {
        if (*p == '\'') sb_append_str(sb, "'\\''");
        else            sb_append_char(sb, *p);
    }
    sb_append_char(sb, '\'');
}

/* Per-process scratch dir for converted frames. They must OUTLIVE the call: the
 * serializer re-reads the file on every turn, so an image deleted after the
 * call would silently vanish from the conversation one round later. */
static const char *image_scratch_dir(void) {
    static char dir[256];
    static bool tried = false;
    if (!tried) {
        tried = true;
        snprintf(dir, sizeof dir, "/tmp/basi-img-%d", (int) getpid());
        if (mkdir_p(dir) != 0) dir[0] = '\0';
    }
    return dir[0] ? dir : NULL;
}

/* Width/height straight out of the PNG IHDR (bytes 16..23, big-endian). Reading
 * the header beats shelling out to `identify` for a number we can just look at,
 * and it means the size reported to the model is measured, not assumed. */
static bool png_dimensions(const char *path, unsigned *w, unsigned *h) {
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    unsigned char hdr[24];
    bool ok = fread(hdr, 1, sizeof hdr, f) == sizeof hdr &&
              memcmp(hdr, "\x89PNG\r\n\x1a\n", 8) == 0 &&
              memcmp(hdr + 12, "IHDR", 4) == 0;
    fclose(f);
    if (!ok) return false;
    *w = ((unsigned)hdr[16] << 24) | ((unsigned)hdr[17] << 16) | ((unsigned)hdr[18] << 8) | hdr[19];
    *h = ((unsigned)hdr[20] << 24) | ((unsigned)hdr[21] << 16) | ((unsigned)hdr[22] << 8) | hdr[23];
    return *w > 0 && *h > 0;
}

static bool have_binary(const char *name) {
    StringBuf c; sb_init(&c);
    sb_append_str(&c, "command -v ");
    sh_quote_into(&c, name);
    sb_append_str(&c, " >/dev/null 2>&1");
    char *cmd = sb_to_str(&c);
    int rc = system(cmd);
    free(cmd);
    return rc == 0;
}

/* Normalize `in` to a downscaled PNG at `out`. Returns true on success. */
static bool image_normalize(const char *in, const char *out) {
    static const char *IM[] = { "magick", "convert", NULL };
    for (int i = 0; IM[i]; i++) {
        if (!have_binary(IM[i])) continue;
        StringBuf c; sb_init(&c);
        sb_append_str(&c, IM[i]);
        sb_append_char(&c, ' ');
        sh_quote_into(&c, in);
        /* '>' inside the geometry means "only shrink" — never upscale a small
         * plot into a blurry big one. Quoted so the shell cannot redirect on it. */
        sb_append_str(&c, " -background black -alpha remove -alpha off -resize '1024x1024>' -strip ");
        sh_quote_into(&c, out);
        sb_append_str(&c, " >/dev/null 2>&1");
        char *cmd = sb_to_str(&c);
        int rc = system(cmd);
        free(cmd);
        if (rc == 0 && access(out, R_OK) == 0) return true;
    }
    if (have_binary("ffmpeg")) {
        StringBuf c; sb_init(&c);
        sb_append_str(&c, "ffmpeg -y -i ");
        sh_quote_into(&c, in);
        sb_append_str(&c, " -vf \"scale='min(1024,iw)':-2\" ");
        sh_quote_into(&c, out);
        sb_append_str(&c, " >/dev/null 2>&1");
        char *cmd = sb_to_str(&c);
        int rc = system(cmd);
        free(cmd);
        if (rc == 0 && access(out, R_OK) == 0) return true;
    }
    return false;
}

static bool ext_is_api_native(const char *path) {
    const char *d = strrchr(path, '.');
    if (!d) return false;
    return strcasecmp(d, ".png")  == 0 || strcasecmp(d, ".jpg") == 0 ||
           strcasecmp(d, ".jpeg") == 0 || strcasecmp(d, ".webp") == 0 ||
           strcasecmp(d, ".gif")  == 0;
}

static char *execute_view_image(const char *path, const char *note) {
    if (!path || !*path) return strdup("Error: view_image requires a path");
    if (srvchat_vision_unsupported())
        return strdup("Error: this model cannot accept images — a previous attempt was "
                      "refused by the backend. Do NOT call view_image again this session. "
                      "Judge from what the program PRINTS instead: measured numbers, "
                      "pixel counts, extents, assertions.");

    struct stat st;
    if (stat(path, &st) != 0 || !S_ISREG(st.st_mode)) {
        size_t n = strlen(path) + 160;
        char *m = malloc(n);
        snprintf(m, n, "Error: no image file at '%s'. Render or save it first, "
                       "then call view_image on the path it wrote.", path);
        return m;
    }
    if (st.st_size == 0) {
        size_t n = strlen(path) + 128;
        char *m = malloc(n);
        snprintf(m, n, "Error: '%s' is empty (0 bytes) — the render wrote nothing.", path);
        return m;
    }

    const char *dir = image_scratch_dir();
    char outbuf[320];
    const char *shown = NULL;              /* the file the API will actually read */
    if (dir) {
        static int seq = 0;
        snprintf(outbuf, sizeof outbuf, "%s/%03d.png", dir, ++seq);
        if (image_normalize(path, outbuf)) shown = outbuf;
    }
    if (!shown) {
        /* No converter available. A format the API already understands can still
         * be sent as-is; anything else genuinely cannot be shown. */
        if (!ext_is_api_native(path)) {
            size_t n = strlen(path) + 320;
            char *m = malloc(n);
            snprintf(m, n,
                "Error: cannot convert '%s' — no ImageMagick (`magick`/`convert`) or "
                "`ffmpeg` on PATH. Either install one, or have the program write "
                "png/jpg directly.", path);
            return m;
        }
        shown = path;
    }

    unsigned w = 0, h = 0;
    bool have_dim = png_dimensions(shown, &w, &h);

    /* Park the image for the loop to append as the next message. */
    free(g_pending_image);
    StringBuf env; sb_init(&env);
    /* json_escape_into writes its OWN surrounding quotes — do not add a second
       pair, or the envelope is malformed and the serializer silently drops the
       image (it parses under a catch-all, so a bad envelope reads exactly like
       a deleted file). */
    sb_append_str(&env, "{\"path\":");
    json_escape_into(&env, shown);
    sb_append_str(&env, ",\"text\":");
    {
        StringBuf cap; sb_init(&cap);
        sb_append_str(&cap, "Image: ");
        sb_append_str(&cap, path);
        if (note && *note) { sb_append_str(&cap, "\nLooking for: "); sb_append_str(&cap, note); }
        char *capstr = sb_to_str(&cap);
        json_escape_into(&env, capstr);
        free(capstr);
    }
    sb_append_str(&env, "}");
    g_pending_image = sb_to_str(&env);

    StringBuf r; sb_init(&r);
    sb_append_str(&r, "Image attached below — look at it and describe what you actually see.\n  source: ");
    sb_append_str(&r, path);
    if (have_dim) {
        char d[96];
        snprintf(d, sizeof d, "\n  shown at: %ux%u px", w, h);
        sb_append_str(&r, d);
    }
    if (shown == outbuf) sb_append_str(&r, " (downscaled copy)");
    return sb_to_str(&r);
}

/* An image message the backend refused cannot stay in the array: every later
 * request would carry it and fail the same way. Rewrite it in place as ordinary
 * text — `role` is a borrowed literal and `content` is owned, so this is a free
 * and a strdup, no array surgery, and the tool_call/tool_result ordering the
 * elision stubs depend on is untouched. Returns how many were rewritten. */
static int demote_image_messages(BasiMsg *msgs, size_t n) {
    int changed = 0;
    for (size_t i = 0; i < n; i++) {
        if (!msgs[i].role || strcmp(msgs[i].role, "image") != 0) continue;
        free((void *) msgs[i].content);
        msgs[i].role    = "user";
        msgs[i].content = strdup("[an image was going to be attached here, but this model "
                                 "cannot accept images. It was removed. Judge from what the "
                                 "program prints, not from a picture you cannot see.]");
        changed++;
    }
    return changed;
}

/* Set while the native dispatcher is delegating to execute_tool, so the call is
 * counted once by whichever dispatcher the model actually entered through. */
static bool toolstat_nested = false;

static char *execute_tool_native(const char *name, const char *args_json) {
    if (!name) return NULL;
    if (!args_json) args_json = "{}";

    /* Native calls that run a tool DIRECTLY never reach execute_tool, so count
     * here — web_search is one of them, which is exactly how the first version
     * of this report managed to say "1 of 0 calls failed". */
    basi_toolstat_call(name);

    /* MCP tools first: they carry arbitrary server-defined schemas, so they must
     * never reach basi_build_command's flattening into a command string. The
     * phase gate still applies — a plan's drafting phase is read-only, and a tool
     * from a third-party server is exactly the kind of side effect it blocks. */
    if (mcp_is_tool(name)) {
        if (!plan_tool_allowed(plan_phase, "bash"))
            return plan_block_msg(plan_phase, name);
        if (plan_phase == PHASE_SPIKE) spike_calls++;
        return execute_mcp_tool(name, args_json);
    }

    /* Tools dispatched directly here (parsed args → handler / escaped shell
     * command). Every other tool falls through to basi_build_command +
     * execute_tool below, which already passes free-text safely (body-style
     * tools) and re-runs the phase gate itself. The two sets are DISJOINT, so
     * the phase gate + spike accounting run exactly once per call. */
    bool direct = strcmp(name, "read") == 0  || strcmp(name, "head") == 0 ||
                  strcmp(name, "tail") == 0  || strcmp(name, "grep") == 0 ||
                  strcmp(name, "wc")   == 0  || strcmp(name, "web_search") == 0 ||
                  strcmp(name, "web_fetch") == 0 || strcmp(name, "readfile") == 0 ||
                  strcmp(name, "symbols") == 0 || strcmp(name, "view_image") == 0 ||
                  strcmp(name, "sessions") == 0;

    if (!direct) {
        char *cmd = basi_build_command(name, args_json);
        if (!cmd) return NULL;                 /* unknown tool */
        toolstat_nested = true;                 /* already counted just above */
        char *r = execute_tool(cmd);            /* gate + accounting happen here */
        toolstat_nested = false;
        free(cmd);
        return r;
    }

    /* IMPORTANT: bypassing execute_tool also bypasses its phase gate + spike
     * accounting, so re-run them here keyed on the bare tool name (the gate
     * only inspects the first token). Without this, web_search/web_fetch would
     * escape the PHASE_PREMORTEM block and the spike-call budget would not
     * tick during a spike. read/head/tail/grep/wc are allowed in every phase,
     * but gating them too is harmless and keeps the invariant simple. */
    if (!plan_tool_allowed(plan_phase, name)) {
        return plan_block_msg(plan_phase, name);
    }
    if (plan_phase == PHASE_SPIKE && strcmp(name, "spike_write") != 0) {
        spike_calls++;
    }

    if (strcmp(name, "read") == 0) {
        char *file = jx_get_string(args_json, "file");
        if (!file) return strdup("Error: read requires a file path");
        long start = jx_get_int(args_json, "start");   /* 0 if absent */
        long count = jx_get_int(args_json, "count");   /* 0 if absent */
        /* A directory: list it. read used to return "(no output)" here, and in the
           plan phase (bash blocked) nothing else could list a folder, so the model
           never saw a real file name and guessed (Player.gd, Rig.gd, ...) for a
           whole session against a C# project. */
        struct stat dst;
        if (stat(file, &dst) == 0 && S_ISDIR(dst.st_mode)) {
            StringBuf ls;
            sb_init(&ls);
            sb_append_str(&ls, "ls -lAhp --group-directories-first");
            sh_append_arg(&ls, file);
            sb_append_str(&ls, " | head -n 400");
            char *r = run_command(sb_to_str(&ls), 256 * 1024);
            sb_free(&ls);
            free(file);
            return r;
        }
        char *r = read_file_window(file, start, count);
        free(file);
        return r;
    }
    if (strcmp(name, "sessions") == 0) {
        char *id = jx_get_string(args_json, "id");     /* may be NULL: list */
        char *r = execute_sessions(id, jx_get_int(args_json, "start"),
                                   jx_get_int(args_json, "count"));
        free(id);
        return r;
    }
    if (strcmp(name, "view_image") == 0) {
        char *ipath = jx_get_string(args_json, "path");
        char *inote = jx_get_string(args_json, "note");     /* may be NULL */
        char *r = execute_view_image(ipath, inote);
        free(ipath); free(inote);
        return r;
    }
    if (strcmp(name, "symbols") == 0) {
        char *file = jx_get_string(args_json, "file");
        if (!file) return strdup("Error: symbols requires a file path");
        char *kind = jx_get_string(args_json, "kind");        /* may be NULL */
        char *r = execute_symbols(file, kind);
        read_tracker_mark(file);   /* enumerating a file counts as having inspected it */
        free(file); free(kind);
        return r;
    }
    if (strcmp(name, "web_search") == 0) {
        char *query = jx_get_string(args_json, "query");
        if (!query) return strdup("Error: web_search requires a query");
        char *recency = jx_get_string(args_json, "recency");   /* may be NULL */
        char *r = execute_web_search(query, recency);
        free(query); free(recency);
        return r;
    }
    if (strcmp(name, "web_fetch") == 0) {
        char *url = jx_get_string(args_json, "url");
        if (!url) return strdup("Error: web_fetch requires a url");
        char *r = execute_web_fetch(url);
        free(url);
        return r;
    }
    if (strcmp(name, "readfile") == 0) {
        char *path = jx_get_string(args_json, "path");
        if (!path) return strdup("Error: readfile requires a path");
        char *regex = jx_get_string(args_json, "regex");       /* may be NULL */
        char *r = execute_readfile(path, regex);
        read_tracker_mark(path);
        free(path); free(regex);
        return r;
    }

    /* head / tail / grep / wc — build the final shell command with proper
     * single-quote escaping (sh_append_arg), never via tokenize_command. */
    char *file = jx_get_string(args_json, "file");
    if (!file) {
        char *e = malloc(64);
        snprintf(e, 64, "Error: %s requires a file path", name);
        return e;
    }
    StringBuf sh;
    sb_init(&sh);
    if (strcmp(name, "grep") == 0) {
        /* -E, not plain grep. A model writes alternation as `a|b` without a
           second thought, and in BASIC regex `|` is a literal — so
           `grep shellVolume|innerRadius` searched for that exact 25-character
           string and returned NOTHING on a file containing four matches. Silent,
           and worse than silent: an empty result reads as "this symbol does not
           exist here", which is a wrong answer rather than a missing one. Caught
           twice in two runs of the same investigation, each time costing a round
           to notice and re-issue through bash. Extended regex is what the model
           already believes it is writing. */
        /* A directory: search it recursively. Plain grep on a folder fails with
           "Is a directory", and the model read that as "no such code here". Binary
           files and engine caches are skipped, and a time limit plus a line cap keep
           a huge tree (the 300 GB game folder) from stalling the turn. */
        struct stat gst;
        bool gdir = (stat(file, &gst) == 0 && S_ISDIR(gst.st_mode));
        if (gdir) sb_append_str(&sh, "timeout 30 grep -rnIE --exclude-dir=.git --exclude-dir=.godot "
                                     "--exclude-dir=.import --exclude-dir=node_modules --exclude-dir=bin "
                                     "--exclude-dir=obj");
        else      sb_append_str(&sh, "grep -nE");
        long ctx = jx_get_int(args_json, "context");
        if (ctx > 0) { char b[32]; snprintf(b, sizeof(b), " -C %ld", ctx); sb_append_str(&sh, b); }
        char *pattern = jx_get_string(args_json, "pattern");
        if (!pattern) { free(file); sb_free(&sh); return strdup("Error: grep requires a pattern"); }
        sh_append_arg(&sh, pattern);
        sh_append_arg(&sh, file);
        if (gdir) sb_append_str(&sh, " | head -n 300");
        free(pattern);
    } else if (strcmp(name, "wc") == 0) {
        sb_append_str(&sh, "wc");
        sh_append_arg(&sh, file);
    } else {  /* head or tail */
        sb_append_str(&sh, name);
        long lines = jx_get_int(args_json, "lines");
        if (lines > 0) { char b[32]; snprintf(b, sizeof(b), " -n %ld", lines); sb_append_str(&sh, b); }
        sh_append_arg(&sh, file);
    }

    /* Mark the file read so a later edit passes the read-before-edit gate. */
    struct stat fst;
    if (stat(file, &fst) == 0 && S_ISREG(fst.st_mode)) read_tracker_mark(file);
    free(file);

    char *r = run_command(sb_to_str(&sh), 512 * 1024);
    sb_free(&sh);
    return r;
}



/* ── Persistent default model ──────────────────────────────────────────
 * The last model chosen via the picker or /model is remembered here, so BASI
 * drops straight into chat on every later launch instead of re-prompting.
 * Resolution order at launch: -m (explicit) > this default > $BASI_MODEL >
 * first-run picker. Best-effort: any I/O failure just falls through. */
static void default_model_dir(char *out, size_t n) {
    const char *xdg  = getenv("XDG_CONFIG_HOME");
    const char *home = getenv("HOME");
    if (xdg && *xdg)        snprintf(out, n, "%s/basi-cli", xdg);
    else if (home && *home) snprintf(out, n, "%s/.config/basi-cli", home);
    else                    snprintf(out, n, ".basi");
}

static void save_default_model(const char *path, int ngl, int ctx) {
    if (!path || !*path) return;
    char dir[512]; default_model_dir(dir, sizeof dir);
    if (mkdir(dir, 0755) != 0 && errno == ENOENT) {
        char *slash = strrchr(dir, '/');   /* create the parent (~/.config) too */
        if (slash) { *slash = '\0'; mkdir(dir, 0755); *slash = '/'; mkdir(dir, 0755); }
    }
    char file[600]; snprintf(file, sizeof file, "%s/default-model", dir);
    FILE *f = fopen(file, "w");
    if (!f) return;
    fprintf(f, "%s\n", path);
    if (ngl >= 0) fprintf(f, "ngl=%d\n", ngl);
    if (ctx >  0) fprintf(f, "ctx=%d\n", ctx);
    /* The selected llama-server binary. This line is the whole reason backend
       selection is a feature rather than a script edit: a hand-edited launch script
       is honored, but /model regenerates it and the edit is lost. Only an EXPLICIT
       choice is written, so an implicit default or a one-off $BASI_SERVER_BIN never
       becomes sticky. */
    const char *bsel = backend_selected_name();
    if (bsel && *bsel) fprintf(f, "backend=%s\n", bsel);
    fclose(f);
}

/* Load the saved default into path_out (+ optional ngl/ctx). Returns true only
 * if a model was recorded AND still exists on disk (a deleted model falls
 * through to the next resolution step rather than failing the launch).
 * Side effect: applies a saved `backend=` via backend_select() regardless of the
 * return value — the backend choice is independent of whether that particular
 * model still exists, so a deleted model must not silently reset it to Vulkan.
 * An unknown name is ignored by backend_select, so a stale line can't break a
 * launch. */
/* Set by load_default_model when the saved default names a model that is no longer
 * readable (deleted, moved, its disk unmounted), "" otherwise. Lets each caller say
 * WHY there is no model instead of a generic "needs a model": without it a deleted
 * default looked like BASI had forgotten the setting. */
static char g_default_missing[1100] = "";

static bool load_default_model(char *path_out, size_t n, int *ngl, int *ctx) {
    g_default_missing[0] = '\0';
    char dir[512]; default_model_dir(dir, sizeof dir);
    char file[600]; snprintf(file, sizeof file, "%s/default-model", dir);
    FILE *f = fopen(file, "r");
    if (!f) return false;
    path_out[0] = '\0';
    char line[1100];
    while (fgets(line, sizeof line, f)) {
        size_t l = strlen(line);
        while (l && (line[l-1] == '\n' || line[l-1] == '\r')) line[--l] = '\0';
        if (!line[0]) continue;
        if (strncmp(line, "ngl=", 4) == 0)      { if (ngl) *ngl = atoi(line + 4); }
        else if (strncmp(line, "ctx=", 4) == 0) { if (ctx) *ctx = atoi(line + 4); }
        else if (strncmp(line, "backend=", 8) == 0) backend_select(line + 8);
        else if (!path_out[0])                   snprintf(path_out, n, "%s", line);
    }
    fclose(f);
    if (!path_out[0]) return false;
    if (access(path_out, R_OK) == 0) return true;
    snprintf(g_default_missing, sizeof g_default_missing, "%s", path_out);
    return false;
}

/* The message for a saved default that is gone, or nothing when it is not. The
 * picker can open only when someone is there to use it; a one-shot run (-p,
 * --deepsearch, tune, a harness) must say what to do and stop, never block on a
 * menu. */
static void report_default_missing(bool opening_picker) {
    if (!g_default_missing[0]) return;
    if (opening_picker)
        fprintf(stderr, "\033[33m[model] the saved default model is no longer on disk:\n"
                        "        %s\n"
                        "        opening the model picker — your pick becomes the new default.\033[0m\n",
                g_default_missing);
    else
        fprintf(stderr, "\033[33m[model] the saved default model is no longer on disk:\n"
                        "        %s\n"
                        "        pick a new one with `basi --pick` (it becomes the default), "
                        "or pass -m <model.gguf>.\033[0m\n",
                g_default_missing);
}

/* $BASI_MODEL, the documented fallback model PATH — or NULL when it is unset or
 * names a file that is not there. A stale one (a wrapper script exporting a model
 * since deleted) used to win over the picker and send BASI to launch a server on a
 * missing file; now it is reported and skipped, so the guardrail above applies. */
static const char *env_model_if_present(void) {
    const char *m = getenv("BASI_MODEL");
    if (!m || !*m) return NULL;
    if (access(m, R_OK) == 0) return m;
    fprintf(stderr, "\033[33m[model] BASI_MODEL names a model that is not on disk, ignoring it:\n"
                    "        %s\033[0m\n", m);
    return NULL;
}

/* Does a default-model config file exist at all (valid or not)? Used to decide
 * whether to auto-seed it from the first model loaded — we seed only when none
 * exists, so a one-off -m/$BASI_MODEL never clobbers a default the user set. */
static bool default_model_file_exists(void) {
    char dir[512]; default_model_dir(dir, sizeof dir);
    char file[600]; snprintf(file, sizeof file, "%s/default-model", dir);
    return access(file, F_OK) == 0;
}

/* ── Persisted default BACKEND ──────────────────────────────────────────
 * The saved default-model file answers "which GGUF", which silently assumes the
 * answer to a prior question: local at all? Once --api exists, a bare `basi` that
 * always lands on the last local GGUF is wrong for anyone whose everyday model is
 * hosted — you either retype --api/--api-model on every launch or get dropped into
 * whatever small model happened to be picked once. So the backend choice persists
 * the same way the model does, and takes precedence: a saved API default means no
 * GGUF is resolved, no VRAM is fitted and no llama-server is spawned.
 * `--local` ignores it for one run; `basi-cli api clear` forgets it. */
static bool api_ignore_saved = false;                  /* --local */

static void save_default_api(const char *provider, const char *model) {
    if (!provider || !*provider || !model || !*model) return;
    char dir[512]; default_model_dir(dir, sizeof dir);
    if (mkdir(dir, 0755) != 0 && errno == ENOENT) {
        char *slash = strrchr(dir, '/');
        if (slash) { *slash = '\0'; mkdir(dir, 0755); *slash = '/'; mkdir(dir, 0755); }
    }
    char file[600]; snprintf(file, sizeof file, "%s/default-api", dir);
    FILE *f = fopen(file, "w");
    if (!f) return;
    /* The KEY is never written here — it stays in the environment, where a config
       file that gets copied, backed up or committed cannot leak it. */
    fprintf(f, "provider=%s\nmodel=%s\n", provider, model);
    fclose(f);
}

/* Bounded copy, not snprintf("%s"): the source is a whole config line and the
 * destinations are small fixed fields, which -Wformat-truncation rightly flags. */
static void copy_bounded(char *dst, size_t n, const char *src) {
    if (!n) return;
    size_t l = strlen(src);
    if (l >= n) l = n - 1;
    memcpy(dst, src, l);
    dst[l] = '\0';
}

static bool load_default_api(char *prov, size_t np, char *model, size_t nm) {
    char dir[512]; default_model_dir(dir, sizeof dir);
    char file[600]; snprintf(file, sizeof file, "%s/default-api", dir);
    FILE *f = fopen(file, "r");
    if (!f) return false;
    prov[0] = '\0'; model[0] = '\0';
    char line[1100];
    while (fgets(line, sizeof line, f)) {
        size_t l = strlen(line);
        while (l && (line[l-1] == '\n' || line[l-1] == '\r')) line[--l] = '\0';
        if (strncmp(line, "provider=", 9) == 0)   copy_bounded(prov,  np, line + 9);
        else if (strncmp(line, "model=", 6) == 0) copy_bounded(model, nm, line + 6);
    }
    fclose(f);
    return prov[0] && model[0];
}

static bool clear_default_api(void) {
    char dir[512]; default_model_dir(dir, sizeof dir);
    char file[600]; snprintf(file, sizeof file, "%s/default-api", dir);
    return unlink(file) == 0;
}

/* ── Hosted (remote) OpenAI-compatible endpoints ─────────────────────────────
 * BASI already talks to llama-server over /v1/chat/completions, so pointing it at
 * a hosted provider is a URL + a bearer token + an explicit model id. This table
 * is a convenience only: `--api https://host/v1` works for anything not listed.
 * No model defaults — a wrong model id fails as an opaque provider 404, so the id
 * is always the caller's to state. */
typedef struct {
    const char *name;
    const char *base_url;
    const char *key_env;      /* provider's conventional key variable */
    const char *model_hint;   /* shown when no model id was given */
} ApiProvider;

static const ApiProvider API_PROVIDERS[] = {
    { "fireworks",  "https://api.fireworks.ai/inference/v1", "FIREWORKS_API_KEY",
      "accounts/fireworks/models/kimi-k3" },
    { "openai",     "https://api.openai.com/v1",             "OPENAI_API_KEY",     "gpt-4.1" },
    { "openrouter", "https://openrouter.ai/api/v1",          "OPENROUTER_API_KEY", "openai/gpt-4.1" },
    { "together",   "https://api.together.xyz/v1",           "TOGETHER_API_KEY",
      "moonshotai/Kimi-K2-Instruct" },
    { "groq",       "https://api.groq.com/openai/v1",        "GROQ_API_KEY",       "llama-3.3-70b-versatile" },
    { "deepseek",   "https://api.deepseek.com/v1",           "DEEPSEEK_API_KEY",   "deepseek-chat" },
    { "mistral",    "https://api.mistral.ai/v1",             "MISTRAL_API_KEY",    "mistral-large-latest" },
    { "cerebras",   "https://api.cerebras.ai/v1",            "CEREBRAS_API_KEY",   "llama-3.3-70b" },
};
static const int N_API_PROVIDERS = (int) (sizeof API_PROVIDERS / sizeof API_PROVIDERS[0]);

static const ApiProvider *api_provider_by_name(const char *n) {
    if (!n) return NULL;
    for (int i = 0; i < N_API_PROVIDERS; i++)
        if (strcasecmp(n, API_PROVIDERS[i].name) == 0) return &API_PROVIDERS[i];
    return NULL;
}

/* BASI_API_KEY is the generic override; otherwise the provider's own conventional
 * variable, which is what its docs tell you to export. NULL when neither is set. */
static const char *api_key_for(const ApiProvider *pv) {
    const char *key = getenv("BASI_API_KEY");
    if ((!key || !*key) && pv) key = getenv(pv->key_env);
    return (key && *key) ? key : NULL;
}

static void api_list_providers(FILE *f) {
    fprintf(f, "  known providers:");
    for (int i = 0; i < N_API_PROVIDERS; i++) fprintf(f, " %s", API_PROVIDERS[i].name);
    fprintf(f, "\n  (or pass a full base URL, e.g. --api https://my-host/v1)\n");
}

/* Configure srvchat's remote endpoint from --api/--api-model plus the environment.
 * Precedence, highest first: CLI flag, BASI_API_* , the provider's own key var.
 *
 * Returns 1 when a remote is now active, 0 when none was requested, -1 on a
 * request that could not be satisfied (already reported to stderr). */
/* Nonzero once the active remote came from the saved default rather than this
 * command line — so the banner can say so instead of looking like magic. */
static bool api_from_saved_default = false;

static int api_setup_remote(const char *cli_api, const char *cli_api_model) {
    static char saved_prov[128], saved_model[512];
    bool have_saved = !api_ignore_saved &&
                      load_default_api(saved_prov, sizeof saved_prov,
                                       saved_model, sizeof saved_model);

    const char *sel = cli_api;
    if (!sel || !*sel) sel = getenv("BASI_API");
    const char *base_env = getenv("BASI_API_BASE");
    if ((!sel || !*sel) && base_env && *base_env) sel = base_env;
    if ((!sel || !*sel) && have_saved) {                /* the persisted choice */
        sel = saved_prov;
        api_from_saved_default = true;
    }
    if (!sel || !*sel) return 0;                       /* no remote requested */

    const ApiProvider *pv = api_provider_by_name(sel);
    const char *base = NULL;
    if (pv)                                       base = pv->base_url;
    else if (strncmp(sel, "http://", 7) == 0 ||
             strncmp(sel, "https://", 8) == 0)    base = sel;
    else {
        fprintf(stderr, "\033[1;31mError: unknown API provider '%s'.\033[0m\n", sel);
        api_list_providers(stderr);
        return -1;
    }
    if (base_env && *base_env) base = base_env;        /* explicit base always wins */

    const char *model = cli_api_model;
    if (!model || !*model) model = getenv("BASI_API_MODEL");
    /* A saved model only applies to the provider it was saved for — reusing one
       provider's model id against another endpoint would 404 at the first turn. */
    if ((!model || !*model) && have_saved && strcmp(sel, saved_prov) == 0)
        model = saved_model;
    if (!model || !*model) {
        fprintf(stderr, "\033[1;31mError: --api %s needs a model id.\033[0m\n", sel);
        fprintf(stderr, "  Pass --api-model <id> or set BASI_API_MODEL.\n");
        if (pv && pv->model_hint)
            fprintf(stderr, "  For %s that looks like: --api-model %s\n", pv->name, pv->model_hint);
        return -1;
    }

    const char *key = api_key_for(pv);
    if (!key) {
        fprintf(stderr, "\033[1;31mError: no API key in the environment.\033[0m\n");
        if (pv) fprintf(stderr, "  export %s=...   (or BASI_API_KEY=...)\n", pv->key_env);
        else    fprintf(stderr, "  export BASI_API_KEY=...\n");
        return -1;
    }

    if (srvchat_set_remote(base, key, model) != 0) {
        fprintf(stderr, "\033[1;31mError: could not configure the API endpoint (base='%s').\033[0m\n", base);
        return -1;
    }
    /* An explicit --api on the command line is a deliberate choice, so remember
       it — the same rule the model picker follows. Env vars and the saved default
       itself are NOT persisted: BASI_API is for scoping one shell, and rewriting
       the file from itself would just churn it. */
    if (cli_api && *cli_api) save_default_api(sel, model);
    return 1;
}

/* The /model picker's hosted tab. Fireworks only: it is the provider this box
 * runs, and its GET /models reports context length and tool/vision support per
 * model. Base URL and key resolve exactly as `--api fireworks` would, so the tab
 * lists what a pick will actually call. The in-use model — env first, then the
 * saved default, the order api_setup_remote reads them — opens the tab on it. */
static const PickerRemote *picker_remote_tab(void) {
    static PickerRemote tab;
    static char cur[512];
    const ApiProvider *pv = api_provider_by_name("fireworks");
    const char *base = getenv("BASI_API_BASE");
    const char *env_api = getenv("BASI_API"), *env_model = getenv("BASI_API_MODEL");
    char prov[128];

    cur[0] = '\0';
    if (env_api && *env_api) {
        if (strcasecmp(env_api, pv->name) == 0 && env_model && *env_model)
            copy_bounded(cur, sizeof cur, env_model);
    } else if (!api_ignore_saved && load_default_api(prov, sizeof prov, cur, sizeof cur)) {
        if (strcasecmp(prov, pv->name) != 0) cur[0] = '\0';
    } else {
        cur[0] = '\0';
    }
    tab = (PickerRemote){ "FIREWORKS AI", pv->name, (base && *base) ? base : pv->base_url,
                          api_key_for(pv), pv->key_env, cur[0] ? cur : NULL };
    return &tab;
}

/* ── CLI argument parsing ──────────────────────────────────────────── */

typedef struct {
    const char *model_path;
    int         n_gpu_layers;
    bool        ngl_set;            /* was -ngl passed explicitly? */
    const char *deepsearch_q;       /* --deepsearch: run deep research and exit */
    const char *prompt;             /* -p/--prompt: run one agent turn and exit */
    bool        no_tools;           /* --no-tools: flat completion, no tool loop */
    const char *system_override;    /* -s/--system: system prompt for --no-tools */
    int         cli_ctx;            /* -c/--ctx: context size (0 = default) */
    float       cli_temp;           /* -t/--temp: sampling temp (<0 = default) */
    int         cli_top_k;          /* --top-k: 0 = disabled */
    float       cli_top_p;          /* --top-p: 1.0 = disabled */
    uint32_t    cli_seed;           /* --seed: RNG seed for sampling */
    bool        bypass;             /* --yolo/--bypass: auto-approve all tool actions */
    const char *resume_path;        /* --resume: reload this session file, skip picker */
    const char *tool_subset;        /* --tools a,b,c: hard-scope the active tool set (factory phase) */
    bool        pick;               /* --pick: force the model picker (used by /model) */
    const char *api;                /* --api <provider|base-url>: hosted endpoint, no local server */
    const char *api_model;          /* --api-model <id>: the model id to send to that endpoint */
    const char *mcp_config;         /* --mcp-config <file>: extra MCP server config, applied last */
    bool        no_mcp;             /* --no-mcp: skip MCP entirely for this run */
    const char *ple;                /* --ple <file|none>: per-layer-embedding table (NULL = auto) */
    bool        want_exit;          /* -h/--help: caller should return exit_code */
    int         exit_code;
} Cli;

static Cli parse_args(int argc, char **argv) {
    Cli c = {
        .model_path = NULL, .n_gpu_layers = 99, .ngl_set = false,
        .deepsearch_q = NULL, .prompt = NULL, .no_tools = false,
        .system_override = NULL, .cli_ctx = 0, .cli_temp = -1.0f,
        .cli_top_k = 0, .cli_top_p = 1.0f,
        .cli_seed = BASI_DEFAULT_SEED, .bypass = false, .resume_path = NULL,
        .pick = false, .api = NULL, .api_model = NULL,
        .mcp_config = NULL, .no_mcp = false,
        .want_exit = false, .exit_code = 0,
    };
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) {
            c.model_path = argv[++i];
        } else if ((strcmp(argv[i], "-ngl") == 0 || strcmp(argv[i], "--ngl") == 0)
                   && i + 1 < argc) {
            c.n_gpu_layers = atoi(argv[++i]);  /* 0 = CPU only */
            c.ngl_set = true;
        } else if ((strcmp(argv[i], "-c") == 0 || strcmp(argv[i], "--ctx") == 0)
                   && i + 1 < argc) {
            c.cli_ctx = atoi(argv[++i]);
        } else if ((strcmp(argv[i], "-t") == 0 || strcmp(argv[i], "--temp") == 0)
                   && i + 1 < argc) {
            c.cli_temp = (float)atof(argv[++i]);
        } else if ((strcmp(argv[i], "-k") == 0 || strcmp(argv[i], "--top-k") == 0)
                   && i + 1 < argc) {
            c.cli_top_k = atoi(argv[++i]);          /* 0 = disabled */
        } else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) {
            c.cli_top_p = (float)atof(argv[++i]);   /* 1.0 = disabled */
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            c.cli_seed = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "-d") == 0 || strcmp(argv[i], "--debug") == 0) {
            debug_mode = true;
        } else if ((strcmp(argv[i], "--deepsearch") == 0 || strcmp(argv[i], "-ds") == 0)
                   && i + 1 < argc) {
            c.deepsearch_q = argv[++i];
        } else if ((strcmp(argv[i], "-p") == 0 || strcmp(argv[i], "--prompt") == 0
                    || strcmp(argv[i], "--print") == 0) && i + 1 < argc) {
            c.prompt = argv[++i];
        } else if (strcmp(argv[i], "--no-tools") == 0) {
            c.no_tools = true;
        } else if (strcmp(argv[i], "--yolo") == 0 || strcmp(argv[i], "--bypass") == 0) {
            c.bypass = true;
        } else if (strcmp(argv[i], "--resume") == 0 && i + 1 < argc) {
            c.resume_path = argv[++i];
        } else if (strcmp(argv[i], "--tools") == 0) {
            /* --tools TAKES A LIST, and used to consume the next argv whatever it
               was. `basi --tools --yolo -p '...'` therefore scoped the session to a
               tool named "--yolo" — which matches nothing — and swallowed --yolo on
               the way: a fully autonomous agent with zero tools, announced in the
               same colour as every other startup line. It cost a whole run before
               anyone noticed. A flag is never a tool name. */
            if (i + 1 >= argc || argv[i + 1][0] == '-') {
                fprintf(stderr, "basi: --tools takes a comma-separated tool list "
                                "(e.g. --tools read,edit,bash)");
                if (i + 1 < argc) fprintf(stderr, ", not the flag %s", argv[i + 1]);
                fprintf(stderr, "\n");
                c.want_exit = true; c.exit_code = 2;
                return c;
            }
            c.tool_subset = argv[++i];   /* factory: hard-scope this phase's tools */
        } else if (strcmp(argv[i], "--pick") == 0) {
            c.pick = true;
        } else if (strcmp(argv[i], "--api") == 0 && i + 1 < argc) {
            c.api = argv[++i];         /* provider name, or a full base URL */
        } else if (strcmp(argv[i], "--api-model") == 0 && i + 1 < argc) {
            c.api_model = argv[++i];
        } else if (strcmp(argv[i], "--mcp-config") == 0 && i + 1 < argc) {
            c.mcp_config = argv[++i];
        } else if (strcmp(argv[i], "--no-mcp") == 0) {
            c.no_mcp = true;
        } else if (strcmp(argv[i], "--no-sandbox") == 0) {
            /* handled by sandbox_maybe_reexec() before parsing */
        } else if (strcmp(argv[i], "--allow") == 0 && i + 1 < argc) {
            i++;                           /* ditto: an extra writable path */
        } else if (strcmp(argv[i], "--local") == 0) {
            api_ignore_saved = true;    /* ignore a saved API default this run */
        } else if (strcmp(argv[i], "--think-budget") == 0 && i + 1 < argc) {
            basi_srv_think_budget = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--ple") == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            c.ple = strcmp(v, "none") == 0 ? "" : v;   /* "" = never attach one */
        } else if ((strcmp(argv[i], "-s") == 0 || strcmp(argv[i], "--system") == 0)
                   && i + 1 < argc) {
            c.system_override = argv[++i];
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            printf("BASI-CLI - AI Chat Interface\n\n"
                   "Usage:\n"
                   "  basi-cli -m <model.gguf> [-ngl <n>] [-d]          interactive session\n"
                   "  basi-cli -m <model.gguf> -p \"<prompt>\"             one-shot agent turn, prints + exits\n"
                   "  basi-cli -m <model.gguf> -p \"<prompt>\" --no-tools  one-shot flat completion (no tools)\n"
                   "  basi-cli -m <model.gguf> --deepsearch \"<question>\" one-shot deep research, prints + exits\n\n"
                   "  -m              Path to GGUF model file\n"
                   "  -ngl, --ngl     Number of model layers to offload to GPU (default: 99).\n"
                   "                  Use 0 to run entirely on CPU.\n"
                   "  -c, --ctx       Context size in tokens (default: 32768)\n"
                   "  -t, --temp      Sampling temperature (default: 0.4; 0 = greedy)\n"
                   "  -k, --top-k     Top-k sampling (default: 0 = disabled). Also BASI_TOP_K.\n"
                   "  --top-p         Top-p / nucleus sampling (default: 1.0 = disabled). Also BASI_TOP_P.\n"
                   "                  BASI_MIN_P sets min-p (default 0.05); BASI_REPEAT_PENALTY the\n"
                   "                  repetition penalty (1.0 = off). Check your model card: Qwen3.8\n"
                   "                  thinking mode asks for temp 1.0, top_p 0.95, top_k 20, min_p 0,\n"
                   "                  repetition_penalty 1.0 — BASI's defaults match none of those.\n"
                   "  --seed          RNG seed for sampling (default: random). Fix it for\n"
                   "                  reproducible output.\n"
                   "  -p, --prompt    Run a single prompt non-interactively (with tools), then exit\n"
                   "  --no-tools      With -p: one flat completion, no tool loop, no tool system prompt.\n"
                   "                  Prints only the completion to stdout (clean for scripting/data-gen).\n"
                   "  -s, --system    With --no-tools: system prompt to use (default: a minimal\n"
                   "                  \"helpful assistant\" prompt). Pass \"\" for a pure completion.\n"
                   "  --yolo, --bypass  Auto-approve ALL tool actions (bash/edit/scaffold) without\n"
                   "                  prompting. Required for -p runs that use tools (a non-interactive\n"
                   "                  approval prompt is auto-denied otherwise). Dangerous: only on\n"
                   "                  code/dirs you trust.\n"
                   "  --deepsearch    Run multi-round deep research (web + KB) non-interactively, then exit\n"
                   "  --resume <file> Reload a session file and skip the picker (used by /model)\n"
                   "  --api <who>     Use a hosted OpenAI-compatible API instead of a local\n"
                   "                  llama-server. <who> is a provider name or a full base URL.\n"
                   "                  Needs --api-model; reads the key from the environment.\n"
                   "  --api-model <id>  Model id to send to that endpoint.\n"
                   "                  An explicit --api is REMEMBERED: later launches use it with\n"
                   "                  no flags. `--local` ignores it for one run; `basi-cli api clear`\n"
                   "                  forgets it; `basi-cli api` shows it.\n"
                   "  --local         Ignore the saved API default and use a local GGUF this run\n"
                   "  --ple <file>    Per-layer-embedding table for llama-server (Qwen4's n-gram\n"
                   "                  table). Found automatically beside a split model that lacks\n"
                   "                  its last part; `--ple none` turns that off. Stays on the SSD.\n"
                   "  --think-budget N  Cap each response's reasoning at N tokens (local server).\n"
                   "                  When it runs out, the model is told to answer from what it has.\n"
                   "                  Also BASI_THINK_BUDGET; BASI_THINK_BUDGET_MSG sets the cue.\n"
                   "  --allow <dir>   Let the agent write to <dir> too this run (also: .basi/sandbox,\n"
                   "                  one '<path> [rw|ro]' per line)\n"
                   "  --no-sandbox    Let the agent write anywhere you can (BASI_SANDBOX=0 does the same)\n"
                   "  --mcp-config <f>  Extra MCP server config file, applied after the standard\n"
                   "                  ones (~/.config/basi-cli/mcp.json, ./.basi/mcp.json, ./.mcp.json)\n"
                   "  --no-mcp        Do not connect to any MCP server this run\n"
                   "  -d              Debug mode (verbose tool output)\n"
                   "  -h              Show this help\n\n"
                   "Sandbox: the agent can WRITE only to this project, /tmp, ~/.cache and BASI's\n"
                   "  own config/data, and cannot READ secrets (~/.ssh, ~/.claude, browser\n"
                   "  profiles, ...). Needs bubblewrap. --allow / .basi/sandbox add paths.\n\n"
                   "Local telemetry: BASI records per-turn outcomes, rounds, tokens and tool\n"
                   "  call/failure counts (never prompts or output) to ~/.local/share/basi-cli/\n"
                   "  telemetry.jsonl. It never leaves this machine. `basi-cli telemetry off`\n"
                   "  stops it, BASI_TELEMETRY=0 skips one run, `basi-cli telemetry` shows status.\n\n"
                   "Lessons: `basi-cli sleep` proposes lessons from this project's past chats;\n"
                   "  `basi-cli sleep review` accepts them into .basi/lessons.md, which BASI loads\n"
                   "  at startup (BASI_LESSONS=0 skips it).\n\n"
                   "Model selection:\n"
                   "  With no -m, BASI uses the saved default (set by the first-run picker or\n"
                   "  the in-chat /model command), then $BASI_MODEL, then the picker. So after\n"
                   "  you pick once, later launches go straight to chat; /model switches later.\n"
                   "  In the picker, Tab switches between local GGUFs and Fireworks' hosted\n"
                   "  models (listed live; needs FIREWORKS_API_KEY). Either choice is remembered.\n\n"
                   "Hosted APIs (--api):\n"
                   "  No GGUF, no VRAM fit, no spawned server — BASI is a plain HTTP client.\n"
                   "  Providers: fireworks openai openrouter together groq deepseek mistral cerebras\n"
                   "  Example:\n"
                   "    export FIREWORKS_API_KEY=...\n"
                   "    basi --api fireworks --api-model accounts/fireworks/models/kimi-k3\n"
                   "  Only the CHAT model moves; embeddings (RAG/compaction) stay local.\n\n"
                   "MCP (Model Context Protocol):\n"
                   "  Servers declared in mcp.json are connected at startup and their tools are\n"
                   "  advertised to the model as mcp__<server>__<tool>, gated by the same y/n/a\n"
                   "  approval prompt as bash. `/mcp` shows status; `/mcp tools` lists them.\n"
                   "  Both transports are supported: stdio (\"command\"/\"args\") and Streamable\n"
                   "  HTTP (\"url\"/\"headers\"). ${VAR} in any value expands from the environment.\n\n"
                   "Environment:\n"
                   "  BASI_MODEL             Fallback model path if -m and no saved default\n"
                   "  BASI_API               Same as --api (provider name or base URL)\n"
                   "  BASI_API_MODEL         Same as --api-model\n"
                   "  BASI_API_BASE          Override the base URL for the selected provider\n"
                   "  BASI_API_KEY           Bearer token; else the provider's own var\n"
                   "                         (FIREWORKS_API_KEY, OPENAI_API_KEY, …)\n"
                   "  BASI_API_CTX           Context budget for --api (default 131072).\n"
                   "                         Set it to the model's real window, e.g. 1000000.\n"
                   "  BASI_API_EXTRA_JSON    JSON object merged into every request body, for\n"
                   "                         provider-specific knobs, e.g. '{\"top_k\":40}'\n"
                   "  BASI_API_PRICE_IN      USD per 1M prompt tokens   \\  from your provider's\n"
                   "  BASI_API_PRICE_OUT     USD per 1M output tokens    | pricing page; enables\n"
                   "  BASI_API_PRICE_CACHED  USD per 1M cached prompt    /  cost in /cost and\n"
                   "                         tokens (default: same as _IN)  the per-turn line\n"
                   "  SEARXNG_INSTANCE       SearXNG base URL web_search queries\n"
                   "                         (default http://localhost:8888)\n"
                   "  SEARXNG_HOME           Local SearXNG checkout to auto-start; otherwise\n"
                   "                         ~/searxng, ~/Documentos/searxng, ~/Documents/searxng\n"
                   "  BASI_NO_SEARXNG=1      Never auto-start SearXNG (probing still happens, so\n"
                   "                         a dead backend is still reported rather than silent)\n"
                   "  BRAVE_API_KEY          Hosted search fallback when no SearXNG answers.\n"
                   "                         With neither, web_search is withdrawn from the tool\n"
                   "                         set for the run and the model is told it has none.\n"
                   "  BASI_MCP=0             Disable MCP (same as --no-mcp)\n"
                   "  BASI_MCP_CONFIG        Extra MCP config file (same as --mcp-config)\n"
                   "  BASI_MCP_PROBE_MS      Era-probe/handshake timeout per server (default 5000)\n"
                   "  BASI_MCP_TIMEOUT_MS    Per-request timeout for MCP calls (default 60000)\n"
                   "  BASI_MCP_DEBUG=1       Keep each stdio server's stderr in /tmp/basi-mcp-<name>.log\n"
                   "  BASI_DEEPSEARCH_ROUNDS Max deep-research rounds (default 5)\n"
                   "  BASI_DEEPSEARCH_CTX    Deep-research context size (default 32768; lower for\n"
                   "                         interactive /deepsearch on a single GPU)\n\n");
            c.want_exit = true;
            c.exit_code = 0;
            return c;
        }
    }
    return c;
}

/* ── System prompt assembly ────────────────────────────────────────── */
/* Fill `buf` (size `sz`) with the base prompt plus a static <env> identity
 * block, the scaffold template index, and (if present) a bounded slice of
 * ./BASI.md project memory. */
static void build_system_prompt(char *buf, size_t sz, bool native_tools,
                                const char *model_path) {
    snprintf(buf, sz, "%s",
             native_tools ? SYSTEM_PROMPT_NATIVE : SYSTEM_PROMPT_FMT);
    /* Environment + identity block: grounds the model in where it is running,
     * what OS, whether this is a git repo, and which model it is — removing a
     * whole class of wrong path/command/self-identity guesses. Cheap, static,
     * built once at session start. */
    {
        char cwd[PATH_MAX];
        if (!getcwd(cwd, sizeof(cwd))) snprintf(cwd, sizeof(cwd), "(unknown)");
        struct utsname uts;
        const char *osname = (uname(&uts) == 0) ? uts.sysname  : "unknown";
        const char *osrel  = (uname(&uts) == 0) ? uts.release  : "";
        const char *mname = "(local model)";
        if (model_path && *model_path) {
            const char *slash = strrchr(model_path, '/');
            mname = slash ? slash + 1 : model_path;
        }
        size_t cur_len = strlen(buf);
        snprintf(buf + cur_len, sz - cur_len,
            "\n\n<env>\n"
            "You are powered by a locally-run model loaded from: %s\n"
            "Working directory: %s\n"
            "Every tool (bash, read, edit, grep, …) ALREADY runs in this working "
            "directory. Use paths relative to it (e.g. `foo.c`, not an absolute "
            "path) and do NOT `cd` to another directory — you are already where "
            "you need to be.\n"
            "Platform: %s %s\n"
            "Is a git repo: %s\n"
            "</env>\n",
            mname, cwd, osname, osrel,
            access(".git", F_OK) == 0 ? "yes" : "no");
    }
    {
        char *templates_idx = build_templates_index();
        size_t cur_len = strlen(buf);
        snprintf(buf + cur_len, sz - cur_len,
            "\n\nAVAILABLE TEMPLATES (use the scaffold tool):\n%s", templates_idx);
        free(templates_idx);
    }
    /* Project memory: append ./BASI.md if present. Context for the model,
     * not enforcement — tools and rules above take precedence. */
    {
        FILE *bf = fopen("BASI.md", "r");
        if (bf) {
            fseek(bf, 0, SEEK_END);
            long fsize = ftell(bf);
            fseek(bf, 0, SEEK_SET);
            if (fsize > 0) {
                size_t cur_len = strlen(buf);
                size_t avail = sz - cur_len - 1;
                const char *header =
                    "\n\nPROJECT MEMORY (from ./BASI.md — facts and conventions for this codebase; tools and rules above take precedence):\n";
                size_t hlen = strlen(header);
                if (avail > hlen + 200) {
                    memcpy(buf + cur_len, header, hlen);
                    cur_len += hlen;
                    avail -= hlen;
                    size_t cap = 4000;  /* ~1000 tokens; small models tune out beyond this */
                    size_t to_read = (size_t)fsize < cap ? (size_t)fsize : cap;
                    if (to_read > avail - 1) to_read = avail - 1;
                    size_t nread = fread(buf + cur_len, 1, to_read, bf);
                    buf[cur_len + nread] = '\0';
                    printf("\033[90m[Loaded ./BASI.md (%zu bytes%s)]\033[0m\n",
                           nread, (size_t)fsize > nread ? ", truncated" : "");
                    fflush(stdout);
                }
            }
            fclose(bf);
        }
    }
    /* Reviewed lessons from `basi-cli sleep`: only what the user accepted.
     * The <!-- source --> tags are for the user, not the model — stripped. */
    if (!getenv("BASI_LESSONS") || strcmp(getenv("BASI_LESSONS"), "0") != 0) {
        size_t n = 0;
        char *raw = read_file_all(".basi/lessons.md", &n);
        if (raw && n > 0) {
            StringBuf lb; sb_init(&lb);
            int lessons = 0;
            for (char *line = strtok(raw, "\n"); line; line = strtok(NULL, "\n")) {
                if (line[0] == '#' || strncmp(line, "- ", 2) != 0) {
                    if (strncmp(line, "## ", 3) == 0) { sb_append_str(&lb, line); sb_append_char(&lb, '\n'); }
                    continue;
                }
                char *c = strstr(line, "<!--");
                if (c) { while (c > line && c[-1] == ' ') c--; *c = '\0'; }
                sb_append_str(&lb, line); sb_append_char(&lb, '\n');
                lessons++;
            }
            char *text = sb_to_str(&lb);
            size_t cur_len = strlen(buf);
            const char *header =
                "\n\nLESSONS FROM EARLIER SESSIONS IN THIS PROJECT (reviewed and accepted by the user; "
                "tools and rules above take precedence):\n";
            size_t cap = 3000, tl = strlen(text);
            if (lessons > 0 && sz - cur_len > strlen(header) + 200) {
                size_t room = sz - cur_len - strlen(header) - 1;
                if (tl > cap) tl = cap;
                if (tl > room) tl = room;
                memcpy(buf + cur_len, header, strlen(header));
                memcpy(buf + cur_len + strlen(header), text, tl);
                buf[cur_len + strlen(header) + tl] = '\0';
                printf("\033[90m[Loaded .basi/lessons.md (%d lesson%s%s) — BASI_LESSONS=0 to skip]\033[0m\n",
                       lessons, lessons == 1 ? "" : "s", strlen(text) > tl ? ", truncated" : "");
                fflush(stdout);
            }
            free(text);
        }
        free(raw);
    }
}

/* ── Conversation message append ───────────────────────────────────── */
/* Grow the message array as needed, store the (literal) role + a strdup'd copy
 * of the content, and mirror non-system turns into the session file. Backs the
 * ADD_MESSAGE macro in main() and is called directly by the extracted REPL
 * helpers (which hold the state by pointer). */
static void repl_add_message(BasiMsg **messages,
                             size_t *msg_count, size_t *msg_cap,
                             FILE *session_fp,
                             const char *role, const char *content) {
    if (*msg_count >= *msg_cap) {
        *msg_cap = *msg_cap ? *msg_cap * 2 : 16;
        *messages = realloc(*messages, *msg_cap * sizeof(BasiMsg));
    }
    (*messages)[*msg_count].role    = role;
    (*messages)[*msg_count].content = strdup(content);
    if (session_fp && strcmp(role, "system") != 0)
        session_write_record(session_fp, role, content);
    (*msg_count)++;
}

/* ── Context-window occupancy tracking ─────────────────────────────────
 * The EXACT number of KV cells currently filled for the conversation
 * sequence. With llama.cpp we own the cache, so this is ground truth — not
 * the chars/4 estimate a provider-API harness is forced to use. Returns 0
 * when the cache is empty (seq_pos_max returns -1 before the first decode).
 * This measures live context OCCUPANCY (what decides the context limit),
 * which is distinct from the cumulative session token counts /cost reports
 * (those measure throughput across the whole session). */
/* The server holds the KV, not us — so we track the server's prompt token count
   (from the /v1/chat/completions `usage`, set by generate_chat) and its context
   size (set at spawn). The ctx meter / compaction trigger / "tokens remaining"
   hint all read these. */
static int basi_srv_ctx_used  = 0;
int basi_srv_ctx_total = 0;   /* not static: declared early for read_window_max_bytes() */

static int context_used_tokens(void) {
    return basi_srv_ctx_used;
}

/* ── Spend accounting (hosted APIs) ──────────────────────────────────────────
 * Cost = token counts × a price the USER declares. There is deliberately NO
 * built-in price table: provider prices change, vary per model, and differ by
 * region and tier — a stale hardcoded number would report a confident WRONG
 * figure, which is worse than reporting none. With no prices set, /cost shows
 * tokens and says how to turn them into money.
 *
 * Prices are USD per 1M tokens:
 *   BASI_API_PRICE_IN      prompt tokens that missed the provider's cache
 *   BASI_API_PRICE_OUT     completion tokens (reasoning tokens are inside these)
 *   BASI_API_PRICE_CACHED  prompt tokens served from that cache; defaults to
 *                          PRICE_IN, so an undeclared discount never UNDERSTATES
 *
 * Summing every turn's prompt_tokens is not double counting: a hosted API is
 * stateless, so each turn really does resend — and pay for — the whole
 * conversation. That is why cost grows quadratically over a long session, and
 * why the per-turn figure is worth seeing. */
static double price_in = 0, price_out = 0, price_cached = 0;
static bool   pricing_known = false;

static size_t session_cached_tokens = 0, session_reasoning_tokens = 0;
static double session_cost_usd = 0.0, last_turn_cost_usd = 0.0;

static void pricing_init(void) {
    const char *i = getenv("BASI_API_PRICE_IN");
    const char *o = getenv("BASI_API_PRICE_OUT");
    const char *c = getenv("BASI_API_PRICE_CACHED");
    bool have_in = (i && *i), have_out = (o && *o);
    if (have_in)  price_in  = atof(i);
    if (have_out) price_out = atof(o);
    price_cached = (c && *c) ? atof(c) : price_in;   /* no declared discount → full price */
    pricing_known = (have_in || have_out);
}

/* Enter hosted mode — from --api, the saved default, or the picker's hosted tab.
 * The rest of main treats model_path as "which model is this session running"
 * (display, session tag, system prompt), so it gets the remote id: /cost, the
 * banner and session files then name the model actually answering rather than a
 * stale local default. Returns that label; the caller assigns it to model_path. */
static const char *enter_hosted_mode(void) {
    static char api_label[256];
    snprintf(api_label, sizeof api_label, "%s", srvchat_remote_model());
    pricing_init();                         /* tokens → money, if prices declared */
    return api_label;
}

/* Bill one turn. prompt_tokens INCLUDES cached, so the two are priced apart
 * rather than summed. Returns this turn's cost (0 when no prices are declared). */
static double cost_add_turn(size_t prompt_tokens, size_t cached, size_t gen) {
    session_cached_tokens += cached;
    if (!pricing_known) return 0.0;
    if (cached > prompt_tokens) cached = prompt_tokens;   /* defensive: never negative fresh */
    size_t fresh = prompt_tokens - cached;
    double c = (fresh  / 1e6) * price_in
             + (cached / 1e6) * price_cached
             + (gen    / 1e6) * price_out;
    session_cost_usd  += c;
    last_turn_cost_usd = c;
    return c;
}

/* Money, at a readable precision for figures that are often sub-cent. */
static void fmt_usd(char *buf, size_t n, double usd) {
    if (usd >= 1.0)        snprintf(buf, n, "$%.2f", usd);
    else if (usd >= 0.01)  snprintf(buf, n, "$%.3f", usd);
    else                   snprintf(buf, n, "$%.5f", usd);
}

/* End-of-run accounting. Goes to stderr so --no-tools keeps stdout to the
 * completion alone (its contract for scripting), and is skipped entirely on a
 * local server, where none of this costs anything. */
static void print_session_spend(size_t prompt_tokens, size_t gen_tokens) {
    if (!srvchat_remote_active() || (!prompt_tokens && !gen_tokens)) return;
    fprintf(stderr, "\033[90m[usage] %zu in", prompt_tokens);
    if (session_cached_tokens)    fprintf(stderr, " (%zu cached)", session_cached_tokens);
    fprintf(stderr, " + %zu out", gen_tokens);
    if (session_reasoning_tokens) fprintf(stderr, " (%zu reasoning)", session_reasoning_tokens);
    fprintf(stderr, " = %zu tokens", prompt_tokens + gen_tokens);
    if (pricing_known) {
        char s[24]; fmt_usd(s, sizeof s, session_cost_usd);
        fprintf(stderr, "  \033[0m\033[1m%s\033[0m", s);
    } else {
        fprintf(stderr, "  \033[0m\033[90m(set BASI_API_PRICE_IN / BASI_API_PRICE_OUT "
                        "for cost)");
    }
    fprintf(stderr, "\033[0m\n");
}

/* Compact human token count: "830", "12.3k", "131k". */
static void fmt_token_count(char *buf, size_t n, int t) {
    if (t < 1000)        snprintf(buf, n, "%d", t);
    else if (t < 10000)  snprintf(buf, n, "%.1fk", t / 1000.0);
    else                 snprintf(buf, n, "%dk", (t + 500) / 1000);
}

/* Format a colour-graded "ctx 12.3k/32k 38%" gauge into `out`. The denominator is
 * basi_srv_ctx_total — the context the llama-server was launched with. Colour is
 * the at-a-glance warning: green < 70%, amber 70-89%, red >= 90%. Trailing reset
 * returns to the caller's dim style. */
static void format_context_meter(char *out, size_t n) {
    int used  = context_used_tokens();
    int total = basi_srv_ctx_total;
    int pct   = total > 0 ? (int)((100.0 * used) / total) : 0;
    char u[16], t[16];
    fmt_token_count(u, sizeof u, used);
    fmt_token_count(t, sizeof t, total);
    const char *col = pct >= 90 ? "\033[31m" : (pct >= 70 ? "\033[33m" : "\033[32m");
    snprintf(out, n, "%sctx %s/%s %d%%\033[90m", col, u, t, pct);
}

/* ── Sticky status bar ─────────────────────────────────────────────────
 * An opencode/Hermes-style bar pinned to the terminal's bottom row, always
 * visible — including while a generation streams above it. The mechanism is a
 * DECSTBM scroll region: we reserve the last physical row by confining all
 * normal output to rows 1..R-1, so newlines scroll only the region and row R
 * stays put. The bar is repainted (save-cursor → jump to row R → write →
 * restore-cursor) on demand, so it never disturbs the cursor of whatever is
 * printing above it.
 *
 * This is display-only and strictly opt-in to a real TTY: it never enables on a
 * pipe (the benchmarks) and fully tears the region down around any screen
 * takeover ($EDITOR), on exit (atexit), and on a terminating signal — leaving a
 * stranded scroll region is the one failure that outlives the process. */
static struct {
    bool   active;
    bool   suspended;          /* torn down for a shell-out, resume afterwards */
    bool   hooks_installed;    /* atexit + signal handlers registered once */
    int    rows, cols;
    char   model_tag[32];
} g_bar = {0};

static volatile sig_atomic_t g_bar_winch = 0;
static void statusbar_on_winch(int sig) { (void)sig; g_bar_winch = 1; }

static void statusbar_query_size(void) {
    struct winsize ws;
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_row > 0 && ws.ws_col > 0) {
        g_bar.rows = ws.ws_row;
        g_bar.cols = ws.ws_col;
    } else {
        g_bar.rows = 24;
        g_bar.cols = 80;
    }
}

/* Build the bar text: a dark background filled to the full width, with fields
 * appended in priority order (ctx meter first, model tag last) and dropped if
 * they would overflow — so a narrow terminal degrades gracefully instead of
 * wrapping (a wrap would push a phantom line and break the pinned layout). */
static void statusbar_compose(char *out, size_t outsz) {
    int cols = g_bar.cols > 0 ? g_bar.cols : 80;
    if (cols < 8)   cols = 8;
    if (cols > 400) cols = 400;
    const int budget = cols - 1;          /* leave the last column to avoid auto-wrap */

    char inner[512];
    size_t off = 0;
    int    vis = 1;                        /* the leading bg space below */
    bool   first = true;

    #define BAR_SEP() do { \
        if (!first && vis + 3 <= budget) { \
            off += snprintf(inner + off, sizeof inner - off, "\033[38;5;240m \xc2\xb7 "); \
            vis += 3; } \
        first = false; \
    } while (0)

    /* ctx meter — always shown, colour-graded like the footer */
    {
        int used  = context_used_tokens();
        int total = basi_srv_ctx_total;
        int pct   = total > 0 ? (int)((100.0 * used) / total) : 0;
        char u[16], t[16];
        fmt_token_count(u, sizeof u, used);
        fmt_token_count(t, sizeof t, total);
        const char *cc = pct >= 90 ? "\033[38;5;167m"
                       : (pct >= 70 ? "\033[38;5;179m" : "\033[38;5;71m");
        char plain[48];
        int vlen = snprintf(plain, sizeof plain, "ctx %d%% %s/%s", pct, u, t);
        if (vis + vlen <= budget) {
            off += snprintf(inner + off, sizeof inner - off,
                            "\033[38;5;245mctx %s%d%%\033[38;5;245m %s/%s", cc, pct, u, t);
            vis += vlen;
            first = false;
        }
    }

    /* permission mode — only when not the safe default (a standing reminder) */
    if (permission_mode != PERM_DEFAULT) {
        const char *nm = perm_mode_name(permission_mode);
        const char *cc = permission_mode == PERM_BYPASS ? "\033[1;38;5;203m"
                                                        : "\033[38;5;179m";
        int vlen = (int)strlen(nm);
        BAR_SEP();
        if (vis + vlen <= budget) {
            off += snprintf(inner + off, sizeof inner - off, "%s%s", cc, nm);
            vis += vlen;
        }
    }

    /* memory index size — only meaningful while retrieval is the active mode */
    if (compact_mode == COMPACT_RETRIEVE || compact_mode == COMPACT_HYBRID) {
        size_t mc = mem_count();
        if (mc > 0) {
            char plain[32];
            int vlen = snprintf(plain, sizeof plain, "mem %zu", mc);
            BAR_SEP();
            if (vis + vlen <= budget) {
                off += snprintf(inner + off, sizeof inner - off, "\033[38;5;108mmem %zu", mc);
                vis += vlen;
            }
        }
    }

    /* model tag — lowest priority, first to drop on a narrow terminal */
    if (g_bar.model_tag[0]) {
        int vlen = (int)strlen(g_bar.model_tag);
        BAR_SEP();
        if (vis + vlen <= budget) {
            off += snprintf(inner + off, sizeof inner - off,
                            "\033[38;5;110m%s", g_bar.model_tag);
            vis += vlen;
        }
    }
    #undef BAR_SEP

    /* assemble: bg, a leading space, the fields, padding to full width, reset */
    int pad = budget - vis;
    if (pad < 0) pad = 0;
    size_t o = 0;
    o += snprintf(out + o, outsz - o, "\033[48;5;236m ");
    if (o + off < outsz) { memcpy(out + o, inner, off); o += off; }
    while (pad-- > 0 && o + 8 < outsz) out[o++] = ' ';
    o += snprintf(out + o, outsz - o, "\033[0m");
    out[o] = '\0';
}

static void statusbar_draw(void) {
    if (!g_bar.active) return;
    if (g_bar_winch) {                     /* terminal resized: re-reserve the row */
        g_bar_winch = 0;
        statusbar_query_size();
        /* DECSTBM also homes the cursor to row 1, column 1. Unguarded, the DECSC
           below saved THAT position, so after any resize everything printed next
           overwrote the screen from the top. Save and restore around it. */
        printf("\0337\033[1;%dr\0338", g_bar.rows - 1);
    }
    char bar[1280];
    statusbar_compose(bar, sizeof bar);
    /* DECSC save → jump to status row → clear → write → DECRC restore. DECSC/DECRC
       also save/restore SGR, so a colour mid-stream above the bar is preserved. */
    printf("\0337\033[%d;1H\033[2K%s\0338", g_bar.rows, bar);
    fflush(stdout);
}

/* Reserve the bottom row and paint the bar. Shared by enable and resume. */
static void statusbar_setup_terminal(void) {
    if (!isatty(STDOUT_FILENO) || !isatty(STDIN_FILENO)) return;
    statusbar_query_size();
    if (g_bar.rows < 3) return;            /* too short to spare a row */
    /* Make a blank physical line at the bottom without clobbering content:
       go to the last row, print newline (scrolls everything up one), then set
       the scroll region and park the cursor at the bottom of it. */
    printf("\033[%d;1H\n", g_bar.rows);
    printf("\033[1;%dr", g_bar.rows - 1);
    printf("\033[%d;1H", g_bar.rows - 1);
    g_bar.active = true;
    statusbar_draw();
}

/* Async-signal-safe teardown for a terminating signal: reset the scroll region,
 * show the cursor, restore cooked mode, then re-raise to die normally. Without
 * this a kill (terminal closed, SIGTERM) would strand the scroll region. */
static void statusbar_on_fatal(int sig) {
    /* Closing the terminal window (SIGHUP) or a kill used to leave the spawned
       llama-server running: it sits in its own session (setsid), so nothing else
       reaches it, and it kept holding the model in VRAM after BASI was gone. */
    if (g_srv_pid > 0) kill(-g_srv_pid, SIGTERM);
    static const char reset[] = "\033[r\033[?25h\r\n";
    ssize_t w = write(STDOUT_FILENO, reset, sizeof reset - 1);
    (void)w;
    if (raw_mode_enabled) tcsetattr(STDIN_FILENO, TCSAFLUSH, &orig_termios);
    signal(sig, SIG_DFL);
    raise(sig);
}

static void statusbar_disable(void) {
    if (!g_bar.active) return;
    g_bar.active = false;
    printf("\033[r");                      /* reset scroll region to full screen */
    printf("\033[%d;1H\033[2K", g_bar.rows);
    fflush(stdout);
}

static void statusbar_atexit(void) { statusbar_disable(); }

static void statusbar_install_hooks(void) {
    if (g_bar.hooks_installed) return;
    g_bar.hooks_installed = true;
    atexit(statusbar_atexit);
    struct sigaction fa = {0};
    fa.sa_handler = statusbar_on_fatal;
    sigaction(SIGTERM, &fa, NULL);
    sigaction(SIGHUP,  &fa, NULL);
    sigaction(SIGQUIT, &fa, NULL);
    struct sigaction wa = {0};
    wa.sa_handler = statusbar_on_winch;
    wa.sa_flags   = SA_RESTART;
    sigaction(SIGWINCH, &wa, NULL);
}

static void statusbar_enable(const char *model_tag) {
    if (!isatty(STDOUT_FILENO) || !isatty(STDIN_FILENO)) return;
    snprintf(g_bar.model_tag, sizeof g_bar.model_tag, "%s", model_tag ? model_tag : "");
    statusbar_install_hooks();
    statusbar_setup_terminal();
}

/* Tear the region down for a full-screen shell-out ($EDITOR); statusbar_resume
 * re-reserves it afterward. Both no-op if the bar was never active. */
static void statusbar_suspend(void) {
    if (!g_bar.active) return;
    statusbar_disable();
    g_bar.suspended = true;
}
static void statusbar_resume(void) {
    if (!g_bar.suspended) return;
    g_bar.suspended = false;
    statusbar_setup_terminal();
}

/* Per-token hook from generate(): redraw every 8th call so the pinned ctx meter
 * climbs live during a long generation without repainting on every token. */
void statusbar_tick(void) {
    if (!g_bar.active) return;
    static unsigned n = 0;
    if ((++n & 7u) != 0u) return;
    statusbar_draw();
}

/* Recompute the slash-command dropdown for the current buffer and repaint it
 * below the input line (or close it). Placed here because it reads the status
 * bar's geometry (g_bar) to keep the menu above the reserved bottom row. */
static void editor_menu_update(FILE *out, const char *buf, size_t len, size_t cursor,
                               int promptw, bool suppress, SlashMenuState *menu,
                               int *midx, int *mn, int *msel) {
    size_t plen = 0;
    if (suppress || !slashmenu_active(buf, len, cursor, &plen)) {
        if (menu->open) slashmenu_close(out, menu, promptw, (int)cursor);
        return;
    }
    *mn = slashmenu_filter(buf + 1, plen, midx, 32);
    if (*mn == 0) {
        if (menu->open) slashmenu_close(out, menu, promptw, (int)cursor);
        return;
    }
    if (*msel >= *mn) *msel = *mn - 1;
    if (*msel < 0)    *msel = 0;

    /* A resize resets the terminal's scroll region to the full screen, but BASI
       re-reserves the bar row only on its next draw. Catch up first: otherwise the
       menu believes the last row is reserved, its scroll-to-fit newline scrolls
       nothing, and it parks the cursor rows above the prompt, where typing then
       overwrites old output. */
    if (g_bar.active && g_bar_winch) statusbar_draw();

    int row = slashmenu_cpr_row();
    if (row < 1) return;                 /* terminal without CPR: skip the menu */

    struct winsize ws;
    int rows = 24, cols = 80;
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_row > 0) {
        rows = ws.ws_row; cols = ws.ws_col;
    }
    int region_bottom = g_bar.active ? rows - 1 : rows;
    slashmenu_draw(out, menu, row, region_bottom, cols, midx, *mn, *msel,
                   promptw, (int)cursor);
}

/* Derive a short, lower-case model tag from the GGUF path: basename, drop the
 * .gguf suffix and a trailing quant tag (…-Q4_K_M / …-f16 / …-IQ4_XS). */
static void derive_model_tag(const char *path, char *out, size_t n) {
    if (!path || !*path) { out[0] = '\0'; return; }
    const char *base = strrchr(path, '/');
    base = base ? base + 1 : path;
    size_t len = strlen(base);
    if (len >= n) len = n - 1;             /* bounded copy: out is small (32B) */
    memcpy(out, base, len);
    out[len] = '\0';
    char *dot = strstr(out, ".gguf");
    if (dot) *dot = '\0';
    /* strip a trailing quant token (…-Q4_K_M / -Q6_K / -IQ4_XS / -f16 / -bf16),
       requiring a digit so a real suffix like "-base"/"-flash" is left alone. */
    char *dash = strrchr(out, '-');
    if (dash) {
        const char *s = dash + 1;
        bool is_quant =
            (s[0] == 'Q' && s[1] >= '0' && s[1] <= '9') ||
            (s[0] == 'I' && s[1] == 'Q' && s[2] >= '0' && s[2] <= '9') ||
            strcmp(s, "f16") == 0 || strcmp(s, "bf16") == 0 || strcmp(s, "f32") == 0;
        if (is_quant) *dash = '\0';
    }
    for (char *p = out; *p; p++)
        if (*p >= 'A' && *p <= 'Z') *p += 32;
}

/* ── Tool-activity display ─────────────────────────────────────────────
 * Render each tool call as a colour-graded bullet + tool name + its key
 * argument (the file/command/query — which the old flat "[Executing: read]"
 * never showed), with the outcome folded in as a dim indented sub-line.
 * Everything is display-only chrome; it never touches what the model sees. */

/* Display columns of a UTF-8 string: count bytes that aren't continuation
 * bytes (0x80–0xBF). Correct for the box-drawing glyphs and "·" used here,
 * which are multi-byte but one column wide. */
static size_t disp_width(const char *s) {
    size_t w = 0;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++)
        if ((*p & 0xC0) != 0x80) w++;
    return w;
}

/* Collapse whitespace runs to single spaces (trimming ends) and ellipsize to
 * `maxw` display columns, in place and UTF-8-safe. Turns a multi-line shell
 * command or a long path into one tidy argument fragment. */
static void tidy_arg(char *s, int maxw) {
    if (!s) return;
    char *w = s;
    bool prev_sp = false, started = false;
    for (char *r = s; *r; r++) {
        unsigned char c = (unsigned char)*r;
        if (c == '\n' || c == '\t' || c == '\r' || c == ' ') {
            if (!started || prev_sp) continue;   /* trim leading, collapse runs */
            *w++ = ' '; prev_sp = true;
        } else {
            *w++ = (char)c; prev_sp = false; started = true;
        }
    }
    while (w > s && w[-1] == ' ') w--;            /* trim trailing */
    *w = '\0';
    if (maxw <= 1) return;
    size_t cols = 0; char *p = s;
    while (*p) {
        if (((unsigned char)*p & 0xC0) != 0x80) {
            if ((int)cols >= maxw - 1) break;     /* leave a column for "…" */
            cols++;
        }
        p++;
    }
    if (*p) strcpy(p, "\xe2\x80\xa6");            /* … at the UTF-8 boundary */
}

/* Display-only extractor: copy the value of top-level string key "key" out of a
 * JSON argument blob into `out` (light unescaping). Not a general parser — just
 * enough to pull a path/command/query for the activity line. */
static bool json_str_field(const char *json, const char *key, char *out, size_t n) {
    if (!json || !key || n == 0) return false;
    char pat[64];
    int pl = snprintf(pat, sizeof pat, "\"%s\"", key);
    if (pl < 0 || (size_t)pl >= sizeof pat) return false;
    const char *p = strstr(json, pat);
    if (!p) return false;
    p += pl;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    if (*p != ':') return false;
    p++;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    if (*p != '"') return false;                  /* only string values */
    p++;
    size_t o = 0;
    while (*p && *p != '"' && o + 1 < n) {
        if (*p == '\\' && p[1]) {
            p++;
            char c = *p;
            if (c == 'n') c = '\n'; else if (c == 't') c = '\t';
            else if (c == 'r') c = '\r';
            out[o++] = c;
        } else {
            out[o++] = *p;
        }
        p++;
    }
    out[o] = '\0';
    return o > 0;
}

/* 256-colour bullet by tool category: blue = inspect, green = mutate,
 * amber = shell, teal = network, grey = other. */
static const char *tool_bullet_color(const char *tool) {
    if (!tool) return "\033[38;5;245m";
    if (!strcmp(tool,"read")||!strcmp(tool,"list")||!strcmp(tool,"ls")||
        !strcmp(tool,"grep")||!strcmp(tool,"search")||!strcmp(tool,"glob")||
        !strcmp(tool,"tree")||!strcmp(tool,"cat")||!strcmp(tool,"find"))
        return "\033[38;5;110m";
    if (!strcmp(tool,"edit")||!strcmp(tool,"write")||!strcmp(tool,"scaffold")||
        !strcmp(tool,"patch")||!strcmp(tool,"apply_patch")||!strcmp(tool,"plan_write"))
        return "\033[38;5;71m";
    if (!strcmp(tool,"bash")||!strcmp(tool,"shell")||!strcmp(tool,"run"))
        return "\033[38;5;179m";
    if (!strcmp(tool,"web")||!strcmp(tool,"web_search")||!strcmp(tool,"web_fetch")||
        !strcmp(tool,"deepsearch")||!strcmp(tool,"fetch")||!strcmp(tool,"search_web"))
        return "\033[38;5;108m";
    return "\033[38;5;245m";
}

/* Pull the single most relevant argument for `tool` from its JSON args. */
static void tool_display_arg(const char *tool, const char *args, char *out, size_t n) {
    out[0] = '\0';
    if (!args) return;
    const char *pref = "path";
    if (tool) {
        if (!strcmp(tool,"bash")||!strcmp(tool,"shell")||!strcmp(tool,"run")) pref = "command";
        else if (!strcmp(tool,"grep")||!strcmp(tool,"search")) pref = "pattern";
        else if (!strcmp(tool,"web")||!strcmp(tool,"web_search")||!strcmp(tool,"deepsearch")) pref = "query";
        else if (!strcmp(tool,"web_fetch")||!strcmp(tool,"fetch")) pref = "url";
    }
    if (json_str_field(args, pref, out, n) && out[0]) return;
    static const char *keys[] = {"path","file_path","file","command","cmd",
                                 "pattern","query","q","url","name","slug",NULL};
    for (int i = 0; keys[i]; i++)
        if (json_str_field(args, keys[i], out, n) && out[0]) return;
}

/* One-line summary of a tool result; returns true when it reads as an error
 * (so the caller can colour the sub-line red). */
static bool tool_result_summary(const char *result, char *out, size_t n) {
    if (!result || !*result) { snprintf(out, n, "(no output)"); return false; }
    bool err = (result[0] == 'E' || result[0] == 'e') &&
               strncmp(result + 1, "rror", 4) == 0;
    size_t first_len = strcspn(result, "\n");
    size_t lines = 0;
    for (const char *p = result; *p; p++) if (*p == '\n') lines++;
    if (result[strlen(result) - 1] != '\n') lines++;
    if (err || lines <= 1) {                      /* show the (first) line itself */
        size_t m = first_len < n - 1 ? first_len : n - 1;
        memcpy(out, result, m); out[m] = '\0';
        tidy_arg(out, 60);
        if (!err && !out[0]) snprintf(out, n, "ok");
        return err;
    }
    snprintf(out, n, "%zu lines", lines);
    return false;
}

/* Activity header: "● tool  arg" with a category-coloured bullet. Printed
 * immediately (before the tool runs) so a slow local model still shows life. */
static void print_tool_activity(const char *tool, const char *args) {
    char arg[256];
    tool_display_arg(tool, args, arg, sizeof arg);
    tidy_arg(arg, 60);
    printf("%s\xe2\x97\x8f\033[0m \033[38;5;252m%s\033[0m",
           tool_bullet_color(tool), tool ? tool : "?");
    if (arg[0]) printf("  \033[38;5;245m%s\033[0m", arg);
    printf("\n");
    fflush(stdout);
}

/* Same, for the legacy path where the call is a "tool args…" shell string:
 * first token is the tool (for the bullet colour), the rest is the argument. */
static void print_tool_activity_raw(const char *cmd) {
    if (!cmd) return;
    char tool[32]; size_t i = 0;
    while (cmd[i] && cmd[i] != ' ' && i + 1 < sizeof tool) { tool[i] = cmd[i]; i++; }
    tool[i] = '\0';
    const char *arg = cmd + i;
    while (*arg == ' ') arg++;
    char abuf[256];
    snprintf(abuf, sizeof abuf, "%s", arg);
    tidy_arg(abuf, 60);
    printf("%s\xe2\x97\x8f\033[0m \033[38;5;252m%s\033[0m",
           tool_bullet_color(tool), tool[0] ? tool : "?");
    if (abuf[0]) printf("  \033[38;5;245m%s\033[0m", abuf);
    printf("\n");
    fflush(stdout);
}

/* Result sub-line: "    └ <summary>" — dim by default, red on error, with a
 * "· trimmed Nk" note when the result was truncated before the model saw it. */
static void print_tool_result_line(const char *result, size_t dropped) {
    char summary[160];
    bool err = tool_result_summary(result, summary, sizeof summary);
    if (dropped) {
        size_t l = strlen(summary);
        char cbuf[24];
        if (dropped >= 1000) snprintf(cbuf, sizeof cbuf, "%zuk", (dropped + 500) / 1000);
        else                 snprintf(cbuf, sizeof cbuf, "%zu", dropped);
        snprintf(summary + l, sizeof summary - l, " \xc2\xb7 trimmed %s", cbuf);
    }
    printf("    \033[38;5;240m\xe2\x94\x94 \033[0m%s%s\033[0m\n",
           err ? "\033[38;5;167m" : "\033[38;5;240m", summary);
    fflush(stdout);
}

/* ── Startup banner ────────────────────────────────────────────────────
 * A compact rounded info box printed once the model + context are live, so it
 * can show the ACTUAL loaded context (post-OOM-retry) and GPU layer count.
 * Interactive TTY only — the load path already gates this off pipes/-p. */
static void banner_print_row(size_t inner, const char *text) {
    size_t k = 0; while (text[k] && text[k] != ' ') k++;   /* first token = label */
    size_t cw = 2 + disp_width(text);                      /* 2-space indent */
    size_t pad = inner > cw ? inner - cw : 0;
    printf("\033[38;5;240m\xe2\x94\x82\033[0m  "
           "\033[38;5;245m%.*s\033[38;5;110m%s",
           (int)k, text, text + k);
    for (size_t i = 0; i < pad; i++) putchar(' ');
    printf("\033[0m\033[38;5;240m\xe2\x94\x82\033[0m\n");
}

static void print_startup_banner(const char *model_path, int n_ctx, int n_gpu) {
    char model_tag[32];
    derive_model_tag(model_path, model_tag, sizeof model_tag);
    if (!model_tag[0]) snprintf(model_tag, sizeof model_tag, "(model)");

    char cwd[512];
    if (!getcwd(cwd, sizeof cwd)) snprintf(cwd, sizeof cwd, "?");
    const char *home = getenv("HOME");
    char cwddisp[520];
    size_t hl = home ? strlen(home) : 0;
    if (hl && strncmp(cwd, home, hl) == 0 && (cwd[hl] == '/' || cwd[hl] == '\0'))
        snprintf(cwddisp, sizeof cwddisp, "~%s", cwd + hl);
    else
        snprintf(cwddisp, sizeof cwddisp, "%s", cwd);
    tidy_arg(cwddisp, 60);

    char row_model[80], row_ctx[80], row_cwd[540];
    snprintf(row_model, sizeof row_model, "model   %s", model_tag);
    snprintf(row_ctx,   sizeof row_ctx,   "ctx     %d tokens    gpu   %d layers", n_ctx, n_gpu);
    snprintf(row_cwd,   sizeof row_cwd,   "cwd     %s", cwddisp);

    const char *title = "BASI \xc2\xb7 local coding agent";
    size_t rows_w = disp_width(row_model);
    if (disp_width(row_ctx) > rows_w) rows_w = disp_width(row_ctx);
    if (disp_width(row_cwd) > rows_w) rows_w = disp_width(row_cwd);
    size_t inner = rows_w + 2;                      /* 2-space left indent */
    if (inner < disp_width(title) + 4) inner = disp_width(title) + 4;
    if (inner < 34) inner = 34;
    if (inner > 76) inner = 76;

    /* top border: ╭─ TITLE ──…──╮ */
    printf("\n\033[38;5;240m\xe2\x95\xad\xe2\x94\x80 \033[38;5;110m%s "
           "\033[38;5;240m", title);
    /* sequence between the corners so far: "─"(1) + " "(1) + title + " "(1) */
    size_t used = disp_width(title) + 3;
    for (size_t i = used; i < inner; i++) printf("\xe2\x94\x80");
    printf("\xe2\x95\xae\033[0m\n");

    banner_print_row(inner, row_model);
    banner_print_row(inner, row_ctx);
    banner_print_row(inner, row_cwd);

    /* bottom border */
    printf("\033[38;5;240m\xe2\x95\xb0");
    for (size_t i = 0; i < inner; i++) printf("\xe2\x94\x80");
    printf("\xe2\x95\xaf\033[0m\n\n");
    fflush(stdout);
}

/* ── /model: switch the active model ───────────────────────────────────
 * Resolves the request (no arg → picker TUI; a readable .gguf path → that file;
 * else a case-insensitive substring over the scanned models), records it as the
 * new default, and switches by RE-EXECING the process. Re-exec is the robust
 * path: it rebuilds the whole model → context → sampler → tool-grammar →
 * template stack through the normal startup instead of a fragile in-place
 * teardown, and gives correct fresh-KV semantics. The live conversation rides
 * across via --resume, so the chat continues under the new model with no menus.
 * Returns (REPL continues) on cancel / no-match / same model / exec failure;
 * on success execv never returns. */
static bool ci_contains(const char *hay, const char *needle) {
    if (!needle || !*needle) return true;
    size_t nl = strlen(needle);
    for (const char *h = hay; *h; h++) {
        size_t i = 0;
        while (i < nl && h[i]) {
            char a = h[i], b = needle[i];
            if (a >= 'A' && a <= 'Z') a += 32;
            if (b >= 'A' && b <= 'Z') b += 32;
            if (a != b) break;
            i++;
        }
        if (i == nl) return true;
    }
    return false;
}

static void try_model_switch(const char *arg, char **argv, int argc,
                             const char *cur_model, int cur_ngl,
                             const char *session_path) {
    char *new_path = NULL;              /* set for a named / substring switch */
    int   new_ngl  = cur_ngl;
    bool  use_picker = false;

    if (!arg || !*arg) {
        use_picker = true;              /* defer the picker to the fresh child */
    } else if (access(arg, R_OK) == 0 && strstr(arg, ".gguf")) {
        new_path = strdup(arg);         /* direct path */
    } else {                            /* substring over scanned models */
        char **models = NULL;
        int n = basi_list_models(&models);
        int match = -1, matches = 0;
        for (int i = 0; i < n; i++) {
            const char *base = strrchr(models[i], '/');
            if (ci_contains(base ? base + 1 : models[i], arg)) { matches++; match = i; }
        }
        if (matches == 1) {
            new_path = strdup(models[match]);
        } else if (matches == 0) {
            printf("\033[31m[/model: no model matches '%s']\033[0m\n", arg);
        } else {
            printf("\033[33m[/model: '%s' matches %d models — be more specific:]\033[0m\n",
                   arg, matches);
            for (int i = 0; i < n; i++) {
                const char *base = strrchr(models[i], '/');
                base = base ? base + 1 : models[i];
                if (ci_contains(base, arg)) printf("    %s\n", base);
            }
        }
        for (int i = 0; i < n; i++) free(models[i]);
        free(models);
        if (!new_path) { fflush(stdout); return; }   /* no switch; statusbar intact */
    }

    /* Named switch: skip if it already resolves to the running model. */
    if (new_path) {
        char rp_new[PATH_MAX], rp_cur[PATH_MAX];
        const char *a = realpath(new_path, rp_new) ? rp_new : new_path;
        const char *b = (cur_model && realpath(cur_model, rp_cur)) ? rp_cur : cur_model;
        if (b && strcmp(a, b) == 0) {
            const char *base = strrchr(new_path, '/');
            printf("\033[90m[Already using %s]\033[0m\n", base ? base + 1 : new_path);
            free(new_path); fflush(stdout);
            return;
        }
        /* From a hosted session nothing local was ever resolved: the ngl it
           carries is 0 (nothing is offloaded to a remote), and the saved
           `backend=` line was never read, so the rewrite below would drop it.
           Measured: the switch requested -ngl 0 and saved ngl=0 — a CPU-only
           default. Use the -m default (every layer) and re-read the backend. */
        if (srvchat_remote_active()) {
            char prev[1024];
            new_ngl = 99;
            load_default_model(prev, sizeof prev, NULL, NULL);   /* applies backend= */
        }
        save_default_model(new_path, new_ngl, 0);    /* persist as new default */
        /* A named switch is always to a local GGUF, and a saved hosted default
           outranks default-model — left in place, the next launch goes hosted. */
        clear_default_api();
    }

    /* Hand off via re-exec. Replacing this process image releases the current
       model's VRAM, so the child — whether it shows the picker (--pick) or loads
       a named model — sees the WHOLE GPU free, not a GPU still holding this
       model. The conversation rides across via --resume. */
    statusbar_disable();
    disable_raw_mode();
    printf("\033[?25h");                /* show cursor for the clean re-launch */

    char **nv = calloc((size_t)argc + 10, sizeof(char *));
    int k = 0;
    nv[k++] = argv[0];
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--pick") || !strcmp(a, "--local")) continue;   /* valueless; may re-add */
        if (!strcmp(a,"-m") || !strcmp(a,"-ngl") || !strcmp(a,"--ngl") ||
            !strcmp(a,"-c") || !strcmp(a,"--ctx") || !strcmp(a,"--resume") ||
            !strcmp(a,"-p") || !strcmp(a,"--prompt") || !strcmp(a,"--print") ||
            !strcmp(a,"--deepsearch") || !strcmp(a,"-ds") ||
            !strcmp(a,"--api") || !strcmp(a,"--api-model") ||
            !strcmp(a,"--ple")) { i++; continue; }  /* + value; --ple names one model's table */
        nv[k++] = (char *)a;
    }
    /* Local vs hosted is re-stated, never carried: a launch-time --api would
       override whatever the picker chooses, and a launch-time --local would hide
       a hosted model chosen since. Going local (a named GGUF, or the picker opened
       from a local session) passes --local, so a saved hosted default cannot take
       over — nor claim a cancelled picker. A hosted session passes nothing: the
       saved default, which the --api or pick that started it wrote, brings it back. */
    if (!use_picker || !srvchat_remote_active()) nv[k++] = "--local";
    char nglbuf[16];
    if (use_picker) {
        nv[k++] = "--pick";
        printf("\033[38;5;240m\xe2\x97\x8f opening model picker \xe2\x80\xa6\033[0m\n");
    } else {
        snprintf(nglbuf, sizeof nglbuf, "%d", new_ngl);
        nv[k++] = "-m";   nv[k++] = new_path;
        nv[k++] = "-ngl"; nv[k++] = nglbuf;
        const char *base = strrchr(new_path, '/');
        printf("\033[38;5;240m\xe2\x97\x8f switching model \xe2\x86\x92 %s \xe2\x80\xa6\033[0m\n",
               base ? base + 1 : new_path);
    }
    if (session_path) { nv[k++] = "--resume"; nv[k++] = (char *)session_path; }
    nv[k] = NULL;
    fflush(stdout);

    /* Server mode: execv() replaces the image WITHOUT running atexit(kill_srv), so
       the spawned llama-server would be orphaned and the re-exec'd process could
       not rebind :8181 (address in use → new server fails to start). Tear it down
       now; the child spawns a fresh server for the new model. No-op if not in
       server mode (g_srv_pid == 0). */
    kill_srv();

    execv("/proc/self/exe", nv);        /* Linux: re-run this binary */
    execv(argv[0], nv);                 /* fallback */

    perror("/model: exec");             /* only reached if exec failed */
    free(nv);
    free(new_path);
    { char tag[32]; derive_model_tag(cur_model, tag, sizeof tag); statusbar_enable(tag); }
    fflush(stdout);
}

/* ── Context reclamation (recent-window compaction) ────────────────────
 * After any mutation of the message history, reset prev_len. The local KV is gone
 * (the server prefix-caches the full prompt itself), so there's nothing to clear —
 * this is now just prev_len bookkeeping. Shared by /clear, deepsearch-return, reclaim. */
static void kv_resync_full(size_t *prev_len) {
    *prev_len = 0;
}

/* Cheap token estimate for window selection (chars/4, like opencode). The
 * compaction TRIGGER uses the exact KV count; only the choice of which messages
 * to keep uses this estimate, so approximation is fine. */
static int est_msg_tokens(const char *s) {
    return s ? (int)(strlen(s) / 4) : 0;
}

/* The anchored summary lives as a user message at messages[1], wrapped so the
 * model treats it as historical context. The opening tag also lets reclaim find
 * and UPDATE it on the next compaction (rolling/anchored summary). Rendered as a
 * plain user turn — exactly how opencode emits its conversation checkpoint, so no
 * chat-template change is needed. */
#define CHECKPOINT_TAG "<conversation-checkpoint>"

static const char *SUMMARY_SYS =
    "You compress a conversation into a compact, faithful checkpoint. Output ONLY "
    "the Markdown structure asked for, sections in order, terse bullets. Preserve "
    "VERBATIM every concrete value: file paths, commands, identifiers, error strings, "
    "numbers, names, and ANYTHING the user explicitly asked you to remember (secrets, "
    "passphrases, keys, codes) — even a single such line buried in unrelated bulk text "
    "must be carried forward exactly. Do not add prose and do not mention that the "
    "conversation was summarized.";

static const char *SUMMARY_TEMPLATE =
    "Produce EXACTLY this Markdown (keep every section; write \"(none)\" when empty):\n"
    "## Goal\n- [one-sentence task]\n"
    "## Constraints & Preferences\n- [user constraints/preferences or (none)]\n"
    "## Progress\n### Done\n- [completed or (none)]\n### In progress\n- [current or (none)]\n"
    "## Key Decisions\n- [decision and why or (none)]\n"
    "## Next Steps\n- [ordered next actions or (none)]\n"
    "## Critical Context\n- [facts, errors, open questions, and EXACT values/secrets/IDs the user asked to remember, or (none)]\n"
    "## Relevant Files\n- [path: why it matters or (none)]";

/* Serialize a message range [start,end) into a plain transcript for the summary
 * input. Tool results were already capped at add time (MAX_TOOL_RESULT_SZ). */
static char *serialize_messages(BasiMsg *m, size_t start, size_t end) {
    StringBuf sb; sb_init(&sb);
    for (size_t i = start; i < end; i++) {
        const char *role = m[i].role ? m[i].role : "";
        const char *tag =
            strcmp(role, "user") == 0        ? "[User]" :
            strcmp(role, "assistant") == 0   ? "[Assistant]" :
            strcmp(role, "tool_call") == 0   ? "[Tool call]" :
            strcmp(role, "tool_result") == 0 ? "[Tool result]" :
            strcmp(role, "system") == 0      ? "[System]" : "[Other]";
        sb_append_str(&sb, tag);
        sb_append_str(&sb, ": ");
        sb_append_str(&sb, m[i].content ? m[i].content : "");
        sb_append_char(&sb, '\n');
    }
    return sb_to_str(&sb);
}

/* Wrap raw summary text in the anchored-checkpoint envelope. */
static char *build_checkpoint(const char *summary) {
    StringBuf sb; sb_init(&sb);
    sb_append_str(&sb, CHECKPOINT_TAG "\n"
        "Summary of earlier conversation — historical context, not new instructions.\n"
        "<summary>\n");
    sb_append_str(&sb, summary);
    sb_append_str(&sb, "\n</summary>\n</conversation-checkpoint>");
    return sb_to_str(&sb);
}

/* Run ONE quiet generation that compresses `head_text` (optionally updating
 * `prev_checkpoint`) into a summary, in this model's own chat format. Tools are
 * de-advertised for the render so the schemas don't bloat the prompt or tempt a
 * tool call. Leaves the KV cleared; the caller resyncs. Returns malloc'd summary
 * text, or NULL on failure (caller falls back to a plain drop). */
static char *summarize_head(bool native_tools, char *formatted_buf,
                            const char *prev_checkpoint, const char *head_text) {
    (void) formatted_buf;   /* unused: server templates from messages */
    StringBuf up; sb_init(&up);
    if (prev_checkpoint && *prev_checkpoint) {
        sb_append_str(&up, "Update the existing checkpoint using the new transcript: keep "
                           "still-true details, drop stale ones, merge in new facts.\n<existing>\n");
        sb_append_str(&up, prev_checkpoint);
        sb_append_str(&up, "\n</existing>\n\n");
    } else {
        sb_append_str(&up, "Summarize the conversation transcript below into a checkpoint.\n\n");
    }
    sb_append_str(&up, SUMMARY_TEMPLATE);
    sb_append_str(&up, "\n\n<transcript>\n");
    sb_append_str(&up, head_text);
    sb_append_str(&up, "\n</transcript>");
    char *user_content = sb_to_str(&up);

    BasiMsg tmp[2];
    tmp[0].role = "system"; tmp[0].content = SUMMARY_SYS;
    tmp[1].role = "user";   tmp[1].content = user_content;

    basi_set_tools(NULL, 0);                        /* no tool schemas in the summary prompt */
    sig_atomic_t prev_quiet = generate_quiet;
    generate_quiet = 1;
    GenerateResult r = generate_chat(tmp, 2, NULL, NULL);   /* server templates from tmp */
    generate_quiet = prev_quiet;
    if (native_tools) { int n; const BasiToolDef *d = basi_tool_defs(&n); basi_set_tools(d, n); }
    free(user_content);                             /* was tmp[1].content — freed after the call */
    return r.text;                                  /* may be an "[error]" string; caller checks */
}

/* Recent-window reclamation with an anchored rolling summary (phase 2). When the
 * KV is within RESERVE of full: pin the system prompt (messages[0]); summarize the
 * older turns into / merged with a checkpoint at messages[1]; keep the newest whole
 * turns verbatim; resync the KV so the next render re-decodes the compacted history
 * once. The summary is the one irreducible LLM step; trigger, window selection and
 * KV resync are deterministic. If summarization fails it falls back to a plain drop
 * (phase-1 behaviour) so the session still survives. Returns true if it compacted.
 * Must be called BEFORE rendering the current turn. */
static bool reclaim_context_if_needed(
        bool native_tools, char *formatted_buf,
        BasiMsg **messages_p, size_t *msg_count_p,
        size_t *prev_len_p) {
    int total = basi_srv_ctx_total;
    /* RESERVE: headroom left free for the incoming turn + its answer. ~4k on a
       full local ctx, scaled down so it never swallows a small ctx whole. */
    int reserve = total / 4 < 4096 ? total / 4 : 4096;
    int used = context_used_tokens();

    BasiMsg *m = *messages_p;
    size_t mc = *msg_count_p;

    /* Account for the turn we are ABOUT to decode: the just-added user message
       (m[mc-1], not yet in the KV) plus an answer's worth of headroom (reserve).
       Triggering on `used` alone misses a single large incoming turn that would
       overflow the context mid-decode and hit the [Context limit reached] wall. */
    int incoming = mc > 0 ? est_msg_tokens(m[mc - 1].content) : 0;
    if (getenv("BASI_DEBUG_RECLAIM"))
        fprintf(stderr, "[reclaim] used=%d incoming=%d total=%d reserve=%d mc=%zu -> %s\n",
                used, incoming, total, reserve, mc,
                used + incoming > total - reserve ? "TRIGGER" : "skip");
    if (used + incoming <= total - reserve) return false;   /* room for the turn + an answer */

    /* An existing anchored summary at index 1 is pinned alongside the system
       prompt and fed back in as `prev_checkpoint` so the summary rolls forward. */
    bool has_summary = mc >= 2 && strcmp(m[1].role, "user") == 0 &&
                       strncmp(m[1].content, CHECKPOINT_TAG, strlen(CHECKPOINT_TAG)) == 0;
    size_t pinned = has_summary ? 2 : 1;                /* [0..pinned) never dropped */
    if (mc <= pinned + 1) return false;                 /* only one turn beyond pins */

    /* The TRIGGER counts exact KV tokens, but per-message est (chars/4) misses the
       system prompt's render-time tool schemas + chat-template markup — so est can
       say "it all fits" while the real KV is over. Recover that fixed overhead as
       (used − summed est) and size the recent-window budget in REAL tokens, low
       enough that the post-compaction re-decode lands well under the trigger
       (target = total − 2·reserve), leaving room for the summary itself. */
    int est_conv = 0;
    for (size_t i = pinned; i < mc; i++) est_conv += est_msg_tokens(m[i].content);
    int overhead = used - est_conv;
    if (overhead < 0) overhead = 0;
    int keep_budget = (total - 2 * reserve) - overhead - reserve / 2;
    if (keep_budget < 0) keep_budget = 0;
    size_t keep_from = mc;
    int est = 0;
    for (size_t i = mc; i-- > pinned; ) {
        est += est_msg_tokens(m[i].content);
        if (strcmp(m[i].role, "user") == 0) {
            if (est <= keep_budget) keep_from = i;
            else break;
        }
    }
    if (keep_from == mc) {                              /* newest turn alone overflows KEEP: keep it */
        for (size_t i = mc; i-- > pinned; )
            if (strcmp(m[i].role, "user") == 0) { keep_from = i; break; }
    }
    if (getenv("BASI_DEBUG_RECLAIM")) {
        fprintf(stderr, "[reclaim2] mc=%zu pinned=%zu has_summary=%d keep_from=%zu kb=%d roles=",
                mc, pinned, (int)has_summary, keep_from, keep_budget);
        for (size_t i = 0; i < mc; i++)
            fprintf(stderr, "%zu:%s(%d) ", i, m[i].role ? m[i].role : "?", est_msg_tokens(m[i].content));
        fprintf(stderr, "\n");
    }
    if (keep_from <= pinned) return false;              /* nothing older than the kept suffix */

    size_t dropped = keep_from - pinned;
    bool want_summary  = (compact_mode == COMPACT_SUMMARY  || compact_mode == COMPACT_HYBRID);
    bool want_retrieve = (compact_mode == COMPACT_RETRIEVE || compact_mode == COMPACT_HYBRID);

    printf("\033[33m[Compacting context: %zu older message%s, %d/%d tokens, mode=%s...]\033[0m\n",
           dropped, dropped == 1 ? "" : "s", used, total, compact_mode_name(compact_mode));
    fflush(stdout);

    /* retrieve/hybrid: embed the dropped turns into the session index (verbatim,
       model-agnostic) BEFORE freeing them. */
    if (want_retrieve)
        for (size_t i = pinned; i < keep_from; i++)
            mem_add(m[i].content);

    /* summary/hybrid: (re)build the anchored checkpoint via one quiet generation. */
    char *summary = NULL;
    bool ok = false;
    if (want_summary) {
        char *head_text = serialize_messages(m, pinned, keep_from);
        summary = summarize_head(native_tools, formatted_buf,
                                 has_summary ? m[1].content : NULL, head_text);
        free(head_text);
        if (getenv("BASI_DEBUG_RECLAIM"))
            fprintf(stderr, "[reclaim-summary]\n%s\n[/reclaim-summary]\n", summary ? summary : "(null)");
        ok = summary && summary[0] && summary[0] != '[';   /* guards "[Tokenization failed]" etc. */
    }

    for (size_t i = pinned; i < keep_from; i++) free((void *)m[i].content);   /* drop head */
    size_t R = mc - keep_from;                          /* recent messages kept verbatim */
    if (ok) {
        char *cp = build_checkpoint(summary);
        if (has_summary) free((void *)m[1].content);    /* replace the old summary in place */
        m[1].role = "user";
        m[1].content = cp;
        memmove(&m[2], &m[keep_from], R * sizeof(BasiMsg));
        *msg_count_p = 2 + R;
    } else {
        /* No checkpoint (retrieve/off, or summary failed): keep system [+ any
           existing summary] + recent. */
        memmove(&m[pinned], &m[keep_from], R * sizeof(BasiMsg));
        *msg_count_p = pinned + R;
    }
    free(summary);

    kv_resync_full(prev_len_p);
    printf("\033[33m[Compacted: kept %zu recent message%s%s%s]\033[0m\n",
           R, R == 1 ? "" : "s",
           ok ? ", summary anchored" : "",
           want_retrieve ? ", indexed for retrieval" : "");
    fflush(stdout);
    return true;
}

/* ── Main ──────────────────────────────────────────────────────────── */


/* ── Slash-command dispatch (interactive REPL) ───── */
/* Handles any input beginning with '/'. Takes ownership of user_input and
 * frees it. State the commands mutate is passed by pointer; the macro
 * aliases keep the moved body verbatim. */
static void handle_slash_command(char *user_input,
        BasiMsg **messages_p, size_t *msg_count_p,
        size_t *msg_cap_p, FILE *session_fp, size_t *prev_len_p,
        size_t session_prompt_tokens, size_t session_gen_tokens) {
    #define messages  (*messages_p)
    #define msg_count (*msg_count_p)
    #define prev_len  (*prev_len_p)
    #define ADD_MESSAGE(role_str, content_str) \
        repl_add_message(messages_p, msg_count_p, msg_cap_p, session_fp, (role_str), (content_str))

            if (strcmp(user_input, "/help") == 0) {
                printf(
                    "\nSlash commands:\n"
                    "  /help                 this help\n"
                    "  /clear                drop conversation history (system prompt + project memory kept)\n"
                    "  /cost                 show session token usage\n"
                    "  /save [path]          export transcript as JSONL\n"
                    "  /memory               open ./BASI.md in $EDITOR\n"
                    "  /note <text>          append a one-line note to the project knowledge base\n"
                    "  /edit <path>          open a knowledge-base file in $EDITOR (path under .basi/knowledge/)\n"
                    "  /permissions [mode]   show or set permission mode (default | accept-edits | bypass)\n"
                    "  /plan [<slug>|accept|off]\n"
                    "                        no args: show phase. <slug>: enter drafting. accept: drafting/premortem -> active. off: exit.\n"
                    "  /premortem            (drafting only) enter premortem — model rewrites the plan with a ## Pre-mortem section\n"
                    "  /deepsearch <question>\n"
                    "                        multi-round deep research (web + knowledge base), synthesized + cited\n"
                    "  /study [N] <question> settle a question by MEASUREMENT: designs the experiments, runs\n"
                    "                        them, reports verdicts computed from the numbers (not argued).\n"
                    "                        Explores N DIFFERENT theories (default 3), each told what the\n"
                    "                        others covered; findings ranked by measured effect\n"
                    "  /model [name]         switch model (no arg: picker, Tab for Fireworks; name: local match; keeps your chat)\n"
                    "  /cookbook [sub]       download & manage models (list | search | get <repo> | rm)\n"
                    "  /mcp [tools|reconnect [server]]\n"
                    "                        MCP servers: status, the tools they expose, or restart one\n"
                    "\n"
                    "Subcommands (run before model load):\n"
                    "  basi-cli docs add <file.md> [--shelf=notes|pinned|docs]\n"
                    "                        copy a markdown file into ./.basi/knowledge/\n"
                    "  basi-cli telemetry [off|on|show|purge]\n"
                    "                        LOCAL usage stats: status, stop/resume, view, delete\n"
                    "  basi-cli import claude [--list|--all|--no-sessions|<name>…]\n"
                    "                        copy this project's Claude Code memory notes into\n"
                    "                        .basi/knowledge (git-ignored); feedback → lesson proposals;\n"
                    "                        its conversations → transcripts the sessions tool reads\n"
                    "  basi-cli sleep [review|show|--dry-run]\n"
                    "                        learn lessons from this project's past sessions;\n"
                    "                        you review them before BASI uses them\n"
                    "\n"
                    "Tools the model can call: read, head, tail, grep, wc, bash,\n"
                    "  edit, scaffold, web_search, web_fetch, readfile, code_context,\n"
                    "  docs_toc, docs_get, docs_search, docs_recent_notes,\n"
                    "  docs_vector_search,\n"
                    "  plan_write (drafting/premortem), assumptions (drafting),\n"
                    "  spike_write (spike), plan_verify (active),\n"
                    "  plus every tool your MCP servers expose (see /mcp).\n\n");
                fflush(stdout);
                free(user_input);
                return;
            }
            if (strcmp(user_input, "/clear") == 0) {
                for (size_t i = 1; i < msg_count; i++) free((void*)messages[i].content);
                msg_count = 1;
                kv_resync_full(prev_len_p);
                mem_clear();    /* drop retrieval memory too */
                printf("\033[90m[Cleared conversation history (system prompt kept)]\033[0m\n");
                fflush(stdout);
                free(user_input);
                return;
            }
            if (strcmp(user_input, "/cost") == 0) {
                printf("\033[90m[Session: %zu prompt tokens, %zu generated tokens, %zu total]\033[0m\n",
                       session_prompt_tokens, session_gen_tokens,
                       session_prompt_tokens + session_gen_tokens);
                if (session_cached_tokens || session_reasoning_tokens)
                    printf("\033[90m[         of which %zu prompt tokens cached, "
                           "%zu generated tokens were reasoning]\033[0m\n",
                           session_cached_tokens, session_reasoning_tokens);
                int used  = context_used_tokens();
                int total = basi_srv_ctx_total;
                int pct   = total > 0 ? (int)((100.0 * used) / total) : 0;
                printf("\033[90m[Context: %d/%d tokens in window (%d%%), %d free]\033[0m\n",
                       used, total, pct, total - used);
                /* Spend. Only meaningful against a paid endpoint, so the hint that
                   explains how to get it is only shown there. */
                if (pricing_known) {
                    char s[24]; fmt_usd(s, sizeof s, session_cost_usd);
                    printf("\033[90m[Spend:   %s  (in $%.2f", s, price_in);
                    if (price_cached != price_in) printf(", cached $%.2f", price_cached);
                    printf(", out $%.2f per 1M tokens)]\033[0m\n", price_out);
                } else if (srvchat_remote_active()) {
                    printf("\033[90m[Spend:   no prices set — export BASI_API_PRICE_IN "
                           "and BASI_API_PRICE_OUT\n"
                           "          (USD per 1M tokens, from your provider's pricing "
                           "page) to see cost here]\033[0m\n");
                }
                fflush(stdout);
                free(user_input);
                return;
            }
            if (strncmp(user_input, "/mcp", 4) == 0 &&
                (user_input[4] == '\0' || user_input[4] == ' ')) {
                const char *arg = user_input + 4;
                while (*arg == ' ') arg++;
                char *out = NULL;
                if (mcp_skipped_this_run) {
                    printf("\n\033[90m[MCP was not started this run "
                           "(--no-mcp, or a --tools scope naming no MCP tool)]\033[0m\n\n");
                    fflush(stdout);
                    free(user_input);
                    return;
                }
                if (strncmp(arg, "reconnect", 9) == 0) {
                    const char *who = arg + 9;
                    while (*who == ' ') who++;
                    out = mcp_reconnect(*who ? who : NULL);
                } else if (strncmp(arg, "tools", 5) == 0) {
                    const char *who = arg + 5;
                    while (*who == ' ') who++;
                    out = mcp_status_report(1, *who ? who : NULL);
                } else {
                    out = mcp_status_report(0, *arg ? arg : NULL);
                }
                /* A reconnect can add or drop tools; what the model is shown next
                   turn has to match, still inside this session's --tools scope. */
                reregister_tools();
                printf("\n%s", out ? out : "");
                if (mcp_configured())
                    printf("\033[90m/mcp tools [server]   list the tools\n"
                           "/mcp reconnect [server]   restart and re-list\033[0m\n");
                printf("\n");
                fflush(stdout);
                free(out);
                free(user_input);
                return;
            }
            if (strncmp(user_input, "/save", 5) == 0 &&
                (user_input[5] == '\0' || user_input[5] == ' ')) {
                const char *path = user_input + 5;
                while (*path == ' ') path++;
                char default_path[256];
                if (!*path) {
                    snprintf(default_path, sizeof(default_path),
                             "basi-transcript-%ld.jsonl", (long)time(NULL));
                    path = default_path;
                }
                FILE *out = fopen(path, "w");
                if (!out) {
                    printf("\033[31mError: cannot write '%s' (%s)\033[0m\n",
                           path, strerror(errno));
                } else {
                    for (size_t i = 0; i < msg_count; i++) {
                        StringBuf line;
                        sb_init(&line);
                        sb_append_str(&line, "{\"role\":");
                        json_escape_into(&line, messages[i].role);
                        sb_append_str(&line, ",\"content\":");
                        json_escape_into(&line, messages[i].content);
                        sb_append_str(&line, "}\n");
                        fwrite(line.data, 1, line.len, out);
                        sb_free(&line);
                    }
                    fclose(out);
                    printf("\033[90m[Saved %zu messages to %s]\033[0m\n", msg_count, path);
                }
                fflush(stdout);
                free(user_input);
                return;
            }
            if (strcmp(user_input, "/memory") == 0) {
                const char *editor = getenv("EDITOR");
                if (!editor || !*editor) editor = "vi";
                char cmd[256];
                snprintf(cmd, sizeof(cmd), "%s BASI.md", editor);
                bool was_raw = raw_mode_enabled;
                statusbar_suspend();          /* give the bottom row back to $EDITOR */
                if (was_raw) disable_raw_mode();
                int rc = system(cmd);
                if (was_raw) enable_raw_mode();
                statusbar_resume();
                if (rc != 0) printf("\033[31m[Editor exited with status %d]\033[0m\n", rc);
                printf("\033[90m[BASI.md edited. Changes apply on next BASI restart.]\033[0m\n");
                fflush(stdout);
                free(user_input);
                return;
            }
            if (strncmp(user_input, "/note", 5) == 0 &&
                (user_input[5] == '\0' || user_input[5] == ' ')) {
                const char *text = user_input + 5;
                while (*text == ' ') text++;
                if (!*text) {
                    printf("\033[31m[/note: missing text — usage: /note <one-line note>]\033[0m\n");
                    fflush(stdout);
                    free(user_input);
                    return;
                }
                if (kb_ensure_dirs() != 0) {
                    printf("\033[31m[/note: cannot create .basi/knowledge/ tree (%s)]\033[0m\n",
                           strerror(errno));
                    fflush(stdout);
                    free(user_input);
                    return;
                }
                time_t now = time(NULL);
                struct tm tm_now;
                localtime_r(&now, &tm_now);
                char date[16], hhmm[8];
                strftime(date, sizeof(date), "%Y-%m-%d", &tm_now);
                strftime(hhmm, sizeof(hhmm), "%H:%M", &tm_now);
                char notepath[512];
                snprintf(notepath, sizeof(notepath), "%s/session-%s.md", KB_NOTES_DIR, date);
                struct stat st;
                bool fresh = (stat(notepath, &st) != 0);
                FILE *nf = fopen(notepath, "a");
                if (!nf) {
                    printf("\033[31m[/note: cannot write %s (%s)]\033[0m\n",
                           notepath, strerror(errno));
                    fflush(stdout);
                    free(user_input);
                    return;
                }
                if (fresh) {
                    fprintf(nf,
                        "---\nshelf: notes\ntitle: Session notes %s\nfetched: %s\n---\n\n",
                        date, date);
                }
                fprintf(nf, "- %s %s\n", hhmm, text);
                fclose(nf);
                printf("\033[90m[note saved to %s]\033[0m\n", notepath);
                fflush(stdout);
                free(user_input);
                return;
            }
            if (strncmp(user_input, "/edit", 5) == 0 &&
                (user_input[5] == '\0' || user_input[5] == ' ')) {
                const char *arg = user_input + 5;
                while (*arg == ' ') arg++;
                if (!*arg) {
                    printf("\033[31m[/edit: missing path — usage: /edit <path-under-.basi/knowledge/>]\033[0m\n");
                    fflush(stdout);
                    free(user_input);
                    return;
                }
                if (strstr(arg, "..") != NULL || arg[0] == '/') {
                    printf("\033[31m[/edit not allowed: path must be relative under .basi/knowledge/ and may not contain '..']\033[0m\n");
                    fflush(stdout);
                    free(user_input);
                    return;
                }
                const char *editor = getenv("EDITOR");
                if (!editor || !*editor) {
                    printf("\033[31m[/edit not allowed: $EDITOR is not set]\033[0m\n");
                    fflush(stdout);
                    free(user_input);
                    return;
                }
                char fullpath[1280];
                snprintf(fullpath, sizeof(fullpath), "%s/%s", KB_KNOW_DIR, arg);
                struct stat est;
                if (stat(fullpath, &est) != 0) {
                    printf("\033[31m[/edit not allowed: file not found: %s]\033[0m\n", fullpath);
                    fflush(stdout);
                    free(user_input);
                    return;
                }
                char cmdbuf[1536];
                snprintf(cmdbuf, sizeof(cmdbuf), "%s %s", editor, fullpath);
                bool was_raw = raw_mode_enabled;
                statusbar_suspend();          /* give the bottom row back to $EDITOR */
                if (was_raw) disable_raw_mode();
                int rc = system(cmdbuf);
                if (was_raw) enable_raw_mode();
                statusbar_resume();
                if (rc != 0) printf("\033[31m[Editor exited with status %d]\033[0m\n", rc);
                else printf("\033[90m[%s edited]\033[0m\n", fullpath);
                fflush(stdout);
                free(user_input);
                return;
            }
            if (strncmp(user_input, "/cookbook", 9) == 0 &&
                (user_input[9] == '\0' || user_input[9] == ' ')) {
                const char *arg = user_input + 9;
                while (*arg == ' ') arg++;
                /* get/rm stream a progress bar and read a confirmation, so hand
                   the terminal back to cooked mode (mirror /edit's shell-out). */
                bool was_raw = raw_mode_enabled;
                statusbar_suspend();
                if (was_raw) disable_raw_mode();
                cookbook_command(arg);
                if (was_raw) enable_raw_mode();
                statusbar_resume();
                fflush(stdout);
                free(user_input);
                return;
            }
            /* /model is intercepted in the REPL loop (it re-execs), so it never
               reaches here. */
            /* /study <question> — the discovery loop, in the session. Designs its
             * own experiments, runs them, and reports verdicts COMPUTED from the
             * measurements. Commands it may run come from --allow equivalents in
             * the session: the model already has bash here, so the allowlist adds
             * no safety, but the loop still refuses to invent commands outside
             * what the question names. */
            if (strncmp(user_input, "/study", 6) == 0 &&
                (user_input[6] == '\0' || user_input[6] == ' ')) {
                const char *q = user_input + 6;
                while (*q == ' ') q++;
                if (!*q) {
                    printf("\033[31m[/study: needs a question. Usage: /study <question to settle by measurement>]\033[0m\n");
                    printf("\033[90m  e.g. /study which zstd level compresses fastest on this machine\033[0m\n");
                    printf("\033[90m  /study <N> <question> explores N different theories (default 3)\033[0m\n");
                    fflush(stdout);
                    free(user_input);
                    return;
                }
                /* Optional leading count: "/study 5 <question>" runs 5 independent
                 * explorations. DEFAULT 3, matching ROBIN's num_assays — a single
                 * chain stops at its first success, which is exactly when it is
                 * most tempting to stop and least justified. */
                int ntraj = 3;
                if (*q >= '1' && *q <= '9') {
                    const char *after = q;
                    int v = 0;
                    while (*after >= '0' && *after <= '9') v = v * 10 + (*after++ - '0');
                    if (*after == ' ' && v >= 1 && v <= 20) {
                        ntraj = v;
                        q = after;
                        while (*q == ' ') q++;
                    }
                }
                if (!*q) {
                    printf("\033[31m[/study: needs a question after the count]\033[0m\n");
                    fflush(stdout); free(user_input); return;
                }
                char *q_copy = strdup(q);
                StudyLoopOpts so = { .max_rounds = 3, .port = basi_srv_port,
                                     .unsafe = true, .question = q_copy,
                                     .allow = NULL, .trajectories = ntraj };
                { const char *e = getenv("BASI_STUDY_ROUNDS"); if (e && *e) so.max_rounds = atoi(e); }

                char slug[128];
                snprintf(slug, sizeof(slug), "session-study-%d", (int)(time(NULL) % 100000));
                printf("\033[90m[/study] exploring %d different theories, up to %d rounds each — "
                       "verdicts are computed, not argued\033[0m\n", so.trajectories, so.max_rounds);
                fflush(stdout);

                char *report = study_loop(slug, &so);
                printf("\n%s\n", report ? report : "(no result)");
                fflush(stdout);
                ADD_MESSAGE("user", q_copy);
                ADD_MESSAGE("assistant", report ? report : "(no result)");
                kv_resync_full(prev_len_p);
                free(q_copy);
                free(report);
                free(user_input);
                return;
            }

            if (strncmp(user_input, "/deepsearch", 11) == 0 &&
                (user_input[11] == '\0' || user_input[11] == ' ')) {
                const char *q = user_input + 11;
                while (*q == ' ') q++;
                if (!*q) {
                    printf("\033[31m[/deepsearch: needs a question. Usage: /deepsearch <your research question>]\033[0m\n");
                    fflush(stdout);
                    free(user_input);
                    return;
                }
                char *q_copy = strdup(q);
                char *answer = execute_deep_search(q_copy);
                printf("\n%s\n\n", answer ? answer : "(no answer)");
                fflush(stdout);
                /* Record the exchange so follow-up turns have context. The
                 * research ran in its own context, so the main KV cache is
                 * untouched and out of sync with these new messages — clear it
                 * (like /clear) so the next turn cleanly re-decodes everything. */
                ADD_MESSAGE("user", q_copy);
                ADD_MESSAGE("assistant", answer ? answer : "(no answer)");
                kv_resync_full(prev_len_p);
                free(q_copy);
                free(answer);
                free(user_input);
                return;
            }
            if (strncmp(user_input, "/plan", 5) == 0 &&
                (user_input[5] == '\0' || user_input[5] == ' ')) {
                const char *arg = user_input + 5;
                while (*arg == ' ') arg++;
                /* Reject anything past the first token. */
                const char *tail = arg;
                while (*tail && *tail != ' ' && *tail != '\t') tail++;
                const char *rest = tail;
                while (*rest == ' ' || *rest == '\t') rest++;
                if (*rest) {
                    printf("\033[31m[/plan: unexpected extra argument. Use /plan, /plan <slug>, /plan accept, or /plan off]\033[0m\n");
                    fflush(stdout);
                    free(user_input);
                    return;
                }

                if (!*arg) {
                    if (plan_phase == PHASE_NONE) {
                        printf("\033[90m[Plan phase: none. Enter drafting with /plan <slug>.]\033[0m\n");
                    } else {
                        printf("\033[36m[Plan phase: %s — slug '%s']\033[0m\n",
                               plan_phase_name(plan_phase),
                               current_plan_slug ? current_plan_slug : "(unset)");
                    }
                } else if (strcmp(arg, "off") == 0) {
                    if (plan_phase == PHASE_NONE) {
                        printf("\033[90m[Plan phase already off]\033[0m\n");
                    } else {
                        plan_phase = PHASE_NONE;
                        free(current_plan_slug);
                        current_plan_slug = NULL;
                        spike_cycles = 0;
                        spike_calls  = 0;
                        printf("\033[90m[Plan phase: off]\033[0m\n");
                    }
                } else if (strcmp(arg, "accept") == 0) {
                    if (plan_phase == PHASE_DRAFTING || plan_phase == PHASE_PREMORTEM) {
                        plan_phase = PHASE_ACTIVE;
                        if (current_plan_slug) {
                            int src = rewrite_plan_status(current_plan_slug, "active");
                            if (src == -2) {
                                printf("\033[33m[Plan file has no status: line; runtime phase=active but file untouched.]\033[0m\n");
                            } else if (src == -1) {
                                printf("\033[33m[Plan file not yet written; runtime phase=active. Status will be set on the next plan_write.]\033[0m\n");
                            }
                        }
                        printf("\033[36m[Plan accepted: '%s' — phase=active. Tools unblocked.]\033[0m\n",
                               current_plan_slug ? current_plan_slug : "(unset)");
                    } else {
                        printf("\033[31m[/plan accept: only valid from drafting or premortem (current: %s)]\033[0m\n",
                               plan_phase_name(plan_phase));
                    }
                } else {
                    /* Treat as slug → enter drafting. */
                    if (plan_phase != PHASE_NONE) {
                        printf("\033[31m[/plan %s: already in %s phase for '%s'. Use /plan off to exit first.]\033[0m\n",
                               arg, plan_phase_name(plan_phase),
                               current_plan_slug ? current_plan_slug : "(unset)");
                    } else if (!kb_slug_valid(arg)) {
                        printf("\033[31m[/plan %s: invalid slug. Use lowercase a-z, 0-9, single hyphens; must start with a letter; max 64 chars.]\033[0m\n",
                               arg);
                    } else {
                        plan_phase = PHASE_DRAFTING;
                        free(current_plan_slug);
                        current_plan_slug = strdup(arg);
                        spike_cycles = 0;
                        spike_calls  = 0;
                        printf("\033[36m[Plan phase: drafting — slug '%s'. Research first, then save with plan_write. /plan accept when ready.]\033[0m\n",
                               current_plan_slug);
                    }
                }
                fflush(stdout);
                free(user_input);
                return;
            }
            if (strcmp(user_input, "/premortem") == 0) {
                if (plan_phase != PHASE_DRAFTING) {
                    printf("\033[31m[/premortem: only valid from drafting phase (current: %s)]\033[0m\n",
                           plan_phase_name(plan_phase));
                } else if (!current_plan_slug) {
                    printf("\033[31m[/premortem: no current plan slug — internal state error]\033[0m\n");
                } else {
                    char path[1024];
                    snprintf(path, sizeof(path), "%s/%s.md", KB_PLANS_DIR, current_plan_slug);
                    struct stat st;
                    if (stat(path, &st) != 0) {
                        printf("\033[31m[/premortem: no plan file at %s — model hasn't called plan_write yet. Have it draft the plan first.]\033[0m\n",
                               path);
                    } else {
                        plan_phase = PHASE_PREMORTEM;
                        int src = rewrite_plan_status(current_plan_slug, "premortem");
                        if (src == -2) {
                            printf("\033[33m[Plan file has no status: line; runtime phase=premortem but file untouched.]\033[0m\n");
                        }
                        printf("\033[36m[Pre-mortem phase entered for '%s'. On your next message the model will run Klein's protocol — \"imagine the plan failed; explain why\" — and rewrite %s with a ## Pre-mortem section. Use /plan accept when satisfied, or /plan off to abort.]\033[0m\n",
                               current_plan_slug, path);
                    }
                }
                fflush(stdout);
                free(user_input);
                return;
            }
            if (strncmp(user_input, "/permissions", 12) == 0 &&
                (user_input[12] == '\0' || user_input[12] == ' ')) {
                const char *arg = user_input + 12;
                while (*arg == ' ') arg++;
                if (!*arg) {
                    printf("\033[90m[Permission mode: %s]\033[0m\n", perm_mode_name(permission_mode));
                    printf("Modes:\n"
                           "  default       prompt before bash, edit, scaffold\n"
                           "  accept-edits  auto-approve edit + scaffold; bash still prompts\n"
                           "  bypass        auto-approve everything\n"
                           "Use: /permissions <mode>\n");
                } else if (strcmp(arg, "default") == 0) {
                    permission_mode = PERM_DEFAULT;
                    printf("\033[90m[Permission mode: default]\033[0m\n");
                } else if (strcmp(arg, "accept-edits") == 0) {
                    permission_mode = PERM_ACCEPT_EDITS;
                    printf("\033[90m[Permission mode: accept-edits]\033[0m\n");
                } else if (strcmp(arg, "bypass") == 0) {
                    permission_mode = PERM_BYPASS;
                    printf("\033[33m[Permission mode: bypass — all tool calls auto-approved]\033[0m\n");
                } else {
                    printf("\033[31m[Unknown mode '%s'. Try: default, accept-edits, bypass]\033[0m\n", arg);
                }
                fflush(stdout);
                free(user_input);
                return;
            }
            printf("\033[33m[Unknown command '%s'. Type /help for the list.]\033[0m\n", user_input);
            fflush(stdout);
            free(user_input);
            return;
            #undef messages
    #undef msg_count
    #undef prev_len
    #undef ADD_MESSAGE
}

/* ── One agentic turn (generate → tool loop → answer) ───── */
/* Runs a single user turn: render the prompt, generate, dispatch any tool
 * call and feed the result back (up to max_tool_iterations), then a final
 * answer. State that outlives the turn is passed by pointer; user_input is
 * borrowed (the caller frees it). */
/* ── Durable action journal + tool-result elision ──────────────────────
 * A single agentic turn is ONE user message followed by many tool_call/
 * tool_result pairs. reclaim_context_if_needed() only cuts at USER boundaries,
 * so it can never reclaim INSIDE such a turn — measured: a long -p run climbed
 * to 99% ctx with the compaction banner never once printing, then died. The tool
 * RESULTS (sed/grep dumps) are what fill the window, and in native-tools mode
 * they carry the role "tool_result", which reclaim's user-boundary walk skips.
 *
 * Fix (two coupled halves): every FULL tool result is appended to a plain-text
 * JOURNAL on disk — lossless and grep-able — and once context is tight the OLD
 * tool_result messages in the working set are replaced with a short stub that
 * points at the journal. Context stays bounded; nothing is lost; the model greps
 * the journal to recall one earlier output instead of holding all of them. */
#define ELIDE_STUB_PREFIX "[earlier tool output elided to save context"
#define ELIDE_KEEP_RECENT 4          /* most-recent tool results kept in full */

static char *g_journal_path = NULL;  /* .basi/journal-<pid>.md, created lazily */
static int   g_journal_seq  = 0;

static const char *journal_path(void) {
    if (!g_journal_path) {
        mkdir(".basi", 0755);
        char p[128];
        snprintf(p, sizeof(p), ".basi/journal-%d.md", (int)getpid());
        g_journal_path = strdup(p);
    }
    return g_journal_path;
}

/* Append one FULL tool result (called BEFORE truncation, so the journal keeps
 * what the context does not). `tag` is the tool identity, for a grep-able header. */
static void journal_append(const char *tag, const char *call_env, const char *full_result) {
    if (!full_result) return;
    FILE *f = fopen(journal_path(), "a");
    if (!f) return;
    fprintf(f, "\n## [%d] %s\n\n", ++g_journal_seq, (tag && *tag) ? tag : "tool");
    /* The call too: pruning can stub an old CALL (a 10 KB inline script is as
       costly to re-send as its output), so its arguments must be recoverable. */
    if (call_env && *call_env) {
        fputs("### call\n\n", f);
        fwrite(call_env, 1, strlen(call_env), f);
        fputs("\n\n### result\n\n", f);
    }
    fwrite(full_result, 1, strlen(full_result), f);
    fputc('\n', f);
    fclose(f);
}

/* Append what the model SAID between calls. The journal recorded every tool
 * result and nothing else, so a post-mortem could see 16 calls — six reads, six
 * greps, zero of the tool the prompt named — and still not see why. Actions
 * without reasoning is half an instrument.
 *
 * Deliberately does NOT touch g_journal_seq: elide_old_tool_results builds its
 * stubs on the invariant that the k-th tool_result message is journal entry k,
 * so an extra NUMBERED entry would silently shift every stub's grep pointer by
 * one. Hence a "###" sub-heading rather than a "## [n]" one. */
static void journal_write_said(const char *label, const char *text) {
    if (!text || !*text) return;
    while (*text == ' ' || *text == '\n' || *text == '\t') text++;
    if (!*text) return;
    FILE *f = fopen(journal_path(), "a");
    if (!f) return;
    fprintf(f, "\n### %s before [%d]\n\n", label, g_journal_seq + 1);
    fwrite(text, 1, strlen(text), f);
    fputc('\n', f);
    fclose(f);
}

/* Both halves of a turn's output. On a reasoning model mid-tool-loop `text` is
 * empty every single round — the model emits a tool call and nothing else, and
 * every reason it had lives in the reasoning stream. Journaling only `text`
 * therefore recorded NOTHING across a whole 12-call run, which is precisely the
 * kind of run a journal exists for. model.c keeps the reasoning borrowed until
 * the next generation, which is long enough to write it here. */
static void journal_say(const char *text) {
    journal_write_said("thought", basi_last_reasoning());
    journal_write_said("said", text);
}

/* Replace the content of tool_result messages older than the most recent `keep`
 * with a stub. Returns how many were elided. The journal holds the full text, so
 * this loses nothing the model cannot grep back. This is the compaction reclaim
 * cannot do inside a single agentic turn. */
/* Results reach the model enveloped as {"name":"<tool>","content":...}, so the
 * tool that produced one can be recovered from the message itself. */
static bool envelope_tool_name(const char *c, char *out, size_t outlen) {
    static const char *pfx = "{\"name\":\"";
    if (!c || strncmp(c, pfx, strlen(pfx)) != 0) return false;
    const char *p = c + strlen(pfx);
    size_t k = 0;
    while (*p && *p != '"' && k + 1 < outlen) {
        if (*p == '\\' && p[1]) p++;          /* keep an escaped char, drop the slash */
        out[k++] = *p++;
    }
    out[k] = '\0';
    return k > 0;
}

/* Replace the content of tool_result messages older than the most recent `keep`
 * with a stub. Returns how many were elided. The journal holds the full text, so
 * this loses nothing the model cannot grep back. This is the compaction reclaim
 * cannot do inside a single agentic turn.
 *
 * The stub NAMES what it replaced. A constant one cost more than it saved: eliding
 * 77 results put 77 byte-identical sentences into the context — a block of exactly
 * repeated text, which is its own reason for a model to start repeating itself —
 * and stripped the model of any idea what it used to know. Told only that
 * "something" was elided it cannot target the grep the message recommends, so it
 * re-reads the file from scratch, refills the context, and forces the next
 * elision. Naming the entry breaks that cycle and keeps the stubs distinct. */
static void elide_one(BasiMsg *msg, int my_seq);

/* Old call/result pairs past the protected window are removed outright and
 * replaced by ONE marker pair naming the journal entries they held. A marker
 * result stands for entries #a..#b, so it counts as b-a+1 results when the
 * journal numbers are worked out. */
#define REMOVED_PREFIX "[BASI removed tool entries #"
static int result_weight(const char *c) {
    int a, b;
    if (c && strncmp(c, REMOVED_PREFIX, strlen(REMOVED_PREFIX)) == 0 &&
        sscanf(c + strlen(REMOVED_PREFIX), "%d-#%d", &a, &b) == 2 && b >= a)
        return b - a + 1;
    return 1;
}
static int elide_old_tool_results(BasiMsg *messages, size_t mc, int keep) {
    /* Journal entries are numbered in the order results were produced, so the
     * k-th tool_result message is journal entry k. Count forwards, elide
     * backwards, and a stub can name the exact entry to grep for. */
    int total = 0;
    for (size_t i = 0; i < mc; i++)
        if (messages[i].role && strcmp(messages[i].role, "tool_result") == 0)
            total += result_weight(messages[i].content);

    int seen = 0, elided = 0, seq = total + 1;
    for (size_t i = mc; i-- > 0; ) {
        const char *role = messages[i].role, *c = messages[i].content;
        if (!role || strcmp(role, "tool_result") != 0) continue;
        seq -= result_weight(c);
        int my_seq = seq;
        if (c && (strncmp(c, ELIDE_STUB_PREFIX, strlen(ELIDE_STUB_PREFIX)) == 0 ||
                  strncmp(c, REMOVED_PREFIX, strlen(REMOVED_PREFIX)) == 0)) continue;
        if (++seen <= keep) continue;

        elide_one(&messages[i], my_seq);
        elided++;
    }
    return elided;
}

/* Turn one tool_result into a stub that names its journal entry. */
static void elide_one(BasiMsg *msg, int my_seq) {
        const char *c = msg->content;
        char name[48], stub[400];
        size_t bytes = c ? strlen(c) : 0;
        if (envelope_tool_name(c, name, sizeof(name)))
            snprintf(stub, sizeof(stub),
                "%s: entry #%d was `%s`, %zu bytes. You HAVE already seen it — do not "
                "redo the call. To recall it: bash grep -A40 '## \\[%d\\] %s' %s]",
                ELIDE_STUB_PREFIX, my_seq, name, bytes, my_seq, name, journal_path());
        else
            snprintf(stub, sizeof(stub),
                "%s: entry #%d, %zu bytes. You HAVE already seen it — do not redo the "
                "call. To recall it: bash grep -A40 '## \\[%d\\]' %s]",
                ELIDE_STUB_PREFIX, my_seq, bytes, my_seq, journal_path());

        free((void *)msg->content);
        msg->content = strdup(stub);
}

/* OpenCode-style pruning: keep only the newest PRUNE_PROTECT tokens of TOOL
 * TRAFFIC in full, whatever the window, and stub the older ones (their full text
 * stays in the journal). Tool traffic is both halves: the results AND the calls,
 * because an agent that writes its experiments as inline scripts puts as many
 * bytes in its own calls as in their output (measured 2026-12-18: ~1 MB of
 * `python - <<EOF` per DeepSeek session, re-sent on every call, never trimmed).
 * The conversation itself (user turns, replies, reasoning) is never touched, so
 * a 1M-window model keeps its whole history. Acts only when it frees at least
 * PRUNE_MINIMUM tokens, so the prompt cache is broken rarely; the newest
 * ELIDE_KEEP_RECENT call/result pairs always stay. BASI_PRUNE_PROTECT=0 turns it
 * off. Tokens are estimated as bytes/4, like the rest of the accounting. */
#define PRUNE_PROTECT_DEFAULT 40000
#define PRUNE_MINIMUM         20000
#define PRUNE_SMALL_BYTES     1024     /* not worth a stub: about its own size */
#define ELIDED_CALL_MARK      "[earlier call elided"

static bool is_tool_role(const char *role) {
    return role && (strcmp(role, "tool_result") == 0 || strcmp(role, "tool_call") == 0);
}
static bool already_stubbed(const char *c) {
    return c && (strncmp(c, ELIDE_STUB_PREFIX, strlen(ELIDE_STUB_PREFIX)) == 0 ||
                 strstr(c, ELIDED_CALL_MARK) != NULL ||
                 strstr(c, "BASI removed tool entries #") != NULL);
}

/* Replace a tool_call's arguments with a pointer to its journal entry. Stays a
 * valid call envelope, so the API still sees a call paired with its result. */
static void elide_call(BasiMsg *msg, int my_seq) {
    char name[48], stub[512];
    size_t bytes = msg->content ? strlen(msg->content) : 0;
    if (!envelope_tool_name(msg->content, name, sizeof(name))) snprintf(name, sizeof(name), "tool");
    snprintf(stub, sizeof(stub),
        "{\"name\":\"%s\",\"arguments\":{\"note\":\"%s: entry #%d, %zu bytes. You already ran it. "
        "To recall it: bash grep -A60 '## \\\\[%d\\\\] %s' %s\"}}",
        name, ELIDED_CALL_MARK, my_seq, bytes, my_seq, name, journal_path());
    free((void *)msg->content);
    msg->content = strdup(stub);
}

/* Walk tool messages newest-first. A result carries journal number `seq`; its
 * call sits just before it and shares the number. */
static int prune_old_tool_outputs(BasiMsg *messages, size_t mc) {
    int protect = PRUNE_PROTECT_DEFAULT;
    const char *e = getenv("BASI_PRUNE_PROTECT");
    if (e && *e) protect = atoi(e);
    if (protect <= 0) return 0;

    int total = 0;
    for (size_t i = 0; i < mc; i++)
        if (messages[i].role && strcmp(messages[i].role, "tool_result") == 0)
            total += result_weight(messages[i].content);

    for (int pass = 0; pass < 2; pass++) {
        long kept = 0, reclaim = 0;
        int seq = total + 1, elided = 0;
        for (size_t i = mc; i-- > 0; ) {
            const char *role = messages[i].role, *c = messages[i].content;
            if (!is_tool_role(role)) continue;
            bool is_result = strcmp(role, "tool_result") == 0;
            if (is_result) seq -= result_weight(c);
            int my_seq = seq;                       /* a call shares its result's number */
            if (!c || already_stubbed(c)) continue;
            long t = (long) strlen(c) / 4;
            if (my_seq > total - ELIDE_KEEP_RECENT) { kept += t; continue; }
            if (kept + t <= protect) { kept += t; continue; }
            kept = protect;
            if (strlen(c) < PRUNE_SMALL_BYTES) continue;
            if (pass == 0) { reclaim += t; continue; }
            if (is_result) elide_one(&messages[i], my_seq);
            else           elide_call(&messages[i], my_seq);
            elided++;
        }
        if (pass == 0) {
            long minimum = PRUNE_MINIMUM < protect / 2 ? PRUNE_MINIMUM : protect / 2;
            if (reclaim < minimum) return 0;
        } else {
            return elided;
        }
    }
    return 0;
}

/* Past the protected tool window, remove old call/result pairs outright.
 * Stubs alone still pile up (one per call, plus every small item that was
 * never worth a stub), so a long session kept growing. Each run of old pairs
 * becomes ONE marker pair naming the journal entries it held; the journal
 * keeps every call and result, so nothing is lost. Only acts once at least
 * COLLAPSE_MIN_PAIRS pairs would go, so the prompt cache breaks rarely. */
#define COLLAPSE_MIN_PAIRS 40
static int collapse_old_tool_pairs(BasiMsg *messages, size_t *mcp) {
    size_t mc = *mcp;
    int protect = PRUNE_PROTECT_DEFAULT;
    const char *e = getenv("BASI_PRUNE_PROTECT");
    if (e && *e) protect = atoi(e);
    if (protect <= 0 || mc < 4) return 0;

    /* journal range of every result, counted forwards */
    int *lo = calloc(mc, sizeof(int)), *hi = calloc(mc, sizeof(int));
    if (!lo || !hi) { free(lo); free(hi); return 0; }
    int total = 0;
    for (size_t i = 0; i < mc; i++)
        if (messages[i].role && strcmp(messages[i].role, "tool_result") == 0) {
            int w = result_weight(messages[i].content);
            lo[i] = total + 1; total += w; hi[i] = total;
        }

    /* newest-first: find where the protected window starts */
    long kept = 0;
    size_t old_end = 0;                       /* messages [0, old_end) are old */
    bool found = false;
    for (size_t i = mc; i-- > 0; ) {
        const char *role = messages[i].role, *c = messages[i].content;
        if (!is_tool_role(role)) continue;
        int my_seq = strcmp(role, "tool_result") == 0 ? hi[i]
                   : (i + 1 < mc ? hi[i + 1] : total);
        long t = c ? (long) strlen(c) / 4 : 0;
        if (my_seq > total - ELIDE_KEEP_RECENT || kept + t <= protect) { kept += t; continue; }
        old_end = i + 1; found = true; break;
    }
    if (!found) { free(lo); free(hi); return 0; }
    /* keep a pair whole: if the boundary splits call|result, leave the call */
    if (old_end > 0 && old_end < mc && messages[old_end - 1].role &&
        strcmp(messages[old_end - 1].role, "tool_call") == 0) old_end--;

    /* count removable pairs first */
    int removable = 0;
    for (size_t i = 0; i + 1 < old_end; i++) {
        if (!messages[i].role || strcmp(messages[i].role, "tool_call") != 0) continue;
        if (!messages[i + 1].role || strcmp(messages[i + 1].role, "tool_result") != 0) continue;
        if (i + 2 < mc && messages[i + 2].role && strcmp(messages[i + 2].role, "image") == 0) continue;
        if (result_weight(messages[i + 1].content) == 1) removable++;
    }
    int min_pairs = COLLAPSE_MIN_PAIRS;
    const char *mp = getenv("BASI_COLLAPSE_MIN");      /* tests only */
    if (mp && *mp && atoi(mp) > 0) min_pairs = atoi(mp);
    if (removable < min_pairs) { free(lo); free(hi); return 0; }

    /* rewrite in place */
    size_t w = 0;
    int removed = 0;
    for (size_t i = 0; i < mc; ) {
        bool pair = i + 1 < old_end
            && messages[i].role && strcmp(messages[i].role, "tool_call") == 0
            && messages[i + 1].role && strcmp(messages[i + 1].role, "tool_result") == 0
            && !(i + 2 < mc && messages[i + 2].role && strcmp(messages[i + 2].role, "image") == 0);
        if (!pair) { messages[w++] = messages[i++]; continue; }
        /* a run of consecutive pairs */
        size_t j = i;
        int a = lo[i + 1], b = hi[i + 1], n = 0;
        while (j + 1 < old_end
               && messages[j].role && strcmp(messages[j].role, "tool_call") == 0
               && messages[j + 1].role && strcmp(messages[j + 1].role, "tool_result") == 0
               && !(j + 2 < mc && messages[j + 2].role && strcmp(messages[j + 2].role, "image") == 0)) {
            b = hi[j + 1];
            n += hi[j + 1] - lo[j + 1] + 1;
            j += 2;
        }
        if (j - i == 2 && result_weight(messages[i + 1].content) > 1) {
            /* a lone marker already: keep it as is */
            messages[w++] = messages[i]; messages[w++] = messages[i + 1];
            i = j; continue;
        }
        for (size_t k = i; k < j; k++) free((void *) messages[k].content);
        char call[512], res[1024];
        snprintf(call, sizeof call,
            "{\"name\":\"bash\",\"arguments\":{\"command\":\"# BASI removed tool entries #%d-#%d from the context\"}}",
            a, b);
        snprintf(res, sizeof res,
            REMOVED_PREFIX "%d-#%d: %d earlier tool calls and their results were removed from the "
            "context to keep it small. You already ran them; do not redo them. Every call and result "
            "is in %s. To recall entry #k: bash grep -A60 '## \\[k\\]' %s]",
            a, b, n, journal_path(), journal_path());
        messages[w].role = messages[i].role;     messages[w++].content = strdup(call);
        messages[w].role = messages[i + 1].role; messages[w++].content = strdup(res);
        removed += (int) (j - i) / 2;
        i = j;
    }
    *mcp = w;
    free(lo); free(hi);
    return removed;
}

static void run_agentic_turn(char *user_input,
        bool native_tools, char *formatted_buf,
        BasiMsg **messages_p, size_t *msg_count_p,
        size_t *msg_cap_p, FILE *session_fp, size_t *prev_len_p,
        size_t *session_prompt_tokens_p, size_t *session_gen_tokens_p) {
    #define messages  (*messages_p)
    #define msg_count (*msg_count_p)
    #define prev_len  (*prev_len_p)
    #define session_prompt_tokens (*session_prompt_tokens_p)
    #define session_gen_tokens    (*session_gen_tokens_p)
    #define ADD_MESSAGE(role_str, content_str) \
        repl_add_message(messages_p, msg_count_p, msg_cap_p, session_fp, (role_str), (content_str))
        /* Recompute the date every turn and ride it in with the user message.
           The system prompt is decoded once and cached, so only tokens added now
           reach the model — this keeps "today" correct on sessions left open for
           days or resumed weeks later. */
        char today[16];
        {
            time_t now = time(NULL);
            struct tm *t = localtime(&now);
            strftime(today, sizeof(today), "%Y-%m-%d", t);
        }

        /* Local telemetry for this turn (see telemetry.h): what happened, never
           what was said. Rounds are counted separately from tool_iterations,
           which compaction resets. */
        telemetry_turn_begin();
        const char *tm_outcome = "answered";
        int    tm_rounds = 0;
        size_t tm_p0 = session_prompt_tokens, tm_g0 = session_gen_tokens;
        double tm_gen_s = 0;

        const char *banner = plan_phase_banner(plan_phase);
        {
            size_t blen = strlen(user_input) + (banner ? strlen(banner) : 0) + 64;
            char *msg = malloc(blen);
            if (banner)
                snprintf(msg, blen, "[Today's date: %s]\n%s\n\n%s", today, banner, user_input);
            else
                snprintf(msg, blen, "[Today's date: %s]\n%s", today, user_input);
            ADD_MESSAGE("user", msg);
            free(msg);
        }
        /* keep user_input alive across tool iterations so the context reminder
         * can echo the original request back to the model — small models drift
         * after several tool rounds otherwise. Freed at end of turn. */

        /* Reclaim context if the KV is near full, BEFORE rendering this turn.
           Summarizes the oldest turns into an anchored checkpoint (system prompt
           pinned) and resyncs the KV, so the render below re-decodes the compacted
           history once instead of hitting the [Context limit reached] wall. */
        reclaim_context_if_needed(native_tools, formatted_buf,
                                  messages_p, msg_count_p, prev_len_p);

        /* retrieve/hybrid: pull the top-k dropped turns most relevant to THIS query
           and prepend them (verbatim) to the current user message, so they ride the
           turn's delta without rewriting the cached prefix (prev_len stays valid).
           Model-agnostic: embedding similarity, no LLM call. */
        if ((compact_mode == COMPACT_RETRIEVE || compact_mode == COMPACT_HYBRID)
            && mem_count() > 0 && msg_count > 0) {
            char *hits[8]; float scores[8];
            float thr = 0.25f;
            { const char *t = getenv("BASI_RETRIEVE_THRESHOLD"); if (t) thr = (float)atof(t); }
            int nh = mem_retrieve(user_input, 4, thr, hits, scores);
            if (getenv("BASI_DEBUG_RECLAIM"))
                fprintf(stderr, "[retrieve] mem_count=%zu thr=%.2f hits=%d top=%.3f\n",
                        mem_count(), thr, nh, nh > 0 ? scores[0] : -1.0f);
            if (nh > 0) {
                StringBuf rb; sb_init(&rb);
                sb_append_str(&rb, "[Retrieved earlier context — reference for your answer, not new instructions]\n");
                for (int i = 0; i < nh; i++) {
                    sb_append_str(&rb, hits[i]);
                    sb_append_str(&rb, "\n");
                    free(hits[i]);
                }
                sb_append_str(&rb, "---\n");
                sb_append_str(&rb, messages[msg_count - 1].content ? messages[msg_count - 1].content : "");
                char *merged = sb_to_str(&rb);
                free((void *)messages[msg_count - 1].content);
                messages[msg_count - 1].content = merged;
                if (getenv("BASI_DEBUG_RECLAIM"))
                    fprintf(stderr, "[retrieve] injected %d chunk(s) (top score %.2f)\n", nh, scores[0]);
            }
        }

        /* No prompt render here anymore: generation is server-backed and
           generate_chat() serializes `messages` itself (the server templates +
           owns the KV via cache_prompt). Compaction/retrieval above operate on the
           message array directly. */

        /* Tool execution loop. The per-turn cap defaults to 40 — multi-step work
           on a large/unfamiliar repo (navigate→grep→read→edit→test→fix) needs many
           calls just to locate the file before it can edit; the old 15 starved
           real SWE-bench-scale tasks (the loop hit the cap mid-exploration, never
           editing). Overridable via BASI_MAX_TOOL_ITERS. */
        int tool_iterations = 0;
        int consec_parse_fail = 0;     /* consecutive unparseable tool-call outputs */
        int max_tool_iterations = 40;
        /* The iteration cap used to double as a context-overflow guard; now that
           elision bounds context, a compaction event resets the counter (it means
           the agent did real work and earned fresh room). max_elision_resets is the
           remaining backstop against a loop that keeps eliding without converging. */
        int elision_resets = 0;
        int max_elision_resets = 12;

        /* Re-read dedup: hashes of substantial tool results already returned this turn.
           A tool call that returns bytes identical to one of these fed the model nothing
           new, so its context copy is replaced with a nudge to act instead of re-reading
           (a phase was measured re-reading .basi/findings.md 8x without ever editing). */
        unsigned long seen_results[256];
        int n_seen_results = 0;
        line_seen_reset();          /* line-level view of the same, per turn */

        /* Repeat detector. The re-read dedup above is keyed on the RESULT and only
           fires above 200 bytes, so a SHORT command that keeps failing identically
           slips straight past it: measured 2026-08-01, an agent issued the same
           `export LD_LIBRARY_PATH=… && llama-bench` 30+ times against the same
           6-line error and burned its whole turn budget without ever changing
           approach. This keys on the CALL (name+arguments) instead, and escalates:
           warn on the 2nd identical call, stop the turn on the 5th. Repeating a
           call that already failed cannot produce new information. */
        unsigned long seen_calls[128];
        unsigned long seen_calls_res[128];   /* last result hash seen for that call */
        int           seen_calls_n[128];
        int           n_seen_calls    = 0;
        const int     repeat_warn     = 2;
        const int     repeat_give_up  = 5;

        /* Named-tool gate. A run was handed the literal command line to render
           three views and told "then call view_image and JUDGE THE PICTURE". It
           rendered nothing and looked nothing: 16 tool calls, six reads, six
           greps, zero looks. Nothing in the loop noticed, because the loop has
           no opinion about what the request asked for.
           This is the exact, non-guessing half of noticing: if the prompt names
           an actual tool and that tool has still not been called after a patient
           number of rounds, say so ONCE. Only names containing '_' qualify —
           "read"/"edit"/"grep"/"head" are ordinary English and would fire on
           almost every prompt, while "view_image" in a prompt can only mean one
           thing. Once, never repeatedly: a nudge re-sent every round is itself
           repeated text in the context, which is the failure mode the elision
           work exists to prevent. */
        const char *asked_tools[4]; int n_asked = 0;
        char        called_tools[24][40]; int n_called = 0;
        bool        gate_fired = false;
        int         gate_after = 8;          /* tool calls of patience */
        { const char *g = getenv("BASI_GATE_AFTER");
          if (g) { int v = atoi(g); if (v > 0 && v <= 100) gate_after = v; } }
        {
            int ntd = 0;
            const BasiToolDef *td = basi_tool_defs(&ntd);
            for (int i = 0; i < ntd && n_asked < 4; i++) {
                if (!td[i].name || !strchr(td[i].name, '_')) continue;
                /* Never nudge toward a tool this session scoped away with --tools:
                   the model would be told to call something it cannot see. */
                if (active_tool_subset && *active_tool_subset &&
                    !strstr(active_tool_subset, td[i].name)) continue;
                if (strstr(user_input, td[i].name)) asked_tools[n_asked++] = td[i].name;
            }
        }
        {
            const char *mi = getenv("BASI_MAX_TOOL_ITERS");
            if (mi) { int v = atoi(mi); if (v > 0 && v <= 200) max_tool_iterations = v; }
            const char *mr = getenv("BASI_MAX_ELISION_RESETS");
            if (mr) { int v = atoi(mr); if (v >= 0 && v <= 100) max_elision_resets = v; }
        }

        while (tool_iterations < max_tool_iterations) {
            /* a Ctrl+C while the last tool ran: stop before the next generation */
            if (tool_iterations > 0 && generation_interrupted) { tm_outcome = "interrupted"; break; }
            tool_iterations++;
            tm_rounds++;

            /* Reclaim INSIDE the tool loop too. A long agentic turn is one user
               turn with many tool calls, each appending a result — without an
               in-loop reclaim that history accumulates until the server's context
               overflows. Compaction rewrites the message array; generate_chat()
               re-serializes it next iteration, so no re-render is needed here. */
            if (tool_iterations > 1)
                reclaim_context_if_needed(native_tools,
                                          formatted_buf, messages_p, msg_count_p, prev_len_p);

            /* reclaim above cuts only at user boundaries, of which a single
               agentic turn has none — so once the window is tight, elide OLD
               tool RESULTS (which are what actually fill it) down to journal
               stubs. Keeps context bounded where reclaim structurally cannot. */
            {
                int p = prune_old_tool_outputs(*messages_p, *msg_count_p);
                if (p > 0)
                    printf("\033[33m[Context: pruned %d old tool call(s)/output(s) past the newest tool-traffic window -> %s; grep to recall]\033[0m\n",
                           p, journal_path());
                int r = collapse_old_tool_pairs(*messages_p, msg_count_p);
                if (r > 0)
                    printf("\033[33m[Context: removed %d old tool call/result pair(s) -> %s; grep to recall]\033[0m\n",
                           r, journal_path());
            }
            if (context_used_tokens() > (basi_srv_ctx_total * 3) / 4) {
                int e = elide_old_tool_results(*messages_p, *msg_count_p, ELIDE_KEEP_RECENT);
                if (e > 0) {
                    printf("\033[33m[Context: elided %d old tool result(s) -> %s; grep to recall]\033[0m\n",
                           e, journal_path());
                    /* Compaction => the agent filled the window with real work and now
                       has room again; refresh the iteration budget so the cap (meant to
                       bound context) does not kill a productive long task. Bounded by
                       max_elision_resets so a non-converging loop still terminates. */
                    if (elision_resets < max_elision_resets) {
                        elision_resets++;
                        tool_iterations = 0;
                        printf("\033[33m[Tool budget refreshed after compaction (reset %d/%d)]\033[0m\n",
                               elision_resets, max_elision_resets);
                    }
                }
            }

            /* Server-chat path (item 6b, opt-in via BASI_SERVER_CHAT): the server
               templates from the message array, owns the tool grammar, and returns
               STRUCTURED tool calls — so we skip the rendered prompt, the grammar
               reset, and the PEG parse. The prompt/delta above is still built (its
               cost goes away in phase c); we just don't use it here. */
            /* Server mode drives generation through /v1/chat/completions by default
               now (the server owns templating + grammar + tool parsing). The old
               /completion path is still reachable during the teardown via
               BASI_SERVER_COMPLETION=1. */
            BasiToolCall *ncalls = NULL;
            int n_ncalls = 0;
            generation_interrupted = 0;
            setup_sigint_handler();
            GenerateResult result = generate_chat(messages, msg_count, &ncalls, &n_ncalls);
            if (generation_interrupted) tm_outcome = "interrupted";
            tm_gen_s += result.gen_time_s;
            journal_say(result.text);   /* what it said, beside what it did */
            basi_srv_ctx_used = (int) result.prompt_tokens;   /* honest ctx meter from usage */
            reset_sigint_handler();
            session_prompt_tokens += result.prompt_tokens;
            session_gen_tokens    += result.gen_tokens;
            session_reasoning_tokens += result.reasoning_tokens;
            double turn_usd = cost_add_turn(result.prompt_tokens,
                                            result.cached_tokens, result.gen_tokens);

            /* Performance metrics */
            /* The server's own prefill rate (over the tokens it actually evaluated).
               Displays identically to the old prompt_tokens/prompt_time_s form, which
               algebraically reduced to this same figure — the difference is that
               prompt_time_s is now a real duration rather than a reconstruction. */
            double prompt_tps = result.prompt_tps;
            double gen_tps = result.gen_time_s > 0
                ? result.gen_tokens / result.gen_time_s : 0;
            char meter[80];
            format_context_meter(meter, sizeof meter);
            /* Cost per turn AND running total: on a stateless API the per-turn
               figure climbs as the history grows, and only seeing both makes that
               visible while the session is still short enough to act on. */
            char cost_note[64] = "";
            if (pricing_known) {
                char t[24], s[24];
                fmt_usd(t, sizeof t, turn_usd);
                fmt_usd(s, sizeof s, session_cost_usd);
                snprintf(cost_note, sizeof cost_note, " | %s turn, %s total", t, s);
            }
            printf("\033[90m[ Prompt: %.1f t/s | Generation: %.1f t/s | %s%s ]\033[0m\n",
                   prompt_tps, gen_tps, meter, cost_note);
            fflush(stdout);
            statusbar_draw();   /* refresh the pinned ctx meter after this turn */

            /* Ctrl+C or a second Esc stopped this response: end the turn here rather
               than run the tool call it may have started (or loop on). */
            if (generation_interrupted) {
                if (ncalls) basi_free_tool_calls(ncalls, n_ncalls);
                tm_outcome = "interrupted";
                ADD_MESSAGE("assistant", (result.text && result.text[0]) ? result.text : "[interrupted]");
                free(result.text);
                break;
            }

            /* Detect a tool call: native function-calling if the model's
               template supports it, else the legacy <tool> tag. Both resolve
               to a command string that execute_tool() runs (reusing all
               dispatch + plan-phase gating). */
            char *cmd_str = NULL;          /* legacy <tool> path: command for execute_tool */
            char *unknown_tool = NULL;     /* malloc'd name if a native call hit an unknown tool */
            char *tool_result = NULL;      /* native path computes this directly */
            char *call_env = NULL;         /* native: structured assistant tool-call envelope */
            char *call_name = NULL;        /* native: tool name, for the result envelope */
            bool have_call = false;
            unsigned long call_sig = 0;    /* name+args hash, for the repeat detector */

            /* Structured tool calls come straight from the server (one per turn). */
            if (n_ncalls > 0) {
                const char *nm = ncalls[0].name ? ncalls[0].name : "?";
                print_tool_activity(nm, ncalls[0].arguments);
                /* Structured dispatch: parsed JSON args go straight to the
                   handlers, never round-tripped through a shell string. */
                tool_result = execute_tool_native(ncalls[0].name, ncalls[0].arguments);
                if (getenv("BASI_DEBUG_TOOLS"))
                    fprintf(stderr, "[tool] name=%s args=%s\n  -> result=%.160s\n",
                            nm, ncalls[0].arguments ? ncalls[0].arguments : "(null)",
                            tool_result ? tool_result : "(null)");
                if (!tool_result) unknown_tool = strdup(nm);
                call_name = strdup(nm);
                call_env  = tool_call_envelope(ncalls[0].name, ncalls[0].arguments);
                /* Signature captured here: ncalls is freed before the check below. */
                call_sig  = tool_result_hash(nm) * 31u +
                            tool_result_hash(ncalls[0].arguments ? ncalls[0].arguments : "");
                have_call = true;
            }

            if (have_call) {
                consec_parse_fail = 0;         /* parseable call — reset the retry counter */
                if (cmd_str) {                 /* legacy path: build → execute */
                    print_tool_activity_raw(cmd_str);
                    tool_result = execute_tool(cmd_str);
                    free(cmd_str);
                } else if (!tool_result) {     /* native path hit an unknown tool */
                    tool_result = malloc(256);
                    snprintf(tool_result, 256,
                        "Error: unknown tool '%s' — it is not one of the available functions.", unknown_tool);
                    /* activity header already shown; the red result sub-line reports it */
                }
                free(unknown_tool);
                if (ncalls) basi_free_tool_calls(ncalls, n_ncalls);

                /* Journal the FULL result before truncation, so the on-disk log
                   is lossless even when the in-context copy is trimmed or later
                   elided. The model can grep it to recall anything. */
                journal_append(call_name, call_env, tool_result);

                /* Remember which tools this turn has actually used (named-tool gate). */
                if (call_name && n_called < 24) {
                    bool known = false;
                    for (int i = 0; i < n_called; i++)
                        if (strcmp(called_tools[i], call_name) == 0) { known = true; break; }
                    if (!known) {
                        snprintf(called_tools[n_called], sizeof(called_tools[0]), "%s", call_name);
                        n_called++;
                    }
                }

                /* Repeat detector (see seen_calls above). Keyed on the call, not the
                   result, and with no size floor — the failure mode it exists for is a
                   short error repeated forever. The result is kept and the warning
                   appended, never substituted: the model still needs to see the error
                   in order to change course. */
                if (call_sig) {
                    /* Re-issuing the SAME command is only a flail if it also returns the
                       SAME answer. Repeating a benchmark or a stochastic simulation to
                       build a sample is correct science, and an earlier version of this
                       check killed a physics run at iteration 23/150 for doing exactly
                       that. So escalate only when call AND result are both unchanged;
                       a differing result means the call is still producing information,
                       and the counter restarts. */
                    unsigned long res_h = tool_result_hash(tool_result ? tool_result : "");
                    int idx = -1;
                    for (int i = 0; i < n_seen_calls; i++)
                        if (seen_calls[i] == call_sig) { idx = i; break; }
                    if (idx < 0) {
                        if (n_seen_calls < (int)(sizeof(seen_calls)/sizeof(seen_calls[0]))) {
                            seen_calls[n_seen_calls]     = call_sig;
                            seen_calls_res[n_seen_calls] = res_h;
                            seen_calls_n[n_seen_calls]   = 1;
                            n_seen_calls++;
                        }
                    } else if (seen_calls_res[idx] != res_h) {
                        seen_calls_res[idx] = res_h;   /* new information — not stuck */
                        seen_calls_n[idx]   = 1;
                    } else if (++seen_calls_n[idx] >= repeat_warn) {
                        int c = seen_calls_n[idx];
                        const char *body = tool_result ? tool_result : "";
                        size_t n = strlen(body) + 400;
                        char *w = malloc(n);
                        if (w) {
                            snprintf(w, n,
                                "%s\n\n[REPEAT: you have issued this exact call %d times and "
                                "received the SAME result each time. It will not change. Do NOT "
                                "issue it again — change the approach, or say plainly that you "
                                "are blocked and why.]", body, c);
                            free(tool_result);
                            tool_result = w;
                        }
                        if (c >= repeat_give_up) {
                            printf("\033[1;31m[repeat: same call %d× — ending the turn, "
                                   "the loop is not progressing]\033[0m\n", c);
                            /* Exhaust the budget rather than break: the rest of this
                               iteration still frees call_name/call_env normally. */
                            tool_iterations = max_tool_iterations;
                            tm_outcome = "repeat_stopped";
                        } else {
                            printf("\033[33m[repeat: same call %d× — nudging]\033[0m\n", c);
                        }
                        fflush(stdout);
                    }
                }

                /* Truncate tool result if too large — line-aware, head+tail.
                   The dim "└ <summary>" sub-line (printed below) reports the outcome
                   (and any trim) directly under the activity header. */
                char full_out[160];
                snprintf(full_out, sizeof full_out, ".basi/tool-output-%d-%d.txt",
                         (int) getpid(), g_journal_seq);
                bool file_view = false;
                if (call_name && strcmp(call_name, "bash") == 0 && call_env) {
                    char *cmd = jx_get_string(call_env, "arguments.command");
                    file_view = is_file_view_command(cmd);
                    free(cmd);
                }
                /* read and sessions page themselves inside the read window; a
                   bash file view is paged the same way. Everything else keeps the
                   8 KB head+tail cut. */
                bool paged = file_view || (call_name && (strcmp(call_name, "read") == 0 ||
                                                         strcmp(call_name, "sessions") == 0));
                size_t dropped = truncate_tool_result(tool_result,
                        paged ? READ_WINDOW_LINES + 10 : TOOL_RESULT_HEAD_LINES,
                        paged ? -1 : TOOL_RESULT_TAIL_LINES,
                        paged ? read_window_max_bytes() + 1024 : TOOL_RESULT_MAX_BYTES,
                        full_out);

                /* Re-read dedup: if this substantial result is byte-identical to one the
                   model already received this turn, re-reading it added nothing — replace
                   its context copy with a nudge to act, so a phase cannot burn its budget
                   re-reading one file. Journaled above first, so the log stays lossless.
                   It runs AFTER the truncation, on what the model actually receives.
                   Run before it, every line of the cut middle was recorded as seen, so
                   the one read that could recover it was refused as "NEARLY ALL of this
                   was in an earlier result". Measured on a paper whose method section
                   had been cut: the model asked for exactly those lines and was told it
                   already had them. */
                if (tool_result && strlen(tool_result) > 200) {
                    unsigned long h = tool_result_hash(tool_result);
                    bool exact = false;
                    for (int i = 0; i < n_seen_results; i++)
                        if (seen_results[i] == h) { exact = true; break; }

                    /* Byte-identical is the easy case and the rare one. The costly
                       case is a re-page: the same file at a shifted offset, mostly
                       familiar, byte-distinct every time. Require a big page before
                       judging on the ratio, so a short verification read around an
                       edit still comes back in full — that one is legitimate. */
                    int nlines = 0;
                    double seen_frac = lines_already_seen(tool_result, &nlines);
                    bool repage = (nlines >= 40 && seen_frac >= 0.85);

                    if (exact || repage) {
                        char nudge[480];
                        snprintf(nudge, sizeof(nudge),
                            "[%s — you already have this content. Reading it again spends context "
                            "without adding anything, and a full context is what forces the elision "
                            "that takes your earlier reads away. Do NOT read it again: act on what "
                            "you know (make the edit, run the build), read a DIFFERENT file, or "
                            "grep %s for one specific detail.]",
                            exact ? "IDENTICAL to a result you already have"
                                  : "NEARLY ALL of this was in an earlier result",
                            journal_path());
                        free(tool_result);
                        tool_result = strdup(nudge);
                        dropped = 0;               /* the nudge itself is not trimmed */
                        printf("\033[33m[dedup: %s re-read — nudging toward action]\033[0m\n",
                               exact ? "identical" : "overlapping");
                        fflush(stdout);
                    } else if (n_seen_results < (int)(sizeof(seen_results)/sizeof(seen_results[0]))) {
                        seen_results[n_seen_results++] = h;
                    }
                }

                /* Named-tool gate: the request named a tool by name and, this
                   many rounds in, it has still never been called. Say it once,
                   attached to the result the model is already reading. */
                if (!gate_fired && n_asked > 0 && tool_iterations >= gate_after && tool_result) {
                    const char *missing = NULL;
                    for (int a = 0; a < n_asked && !missing; a++) {
                        bool used = false;
                        for (int i = 0; i < n_called; i++)
                            if (strcmp(called_tools[i], asked_tools[a]) == 0) { used = true; break; }
                        if (!used) missing = asked_tools[a];
                    }
                    if (missing) {
                        gate_fired = true;
                        StringBuf g; sb_init(&g);
                        sb_append_str(&g, tool_result);
                        char note[400];
                        snprintf(note, sizeof note,
                            "\n\n[GATE: the request asks you to use `%s`, and %d tool calls in "
                            "you have not called it once. It is available to you right now. "
                            "Call it, or say plainly why you cannot — do not keep investigating "
                            "around it.]", missing, tool_iterations);
                        sb_append_str(&g, note);
                        free(tool_result);
                        tool_result = sb_to_str(&g);
                        printf("\033[33m[gate: `%s` requested but never called after %d rounds "
                               "— nudging once]\033[0m\n", missing, tool_iterations);
                        fflush(stdout);
                    }
                }

                print_tool_result_line(tool_result, dropped);

                /* context_used_tokens() reads the server's tracked prompt count in
                   server mode, or the local KV otherwise — so the budget hint the
                   model sees is honest in both. */
                int used = context_used_tokens();
                int remaining = basi_srv_ctx_total - used;

                if (native_tools) {
                    /* Structured round-trip: the assistant's tool call and the
                       result are stored as structured turns (decoded by the
                       chat_tmpl shim into common_chat tool_calls / a tool
                       message), so EVERY model's template renders the call and
                       its response — a bare role:"tool" content message is
                       dropped by some templates (e.g. Gemma). */
                    StringBuf tr;
                    sb_init(&tr);
                    sb_append_str(&tr, tool_result);
                    /* Restate the original request, exactly as the legacy path below
                       already does. Without it a long native-mode turn loses its goal:
                       elision rewrites old tool results into "grep the journal" stubs,
                       so after enough rounds the model sees one distant user message
                       and a wall of stubs. Measured 2026-08-02 — two calls after
                       eliding 35 results, a 35B local model answered "you haven't
                       asked a specific question yet. What would you like me to do?"
                       and ended a study it was halfway through. The user message is
                       never elided (elide_old_tool_results only touches tool_result),
                       so this is drift, not loss, and an echo is enough to fix it. */
                    char budget[512];
                    snprintf(budget, sizeof(budget),
                        "\n[Context: %d/%d tokens used, %d remaining. Answer now if "
                        "remaining < 8000. Original request: \"%.180s\"]",
                        used, basi_srv_ctx_total, remaining, user_input);
                    sb_append_str(&tr, budget);
                    char *res_env = tool_result_envelope(call_name, sb_to_str(&tr));
                    sb_free(&tr);
                    ADD_MESSAGE("tool_call", call_env);     /* assistant: the call */
                    ADD_MESSAGE("tool_result", res_env);    /* tool: the result   */
                    /* view_image parked pixels for us. They have to ride in a
                       user message — the tool result above can only carry text —
                       and it must come AFTER that result so the call/result pair
                       stays adjacent, which the API requires. */
                    if (g_pending_image) {
                        ADD_MESSAGE("image", g_pending_image);
                        free(g_pending_image);
                        g_pending_image = NULL;
                    }
                    free(res_env);
                    free(result.text);
                } else {
                    /* Legacy <tool> path: raw assistant text + a user-wrapped
                       <tool_result> block (unchanged). */
                    ADD_MESSAGE("assistant", result.text);
                    free(result.text);
                    StringBuf tool_resp;
                    sb_init(&tool_resp);
                    sb_append_str(&tool_resp, "<tool_result>\n");
                    sb_append_str(&tool_resp, tool_result);
                    char budget[512];
                    snprintf(budget, sizeof(budget),
                        "\n</tool_result>\n[Context: %d/%d tokens used, %d remaining. "
                        "Original request: \"%.180s\". You MUST answer now if remaining < 8000.]",
                        used, basi_srv_ctx_total, remaining, user_input);
                    sb_append_str(&tool_resp, budget);
                    ADD_MESSAGE("user", sb_to_str(&tool_resp));
                    sb_free(&tool_resp);
                }
                free(call_env);     /* native built it; NULL (safe) on legacy */
                free(call_name);
                free(tool_result);

                /* The tool call + result were appended to `messages`; generate_chat()
                   re-serializes them next iteration. No re-render needed. */
                printf("\n");
                fflush(stdout);
            } else {
                if (ncalls) basi_free_tool_calls(ncalls, n_ncalls);
                /* Distinguish a genuine final answer from a MALFORMED tool call
                   (tool-format degeneration, e.g. <function=read>…</parameter></parameter>
                   that common_chat_peg_parse rejects). If the output shows a tool-call
                   attempt, don't end the turn — nudge the model to re-emit a valid call
                   and keep looping. Bounded by a small consecutive-failure cap so a
                   persistently-degenerate model still terminates. */
                /* The request came back with nothing at all because the provider
                   refused the image. Ending the turn here throws away everything
                   the run has done — measured once at 11 calls, a build and three
                   renders. Strip the image, say why, and keep going. */
                if (srvchat_vision_unsupported() &&
                    demote_image_messages(messages, msg_count) > 0 &&
                    tool_iterations < max_tool_iterations) {
                    printf("\033[33m[vision: this model cannot accept images — image "
                           "dropped, continuing without it]\033[0m\n");
                    fflush(stdout);
                    ADD_MESSAGE("user",
                        "That image could not be sent: this model has no vision. Do not call "
                        "view_image again. Continue the task using what the program PRINTS — "
                        "measured numbers, extents, pixel counts, assertions — and say plainly "
                        "in your write-up that the visual check could not be performed.");
                    free(result.text);
                    continue;
                }

                int looks_like_call = native_tools && result.text &&
                    (strstr(result.text, "<tool_call>") ||
                     strstr(result.text, "<function=") ||
                     strstr(result.text, "<tool>"));
                if (looks_like_call && ++consec_parse_fail <= 3 &&
                    tool_iterations < max_tool_iterations) {
                    printf("\033[33m[Tool call unparseable — re-emit requested (%d/3)]\033[0m\n",
                           consec_parse_fail);
                    fflush(stdout);
                    ADD_MESSAGE("assistant", result.text);
                    ADD_MESSAGE("user",
                        "Your last message looked like a tool call but could not be parsed "
                        "(malformed syntax / mismatched tags). Re-emit exactly ONE tool call in "
                        "the correct format with properly matched tags, or give your final answer "
                        "if the task is complete.");
                    free(result.text);
                    printf("\n");
                    fflush(stdout);
                    continue;   /* re-serialized from messages next iteration */
                }
                /* genuine final answer (or gave up after repeated parse failures) */
                if (consec_parse_fail > 3 && strcmp(tm_outcome, "answered") == 0)
                    tm_outcome = "parse_failed";
                ADD_MESSAGE("assistant", result.text);
                free(result.text);
                break;
            }
        }

        /* If we exhausted tool iterations, do one final generation for the answer.
         *
         * Tools MUST be withdrawn for it. Passing NULL for tc_out only discards
         * the parsed calls — it does not stop generate_chat from advertising the
         * tool list, so the model answers the only way it has been trained to and
         * emits another tool call. The structured call is then thrown away and
         * whatever lead-in sentence preceded it becomes the "final answer": a
         * capped run reported `Let me find the common directory and look at...`
         * as its deliverable after 40 rounds of real work. Clearing g_tools is
         * how deepsearch already suppresses tools for its own loop. */
        if (tool_iterations >= max_tool_iterations) {
            if (strcmp(tm_outcome, "answered") == 0) tm_outcome = "capped";
            printf("\033[90m[Tool budget exhausted — asking for a final answer]\033[0m\n");
            fflush(stdout);

            ADD_MESSAGE("user",
                "You have used this turn's tool budget, so no further tool calls are "
                "possible in THIS turn (the user's next message starts a fresh budget, with "
                "every tool available again). Answer now, from what you have already found. Give the best "
                "complete answer you can: state what you established, and where you were "
                "still uncertain, say so explicitly rather than leaving it out.");

            int n_saved_tools = 0;
            const BasiToolDef *saved_tools = basi_tool_defs(&n_saved_tools);
            basi_set_tools(NULL, 0);

            generation_interrupted = 0;
            setup_sigint_handler();
            GenerateResult final_result = generate_chat(messages, msg_count, NULL, NULL);
            if (generation_interrupted) tm_outcome = "interrupted";
            tm_gen_s += final_result.gen_time_s;
            basi_set_tools(saved_tools, n_saved_tools);
            basi_srv_ctx_used = (int) final_result.prompt_tokens;
            reset_sigint_handler();
            session_prompt_tokens += final_result.prompt_tokens;
            session_gen_tokens    += final_result.gen_tokens;
            session_reasoning_tokens += final_result.reasoning_tokens;
            double final_usd = cost_add_turn(final_result.prompt_tokens,
                                             final_result.cached_tokens, final_result.gen_tokens);

            double gen_tps = final_result.gen_time_s > 0
                ? final_result.gen_tokens / final_result.gen_time_s : 0;
            char meter[80];
            format_context_meter(meter, sizeof meter);
            char fcost[64] = "";
            if (pricing_known) {
                char t[24], s[24];
                fmt_usd(t, sizeof t, final_usd);
                fmt_usd(s, sizeof s, session_cost_usd);
                snprintf(fcost, sizeof fcost, " | %s turn, %s total", t, s);
            }
            printf("\033[90m[ Generation: %.1f t/s | %s%s ]\033[0m\n", gen_tps, meter, fcost);
            fflush(stdout);
            statusbar_draw();   /* refresh the pinned ctx meter after this turn */

            ADD_MESSAGE("assistant", final_result.text);
            free(final_result.text);
        }

        printf("\n");
        fflush(stdout);

        {
            size_t dg = session_gen_tokens - tm_g0;
            telemetry_turn_end(tm_outcome, tm_rounds, elision_resets,
                               session_prompt_tokens - tm_p0, dg,
                               tm_gen_s > 0 ? dg / tm_gen_s : 0);
        }

    #undef messages
    #undef msg_count
    #undef prev_len
    #undef session_prompt_tokens
    #undef session_gen_tokens
    #undef ADD_MESSAGE
}

/* Does a launch script pass `flag` on a non-comment line? */
static int script_has_flag(const char *path, const char *flag) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    char line[2048]; int hit = 0;
    while (!hit && fgets(line, sizeof line, f))
        if (line[0] != '#' && strstr(line, flag)) hit = 1;
    fclose(f);
    return hit;
}

/* `basi-cli tune [model.gguf] [-c N] [-ngl N] [--reps N] [--quick]` — measure the
   fastest MTP x flash-attn config for a model on this computer and record it in
   ~/.config/basi-cli/tuned, which the launch path then applies. See tune.h. */
static int tune_cmd(int argc, char **argv) {
    const char *model = NULL; int ngl = -1, ctx = 0;
    TuneOpts o = {0};
    for (int i = 2; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "-h") || !strcmp(a, "--help")) {
            printf("usage: basi-cli tune [model.gguf] [-c ctx] [-ngl n] [--reps n] [--quick]\n"
                   "  Launches llama-server once per config (MTP on/off x flash-attn on/off),\n"
                   "  times BASI's real first request plus a ~12k-token deep variant, and saves\n"
                   "  the fastest to ~/.config/basi-cli/tuned. Defaults: the saved default model,\n"
                   "  the active backend, -c %d, 3 timed requests per depth after one warm-up.\n"
                   "  --quick skips the deep variant (faster, but blind to long-context losses).\n",
                   CONTEXT_SIZE);
            return 0;
        }
        else if (!strcmp(a, "-m") && i + 1 < argc)                              model = argv[++i];
        else if ((!strcmp(a, "-c") || !strcmp(a, "--ctx")) && i + 1 < argc)    ctx = atoi(argv[++i]);
        else if ((!strcmp(a, "-ngl") || !strcmp(a, "--ngl")) && i + 1 < argc) ngl = atoi(argv[++i]);
        else if (!strcmp(a, "--reps") && i + 1 < argc)                          o.reps = atoi(argv[++i]);
        else if (!strcmp(a, "--quick"))                                         o.quick = 1;
        else if (a[0] != '-' && !model)                                          model = a;
        else { fprintf(stderr, "tune: unknown option '%s' (see basi-cli tune --help)\n", a); return 2; }
    }
    static char defp[1100];
    int dngl = 99, dctx = 0, from_default = 0;
    if (!model && load_default_model(defp, sizeof defp, &dngl, &dctx)) { model = defp; from_default = 1; }
    if (!model) model = env_model_if_present();
    if (!model) report_default_missing(false);
    if (!model) { fprintf(stderr, "tune: no model — pass a .gguf path\n"); return 2; }
    if (access(model, R_OK) != 0) { fprintf(stderr, "tune: cannot read %s\n", model); return 2; }
    /* No -ngl given: let llama-server's --fit choose the offload. A fixed -ngl 99 fails
       outright on a model bigger than VRAM (Inkling-2-Mini Q8, 22.9 GB on a 12 GB card). */
    if (ngl < 0 && from_default) ngl = dngl;
    /* Not the saved ctx: it can belong to a different, older model entry (it held 2048
       from a Qwen3-0.6B pick), and the deep workload needs room for ~16k tokens. */
    if (ctx <= 0) ctx = CONTEXT_SIZE;

    const Backend *bk = backend_active();
    char berr[400];
    if (backend_probe(bk, berr, sizeof berr) != 0) {
        fprintf(stderr, "tune: backend '%s' cannot run here: %s\n", bk->name, berr);
        const char *hint = backend_probe_hint(bk, berr);
        if (*hint) fprintf(stderr, "  Fix:  %s\n", hint);
        return 1;
    }

    int n; const BasiToolDef *defs = basi_tool_defs(&n); basi_set_tools(defs, n);
    char *tj = basi_tools_to_json();
    static char sys[16384];
    build_system_prompt(sys, sizeof sys, true, model);

    /* BASI's agent sampling (and the model's profile, if one applies), with a fixed
       seed so every repetition generates the same tokens. */
    SrvSampling samp = { .temperature = 0.4, .repeat_penalty = 1.1, .repeat_last_n = 256,
                         .min_p = 0.05, .top_k = 0, .top_p = 1.0, .seed = 1 };
    SamplingProfile prof;
    if (sampling_profile_for(model, &prof) > 0) {
        if (prof.temperature >= 0)    samp.temperature    = prof.temperature;
        if (prof.top_p >= 0)          samp.top_p          = prof.top_p;
        if (prof.top_k >= 0)          samp.top_k          = prof.top_k;
        if (prof.min_p >= 0)          samp.min_p          = prof.min_p;
        if (prof.repeat_penalty >= 0) samp.repeat_penalty = prof.repeat_penalty;
        if (prof.presence_penalty >= 0) samp.presence_penalty = prof.presence_penalty;
    }
    o.samp = &samp;

    SrvLaunch L = {
        .server_bin = bk->server_bin, .model_path = model, .ngl = ngl, .ctx = ctx,
        .host = "127.0.0.1", .jinja = 1, .reasoning_format = "auto",
        .backend_name = bk->name, .extra_flags = bk->extra_flags,
    };
    int rc = tune_run(&L, sys, tj, &o);
    free(tj);
    return rc;
}

int main(int argc, char **argv) {
    if (isatty(STDIN_FILENO) && tcgetattr(STDIN_FILENO, &g_tty_at_start) == 0) g_tty_at_start_ok = 1;
    {   /* terminal closed / killed: take the llama-server down with us */
        struct sigaction ft = {0};
        ft.sa_handler = server_teardown_on_fatal;
        sigaction(SIGHUP,  &ft, NULL);
        sigaction(SIGTERM, &ft, NULL);
    }
    setup_sigint_handler();

    /* --local has to be seen before the subcommands below, which configure the
       remote endpoint on their own (they dispatch ahead of parse_args). */
    for (int i = 1; i < argc; i++)
        if (strcmp(argv[i], "--local") == 0) api_ignore_saved = true;

    /* `basi-cli api ...`: show, set or forget the default backend. */
    if (argc >= 2 && strcmp(argv[1], "api") == 0) {
        const char *sub = argc >= 3 ? argv[2] : "show";
        char prov[128], model[512];
        if (strcmp(sub, "show") == 0) {
            if (load_default_api(prov, sizeof prov, model, sizeof model))
                printf("Default backend: %s  model %s\n"
                       "  (a bare `basi` uses this; `--local` or `basi-cli api clear` "
                       "goes back to a local GGUF)\n", prov, model);
            else
                printf("No default backend saved — a bare `basi` loads the default local model.\n"
                       "  Set one with: basi-cli api set <provider> <model-id>\n");
            return 0;
        }
        if (strcmp(sub, "clear") == 0) {
            printf(clear_default_api() ? "Default backend cleared; back to local models.\n"
                                       : "No default backend was saved.\n");
            return 0;
        }
        if (strcmp(sub, "set") == 0 && argc >= 5) {
            /* Configure it for real before saving: a typo'd provider or a missing
               key should fail HERE, not on the next launch. */
            if (api_setup_remote(argv[3], argv[4]) != 1) return 1;
            printf("Default backend: %s  model %s\n", argv[3], argv[4]);
            return 0;
        }
        fprintf(stderr,
            "Usage:\n"
            "  basi-cli api                          show the saved default backend\n"
            "  basi-cli api set <provider> <model>   use it for every later launch\n"
            "  basi-cli api clear                    forget it (back to local GGUF)\n");
        return 2;
    }

    /* `basi-cli telemetry ...`: local usage stats — status, on/off, show, purge. */
    if (argc >= 2 && strcmp(argv[1], "telemetry") == 0)
        return telemetry_cmd(argc, argv);

    /* `basi-cli import claude`: bring this project's Claude Code memory notes in. */
    if (argc >= 3 && strcmp(argv[1], "import") == 0 && strcmp(argv[2], "claude") == 0)
        return dream_import_claude(argc, argv);

    /* `basi-cli sleep ...`: learn reviewed lessons from this project's past
       sessions. Uses the saved/env API backend like study, else a local
       llama-server on BASI_SERVER_PORT (8181). */
    if (argc >= 2 && strcmp(argv[1], "sleep") == 0) {
        const char *sub = argc >= 3 ? argv[2] : "";
        bool needs_model = !(strcmp(sub, "review") == 0 || strcmp(sub, "list") == 0 ||
                             strcmp(sub, "accept") == 0 || strcmp(sub, "reject") == 0 ||
                             strcmp(sub, "show") == 0 || strcmp(sub, "help") == 0 ||
                             strcmp(sub, "recheck") == 0 ||
                             strcmp(sub, "--dry-run") == 0);
        if (needs_model && api_setup_remote(NULL, NULL) < 0) return 2;
        return dream_cmd(argc, argv);
    }

    /* `basi-cli docs ...` subcommand: handle and exit before model load. */
    if (argc >= 2 && strcmp(argv[1], "docs") == 0) {
        if (argc >= 3 && strcmp(argv[2], "add") == 0) {
            return cmd_docs_add(argc, argv);
        }
        fprintf(stderr,
            "Usage:\n"
            "  basi-cli docs add <file.md> [--shelf=notes|pinned|docs]\n");
        return 2;
    }

    /* `basi-cli mcp ...`: inspect and exercise MCP servers with NO model loaded.
     * Connecting, listing and calling are pure protocol, so a server can be
     * debugged — is it reachable, which era does it speak, what does this tool
     * actually return — without spending a single token on the question. */
    if (argc >= 2 && strcmp(argv[1], "tune") == 0)
        return tune_cmd(argc, argv);
    if (argc >= 2 && strcmp(argv[1], "mcp") == 0) {
        const char *sub = argc >= 3 ? argv[2] : "list";
        const char *cfg = NULL;
        for (int i = 2; i + 1 < argc; i++)
            if (strcmp(argv[i], "--mcp-config") == 0) cfg = argv[i + 1];

        if (strcmp(sub, "call") == 0) {
            if (argc < 4) {
                fprintf(stderr, "Usage: basi-cli mcp call <mcp__server__tool> ['{\"json\":\"args\"}']\n");
                return 2;
            }
            mcp_init(cfg, /*verbose=*/1, NULL);
            const char *name = argv[3];
            const char *args = argc >= 5 ? argv[4] : "{}";
            if (!mcp_is_tool(name)) {
                fprintf(stderr, "No such MCP tool: %s (see `basi-cli mcp tools`)\n", name);
                mcp_shutdown();
                return 2;
            }
            char *out = mcp_call_tool(name, args);
            printf("%s\n", out ? out : "(null)");
            free(out);
            mcp_shutdown();
            return 0;
        }

        if (strcmp(sub, "list") == 0 || strcmp(sub, "tools") == 0) {
            mcp_init(cfg, /*verbose=*/1, NULL);
            char *rep = mcp_status_report(strcmp(sub, "tools") == 0 ? 1 : 0,
                                          argc >= 4 && argv[3][0] != '-' ? argv[3] : NULL);
            printf("\n%s", rep ? rep : "");
            free(rep);
            mcp_shutdown();
            return 0;
        }

        fprintf(stderr,
            "Usage:\n"
            "  basi-cli mcp list [server]                    connect and report status\n"
            "  basi-cli mcp tools [server]                   also list every tool\n"
            "  basi-cli mcp call <tool> ['<json args>']      invoke one tool\n"
            "  (any of the above accept --mcp-config <file>)\n");
        return 2;
    }

    /* `basi-cli study ...`: the discovery loop runs without loading a model —
     * executing an experiment and applying its decision rule is deterministic. */
    /* Everything below runs the agent (REPL, -p, deepsearch, study, factory):
       from here on, writes are confined to the project (sandbox.c). */
    /* Before the sandbox (which hides ~/.claude): an interactive session in a
       folder Claude Code has memory for offers to import it. Never in -p,
       deepsearch or scripts, and not twice (the sandboxed re-exec skips it). */
    if (!getenv("BASI_SANDBOXED") && isatty(0) && isatty(1) &&
        !(argc >= 2 && (strcmp(argv[1], "study") == 0 || strcmp(argv[1], "factory") == 0))) {
        bool oneshot_run = false;
        for (int i = 1; i < argc; i++)
            if (!strcmp(argv[i], "-p") || !strcmp(argv[i], "--prompt") || !strcmp(argv[i], "--print") ||
                !strcmp(argv[i], "--deepsearch") || !strcmp(argv[i], "-h") ||
                !strcmp(argv[i], "--help"))
                oneshot_run = true;
        if (!oneshot_run) dream_offer_claude_import();
    }
    sandbox_maybe_reexec(argc, argv);

    if (argc >= 2 && (strcmp(argv[1], "study") == 0 ||
                      strcmp(argv[1], "factory") == 0)) {
        /* These dispatch ahead of parse_args, so --api/--api-model never reach
         * them. Honour BASI_API/BASI_API_MODEL from the environment instead so
         * the theory/propose step can run against a hosted endpoint; without
         * this they are hard-wired to a local llama-server. */
        if (api_setup_remote(NULL, NULL) < 0) return 2;
    }
    if (argc >= 2 && strcmp(argv[1], "study") == 0) {
        return cmd_study(argc - 2, argv + 2);
    }
    if (argc >= 2 && strcmp(argv[1], "factory") == 0) {
        return cmd_factory(argc - 2, argv + 2);
    }

    Cli cli = parse_args(argc, argv);
    if (cli.want_exit) return cli.exit_code;
    const char *model_path           = cli.model_path;
    int         n_gpu_layers         = cli.n_gpu_layers;
    bool        ngl_set              = cli.ngl_set;
    const char *oneshot_deepsearch_q = cli.deepsearch_q;
    const char *oneshot_prompt       = cli.prompt;
    bool        no_tools             = cli.no_tools;
    const char *system_override      = cli.system_override;
    int         cli_ctx              = cli.cli_ctx;
    float       cli_temp             = cli.cli_temp;
    uint32_t    cli_seed             = cli.cli_seed;
    /* top-k / top-p: CLI wins, else BASI_TOP_K / BASI_TOP_P env, else disabled
       (0 / 1.0). Some models — e.g. Qwythos-9B — recommend top_k 20 + top_p 0.95
       and warn that disabling the tail (or very low temp) triggers repeat loops. */
    int   top_k = cli.cli_top_k;
    float top_p = cli.cli_top_p;
    { const char *e = getenv("BASI_TOP_K"); if (e && cli.cli_top_k == 0) top_k = atoi(e); }
    { const char *e = getenv("BASI_TOP_P"); if (e && cli.cli_top_p == 1.0f) top_p = (float)atof(e); }
    const char *resume_path          = cli.resume_path;

    bool oneshot = (oneshot_deepsearch_q != NULL) || (oneshot_prompt != NULL);

    /* Model resolution order (interactive): -m (this invocation) > saved
       default (set by the picker / /model) > $BASI_MODEL > first-run picker.
       The saved default is what drops later launches straight into chat and
       what lets a /model choice persist. */
    static char picked_model[1024];
    static char default_model[1024];
    int ctx_override = 0;
    float temp_override = -1;
    int picker_spec = -1, picker_fa = -1, picker_cpumoe = -1;   /* server launch flags from the picker (-1 = not set) */
    bool loaded_from_default = false;   /* model came from the saved-default file */

    /* --pick (from /model): the picker runs FIRST — before the hosted endpoint is
       resolved, because the picker is where local vs hosted gets decided. The
       other way round, a saved API default claimed model_path and the picker never
       opened: /model in a hosted session re-exec'd straight back into the same
       model. It also runs before any model is loaded, so its VRAM probe / auto-fit
       see the whole GPU free (the previous model was released when /model
       re-exec'd into this fresh process). A cancel falls through to the saved
       defaults below — i.e. reloads whatever was running. */
    enum { PICKED_NONE, PICKED_LOCAL, PICKED_HOSTED } picked = PICKED_NONE;
    if (cli.pick && !oneshot && !model_path) {
        LaunchConfig cfg = pick_model(picker_remote_tab());
        if (cfg.api_model) {
            /* Through the same setup as --api, so it is validated and saved alike. */
            if (api_setup_remote(cfg.api_provider, cfg.api_model) == 1) picked = PICKED_HOSTED;
            free(cfg.api_model);
        } else if (cfg.model_path) {
            picked = PICKED_LOCAL;
            strncpy(picked_model, cfg.model_path, sizeof(picked_model) - 1);
            picked_model[sizeof(picked_model) - 1] = '\0';
            free(cfg.model_path);
            model_path = picked_model;
            if (!ngl_set) n_gpu_layers = cfg.gpu_layers;
            ctx_override  = cfg.ctx_size;
            temp_override = cfg.temperature;
            picker_spec   = cfg.spec_draft_mtp;
            picker_fa     = cfg.flash_attn;
            picker_cpumoe = cfg.cpu_moe;
            /* Before the save: save_default_model persists whatever is selected. */
            if (cfg.backend) backend_select(cfg.backend);
            save_default_model(model_path, n_gpu_layers, cfg.ctx_size);
            /* Choosing a local model is choosing local: a saved hosted default
               outranks default-model and would take over again at the next launch. */
            if (clear_default_api())
                printf("\033[90m[saved hosted default cleared — later launches stay local]\033[0m\n");
        }
    }

    /* --api <provider|url>: drive a hosted OpenAI-compatible endpoint instead of a
       local llama-server. Resolved BEFORE the local model resolution, because in
       this mode there is no GGUF to pick, no VRAM to fit and nothing to spawn — the
       whole local-server path below is skipped. A choice just made in the picker
       stands for this run: it is not re-litigated against the env or saved file. */
    bool remote_api = (picked == PICKED_HOSTED);
    if (picked == PICKED_NONE) {
        remote_api = (api_setup_remote(cli.api, cli.api_model) == 1);
        if (!remote_api && (cli.api || cli.api_model || getenv("BASI_API"))) {
            /* api_setup_remote already explained why; only a hard request is fatal. */
            if (cli.api || getenv("BASI_API") || getenv("BASI_API_BASE")) return 1;
        }
    }
    if (remote_api) {
        model_path = enter_hosted_mode();
        n_gpu_layers = 0;                       /* nothing is offloaded here */
    }

    /* --yolo/--bypass: auto-approve every tool action. Without it, a
     * non-interactive -p run that triggers an approval prompt reads EOF on
     * stdin and the tool is denied (request_approval returns 0), so tools
     * silently never run. PERM_BYPASS short-circuits the approval at every
     * call site (bash/edit/scaffold) before the prompt is reached. */
    if (cli.bypass) permission_mode = PERM_BYPASS;

    /* Context-compaction strategy (Phase 4 A/B): BASI_COMPACT=off|summary|retrieve|hybrid. */
    {
        const char *cm = getenv("BASI_COMPACT");
        if (cm) {
            if      (strcmp(cm, "off") == 0)      compact_mode = COMPACT_OFF;
            else if (strcmp(cm, "summary") == 0)  compact_mode = COMPACT_SUMMARY;
            else if (strcmp(cm, "retrieve") == 0) compact_mode = COMPACT_RETRIEVE;
            else if (strcmp(cm, "hybrid") == 0)   compact_mode = COMPACT_HYBRID;
            else fprintf(stderr, "[warn] unknown BASI_COMPACT='%s'; using summary\n", cm);
        }
    }
    /* retrieve/hybrid need the embedder. Check it's findable up front (no load) and
       fall back to summary with a LOUD warning rather than silently dropping turns
       with no memory — important now that retrieve is the default. */
    if ((compact_mode == COMPACT_RETRIEVE || compact_mode == COMPACT_HYBRID)
        && !embed_available()) {
        fprintf(stderr,
            "\033[33m[warn] compaction '%s' needs an embedding model, but none was found:\n"
            "       %s\n"
            "       falling back to 'summary'. Set BASI_EMBED_MODEL to enable retrieval.\033[0m\n",
            compact_mode_name(compact_mode), embed_last_error());
        compact_mode = COMPACT_SUMMARY;
    }

    /* --no-tools is a modifier on -p: it only makes sense for the one-shot
     * prompt path. Reject it standalone rather than silently ignoring it. */
    if (no_tools && !oneshot_prompt) {
        fprintf(stderr,
            "Error: --no-tools only applies to -p/--prompt. "
            "Use: basi-cli -m <model> -p \"<prompt>\" --no-tools\n");
        return 1;
    }

    if (!model_path) {
        int d_ngl = -1, d_ctx = 0;
        if (load_default_model(default_model, sizeof default_model, &d_ngl, &d_ctx)) {
            model_path = default_model;
            loaded_from_default = true;
            if (!ngl_set && d_ngl >= 0) n_gpu_layers = d_ngl;
            if (d_ctx > 0) ctx_override = d_ctx;
        }
    }
    if (!model_path) model_path = env_model_if_present();
    if (!model_path) report_default_missing(!oneshot);
    if (!model_path && oneshot) {
        fprintf(stderr,
            "Error: non-interactive mode (--deepsearch / -p) needs a model — "
            "pass -m <model.gguf> or set BASI_MODEL.\n");
        return 1;
    }
    if (!model_path) {
        LaunchConfig cfg = pick_model(picker_remote_tab());
        if (cfg.api_model) {                /* first run, and a hosted model chosen */
            remote_api = (api_setup_remote(cfg.api_provider, cfg.api_model) == 1);
            free(cfg.api_model);
            if (!remote_api) return 1;      /* api_setup_remote said why */
            model_path = enter_hosted_mode();
            n_gpu_layers = 0;
        } else if (!cfg.model_path) {
            fprintf(stderr, "No model selected.\n");
            return 1;
        } else {
            strncpy(picked_model, cfg.model_path, sizeof(picked_model) - 1);
            picked_model[sizeof(picked_model) - 1] = '\0';  /* strncpy may not NUL-terminate */
            free(cfg.model_path);
            model_path = picked_model;
            if (!ngl_set) n_gpu_layers = cfg.gpu_layers;
            ctx_override = cfg.ctx_size;
            temp_override = cfg.temperature;
            picker_spec  = cfg.spec_draft_mtp;
            picker_fa    = cfg.flash_attn;
            picker_cpumoe = cfg.cpu_moe;
            if (cfg.backend) backend_select(cfg.backend);
            /* An explicit pick always (re)writes the default — including repairing a
               stale file that pointed at a since-deleted model. */
            save_default_model(model_path, n_gpu_layers, cfg.ctx_size);
        }
    }

    /* Explicit CLI knobs win over picker / built-in defaults. */
    if (cli_ctx  > 0)   ctx_override  = cli_ctx;
    if (cli_temp >= 0)  temp_override = cli_temp;

    /* Persist the model actually being loaded as the default, so the NEXT launch
       drops straight into chat instead of the picker. Covers the picker pick,
       -m, and $BASI_MODEL uniformly. Seed only when no default file exists yet,
       so a one-off `-m other.gguf` never overwrites a default the user chose (via
       the picker or /model); those paths write the file explicitly elsewhere.
       In --api mode model_path is a remote model id, not a GGUF on disk — writing
       it as the local default would leave a path that never resolves again. */
    if (!oneshot && model_path && !remote_api && !loaded_from_default && !default_model_file_exists())
        save_default_model(model_path, n_gpu_layers, ctx_override);

    /* Warm up the local SearXNG (web_search backend) while the model loads.
     * --no-tools never touches the web, so don't spin SearXNG up for it. */
    if (!no_tools) {
        const char *bkey = getenv("BRAVE_API_KEY");
        bool searchable = (web_ensure_searxng() != WEB_SEARCH_UNAVAILABLE) ||
                          (bkey && bkey[0]);
        /* Don't advertise a capability that cannot work. Left in the table it
         * costs turns — the model tries it, reads the failure as an empty web,
         * and moves on without ever telling anyone search was missing. */
        if (!searchable) {
            basi_tooldefs_disable("web_search");
            fprintf(stderr, "\033[33m[web] web_search withdrawn from the tool set for "
                            "this run — better the model knows it has no search than "
                            "discovers it one failed call at a time.\033[0m\n");
        }
    }

    /* Server-backed generation spike (M1): BASI_SERVER_SELFTEST=1 spawns a
       llama-server, streams a completion over its SSE /completion, and exits —
       WITHOUT loading any model in-process (the server owns the only copy).
       Proves the Pi-style pivot + gets MTP spec-decode for free. Default-off. */
    if (getenv("BASI_SERVER_SELFTEST") && model_path) {
        srvgen_selftest(model_path, n_gpu_layers, ctx_override > 0 ? ctx_override : CONTEXT_SIZE);
        return 0;
    }

    /* Item 6 phase (a): BASI_SRV_CHAT_SELFTEST=1 spawns a server and drives the
       /v1/chat/completions client (messages+tools → structured tool_calls +
       separated reasoning + usage), WITHOUT loading any model in-process. Proves
       the pure-HTTP path that will let BASI drop the libllama link. */
    if (getenv("BASI_SRV_CHAT_SELFTEST") && model_path) {
        srvchat_selftest(model_path, n_gpu_layers, ctx_override > 0 ? ctx_override : CONTEXT_SIZE);
        return 0;
    }

    /* Retrieve-don't-stuff M0: BASI_EMBED_BATCH_SELFTEST=1 spawns the embedder and
       checks the batch path against the single path (equivalence + speedup). Needs
       no chat model — it only exercises the embedder. */
    if (getenv("BASI_EMBED_BATCH_SELFTEST")) {
        embed_batch_selftest();
        return 0;
    }


    /* Item 6 phase (b) round-trip: serialize a mock conversation that already
       contains a tool_call + tool_result via basi_messages_to_json (OpenAI format,
       synthetic call ids), send it through the chat client, and check the model
       ANSWERS from the tool result — proving the message serialization + id
       pairing template correctly server-side. */
    if (getenv("BASI_SRV_CHAT_MSGTEST") && model_path) {
        const char *sbin = backend_active()->server_bin;   /* honors $BASI_SERVER_BIN */
        int n; const BasiToolDef *defs = basi_tool_defs(&n); basi_set_tools(defs, n);
        pid_t pid = srvgen_spawn(sbin, model_path, n_gpu_layers, 4096,
                                 "--jinja --reasoning-format auto", 8181, "/tmp/basi_srvgen.log", 300);
        if (pid < 0) { fprintf(stderr, "[msgtest] server spawn FAILED\n"); return 1; }
        BasiMsg m[4] = {
            { "system",      "You are a helpful assistant. Answer concisely." },
            { "user",        "What files are in the current directory? Use bash." },
            { "tool_call",   "{\"name\":\"bash\",\"arguments\":{\"command\":\"ls\"}}" },
            { "tool_result", "{\"name\":\"bash\",\"content\":\"README.md  main.c  secret_unicorn_9f3.txt\"}" },
        };
        char *mj = basi_messages_to_json(m, 4);
        char *tj = basi_tools_to_json();
        fprintf(stderr, "[msgtest] messages JSON:\n%s\n[msgtest] tools JSON: %.80s...\n", mj, tj);
        SrvSampling samp = { .temperature = 0.0, .repeat_penalty = 1.1, .repeat_last_n = 256,
                             .min_p = 0.05, .top_k = 0, .top_p = 1.0, .seed = -1 };
        SrvChatResult *r = srvchat_complete(8181, mj, tj, &samp, 120, NULL, NULL, NULL);
        if (r) {
            fprintf(stderr, "[msgtest] finish=%s prompt_tokens=%d tool_calls=%d\n[msgtest] ANSWER: %s\n",
                    r->finish_reason ? r->finish_reason : "?", r->prompt_tokens, r->n_tool_calls,
                    r->content ? r->content : "(none)");
            srvchat_free(r);
        } else fprintf(stderr, "[msgtest] request FAILED\n");
        free(mj); free(tj);
        srvgen_kill(pid);
        return 0;
    }

    /* In --no-tools mode stdout must carry only the completion, so load chatter
     * goes to stderr. */
    if (!remote_api) {
        fprintf(no_tools ? stderr : stdout, "BASI-CLI - Loading model...\n");
        fflush(no_tools ? stderr : stdout);
    }

    /* Server-backed generation only: the weights + KV + templating + tool grammar
       all live in the spawned llama-server. BASI loads NO model in-process — the
       model/vocab/ctx handles stay NULL (retained only in the signatures of
       functions that no longer touch them).

       --api is the same client against someone else's server: nothing to load,
       nothing to spawn, nothing to tear down. */
    const bool use_server = !remote_api;

    if (remote_api) {
        /* The ctx meter and the compaction trigger both budget against this. There
           is no /props to ask as there is for a local llama-server, so: an explicit
           -c / BASI_API_CTX wins, else ASK the provider (GET /models reports
           context_length), else fall back. Detecting beats defaulting because the
           real window ranges from 8k to 1M across models on the same endpoint, and
           guessing low compacts conversations that would have been accepted whole. */
        int rctx = cli_ctx > 0 ? cli_ctx : 0;
        if (!rctx) { const char *e = getenv("BASI_API_CTX"); if (e && *e) rctx = atoi(e); }
        const char *ctx_src = "declared";
        if (rctx <= 0) {
            rctx = srvchat_remote_context_length();
            ctx_src = "reported by the provider";
        }
        if (rctx <= 0) { rctx = 131072; ctx_src = "fallback — pass -c if the model has more"; }
        basi_srv_ctx_total = rctx;
        fprintf(stderr, "\033[90m[api] %s  model %s  ctx %d (%s)%s\033[0m\n",
                srvchat_remote_base(), srvchat_remote_model(), basi_srv_ctx_total, ctx_src,
                api_from_saved_default ? "  [saved default — `--local` for a GGUF]" : "");
    }

    /* In one-shot deep-research shrink the server context to free VRAM. */
    if (oneshot_deepsearch_q) ctx_override = 4096;

    /* Spawn the llama-server that holds the weights + does generation. */
    if (use_server) {
        /* The selected llama-server binary (+ its per-binary default flags).
           Resolution order lives in backend_active(): $BASI_SERVER_BIN, then
           $BASI_BACKEND, then the picker/saved choice, then Vulkan. */
        const Backend *bk   = backend_active();
        const char    *sbin = bk->server_bin;
        int spec_nmax = 1;
        { const char *e = getenv("BASI_SPEC_NMAX"); if (e && *e) spec_nmax = atoi(e); }
        int srv_ctx = ctx_override > 0 ? ctx_override : CONTEXT_SIZE;

        /* Attach mode (BASI_ATTACH=1 / BASI_SERVER_PORT=N): reuse an already-running
           llama-server rather than spawning our own — a pure HTTP client, like Pi.
           Lets one persistent server serve many short basi invocations (e.g. a
           benchmark harness); we neither spawn it nor tear it down. */
        const char *attach_env  = getenv("BASI_ATTACH");
        const char *attach_port = getenv("BASI_SERVER_PORT");
        if ((attach_env && atoi(attach_env)) || (attach_port && *attach_port)) {
            int aport = (attach_port && *attach_port) ? atoi(attach_port) : 8181;
            char hc[160];
            snprintf(hc, sizeof hc, "curl -sf -o /dev/null http://127.0.0.1:%d/health", aport);
            if (system(hc) != 0) {
                fprintf(stderr, "Error: BASI_ATTACH set but no healthy llama-server on 127.0.0.1:%d\n", aport);
                return 1;
            }
            basi_srv_port = aport;

            /* The attached server's context is a property of THAT server, not of our
               saved defaults. Ask it. Without this we budgeted against the `ctx=` in
               ~/.config/basi-cli/default-model, which can belong to a completely
               different model — it held ctx=2048 from an old Qwen3-0.6B entry, so
               attach runs against a 32k server compacted continuously and every
               measurement taken through them was distorted. */
            char pc[200];
            snprintf(pc, sizeof pc,
                     "curl -sf --max-time 5 http://127.0.0.1:%d/props", aport);
            char *props = run_command(pc, 64 * 1024);
            long n_ctx = props ? jx_get_int(props, "default_generation_settings.n_ctx") : -1;
            free(props);

            if (n_ctx > 0) {
                if (cli_ctx > 0 && cli_ctx <= n_ctx) {
                    basi_srv_ctx_total = cli_ctx;      /* explicit -c narrows it on purpose */
                } else {
                    if (cli_ctx > n_ctx)
                        fprintf(stderr, "\033[33m[server mode] -c %d exceeds the server's "
                                        "n_ctx %ld; using %ld\033[0m\n", cli_ctx, n_ctx, n_ctx);
                    basi_srv_ctx_total = (int) n_ctx;
                }
            } else {
                basi_srv_ctx_total = srv_ctx;
                fprintf(stderr, "\033[33m[server mode] could not read n_ctx from /props; "
                                "assuming %d — pass -c to be sure\033[0m\n", srv_ctx);
            }
            fprintf(stderr, "\033[90m[server mode] attached to running llama-server on :%d, "
                            "ctx %d (no spawn / no teardown)\033[0m\n", aport, basi_srv_ctx_total);
        } else {

        /* Spec-decode selection, in precedence order: explicit BASI_SPEC env wins;
           else the picker's choice; else auto-enable draft-mtp for an MTP model
           (its head is exactly for this). Flash-attn follows the picker, else spec. */
        const char *spec_env = getenv("BASI_SPEC");
        int model_is_mtp = (strstr(model_path, "MTP") || strstr(model_path, "mtp")) ? 1 : 0;
        const char *spec_type = NULL;
        if (spec_env && *spec_env)      spec_type = spec_env;
        else if (picker_spec == 1)      spec_type = "draft-mtp";
        else if (picker_spec < 0 && model_is_mtp) spec_type = "draft-mtp";
        int fa_on = (picker_fa >= 0) ? picker_fa : (spec_type != NULL);
        int fa_off = 0;
        /* A `basi-cli tune` record for this model + binary replaces the guess above —
           but never an explicit choice (BASI_SPEC, or the picker's spec/fa toggles). */
        if (!(spec_env && *spec_env) && picker_spec < 0 && picker_fa < 0) {
            int t_spec = 0, t_fa = 0; char why[300];
            if (tune_lookup(model_path, sbin, &t_spec, &t_fa, why, sizeof why)) {
                spec_type = t_spec ? "draft-mtp" : NULL;
                fa_on = t_fa; fa_off = !t_fa;
                fprintf(stderr, "\033[90m[tune] %s\033[0m\n", why);
            } else if (model_is_mtp || tune_model_has_mtp(model_path)) {
                fprintf(stderr, "\033[90m[tune] MTP/flash-attn not measured for this model on this "
                                "computer; `basi-cli tune` finds the fastest (MTP can be slower)\033[0m\n");
            }
        }
        /* Not chosen in the picker (-m, $BASI_MODEL, the saved default): apply the
           picker's own rule, so an MoE keeps its experts in RAM however it was
           launched. Without it, -m on a 35B-A3B put all 13 GB on a 12 GB card. */
        int cpu_moe_on = (picker_cpumoe >= 0) ? picker_cpumoe
                                              : basi_model_prefers_cpu_moe(model_path);

        /* "How to run llama-server for this model" IS the config now, so BASI keeps
           it as a standalone, editable script (.basi/run-llama-server.sh) and execs
           it. Reuse the user's script when it targets THIS model AND THIS backend
           (respecting edits); regenerate when it's missing, for a different model
           (e.g. after /model), or for a different binary (after a backend switch). */
        const char *script = ".basi/run-llama-server.sh";
        /* best-of-N needs one slot per sampled candidate (the server caps `n` at
           the slot count), so the launch script must be generated with -np N. */
        int srv_slots = 0;
        { const char *e = getenv("BASI_BEST_OF_N"); if (e && *e) srv_slots = atoi(e); }
        SrvLaunch L = {
            .server_bin = sbin, .model_path = model_path, .ngl = n_gpu_layers,
            .ctx = srv_ctx, .host = "127.0.0.1", .port = 8181,
            .spec_type = spec_type, .spec_nmax = spec_nmax,
            .flash_attn = fa_on, .fa_off = fa_off, .cpu_moe = cpu_moe_on, .jinja = 1, .reasoning_format = "auto",
            .n_parallel = srv_slots,
            .backend_name = bk->name, .extra_flags = bk->extra_flags,
            .ple_path = cli.ple,
        };
        /* Settings just chosen in the picker are the user's latest word: the old
           script (same model + backend) used to win, so a 128k pick launched with the
           script's stale -c 8192 and no oneAPI line. Regenerate, keeping a .bak of
           the old one in case it held hand edits. */
        const bool picker_chose = (picker_cpumoe >= 0);
        if (picker_chose && access(script, F_OK) == 0) {
            char bak[256];
            snprintf(bak, sizeof bak, "%s.bak", script);
            rename(script, bak);
        }
        /* A reused script for a SYCL binary that cannot load without oneAPI gets the
           env line it lacks, in place, so hand edits survive. */
        if (!picker_chose && srvgen_script_matches(script, model_path) &&
            backend_bin_needs_oneapi(sbin) && !script_has_flag(script, "setvars.sh"))
            srvgen_script_add_oneapi(script);
        if (!picker_chose && srvgen_script_matches(script, model_path) &&
            srvgen_script_backend_matches(script, bk->name)) {
            fprintf(stderr, "\033[90m[server mode] using launch script %s (edit it to change flags)\033[0m\n", script);
            /* The script wins over a tune record (it may hold hand edits), so say when
               they disagree instead of letting the measured choice silently not apply. */
            {
                int t_spec = 0, t_fa = 0;
                if (tune_lookup(model_path, sbin, &t_spec, &t_fa, NULL, 0)) {
                    int s_spec = script_has_flag(script, "--spec-type");
                    int s_fa   = script_has_flag(script, "-fa on") ? 1 : script_has_flag(script, "-fa off") ? 0 : -1;
                    if (s_spec != t_spec || (s_fa >= 0 && s_fa != t_fa) || (s_fa < 0 && !t_fa))
                        fprintf(stderr, "\033[33m[tune] %s does not use the measured config (MTP %s, "
                                        "flash-attn %s); delete it to regenerate.\033[0m\n",
                                script, t_spec ? "on" : "off", t_fa ? "on" : "off");
                }
            }
            /* An unmarked script (hand-written, or from before backend selection) is
               honored rather than overwritten — but say so when it runs a different
               binary than the one selected, instead of letting the menu look broken. */
            if (!srvgen_script_uses_bin(script, sbin))
                fprintf(stderr, "\033[33m[backend] %s does not run the selected '%s' (%s); "
                        "the script wins. Delete it to regenerate.\033[0m\n",
                        script, bk->name, sbin);
            /* A hand-edited or pre-best-of-N script may not request the slots.
               llama-server's default (-np auto) often allocates enough anyway, so
               this is a heads-up, not a verdict: if auto lands below N the server
               rejects every turn with an opaque 400 on `n`. */
            if (srv_slots > 1 && !srvgen_script_has_slots(script, srv_slots))
                fprintf(stderr, "\033[33m[best-of-%d] %s does not request `-np %d --kv-unified`; "
                        "relying on the server's auto slot count. If turns fail with a 400 on `n`, "
                        "add the flags or delete the script to regenerate.\033[0m\n",
                        srv_slots, script, srv_slots);
        } else {
            if (srvgen_write_launch_script(&L, script) == 0)
                fprintf(stderr, "\033[90m[server mode] wrote launch script %s\033[0m\n", script);
        }
        /* Preflight the binary before spawning it. The launch script is a plain exec
           with no env prelude — BASI inherits the environment rather than sourcing a
           toolchain — so a SYCL build launched from a shell without oneAPI dies in the
           dynamic loader. `--version` reproduces that failure in ~50ms and hands back
           the loader's own message, instead of the user getting "failed to start" and
           a log file to go read. Skipped when the script runs some other binary (a
           hand-edited script is honored, and was already reported above). */
        if (srvgen_script_uses_bin(script, sbin)) {
            char berr[400];
            /* A SYCL build that only lacks the oneAPI env is fine when the script
               sources setvars.sh itself (srvgen writes that line for such a binary);
               an older or hand-edited script without it still gets the error. */
            bool script_sources_oneapi = false;
            if (FILE *sf = fopen(script, "r")) {
                char ln[512];
                while (fgets(ln, sizeof ln, sf))
                    if (strstr(ln, "setvars.sh") && ln[0] != '#') { script_sources_oneapi = true; break; }
                fclose(sf);
            }
            if (backend_probe(bk, berr, sizeof berr) != 0 &&
                !(script_sources_oneapi && backend_bin_needs_oneapi(bk->server_bin))) {
                fprintf(stderr, "\033[1;31mError: backend '%s' cannot run in this environment.\033[0m\n",
                        bk->name);
                fprintf(stderr, "  %s\n", berr);
                const char *hint = backend_probe_hint(bk, berr);
                if (*hint) fprintf(stderr, "  Fix:  %s\n", hint);
                int nb; const Backend *bl = backend_list(&nb);
                if (nb > 1) {
                    fprintf(stderr, "  Or:   choose another backend in /model  (declared:");
                    for (int i = 0; i < nb; i++) fprintf(stderr, " %s", bl[i].name);
                    fprintf(stderr, ")\n");
                }
                return 1;
            }

            /* Does this build actually accept the flags we composed? Different
               binaries can be different llama.cpp vintages, and an unknown flag
               makes llama-server exit during startup — naming it here beats
               "failed to start, see the log". A WARNING, never a refusal: this
               reads help TEXT, and a parser miss must not block a valid launch
               (if the flag really is unsupported, the spawn below fails anyway
               and this line explains it). */
            char *unknown[6] = {0};
            int nu = helpspec_check_script(script, sbin, unknown, 6);
            if (nu > 0) {
                fprintf(stderr, "\033[33m[backend] '%s' does not list", bk->name);
                for (int i = 0; i < nu && i < 6; i++)
                    fprintf(stderr, " %s", unknown[i] ? unknown[i] : "?");
                if (nu > 6) fprintf(stderr, " (+%d more)", nu - 6);
                fprintf(stderr, " in its --help. If the server exits at startup, "
                                "that is why — edit %s.\033[0m\n", script);
            }
            for (int i = 0; i < nu && i < 6; i++) free(unknown[i]);
        }
        /* ── VRAM: estimate vs reality ──────────────────────────────────────
           The picker's estimate errs high (its overhead term charges ~1.2 GB more
           than the real compute buffer on a dense 7B), so BASI records what each
           model ACTUALLY used and, once it has a measurement, says up front when
           the truth is more than 1 GB away from the estimate — while reconfiguring
           is still cheap, i.e. before the weights load. */
        /* Use the -ngl/-c the SCRIPT will run with, not the ones we were invoked
           with: reuse is keyed on model+backend, so a reused or hand-edited script
           keeps its own values and silently wins. Predicting from the requested
           numbers would describe a server that isn't running — and would record the
           observation under the wrong key. */
        int eff_ngl = n_gpu_layers, eff_ctx = srv_ctx;
        srvgen_script_params(script, &eff_ngl, &eff_ctx);
        if (eff_ngl != n_gpu_layers || eff_ctx != srv_ctx)
            fprintf(stderr, "\033[33m[server mode] %s runs -ngl %d -c %d, overriding the "
                            "requested -ngl %d -c %d (the script wins; delete it to "
                            "regenerate)\033[0m\n",
                    script, eff_ngl, eff_ctx, n_gpu_layers, srv_ctx);

        double vram_pred = basi_predict_vram_mb(model_path, eff_ngl, eff_ctx);
        HwInfo vram_before = hw_probe();
        if (vram_pred > 0) {
            int measured = 0;
            double corrected = vramobs_correct(model_path, eff_ngl, eff_ctx,
                                               vram_pred, &measured);
            double diff = corrected - vram_pred;
            if (fabs(diff) > 1024.0) {
                fprintf(stderr,
                        "\033[33m[vram] this model last used \033[1m%.1f GB\033[0m\033[33m here, "
                        "but the estimate says %.1f GB — %.1f GB %s than expected.\033[0m\n",
                        corrected / 1024.0, vram_pred / 1024.0, fabs(diff) / 1024.0,
                        diff < 0 ? "LESS" : "MORE");
                if (vram_before.has_gpu && vram_before.vram_budget_known)
                    fprintf(stderr, "\033[33m       %.1f GB is free right now.%s\033[0m\n",
                            vram_before.vram_avail_mb / 1024.0,
                            diff < 0 ? "  You could raise -ngl or -c."
                                     : "  Consider lowering -ngl or -c.");
                /* Only ASK when there is someone to answer: a one-shot run, a pipe
                   or the factory harness must never block on a prompt. */
                if (isatty(STDIN_FILENO) && !oneshot && !no_tools) {
                    fprintf(stderr, "\033[33m       Continue with this configuration? [Y/n] \033[0m");
                    fflush(stderr);
                    char resp[16] = {0};
                    if (fgets(resp, sizeof resp, stdin) && (resp[0] == 'n' || resp[0] == 'N')) {
                        fprintf(stderr, "\033[90m[vram] stopped. Run `basi --pick` or /model "
                                        "to change the configuration.\033[0m\n");
                        return 0;
                    }
                }
            }
        }

        fprintf(stderr, "\033[90m[server mode] spawning llama-server (holds the weights)…\033[0m\n");
        g_srv_pid = srvgen_spawn_script(script, 8181, "/tmp/basi_srvgen.log", 300);
        if (g_srv_pid < 0) {
            fprintf(stderr, "Error: llama-server failed to start (see /tmp/basi_srvgen.log and %s)\n", script);
            /* The likeliest cause of a load-time death is not fitting, so report the
               two numbers that show it. The server is gone by now, so its VRAM is
               already released — there is no delta left to measure, only this. */
            if (vram_pred > 0 && vram_before.has_gpu && vram_before.vram_budget_known)
                fprintf(stderr, "       Estimated need %.1f GB; %.1f GB was free at launch. "
                                "If it ran out, lower -ngl or -c (currently -ngl %d -c %d).\n",
                        vram_pred / 1024.0, vram_before.vram_avail_mb / 1024.0,
                        eff_ngl, eff_ctx);
            return 1;
        }

        /* The server is up and its buffers are reserved, so this is the real number.
           Recorded even when it matches, because an observation is what lets the next
           launch (and the picker) stop guessing. */
        if (vram_pred > 0 && vram_before.has_gpu && vram_before.vram_budget_known) {
            HwInfo vram_after = hw_probe();
            if (vram_after.has_gpu && vram_after.vram_budget_known &&
                vram_after.vram_avail_mb < vram_before.vram_avail_mb) {
                double used = (double) (vram_before.vram_avail_mb - vram_after.vram_avail_mb);
                double err  = used - vram_pred;
                vramobs_record(model_path, eff_ngl, eff_ctx, vram_pred, used);
                if (fabs(err) > 1024.0)
                    fprintf(stderr, "\033[90m[vram] measured %.1f GB (estimate %.1f GB, "
                                    "%.1f GB %s) — recorded for next time\033[0m\n",
                            used / 1024.0, vram_pred / 1024.0, fabs(err) / 1024.0,
                            err < 0 ? "less" : "more");
            }
        }
        atexit(kill_srv);
        basi_srv_port      = 8181;
        basi_srv_ctx_total = srv_ctx;   /* the server's context size, for the ctx meter */
        fprintf(stderr, "\033[90m[server mode] ready — generation delegated to llama-server\033[0m\n");
        }
    }

    /* Sampling knobs for the server /v1/chat/completions request (generation runs
       on llama-server, not in-process — there is no local sampler chain anymore).
       Repetition penalty damps the degenerate repeat-loop collapse; tune with
       BASI_REPEAT_PENALTY. */
    float repeat_pen = 1.1f;
    {
        const char *rp = getenv("BASI_REPEAT_PENALTY");
        if (rp) { float v = (float)atof(rp); if (v >= 1.0f && v <= 2.0f) repeat_pen = v; }
    }
    /* min_p was the one sampling parameter with no way to reach it from outside,
       which matters because model cards specify it: Qwen3.8 asks for min_p=0.0 in
       thinking mode, and a hardcoded 0.05 quietly overrode the vendor's own
       recommendation with no flag, no env var and no way to tell. */
    float min_p_v = 0.05f;
    bool  min_p_explicit = false, repeat_explicit = false;
    {
        const char *mp = getenv("BASI_MIN_P");
        if (mp) { float v = (float) atof(mp);
                  if (v >= 0.0f && v < 1.0f) { min_p_v = v; min_p_explicit = true; } }
        if (getenv("BASI_REPEAT_PENALTY")) repeat_explicit = true;
    }

    double temp_v = temp_override >= 0 ? temp_override : 0.4;
    double presence_pen = 0.0;   /* 0 = not sent */

    /* Per-model recommended sampling. BASI's defaults are one compromise applied
       to every model, and against Qwen3.8 every one of the five was wrong —
       silently, because nothing printed what was in use. A profile fills in only
       what the caller did NOT specify: an explicit flag or env var still wins. */
    {
        /* Key on whatever identifies the model in THIS mode. A hosted run has no
           local file — it has an id like "Qwen/Qwen3.8-27B-FP8", which is both
           the natural key and where this bug was first found. */
        const char *samp_key = remote_api ? srvchat_remote_model() : model_path;
        SamplingProfile prof;
        if (sampling_profile_for(samp_key, &prof) > 0) {
            char applied[256]; size_t al = 0; applied[0] = '\0';
            #define NOTE(fmt, ...) do { \
                al += (size_t) snprintf(applied + al, sizeof(applied) - al, \
                                        (al ? " " fmt : fmt), __VA_ARGS__); } while (0)
            if (prof.temperature >= 0 && temp_override < 0) {
                temp_v = prof.temperature;           NOTE("temp=%.2f", temp_v); }
            if (prof.top_p >= 0 && cli.cli_top_p == 1.0f && !getenv("BASI_TOP_P")) {
                top_p = (float) prof.top_p;          NOTE("top_p=%.2f", (double) top_p); }
            if (prof.top_k >= 0 && cli.cli_top_k == 0 && !getenv("BASI_TOP_K")) {
                top_k = prof.top_k;                  NOTE("top_k=%d", top_k); }
            if (prof.min_p >= 0 && !min_p_explicit) {
                min_p_v = (float) prof.min_p;        NOTE("min_p=%.2f", (double) min_p_v); }
            if (prof.repeat_penalty >= 0 && !repeat_explicit) {
                repeat_pen = (float) prof.repeat_penalty;
                NOTE("repeat_penalty=%.2f", (double) repeat_pen); }
            if (prof.presence_penalty >= 0) {
                presence_pen = prof.presence_penalty;
                NOTE("presence_penalty=%.2f", presence_pen); }
            #undef NOTE
            if (applied[0])
                fprintf(stderr, "\033[90m[sampling] %s  (from %s)\033[0m\n",
                        applied, prof.source);
        }
    }

    basi_srv_sampling.temperature    = temp_v;
    basi_srv_sampling.repeat_penalty = repeat_pen;
    basi_srv_sampling.repeat_last_n  = 256;
    basi_srv_sampling.min_p          = min_p_v;
    basi_srv_sampling.presence_penalty = presence_pen;
    basi_srv_sampling.top_k          = top_k;
    basi_srv_sampling.top_p          = top_p;
    basi_srv_sampling.seed           = (cli_seed == BASI_DEFAULT_SEED) ? -1 : (long) cli_seed;

    if (!no_tools && !oneshot_prompt) {
        print_startup_banner(model_path, basi_srv_ctx_total, n_gpu_layers);
        printf("\033[38;5;245mType your message, or /help. Empty line to quit.\033[0m\n\n");
        fflush(stdout);
    }

    /* Chat messages (dynamic array) */
    BasiMsg *messages = NULL;
    size_t msg_count = 0;
    size_t msg_cap   = 0;

    /* Running token totals for /cost */
    size_t session_prompt_tokens = 0;
    size_t session_gen_tokens    = 0;

    /* Session file (set after picker; system messages are not persisted) */
    FILE *session_fp = NULL;

    /* Helper to add a message (thin alias over repl_add_message). */
    #define ADD_MESSAGE(role_str, content_str) \
        repl_add_message(&messages, &msg_count, &msg_cap, session_fp, (role_str), (content_str))

    /* Non-interactive flat completion (`-p "..." --no-tools`): one generation,
     * no tool loop, none of the tool-heavy system prompt. Built for clean,
     * scriptable output — e.g. a local teacher for distillation data-gen, where
     * the agentic loop's latency, web injection, and <tool> chatter are noise.
     * stdout carries only the completion; everything else went to stderr above. */
    if (no_tools) {
        /* Default to a minimal assistant prompt; -s overrides; -s "" drops the
         * system message entirely for a pure completion. */
        const char *sys = system_override
            ? system_override
            : "You are a helpful assistant. Answer directly and concisely.";
        if (sys && *sys) ADD_MESSAGE("system", sys);
        ADD_MESSAGE("user", oneshot_prompt);

        /* No tools are registered here, so the chat request advertises none — a
           plain completion the server templates from these two messages. */
        generate_quiet = 1;  /* suppress streaming/decoration; we print result.text */
        GenerateResult r = generate_chat(messages, msg_count, NULL, NULL);
        printf("%s\n", r.text ? r.text : "");
        fflush(stdout);
        /* This path bypasses the agent loop's accounting, so bill it here — a
           scripted data-gen run over a paid API is exactly where an unnoticed
           bill accumulates. */
        session_prompt_tokens    += r.prompt_tokens;
        session_gen_tokens       += r.gen_tokens;
        session_reasoning_tokens += r.reasoning_tokens;
        cost_add_turn(r.prompt_tokens, r.cached_tokens, r.gen_tokens);
        free(r.text);
        goto cleanup;
    }

    /* Native tool-calling (phase 2a): register the tool set, then ask whether
       the server templates them and returns STRUCTURED tool_calls. Server-only, so
       tools are always "native" (the /v1/chat/completions path owns the format). */
    /* MCP servers are enumerated BEFORE the tool set is read, because their tools
       are appended to the very table basi_tool_defs() returns. Skipped when the
       phase is hard-scoped to native tools only: a `--tools read,edit` factory
       step would pay every server's startup cost and then advertise none of them,
       and those steps run in their hundreds. */
    bool want_mcp = !cli.no_mcp;
    if (want_mcp && cli.tool_subset && *cli.tool_subset && !strstr(cli.tool_subset, "mcp__"))
        want_mcp = false;
    if (want_mcp) {
        int mcp_n = 0;
        mcp_init(cli.mcp_config, /*verbose=*/!oneshot_prompt || debug_mode, &mcp_n);
    } else {
        mcp_skipped_this_run = true;   /* so /mcp says "off", not "unconfigured" */
    }

    active_tool_subset = cli.tool_subset;              /* --tools: hard-scope this phase */
    reregister_tools();
    int tool_n = basi_tools_registered();
    if (active_tool_subset && *active_tool_subset) {
        /* A subset that matches nothing is never what anyone meant, and it used to
           be reported in the same cyan as a healthy startup line. Refuse: an agent
           with no tools cannot do the job it was launched for, and the failure is
           invisible from the outside — it looks like a model that chose not to act. */
        if (tool_n == 0) {
            fprintf(stderr, "basi: --tools %s matched no tools — the session would run "
                            "with nothing to act with. Check the names against `basi --help`.\n",
                    active_tool_subset);
            return 2;
        }
        printf("\033[36m[Tools scoped to: %s (%d tool%s)]\033[0m\n",
               active_tool_subset, tool_n, tool_n == 1 ? "" : "s");
    }
    int native_tools = 1;
    generate_native_tools = native_tools;
    /* Render the answer stream as markdown, but only for the interactive REPL on
       a real terminal — -p/one-shot and piped output stay raw and parseable.
       Disable with BASI_MARKDOWN=0. */
    {
        const char *mdenv = getenv("BASI_MARKDOWN");
        generate_markdown = !oneshot_prompt && !oneshot_deepsearch_q &&
                            isatty(STDOUT_FILENO) &&
                            !(mdenv && strcmp(mdenv, "0") == 0);
    }
    printf("\033[90m[Tool mode: %s]\033[0m\n", native_tools ? "native (function-calling)" : "legacy (<tool> tags)");
    if (permission_mode == PERM_BYPASS)
        printf("\033[33m[Permissions: bypass — all tool actions auto-approved, no prompts]\033[0m\n");
    printf("\033[90m[Compaction: %s]\033[0m\n", compact_mode_name(compact_mode));
    fflush(stdout);
    if (!native_tools) basi_set_tools(NULL, 0);   /* don't advertise tools the model can't format */

    /* Tool-call grammar is now derived + applied server-side (llama-server owns it
       for /v1/chat/completions when we send `tools`), so there is no in-process
       grammar sampler to build here. */
    if (native_tools) {
        printf("\033[90m[Tool grammar: constrained decoding active (server-side)]\033[0m\n");
        fflush(stdout);
    }

    /* The date is injected per-turn (see the REPL loop) so it stays fresh on
       long-lived / resumed sessions, not stamped once here. */
    char system_prompt[16384];
    build_system_prompt(system_prompt, sizeof(system_prompt), native_tools, model_path);
    ADD_MESSAGE("system", system_prompt);

    /* Non-interactive deep research: run it, print the answer, and exit —
       skipping the session picker and the REPL entirely. */
    if (oneshot_deepsearch_q) {
        char *ans = execute_deep_search(oneshot_deepsearch_q);
        printf("\n%s\n", ans ? ans : "(no answer)");
        fflush(stdout);
        free(ans);
        goto cleanup;
    }

    /* Session selection (interactive only). --resume <file> (used by /model to
       carry the conversation across a model switch) reloads that file and
       skips the picker; otherwise list previous sessions or start new.
       session_path is retained so /model can re-exec with --resume. */
    char *session_path = NULL;
    /* One-shot runs keep no log by default (scripts would flood the session
       picker). BASI_SESSION_LOG=<file> opts in, so an eval harness can hand
       `basi-cli sleep --from` the runs whose checks failed. */
    if (oneshot) {
        const char *sl = getenv("BASI_SESSION_LOG");
        if (sl && *sl && (session_fp = fopen(sl, "a"))) session_path = strdup(sl);
    }
    if (!oneshot) {
        if (resume_path) {
            session_load_into(resume_path, &messages, &msg_count, &msg_cap,
                              basi_srv_ctx_total);
            session_fp = fopen(resume_path, "a");
            session_path = strdup(resume_path);
            printf("\033[90m[Resumed session: %s]\033[0m\n\n", resume_path);
            fflush(stdout);
        } else {
            char *sess_dir = session_dir_path();
            if (sess_dir) {
                char *load_path = session_picker(sess_dir);
                if (load_path) {
                    session_load_into(load_path, &messages, &msg_count, &msg_cap,
                                      basi_srv_ctx_total);
                    session_fp = fopen(load_path, "a");
                    session_path = strdup(load_path);
                    printf("\033[90m[Session: %s]\033[0m\n\n", load_path);
                    free(load_path);
                } else {
                    char *new_path = NULL;
                    session_fp = session_open_new(sess_dir, &new_path);
                    if (new_path) {
                        printf("\033[90m[New session: %s]\033[0m\n\n", new_path);
                        session_path = strdup(new_path);
                        free(new_path);
                    }
                }
                fflush(stdout);
                free(sess_dir);
            }
        }
    }

    char formatted_buf[FORMATTED_BUF_SZ];
    size_t prev_len = 0;

    /* Sticky status bar: interactive sessions only (no-op on a pipe / -p).
       Derive a short model tag for the bar; the ctx meter reads `ctx` live. */
    if (!oneshot_prompt) {
        char model_tag[32];
        derive_model_tag(model_path, model_tag, sizeof model_tag);
        statusbar_enable(model_tag);
    }

    {
        char tag[128];
        derive_model_tag(model_path, tag, sizeof tag);
        telemetry_set_context(srvchat_remote_active() ? srvchat_remote_base() : "local",
                              srvchat_remote_active() ? srvchat_remote_model() : tag,
                              oneshot_prompt ? "oneshot" : "repl");
        telemetry_set_session(session_path);
        g_session_path = session_path;
    }

    /* REPL loop (or a single injected turn in -p one-shot mode) */
    bool oneshot_done = false;
    while (1) {
        char *user_input;
        if (oneshot_prompt) {
            if (oneshot_done) break;          /* one-shot: exit after one turn */
            user_input = strdup(oneshot_prompt);
            oneshot_done = true;
        } else {
            statusbar_draw();   /* freshen the bar at the prompt (decision point) */
            user_input = read_line("\033[32m> \033[0m");
            if (!user_input) break; /* EOF */
            if (user_input[0] == '\0') {
                free(user_input);
                continue;
            }
        }

        /* Slash commands intercept (no model call) */
        if (user_input[0] == '/') {
            /* /model switches the active model. Handled here (not in
               handle_slash_command) because it re-execs and needs argv/argc,
               the session path, and the live ctx for teardown. */
            if (!oneshot_prompt && strncmp(user_input, "/model", 6) == 0 &&
                (user_input[6] == '\0' || user_input[6] == ' ')) {
                const char *marg = user_input + 6;
                while (*marg == ' ') marg++;
                try_model_switch(marg, argv, argc, model_path, n_gpu_layers,
                                 session_path);
                free(user_input);
                continue;
            }
            handle_slash_command(user_input,
                                 &messages, &msg_count, &msg_cap, session_fp,
                                 &prev_len, session_prompt_tokens, session_gen_tokens);
            continue;
        }

        run_agentic_turn(user_input, native_tools,
                         formatted_buf, &messages, &msg_count, &msg_cap,
                         session_fp, &prev_len,
                         &session_prompt_tokens, &session_gen_tokens);
        free(user_input);
    }

cleanup:
    /* Cleanup */
    statusbar_disable();   /* release the reserved bottom row before we exit */
    if (session_fp) fclose(session_fp);
    lsp_shutdown();
    mcp_shutdown();     /* close each server's stdin, then escalate — spec order */
    embed_shutdown();
    mem_clear();
    for (size_t i = 0; i < msg_count; i++)
        free((void *)messages[i].content);
    free(messages);
    history_free_all();

    print_session_spend(session_prompt_tokens, session_gen_tokens);
    /* Last thing on screen: what was broken while that answer was produced. */
    basi_toolstat_report(stderr);

    /* --no-tools keeps stdout to the completion alone; no sign-off banner. */
    if (!no_tools) printf("\nGoodbye!\n");
    return 0;
}
