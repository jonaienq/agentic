#include "ast.h"
#include "cli.h"
#include "common.h"
#include "fast_path.h"
#include "jq_eval.h"
#include "json_parse.h"
#include "simd.h"
#include "val.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static uint64_t g_checks = 0;
static uint64_t g_fails = 0;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        g_checks++;                                                                                \
        if (!(cond)) {                                                                             \
            g_fails++;                                                                             \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                        \
        }                                                                                          \
    } while (0)

typedef struct {
    cjq_arena_t *a;
    cjq_val_t items[64];
    size_t count;
} collect_t;

static bool collect_emit(cjq_val_t v, void *udata) {
    collect_t *c = (collect_t *)udata;
    if (c->count < 64) {
        c->items[c->count++] = v;
    }
    return true;
}

typedef struct {
    size_t hits;
} filter_count_t;

static bool count_obj_cb(const char *s, const char *e, void *udata) {
    filter_count_t *fc = (filter_count_t *)udata;
    if (s != nullptr && e > s && *s == '{') {
        fc->hits++;
    }
    return true;
}

static void test_simd(void) {
    const char *ws = "   \t\r\n   \t\t\n\r   hello";
    CHECK(cjq_simd_skip_ws(ws, ws + strlen(ws)) == ws + strlen(ws) - 5);

    char sbuf[256];
    memset(sbuf, 'a', sizeof(sbuf));
    sbuf[129] = '"';
    CHECK(cjq_simd_scan_str(sbuf, sbuf + sizeof(sbuf)) == sbuf + 129);
    sbuf[65] = '\\';
    CHECK(cjq_simd_scan_str(sbuf, sbuf + sizeof(sbuf)) == sbuf + 65);
    sbuf[17] = '\n';
    CHECK(cjq_simd_scan_str(sbuf, sbuf + sizeof(sbuf)) == sbuf + 17);

    // memchr / memrchr / find_exact across 64-byte SIMD boundaries
    char hbuf[200];
    memset(hbuf, 'x', sizeof(hbuf));
    hbuf[7] = 'Z';
    hbuf[135] = 'Z';
    CHECK(cjq_simd_memchr(hbuf, 'Z', sizeof(hbuf)) == hbuf + 7);
    CHECK(cjq_simd_memrchr(hbuf, 'Z', sizeof(hbuf)) == hbuf + 135);
    CHECK(cjq_simd_memchr(hbuf, 'Q', sizeof(hbuf)) == nullptr);
    memcpy(hbuf + 93, "needle", 6);
    CHECK(cjq_simd_find_exact(hbuf, sizeof(hbuf), "needle", 6) == hbuf + 93);
    CHECK(cjq_simd_find_exact(hbuf, sizeof(hbuf), "absent", 6) == nullptr);

    const char *nested = "{\"a\":[1,2,{\"b\":\"x\\\"y}z\"}],\"c\":true}TAIL";
    const char *after = cjq_simd_skip_value(nested, nested + strlen(nested));
    CHECK(after != nullptr && strcmp(after, "TAIL") == 0);

    const char *bad = "{\"a\": [1, 2";
    CHECK(cjq_simd_skip_value(bad, bad + strlen(bad)) == nullptr);

    // SIMD 64-byte array element counting
    const char *arr_empty = "[   \n\t ]";
    int64_t cnt = -1;
    const char *aend = nullptr;
    CHECK(cjq_simd_count_array(arr_empty, arr_empty + strlen(arr_empty), &cnt, &aend) && cnt == 0 &&
          aend == arr_empty + strlen(arr_empty));

    const char *arr_nested = "[1, {\"a\":[2,3],\"s\":\"a,b]c\"}, true, null, [4,5]]";
    CHECK(cjq_simd_count_array(arr_nested, arr_nested + strlen(arr_nested), &cnt, &aend) &&
          cnt == 5 && aend == arr_nested + strlen(arr_nested));

    // SIMD object array pre-filter
    const char *objs = "[{\"k\":\"ok\"},{\"k\":\"err\",\"v\":1},{\"k\":\"ok\"},{\"k\":\"e\\u0072r\"}]";
    filter_count_t fc = {.hits = 0};
    const char *fend = nullptr;
    CHECK(cjq_simd_filter_array_objs(objs, objs + strlen(objs), "err", 3, count_obj_cb, &fc,
                                     &fend) &&
          fc.hits == 2 && fend == objs + strlen(objs));
}

static void test_arena(void) {
    cjq_arena_t a;
    cjq_arena_init(&a, 256);

    void *p1 = cjq_arena_alloc_aligned(&a, 17, 8);
    void *p2 = cjq_arena_alloc_aligned(&a, 33, 16);
    CHECK(p1 != nullptr && ((uintptr_t)p1 % 8) == 0);
    CHECK(p2 != nullptr && ((uintptr_t)p2 % 16) == 0);

    // Force multi-block growth + reset reuse
    void *big = cjq_arena_alloc(&a, 8192);
    CHECK(big != nullptr);
    memset(big, 0x5A, 8192);

    cjq_arena_reset(&a);
    char *s = cjq_arena_strndup(&a, "hello world", 5);
    CHECK(s != nullptr && strcmp(s, "hello") == 0);

    cjq_arena_destroy(&a);
}

static void test_json_parse_and_val(void) {
    cjq_arena_t a;
    cjq_arena_init(&a, 65536);
    char err[256];

    const char *src = "{\"id\":42,\"name\":\"hello\",\"tags\":[\"a\",\"b\"],\"pi\":3.14,\"ok\":true,\"nil\":null}";
    const char *p = src;
    cjq_val_t v;
    CHECK(cjq_json_parse_one(&a, &p, src + strlen(src), &v, err, sizeof(err)) == CJQ_PARSE_OK);
    CHECK(v.kind == CJQ_OBJ);

    cjq_val_t out;
    CHECK(cjq_obj_get(v, "id", 2, &out) && out.kind == CJQ_INT && out.u.i64 == 42);
    CHECK(cjq_obj_get(v, "name", 4, &out) && out.kind == CJQ_STR && out.u.str->len == 5 &&
          memcmp(out.u.str->ptr, "hello", 5) == 0);
    CHECK(cjq_obj_get(v, "ok", 2, &out) && out.kind == CJQ_TRUE);
    CHECK(cjq_obj_get(v, "nil", 3, &out) && out.kind == CJQ_NULL);

    // Surrogate pair U+1F600 (😀 = F0 9F 98 80)
    const char *uni = "\"\\uD83D\\uDE00\"";
    p = uni;
    CHECK(cjq_json_parse_one(&a, &p, uni + strlen(uni), &v, err, sizeof(err)) == CJQ_PARSE_OK);
    CHECK(v.kind == CJQ_STR && v.u.str->len == 4 &&
          memcmp(v.u.str->ptr, "\xF0\x9F\x98\x80", 4) == 0);

    // 0x7F DEL escapes to \u007f in JSON string formatting
    cjq_buf_t jbuf;
    cjq_buf_init(&jbuf);
    CHECK(cjq_buf_append_json_str(&jbuf, "a\x7f" "b", 3));
    CHECK(jbuf.len == 10 && memcmp(jbuf.data, "\"a\\u007fb\"", 10) == 0);
    cjq_buf_destroy(&jbuf);

    // Pointer-identity equality on arrays containing NaN ([nan] | . == . -> true, [nan] == [nan] -> false)
    cjq_val_t arr1 = cjq_arr_new(&a, 1);
    cjq_val_t arr2 = cjq_arr_new(&a, 1);
    CHECK(cjq_arr_push(&a, arr1, cjq_num(&a, (double)NAN)));
    CHECK(cjq_arr_push(&a, arr2, cjq_num(&a, (double)NAN)));
    CHECK(cjq_val_eq(arr1, arr1));
    CHECK(!cjq_val_eq(arr1, arr2));

    // Reject trailing comma & leading zero
    const char *bad1 = "[1,2,]";
    p = bad1;
    CHECK(cjq_json_parse_one(&a, &p, bad1 + strlen(bad1), &v, err, sizeof(err)) == CJQ_PARSE_ERR);
    const char *bad2 = "01";
    p = bad2;
    CHECK(cjq_json_parse_one(&a, &p, bad2 + strlen(bad2), &v, err, sizeof(err)) == CJQ_PARSE_ERR);

    // Large object hash index (>= 16 keys)
    cjq_val_t big = cjq_obj_new(&a, 4);
    for (int i = 0; i < 64; ++i) {
        char k[16];
        int kn = snprintf(k, sizeof(k), "key_%02d", i);
        char *kc = cjq_arena_strndup(&a, k, (size_t)kn);
        CHECK(cjq_obj_set(&a, big, kc, (size_t)kn, cjq_int(i * 10)));
    }
    CHECK(cjq_obj_get(big, "key_42", 6, &out) && out.kind == CJQ_INT && out.u.i64 == 420);
    CHECK(!cjq_obj_has(big, "key_99", 6));

    cjq_arena_destroy(&a);
}

static void test_fast_path_planner(void) {
    cjq_arena_t pa;
    cjq_arena_init(&pa, 32768);
    char err[256];
    cjq_fmt_opts_t fmt = {.compact = true, .raw_output = true, .indent = 2};

    const char *fast_queries[] = {
        ".",
        ".user.name",
        "select(.status == \"error\") | .user.name",
        "length",
        ".[] | .id",
        ".[] | select(.status == \"error\") | .user.name",
        "map(select(.status == \"error\") | .id) | add",
        "{id, level, ms}",
        "select(.status >= 400) | {id, level, ms}",
        "{id: .id, u: .user.name, slow: (.metrics.latency_ms > 50), env: \"prod\"}",
        ".[] | select(.status == \"error\") | {id, u: .user.name}",
    };
    for (size_t i = 0; i < sizeof(fast_queries) / sizeof(fast_queries[0]); ++i) {
        cjq_ast_t *ast =
            cjq_filter_parse(&pa, fast_queries[i], strlen(fast_queries[i]), err, sizeof(err));
        CHECK(ast != nullptr);
        cjq_fast_plan_t *plan = cjq_fast_plan_compile(ast, &fmt, false);
        CHECK(plan != nullptr);
        cjq_fast_plan_destroy(plan);
    }

    // Complex query must cleanly decline fast path (return nullptr -> general VM)
    const char *slow_q = "group_by(.k) | map({k: .[0].k, n: length})";
    cjq_ast_t *slow_ast = cjq_filter_parse(&pa, slow_q, strlen(slow_q), err, sizeof(err));
    CHECK(slow_ast != nullptr);
    cjq_fast_plan_t *slow_plan = cjq_fast_plan_compile(slow_ast, &fmt, false);
    CHECK(slow_plan == nullptr);

    cjq_arena_destroy(&pa);
}

static void test_eval_basics(void) {
    cjq_arena_t pa, da;
    cjq_arena_init(&pa, 32768);
    cjq_arena_init(&da, 65536);
    char err[256];

    const char *filt = "[.items[] | select(.v > 1) | .v * 10] | add";
    cjq_ast_t *ast = cjq_filter_parse(&pa, filt, strlen(filt), err, sizeof(err));
    CHECK(ast != nullptr);

    const char *doc = "{\"items\":[{\"v\":1},{\"v\":2},{\"v\":3}]}";
    const char *p = doc;
    cjq_val_t in;
    CHECK(cjq_json_parse_one(&da, &p, doc + strlen(doc), &in, err, sizeof(err)) == CJQ_PARSE_OK);

    cjq_eval_ctx_t ctx;
    cjq_eval_ctx_init(&ctx, &da, nullptr);
    collect_t col = {.a = &da, .count = 0};
    CHECK(cjq_eval(&ctx, ast, in, collect_emit, &col));
    CHECK(col.count == 1 && col.items[0].kind == CJQ_INT && col.items[0].u.i64 == 50);

    cjq_arena_destroy(&da);
    cjq_arena_destroy(&pa);
}

typedef struct {
    cjq_arena_t *ev_arena;
    cjq_buf_t out;
    size_t count;
    size_t stop_after;
} stream_fmt_col_t;

static bool stream_fmt_cb(cjq_val_t ev, void *udata) {
    stream_fmt_col_t *c = (stream_fmt_col_t *)udata;
    cjq_fmt_opts_t fmt = {.compact = true, .indent = 2};
    (void)cjq_val_fmt(&c->out, ev, &fmt);
    (void)cjq_buf_append_ch(&c->out, '\n');
    c->count++;
    cjq_arena_reset(c->ev_arena);
    if (c->stop_after > 0 && c->count >= c->stop_after) {
        return false;
    }
    return true;
}

static void test_json_stream_parse(void) {
    cjq_arena_t ea;
    cjq_arena_init(&ea, 4096);
    char err[256];

    // Nested object/array/empties with per-event arena reset
    const char *s1 = "{\"a\":[1,{\"b\":true},[]],\"c\":{}}";
    const char *p = s1;
    stream_fmt_col_t col = {.ev_arena = &ea, .count = 0, .stop_after = 0};
    cjq_buf_init(&col.out);
    CHECK(cjq_json_stream_parse_one(&ea, &p, s1 + strlen(s1), stream_fmt_cb, &col, err,
                                    sizeof(err)) == CJQ_PARSE_OK);
    const char *want1 = "[[\"a\",0],1]\n"
                        "[[\"a\",1,\"b\"],true]\n"
                        "[[\"a\",1,\"b\"]]\n"
                        "[[\"a\",2],[]]\n"
                        "[[\"a\",2]]\n"
                        "[[\"c\"],{}]\n"
                        "[[\"c\"]]\n";
    CHECK(col.count == 7 && col.out.len == strlen(want1) &&
          memcmp(col.out.data, want1, col.out.len) == 0);

    // Duplicate & escaped keys preserved in stream order
    col.out.len = 0;
    col.count = 0;
    const char *s2 = "{\"a\\nb\":1,\"x\":2,\"a\\nb\":3}";
    p = s2;
    CHECK(cjq_json_stream_parse_one(&ea, &p, s2 + strlen(s2), stream_fmt_cb, &col, err,
                                    sizeof(err)) == CJQ_PARSE_OK);
    const char *want2 = "[[\"a\\nb\"],1]\n[[\"x\"],2]\n[[\"a\\nb\"],3]\n[[\"a\\nb\"]]\n";
    CHECK(col.count == 4 && col.out.len == strlen(want2) &&
          memcmp(col.out.data, want2, col.out.len) == 0);

    // Deep nesting (> 32 frames) with escaped keys + early stop (verifies heap stack & cleanup)
    cjq_buf_t deep;
    cjq_buf_init(&deep);
    for (int i = 0; i < 45; ++i) {
        (void)cjq_buf_append(&deep, "{\"k\\n\":", 7);
    }
    (void)cjq_buf_append(&deep, "99", 2);
    for (int i = 0; i < 45; ++i) {
        (void)cjq_buf_append_ch(&deep, '}');
    }
    col.out.len = 0;
    col.count = 0;
    col.stop_after = 0;
    p = deep.data;
    CHECK(cjq_json_stream_parse_one(&ea, &p, deep.data + deep.len, stream_fmt_cb, &col, err,
                                    sizeof(err)) == CJQ_PARSE_OK);
    CHECK(col.count == 46); // 1 leaf + 45 closing frames

    // Early stop after 2 events -> CJQ_PARSE_STOPPED
    col.out.len = 0;
    col.count = 0;
    col.stop_after = 2;
    p = deep.data;
    CHECK(cjq_json_stream_parse_one(&ea, &p, deep.data + deep.len, stream_fmt_cb, &col, err,
                                    sizeof(err)) == CJQ_PARSE_STOPPED);
    CHECK(col.count == 2);

    // Mid-document parse error emits valid prefix events then returns CJQ_PARSE_ERR
    col.out.len = 0;
    col.count = 0;
    col.stop_after = 0;
    const char *s3 = "{\"a\":[1,2],\"b\":bad}";
    p = s3;
    CHECK(cjq_json_stream_parse_one(&ea, &p, s3 + strlen(s3), stream_fmt_cb, &col, err,
                                    sizeof(err)) == CJQ_PARSE_ERR);
    CHECK(col.count == 3); // [[a,0],1], [[a,1],2], [[a,1]]

    cjq_buf_destroy(&deep);
    cjq_buf_destroy(&col.out);
    cjq_arena_destroy(&ea);
}

static FILE *make_tmp_with_bytes(const char *data, size_t len) {
    FILE *fp = tmpfile();
    if (fp == nullptr) {
        return nullptr;
    }
    if (len > 0 && fwrite(data, 1, len, fp) != len) {
        fclose(fp);
        return nullptr;
    }
    if (fflush(fp) != 0 || lseek(fileno(fp), 0, SEEK_SET) != 0) {
        fclose(fp);
        return nullptr;
    }
    return fp;
}

static void test_json_stream_parse_fd(void) {
    cjq_arena_t ea;
    cjq_arena_init(&ea, 4096);
    char err[256];

    // Build a multi-document payload exercising BOM, escapes, surrogates, edge numbers,
    // literals, concatenated docs, long (>48B and >5000B) keys, and empty containers.
    cjq_buf_t doc;
    cjq_buf_init(&doc);
    (void)cjq_buf_append(&doc, "\xEF\xBB\xBF", 3);
    const char *core_prefix =
        "{\"a\\nb\":\"c\\td\\\"e\\\\f\\/g\\b\\f\\r\",\"emoji\":\"\\uD83D\\uDE00\","
        "\"lone_hi\":\"\\uD83D\",\"lone_lo\":\"\\uDC00\",\"hi_then_a\":\"\\uD83D\\u0041\","
        "\"hi_then_nl\":\"\\uD83D\\n\",\"nums\":[0,-0,42,-42,9223372036854775807,"
        "-9223372036854775808,18446744073709551616,3.141592653589793,-1.25e-10,1E+20],"
        "\"lits\":[true,false,null,NaN,Infinity,-Infinity],\"empties\":[{},[]],\"";
    (void)cjq_buf_append(&doc, core_prefix, strlen(core_prefix));
    // 64-byte key (heap path)
    for (int i = 0; i < 64; ++i) {
        (void)cjq_buf_append_ch(&doc, (char)('a' + (i % 26)));
    }
    (void)cjq_buf_append(&doc, "\":\"med_key\",\"", 13);
    // 5000-byte key (heap shrink path)
    for (int i = 0; i < 5000; ++i) {
        (void)cjq_buf_append_ch(&doc, (char)('A' + (i % 26)));
    }
    (void)cjq_buf_append(&doc, "\":\"big_key\"}{\"concat\":1}[2][3]\"s1\"\"s2\" 99 100\n", 46);

    // Reference output from in-memory cjq_json_stream_parse_one (skipping 3-byte BOM)
    stream_fmt_col_t ref = {.ev_arena = &ea, .count = 0, .stop_after = 0};
    cjq_buf_init(&ref.out);
    const char *rp = doc.data + 3;
    const char *rend = doc.data + doc.len;
    while (rp < rend) {
        cjq_parse_status_t st =
            cjq_json_stream_parse_one(&ea, &rp, rend, stream_fmt_cb, &ref, err, sizeof(err));
        if (st == CJQ_PARSE_EOF) {
            break;
        }
        CHECK(st == CJQ_PARSE_OK);
    }
    CHECK(ref.count > 20);

    // Test across tiny and large chunk sizes to force splits at every token offset
    static const size_t k_chunks[] = {1, 2, 3, 5, 7, 13, 64, 262144};
    FILE *fp = make_tmp_with_bytes(doc.data, doc.len);
    CHECK(fp != nullptr);
    if (fp != nullptr) {
        for (size_t ci = 0; ci < sizeof(k_chunks) / sizeof(k_chunks[0]); ++ci) {
            CHECK(lseek(fileno(fp), 0, SEEK_SET) == 0);
            stream_fmt_col_t got = {.ev_arena = &ea, .count = 0, .stop_after = 0};
            cjq_buf_init(&got.out);
            bool is_rerr = false;
            cjq_parse_status_t st = cjq_json_stream_parse_fd_ex(
                fileno(fp), k_chunks[ci], &ea, stream_fmt_cb, &got, err, sizeof(err), &is_rerr);
            CHECK(st == CJQ_PARSE_OK && !is_rerr);
            CHECK(got.count == ref.count && got.out.len == ref.out.len &&
                  memcmp(got.out.data, ref.out.data, ref.out.len) == 0);
            cjq_buf_destroy(&got.out);
        }

        // Early stop at tiny chunk size
        CHECK(lseek(fileno(fp), 0, SEEK_SET) == 0);
        stream_fmt_col_t stop_col = {.ev_arena = &ea, .count = 0, .stop_after = 3};
        cjq_buf_init(&stop_col.out);
        bool is_rerr = false;
        CHECK(cjq_json_stream_parse_fd_ex(fileno(fp), 3, &ea, stream_fmt_cb, &stop_col, err,
                                          sizeof(err), &is_rerr) == CJQ_PARSE_STOPPED);
        CHECK(!is_rerr && stop_col.count == 3);
        cjq_buf_destroy(&stop_col.out);
        fclose(fp);
    }

    // > 600 KiB regular file with > 280 KiB string spanning multiple 256 KiB chunks
    cjq_buf_t huge;
    cjq_buf_init(&huge);
    (void)cjq_buf_append(&huge, "{\"pad\":\"", 8);
    for (size_t i = 0; i < 200000; ++i) {
        (void)cjq_buf_append_ch(&huge, (char)('a' + (i % 26)));
    }
    (void)cjq_buf_append(&huge, "\",\"giant\":\"", 11);
    for (size_t i = 0; i < 290000; ++i) {
        if (i == 62000 || i == 262140) {
            (void)cjq_buf_append(&huge, "\\uD83D\\uDE00\\n\\\"\\\\", 18);
        } else {
            (void)cjq_buf_append_ch(&huge, (char)('0' + (i % 10)));
        }
    }
    (void)cjq_buf_append(&huge, "\"}\n", 3);
    for (int i = 0; i < 2000; ++i) {
        char line[96];
        int ln = snprintf(line, sizeof(line),
                          "{\"idx\":%d,\"val\":%d.%03d,\"ok\":%s,\"msg\":\"item_%04d\"}\n", i, i,
                          i % 1000, (i & 1) ? "true" : "false", i);
        (void)cjq_buf_append(&huge, line, (size_t)ln);
    }
    CHECK(huge.len > 600000);

    ref.out.len = 0;
    ref.count = 0;
    rp = huge.data;
    rend = huge.data + huge.len;
    while (rp < rend) {
        cjq_parse_status_t st =
            cjq_json_stream_parse_one(&ea, &rp, rend, stream_fmt_cb, &ref, err, sizeof(err));
        if (st == CJQ_PARSE_EOF) {
            break;
        }
        CHECK(st == CJQ_PARSE_OK);
    }

    FILE *hfp = make_tmp_with_bytes(huge.data, huge.len);
    CHECK(hfp != nullptr);
    if (hfp != nullptr) {
        stream_fmt_col_t got = {.ev_arena = &ea, .count = 0, .stop_after = 0};
        cjq_buf_init(&got.out);
        bool is_rerr = false;
        cjq_parse_status_t st = cjq_json_stream_parse_fd(fileno(hfp), &ea, stream_fmt_cb, &got, err,
                                                         sizeof(err), &is_rerr);
        CHECK(st == CJQ_PARSE_OK && !is_rerr);
        CHECK(got.count == ref.count && got.out.len == ref.out.len &&
              memcmp(got.out.data, ref.out.data, ref.out.len) == 0);
        cjq_buf_destroy(&got.out);
        fclose(hfp);
    }

    // Empty / BOM-only / whitespace-only / invalid inputs with tiny chunk size = 2
    struct {
        const char *input;
        size_t len;
        cjq_parse_status_t want;
        size_t want_events;
    } edge_cases[] = {
        {"", 0, CJQ_PARSE_OK, 0},
        {"   \t\r\n  ", 8, CJQ_PARSE_OK, 0},
        {"\xEF\xBB\xBF", 3, CJQ_PARSE_OK, 0},
        {"\xEF\xBB", 2, CJQ_PARSE_ERR, 0},
        {"truex", 5, CJQ_PARSE_ERR, 0},
        {"01", 2, CJQ_PARSE_ERR, 0},
        {"1.", 2, CJQ_PARSE_ERR, 0},
        {"1e+", 3, CJQ_PARSE_ERR, 0},
        {"\"\\u12\"", 6, CJQ_PARSE_ERR, 0},
        {"\"\\uD83D\\u12\"", 12, CJQ_PARSE_ERR, 0},
        {"{\"a\":[1,2],\"b\":bad}", 19, CJQ_PARSE_ERR, 3},
    };
    for (size_t i = 0; i < sizeof(edge_cases) / sizeof(edge_cases[0]); ++i) {
        FILE *efp = make_tmp_with_bytes(edge_cases[i].input, edge_cases[i].len);
        CHECK(efp != nullptr);
        if (efp != nullptr) {
            stream_fmt_col_t got = {.ev_arena = &ea, .count = 0, .stop_after = 0};
            cjq_buf_init(&got.out);
            bool is_rerr = false;
            cjq_parse_status_t st = cjq_json_stream_parse_fd_ex(
                fileno(efp), 2, &ea, stream_fmt_cb, &got, err, sizeof(err), &is_rerr);
            CHECK(st == edge_cases[i].want && !is_rerr && got.count == edge_cases[i].want_events);
            cjq_buf_destroy(&got.out);
            fclose(efp);
        }
    }

    cjq_buf_destroy(&huge);
    cjq_buf_destroy(&ref.out);
    cjq_buf_destroy(&doc);
    cjq_arena_destroy(&ea);
}

typedef struct {
    const cjq_ast_t *ast;
    cjq_arena_t *ev_arena;
    cjq_buf_t out;
    cjq_fmt_opts_t fmt;
    bool had_err;
} stream_ref_eval_t;

static bool stream_ref_emit_cb(cjq_val_t v, void *udata) {
    stream_ref_eval_t *re = (stream_ref_eval_t *)udata;
    if (!cjq_val_fmt(&re->out, v, &re->fmt) || !cjq_buf_append_ch(&re->out, '\n')) {
        re->had_err = true;
        return false;
    }
    return true;
}

static bool stream_ref_ev_cb(cjq_val_t ev, void *udata) {
    stream_ref_eval_t *re = (stream_ref_eval_t *)udata;
    cjq_eval_ctx_t ctx;
    cjq_eval_ctx_init(&ctx, re->ev_arena, nullptr);
    bool ok = cjq_eval(&ctx, re->ast, ev, stream_ref_emit_cb, re);
    cjq_arena_reset(re->ev_arena);
    if (!ok || ctx.has_error || re->had_err) {
        re->had_err = true;
        return false;
    }
    return true;
}

static void test_json_stream_fast_fd(void) {
    cjq_arena_t ast_a;
    cjq_arena_t ev_a;
    cjq_arena_init(&ast_a, 16384);
    cjq_arena_init(&ev_a, 32768);
    char err[256];

    // Build rich corpus covering BOM, escapes, surrogates, DEL (0x7F), -0, 1e500/-1e500,
    // NaN/Infinity, empty containers, nested/reused sibling keys, and >40 nesting depth!
    cjq_buf_t doc;
    cjq_buf_init(&doc);
    (void)cjq_buf_append(&doc, "\xEF\xBB\xBF", 3);
    const char *base_json =
        "{\"a\":1,\"ms\":42.5,\"b\":\"hi\\n\\uD83D\\uDE00\"}\n"
        "{\"x\":\"a\x7f" "b\",\"\\u006ds\":-0,\"k\":[1e500,-1e500,NaN,Infinity,-Infinity,{},[]]}\n"
        "{\"nested\":{\"ms\":7},\"tail\":{\"ms\":9}}\n"
        "[{\"k\":\"v1\",\"ms\":true},{\"k\":\"v2\",\"ms\":false}]\n"
        "null 123 \"bare\x7f" "str\" {} []\n";
    (void)cjq_buf_append(&doc, base_json, strlen(base_json));
    // Deep nesting (> 40 levels to trigger path + path_vals heap relocation!)
    for (int i = 0; i < 42; ++i) {
        (void)cjq_buf_append(&doc, "{\"ms\":", 6);
    }
    (void)cjq_buf_append(&doc, "99", 2);
    for (int i = 0; i < 42; ++i) {
        (void)cjq_buf_append_ch(&doc, '}');
    }
    (void)cjq_buf_append_ch(&doc, '\n');

    FILE *fp = tmpfile();
    CHECK(fp != nullptr);
    if (fp == nullptr) {
        cjq_buf_destroy(&doc);
        cjq_arena_destroy(&ev_a);
        cjq_arena_destroy(&ast_a);
        return;
    }
    CHECK(fwrite(doc.data, 1, doc.len, fp) == doc.len);
    CHECK(fflush(fp) == 0);

    static const struct {
        const char *filter;
        bool compact;
        bool raw_output;
    } cases[] = {
        {".", true, false},
        {"select(length==2) | .[1]", true, false},
        {"select(length==2) | .[1]", false, false},
        {"select(length==2) | .[1]", true, true},
        {"select(.[0][-1]==\"ms\") | .[1]", true, false},
        {"select(length==2 and .[0][-1]==\"ms\") | .[1]", true, false},
        {"select(.[0][0]==1 and .[0][-1]==\"k\") | .[1]", true, false},
        {"select(length==2 and (.[1] | type) == \"string\") | .[1]", true, true},
        {"select(length==1) | .[0]", true, false},
        {".[1]", true, false},
        {".[0]", true, false},
    };
    static const size_t k_chunks[] = {1, 2, 3, 5, 13, 64, 0};

    for (size_t fi = 0; fi < sizeof(cases) / sizeof(cases[0]); ++fi) {
        cjq_arena_reset(&ast_a);
        cjq_ast_t *ast =
            cjq_filter_parse(&ast_a, cases[fi].filter, strlen(cases[fi].filter), err, sizeof(err));
        CHECK(ast != nullptr);
        if (ast == nullptr) {
            continue;
        }
        cjq_fmt_opts_t fmt = {
            .compact = cases[fi].compact,
            .raw_output = cases[fi].raw_output,
        };
        cjq_stream_fast_plan_t plan = {};
        CHECK(cjq_stream_fast_plan_compile(ast, &fmt, &plan));

        // Reference via general VM
        stream_ref_eval_t ref = {
            .ast = ast,
            .ev_arena = &ev_a,
            .fmt = fmt,
            .had_err = false,
        };
        cjq_buf_init(&ref.out);
        const char *rp = doc.data + 3; // skip BOM
        const char *rend = doc.data + doc.len;
        while (rp < rend) {
            cjq_parse_status_t st = cjq_json_stream_parse_one(
                &ev_a, &rp, rend, stream_ref_ev_cb, &ref, err, sizeof(err));
            if (st == CJQ_PARSE_EOF) {
                break;
            }
            CHECK(st == CJQ_PARSE_OK);
        }
        CHECK(!ref.had_err);

        for (size_t ci = 0; ci < sizeof(k_chunks) / sizeof(k_chunks[0]); ++ci) {
            CHECK(lseek(fileno(fp), 0, SEEK_SET) == 0);
            cjq_buf_t got;
            cjq_buf_init(&got);
            cjq_stream_fast_out_t fout = {
                .out = &got,
                .out_fd = -1,
                .line_term = "\n",
                .line_term_len = 1,
                .raw_output = cases[fi].raw_output,
            };
            bool is_rerr = false;
            cjq_parse_status_t st = cjq_json_stream_fast_fd_ex(
                fileno(fp), k_chunks[ci], &plan, &fout, err, sizeof(err), &is_rerr);
            CHECK(st == CJQ_PARSE_OK && !is_rerr && !fout.had_error);
            CHECK(got.len == ref.out.len &&
                  (got.len == 0 || memcmp(got.data, ref.out.data, got.len) == 0));
            cjq_buf_destroy(&got);
        }
        cjq_buf_destroy(&ref.out);
    }

    // Verify zero-alloc event reuse in general cjq_json_stream_parse_fd_ex is 100% safe when the
    // filter mutates .[0][0] across deeply nested objects (>40 levels) and siblings!
    {
        cjq_arena_reset(&ast_a);
        const char *mut_flt = "if (.[0] | length) > 0 then (.[0][0] = \"mut\") else . end";
        cjq_ast_t *ast = cjq_filter_parse(&ast_a, mut_flt, strlen(mut_flt), err, sizeof(err));
        CHECK(ast != nullptr);
        if (ast != nullptr) {
            stream_ref_eval_t ref = {
                .ast = ast,
                .ev_arena = &ev_a,
                .fmt = {.compact = true},
                .had_err = false,
            };
            cjq_buf_init(&ref.out);
            const char *rp = doc.data + 3;
            const char *rend = doc.data + doc.len;
            while (rp < rend) {
                cjq_parse_status_t st = cjq_json_stream_parse_one(
                    &ev_a, &rp, rend, stream_ref_ev_cb, &ref, err, sizeof(err));
                if (st == CJQ_PARSE_EOF) {
                    break;
                }
                CHECK(st == CJQ_PARSE_OK);
            }

            CHECK(lseek(fileno(fp), 0, SEEK_SET) == 0);
            stream_ref_eval_t got = {
                .ast = ast,
                .ev_arena = &ev_a,
                .fmt = {.compact = true},
                .had_err = false,
            };
            cjq_buf_init(&got.out);
            bool is_rerr = false;
            cjq_parse_status_t st = cjq_json_stream_parse_fd_ex(
                fileno(fp), 7, &ev_a, stream_ref_ev_cb, &got, err, sizeof(err), &is_rerr);
            CHECK(st == CJQ_PARSE_OK && !is_rerr && !got.had_err);
            CHECK(got.out.len == ref.out.len &&
                  memcmp(got.out.data, ref.out.data, got.out.len) == 0);
            cjq_buf_destroy(&got.out);
            cjq_buf_destroy(&ref.out);
        }
    }

    fclose(fp);
    cjq_buf_destroy(&doc);
    cjq_arena_destroy(&ev_a);
    cjq_arena_destroy(&ast_a);
}

static void test_fuzz_regressions(void) {
    cjq_arena_t ast_a;
    cjq_arena_t ev_a;
    cjq_arena_init(&ast_a, 16384);
    cjq_arena_init(&ev_a, 32768);
    char err[256];

    // 1. Infinite recursion in user functions must fail cleanly without stack overflow
    static const char *const rec_filters[] = {
        "def f: f; f",
        "def f(x): f(x | x); f(.)",
    };
    for (size_t i = 0; i < sizeof(rec_filters) / sizeof(rec_filters[0]); ++i) {
        cjq_arena_reset(&ast_a);
        cjq_arena_reset(&ev_a);
        cjq_ast_t *ast =
            cjq_filter_parse(&ast_a, rec_filters[i], strlen(rec_filters[i]), err, sizeof(err));
        CHECK(ast != nullptr);
        if (ast != nullptr) {
            cjq_eval_ctx_t ctx;
            cjq_eval_ctx_init(&ctx, &ev_a, nullptr);
            collect_t c = {.a = &ev_a, .count = 0};
            bool ok = cjq_eval(&ctx, ast, cjq_null(), collect_emit, &c);
            CHECK(!ok && ctx.has_error);
        }
    }

    // 2. Deep combinations (iterative, no stack overflow) and huge combinations(k) guard
    {
        cjq_arena_reset(&ast_a);
        cjq_arena_reset(&ev_a);
        const char *flt = "[range(5000) | [1]] | combinations | length";
        cjq_ast_t *ast = cjq_filter_parse(&ast_a, flt, strlen(flt), err, sizeof(err));
        CHECK(ast != nullptr);
        if (ast != nullptr) {
            cjq_eval_ctx_t ctx;
            cjq_eval_ctx_init(&ctx, &ev_a, nullptr);
            collect_t c = {.a = &ev_a, .count = 0};
            CHECK(cjq_eval(&ctx, ast, cjq_null(), collect_emit, &c));
            CHECK(c.count == 1 && c.items[0].kind == CJQ_INT && c.items[0].u.i64 == 5000);
        }

        cjq_arena_reset(&ast_a);
        cjq_arena_reset(&ev_a);
        const char *huge_k = "[1] | combinations(4294967296)";
        ast = cjq_filter_parse(&ast_a, huge_k, strlen(huge_k), err, sizeof(err));
        CHECK(ast != nullptr);
        if (ast != nullptr) {
            cjq_eval_ctx_t ctx;
            cjq_eval_ctx_init(&ctx, &ev_a, nullptr);
            collect_t c = {.a = &ev_a, .count = 0};
            CHECK(!cjq_eval(&ctx, ast, cjq_null(), collect_emit, &c) && ctx.has_error);
        }
    }

    // 3. Deeply nested array traversal: iterative flatten & recurse, depth-capped paths/leaf_paths
    {
        cjq_arena_reset(&ast_a);
        cjq_arena_reset(&ev_a);
        const char *flt = "reduce range(5000) as $_ ([1];[.]) | flatten";
        cjq_ast_t *ast = cjq_filter_parse(&ast_a, flt, strlen(flt), err, sizeof(err));
        CHECK(ast != nullptr);
        if (ast != nullptr) {
            cjq_eval_ctx_t ctx;
            cjq_eval_ctx_init(&ctx, &ev_a, nullptr);
            collect_t c = {.a = &ev_a, .count = 0};
            CHECK(cjq_eval(&ctx, ast, cjq_null(), collect_emit, &c));
            CHECK(c.count == 1 && c.items[0].kind == CJQ_ARR && c.items[0].u.arr->len == 1);
        }

        cjq_arena_reset(&ast_a);
        cjq_arena_reset(&ev_a);
        const char *flt_r = "reduce range(5000) as $_ ([1];[.]) | [.. | numbers]";
        ast = cjq_filter_parse(&ast_a, flt_r, strlen(flt_r), err, sizeof(err));
        CHECK(ast != nullptr);
        if (ast != nullptr) {
            cjq_eval_ctx_t ctx;
            cjq_eval_ctx_init(&ctx, &ev_a, nullptr);
            collect_t c = {.a = &ev_a, .count = 0};
            CHECK(cjq_eval(&ctx, ast, cjq_null(), collect_emit, &c));
            CHECK(c.count == 1 && c.items[0].kind == CJQ_ARR && c.items[0].u.arr->len == 1);
        }

        cjq_arena_reset(&ast_a);
        cjq_arena_reset(&ev_a);
        const char *flt_p = "reduce range(5000) as $_ ([1];[.]) | paths";
        ast = cjq_filter_parse(&ast_a, flt_p, strlen(flt_p), err, sizeof(err));
        CHECK(ast != nullptr);
        if (ast != nullptr) {
            cjq_eval_ctx_t ctx;
            cjq_eval_ctx_init(&ctx, &ev_a, nullptr);
            collect_t c = {.a = &ev_a, .count = 0};
            CHECK(!cjq_eval(&ctx, ast, cjq_null(), collect_emit, &c) && ctx.has_error);
        }
    }

    // 4. Floating-point range absorption must terminate instead of infinite looping
    {
        cjq_arena_reset(&ast_a);
        cjq_arena_reset(&ev_a);
        const char *flt = "[range(1e20; 1e21; 1)]";
        cjq_ast_t *ast = cjq_filter_parse(&ast_a, flt, strlen(flt), err, sizeof(err));
        CHECK(ast != nullptr);
        if (ast != nullptr) {
            cjq_eval_ctx_t ctx;
            cjq_eval_ctx_init(&ctx, &ev_a, nullptr);
            collect_t c = {.a = &ev_a, .count = 0};
            CHECK(cjq_eval(&ctx, ast, cjq_null(), collect_emit, &c));
            CHECK(c.count == 1 && c.items[0].kind == CJQ_ARR && c.items[0].u.arr->len == 1);
        }
    }

    cjq_arena_destroy(&ev_a);
    cjq_arena_destroy(&ast_a);
}

static void test_simd_stage1_parser(void) {
    cjq_arena_t a;
    cjq_arena_init(&a, 65536);
    char err[256];

    // 1. Direct cjq_simd_index_chunk consistency across arbitrary chunk sizes (1, 7, 13, 63, 64, 65, 128, 8192)
    {
        const char *sample =
            "{\"k1\":\"plain\",\"k2\":\"a\\\"b\\\\c\\\\\\\"d\","
            "\"k3\":\"\\uD83D\\uDE00\",\"arr\":[1,2.5,-0,true,false,null,{}],"
            "\"pad\":\"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\"}";
        size_t slen = strlen(sample);

        uint16_t ref_toks[512];
        cjq_s1_state_t ref_st = {.prev_delim = 1};
        uint32_t ref_n = cjq_simd_index_chunk(sample, slen, ref_toks, &ref_st);
        CHECK(ref_n > 20);

        static const size_t k_splits[] = {1, 7, 13, 63, 64, 65, 128, 8192};
        for (size_t si = 0; si < sizeof(k_splits) / sizeof(k_splits[0]); ++si) {
            size_t step = k_splits[si];
            cjq_s1_state_t st = {.prev_delim = 1};
            uint16_t got_toks[512];
            uint32_t got_n = 0;
            size_t off = 0;
            while (off < slen) {
                size_t take = slen - off;
                if (take > step) {
                    take = step;
                }
                uint16_t chunk_toks[512];
                uint32_t cn = cjq_simd_index_chunk(sample + off, take, chunk_toks, &st);
                for (uint32_t j = 0; j < cn; ++j) {
                    uint16_t raw = chunk_toks[j];
                    got_toks[got_n++] = (uint16_t)(((raw & CJQ_S1_TOK_OFF_MASK) + off) |
                                                   (raw & CJQ_S1_TOK_STR_SPECIAL));
                }
                off += take;
            }
            CHECK(got_n == ref_n);
            for (uint32_t j = 0; j < ref_n && j < got_n; ++j) {
                CHECK(got_toks[j] == ref_toks[j]);
            }
        }
    }

    // 2. Backslash & quote runs straddling exact 64-byte boundaries (63/64, 127/128, 255/256, 8191/8192)
    //    Tests \", \\", \\\", \\\\", \\\\\" across boundaries in >= 4096-byte docs!
    {
        static const struct {
            const char *esc_seq; // raw JSON escape sequence inside string
            const char *want;    // expected unescaped suffix
            bool closes_quote;   // true if sequence itself ends the string (even backslash + quote)
        } bcases[] = {
            {"\\\"", "\"", false},
            {"\\\\", "\\", false},
            {"\\\\\\\"", "\\\"", false},
            {"\\\\\\\\", "\\\\", false},
            {"\\\\\\\\\\\"", "\\\\\"", false},
        };
        static const size_t k_bounds[] = {64, 128, 256, 4096, 8192};

        for (size_t bi = 0; bi < sizeof(k_bounds) / sizeof(k_bounds[0]); ++bi) {
            size_t boundary = k_bounds[bi];
            for (size_t ci = 0; ci < sizeof(bcases) / sizeof(bcases[0]); ++ci) {
                size_t elen = strlen(bcases[ci].esc_seq);
                // Place every split position of esc_seq across `boundary`
                for (size_t split = 1; split < elen; ++split) {
                    cjq_buf_t doc;
                    cjq_buf_init(&doc);
                    // Prefix: {"v":" + padding so esc_seq starts at (boundary - split)
                    const char *pfx = "{\"v\":\"";
                    size_t pfx_len = strlen(pfx);
                    CHECK(boundary > pfx_len + split);
                    size_t pad_len = boundary - pfx_len - split;
                    (void)cjq_buf_append(&doc, pfx, pfx_len);
                    for (size_t k = 0; k < pad_len; ++k) {
                        (void)cjq_buf_append_ch(&doc, 'x');
                    }
                    (void)cjq_buf_append(&doc, bcases[ci].esc_seq, elen);
                    (void)cjq_buf_append(&doc, "tail\",\"pad\":\"", 13);
                    // Ensure total doc size >= 4096 so Stage-1 SIMD path is guaranteed active
                    for (size_t k = 0; k < 4200; ++k) {
                        (void)cjq_buf_append_ch(&doc, 'p');
                    }
                    (void)cjq_buf_append(&doc, "\"}", 2);

                    cjq_arena_reset(&a);
                    const char *p = doc.data;
                    cjq_val_t v;
                    CHECK(cjq_json_parse_one(&a, &p, doc.data + doc.len, &v, err, sizeof(err)) ==
                          CJQ_PARSE_OK);
                    CHECK(p == doc.data + doc.len && v.kind == CJQ_OBJ);
                    cjq_val_t fv;
                    CHECK(cjq_obj_get(v, "v", 1, &fv) && fv.kind == CJQ_STR);
                    size_t wlen = strlen(bcases[ci].want);
                    CHECK(fv.u.str->len == pad_len + wlen + 4);
                    CHECK(memcmp(fv.u.str->ptr + pad_len, bcases[ci].want, wlen) == 0);
                    CHECK(memcmp(fv.u.str->ptr + pad_len + wlen, "tail", 4) == 0);
                    cjq_buf_destroy(&doc);
                }
            }
        }

        // Also test closing quote right at byte 64 after \\ at 62..63 (even backslash run!)
        for (size_t bs_cnt = 1; bs_cnt <= 5; ++bs_cnt) {
            cjq_buf_t doc;
            cjq_buf_init(&doc);
            const char *pfx = "{\"v\":\"";
            size_t pad_len = 64 - strlen(pfx) - bs_cnt;
            (void)cjq_buf_append(&doc, pfx, strlen(pfx));
            for (size_t k = 0; k < pad_len; ++k) {
                (void)cjq_buf_append_ch(&doc, 'a');
            }
            for (size_t k = 0; k < bs_cnt; ++k) {
                (void)cjq_buf_append_ch(&doc, '\\');
            }
            // Byte 64 is '"'
            if ((bs_cnt & 1u) == 1u) {
                // Odd backslashes escape byte 64 '"', then byte 65 '"' closes the string
                (void)cjq_buf_append(&doc, "\"\",\"z\":\"", 8);
            } else {
                // Even backslashes: byte 64 '"' closes the string directly
                (void)cjq_buf_append(&doc, "\",\"z\":\"", 7);
            }
            for (size_t k = 0; k < 4200; ++k) {
                (void)cjq_buf_append_ch(&doc, 'z');
            }
            (void)cjq_buf_append(&doc, "\"}", 2);

            cjq_arena_reset(&a);
            const char *p = doc.data;
            cjq_val_t v;
            CHECK(cjq_json_parse_one(&a, &p, doc.data + doc.len, &v, err, sizeof(err)) ==
                  CJQ_PARSE_OK);
            CHECK(p == doc.data + doc.len && v.kind == CJQ_OBJ);
            cjq_val_t fv;
            CHECK(cjq_obj_get(v, "v", 1, &fv) && fv.kind == CJQ_STR);
            size_t exp_bs = bs_cnt / 2;
            size_t exp_qt = bs_cnt & 1u;
            CHECK(fv.u.str->len == pad_len + exp_bs + exp_qt);
            cjq_buf_destroy(&doc);
        }
    }

    // 3. Multibyte UTF-8 & \uD83D\uDE00 surrogate pairs straddling byte 63/64 and 8191/8192
    {
        static const size_t k_bounds[] = {64, 8192};
        for (size_t bi = 0; bi < sizeof(k_bounds) / sizeof(k_bounds[0]); ++bi) {
            size_t b = k_bounds[bi];
            // Raw 4-byte UTF-8 emoji F0 9F 98 80 split at every offset across b
            for (size_t split = 1; split <= 3; ++split) {
                cjq_buf_t doc;
                cjq_buf_init(&doc);
                const char *pfx = "{\"u\":\"";
                size_t pad = b - strlen(pfx) - split;
                (void)cjq_buf_append(&doc, pfx, strlen(pfx));
                for (size_t k = 0; k < pad; ++k) {
                    (void)cjq_buf_append_ch(&doc, 'm');
                }
                (void)cjq_buf_append(&doc, "\xF0\x9F\x98\x80", 4);
                (void)cjq_buf_append(&doc, "\",\"p\":\"", 7);
                for (size_t k = 0; k < 4200; ++k) {
                    (void)cjq_buf_append_ch(&doc, 'q');
                }
                (void)cjq_buf_append(&doc, "\"}", 2);

                cjq_arena_reset(&a);
                const char *p = doc.data;
                cjq_val_t v;
                CHECK(cjq_json_parse_one(&a, &p, doc.data + doc.len, &v, err, sizeof(err)) ==
                      CJQ_PARSE_OK);
                cjq_val_t fv;
                CHECK(cjq_obj_get(v, "u", 1, &fv) && fv.kind == CJQ_STR &&
                      fv.u.str->len == pad + 4 &&
                      memcmp(fv.u.str->ptr + pad, "\xF0\x9F\x98\x80", 4) == 0);
                cjq_buf_destroy(&doc);
            }

            // Escaped \uD83D\uDE00 (12 bytes) split across b at multiple offsets (including between high/low!)
            const char *surr = "\\uD83D\\uDE00";
            for (size_t split = 1; split < 12; ++split) {
                cjq_buf_t doc;
                cjq_buf_init(&doc);
                const char *pfx = "{\"s\":\"";
                size_t pad = b - strlen(pfx) - split;
                (void)cjq_buf_append(&doc, pfx, strlen(pfx));
                for (size_t k = 0; k < pad; ++k) {
                    (void)cjq_buf_append_ch(&doc, 's');
                }
                (void)cjq_buf_append(&doc, surr, 12);
                (void)cjq_buf_append(&doc, "\",\"p\":\"", 7);
                for (size_t k = 0; k < 4200; ++k) {
                    (void)cjq_buf_append_ch(&doc, 'r');
                }
                (void)cjq_buf_append(&doc, "\"}", 2);

                cjq_arena_reset(&a);
                const char *p = doc.data;
                cjq_val_t v;
                CHECK(cjq_json_parse_one(&a, &p, doc.data + doc.len, &v, err, sizeof(err)) ==
                      CJQ_PARSE_OK);
                cjq_val_t fv;
                CHECK(cjq_obj_get(v, "s", 1, &fv) && fv.kind == CJQ_STR &&
                      fv.u.str->len == pad + 4 &&
                      memcmp(fv.u.str->ptr + pad, "\xF0\x9F\x98\x80", 4) == 0);
                cjq_buf_destroy(&doc);
            }
        }
    }

    // 4. Multi-chunk (> 20 KiB) clean string + escaped string with escape in chunk 1 & close in chunk 3
    {
        cjq_buf_t doc;
        cjq_buf_init(&doc);
        (void)cjq_buf_append(&doc, "{\"clean\":\"", 10);
        for (size_t i = 0; i < 20000; ++i) {
            (void)cjq_buf_append_ch(&doc, (char)('a' + (i % 26)));
        }
        (void)cjq_buf_append(&doc, "\",\"esc\":\"hi\\n", 13);
        for (size_t i = 0; i < 20000; ++i) {
            (void)cjq_buf_append_ch(&doc, (char)('A' + (i % 26)));
        }
        (void)cjq_buf_append(&doc, "\"}", 2);

        cjq_arena_reset(&a);
        const char *p = doc.data;
        cjq_val_t v;
        CHECK(cjq_json_parse_one(&a, &p, doc.data + doc.len, &v, err, sizeof(err)) ==
              CJQ_PARSE_OK);
        cjq_val_t fc, fe;
        CHECK(cjq_obj_get(v, "clean", 5, &fc) && fc.kind == CJQ_STR && fc.u.str->len == 20000);
        CHECK(cjq_obj_get(v, "esc", 3, &fe) && fe.kind == CJQ_STR && fe.u.str->len == 20003 &&
              memcmp(fe.u.str->ptr, "hi\n", 3) == 0);
        cjq_buf_destroy(&doc);
    }

    // 5. Duplicate keys in both small (<16) and large (>=16) objects (first-key order, last-value wins)
    {
        cjq_buf_t doc;
        cjq_buf_init(&doc);
        const char *dup_prefix = "{\"small\":{\"a\":1,\"b\":2,\"a\":3,\"c\":4,\"b\":5},\"large\":{";
        (void)cjq_buf_append(&doc, dup_prefix, strlen(dup_prefix));
        for (int i = 0; i < 40; ++i) {
            char tmp[32];
            int n = snprintf(tmp, sizeof(tmp), "\"k%02d\":%d,", i, i);
            (void)cjq_buf_append(&doc, tmp, (size_t)n);
        }
        const char *dup_tail = "\"k05\":555,\"k39\":999,\"k00\":111},\"pad\":\"";
        (void)cjq_buf_append(&doc, dup_tail, strlen(dup_tail));
        for (int i = 0; i < 4200; ++i) {
            (void)cjq_buf_append_ch(&doc, 'x');
        }
        (void)cjq_buf_append(&doc, "\"}", 2);

        cjq_arena_reset(&a);
        const char *p = doc.data;
        cjq_val_t v;
        CHECK(cjq_json_parse_one(&a, &p, doc.data + doc.len, &v, err, sizeof(err)) ==
              CJQ_PARSE_OK);
        cjq_val_t sm, lg, out;
        CHECK(cjq_obj_get(v, "small", 5, &sm) && sm.kind == CJQ_OBJ && sm.u.obj->len == 3);
        CHECK(sm.u.obj->pairs[0].key_len == 1 && sm.u.obj->pairs[0].key[0] == 'a' &&
              sm.u.obj->pairs[0].val.u.i64 == 3);
        CHECK(sm.u.obj->pairs[1].key_len == 1 && sm.u.obj->pairs[1].key[0] == 'b' &&
              sm.u.obj->pairs[1].val.u.i64 == 5);
        CHECK(sm.u.obj->pairs[2].key_len == 1 && sm.u.obj->pairs[2].key[0] == 'c' &&
              sm.u.obj->pairs[2].val.u.i64 == 4);

        CHECK(cjq_obj_get(v, "large", 5, &lg) && lg.kind == CJQ_OBJ && lg.u.obj->len == 40);
        CHECK(cjq_obj_get(lg, "k00", 3, &out) && out.u.i64 == 111);
        CHECK(cjq_obj_get(lg, "k05", 3, &out) && out.u.i64 == 555);
        CHECK(cjq_obj_get(lg, "k39", 3, &out) && out.u.i64 == 999);
        CHECK(lg.u.obj->pairs[0].key_len == 3 && memcmp(lg.u.obj->pairs[0].key, "k00", 3) == 0);
        cjq_buf_destroy(&doc);
    }

    // 6. Deep nesting (1500 succeeds; 10001 exceeds CJQ_MAX_DEPTH cleanly)
    {
        cjq_buf_t deep_ok;
        cjq_buf_init(&deep_ok);
        for (int i = 0; i < 1500; ++i) {
            (void)cjq_buf_append(&deep_ok, "[{\"x\":", 6);
        }
        (void)cjq_buf_append(&deep_ok, "7", 1);
        for (int i = 0; i < 1500; ++i) {
            (void)cjq_buf_append(&deep_ok, "}]", 2);
        }
        cjq_arena_reset(&a);
        const char *p = deep_ok.data;
        cjq_val_t v;
        CHECK(cjq_json_parse_one(&a, &p, deep_ok.data + deep_ok.len, &v, err, sizeof(err)) ==
              CJQ_PARSE_OK);
        CHECK(p == deep_ok.data + deep_ok.len && v.kind == CJQ_ARR);
        cjq_buf_destroy(&deep_ok);

        cjq_buf_t too_deep;
        cjq_buf_init(&too_deep);
        for (int i = 0; i < 10001; ++i) {
            (void)cjq_buf_append_ch(&too_deep, '[');
        }
        (void)cjq_buf_append_ch(&too_deep, '1');
        for (int i = 0; i < 10001; ++i) {
            (void)cjq_buf_append_ch(&too_deep, ']');
        }
        cjq_arena_reset(&a);
        p = too_deep.data;
        CHECK(cjq_json_parse_one(&a, &p, too_deep.data + too_deep.len, &v, err, sizeof(err)) ==
              CJQ_PARSE_ERR);
        CHECK(strstr(err, "depth") != nullptr);
        cjq_buf_destroy(&too_deep);
    }

    // 7. Invalid JSON rejection in Stage-1 (>= 4096-byte docs): control chars at 63/64,
    //    attached garbage, outside-string backslashes, invalid numbers, trailing commas
    {
        static const char *const bad_snippets[] = {
            "[123foo]",
            "[1.2.3]",
            "[truebar]",
            "[falsex]",
            "[nullx]",
            "[\"a\"bar]",
            "{\"a\":\\\"b\"}",
            "[\"a\"\\\"b\"]",
            "[123\\\"b\"]",
            "[01]",
            "[-01]",
            "[1.]",
            "[1e]",
            "[1e+]",
            "[-]",
            "[+1]",
            "[.5]",
            "[1,2,]",
            "{\"a\":1,}",
            "{\"a\"\"b\":1}",
            "{\"a\":\"bad\\x\"}",
            "{\"a\":\"bad\\u123Z\"}",
            "{\"a\":\"unterminated",
        };
        for (size_t i = 0; i < sizeof(bad_snippets) / sizeof(bad_snippets[0]); ++i) {
            cjq_buf_t doc;
            cjq_buf_init(&doc);
            (void)cjq_buf_append(&doc, "{\"pad\":\"", 8);
            for (int k = 0; k < 4200; ++k) {
                (void)cjq_buf_append_ch(&doc, 'a');
            }
            (void)cjq_buf_append(&doc, "\",\"bad\":", 8);
            (void)cjq_buf_append(&doc, bad_snippets[i], strlen(bad_snippets[i]));
            (void)cjq_buf_append_ch(&doc, '}');

            cjq_arena_reset(&a);
            const char *p = doc.data;
            cjq_val_t v;
            CHECK(cjq_json_parse_one(&a, &p, doc.data + doc.len, &v, err, sizeof(err)) ==
                  CJQ_PARSE_ERR);
            cjq_buf_destroy(&doc);
        }

        // Unescaped control chars (< 0x20, including NUL and \n) placed at byte 63 and byte 64!
        static const char k_ctrls[] = {'\x00', '\x01', '\x0a', '\x1f'};
        for (size_t ci = 0; ci < sizeof(k_ctrls); ++ci) {
            for (size_t target = 63; target <= 64; ++target) {
                cjq_buf_t doc;
                cjq_buf_init(&doc);
                const char *pfx = "{\"c\":\"";
                size_t pad = target - strlen(pfx);
                (void)cjq_buf_append(&doc, pfx, strlen(pfx));
                for (size_t k = 0; k < pad; ++k) {
                    (void)cjq_buf_append_ch(&doc, 'x');
                }
                (void)cjq_buf_append_ch(&doc, k_ctrls[ci]);
                (void)cjq_buf_append(&doc, "\",\"p\":\"", 7);
                for (size_t k = 0; k < 4200; ++k) {
                    (void)cjq_buf_append_ch(&doc, 'y');
                }
                (void)cjq_buf_append(&doc, "\"}", 2);

                cjq_arena_reset(&a);
                const char *p = doc.data;
                cjq_val_t v;
                CHECK(cjq_json_parse_one(&a, &p, doc.data + doc.len, &v, err, sizeof(err)) ==
                      CJQ_PARSE_ERR);
                cjq_buf_destroy(&doc);
            }
        }
    }

    // 8. Clinger fast-float exact IEEE-754 bit parity vs strtod across edge numbers
    {
        static const char *const num_strs[] = {
            "0.0",
            "-0.0",
            "37.1",
            "-37.1",
            "3.141592653589793",
            "123456789012345.6",
            "9007199254740991.0",
            "9007199254740992.0",
            "0.0000000000000000000001",
            "0.00000000000000000000001",
            "1e22",
            "1e23",
            "1e-22",
            "1e-23",
            "1.5e+0",
            "0.0e+500",
            "1e500",
            "-1e500",
            "1e-500",
            "18446744073709551616",
        };
        cjq_buf_t doc;
        cjq_buf_init(&doc);
        (void)cjq_buf_append(&doc, "{\"nums\":[", 9);
        size_t ncnt = sizeof(num_strs) / sizeof(num_strs[0]);
        for (size_t i = 0; i < ncnt; ++i) {
            if (i > 0) {
                (void)cjq_buf_append_ch(&doc, ',');
            }
            (void)cjq_buf_append(&doc, num_strs[i], strlen(num_strs[i]));
        }
        (void)cjq_buf_append(&doc, "],\"pad\":\"", 9);
        for (int i = 0; i < 4200; ++i) {
            (void)cjq_buf_append_ch(&doc, 'n');
        }
        (void)cjq_buf_append(&doc, "\"}", 2);

        cjq_arena_reset(&a);
        const char *p = doc.data;
        cjq_val_t v;
        CHECK(cjq_json_parse_one(&a, &p, doc.data + doc.len, &v, err, sizeof(err)) ==
              CJQ_PARSE_OK);
        cjq_val_t arr;
        CHECK(cjq_obj_get(v, "nums", 4, &arr) && arr.kind == CJQ_ARR && arr.u.arr->len == ncnt);
        for (size_t i = 0; i < ncnt; ++i) {
            double got_d = cjq_val_as_double(arr.u.arr->items[i]);
            double ref_d = strtod(num_strs[i], nullptr);
            uint64_t gb = 0, rb = 0;
            memcpy(&gb, &got_d, 8);
            memcpy(&rb, &ref_d, 8);
            CHECK(gb == rb);
        }
        cjq_buf_destroy(&doc);
    }

    // 9. Multi-value NDJSON & trailing garbage detection after large root document
    {
        cjq_buf_t nd;
        cjq_buf_init(&nd);
        for (int i = 0; i < 60; ++i) {
            char line[160];
            int n = snprintf(line, sizeof(line),
                             "{\"idx\":%d,\"msg\":\"record_%03d_abcdefghijklmnopqrstuvwxyz\"}\n", i,
                             i);
            (void)cjq_buf_append(&nd, line, (size_t)n);
        }
        (void)cjq_buf_append(&nd, "TRAILING_GARBAGE", 16);

        const char *p = nd.data;
        const char *end = nd.data + nd.len;
        int parsed = 0;
        for (int i = 0; i < 60; ++i) {
            cjq_arena_reset(&a);
            cjq_val_t doc_v;
            CHECK(cjq_json_parse_one(&a, &p, end, &doc_v, err, sizeof(err)) == CJQ_PARSE_OK);
            cjq_val_t iv;
            CHECK(cjq_obj_get(doc_v, "idx", 3, &iv) && iv.kind == CJQ_INT && iv.u.i64 == i);
            parsed++;
        }
        CHECK(parsed == 60);
        // Trailing garbage must fail on the next parse call
        cjq_arena_reset(&a);
        cjq_val_t bad_v;
        CHECK(cjq_json_parse_one(&a, &p, end, &bad_v, err, sizeof(err)) == CJQ_PARSE_ERR);
        cjq_buf_destroy(&nd);

        // Empty and whitespace-only inputs return CJQ_PARSE_EOF
        const char *emp = "";
        p = emp;
        CHECK(cjq_json_parse_one(&a, &p, emp, &bad_v, err, sizeof(err)) == CJQ_PARSE_EOF);
        const char *ws_only = "   \t\r\n   ";
        p = ws_only;
        CHECK(cjq_json_parse_one(&a, &p, ws_only + strlen(ws_only), &bad_v, err, sizeof(err)) ==
              CJQ_PARSE_EOF);
    }

    cjq_arena_destroy(&a);
}

static bool run_eval_compact(const char *filter, const char *json, char *out_buf, size_t out_cap) {
    cjq_arena_t pa, da;
    cjq_arena_init(&pa, 16384);
    cjq_arena_init(&da, 65536);
    char err[256] = {};
    cjq_ast_t *ast = cjq_filter_parse(&pa, filter, strlen(filter), err, sizeof(err));
    if (ast == nullptr) {
        cjq_arena_destroy(&da);
        cjq_arena_destroy(&pa);
        return false;
    }
    const char *p = json;
    cjq_val_t doc;
    if (cjq_json_parse_one(&da, &p, json + strlen(json), &doc, err, sizeof(err)) != CJQ_PARSE_OK) {
        cjq_arena_destroy(&da);
        cjq_arena_destroy(&pa);
        return false;
    }
    cjq_eval_ctx_t ctx;
    cjq_eval_ctx_init(&ctx, &da, nullptr);
    collect_t col = {.a = &da, .count = 0};
    bool ok = cjq_eval(&ctx, ast, doc, collect_emit, &col) && !ctx.has_error;
    if (ok && out_buf != nullptr && out_cap > 0) {
        cjq_buf_t b;
        cjq_buf_init(&b);
        cjq_fmt_opts_t fmt = {.compact = true, .indent = 2};
        for (size_t i = 0; i < col.count; ++i) {
            (void)cjq_val_fmt(&b, col.items[i], &fmt);
            (void)cjq_buf_append_ch(&b, '\n');
        }
        size_t n = b.len < out_cap - 1 ? b.len : out_cap - 1;
        if (n > 0) memcpy(out_buf, b.data, n);
        out_buf[n] = '\0';
        cjq_buf_destroy(&b);
    }
    cjq_arena_destroy(&da);
    cjq_arena_destroy(&pa);
    return ok;
}

static bool run_fast_compact(const char *filter, const char *json, bool compact, char *out_buf,
                             size_t out_cap) {
    cjq_arena_t pa;
    cjq_arena_init(&pa, 16384);
    char err[256] = {};
    cjq_ast_t *ast = cjq_filter_parse(&pa, filter, strlen(filter), err, sizeof(err));
    if (ast == nullptr) {
        cjq_arena_destroy(&pa);
        return false;
    }
    cjq_fmt_opts_t fmt = {.compact = compact, .indent = 2};
    cjq_fast_plan_t *plan = cjq_fast_plan_compile(ast, &fmt, false);
    if (plan == nullptr) {
        cjq_arena_destroy(&pa);
        return false;
    }
    int fds[2];
    if (pipe(fds) != 0) {
        cjq_fast_plan_destroy(plan);
        cjq_arena_destroy(&pa);
        return false;
    }
    cjq_fast_result_t fres = {};
    bool handled = cjq_fast_exec_buffer(plan, json, strlen(json), fds[1], "\n", 1, false, 1, &fres);
    close(fds[1]);
    size_t got = 0;
    if (out_buf != nullptr && out_cap > 0) {
        while (got + 1 < out_cap) {
            ssize_t r = read(fds[0], out_buf + got, out_cap - 1 - got);
            if (r <= 0) break;
            got += (size_t)r;
        }
        out_buf[got] = '\0';
    }
    close(fds[0]);
    cjq_fast_plan_destroy(plan);
    cjq_arena_destroy(&pa);
    return handled && fres.ok;
}

static void test_wave2_fusions_and_fast_paths(void) {
    char out[4096];

    // 1. jq_eval `[expr] | length` and `map(...) | length` fusions
    CHECK(run_eval_compact("[] | length", "null", out, sizeof(out)) && strcmp(out, "0\n") == 0);
    CHECK(run_eval_compact("[empty] | length", "null", out, sizeof(out)) && strcmp(out, "0\n") == 0);
    CHECK(run_eval_compact("[1, 2, 3] | length", "null", out, sizeof(out)) &&
          strcmp(out, "3\n") == 0);
    CHECK(run_eval_compact("[.items[] | select(.ms > 40) | .service] | length",
                           "{\"items\":[{\"ms\":10,\"service\":\"a\"},{\"ms\":50,\"service\":\"b\"},"
                           "{\"ms\":80,\"service\":\"c\"}]}",
                           out, sizeof(out)) &&
          strcmp(out, "2\n") == 0);
    // Error propagation inside `[...] | length`
    CHECK(!run_eval_compact("[1, error(\"boom\")] | length", "null", out, sizeof(out)));
    CHECK(!run_eval_compact("[.items[] | select(.ms > 40) | .service] | length",
                            "{\"items\":[{\"ms\":50,\"service\":\"a\"}, 42]}", out, sizeof(out)));
    // Optional `?` inside select suppresses error and emits nothing
    CHECK(run_eval_compact("[.items[] | select(.ms? > 40) | .service] | length",
                           "{\"items\":[{\"ms\":50,\"service\":\"a\"}, 42, {\"ms\":10}]}", out,
                           sizeof(out)) &&
          strcmp(out, "1\n") == 0);
    // User-defined `def length` / `def select` / `def map` / `def to_entries` shadowing
    CHECK(run_eval_compact("def length: 999; [1, 2, 3] | length", "null", out, sizeof(out)) &&
          strcmp(out, "999\n") == 0);
    CHECK(run_eval_compact("def select(f): .; [1, 2, 3] | [.[] | select(. > 10)] | length", "null",
                           out, sizeof(out)) &&
          strcmp(out, "3\n") == 0);
    CHECK(run_eval_compact("map(. + 1) | length", "[10, 20, 30]", out, sizeof(out)) &&
          strcmp(out, "3\n") == 0);
    CHECK(run_eval_compact("map(select(. > 15)) | length", "[10, 20, 30]", out, sizeof(out)) &&
          strcmp(out, "2\n") == 0);
    CHECK(run_eval_compact("def map(f): [42]; [1, 2, 3] | map(.) | length", "null", out,
                           sizeof(out)) &&
          strcmp(out, "1\n") == 0);
    CHECK(run_eval_compact("def to_entries: [{\"key\":\"x\",\"value\":{\"dev\":true}}]; "
                           "{} | [to_entries[] | select(.value.dev == true) | .key] | length",
                           "null", out, sizeof(out)) &&
          strcmp(out, "1\n") == 0);

    // 2. jq_eval `to_entries[]` streaming, virtual entry escape, and duplicate keys
    const char *pkg_json =
        "{\"packages\":{\"a\":{\"dev\":true},\"b\":{\"dev\":false},\"c\":{\"dev\":true}}}";
    CHECK(run_eval_compact(
              "[.packages | to_entries[] | select(.value.dev == true) | .key] | length", pkg_json,
              out, sizeof(out)) &&
          strcmp(out, "2\n") == 0);
    CHECK(run_eval_compact("[.packages | to_entries[] | select(.value.dev == true) | .key]",
                           pkg_json, out, sizeof(out)) &&
          strcmp(out, "[\"a\",\"c\"]\n") == 0);
    // Escaping whole entry object must materialize on arena (ASan-verified!)
    CHECK(run_eval_compact("[.packages | to_entries[] | select(.value.dev == true)]", pkg_json, out,
                           sizeof(out)) &&
          strcmp(out, "[{\"key\":\"a\",\"value\":{\"dev\":true}},"
                      "{\"key\":\"c\",\"value\":{\"dev\":true}}]\n") == 0);
    // Duplicate keys in JSON input: last key wins!
    const char *pkg_dup =
        "{\"packages\":{\"a\":{\"dev\":true},\"a\":{\"dev\":false},\"b\":{\"dev\":true}}}";
    CHECK(run_eval_compact(
              "[.packages | to_entries[] | select(.value.dev == true) | .key] | length", pkg_dup,
              out, sizeof(out)) &&
          strcmp(out, "1\n") == 0);
    // Array `to_entries[]`
    CHECK(run_eval_compact("[to_entries[] | select(.value > 10) | .key]", "[5, 20, 3, 40]", out,
                           sizeof(out)) &&
          strcmp(out, "[1,3]\n") == 0);

    // 3. SIMD multi-index array scanner (`cjq_simd_find_arr_indices`) on small and large arrays
    {
        const char *small = "[10, 20, 30, 40]";
        cjq_arr_idx_req_t reqs[4] = {{.idx = 0}, {.idx = -1}, {.idx = -2}, {.idx = 99}};
        const char *aend = nullptr;
        CHECK(cjq_simd_find_arr_indices(small, small + strlen(small), reqs, 4, &aend));
        CHECK(aend == small + strlen(small));
        CHECK(reqs[0].found && (reqs[0].elem_e - reqs[0].elem_s) == 2 &&
              memcmp(reqs[0].elem_s, "10", 2) == 0);
        CHECK(reqs[1].found && (reqs[1].elem_e - reqs[1].elem_s) == 2 &&
              memcmp(reqs[1].elem_s, "40", 2) == 0);
        CHECK(reqs[2].found && (reqs[2].elem_e - reqs[2].elem_s) == 2 &&
              memcmp(reqs[2].elem_s, "30", 2) == 0);
        CHECK(!reqs[3].found);

        // Large array (> 256B -> exercises 64-byte SIMD loop!)
        cjq_buf_t big;
        cjq_buf_init(&big);
        (void)cjq_buf_append_ch(&big, '[');
        for (int i = 0; i < 64; ++i) {
            if (i > 0) (void)cjq_buf_append_ch(&big, ',');
            char item[64];
            int n = snprintf(item, sizeof(item), "{\"id\":%d,\"tag\":\"item-%03d\"}", i, i);
            (void)cjq_buf_append(&big, item, (size_t)n);
        }
        (void)cjq_buf_append_ch(&big, ']');

        cjq_arr_idx_req_t breqs[3] = {{.idx = 0}, {.idx = -1}, {.idx = 999}};
        CHECK(cjq_simd_find_arr_indices(big.data, big.data + big.len, breqs, 3, &aend));
        CHECK(aend == big.data + big.len);
        const char *exp0 = "{\"id\":0,\"tag\":\"item-000\"}";
        const char *exp63 = "{\"id\":63,\"tag\":\"item-063\"}";
        CHECK(breqs[0].found && (size_t)(breqs[0].elem_e - breqs[0].elem_s) == strlen(exp0) &&
              memcmp(breqs[0].elem_s, exp0, strlen(exp0)) == 0);
        CHECK(breqs[1].found && (size_t)(breqs[1].elem_e - breqs[1].elem_s) == strlen(exp63) &&
              memcmp(breqs[1].elem_s, exp63, strlen(exp63)) == 0);
        CHECK(!breqs[2].found);
        // idx < -16 cleanly declines SIMD fast path (returns false -> DOM fallback)
        cjq_arr_idx_req_t deep_neg = {.idx = -17};
        CHECK(!cjq_simd_find_arr_indices(big.data, big.data + big.len, &deep_neg, 1, &aend));
        cjq_buf_destroy(&big);

        // Empty array and malformed trailing comma
        const char *empty_a = "[]";
        cjq_arr_idx_req_t ereq = {.idx = -1};
        CHECK(cjq_simd_find_arr_indices(empty_a, empty_a + 2, &ereq, 1, &aend) && !ereq.found);
        const char *bad_a = "[1, 2,]";
        CHECK(!cjq_simd_find_arr_indices(bad_a, bad_a + strlen(bad_a), &ereq, 1, &aend));
    }

    // 4. Zero-DOM fast_path: comma multi-field, shared-arr [0]/[-1], arr_filter count/collect,
    //    and to_entries[] count (including duplicate-key parity!)
    CHECK(run_fast_compact(".name, .lockfileVersion",
                           "{\"name\":\"app\",\"lockfileVersion\":3,\"extra\":1}", true, out,
                           sizeof(out)) &&
          strcmp(out, "\"app\"\n3\n") == 0);
    // Duplicate key in root object: last key wins!
    CHECK(run_fast_compact(".name, .lockfileVersion",
                           "{\"name\":\"old\",\"lockfileVersion\":2,\"name\":\"new\"}", true, out,
                           sizeof(out)) &&
          strcmp(out, "\"new\"\n2\n") == 0);
    CHECK(run_fast_compact(".items[0], .items[-1]",
                           "{\"items\":[{\"id\":1},{\"id\":2},{\"id\":3}]}", true, out,
                           sizeof(out)) &&
          strcmp(out, "{\"id\":1}\n{\"id\":3}\n") == 0);
    CHECK(run_fast_compact(".items[0], .items[-1]", "{\"items\":[]}", true, out, sizeof(out)) &&
          strcmp(out, "null\nnull\n") == 0);
    CHECK(run_fast_compact(
              "[.items[] | select(.ms > 40) | .service] | length",
              "{\"items\":[{\"ms\":10,\"service\":\"a\"},{\"ms\":55,\"service\":\"b\"},"
              "{\"ms\":90,\"service\":\"c\"}]}",
              true, out, sizeof(out)) &&
          strcmp(out, "2\n") == 0);
    CHECK(run_fast_compact(
              "[.items[] | select(.ms > 40) | .service]",
              "{\"items\":[{\"ms\":10,\"service\":\"a\"},{\"ms\":55,\"service\":\"b\"},"
              "{\"ms\":90,\"service\":\"c\"}]}",
              true, out, sizeof(out)) &&
          strcmp(out, "[\"b\",\"c\"]\n") == 0);
    CHECK(run_fast_compact(
              "[.items[] | select(.ms > 40) | .service]",
              "{\"items\":[{\"ms\":10,\"service\":\"a\"},{\"ms\":55,\"service\":\"b\"},"
              "{\"ms\":90,\"service\":\"c\"}]}",
              false, out, sizeof(out)) &&
          strcmp(out, "[\n  \"b\",\n  \"c\"\n]\n") == 0);
    CHECK(run_fast_compact("[.items[] | select(.ms > 999) | .service]",
                           "{\"items\":[{\"ms\":10,\"service\":\"a\"}]}", false, out,
                           sizeof(out)) &&
          strcmp(out, "[]\n") == 0);
    CHECK(run_fast_compact(
              "[.packages | to_entries[] | select(.value.dev == true) | .key] | length", pkg_dup,
              true, out, sizeof(out)) &&
          strcmp(out, "1\n") == 0);
    // Duplicate outer `"items"` key: last `"items"` wins!
    CHECK(run_fast_compact("[.items[] | select(.ms > 40) | .service] | length",
                           "{\"items\":[{\"ms\":99}],\"items\":[{\"ms\":5},{\"ms\":50}]}", true,
                           out, sizeof(out)) &&
          strcmp(out, "1\n") == 0);

    // 5. Stage-2 inline int/bool fast path validation (edge cases & rejections)
    {
        cjq_arena_t a;
        cjq_arena_init(&a, 65536);
        char err[256] = {};
        // Build > 256B doc to guarantee SIMD Stage-1/Stage-2 path
        cjq_buf_t doc;
        cjq_buf_init(&doc);
        const char *hdr = "{\"a\":0,\"b\":9223372036854775807,\"c\":true,\"d\":false,\"pad\":\"";
        (void)cjq_buf_append(&doc, hdr, strlen(hdr));
        for (int i = 0; i < 300; ++i) (void)cjq_buf_append_ch(&doc, 'x');
        (void)cjq_buf_append(&doc, "\"}", 2);
        const char *p = doc.data;
        cjq_val_t v;
        CHECK(cjq_json_parse_one(&a, &p, doc.data + doc.len, &v, err, sizeof(err)) == CJQ_PARSE_OK);
        cjq_val_t fv;
        CHECK(cjq_obj_get(v, "a", 1, &fv) && fv.kind == CJQ_INT && fv.u.i64 == 0);
        CHECK(cjq_obj_get(v, "b", 1, &fv) && fv.kind == CJQ_INT && fv.u.i64 == INT64_MAX);
        CHECK(cjq_obj_get(v, "c", 1, &fv) && fv.kind == CJQ_TRUE);
        CHECK(cjq_obj_get(v, "d", 1, &fv) && fv.kind == CJQ_FALSE);
        cjq_buf_destroy(&doc);

        // Reject leading zero and trailing junk after int/bool on SIMD path
        const char *bad_docs[3] = {
            "{\"a\":01,\"pad\":\"",
            "{\"a\":42x,\"pad\":\"",
            "{\"a\":truee,\"pad\":\"",
        };
        for (int bi = 0; bi < 3; ++bi) {
            cjq_buf_t bd;
            cjq_buf_init(&bd);
            (void)cjq_buf_append(&bd, bad_docs[bi], strlen(bad_docs[bi]));
            for (int i = 0; i < 300; ++i) (void)cjq_buf_append_ch(&bd, 'y');
            (void)cjq_buf_append(&bd, "\"}", 2);
            cjq_arena_reset(&a);
            p = bd.data;
            CHECK(cjq_json_parse_one(&a, &p, bd.data + bd.len, &v, err, sizeof(err)) ==
                  CJQ_PARSE_ERR);
            cjq_buf_destroy(&bd);
        }
        cjq_arena_destroy(&a);
    }
}

static void test_security_fuzz_regressions_v036(void) {
    char out[4096];

    // 1. Stage-2 SIMD inline int64 fast path overflow boundary (INT64_MAX+1 / +2 must not wrap!)
    {
        cjq_arena_t a;
        cjq_arena_init(&a, 65536);
        cjq_buf_t doc;
        cjq_buf_init(&doc);
        const char *hdr =
            "{\"a\":9223372036854775807,\"b\":9223372036854775808,\"c\":9223372036854775809,"
            "\"d\":-9223372036854775808,\"pad\":\"";
        (void)cjq_buf_append(&doc, hdr, strlen(hdr));
        for (int i = 0; i < 600; ++i) {
            (void)cjq_buf_append_ch(&doc, 'p');
        }
        (void)cjq_buf_append(&doc, "\"}", 2);
        CHECK(doc.len >= 512);
        const char *p = doc.data;
        cjq_val_t v = cjq_null();
        char err[256] = {};
        CHECK(cjq_json_parse_one(&a, &p, doc.data + doc.len, &v, err, sizeof(err)) == CJQ_PARSE_OK);
        cjq_val_t fv;
        CHECK(cjq_obj_get(v, "a", 1, &fv) && fv.kind == CJQ_INT && fv.u.i64 == INT64_MAX);
        CHECK(cjq_obj_get(v, "b", 1, &fv) && fv.kind == CJQ_NUM && fv.u.num->raw != nullptr &&
              fv.u.num->raw_len == 19 && memcmp(fv.u.num->raw, "9223372036854775808", 19) == 0);
        CHECK(cjq_obj_get(v, "c", 1, &fv) && fv.kind == CJQ_NUM && fv.u.num->raw != nullptr &&
              fv.u.num->raw_len == 19 && memcmp(fv.u.num->raw, "9223372036854775809", 19) == 0);
        CHECK(cjq_obj_get(v, "d", 1, &fv) && fv.kind == CJQ_INT && fv.u.i64 == INT64_MIN);
        cjq_buf_destroy(&doc);
        cjq_arena_destroy(&a);
    }

    // 2. jq_eval `to_entries[]` stack-local `tmp_kstr` escape via `+` / `*` (ASan UAR regression)
    CHECK(run_eval_compact("[to_entries[] | (. + .)]", "{\"a\":1,\"b\":2}", out, sizeof(out)) &&
          strcmp(out, "[{\"key\":\"a\",\"value\":1},{\"key\":\"b\",\"value\":2}]\n") == 0);
    CHECK(run_eval_compact("[to_entries[] | (. * .)]", "{\"a\":1,\"b\":2}", out, sizeof(out)) &&
          strcmp(out, "[{\"key\":\"a\",\"value\":1},{\"key\":\"b\",\"value\":2}]\n") == 0);
    CHECK(run_eval_compact("[to_entries[] | (.value + .)]",
                           "{\"a\":{\"x\":1},\"b\":{\"y\":2}}", out, sizeof(out)) &&
          strcmp(out, "[{\"x\":1,\"key\":\"a\",\"value\":{\"x\":1}},"
                      "{\"y\":2,\"key\":\"b\",\"value\":{\"y\":2}}]\n") == 0);
    CHECK(run_eval_compact("[to_entries[] | (. + .value)]",
                           "{\"a\":{\"x\":1},\"b\":{\"y\":2}}", out, sizeof(out)) &&
          strcmp(out, "[{\"key\":\"a\",\"value\":{\"x\":1},\"x\":1},"
                      "{\"key\":\"b\",\"value\":{\"y\":2},\"y\":2}]\n") == 0);

    // 3. fast_path `exec_af_arr_scan` 0x7F DEL escaping (short + >=64B NEON two-field paths)
    CHECK(run_fast_compact("[.items[] | select(.ms > 40) | .service]",
                           "{\"items\":[{\"ms\":50,\"service\":\"a\x7f" "b\"}]}", true, out,
                           sizeof(out)) &&
          strcmp(out, "[\"a\\u007fb\"]\n") == 0);
    CHECK(run_fast_compact(
              "[.items[] | select(.ms > 40) | .service]",
              "{\"items\":[{\"ms\":50,\"service\":\"a\x7f" "b\","
              "\"pad\":\"012345678901234567890123456789012345678901234567890123456789\"}]}",
              true, out, sizeof(out)) &&
          strcmp(out, "[\"a\\u007fb\"]\n") == 0);

    // 4. fast_path `compile_comma_plan` negative index < -16 and optional `.[0]?, .[-1]?`
    {
        cjq_arena_t pa;
        cjq_arena_init(&pa, 4096);
        char perr[128] = {};
        cjq_fmt_opts_t fmt = {.compact = true, .indent = 2};
        cjq_ast_t *ast_deep =
            cjq_filter_parse(&pa, ".items[0], .items[-20]", 22, perr, sizeof(perr));
        CHECK(ast_deep != nullptr);
        cjq_fast_plan_t *p_deep = cjq_fast_plan_compile(ast_deep, &fmt, false);
        // Should not compile as COMMA_SHARED_ARR (either nullptr or multi-field)
        if (p_deep != nullptr) {
            cjq_fast_plan_destroy(p_deep);
        }
        CHECK(run_fast_compact(".[0]?.x, .[-1]?.y", "123", true, out, sizeof(out)) &&
              strcmp(out, "") == 0);
        CHECK(run_eval_compact(".[0]?, .[-1]?", "123", out, sizeof(out)) && strcmp(out, "") == 0);
        cjq_arena_destroy(&pa);
    }

    // 5. Exact-sized heap buffers with trailing comma at EOF (1-byte OOB read regressions)
    {
        static const struct {
            const char *filter;
            const char *json;
        } oob_cases[] = {
            {"[.items[] | select(.ms > 40) | .service]", "{\"items\":[{\"ms\":50,\"service\":\"a\"},"},
            {"[.items[] | select(.ms > 40) | .service]",
             "{\"items\":[{\"ms\":50,\"service\":\"a\"},   "},
            {"[.items[] | select(.ms > 40) | .service] | length", "{\"items\":[{\"ms\":50},"},
            {".[] | .service", "[{\"service\":\"a\"},"},
            {".[] | select(.ms >= 40) | .service", "[{\"ms\":50,\"service\":\"a\"},  "},
            {"map(select(.ms > 40) | .ms) | add", "[{\"ms\":50},"},
            {"map(select(.ms > 40) | .ms) | add", "[{\"ms\":50},   "},
        };
        cjq_arena_t pa;
        cjq_arena_init(&pa, 16384);
        cjq_fmt_opts_t fmt = {.compact = true, .indent = 2};
        for (size_t i = 0; i < sizeof(oob_cases) / sizeof(oob_cases[0]); ++i) {
            char perr[128] = {};
            cjq_ast_t *ast = cjq_filter_parse(&pa, oob_cases[i].filter,
                                              strlen(oob_cases[i].filter), perr, sizeof(perr));
            CHECK(ast != nullptr);
            cjq_fast_plan_t *plan = cjq_fast_plan_compile(ast, &fmt, false);
            CHECK(plan != nullptr);
            size_t jlen = strlen(oob_cases[i].json);
            char *exact = (char *)malloc(jlen);
            CHECK(exact != nullptr);
            memcpy(exact, oob_cases[i].json, jlen);
            int pfd[2];
            CHECK(pipe(pfd) == 0);
            cjq_fast_result_t res = {};
            bool handled = cjq_fast_exec_buffer(plan, exact, jlen, pfd[1], "\n", 1, false, 1, &res);
            close(pfd[0]);
            close(pfd[1]);
            // Must not succeed on truncated trailing-comma JSON (and must not OOB-read under ASan!)
            CHECK(!handled || !res.ok);
            free(exact);
            cjq_fast_plan_destroy(plan);
        }
        cjq_arena_destroy(&pa);
    }

    // 6. Arena allocation size_t overflow guard
    {
        cjq_arena_t a;
        cjq_arena_init(&a, 4096);
        CHECK(cjq_arena_alloc_aligned(&a, 16, 8) != nullptr);
        CHECK(cjq_arena_alloc_aligned(&a, SIZE_MAX - 4, 8) == nullptr);
        CHECK(cjq_arena_alloc_aligned(&a, SIZE_MAX, 8) == nullptr);
        cjq_arena_destroy(&a);
    }
}

static bool r3_dummy_obj_cb(const char *elem_s, const char *elem_e, void *udata) {
    (void)elem_s;
    (void)elem_e;
    (*(size_t *)udata)++;
    return true;
}

static void test_round3_security_and_guard_pages(void) {
    char out[512] = {};

    // 1. Arithmetic, math2 float-cast-overflow, datetime int64 overflow, and DoS bomb regressions
    CHECK(run_eval_compact("(-9223372036854775808) / -1", "null", out, sizeof(out)));
    CHECK(run_eval_compact("(-9223372036854775808) % -1", "null", out, sizeof(out)) &&
          strcmp(out, "0\n") == 0);
    CHECK(run_eval_compact("range(0; 10; 0)", "null", out, sizeof(out)) && strcmp(out, "") == 0);
    CHECK(run_eval_compact(".[-2147483648]", "[1,2,3]", out, sizeof(out)) &&
          strcmp(out, "null\n") == 0);
    CHECK(run_eval_compact(".[999999999]", "[1,2,3]", out, sizeof(out)) &&
          strcmp(out, "null\n") == 0);
    CHECK(!run_eval_compact("setpath([999999999]; 1)", "[]", out, sizeof(out)));
    CHECK(!run_eval_compact("\"a\" * 1000000000", "null", out, sizeof(out)));
    CHECK(run_eval_compact("ldexp(1; 1e308)", "null", out, sizeof(out)));
    CHECK(run_eval_compact("ldexp(1; -1e308)", "null", out, sizeof(out)) &&
          strcmp(out, "0\n") == 0);
    CHECK(run_eval_compact("ldexp(1; nan)", "null", out, sizeof(out)));
    CHECK(run_eval_compact("scalbln(1; 1e308)", "null", out, sizeof(out)));
    CHECK(!run_eval_compact("jn(1e308; 1)", "null", out, sizeof(out)));
    CHECK(run_eval_compact("yn(nan; 1)", "null", out, sizeof(out)));
    CHECK(!run_eval_compact("strftime(\"%Y-%m-%d\")", "[2000,1e15,1e15,1e15,1e15,1e15]", out,
                            sizeof(out)));
    CHECK(!run_eval_compact("strftime(\"%Y\")", "[2147483647,1e15,1]", out, sizeof(out)));
    CHECK(!run_eval_compact("strftime(\"%Y\")", "1e20", out, sizeof(out)));
    CHECK(run_eval_compact("strftime(\"%n\")", "0", out, sizeof(out)));

    // 2. PROT_NONE hardware guard-page SIMD zero-over-read test
    long ps = sysconf(_SC_PAGESIZE);
    CHECK(ps > 0);
    if (ps > 0) {
        size_t page_size = (size_t)ps;
        // Ensure at least 4100 writable bytes precede the PROT_NONE page even on 4 KiB-page Linux
        size_t data_bytes = ((4100u + page_size - 1u) / page_size) * page_size;
        char *mem = (char *)mmap(nullptr, data_bytes + page_size, PROT_READ | PROT_WRITE,
                                 MAP_PRIVATE | MAP_ANON, -1, 0);
        CHECK(mem != MAP_FAILED);
        if (mem != MAP_FAILED) {
            CHECK(mprotect(mem + data_bytes, page_size, PROT_NONE) == 0);
            char *page2 = mem + data_bytes;
            uint16_t *toks = (uint16_t *)malloc((4200 + 64) * sizeof(uint16_t));
            CHECK(toks != nullptr);
            cjq_arena_t pa;
            cjq_arena_init(&pa, 65536);

            const size_t ranges[][2] = {{0, 130}, {511, 520}, {4095, 4100}};
            for (size_t ri = 0; ri < 3 && toks != nullptr; ++ri) {
                for (size_t len = ranges[ri][0]; len <= ranges[ri][1]; ++len) {
                    char *buf = page2 - len;
                    const char *end = page2;
                    for (int pat = 0; pat < 4; ++pat) {
                        if (len > 0) {
                            if (pat == 0) {
                                memset(buf, 'a', len);
                            } else if (pat == 1) {
                                memset(buf, ' ', len);
                            } else if (pat == 2) {
                                buf[0] = '[';
                                for (size_t k = 1; k + 1 < len; ++k) {
                                    buf[k] = (k % 2 == 1) ? '1' : ',';
                                }
                                if (len >= 3 && buf[len - 2] == ',') buf[len - 2] = '1';
                                if (len >= 2) buf[len - 1] = ']';
                            } else {
                                memset(buf, ' ', len);
                                buf[0] = '[';
                                if (len >= 12) {
                                    memcpy(buf + 1, "{\"k\":\"v\"}", 9);
                                    buf[len - 1] = ']';
                                } else if (len >= 2) {
                                    buf[len - 1] = ']';
                                }
                            }
                        }
                        CHECK(cjq_simd_skip_ws(buf, end) <= end);
                        CHECK(cjq_simd_scan_str(buf, end) <= end);
                        CHECK(cjq_simd_scan_str_esc(buf, end) <= end);
                        (void)cjq_simd_skip_value(buf, end);
                        if (len > 0 && buf[0] == '[') {
                            int64_t cnt = 0;
                            const char *aend = nullptr;
                            (void)cjq_simd_count_array(buf, end, &cnt, &aend);
                            cjq_arr_idx_req_t reqs[2] = {{.idx = 0}, {.idx = -1}};
                            (void)cjq_simd_find_arr_indices(buf, end, reqs, 2, &aend);
                            size_t hits = 0;
                            (void)cjq_simd_filter_array_objs(buf, end, "\"k\"", 3, r3_dummy_obj_cb,
                                                             &hits, &aend);
                        }
                        cjq_s1_state_t s1 = {.prev_delim = 1};
                        (void)cjq_simd_index_chunk(buf, len, toks, &s1);
                        cjq_arena_reset(&pa);
                        const char *pos = buf;
                        cjq_val_t v = cjq_null();
                        char eb[64] = {};
                        (void)cjq_json_parse_one(&pa, &pos, end, &v, eb, sizeof(eb));
                    }
                }
            }
            cjq_arena_destroy(&pa);
            free(toks);
            (void)munmap(mem, data_bytes + page_size);
        }
    }
}

static void test_round4_deep_builtins_regressions(void) {
    cjq_arena_t a;
    cjq_arena_init(&a, 16384);
    char err[256] = {};

    // 1. implode edge codepoints: negative, > 0x10FFFF, UTF-16 surrogates 0xD800..0xDFFF -> U+FFFD
    {
        const char *js = "[-1, 65, 55296, 57343, 1114112, 128640]";
        const char *pos = js;
        cjq_val_t doc = cjq_null();
        CHECK(cjq_json_parse_one(&a, &pos, js + strlen(js), &doc, err, sizeof(err)) == CJQ_PARSE_OK);
        cjq_ast_t *ast = cjq_filter_parse(&a, "implode | explode", 17, err, sizeof(err));
        CHECK(ast != nullptr);
        cjq_eval_ctx_t ctx;
        cjq_eval_ctx_init(&ctx, &a, nullptr);
        collect_t col = {.a = &a};
        CHECK(cjq_eval(&ctx, ast, doc, collect_emit, &col));
        CHECK(col.count == 1 && col.items[0].kind == CJQ_ARR && col.items[0].u.arr->len == 6);
        CHECK(col.items[0].u.arr->items[0].u.i64 == 0xFFFD);
        CHECK(col.items[0].u.arr->items[1].u.i64 == 65);
        CHECK(col.items[0].u.arr->items[2].u.i64 == 0xFFFD);
        CHECK(col.items[0].u.arr->items[3].u.i64 == 0xFFFD);
        CHECK(col.items[0].u.arr->items[4].u.i64 == 0xFFFD);
        CHECK(col.items[0].u.arr->items[5].u.i64 == 128640);
    }

    // 2. Formatting empty string array element without NULL pointer arithmetic
    {
        cjq_val_t arr = cjq_arr_new(&a, 2);
        CHECK(cjq_arr_push(&a, arr, cjq_str_view(&a, "", 0)));
        CHECK(cjq_arr_push(&a, arr, cjq_str_view(&a, "ok", 2)));
        cjq_buf_t out;
        cjq_buf_init(&out);
        cjq_fmt_opts_t opts = {.compact = false, .indent = 2};
        CHECK(cjq_val_fmt(&out, arr, &opts));
        CHECK(cjq_buf_append_ch(&out, '\0'));
        CHECK(out.data != nullptr && strstr(out.data, "\"ok\"") != nullptr);
        cjq_buf_destroy(&out);
    }

    // 3. Untested builtins smoke: fromjson/tojson, bsearch, combinations, transpose, label/break, until/while
    {
        static const struct {
            const char *flt;
            const char *js;
        } cases[] = {
            {"tojson | fromjson", "{\"a\":[1,2,{\"b\":\"x\"}]}"},
            {"bsearch(3)", "[1,2,3,4,5]"},
            {"[combinations]", "[[1,2],[3,4]]"},
            {"transpose", "[[1,2],[3,4,5]]"},
            {"ascii_downcase | ascii_upcase", "\"AbC_123\""},
            {"indices(\"aa\")", "\"aaaa\""},
            {"label $o | foreach .[] as $x (0; . + $x; if . > 3 then break $o else . end)", "[1,2,3,4]"},
            {"until(. >= 5; . + 1)", "0"},
            {"[limit(4; while(. < 10; . + 2))]", "0"},
            {"isempty(empty)", "null"},
        };
        for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
            const char *pos = cases[i].js;
            cjq_val_t doc = cjq_null();
            CHECK(cjq_json_parse_one(&a, &pos, cases[i].js + strlen(cases[i].js), &doc, err,
                                     sizeof(err)) == CJQ_PARSE_OK);
            cjq_ast_t *ast =
                cjq_filter_parse(&a, cases[i].flt, strlen(cases[i].flt), err, sizeof(err));
            CHECK(ast != nullptr);
            cjq_eval_ctx_t ctx;
            cjq_eval_ctx_init(&ctx, &a, nullptr);
            collect_t col = {.a = &a};
            CHECK(cjq_eval(&ctx, ast, doc, collect_emit, &col));
            CHECK(col.count >= 1);
        }
    }

    cjq_arena_destroy(&a);
}

static void test_round5_upstream_cve_regressions(void) {
    cjq_arena_t a;
    cjq_arena_init(&a, 32768);
    char err[256] = {};

    // 1. CVE-2026-40164: per-process CSPRNG hash seed initialized & deterministic within process
    {
        uint64_t seed = atomic_load_explicit(&g_cjq_hash_seed, memory_order_relaxed);
        CHECK(seed != 0);
        uint64_t h1 = cjq_hash_bytes("alpha_key", 9);
        uint64_t h2 = cjq_hash_bytes("alpha_key", 9);
        uint64_t h3 = cjq_hash_bytes("alpha_kez", 9);
        CHECK(h1 == h2);
        CHECK(h1 != h3);
        CHECK(cjq_hash_bytes("", 0) == cjq_hash_bytes("", 0));
    }

    // 2. jqlang/jq#3911: strptime rejects embedded NUL in input AND format
    {
        static const struct {
            const char *js;
            const char *flt;
            bool expect_ok;
        } cases[] = {
            {"\"2024-01-02\"", "strptime(\"%Y-%m-%d\")", true},
            {"\"2024-01-02\\u0000trailing\"", "strptime(\"%Y-%m-%d\")", false},
            {"\"2024-01-02\"", "strptime(\"%Y-%m-%d\\u0000trailing\")", false},
            {"\"2024-01-02\\u0000\"", "strptime(\"%Y-%m-%d\\u0000\")", false},
            {"\"\\u0000\"", "strptime(\"\")", false},
            {"\"\"", "strptime(\"\\u0000\")", false},
        };
        for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
            const char *pos = cases[i].js;
            cjq_val_t doc = cjq_null();
            CHECK(cjq_json_parse_one(&a, &pos, cases[i].js + strlen(cases[i].js), &doc, err,
                                     sizeof(err)) == CJQ_PARSE_OK);
            cjq_ast_t *ast =
                cjq_filter_parse(&a, cases[i].flt, strlen(cases[i].flt), err, sizeof(err));
            CHECK(ast != nullptr);
            cjq_eval_ctx_t ctx;
            cjq_eval_ctx_init(&ctx, &a, nullptr);
            collect_t col = {.a = &a};
            bool ok = cjq_eval(&ctx, ast, doc, collect_emit, &col);
            CHECK(ok == cases[i].expect_ok);
            if (cases[i].expect_ok) {
                CHECK(col.count == 1 && col.items[0].kind == CJQ_ARR &&
                      col.items[0].u.arr->items[0].u.i64 == 2024);
            }
        }
    }

    // 3. CVE-2026-43896: cjq_val_clone depth guard (no stack overflow on >10000-deep structures)
    {
        cjq_arena_t dst_a;
        cjq_arena_init(&dst_a, 32768);

        // Shallow nested clone succeeds
        cjq_val_t ok_arr = cjq_int(42);
        for (uint32_t d = 0; d < 64; ++d) {
            cjq_val_t wrap = cjq_arr_new(&a, 1);
            CHECK(cjq_arr_push(&a, wrap, ok_arr));
            ok_arr = wrap;
        }
        bool td = false;
        cjq_val_t cloned_ok = cjq_val_clone_checked(&dst_a, ok_arr, &td);
        CHECK(!td && cjq_val_eq(ok_arr, cloned_ok));

        // 10005-deep array triggers too_deep without stack overflow
        cjq_val_t deep_arr = cjq_arr_new(&a, 0);
        for (uint32_t d = 0; d < 10005; ++d) {
            cjq_val_t wrap = cjq_arr_new(&a, 1);
            CHECK(cjq_arr_push(&a, wrap, deep_arr));
            deep_arr = wrap;
        }
        td = false;
        cjq_val_t cloned_deep = cjq_val_clone_checked(&dst_a, deep_arr, &td);
        CHECK(td && cloned_deep.kind == CJQ_NULL);

        // 10005-deep object triggers too_deep without stack overflow
        cjq_val_t deep_obj = cjq_obj_new(&a, 0);
        for (uint32_t d = 0; d < 10005; ++d) {
            cjq_val_t wrap = cjq_obj_new(&a, 1);
            CHECK(cjq_obj_set(&a, wrap, "a", 1, deep_obj));
            deep_obj = wrap;
        }
        td = false;
        cjq_val_t cloned_obj = cjq_val_clone_checked(&dst_a, deep_obj, &td);
        CHECK(td && cloned_obj.kind == CJQ_NULL);

        // Verify cjq_val_fmt on deep_obj caps cleanly with "<skipped: too deep>"
        cjq_buf_t fbuf;
        cjq_buf_init(&fbuf);
        cjq_fmt_opts_t fopts = {.compact = false, .sort_keys = true, .indent = 2};
        CHECK(cjq_val_fmt(&fbuf, deep_obj, &fopts));
        CHECK(cjq_buf_append_ch(&fbuf, '\0'));
        CHECK(strstr(fbuf.data, "<skipped: too deep>") != nullptr);
        cjq_buf_destroy(&fbuf);

        cjq_arena_destroy(&dst_a);
    }

    cjq_arena_destroy(&a);
}

static void test_wishlist_jsonc_and_cli(void) {
    cjq_arena_t a;
    cjq_arena_init(&a, 65536);
    char err[256];

    // 1. JSONC: // comments, /* */ block comments, trailing commas, strings untouched
    {
        const char *js =
            "// leading comment\n"
            "/* multi-line\n"
            "   block * comment **/\n"
            "{\n"
            "  /* key */ \"url\" /* : */ : \"https://example.com/a//b/*c*/\", // inline\r\n"
            "  \"block\": \"/* not a comment */\",\n"
            "  \"line\": \"// not a comment\",\n"
            "  \"arr\": [\n"
            "    1, // one\n"
            "    2, /* two */\n"
            "    /* trailing comma before close */\n"
            "  ],\n"
            "  \"empty_arr\": [ /* empty */ ],\n"
            "  \"empty_obj\": { // empty\n"
            "  },\n"
            "} // trailing eof comment without newline";
        const char *p = js;
        const char *end = js + strlen(js);
        cjq_val_t v;
        CHECK(cjq_json_parse_one_ex(&a, &p, end, true, &v, err, sizeof(err)) == CJQ_PARSE_OK);
        CHECK(v.kind == CJQ_OBJ);

        cjq_val_t out;
        CHECK(cjq_obj_get(v, "url", 3, &out) && out.kind == CJQ_STR &&
              out.u.str->len == strlen("https://example.com/a//b/*c*/") &&
              memcmp(out.u.str->ptr, "https://example.com/a//b/*c*/", out.u.str->len) == 0);
        CHECK(cjq_obj_get(v, "block", 5, &out) && out.kind == CJQ_STR &&
              out.u.str->len == strlen("/* not a comment */") &&
              memcmp(out.u.str->ptr, "/* not a comment */", out.u.str->len) == 0);
        CHECK(cjq_obj_get(v, "line", 4, &out) && out.kind == CJQ_STR &&
              out.u.str->len == strlen("// not a comment") &&
              memcmp(out.u.str->ptr, "// not a comment", out.u.str->len) == 0);
        CHECK(cjq_obj_get(v, "arr", 3, &out) && out.kind == CJQ_ARR && out.u.arr->len == 2 &&
              out.u.arr->items[0].u.i64 == 1 && out.u.arr->items[1].u.i64 == 2);
        CHECK(cjq_obj_get(v, "empty_arr", 9, &out) && out.kind == CJQ_ARR && out.u.arr->len == 0);
        CHECK(cjq_obj_get(v, "empty_obj", 9, &out) && out.kind == CJQ_OBJ && out.u.obj->len == 0);

        // Trailing comment at EOF -> CJQ_PARSE_EOF
        CHECK(cjq_json_parse_one_ex(&a, &p, end, true, &v, err, sizeof(err)) == CJQ_PARSE_EOF);

        // Strict mode must reject the exact same JSONC input
        p = js;
        CHECK(cjq_json_parse_one(&a, &p, end, &v, err, sizeof(err)) == CJQ_PARSE_ERR);
    }

    // 2. JSONC multi-doc & comment-only inputs
    {
        const char *only_comments = "// a\n/* b */\n// c";
        const char *p = only_comments;
        cjq_val_t v;
        CHECK(cjq_json_parse_one_ex(&a, &p, only_comments + strlen(only_comments), true, &v, err,
                                    sizeof(err)) == CJQ_PARSE_EOF);

        const char *multi = "/* d1 */{\"a\":1,}// sep\n[2,3,]/* end */";
        p = multi;
        const char *end = multi + strlen(multi);
        CHECK(cjq_json_parse_one_ex(&a, &p, end, true, &v, err, sizeof(err)) == CJQ_PARSE_OK &&
              v.kind == CJQ_OBJ);
        CHECK(cjq_json_parse_one_ex(&a, &p, end, true, &v, err, sizeof(err)) == CJQ_PARSE_OK &&
              v.kind == CJQ_ARR && v.u.arr->len == 2);
        CHECK(cjq_json_parse_one_ex(&a, &p, end, true, &v, err, sizeof(err)) == CJQ_PARSE_EOF);
    }

    // 3. JSONC error cases (unterminated block comments, lone slash, double/leading commas)
    {
        static const char *const bad_jsonc[] = {
            "/* unterminated",
            "/*/",
            "[1, /* unterminated ]",
            "{\"a\": 1, /* oops",
            "/ {\"a\": 1}",
            "[,]",
            "[,1]",
            "[1,,]",
            "[1,,2]",
            "{,}",
            "{,\"a\":1}",
            "{\"a\":1,,}",
        };
        for (size_t i = 0; i < sizeof(bad_jsonc) / sizeof(bad_jsonc[0]); ++i) {
            const char *p = bad_jsonc[i];
            cjq_val_t v;
            CHECK(cjq_json_parse_one_ex(&a, &p, p + strlen(p), true, &v, err, sizeof(err)) ==
                  CJQ_PARSE_ERR);
        }
    }

    // 4. Large JSONC (> 4096 bytes) bypasses strict Stage-1 SIMD cleanly
    {
        cjq_buf_t big;
        cjq_buf_init(&big);
        (void)cjq_buf_append(&big, "{\n  // header comment\n", 22);
        for (int i = 0; i < 200; ++i) {
            char line[64];
            int ln = snprintf(line, sizeof(line), "  \"k_%03d\": %d, /* item %d */\n", i, i, i);
            (void)cjq_buf_append(&big, line, (size_t)ln);
        }
        (void)cjq_buf_append(&big, "}\n", 2);
        CHECK(big.len > 4096);

        const char *p = big.data;
        cjq_val_t v;
        CHECK(cjq_json_parse_one_ex(&a, &p, big.data + big.len, true, &v, err, sizeof(err)) ==
              CJQ_PARSE_OK);
        CHECK(v.kind == CJQ_OBJ && v.u.obj->len == 200);
        // Strict mode must reject it
        p = big.data;
        CHECK(cjq_json_parse_one(&a, &p, big.data + big.len, &v, err, sizeof(err)) ==
              CJQ_PARSE_ERR);
        cjq_buf_destroy(&big);
    }

    // 5. CLI parsing for -i/--inplace, -q/--quiet, --jsonc
    {
        cjq_config_t cfg = {};
        char *av1[] = {"cjq", "-i", "--jsonc", ".a = 1", "a.json", "b.json"};
        CHECK(cjq_cli_parse(6, av1, &cfg) == 0);
        CHECK(cfg.inplace && cfg.jsonc && !cfg.quiet && !cfg.fmt.use_color && cfg.file_count == 2);
        cjq_config_destroy(&cfg);

        char *av2[] = {"cjq", "-qe", ".ok == true", "a.json"};
        CHECK(cjq_cli_parse(4, av2, &cfg) == 0);
        CHECK(cfg.quiet && cfg.exit_status && !cfg.inplace && cfg.file_count == 1);
        cjq_config_destroy(&cfg);

        // -i without files must fail with rc == 2
        char *av3[] = {"cjq", "-i", ".a = 1"};
        CHECK(cjq_cli_parse(3, av3, &cfg) == 2);

        // -i with -n and no files must fail with rc == 2
        char *av4[] = {"cjq", "-in", "{a:1}"};
        CHECK(cjq_cli_parse(3, av4, &cfg) == 2);

        // -i with '-' (stdin) must fail with rc == 2
        char *av5[] = {"cjq", "--inplace", ".", "-"};
        CHECK(cjq_cli_parse(4, av5, &cfg) == 2);
    }

    // 6. v0.4.0 JSONC fuzz regressions on exact-sized non-NUL-terminated malloc buffers
    {
        static const char *const exact_ok[] = {
            "/**/[1/*a*/,/*b*/]",
            "{\"k/*1*/\":\"v//2\",/*c*/}",
            "//c\r\n{\"a\":1,}//eof",
            "/*** */true",
        };
        for (size_t i = 0; i < sizeof(exact_ok) / sizeof(exact_ok[0]); ++i) {
            size_t len = strlen(exact_ok[i]);
            char *ebuf = (char *)malloc(len);
            CHECK(ebuf != nullptr);
            memcpy(ebuf, exact_ok[i], len);
            const char *p = ebuf;
            cjq_val_t v = {};
            CHECK(cjq_json_parse_one_ex(&a, &p, ebuf + len, true, &v, err, sizeof(err)) ==
                  CJQ_PARSE_OK);
            CHECK(cjq_json_parse_one_ex(&a, &p, ebuf + len, true, &v, err, sizeof(err)) ==
                  CJQ_PARSE_EOF);
            free(ebuf);
        }

        static const char *const exact_err[] = {
            "/",
            "/*",
            "/*/",
            "{\"a\":1}/",
            "[1,/*",
            "{\"a\":1,,}",
        };
        for (size_t i = 0; i < sizeof(exact_err) / sizeof(exact_err[0]); ++i) {
            size_t len = strlen(exact_err[i]);
            char *ebuf = (char *)malloc(len);
            CHECK(ebuf != nullptr);
            memcpy(ebuf, exact_err[i], len);
            const char *p = ebuf;
            cjq_val_t v = {};
            cjq_parse_status_t st =
                cjq_json_parse_one_ex(&a, &p, ebuf + len, true, &v, err, sizeof(err));
            if (st == CJQ_PARSE_OK) {
                st = cjq_json_parse_one_ex(&a, &p, ebuf + len, true, &v, err, sizeof(err));
            }
            CHECK(st == CJQ_PARSE_ERR);
            free(ebuf);
        }
    }

    cjq_arena_destroy(&a);
}

int main(void) {
    test_simd();
    test_arena();
    test_json_parse_and_val();
    test_simd_stage1_parser();
    test_fast_path_planner();
    test_eval_basics();
    test_json_stream_parse();
    test_json_stream_parse_fd();
    test_json_stream_fast_fd();
    test_fuzz_regressions();
    test_wave2_fusions_and_fast_paths();
    test_security_fuzz_regressions_v036();
    test_round3_security_and_guard_pages();
    test_round4_deep_builtins_regressions();
    test_round5_upstream_cve_regressions();
    test_wishlist_jsonc_and_cli();

    if (g_fails > 0) {
        fprintf(stderr, "cjq_tests: %llu/%llu FAILED\n", (unsigned long long)g_fails,
                (unsigned long long)g_checks);
        return 1;
    }
    printf("cjq_tests: ALL PASS (%llu checks)\n", (unsigned long long)g_checks);
    return 0;
}
