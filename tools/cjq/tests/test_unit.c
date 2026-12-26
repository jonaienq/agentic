#include "ast.h"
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

int main(void) {
    test_simd();
    test_arena();
    test_json_parse_and_val();
    test_fast_path_planner();
    test_eval_basics();
    test_json_stream_parse();
    test_json_stream_parse_fd();
    test_json_stream_fast_fd();
    test_fuzz_regressions();

    if (g_fails > 0) {
        fprintf(stderr, "cjq_tests: %llu/%llu FAILED\n", (unsigned long long)g_fails,
                (unsigned long long)g_checks);
        return 1;
    }
    printf("cjq_tests: ALL PASS (%llu checks)\n", (unsigned long long)g_checks);
    return 0;
}
