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
    test_fuzz_regressions();

    if (g_fails > 0) {
        fprintf(stderr, "cjq_tests: %llu/%llu FAILED\n", (unsigned long long)g_fails,
                (unsigned long long)g_checks);
        return 1;
    }
    printf("cjq_tests: ALL PASS (%llu checks)\n", (unsigned long long)g_checks);
    return 0;
}
