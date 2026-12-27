#include "cyq.h"
#include "cyq_simd.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>

static int g_tests_run = 0;
static int g_tests_failed = 0;

#define ASSERT_TRUE(cond)                                                                          \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                        \
            g_tests_failed++;                                                                      \
            return;                                                                                \
        }                                                                                          \
    } while (0)

#define ASSERT_STREQ(a, b)                                                                         \
    do {                                                                                           \
        const char *_a = (a);                                                                      \
        const char *_b = (b);                                                                      \
        if (_a == nullptr || _b == nullptr || strcmp(_a, _b) != 0) {                               \
            fprintf(stderr, "FAIL %s:%d: '%s' != '%s'\n", __FILE__, __LINE__,                      \
                    _a ? _a : "(null)", _b ? _b : "(null)");                                       \
            g_tests_failed++;                                                                      \
            return;                                                                                \
        }                                                                                          \
    } while (0)

#define ASSERT_VAL_STREQ(v, b)                                                                     \
    do {                                                                                           \
        const cyq_val_t *_v = (v);                                                                 \
        const char *_b = (b);                                                                      \
        size_t _blen = strlen(_b);                                                                 \
        if (_v == nullptr || (_v->type != CYQ_STR && _v->type != CYQ_DATETIME) ||                  \
            _v->u.s.len != _blen || (_blen > 0 && memcmp(_v->u.s.ptr, _b, _blen) != 0)) {          \
            fprintf(stderr, "FAIL %s:%d: '%.*s' != '%s'\n", __FILE__, __LINE__,                    \
                    _v ? (int)_v->u.s.len : 6, _v ? _v->u.s.ptr : "(null)", _b);                   \
            g_tests_failed++;                                                                      \
            return;                                                                                \
        }                                                                                          \
    } while (0)

#define ASSERT_EQ_I64(a, b)                                                                        \
    do {                                                                                           \
        int64_t _a = (a), _b = (b);                                                                \
        if (_a != _b) {                                                                            \
            fprintf(stderr, "FAIL %s:%d: %lld != %lld\n", __FILE__, __LINE__, (long long)_a,       \
                    (long long)_b);                                                                \
            g_tests_failed++;                                                                      \
            return;                                                                                \
        }                                                                                          \
    } while (0)

#define RUN_TEST(fn)                                                                               \
    do {                                                                                           \
        int _before = g_tests_failed;                                                              \
        g_tests_run++;                                                                             \
        fn();                                                                                      \
        if (g_tests_failed == _before) {                                                           \
            printf("PASS %s\n", #fn);                                                              \
        }                                                                                          \
    } while (0)

static cyq_val_t *eval_one(ag_arena_t *a, cyq_val_t *doc, const char *q) {
    cyq_err_t err = {};
    cyq_expr_t *ex = cyq_query_compile(a, q, strlen(q), &err);
    if (ex == nullptr) {
        fprintf(stderr, "compile error for '%s': %s\n", q, err.msg);
        return nullptr;
    }
    cyq_val_list_t out;
    cyq_list_init(&out);
    if (!cyq_query_eval(a, ex, doc, &out, &err)) {
        fprintf(stderr, "eval error for '%s': %s\n", q, err.msg);
        cyq_list_destroy(&out);
        return nullptr;
    }
    cyq_val_t *res = out.len > 0 ? out.items[0] : nullptr;
    cyq_list_destroy(&out);
    return res;
}

static void test_json_basic(void) {
    ag_arena_t a;
    ag_arena_init(&a, 16384);
    cyq_err_t err = {};

    const char *src =
        "\xEF\xBB\xBF{"
        "\"str\": \"hello\\nworld\\t\\u0041\\uD83D\\uDE80\","
        "\"int\": -42,"
        "\"big\": 9223372036854775807,"
        "\"flt\": 3.14159,"
        "\"t\": true, \"f\": false, \"n\": null,"
        "\"arr\": [1, [2, 3], {\"nested\": \"ok\"}]"
        "}";
    cyq_val_t *v = cyq_parse_json(&a, src, strlen(src), &err);
    ASSERT_TRUE(v != nullptr);
    ASSERT_TRUE(v->type == CYQ_MAP);

    cyq_val_t *s = cyq_map_get(v, "str", 3);
    ASSERT_TRUE(s != nullptr && s->type == CYQ_STR);
    ASSERT_STREQ(s->u.s.ptr, "hello\nworld\tA\xF0\x9F\x9A\x80");

    ASSERT_EQ_I64(cyq_map_get(v, "int", 3)->u.i, -42);
    ASSERT_EQ_I64(cyq_map_get(v, "big", 3)->u.i, INT64_MAX);
    ASSERT_TRUE(fabs(cyq_map_get(v, "flt", 3)->u.f - 3.14159) < 1e-9);
    ASSERT_TRUE(cyq_map_get(v, "t", 1)->u.b == true);
    ASSERT_TRUE(cyq_map_get(v, "f", 1)->u.b == false);
    ASSERT_TRUE(cyq_map_get(v, "n", 1)->type == CYQ_NULL);

    // Invalid JSON rejected
    ASSERT_TRUE(cyq_parse_json(&a, "{bad}", 5, &err) == nullptr);
    ASSERT_TRUE(cyq_parse_json(&a, "01", 2, &err) == nullptr);
    ASSERT_TRUE(cyq_parse_json(&a, "\"\\uD800\"", 8, &err) == nullptr);
    ASSERT_TRUE(cyq_parse_json(&a, "1 2", 3, &err) == nullptr);

    ag_arena_destroy(&a);
}

static void test_json_multidoc(void) {
    ag_arena_t a;
    ag_arena_init(&a, 16384);
    cyq_err_t err = {};
    cyq_val_list_t docs;
    cyq_list_init(&docs);

    // Empty, whitespace-only, and BOM-only inputs -> 0 documents
    ASSERT_TRUE(cyq_parse_json_docs(&a, "", 0, &docs, &err));
    ASSERT_EQ_I64((int64_t)docs.len, 0);
    ASSERT_TRUE(cyq_parse_json_docs(&a, " \t\r\n  ", 6, &docs, &err));
    ASSERT_EQ_I64((int64_t)docs.len, 0);
    ASSERT_TRUE(cyq_parse_json_docs(&a, "\xEF\xBB\xBF \n\t", 6, &docs, &err));
    ASSERT_EQ_I64((int64_t)docs.len, 0);

    // Multi-line JSONL with UTF-8 BOM and blank lines
    const char *jsonl = "\xEF\xBB\xBF{\"a\":1}\n{\"a\":2}\n\n  {\"a\":3}\r\n";
    ASSERT_TRUE(cyq_parse_json_docs(&a, jsonl, strlen(jsonl), &docs, &err));
    ASSERT_EQ_I64((int64_t)docs.len, 3);
    ASSERT_EQ_I64(cyq_map_get(docs.items[0], "a", 1)->u.i, 1);
    ASSERT_EQ_I64(cyq_map_get(docs.items[1], "a", 1)->u.i, 2);
    ASSERT_EQ_I64(cyq_map_get(docs.items[2], "a", 1)->u.i, 3);
    docs.len = 0;

    // Concatenated JSON objects and mixed scalars
    const char *concat = "{\"k\":1}{\"k\":2} 10 20 \"hi\" true null [7]";
    ASSERT_TRUE(cyq_parse_json_docs(&a, concat, strlen(concat), &docs, &err));
    ASSERT_EQ_I64((int64_t)docs.len, 8);
    ASSERT_EQ_I64(cyq_map_get(docs.items[0], "k", 1)->u.i, 1);
    ASSERT_EQ_I64(cyq_map_get(docs.items[1], "k", 1)->u.i, 2);
    ASSERT_EQ_I64(docs.items[2]->u.i, 10);
    ASSERT_EQ_I64(docs.items[3]->u.i, 20);
    ASSERT_STREQ(docs.items[4]->u.s.ptr, "hi");
    ASSERT_TRUE(docs.items[5]->type == CYQ_BOOL && docs.items[5]->u.b == true);
    ASSERT_TRUE(docs.items[6]->type == CYQ_NULL);
    ASSERT_EQ_I64(docs.items[7]->u.arr.items[0]->u.i, 7);
    docs.len = 0;

    // Malformed multi-doc JSON rejected
    const char *bad_cases[] = {
        "{\"a\":1} bogus",
        "{\"a\":1}, {\"b\":2}",
        "{\"a\":1}\n{\"b\":",
        "truefalse",
        "123abc",
        "1-2",
    };
    for (size_t i = 0; i < sizeof(bad_cases) / sizeof(bad_cases[0]); ++i) {
        docs.len = 0;
        ASSERT_TRUE(!cyq_parse_json_docs(&a, bad_cases[i], strlen(bad_cases[i]), &docs, &err));
    }

    cyq_list_destroy(&docs);
    ag_arena_destroy(&a);
}

static void test_yaml_structures_and_schema(void) {
    ag_arena_t a;
    ag_arena_init(&a, 16384);
    cyq_err_t err = {};
    cyq_val_list_t docs;
    cyq_list_init(&docs);

    const char *yaml =
        "# Leading comment\n"
        "name: cyq # trailing comment\n"
        "url: https://example.com:8080/a#frag\n"
        "norway: no\n"
        "yes_str: yes\n"
        "enabled: true\n"
        "disabled: FALSE\n"
        "nothing: ~\n"
        "also_null:\n"
        "dec: -12345\n"
        "hex: 0x1f\n"
        "oct: 0o755\n"
        "flt: 2.5e2\n"
        "pos_inf: .inf\n"
        "neg_inf: -.inf\n"
        "not_a_num: .nan\n"
        "forced_str: !!str 123\n"
        "dquoted: \"line1\\n\\t\\\"ok\\\"\"\n"
        "squoted: 'it''s fine'\n"
        "same_indent_seq:\n"
        "- first\n"
        "- second\n"
        "flow_arr: [1, 2, {k: v}, ]\n"
        "flow_map: {x: 10, \"y.z\": [true, false]}\n"
        "nested_seq:\n"
        "  - - a\n"
        "    - b\n"
        "  - - c\n";

    ASSERT_TRUE(cyq_parse_yaml(&a, yaml, strlen(yaml), &docs, &err));
    ASSERT_EQ_I64((int64_t)docs.len, 1);
    cyq_val_t *root = docs.items[0];
    ASSERT_TRUE(root->type == CYQ_MAP);

    ASSERT_VAL_STREQ(cyq_map_get(root, "name", 4), "cyq");
    ASSERT_VAL_STREQ(cyq_map_get(root, "url", 3), "https://example.com:8080/a#frag");
    // YAML 1.2 core schema: yes/no are strings!
    ASSERT_TRUE(cyq_map_get(root, "norway", 6)->type == CYQ_STR);
    ASSERT_VAL_STREQ(cyq_map_get(root, "norway", 6), "no");
    ASSERT_TRUE(cyq_map_get(root, "yes_str", 7)->type == CYQ_STR);
    ASSERT_TRUE(cyq_map_get(root, "enabled", 7)->type == CYQ_BOOL &&
                cyq_map_get(root, "enabled", 7)->u.b == true);
    ASSERT_TRUE(cyq_map_get(root, "disabled", 8)->type == CYQ_BOOL &&
                cyq_map_get(root, "disabled", 8)->u.b == false);
    ASSERT_TRUE(cyq_map_get(root, "nothing", 7)->type == CYQ_NULL);
    ASSERT_TRUE(cyq_map_get(root, "also_null", 9)->type == CYQ_NULL);
    ASSERT_EQ_I64(cyq_map_get(root, "dec", 3)->u.i, -12345);
    ASSERT_EQ_I64(cyq_map_get(root, "hex", 3)->u.i, 31);
    ASSERT_EQ_I64(cyq_map_get(root, "oct", 3)->u.i, 0755);
    ASSERT_TRUE(fabs(cyq_map_get(root, "flt", 3)->u.f - 250.0) < 1e-9);
    ASSERT_TRUE(isinf(cyq_map_get(root, "pos_inf", 7)->u.f) &&
                cyq_map_get(root, "pos_inf", 7)->u.f > 0);
    ASSERT_TRUE(isinf(cyq_map_get(root, "neg_inf", 7)->u.f) &&
                cyq_map_get(root, "neg_inf", 7)->u.f < 0);
    ASSERT_TRUE(isnan(cyq_map_get(root, "not_a_num", 9)->u.f));
    ASSERT_TRUE(cyq_map_get(root, "forced_str", 10)->type == CYQ_STR);
    ASSERT_VAL_STREQ(cyq_map_get(root, "forced_str", 10), "123");
    ASSERT_VAL_STREQ(cyq_map_get(root, "dquoted", 7), "line1\n\t\"ok\"");
    ASSERT_VAL_STREQ(cyq_map_get(root, "squoted", 7), "it's fine");

    cyq_val_t *sis = cyq_map_get(root, "same_indent_seq", 15);
    ASSERT_TRUE(sis->type == CYQ_ARRAY && sis->u.arr.len == 2);
    ASSERT_VAL_STREQ(sis->u.arr.items[0], "first");
    ASSERT_VAL_STREQ(sis->u.arr.items[1], "second");

    cyq_val_t *fa = cyq_map_get(root, "flow_arr", 8);
    ASSERT_TRUE(fa->type == CYQ_ARRAY && fa->u.arr.len == 3);
    ASSERT_VAL_STREQ(cyq_map_get(fa->u.arr.items[2], "k", 1), "v");

    cyq_val_t *ns = cyq_map_get(root, "nested_seq", 10);
    ASSERT_TRUE(ns->type == CYQ_ARRAY && ns->u.arr.len == 2);
    ASSERT_EQ_I64((int64_t)ns->u.arr.items[0]->u.arr.len, 2);
    ASSERT_VAL_STREQ(ns->u.arr.items[1]->u.arr.items[0], "c");

    cyq_list_destroy(&docs);
    ag_arena_destroy(&a);
}

static void test_yaml_block_scalars(void) {
    ag_arena_t a;
    ag_arena_init(&a, 16384);
    cyq_err_t err = {};
    cyq_val_list_t docs;
    cyq_list_init(&docs);

    const char *yaml =
        "lit_clip: |\n"
        "  hello\n"
        "  world\n"
        "\n"
        "lit_strip: |-\n"
        "  no newline\n"
        "  at end\n"
        "lit_keep: |+\n"
        "  keep\n"
        "\n"
        "folded_clip: >\n"
        "  folded\n"
        "  into one\n"
        "\n"
        "  paragraph two\n"
        "    indented\n"
        "  back\n"
        "folded_strip: >-\n"
        "  alpha\n"
        "  beta\n";

    ASSERT_TRUE(cyq_parse_yaml(&a, yaml, strlen(yaml), &docs, &err));
    cyq_val_t *root = docs.items[0];
    ASSERT_STREQ(cyq_map_get(root, "lit_clip", 8)->u.s.ptr, "hello\nworld\n");
    ASSERT_STREQ(cyq_map_get(root, "lit_strip", 9)->u.s.ptr, "no newline\nat end");
    ASSERT_STREQ(cyq_map_get(root, "lit_keep", 8)->u.s.ptr, "keep\n\n");
    ASSERT_STREQ(cyq_map_get(root, "folded_clip", 11)->u.s.ptr,
                 "folded into one\nparagraph two\n  indented\nback\n");
    ASSERT_STREQ(cyq_map_get(root, "folded_strip", 12)->u.s.ptr, "alpha beta");

    cyq_list_destroy(&docs);
    ag_arena_destroy(&a);
}

static void test_yaml_anchors_aliases_merge_compose(void) {
    ag_arena_t a;
    ag_arena_init(&a, 16384);
    cyq_err_t err = {};
    cyq_val_list_t docs;
    cyq_list_init(&docs);

    const char *compose =
        "x-logging: &default-logging\n"
        "  driver: json-file\n"
        "  options:\n"
        "    max-size: 10m\n"
        "x-common: &common\n"
        "  restart: unless-stopped\n"
        "  logging: *default-logging\n"
        "x-extra: &extra\n"
        "  restart: always\n"
        "  cpus: 2\n"
        "services:\n"
        "  web:\n"
        "    <<: *common\n"
        "    image: nginx:1.25\n"
        "    restart: on-failure\n"
        "  worker:\n"
        "    <<: [*common, *extra]\n"
        "    image: worker:v1\n";

    ASSERT_TRUE(cyq_parse_yaml(&a, compose, strlen(compose), &docs, &err));
    cyq_val_t *root = docs.items[0];

    cyq_val_t *v = eval_one(&a, root, ".services.web.logging.driver");
    ASSERT_TRUE(v != nullptr);
    ASSERT_VAL_STREQ(v, "json-file");

    // Explicit key overrides merged key
    v = eval_one(&a, root, ".services.web.restart");
    ASSERT_VAL_STREQ(v, "on-failure");

    // Multi-merge priority: *common comes before *extra
    v = eval_one(&a, root, ".services.worker.restart");
    ASSERT_VAL_STREQ(v, "unless-stopped");
    v = eval_one(&a, root, ".services.worker.cpus");
    ASSERT_EQ_I64(v->u.i, 2);

    cyq_list_destroy(&docs);
    ag_arena_destroy(&a);
}

static void test_yaml_multidoc_k8s(void) {
    ag_arena_t a;
    ag_arena_init(&a, 32768);
    cyq_err_t err = {};
    cyq_val_list_t docs;
    cyq_list_init(&docs);

    const char *k8s =
        "%YAML 1.2\n"
        "---\n"
        "apiVersion: v1\n"
        "kind: Namespace\n"
        "metadata:\n"
        "  name: prod\n"
        "---\n"
        "apiVersion: apps/v1\n"
        "kind: Deployment\n"
        "metadata:\n"
        "  name: api\n"
        "  namespace: prod\n"
        "spec:\n"
        "  replicas: 3\n"
        "  template:\n"
        "    spec:\n"
        "      containers:\n"
        "        - name: app\n"
        "          image: myorg/api:1.0.0\n"
        "          ports:\n"
        "            - containerPort: 8080\n"
        "        - name: sidecar\n"
        "          image: envoy:1.29\n"
        "...\n"
        "---\n"
        "apiVersion: v1\n"
        "kind: Service\n"
        "metadata:\n"
        "  name: api-svc\n";

    ASSERT_TRUE(cyq_parse_yaml(&a, k8s, strlen(k8s), &docs, &err));
    ASSERT_EQ_I64((int64_t)docs.len, 3);
    ASSERT_VAL_STREQ(eval_one(&a, docs.items[0], ".kind"), "Namespace");
    ASSERT_VAL_STREQ(eval_one(&a, docs.items[1], ".kind"), "Deployment");
    ASSERT_VAL_STREQ(eval_one(&a, docs.items[2], ".kind"), "Service");

    // Complex k8s container image update via select in path!
    cyq_val_t *updated = eval_one(
        &a, docs.items[1],
        "(.spec.template.spec.containers[] | select(.name == \"app\") | .image) = \"myorg/api:2.0.0\" | .spec.replicas += 2");
    ASSERT_TRUE(updated != nullptr);
    ASSERT_EQ_I64(eval_one(&a, updated, ".spec.replicas")->u.i, 5);
    ASSERT_VAL_STREQ(eval_one(&a, updated, ".spec.template.spec.containers[0].image"),
                     "myorg/api:2.0.0");
    ASSERT_VAL_STREQ(eval_one(&a, updated, ".spec.template.spec.containers[1].image"),
                     "envoy:1.29");

    cyq_list_destroy(&docs);
    ag_arena_destroy(&a);
}

static void test_toml_full_spec_and_cargo(void) {
    ag_arena_t a;
    ag_arena_init(&a, 32768);
    cyq_err_t err = {};

    const char *toml_valid =
        "# Complete TOML 1.0 test\n"
        "title = \"TOML Example\"\n"
        "hex = 0xdead_beef\n"
        "oct = 0o755\n"
        "bin_val = 0b1101_0110\n"
        "big = 1_000_000\n"
        "neg = -42\n"
        "flt = 3.141_59\n"
        "exp = 5e+22\n"
        "inf_v = inf\n"
        "ninf_v = -inf\n"
        "nan_v = nan\n"
        "flag = true\n"
        "odt = 1979-05-27T07:32:00Z\n"
        "ldt = 1979-05-27 07:32:00.999\n"
        "ldate = 1979-05-27\n"
        "ltime = 07:32:00\n"
        "a.b.c = 99\n"
        "ml_basic = \"\"\"\n"
        "hello \\\n"
        "    world \"\"\"\"\"\n"
        "ml_lit = '''\n"
        "C:\\Users\\test\\n'''\n"
        "\n"
        "[package]\n"
        "name = \"my-crate\"\n"
        "version = \"0.2.0\"\n"
        "\n"
        "[dependencies]\n"
        "serde = { version = \"1.0\", features = [\"derive\", \"std\"] }\n"
        "\n"
        "[target.'cfg(unix)'.dependencies]\n"
        "libc = \"0.2\"\n"
        "\n"
        "[[bin]]\n"
        "name = \"cyq\"\n"
        "path = \"src/main.rs\"\n"
        "\n"
        "[[bin]]\n"
        "name = \"helper\"\n"
        "path = \"src/helper.rs\"\n"
        "\n"
        "[default.extend-words]\n"
        "ba = \"ba\"\n";

    cyq_val_t *root = cyq_parse_toml(&a, toml_valid, strlen(toml_valid), &err);
    if (root == nullptr) {
        fprintf(stderr, "toml err %zu:%zu: %s\n", err.line, err.col, err.msg);
    }
    ASSERT_TRUE(root != nullptr);

    ASSERT_VAL_STREQ(cyq_map_get(root, "title", 5), "TOML Example");
    ASSERT_EQ_I64(cyq_map_get(root, "hex", 3)->u.i, 0xdeadbeefLL);
    ASSERT_EQ_I64(cyq_map_get(root, "oct", 3)->u.i, 0755);
    ASSERT_EQ_I64(cyq_map_get(root, "bin_val", 7)->u.i, 0xd6);
    ASSERT_EQ_I64(cyq_map_get(root, "big", 3)->u.i, 1000000);
    ASSERT_EQ_I64(cyq_map_get(root, "neg", 3)->u.i, -42);
    ASSERT_TRUE(fabs(cyq_map_get(root, "flt", 3)->u.f - 3.14159) < 1e-9);
    ASSERT_TRUE(isinf(cyq_map_get(root, "inf_v", 5)->u.f) &&
                cyq_map_get(root, "inf_v", 5)->u.f > 0);
    ASSERT_TRUE(isinf(cyq_map_get(root, "ninf_v", 6)->u.f) &&
                cyq_map_get(root, "ninf_v", 6)->u.f < 0);
    ASSERT_TRUE(isnan(cyq_map_get(root, "nan_v", 5)->u.f));
    ASSERT_TRUE(cyq_map_get(root, "odt", 3)->type == CYQ_DATETIME);
    ASSERT_VAL_STREQ(cyq_map_get(root, "odt", 3), "1979-05-27T07:32:00Z");
    ASSERT_VAL_STREQ(cyq_map_get(root, "ldt", 3), "1979-05-27 07:32:00.999");
    ASSERT_VAL_STREQ(cyq_map_get(root, "ldate", 5), "1979-05-27");
    ASSERT_VAL_STREQ(cyq_map_get(root, "ltime", 5), "07:32:00");
    ASSERT_EQ_I64(eval_one(&a, root, ".a.b.c")->u.i, 99);
    ASSERT_VAL_STREQ(cyq_map_get(root, "ml_basic", 8), "hello world \"\"");
    ASSERT_VAL_STREQ(cyq_map_get(root, "ml_lit", 6), "C:\\Users\\test\\n");
    ASSERT_VAL_STREQ(eval_one(&a, root, ".dependencies.serde.features[0]"), "derive");
    ASSERT_VAL_STREQ(eval_one(&a, root, ".target.\"cfg(unix)\".dependencies.libc"), "0.2");
    ASSERT_EQ_I64(eval_one(&a, root, ".bin | length")->u.i, 2);
    ASSERT_VAL_STREQ(eval_one(&a, root, ".bin[1].name"), "helper");
    ASSERT_VAL_STREQ(eval_one(&a, root, ".default.\"extend-words\".ba"), "ba");

    // Round-trip TOML emit -> parse
    ag_buf_t emitted;
    ag_buf_init(&emitted);
    cyq_emit_opts_t eo = {.format = CYQ_FMT_TOML};
    ASSERT_TRUE(cyq_emit_val(root, &eo, &emitted, &err));
    cyq_val_t *reparsed = cyq_parse_toml(&a, emitted.data, emitted.len, &err);
    if (reparsed == nullptr) {
        fprintf(stderr, "toml roundtrip err %zu:%zu: %s\n---\n%s\n", err.line, err.col, err.msg,
                emitted.data);
    }
    ASSERT_TRUE(reparsed != nullptr);
    ASSERT_VAL_STREQ(eval_one(&a, reparsed, ".package.name"), "my-crate");
    ASSERT_VAL_STREQ(eval_one(&a, reparsed, ".bin[0].name"), "cyq");
    ASSERT_VAL_STREQ(eval_one(&a, reparsed, ".odt"), "1979-05-27T07:32:00Z");

    ag_buf_destroy(&emitted);
    ag_arena_destroy(&a);
}

static void test_query_builtins_and_ops(void) {
    ag_arena_t a;
    ag_arena_init(&a, 32768);
    cyq_err_t err = {};

    const char *json =
        "{"
        "\"nums\": [3, 1, 2, 1, 5],"
        "\"users\": ["
        "  {\"name\": \"alice\", \"role\": \"admin\", \"score\": 90},"
        "  {\"name\": \"bob\", \"role\": \"user\", \"score\": 70},"
        "  {\"name\": \"carol\", \"role\": \"admin\", \"score\": 85}"
        "],"
        "\"meta\": {\"b\": 2, \"a\": 1},"
        "\"weird.key\": \"found\""
        "}";
    cyq_val_t *doc = cyq_parse_json(&a, json, strlen(json), &err);
    ASSERT_TRUE(doc != nullptr);

    // Paths, negative index, slices, quoted keys, optional
    ASSERT_STREQ(eval_one(&a, doc, ".\"weird.key\"")->u.s.ptr, "found");
    ASSERT_EQ_I64(eval_one(&a, doc, ".nums[-1]")->u.i, 5);
    ASSERT_EQ_I64(eval_one(&a, doc, ".nums[1:3] | length")->u.i, 2);
    ASSERT_EQ_I64(eval_one(&a, doc, ".nums[1:3][0]")->u.i, 1);
    ASSERT_TRUE(eval_one(&a, doc, ".nums.bad?") == nullptr); // optional suppresses error

    // select + comparison + boolean ops + string predicates + test
    cyq_val_t *admins = eval_one(
        &a, doc, "[.users[] | select(.role == \"admin\" and .score >= 85) | .name]");
    ASSERT_EQ_I64((int64_t)admins->u.arr.len, 2);
    ASSERT_STREQ(admins->u.arr.items[0]->u.s.ptr, "alice");
    ASSERT_STREQ(admins->u.arr.items[1]->u.s.ptr, "carol");

    ASSERT_TRUE(eval_one(&a, doc, ".users[0].name | startswith(\"ali\")")->u.b == true);
    ASSERT_TRUE(eval_one(&a, doc, ".users[0].name | endswith(\"ce\")")->u.b == true);
    ASSERT_TRUE(eval_one(&a, doc, ".users[0].name | contains(\"lic\")")->u.b == true);
    ASSERT_TRUE(eval_one(&a, doc, ".users[0].name | test(\"^a.*e$\")")->u.b == true);
    ASSERT_TRUE(eval_one(&a, doc, ".users[0].name | test(\"ALICE\"; \"i\")")->u.b == true);
    ASSERT_TRUE(eval_one(&a, doc, "not false")->u.b == true);
    ASSERT_TRUE(eval_one(&a, doc, "true | not")->u.b == false);

    // Constructors (array + object with shorthand)
    cyq_val_t *obj = eval_one(&a, doc, ".users[0] | {name, doubled: (.score * 2)}");
    ASSERT_STREQ(cyq_map_get(obj, "name", 4)->u.s.ptr, "alice");
    ASSERT_EQ_I64(cyq_map_get(obj, "doubled", 7)->u.i, 180);

    // Builtins: keys, values, length, type, has, map, add, sort, unique, reverse, first, last,
    // empty, tostring, tonumber, to_entries, from_entries, env
    cyq_val_t *ks = eval_one(&a, doc, ".meta | keys");
    ASSERT_STREQ(ks->u.arr.items[0]->u.s.ptr, "a");
    ASSERT_STREQ(ks->u.arr.items[1]->u.s.ptr, "b");

    cyq_val_t *vs = eval_one(&a, doc, ".meta | values");
    ASSERT_EQ_I64((int64_t)vs->u.arr.len, 2);

    ASSERT_STREQ(eval_one(&a, doc, ".meta | type")->u.s.ptr, "object");
    ASSERT_TRUE(eval_one(&a, doc, ".meta | has(\"a\")")->u.b == true);
    ASSERT_TRUE(eval_one(&a, doc, ".meta | has(\"z\")")->u.b == false);

    ASSERT_EQ_I64(eval_one(&a, doc, ".nums | add")->u.i, 12);
    ASSERT_EQ_I64(eval_one(&a, doc, ".nums | sort | first")->u.i, 1);
    ASSERT_EQ_I64(eval_one(&a, doc, ".nums | sort | last")->u.i, 5);
    ASSERT_EQ_I64(eval_one(&a, doc, ".nums | unique | length")->u.i, 4);
    ASSERT_EQ_I64(eval_one(&a, doc, ".nums | reverse | first")->u.i, 5);
    ASSERT_EQ_I64(eval_one(&a, doc, ".nums | map(. * 10) | add")->u.i, 120);
    ASSERT_TRUE(eval_one(&a, doc, "empty") == nullptr);
    ASSERT_STREQ(eval_one(&a, doc, "42 | tostring")->u.s.ptr, "42");
    ASSERT_EQ_I64(eval_one(&a, doc, "\"123\" | tonumber")->u.i, 123);

    cyq_val_t *rt = eval_one(&a, doc, ".meta | to_entries | from_entries");
    ASSERT_TRUE(cyq_val_equal(rt, cyq_map_get(doc, "meta", 4)));

    setenv("CYQ_TEST_VAR", "hello_env", 1);
    ASSERT_STREQ(eval_one(&a, doc, "env(\"CYQ_TEST_VAR\")")->u.s.ptr, "hello_env");
    ASSERT_TRUE(eval_one(&a, doc, "env(\"CYQ_NONEXISTENT_XYZ_999\")")->type == CYQ_NULL);

    ag_arena_destroy(&a);
}

static void test_mutations_and_autovivify(void) {
    ag_arena_t a;
    ag_arena_init(&a, 32768);
    cyq_err_t err = {};

    const char *src = "{\"a\": 1, \"s\": \"hi\", \"arr\": [10, 20], \"m\": {\"x\": 1}}";
    cyq_val_t *doc = cyq_parse_json(&a, src, strlen(src), &err);
    ASSERT_TRUE(doc != nullptr);

    // Auto-vivify missing intermediate maps
    cyq_val_t *m1 = eval_one(&a, doc, ".deep.nested.key = 42");
    ASSERT_EQ_I64(eval_one(&a, m1, ".deep.nested.key")->u.i, 42);

    // += for number, string, array (both scalar append & array concat), map merge
    cyq_val_t *m2 = eval_one(
        &a, doc, ".a += 5 | .s += \"!\" | .arr += 30 | .arr += [40] | .m += {\"y\": 2}");
    ASSERT_EQ_I64(eval_one(&a, m2, ".a")->u.i, 6);
    ASSERT_STREQ(eval_one(&a, m2, ".s")->u.s.ptr, "hi!");
    ASSERT_EQ_I64(eval_one(&a, m2, ".arr | length")->u.i, 4);
    ASSERT_EQ_I64(eval_one(&a, m2, ".arr[2]")->u.i, 30);
    ASSERT_EQ_I64(eval_one(&a, m2, ".arr[3]")->u.i, 40);
    ASSERT_EQ_I64(eval_one(&a, m2, ".m.y")->u.i, 2);

    // |= update filter & del(...)
    cyq_val_t *m3 = eval_one(&a, doc, ".arr |= map(. + 1) | del(.m.x) | del(.arr[0])");
    ASSERT_EQ_I64(eval_one(&a, m3, ".arr | length")->u.i, 1);
    ASSERT_EQ_I64(eval_one(&a, m3, ".arr[0]")->u.i, 21);
    ASSERT_TRUE(eval_one(&a, m3, ".m | has(\"x\")")->u.b == false);

    ag_arena_destroy(&a);
}

static void test_format_detect_and_emit(void) {
    ASSERT_TRUE(cyq_detect_fmt_path("Chart.yaml") == CYQ_FMT_YAML);
    ASSERT_TRUE(cyq_detect_fmt_path("deploy.YML") == CYQ_FMT_YAML);
    ASSERT_TRUE(cyq_detect_fmt_path("Cargo.toml") == CYQ_FMT_TOML);
    ASSERT_TRUE(cyq_detect_fmt_path("package.json") == CYQ_FMT_JSON);
    ASSERT_TRUE(cyq_detect_fmt_path("events.jsonl") == CYQ_FMT_JSON);
    ASSERT_TRUE(cyq_detect_fmt_path("stream.ndjson") == CYQ_FMT_JSON);
    ASSERT_TRUE(cyq_detect_fmt_path("LOGS.JSONL") == CYQ_FMT_JSON);

    ASSERT_TRUE(cyq_detect_fmt_content("{\"a\": 1}", 8) == CYQ_FMT_JSON);
    ASSERT_TRUE(cyq_detect_fmt_content("[1, 2, 3]", 9) == CYQ_FMT_JSON);
    ASSERT_TRUE(cyq_detect_fmt_content("[package]\nname = \"x\"\n", 21) == CYQ_FMT_TOML);
    ASSERT_TRUE(cyq_detect_fmt_content("# c\nkey = \"val\"\n", 16) == CYQ_FMT_TOML);
    ASSERT_TRUE(cyq_detect_fmt_content("---\na: 1\n", 9) == CYQ_FMT_YAML);
    ASSERT_TRUE(cyq_detect_fmt_content("a: 1\nb: 2\n", 10) == CYQ_FMT_YAML);

    // Emit JSON, YAML, props, raw, sort-keys
    ag_arena_t a;
    ag_arena_init(&a, 16384);
    cyq_err_t err = {};
    cyq_val_t *doc = cyq_parse_json(&a, "{\"z\": 1, \"a\": [\"hi\", true]}", 27, &err);
    ASSERT_TRUE(doc != nullptr);

    ag_buf_t out;
    ag_buf_init(&out);
    cyq_emit_opts_t eo = {.format = CYQ_FMT_JSON, .compact = true, .sort_keys = true};
    ASSERT_TRUE(cyq_emit_val(doc, &eo, &out, &err));
    ASSERT_STREQ(out.data, "{\"a\":[\"hi\",true],\"z\":1}\n");

    out.len = 0;
    eo = (cyq_emit_opts_t){.format = CYQ_FMT_PROPS, .sort_keys = true};
    ASSERT_TRUE(cyq_emit_val(doc, &eo, &out, &err));
    ASSERT_STREQ(out.data, "a.0 = hi\na.1 = true\nz = 1\n");

    out.len = 0;
    eo = (cyq_emit_opts_t){.format = CYQ_FMT_YAML, .raw_output = true};
    ASSERT_TRUE(cyq_emit_val(eval_one(&a, doc, ".a[0]"), &eo, &out, &err));
    ASSERT_STREQ(out.data, "hi\n");

    ag_buf_destroy(&out);
    ag_arena_destroy(&a);
}

static void test_large_map_hash_buckets(void) {
    ag_arena_t a;
    ag_arena_init(&a, 16384);
    cyq_val_t *m = cyq_val_map(&a);
    ASSERT_TRUE(m != nullptr);

    char kbuf[32];
    for (int i = 0; i < 200; ++i) {
        int n = snprintf(kbuf, sizeof(kbuf), "key_%03d", i);
        ASSERT_TRUE(cyq_map_set(&a, m, kbuf, (size_t)n, cyq_val_int(&a, i)));
    }
    ASSERT_EQ_I64((int64_t)m->map_len, 200);
    for (int i = 0; i < 200; ++i) {
        int n = snprintf(kbuf, sizeof(kbuf), "key_%03d", i);
        cyq_val_t *v = cyq_map_get(m, kbuf, (size_t)n);
        ASSERT_TRUE(v != nullptr && v->type == CYQ_INT && v->u.i == i);
    }
    // Delete half and verify remaining
    for (int i = 0; i < 200; i += 2) {
        int n = snprintf(kbuf, sizeof(kbuf), "key_%03d", i);
        ASSERT_TRUE(cyq_map_del(&a, m, kbuf, (size_t)n));
    }
    ASSERT_EQ_I64((int64_t)m->map_len, 100);
    for (int i = 0; i < 200; ++i) {
        int n = snprintf(kbuf, sizeof(kbuf), "key_%03d", i);
        cyq_val_t *v = cyq_map_get(m, kbuf, (size_t)n);
        if (i % 2 == 0) {
            ASSERT_TRUE(v == nullptr);
        } else {
            ASSERT_TRUE(v != nullptr && v->u.i == i);
        }
    }

    ag_arena_destroy(&a);
}

static void test_fuzz_regressions(void) {
    // 1. CYQ-1: YAML billion-laughs alias bomb must fail cleanly within alias expansion budget
    {
        ag_arena_t a;
        ag_arena_init(&a, 16384);
        ag_buf_t bomb;
        ag_buf_init(&bomb);
        ASSERT_TRUE(ag_buf_append_str(&bomb, "a0: &a0 [1, 2, 3, 4]\n"));
        for (int i = 1; i < 25; ++i) {
            char line[128];
            int n = snprintf(line, sizeof(line), "a%d: &a%d [*a%d, *a%d, *a%d, *a%d]\n", i, i,
                             i - 1, i - 1, i - 1, i - 1);
            ASSERT_TRUE(n > 0 && ag_buf_append(&bomb, line, (size_t)n));
        }
        cyq_val_list_t docs;
        cyq_list_init(&docs);
        cyq_err_t err = {};
        ASSERT_TRUE(!cyq_parse_yaml(&a, bomb.data, bomb.len, &docs, &err));
        ASSERT_TRUE(strstr(err.msg, "alias expansion limit") != nullptr);
        cyq_list_destroy(&docs);
        ag_buf_destroy(&bomb);
        ag_arena_destroy(&a);
    }

    // 2. CYQ-2: INT64_MIN % -1 and INT64_MIN | length must not trigger signed overflow UB
    {
        ag_arena_t a;
        ag_arena_init(&a, 16384);
        cyq_val_t *root = cyq_val_null(&a);
        cyq_val_t *r1 = eval_one(&a, root, "(-9223372036854775807 - 1) % -1");
        ASSERT_TRUE(r1 != nullptr && r1->type == CYQ_INT && r1->u.i == 0);

        cyq_val_t *r2 = eval_one(&a, root, "(-9223372036854775807 - 1) | length");
        ASSERT_TRUE(r2 != nullptr && r2->type == CYQ_FLOAT && r2->u.f > 9e18);
        ag_arena_destroy(&a);
    }

    // 3. CYQ-3: Huge array index assignment fails cleanly without OOM
    {
        ag_arena_t a;
        ag_arena_init(&a, 16384);
        cyq_err_t err = {};
        cyq_val_t *doc = cyq_parse_json(&a, "{\"a\":[]}", 8, &err);
        ASSERT_TRUE(doc != nullptr);
        cyq_expr_t *ex = cyq_query_compile(&a, ".a[100000000] = 1", 17, &err);
        ASSERT_TRUE(ex != nullptr);
        cyq_val_list_t out;
        cyq_list_init(&out);
        ASSERT_TRUE(!cyq_query_eval(&a, ex, doc, &out, &err));
        cyq_list_destroy(&out);
        ag_arena_destroy(&a);
    }

    // 4. CYQ-4: Empty string * INT64_MAX terminates in O(1) instead of infinite loop
    {
        ag_arena_t a;
        ag_arena_init(&a, 16384);
        cyq_val_t *r = eval_one(&a, cyq_val_null(&a), "\"\" * 9223372036854775807");
        ASSERT_TRUE(r != nullptr && r->type == CYQ_STR && r->u.s.len == 0);
        ag_arena_destroy(&a);
    }
}

static void test_yaml_parallel_fast_path(void) {
    // Build a >2.2 MiB multi-doc YAML stream with mixed scalar types, comments, and explicit empty docs
    ag_buf_t src;
    ag_buf_init(&src);
    const int ndocs = 5600;
    for (int i = 0; i < ndocs; ++i) {
        char doc[640];
        int n = 0;
        if (i % 500 == 499) {
            n = snprintf(doc, sizeof(doc), "---\n# explicit empty doc\n");
        } else if (i % 7 == 0) {
            n = snprintf(doc, sizeof(doc),
                         "---\napiVersion: v1\nkind: ConfigMap\nmetadata:\n  name: %d\n"
                         "  namespace: ns-%d\nspec:\n  padding: "
                         "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
                         "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
                         "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
                         "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n",
                         i, i % 16);
        } else {
            n = snprintf(doc, sizeof(doc),
                         "---\napiVersion: apps/v1\nkind: Deployment\nmetadata:\n"
                         "  name: deploy-%05d\n  namespace: prod-%d\nspec:\n  replicas: %d\n"
                         "  padding: "
                         "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
                         "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
                         "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
                         "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\n"
                         "...\n",
                         i, i % 16, (i % 4) + 1);
        }
        ASSERT_TRUE(n > 0 && ag_buf_append(&src, doc, (size_t)n));
    }
    ASSERT_TRUE(src.len >= 2ULL * 1024ULL * 1024ULL);

    ag_arena_t a;
    ag_arena_init(&a, 16384);
    cyq_err_t err = {};
    cyq_expr_t *ex = cyq_query_compile(&a, ".metadata.name", 14, &err);
    ASSERT_TRUE(ex != nullptr);
    cyq_path_seg_t segs[16];
    size_t nsegs = 0;
    ASSERT_TRUE(cyq_query_extract_dotted_path(ex, segs, 16, &nsegs) && nsegs == 2);

    // 1. Compare parallel fast path vs streaming DOM on YAML and raw-output modes
    cyq_emit_opts_t modes[2] = {
        {.format = CYQ_FMT_YAML, .raw_output = false, .indent = 2},
        {.format = CYQ_FMT_YAML, .raw_output = true, .indent = 2},
    };
    for (int m = 0; m < 2; ++m) {
        ag_buf_t out_par, out_dom;
        ag_buf_init(&out_par);
        ag_buf_init(&out_dom);
        bool par_any = false, par_truthy = false;
        bool dom_any = false, dom_truthy = false;

        cyq_fp_status_t st = cyq_fast_path_yaml(src.data, src.len, ex, segs, nsegs, -1, &modes[m],
                                                &out_par, &par_any, &par_truthy, &err);
        ASSERT_TRUE(st == CYQ_FP_HANDLED);
        ASSERT_TRUE(cyq_stream_yaml_eval(src.data, src.len, ex, -1, &modes[m], &out_dom, &dom_any,
                                         &dom_truthy, &err));
        ASSERT_TRUE(par_any == dom_any && par_truthy == dom_truthy);
        ASSERT_EQ_I64((int64_t)out_par.len, (int64_t)out_dom.len);
        ASSERT_TRUE(memcmp(out_par.data, out_dom.data, out_par.len) == 0);
        ag_buf_destroy(&out_par);
        ag_buf_destroy(&out_dom);
    }

    // 2. Append an anchored doc at the end -> parallel fast path MUST cleanly return CYQ_FP_FALLBACK
    const char *anchor_doc =
        "---\nmetadata:\n  name: &nm anchored-name\nspec:\n  alias: *nm\n";
    ASSERT_TRUE(ag_buf_append(&src, anchor_doc, strlen(anchor_doc)));
    {
        ag_buf_t out_fb;
        ag_buf_init(&out_fb);
        bool fb_any = false, fb_truthy = false;
        cyq_fp_status_t st = cyq_fast_path_yaml(src.data, src.len, ex, segs, nsegs, -1, &modes[0],
                                                &out_fb, &fb_any, &fb_truthy, &err);
        ASSERT_TRUE(st == CYQ_FP_FALLBACK);
        ag_buf_destroy(&out_fb);
    }

    ag_arena_destroy(&a);
    ag_buf_destroy(&src);
}

static void test_wave2_dom_regressions(void) {
    ag_arena_t a;
    ag_arena_init(&a, 32768);
    cyq_err_t err = {};

    // 1. Exact-fit stack-staged YAML maps (1..8 entries, spill at 9+, hash at 16+) + mutation/del
    {
        const char *yaml =
            "small1:\n  a: 1\n"
            "small8:\n  k1: 1\n  k2: 2\n  k3: 3\n  k4: 4\n  k5: 5\n  k6: 6\n  k7: 7\n  k8: 8\n"
            "spill9:\n  k1: 1\n  k2: 2\n  k3: 3\n  k4: 4\n  k5: 5\n  k6: 6\n  k7: 7\n  k8: 8\n  k9: 9\n"
            "dup_in_stage:\n  a: first\n  b: keep\n  a: second\n"
            "re_test: \"hello_world_123\"\n"
            "num_str: \"42\"\n"
            "flt_str: \"3.25\"\n"
            "env_key: \"CYQ_W2_ENV\"\n"
            "utf8_str: \"caf\xC3\xA9_\xF0\x9F\x9A\x80_0123456789abcdef_end\"\n"
            "url_val: https://example.com:8443/path#anchor\n";
        cyq_val_list_t docs;
        cyq_list_init(&docs);
        ASSERT_TRUE(cyq_parse_yaml(&a, yaml, strlen(yaml), &docs, &err));
        ASSERT_EQ_I64((int64_t)docs.len, 1);
        cyq_val_t *root = docs.items[0];

        // Mutating an exact-fit staged map (cap_log2 == 0) must grow cleanly
        cyq_val_t *m = eval_one(&a, root, ".small8.k9 = 9 | .small1.b = 2 | del(.small8.k1)");
        ASSERT_TRUE(m != nullptr);
        ASSERT_EQ_I64(eval_one(&a, m, ".small8.k9")->u.i, 9);
        ASSERT_EQ_I64(eval_one(&a, m, ".small8 | length")->u.i, 8);
        ASSERT_EQ_I64(eval_one(&a, m, ".small1.b")->u.i, 2);
        ASSERT_EQ_I64(eval_one(&a, root, ".spill9.k9")->u.i, 9);
        ASSERT_VAL_STREQ(eval_one(&a, root, ".dup_in_stage.a"), "second");
        ASSERT_VAL_STREQ(eval_one(&a, root, ".dup_in_stage.b"), "keep");

        // Zero-copy (non-NUL-terminated) slices in test(), tonumber, env()
        ASSERT_TRUE(eval_one(&a, root, ".re_test | test(\"^hello_[a-z]+_[0-9]+$\")")->u.b == true);
        ASSERT_EQ_I64(eval_one(&a, root, ".num_str | tonumber")->u.i, 42);
        ASSERT_TRUE(fabs(eval_one(&a, root, ".flt_str | tonumber")->u.f - 3.25) < 1e-12);
        setenv("CYQ_W2_ENV", "zero_copy_ok", 1);
        ASSERT_VAL_STREQ(eval_one(&a, root, "env(.env_key)"), "zero_copy_ok");
        ASSERT_VAL_STREQ(eval_one(&a, root, ".utf8_str"),
                         "caf\xC3\xA9_\xF0\x9F\x9A\x80_0123456789abcdef_end");
        ASSERT_VAL_STREQ(eval_one(&a, root, ".url_val"), "https://example.com:8443/path#anchor");

        // Round-trip emit JSON & YAML preserves UTF-8 & colon-URL without corruption
        ag_buf_t out_j, out_y;
        ag_buf_init(&out_j);
        ag_buf_init(&out_y);
        cyq_emit_opts_t ej = {.format = CYQ_FMT_JSON, .indent = 2};
        cyq_emit_opts_t ey = {.format = CYQ_FMT_YAML, .indent = 2};
        ASSERT_TRUE(cyq_emit_val(root, &ej, &out_j, &err));
        ASSERT_TRUE(cyq_emit_val(root, &ey, &out_y, &err));
        cyq_val_t *reparsed_j = cyq_parse_json(&a, out_j.data, out_j.len, &err);
        ASSERT_TRUE(reparsed_j != nullptr);
        ASSERT_VAL_STREQ(cyq_map_get(reparsed_j, "utf8_str", 8),
                         "caf\xC3\xA9_\xF0\x9F\x9A\x80_0123456789abcdef_end");
        ASSERT_VAL_STREQ(cyq_map_get(reparsed_j, "url_val", 7),
                         "https://example.com:8443/path#anchor");
        ag_buf_destroy(&out_j);
        ag_buf_destroy(&out_y);
        cyq_list_destroy(&docs);
    }

    // 2. Clinger float parser & dyadic float emitter bit-exact parity vs strtod / snprintf("%.17g")
    {
        const double test_vals[] = {
            0.0,     -0.0,    0.0625,  0.125,  0.1875, 0.25,   0.3125, 0.375,   0.4375,
            0.5,     0.5625,  0.625,   0.6875, 0.75,   0.8125, 0.875,  0.9375,  1.0,
            -1.0,    42.25,   -123.75, 0.1,    0.3,    1e-5,   1e-22,  1e22,    1e23,
            999999999999.0,   1000000000000.0, 3.141592653589793,
        };
        ag_buf_t out;
        ag_buf_init(&out);
        cyq_emit_opts_t ej = {.format = CYQ_FMT_JSON, .compact = true};
        for (size_t i = 0; i < sizeof(test_vals) / sizeof(test_vals[0]); ++i) {
            double f = test_vals[i];
            out.len = 0;
            ASSERT_TRUE(cyq_emit_val(cyq_val_float(&a, f), &ej, &out, &err));
            if (out.len > 0 && out.data[out.len - 1] == '\n') out.data[--out.len] = '\0';

            char expected[64];
            int n = snprintf(expected, sizeof(expected), "%.17g", f);
            ASSERT_TRUE(n > 0);
            bool has_de = false;
            for (int k = 0; k < n; ++k) {
                if (expected[k] == '.' || expected[k] == 'e' || expected[k] == 'E') has_de = true;
            }
            if (!has_de) {
                expected[n++] = '.';
                expected[n++] = '0';
                expected[n] = '\0';
            }
            ASSERT_STREQ(out.data, expected);
        }
        ag_buf_destroy(&out);

        // Parse edge floats & ints in TOML and YAML
        const char *toml_nums =
            "i_min = -9223372036854775808\n"
            "i_max = 9223372036854775807\n"
            "i_zero = 0\n"
            "i_pos = 2021\n"
            "f_negzero = -0.0\n"
            "f_clinger = 12345.625\n"
            "f_big = 1.2345678901234567e+25\n"
            "f_small = 1.5e-25\n"
            "s_long = \"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\"\n"
            "s_tab = \"a\tb\"\n"
            "lit_tab = 'x\ty'\n";
        cyq_val_t *tr = cyq_parse_toml(&a, toml_nums, strlen(toml_nums), &err);
        ASSERT_TRUE(tr != nullptr);
        ASSERT_EQ_I64(cyq_map_get(tr, "i_min", 5)->u.i, INT64_MIN);
        ASSERT_EQ_I64(cyq_map_get(tr, "i_max", 5)->u.i, INT64_MAX);
        ASSERT_EQ_I64(cyq_map_get(tr, "i_zero", 6)->u.i, 0);
        ASSERT_EQ_I64(cyq_map_get(tr, "i_pos", 5)->u.i, 2021);
        ASSERT_TRUE(signbit(cyq_map_get(tr, "f_negzero", 9)->u.f) != 0);
        ASSERT_TRUE(cyq_map_get(tr, "f_clinger", 9)->u.f == 12345.625);
        ASSERT_TRUE(fabs(cyq_map_get(tr, "f_big", 5)->u.f - 1.2345678901234567e+25) / 1e25 < 1e-14);
        ASSERT_TRUE(fabs(cyq_map_get(tr, "f_small", 7)->u.f - 1.5e-25) / 1e-25 < 1e-14);
        ASSERT_VAL_STREQ(cyq_map_get(tr, "s_tab", 5), "a\tb");
        ASSERT_VAL_STREQ(cyq_map_get(tr, "lit_tab", 7), "x\ty");
    }

    ag_arena_destroy(&a);
}

static void test_wave3_security_fuzz_regressions(void) {
    ag_arena_t a;
    ag_arena_init(&a, 65536);
    cyq_err_t err = {};

    // 1. YAML fast path duplicate parent key overwrite parity (a:\n  b: 42\na:\n  c: 99\n -> .a.b == null)
    {
        const char *yaml = "a:\n  b: 42\na:\n  c: 99\n";
        cyq_expr_t *ex = cyq_query_compile(&a, ".a.b", 4, &err);
        ASSERT_TRUE(ex != nullptr);
        cyq_path_seg_t segs[4];
        size_t nsegs = 0;
        ASSERT_TRUE(cyq_query_extract_dotted_path(ex, segs, 4, &nsegs));
        cyq_emit_opts_t eo = {.format = CYQ_FMT_YAML, .indent = 2};
        ag_buf_t out;
        ag_buf_init(&out);
        bool any = false, truthy = false;
        cyq_fp_status_t st =
            cyq_fast_path_yaml(yaml, strlen(yaml), ex, segs, nsegs, -1, &eo, &out, &any, &truthy, &err);
        ASSERT_TRUE(st == CYQ_FP_HANDLED);
        ASSERT_STREQ(out.data, "null\n");
        ASSERT_TRUE(any && !truthy);
        ag_buf_destroy(&out);
    }

    // 2. YAML fast path multiline double-quoted value containing col-0 target key
    {
        const char *yaml = "other: \"line1\ntarget: 999\nend\"\n";
        cyq_expr_t *ex = cyq_query_compile(&a, ".target", 7, &err);
        ASSERT_TRUE(ex != nullptr);
        cyq_path_seg_t segs[4];
        size_t nsegs = 0;
        ASSERT_TRUE(cyq_query_extract_dotted_path(ex, segs, 4, &nsegs));
        cyq_emit_opts_t eo = {.format = CYQ_FMT_YAML, .indent = 2};
        ag_buf_t out;
        ag_buf_init(&out);
        bool any = false, truthy = false;
        cyq_fp_status_t st =
            cyq_fast_path_yaml(yaml, strlen(yaml), ex, segs, nsegs, -1, &eo, &out, &any, &truthy, &err);
        ASSERT_TRUE(st == CYQ_FP_HANDLED);
        ASSERT_STREQ(out.data, "null\n");
        ag_buf_destroy(&out);
    }

    // 3. YAML bare-CR line breaks, comments, and document markers parity (DOM vs fast path)
    {
        const char *yaml = "a: 1\r#comment\r---\ra: 2\r---\ra: 3\r";
        cyq_expr_t *ex = cyq_query_compile(&a, ".a", 2, &err);
        ASSERT_TRUE(ex != nullptr);
        cyq_path_seg_t segs[4];
        size_t nsegs = 0;
        ASSERT_TRUE(cyq_query_extract_dotted_path(ex, segs, 4, &nsegs));
        cyq_emit_opts_t eo = {.format = CYQ_FMT_YAML, .indent = 2};
        ag_buf_t out;
        ag_buf_init(&out);
        bool any = false, truthy = false;
        cyq_fp_status_t st =
            cyq_fast_path_yaml(yaml, strlen(yaml), ex, segs, nsegs, -1, &eo, &out, &any, &truthy, &err);
        ASSERT_TRUE(st == CYQ_FP_HANDLED);
        ASSERT_STREQ(out.data, "1\n---\n2\n---\n3\n");
        ag_buf_destroy(&out);

        cyq_val_list_t docs;
        cyq_list_init(&docs);
        ASSERT_TRUE(cyq_parse_yaml(&a, yaml, strlen(yaml), &docs, &err));
        ASSERT_EQ_I64((int64_t)docs.len, 3);
        ASSERT_EQ_I64(cyq_map_get(docs.items[0], "a", 1)->u.i, 1);
        ASSERT_EQ_I64(cyq_map_get(docs.items[1], "a", 1)->u.i, 2);
        ASSERT_EQ_I64(cyq_map_get(docs.items[2], "a", 1)->u.i, 3);
        cyq_list_destroy(&docs);

        // Bare-CR after "..." doc-end marker with doc_idx=1 skip parity
        const char *yaml_dots = "x: 1\r...\ra: 42\r";
        ag_buf_init(&out);
        any = false;
        truthy = false;
        st = cyq_fast_path_yaml(yaml_dots, strlen(yaml_dots), ex, segs, nsegs, 1, &eo, &out, &any,
                                &truthy, &err);
        ASSERT_TRUE(st == CYQ_FP_HANDLED);
        ASSERT_STREQ(out.data, "42\n");
        ag_buf_destroy(&out);

        // Indented multiline double-quoted string wrapping to col 0 inside non-matching key
        const char *yaml_wrap = "other:\n  nested: \"line1\na: 999\"\n";
        ag_buf_init(&out);
        any = false;
        truthy = false;
        st = cyq_fast_path_yaml(yaml_wrap, strlen(yaml_wrap), ex, segs, nsegs, -1, &eo, &out, &any,
                                &truthy, &err);
        ASSERT_TRUE(st == CYQ_FP_HANDLED);
        ASSERT_STREQ(out.data, "null\n");
        ag_buf_destroy(&out);
    }

    // 4. YAML unterminated verbatim tag, trailing content without ---, & c-forbidden markers in quotes
    {
        const char *bad_tag = "!<tag:example\n---\na: 1\n";
        cyq_val_list_t docs;
        cyq_list_init(&docs);
        ASSERT_TRUE(!cyq_parse_yaml(&a, bad_tag, strlen(bad_tag), &docs, &err));
        cyq_list_destroy(&docs);

        const char *trailing = "--\na: 1\n";
        cyq_list_init(&docs);
        ASSERT_TRUE(!cyq_parse_yaml(&a, trailing, strlen(trailing), &docs, &err));
        cyq_list_destroy(&docs);

        const char *dq_marker = "\"hello\n---\nworld\"\n";
        cyq_list_init(&docs);
        ASSERT_TRUE(!cyq_parse_yaml(&a, dq_marker, strlen(dq_marker), &docs, &err));
        cyq_list_destroy(&docs);

        const char *sq_marker = "'hello\n...\nworld'\n";
        cyq_list_init(&docs);
        ASSERT_TRUE(!cyq_parse_yaml(&a, sq_marker, strlen(sq_marker), &docs, &err));
        cyq_list_destroy(&docs);
    }

    // 5. Clinger float parser saturation guard (0.000...1e100010 must be +Inf, NOT 1.0!)
    {
        size_t nzeros = 10000;
        size_t len = 2 + nzeros + 8;
        char *num = (char *)malloc(len + 1);
        ASSERT_TRUE(num != nullptr);
        num[0] = '0';
        num[1] = '.';
        memset(num + 2, '0', nzeros);
        memcpy(num + 2 + nzeros, "1e100010", 8);
        num[len] = '\0';
        cyq_val_t v = {};
        cyq_yaml_resolve_plain_into(num, len, &v);
        ASSERT_TRUE(v.type == CYQ_FLOAT && isinf(v.u.f) && v.u.f > 0);
        free(num);
    }

    // 6. TOML fast path must reject invalid TOML (fallback to DOM error)
    {
        const char *bad_toml1 = "[a]\nb = \"ok\"\n[a]\nc = \"dup\"\n";
        const char *bad_toml2 = "[a]\nb = \"ok\"\n[a.b.c]\nd = 1\n";
        const char *bad_toml3 = "[other]\nbad = @@@\n[a]\nb = \"ok\"\n";
        const char *bad_toml4 = "[a]\nb.= 1\n";
        cyq_expr_t *ex = cyq_query_compile(&a, ".a.b", 4, &err);
        cyq_path_seg_t segs[4];
        size_t nsegs = 0;
        ASSERT_TRUE(cyq_query_extract_dotted_path(ex, segs, 4, &nsegs));
        cyq_emit_opts_t eo = {.format = CYQ_FMT_YAML, .indent = 2};
        const char *bads[4] = {bad_toml1, bad_toml2, bad_toml3, bad_toml4};
        for (size_t i = 0; i < 4; ++i) {
            ag_buf_t out;
            ag_buf_init(&out);
            bool any = false, truthy = false;
            cyq_fp_status_t st = cyq_fast_path_toml(bads[i], strlen(bads[i]), segs, nsegs, &eo,
                                                    &out, &any, &truthy, &err);
            ASSERT_TRUE(st == CYQ_FP_FALLBACK);
            ASSERT_TRUE(cyq_parse_toml(&a, bads[i], strlen(bads[i]), &err) == nullptr);
            ag_buf_destroy(&out);
        }
    }

    // 7. cyq_val_map_cap rejects out-of-range initial_cap
    ASSERT_TRUE(cyq_val_map_cap(&a, ((uint32_t)1u << 30) + 1u) == nullptr);

    // 8. Deep nesting (12,000 levels) rejected cleanly without stack overflow
    {
        const size_t N = 12000;
        char *deep = (char *)malloc(2 * N);
        ASSERT_TRUE(deep != nullptr);
        memset(deep, '[', N);
        memset(deep + N, ']', N);
        cyq_val_list_t docs;
        cyq_list_init(&docs);
        ASSERT_TRUE(!cyq_parse_yaml(&a, deep, 2 * N, &docs, &err));
        cyq_list_destroy(&docs);
        ASSERT_TRUE(cyq_parse_json(&a, deep, 2 * N, &err) == nullptr);
        free(deep);
    }

    ag_arena_destroy(&a);
}

static void test_round3_security_dos_and_guard_pages(void) {
    ag_arena_t a;
    ag_arena_init(&a, 8192);
    cyq_err_t err = {};

    // 1. YAML Billion Laughs (flow & block), cyclic anchors, merge bombs, & multi-doc budget bypass
    {
        const char *bl_flow =
            "a: &a [\"lol\",\"lol\",\"lol\",\"lol\",\"lol\",\"lol\",\"lol\",\"lol\",\"lol\"]\n"
            "b: &b [*a,*a,*a,*a,*a,*a,*a,*a,*a]\n"
            "c: &c [*b,*b,*b,*b,*b,*b,*b,*b,*b]\n"
            "d: &d [*c,*c,*c,*c,*c,*c,*c,*c,*c]\n"
            "e: &e [*d,*d,*d,*d,*d,*d,*d,*d,*d]\n"
            "f: &f [*e,*e,*e,*e,*e,*e,*e,*e,*e]\n"
            "g: &g [*f,*f,*f,*f,*f,*f,*f,*f,*f]\n";
        cyq_val_list_t docs;
        cyq_list_init(&docs);
        ASSERT_TRUE(!cyq_parse_yaml(&a, bl_flow, strlen(bl_flow), &docs, &err));
        cyq_list_destroy(&docs);

        const char *cyclic1 = "&a [*a]\n";
        cyq_list_init(&docs);
        ASSERT_TRUE(!cyq_parse_yaml(&a, cyclic1, strlen(cyclic1), &docs, &err));
        cyq_list_destroy(&docs);

        const char *cyclic2 = "&a {<<: *a}\n";
        cyq_list_init(&docs);
        ASSERT_TRUE(!cyq_parse_yaml(&a, cyclic2, strlen(cyclic2), &docs, &err));
        cyq_list_destroy(&docs);

        const char *empty_anchor = "a: \n---\nb: *\n";
        cyq_list_init(&docs);
        ASSERT_TRUE(!cyq_parse_yaml(&a, empty_anchor, strlen(empty_anchor), &docs, &err));
        cyq_list_destroy(&docs);

        // Chained multi-doc alias bomb must respect cumulative alias budget in cyq_parse_yaml
        ag_buf_t md;
        ag_buf_init(&md);
        for (int i = 0; i < 10; ++i) {
            ASSERT_TRUE(ag_buf_append_str(
                &md,
                "---\n"
                "a: &a [1,1,1,1,1,1,1,1,1,1]\n"
                "b: &b [*a,*a,*a,*a,*a,*a,*a,*a,*a,*a]\n"
                "c: &c [*b,*b,*b,*b,*b,*b,*b,*b,*b,*b]\n"
                "d: &d [*c,*c,*c,*c,*c,*c,*c,*c,*c,*c]\n"
                "e: [*d,*d,*d,*d,*d,*d,*d,*d,*d,*d]\n"));
        }
        cyq_list_init(&docs);
        ASSERT_TRUE(!cyq_parse_yaml(&a, md.data, md.len, &docs, &err));
        cyq_list_destroy(&docs);
        ag_buf_destroy(&md);
    }

    // 2. Map comparator strict weak ordering (antisymmetry & irreflexivity) + slice/concat bounds
    {
        cyq_val_t *m1 = cyq_parse_json(&a, "{\"b\":1,\"a\":2}", 13, &err);
        cyq_val_t *m2 = cyq_parse_json(&a, "{\"a\":2,\"c\":3}", 13, &err);
        cyq_val_t *m3 = cyq_parse_json(&a, "{\"c\":3,\"b\":1}", 13, &err);
        ASSERT_TRUE(m1 != nullptr && m2 != nullptr && m3 != nullptr);
        ASSERT_TRUE(cyq_val_compare(m1, m1) == 0);
        ASSERT_TRUE(cyq_val_compare(m1, m2) == -cyq_val_compare(m2, m1));
        ASSERT_TRUE(cyq_val_compare(m2, m3) == -cyq_val_compare(m3, m2));
        ASSERT_TRUE(cyq_val_compare(m1, m3) == -cyq_val_compare(m3, m1));

        // EX_SLICE with start > len must not do OOB pointer arithmetic
        cyq_val_t *sdoc = cyq_parse_json(&a, "\"abc\"", 5, &err);
        ASSERT_VAL_STREQ(eval_one(&a, sdoc, ".[10:3]"), "");

        // String concatenation cap prevents exponential OOM bombs
        cyq_val_t *bdoc = cyq_parse_json(&a, "\"aaaaaaaaaaaaaaaa\"", 18, &err);
        cyq_expr_t *bex = cyq_query_compile(
            &a,
            ".+.|.+.|.+.|.+.|.+.|.+.|.+.|.+.|.+.|.+.|.+.|.+.|.+.|.+.|.+.|.+.|.+.|.+.|.+.|.+.|.+.",
            83, &err);
        ASSERT_TRUE(bex != nullptr);
        cyq_val_list_t bout;
        cyq_list_init(&bout);
        ASSERT_TRUE(!cyq_query_eval(&a, bex, bdoc, &bout, &err));
        cyq_list_destroy(&bout);
    }

    // 3. PROT_NONE hardware guard-page SIMD zero-over-read test on cyq_simd.h
    {
        long ps = sysconf(_SC_PAGESIZE);
        ASSERT_TRUE(ps > 0);
        size_t page_size = (size_t)ps;
        char *mem = (char *)mmap(nullptr, page_size * 2, PROT_READ | PROT_WRITE,
                                 MAP_PRIVATE | MAP_ANON, -1, 0);
        ASSERT_TRUE(mem != MAP_FAILED);
        ASSERT_TRUE(mprotect(mem + page_size, page_size, PROT_NONE) == 0);
        char *page2 = mem + page_size;

        for (size_t len = 0; len <= 130; ++len) {
            char *buf = page2 - len;
            if (len > 0) memset(buf, 'a', len);
            ASSERT_TRUE(cyq_simd_skip_spaces(buf, len) == 0);
            ASSERT_TRUE(cyq_simd_find_json_escape(buf, len) == len);
            ASSERT_TRUE(cyq_simd_find_yaml_dq_stop(buf, len) == len);
            ASSERT_TRUE(cyq_simd_find_yaml_sq_stop(buf, len) == len);
            ASSERT_TRUE(cyq_simd_find_yaml_plain_stop(buf, len) == len);
            ASSERT_TRUE(cyq_simd_find_yaml_key_stop(buf, len) == len);
            ASSERT_TRUE(cyq_simd_find_yaml_emit_special(buf, len, false) == len);
            ASSERT_TRUE(cyq_simd_find_yaml_emit_special(buf, len, true) == len);
            ASSERT_TRUE(cyq_simd_find_toml_lit_stop(buf, len) == len);
            ASSERT_TRUE(cyq_simd_scan_toml_bare_key(buf, len) == len);
            ASSERT_TRUE(cyq_simd_find_toml_val_delim(buf, len) == len);
            if (len > 0) {
                memset(buf, ' ', len);
                ASSERT_TRUE(cyq_simd_skip_spaces(buf, len) == len);
                (void)cyq_hash32(buf, len);
            }
        }
        (void)munmap(mem, page_size * 2);
    }

    ag_arena_destroy(&a);
}

static void test_round4_query_uninit_and_edge_regressions(void) {
    ag_arena_t a;
    ag_arena_init(&a, 16384);

    // 1. Lexer error inside qp_consume must NOT read uninitialized tok_t.pos or overwrite p->err
    static const char *const bad_lex_queries[] = {
        "if .a \"unterminated",
        "if .a then 1 else 2 \"unterminated",
        ".a.\"unterminated",
        "(1 \"unterminated",
        "[1 \"unterminated",
        "select(1 \"unterminated",
        ".[:\"unterminated",
        ".[0:\"unterminated",
        ".[0 \"unterminated",
        "{(.a \"unterminated",
        "{(1) \"unterminated",
    };
    for (size_t i = 0; i < sizeof(bad_lex_queries) / sizeof(bad_lex_queries[0]); ++i) {
        cyq_err_t err = {};
        cyq_expr_t *ex = cyq_query_compile(&a, bad_lex_queries[i], strlen(bad_lex_queries[i]), &err);
        ASSERT_TRUE(ex == nullptr);
        ASSERT_TRUE(strstr(err.msg, "unterminated") != nullptr);
    }

    // 2. YAML edge features: extreme block scalar chomping, complex keys, non-map merge keys
    {
        const char *yml =
            "base: &b\n"
            "  x: 1\n"
            "m1:\n"
            "  <<: *b\n"
            "  y: 2\n"
            "m2:\n"
            "  <<: \"not_a_map\"\n"
            "  z: 3\n"
            "? [k1, k2]\n"
            ": v1\n"
            "blk: |-2\n"
            "  hello\n"
            "  world\n\n";
        cyq_val_list_t docs;
        cyq_list_init(&docs);
        cyq_err_t err = {};
        ASSERT_TRUE(cyq_parse_yaml(&a, yml, strlen(yml), &docs, &err));
        ASSERT_TRUE(docs.len == 1);
        cyq_val_t *m1x = eval_one(&a, docs.items[0], ".m1.x");
        ASSERT_TRUE(m1x != nullptr && m1x->type == CYQ_INT && m1x->u.i == 1);
        cyq_val_t *blk = eval_one(&a, docs.items[0], ".blk");
        ASSERT_VAL_STREQ(blk, "hello\nworld");
        cyq_list_destroy(&docs);
    }

    ag_arena_destroy(&a);
}

static void test_round5_upstream_cve_regressions(void) {
    ag_arena_t a;
    ag_arena_init(&a, 16384);

    // 1. CVE-2026-40164: per-process CSPRNG hash seed initialized & deterministic within process
    {
        uint64_t seed = atomic_load_explicit(&g_cyq_hash_seed, memory_order_relaxed);
        ASSERT_TRUE(seed != 0);
        ASSERT_TRUE(cyq_hash32("abc", 3) == cyq_hash32("abc", 3));
        ASSERT_TRUE(cyq_hash32("abc", 3) != cyq_hash32("abd", 3));
        ASSERT_TRUE(cyq_hash32("longer_key_over_8_bytes", 23) ==
                    cyq_hash32("longer_key_over_8_bytes", 23));
        ASSERT_TRUE(cyq_hash32("longer_key_over_8_bytes", 23) !=
                    cyq_hash32("longer_key_over_8_bytez", 23));
    }

    // 2. mikefarah/yq#3001 sibling: UTF-8 codepoint-aware string reverse
    {
        static const struct {
            const char *in;
            const char *exp;
        } cases[] = {
            {"", ""},
            {"a", "a"},
            {"abcdef", "fedcba"},
            {"h\xc3\xa9llo \xf0\x9f\x9a\x80", "\xf0\x9f\x9a\x80 oll\xc3\xa9h"},
            {"\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e", "\xe8\xaa\x9e\xe6\x9c\xac\xe6\x97\xa5"},
            {"\xf0\x9f\x9a\x80\xf0\x9f\x8e\x89\xf0\x9f\x94\xa5",
             "\xf0\x9f\x94\xa5\xf0\x9f\x8e\x89\xf0\x9f\x9a\x80"},
        };
        for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
            cyq_val_t *sv = cyq_val_str(&a, cases[i].in, strlen(cases[i].in));
            cyq_val_t *rev = eval_one(&a, sv, "reverse");
            ASSERT_VAL_STREQ(rev, cases[i].exp);
            cyq_val_t *rev2 = eval_one(&a, rev, "reverse");
            ASSERT_VAL_STREQ(rev2, cases[i].in);
        }

        // Invalid UTF-8 bytes preserved intact without corruption or OOB reads
        const char raw_in[] = "\xff\xc3\xa9\x80\xfe";
        const char raw_exp[] = "\xfe\x80\xc3\xa9\xff";
        cyq_val_t *sv = cyq_val_str(&a, raw_in, sizeof(raw_in) - 1);
        cyq_val_t *rev = eval_one(&a, sv, "reverse");
        ASSERT_TRUE(rev != nullptr && rev->type == CYQ_STR && rev->u.s.len == sizeof(raw_exp) - 1 &&
                    memcmp(rev->u.s.ptr, raw_exp, rev->u.s.len) == 0);
    }

    ag_arena_destroy(&a);
}

static void test_wishlist_indent_and_vars(void) {
    ag_arena_t a;
    ag_arena_init(&a, 32768);
    cyq_err_t err = {};

    // 1. Custom indent widths (1..16) for YAML and JSON
    {
        const char *json = "{\"a\":{\"b\":1,\"c\":[{\"name\":\"x\",\"val\":2}]}}";
        cyq_val_t *doc = cyq_parse_json(&a, json, strlen(json), &err);
        ASSERT_TRUE(doc != nullptr);

        ag_buf_t out;
        ag_buf_init(&out);

        cyq_emit_opts_t eo_y4 = {.format = CYQ_FMT_YAML, .indent = 4};
        ASSERT_TRUE(cyq_emit_val(doc, &eo_y4, &out, &err));
        ASSERT_STREQ(out.data,
                     "a:\n"
                     "    b: 1\n"
                     "    c:\n"
                     "        - name: x\n"
                     "          val: 2\n");

        out.len = 0;
        cyq_emit_opts_t eo_j4 = {.format = CYQ_FMT_JSON, .indent = 4};
        ASSERT_TRUE(cyq_emit_val(doc, &eo_j4, &out, &err));
        ASSERT_STREQ(out.data,
                     "{\n"
                     "    \"a\": {\n"
                     "        \"b\": 1,\n"
                     "        \"c\": [\n"
                     "            {\n"
                     "                \"name\": \"x\",\n"
                     "                \"val\": 2\n"
                     "            }\n"
                     "        ]\n"
                     "    }\n"
                     "}\n");

        out.len = 0;
        cyq_emit_opts_t eo_j1 = {.format = CYQ_FMT_JSON, .indent = 1};
        ASSERT_TRUE(cyq_emit_val(doc, &eo_j1, &out, &err));
        ASSERT_STREQ(out.data,
                     "{\n"
                     " \"a\": {\n"
                     "  \"b\": 1,\n"
                     "  \"c\": [\n"
                     "   {\n"
                     "    \"name\": \"x\",\n"
                     "    \"val\": 2\n"
                     "   }\n"
                     "  ]\n"
                     " }\n"
                     "}\n");

        ag_buf_destroy(&out);
    }

    // 2. --arg / --argjson variable bindings ($var) in queries, indexing, assignments & errors
    {
        const char *doc_json = "{\"foo\":\"bar\",\"version\":\"1.0\",\"replicas\":1}";
        cyq_val_t *doc = cyq_parse_json(&a, doc_json, strlen(doc_json), &err);
        ASSERT_TRUE(doc != nullptr);

        cyq_val_t *v_ver = cyq_val_str_cstr(&a, "2.0");
        cyq_val_t *v_n = cyq_val_int(&a, 42);
        cyq_val_t *v_k = cyq_val_str_cstr(&a, "foo");
        const char *obj_json = "{\"items\":[10,20]}";
        cyq_val_t *v_obj = cyq_parse_json(&a, obj_json, strlen(obj_json), &err);
        ASSERT_TRUE(v_obj != nullptr);

        cyq_var_t vars[4] = {
            {.name = "ver", .name_len = 3, .val = v_ver},
            {.name = "n", .name_len = 1, .val = v_n},
            {.name = "k", .name_len = 1, .val = v_k},
            {.name = "obj", .name_len = 3, .val = v_obj},
        };

        cyq_val_list_t out;
        cyq_list_init(&out);

        // Dynamic key lookup .[$k]
        cyq_expr_t *e1 = cyq_query_compile(&a, ".[$k]", 5, &err);
        ASSERT_TRUE(e1 != nullptr);
        ASSERT_TRUE(cyq_query_eval_vars(&a, e1, doc, vars, 4, &out, &err));
        ASSERT_EQ_I64((int64_t)out.len, 1);
        ASSERT_VAL_STREQ(out.items[0], "bar");
        out.len = 0;

        // Assignments using $ver and $n, plus postfix access $obj.items[1]
        const char *q2 = ".version = $ver | .replicas = $n | .extra = $obj.items[1]";
        cyq_expr_t *e2 = cyq_query_compile(&a, q2, strlen(q2), &err);
        ASSERT_TRUE(e2 != nullptr);
        ASSERT_TRUE(cyq_query_eval_vars(&a, e2, doc, vars, 4, &out, &err));
        ASSERT_EQ_I64((int64_t)out.len, 1);
        ASSERT_VAL_STREQ(cyq_map_get(out.items[0], "version", 7), "2.0");
        ASSERT_EQ_I64(cyq_map_get(out.items[0], "replicas", 8)->u.i, 42);
        ASSERT_EQ_I64(cyq_map_get(out.items[0], "extra", 5)->u.i, 20);
        out.len = 0;

        // Object shorthand {$ver, $n}
        cyq_expr_t *e3 = cyq_query_compile(&a, "{$ver, $n}", 10, &err);
        ASSERT_TRUE(e3 != nullptr);
        ASSERT_TRUE(cyq_query_eval_vars(&a, e3, doc, vars, 4, &out, &err));
        ASSERT_EQ_I64((int64_t)out.len, 1);
        ASSERT_VAL_STREQ(cyq_map_get(out.items[0], "ver", 3), "2.0");
        ASSERT_EQ_I64(cyq_map_get(out.items[0], "n", 1)->u.i, 42);
        out.len = 0;

        // Undefined variable must fail with clear message
        cyq_expr_t *e_miss = cyq_query_compile(&a, "$missing", 8, &err);
        ASSERT_TRUE(e_miss != nullptr);
        ASSERT_TRUE(!cyq_query_eval_vars(&a, e_miss, doc, vars, 4, &out, &err));
        ASSERT_TRUE(strstr(err.msg, "undefined variable") != nullptr);
        out.len = 0;

        // Invalid variable syntax '$' and '$1abc' rejected at compile time
        ASSERT_TRUE(cyq_query_compile(&a, "$", 1, &err) == nullptr);
        ASSERT_TRUE(cyq_query_compile(&a, "$1abc", 5, &err) == nullptr);

        cyq_list_destroy(&out);
    }

    ag_arena_destroy(&a);
}

static void test_wishlist_inplace_yaml_patch(void) {
    ag_arena_t a;
    ag_arena_init(&a, 32768);
    cyq_err_t err = {};

    const char *orig =
        "# Top header comment\n"
        "\n"
        "name: demo-app # plain inline\n"
        "version: \"1.0.0\"  # double quoted\n"
        "env: 'prod' # single quoted\n"
        "empty_val: # unset\n"
        "\n"
        "server:\n"
        "    host: localhost\n"
        "    ports:\n"
        "    - 80\n"
        "    - 443\n"
        "    replicas: 3 # scale target\n"
        "    tls:\n"
        "        enabled: true\n"
        "        # nested tls comment\n"
        "        cert: /etc/cert.pem\n"
        "\n"
        "    # comment before timeout\n"
        "    timeout: 30\n";

    // 1. Plain scalar replacement preserves comments, blank lines, 4-space indent, same-indent seq
    {
        cyq_expr_t *ex = cyq_query_compile(&a, ".server.replicas = 7", 20, &err);
        ASSERT_TRUE(ex != nullptr);
        cyq_simple_edit_t ed = {};
        ASSERT_TRUE(cyq_query_extract_simple_edit(&a, ex, nullptr, 0, &ed));
        ASSERT_TRUE(ed.kind == CYQ_EDIT_SET_SCALAR);

        ag_buf_t out;
        ag_buf_init(&out);
        cyq_fp_status_t st =
            cyq_fast_path_yaml_inplace_patch(orig, strlen(orig), &ed, -1, &out, &err);
        ASSERT_TRUE(st == CYQ_FP_HANDLED);
        ASSERT_TRUE(strstr(out.data, "# Top header comment\n\n") != nullptr);
        ASSERT_TRUE(strstr(out.data, "    replicas: 7 # scale target\n") != nullptr);
        ASSERT_TRUE(strstr(out.data, "    # comment before timeout\n    timeout: 30\n") != nullptr);
        ag_buf_destroy(&out);
    }

    // 2. Double-quoted and single-quoted scalar replacement preserves quote style & inline comments
    {
        cyq_var_t v = {.name = "ver", .name_len = 3, .val = cyq_val_str_cstr(&a, "2.0.0")};
        cyq_expr_t *ex = cyq_query_compile(&a, ".version = $ver", 15, &err);
        ASSERT_TRUE(ex != nullptr);
        cyq_simple_edit_t ed = {};
        ASSERT_TRUE(cyq_query_extract_simple_edit(&a, ex, &v, 1, &ed));

        ag_buf_t out;
        ag_buf_init(&out);
        ASSERT_TRUE(cyq_fast_path_yaml_inplace_patch(orig, strlen(orig), &ed, -1, &out, &err) ==
                    CYQ_FP_HANDLED);
        ASSERT_TRUE(strstr(out.data, "version: \"2.0.0\"  # double quoted\n") != nullptr);
        ag_buf_destroy(&out);

        cyq_var_t v2 = {.name = "e", .name_len = 1, .val = cyq_val_str_cstr(&a, "it's staging")};
        cyq_expr_t *ex2 = cyq_query_compile(&a, ".env = $e", 9, &err);
        ASSERT_TRUE(ex2 != nullptr);
        ASSERT_TRUE(cyq_query_extract_simple_edit(&a, ex2, &v2, 1, &ed));
        ag_buf_init(&out);
        ASSERT_TRUE(cyq_fast_path_yaml_inplace_patch(orig, strlen(orig), &ed, -1, &out, &err) ==
                    CYQ_FP_HANDLED);
        ASSERT_TRUE(strstr(out.data, "env: 'it''s staging' # single quoted\n") != nullptr);
        ag_buf_destroy(&out);
    }

    // 3. Empty/null scalar assigned a value preserves inline comment
    {
        cyq_expr_t *ex = cyq_query_compile(&a, ".empty_val = -42", 16, &err);
        ASSERT_TRUE(ex != nullptr);
        cyq_simple_edit_t ed = {};
        ASSERT_TRUE(cyq_query_extract_simple_edit(&a, ex, nullptr, 0, &ed));
        ag_buf_t out;
        ag_buf_init(&out);
        ASSERT_TRUE(cyq_fast_path_yaml_inplace_patch(orig, strlen(orig), &ed, -1, &out, &err) ==
                    CYQ_FP_HANDLED);
        ASSERT_TRUE(strstr(out.data, "empty_val: -42 # unset\n") != nullptr);
        ag_buf_destroy(&out);
    }

    // 4. del(.server.tls) deletes entire nested block while keeping blank line & next comment
    {
        cyq_expr_t *ex = cyq_query_compile(&a, "del(.server.tls)", 16, &err);
        ASSERT_TRUE(ex != nullptr);
        cyq_simple_edit_t ed = {};
        ASSERT_TRUE(cyq_query_extract_simple_edit(&a, ex, nullptr, 0, &ed));
        ASSERT_TRUE(ed.kind == CYQ_EDIT_DEL_KEY);

        ag_buf_t out;
        ag_buf_init(&out);
        ASSERT_TRUE(cyq_fast_path_yaml_inplace_patch(orig, strlen(orig), &ed, -1, &out, &err) ==
                    CYQ_FP_HANDLED);
        ASSERT_TRUE(strstr(out.data, "tls:") == nullptr);
        ASSERT_TRUE(strstr(out.data, "cert:") == nullptr);
        ASSERT_TRUE(strstr(out.data, "    replicas: 3 # scale target\n\n    # comment before timeout\n") !=
                    nullptr);
        ag_buf_destroy(&out);
    }

    // 5. Fallback cases MUST cleanly return CYQ_FP_FALLBACK
    {
        const struct {
            const char *yaml;
            const char *expr;
        } fallbacks[] = {
            {"a:\n  b: 1\n", ".a.new_key = 2"},                    // adds new key
            {"a: &anc\n  b: 1\n", ".a.b = 2"},                     // anchor on ancestor
            {"a:\n  b: &anc 1\n", ".a.b = 2"},                     // anchor on target
            {"x: &x 1\na:\n  b: *x\n", ".a.b = 2"},                // alias on target
            {"base: &b\n  k: 1\na:\n  <<: *b\n  k: 2\n", ".a.k = 3"}, // merge key on path
            {"a: {b: 1}\n", ".a.b = 2"},                           // flow map on path
            {"a:\n  b: 1\n  b: 2\n", ".a.b = 3"},                  // duplicate target key
            {"a:\n  b: 1\na:\n  c: 2\n", ".a.b = 3"},              // duplicate ancestor key
            {"a:\n  b: |\n    line1\n    line2\n", ".a.b = \"x\""}, // block scalar target
            {"a:\n  b:\n    c: 1\n", ".a.b = 99"},                 // replacing map with scalar
            {"a:\n  only: 1\n", "del(.a.only)"},                   // deleting only key in map
            {"only: 1\n", "del(.only)"},                           // deleting only key in root
            {"a:\n  b:\n    x: &anc 1\n  c: *anc\n", "del(.a.b)"}, // anchor inside deleted block
        };
        for (size_t i = 0; i < sizeof(fallbacks) / sizeof(fallbacks[0]); ++i) {
            cyq_expr_t *ex = cyq_query_compile(&a, fallbacks[i].expr, strlen(fallbacks[i].expr), &err);
            ASSERT_TRUE(ex != nullptr);
            cyq_simple_edit_t ed = {};
            ASSERT_TRUE(cyq_query_extract_simple_edit(&a, ex, nullptr, 0, &ed));
            ag_buf_t out;
            ag_buf_init(&out);
            cyq_fp_status_t st = cyq_fast_path_yaml_inplace_patch(
                fallbacks[i].yaml, strlen(fallbacks[i].yaml), &ed, -1, &out, &err);
            ASSERT_TRUE(st == CYQ_FP_FALLBACK);
            ag_buf_destroy(&out);
        }

        // Multiline string assignment and complex expressions must not extract as simple edit
        cyq_simple_edit_t ed = {};
        const char *q_ml = ".a = \"line1\\nline2\"";
        cyq_expr_t *ex_ml = cyq_query_compile(&a, q_ml, strlen(q_ml), &err);
        ASSERT_TRUE(ex_ml != nullptr);
        ASSERT_TRUE(!cyq_query_extract_simple_edit(&a, ex_ml, nullptr, 0, &ed));
        const char *q_add = ".a += 1";
        cyq_expr_t *ex_add = cyq_query_compile(&a, q_add, strlen(q_add), &err);
        ASSERT_TRUE(ex_add != nullptr);
        ASSERT_TRUE(!cyq_query_extract_simple_edit(&a, ex_add, nullptr, 0, &ed));
    }

    // 6. v0.4.0 fuzz regressions: exact-sized non-NUL buffers, multi-doc doc_idx, EOF no-newline
    {
        const char *raw_md = "---\na: 1 # doc0\nb: 2\n---\na: 3 # doc1\nb: 4";
        size_t rlen = strlen(raw_md);
        char *ebuf = (char *)malloc(rlen);
        ASSERT_TRUE(ebuf != nullptr);
        memcpy(ebuf, raw_md, rlen);

        // Patch doc_idx=1 only
        cyq_var_t v = {.name = "v", .name_len = 1, .val = cyq_val_int(&a, 99)};
        cyq_expr_t *ex = cyq_query_compile(&a, ".a = $v", 7, &err);
        ASSERT_TRUE(ex != nullptr);
        cyq_simple_edit_t ed = {};
        ASSERT_TRUE(cyq_query_extract_simple_edit(&a, ex, &v, 1, &ed));

        ag_buf_t out;
        ag_buf_init(&out);
        ASSERT_TRUE(cyq_fast_path_yaml_inplace_patch(ebuf, rlen, &ed, 1, &out, &err) ==
                    CYQ_FP_HANDLED);
        ASSERT_TRUE(strstr(out.data, "a: 1 # doc0\n") != nullptr);
        ASSERT_TRUE(strstr(out.data, "a: 99 # doc1\n") != nullptr);

        // Verify patched multi-doc YAML matches DOM eval
        cyq_val_list_t pdocs;
        cyq_list_init(&pdocs);
        ASSERT_TRUE(cyq_parse_yaml(&a, out.data, out.len, &pdocs, &err));
        ASSERT_EQ_I64((int64_t)pdocs.len, 2);
        ASSERT_EQ_I64(cyq_map_get(pdocs.items[0], "a", 1)->u.i, 1);
        ASSERT_EQ_I64(cyq_map_get(pdocs.items[1], "a", 1)->u.i, 99);
        cyq_list_destroy(&pdocs);
        ag_buf_destroy(&out);

        // del(.b) on last line with no trailing newline
        cyq_expr_t *ex_del = cyq_query_compile(&a, "del(.b)", 7, &err);
        ASSERT_TRUE(ex_del != nullptr);
        ASSERT_TRUE(cyq_query_extract_simple_edit(&a, ex_del, nullptr, 0, &ed));
        ag_buf_init(&out);
        ASSERT_TRUE(cyq_fast_path_yaml_inplace_patch(ebuf, rlen, &ed, 1, &out, &err) ==
                    CYQ_FP_HANDLED);
        cyq_list_init(&pdocs);
        ASSERT_TRUE(cyq_parse_yaml(&a, out.data, out.len, &pdocs, &err));
        ASSERT_EQ_I64((int64_t)pdocs.len, 2);
        ASSERT_TRUE(cyq_map_get(pdocs.items[0], "b", 1) != nullptr);
        ASSERT_TRUE(cyq_map_get(pdocs.items[1], "b", 1) == nullptr);
        cyq_list_destroy(&pdocs);
        ag_buf_destroy(&out);
        free(ebuf);
    }

    ag_arena_destroy(&a);
}

int main(void) {
    RUN_TEST(test_json_basic);
    RUN_TEST(test_json_multidoc);
    RUN_TEST(test_yaml_structures_and_schema);
    RUN_TEST(test_yaml_block_scalars);
    RUN_TEST(test_yaml_anchors_aliases_merge_compose);
    RUN_TEST(test_yaml_multidoc_k8s);
    RUN_TEST(test_toml_full_spec_and_cargo);
    RUN_TEST(test_query_builtins_and_ops);
    RUN_TEST(test_mutations_and_autovivify);
    RUN_TEST(test_format_detect_and_emit);
    RUN_TEST(test_large_map_hash_buckets);
    RUN_TEST(test_fuzz_regressions);
    RUN_TEST(test_yaml_parallel_fast_path);
    RUN_TEST(test_wave2_dom_regressions);
    RUN_TEST(test_wave3_security_fuzz_regressions);
    RUN_TEST(test_round3_security_dos_and_guard_pages);
    RUN_TEST(test_round4_query_uninit_and_edge_regressions);
    RUN_TEST(test_round5_upstream_cve_regressions);
    RUN_TEST(test_wishlist_indent_and_vars);
    RUN_TEST(test_wishlist_inplace_yaml_patch);

    printf("\nRan %d tests, %d failed\n", g_tests_run, g_tests_failed);
    return g_tests_failed == 0 ? 0 : 1;
}
