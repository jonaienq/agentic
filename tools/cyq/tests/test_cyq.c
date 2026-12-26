#include "cyq.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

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

    ASSERT_STREQ(cyq_map_get(root, "name", 4)->u.s.ptr, "cyq");
    ASSERT_STREQ(cyq_map_get(root, "url", 3)->u.s.ptr, "https://example.com:8080/a#frag");
    // YAML 1.2 core schema: yes/no are strings!
    ASSERT_TRUE(cyq_map_get(root, "norway", 6)->type == CYQ_STR);
    ASSERT_STREQ(cyq_map_get(root, "norway", 6)->u.s.ptr, "no");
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
    ASSERT_STREQ(cyq_map_get(root, "forced_str", 10)->u.s.ptr, "123");
    ASSERT_STREQ(cyq_map_get(root, "dquoted", 7)->u.s.ptr, "line1\n\t\"ok\"");
    ASSERT_STREQ(cyq_map_get(root, "squoted", 7)->u.s.ptr, "it's fine");

    cyq_val_t *sis = cyq_map_get(root, "same_indent_seq", 15);
    ASSERT_TRUE(sis->type == CYQ_ARRAY && sis->u.arr.len == 2);
    ASSERT_STREQ(sis->u.arr.items[0]->u.s.ptr, "first");
    ASSERT_STREQ(sis->u.arr.items[1]->u.s.ptr, "second");

    cyq_val_t *fa = cyq_map_get(root, "flow_arr", 8);
    ASSERT_TRUE(fa->type == CYQ_ARRAY && fa->u.arr.len == 3);
    ASSERT_STREQ(cyq_map_get(fa->u.arr.items[2], "k", 1)->u.s.ptr, "v");

    cyq_val_t *ns = cyq_map_get(root, "nested_seq", 10);
    ASSERT_TRUE(ns->type == CYQ_ARRAY && ns->u.arr.len == 2);
    ASSERT_EQ_I64((int64_t)ns->u.arr.items[0]->u.arr.len, 2);
    ASSERT_STREQ(ns->u.arr.items[1]->u.arr.items[0]->u.s.ptr, "c");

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
    ASSERT_STREQ(v->u.s.ptr, "json-file");

    // Explicit key overrides merged key
    v = eval_one(&a, root, ".services.web.restart");
    ASSERT_STREQ(v->u.s.ptr, "on-failure");

    // Multi-merge priority: *common comes before *extra
    v = eval_one(&a, root, ".services.worker.restart");
    ASSERT_STREQ(v->u.s.ptr, "unless-stopped");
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
    ASSERT_STREQ(eval_one(&a, docs.items[0], ".kind")->u.s.ptr, "Namespace");
    ASSERT_STREQ(eval_one(&a, docs.items[1], ".kind")->u.s.ptr, "Deployment");
    ASSERT_STREQ(eval_one(&a, docs.items[2], ".kind")->u.s.ptr, "Service");

    // Complex k8s container image update via select in path!
    cyq_val_t *updated = eval_one(
        &a, docs.items[1],
        "(.spec.template.spec.containers[] | select(.name == \"app\") | .image) = \"myorg/api:2.0.0\" | .spec.replicas += 2");
    ASSERT_TRUE(updated != nullptr);
    ASSERT_EQ_I64(eval_one(&a, updated, ".spec.replicas")->u.i, 5);
    ASSERT_STREQ(eval_one(&a, updated, ".spec.template.spec.containers[0].image")->u.s.ptr,
                 "myorg/api:2.0.0");
    ASSERT_STREQ(eval_one(&a, updated, ".spec.template.spec.containers[1].image")->u.s.ptr,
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

    ASSERT_STREQ(cyq_map_get(root, "title", 5)->u.s.ptr, "TOML Example");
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
    ASSERT_STREQ(cyq_map_get(root, "odt", 3)->u.s.ptr, "1979-05-27T07:32:00Z");
    ASSERT_STREQ(cyq_map_get(root, "ldt", 3)->u.s.ptr, "1979-05-27 07:32:00.999");
    ASSERT_STREQ(cyq_map_get(root, "ldate", 5)->u.s.ptr, "1979-05-27");
    ASSERT_STREQ(cyq_map_get(root, "ltime", 5)->u.s.ptr, "07:32:00");
    ASSERT_EQ_I64(eval_one(&a, root, ".a.b.c")->u.i, 99);
    ASSERT_STREQ(cyq_map_get(root, "ml_basic", 8)->u.s.ptr, "hello world \"\"");
    ASSERT_STREQ(cyq_map_get(root, "ml_lit", 6)->u.s.ptr, "C:\\Users\\test\\n");
    ASSERT_STREQ(eval_one(&a, root, ".dependencies.serde.features[0]")->u.s.ptr, "derive");
    ASSERT_STREQ(eval_one(&a, root, ".target.\"cfg(unix)\".dependencies.libc")->u.s.ptr, "0.2");
    ASSERT_EQ_I64(eval_one(&a, root, ".bin | length")->u.i, 2);
    ASSERT_STREQ(eval_one(&a, root, ".bin[1].name")->u.s.ptr, "helper");
    ASSERT_STREQ(eval_one(&a, root, ".default.\"extend-words\".ba")->u.s.ptr, "ba");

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
    ASSERT_STREQ(eval_one(&a, reparsed, ".package.name")->u.s.ptr, "my-crate");
    ASSERT_STREQ(eval_one(&a, reparsed, ".bin[0].name")->u.s.ptr, "cyq");
    ASSERT_STREQ(eval_one(&a, reparsed, ".odt")->u.s.ptr, "1979-05-27T07:32:00Z");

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
    ASSERT_EQ_I64((int64_t)m->u.map.len, 200);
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
    ASSERT_EQ_I64((int64_t)m->u.map.len, 100);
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

    printf("\nRan %d tests, %d failed\n", g_tests_run, g_tests_failed);
    return g_tests_failed == 0 ? 0 : 1;
}
