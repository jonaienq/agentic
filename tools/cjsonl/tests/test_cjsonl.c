#include "cjsonl.h"

#include <fcntl.h>
#include <float.h>
#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (cond) {                                                                                \
            g_pass++;                                                                              \
        } else {                                                                                   \
            g_fail++;                                                                              \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                        \
        }                                                                                          \
    } while (0)

#define CHECK_NEAR(a, b, eps) CHECK(fabs((double)(a) - (double)(b)) <= (double)(eps))

static int cmp_double_ref(const void *pa, const void *pb) {
    double a = *(const double *)pa;
    double b = *(const double *)pb;
    if (a < b) return -1;
    if (a > b) return 1;
    return 0;
}

static double ref_percentile(const double *sorted, size_t n, double p) {
    if (n == 0) return 0.0;
    if (n == 1) return sorted[0];
    double pos = p * (double)(n - 1u);
    size_t lo = (size_t)pos;
    size_t hi = (pos > (double)lo && lo + 1u < n) ? (lo + 1u) : lo;
    return sorted[lo] + (pos - (double)lo) * (sorted[hi] - sorted[lo]);
}

// Helper: run cjsonl_run into a temporary file and read its full output into `out`
static int run_capture(const cjsonl_cfg_t *cfg, const char *const *paths, size_t path_count,
                       ag_buf_t *out) {
    char tmpl[] = "/tmp/cjsonl_out_XXXXXX";
    int fd = mkstemp(tmpl);
    if (fd < 0) return -1;
    unlink(tmpl);

    int rc = cjsonl_run(cfg, paths, path_count, fd);
    lseek(fd, 0, SEEK_SET);
    (void)ag_read_all_fd(fd, out);
    close(fd);
    return rc;
}

static void test_zero_dom_extract(void) {
    cjsonl_plan_t plan;
    cjsonl_plan_init(&plan);

    uint16_t s_user = cjsonl_plan_add_path(&plan, "user.name", false);
    uint16_t s_lat = cjsonl_plan_add_path(&plan, "metrics.latency_ms", false);
    uint16_t s_ok = cjsonl_plan_add_path(&plan, "ok", false);
    uint16_t s_nil = cjsonl_plan_add_path(&plan, "err", false);
    uint16_t s_item = cjsonl_plan_add_path(&plan, "items.1.id", false);
    uint16_t s_miss = cjsonl_plan_add_path(&plan, "nope.deep", false);
    uint16_t s_metrics = cjsonl_plan_add_path(&plan, "metrics", false);

    const char *line =
        "{\"skip\":{\"nested\":\"a\\\"b\",\"arr\":[1,2,{\"x\":true}]},"
        "\"user\":{\"id\":7,\"name\":\"alice \\\"A\\\"\"},"
        "\"metrics\":{\"latency_ms\":42.75,\"status\":200},"
        "\"ok\":true,\"err\":null,\"items\":[{\"id\":10},{\"id\":20}]}";

    cjsonl_row_t row;
    cjsonl_extract_line(&plan, line, strlen(line), &row);

    CHECK(row.vals[s_user].kind == CJSONL_VAL_STRING);
    CHECK(row.vals[s_user].has_escapes == true);
    char ubuf[64];
    size_t ulen = cjsonl_unescape_json_str(row.vals[s_user].raw + 1, row.vals[s_user].raw_len - 2u,
                                           ubuf, sizeof(ubuf));
    CHECK(ulen == 9u && memcmp(ubuf, "alice \"A\"", 9) == 0);

    CHECK(row.vals[s_lat].kind == CJSONL_VAL_NUMBER);
    double lat = 0.0;
    CHECK(cjsonl_parse_double(row.vals[s_lat].raw, row.vals[s_lat].raw_len, &lat));
    CHECK_NEAR(lat, 42.75, 1e-12);

    CHECK(row.vals[s_ok].kind == CJSONL_VAL_BOOL);
    CHECK(row.vals[s_ok].raw_len == 4u && memcmp(row.vals[s_ok].raw, "true", 4) == 0);

    CHECK(row.vals[s_nil].kind == CJSONL_VAL_NULL);
    CHECK(row.vals[s_item].kind == CJSONL_VAL_NUMBER);
    CHECK(row.vals[s_item].raw_len == 2u && memcmp(row.vals[s_item].raw, "20", 2) == 0);
    CHECK(row.vals[s_miss].kind == CJSONL_VAL_MISSING);
    CHECK(row.vals[s_metrics].kind == CJSONL_VAL_OBJECT);
    CHECK(row.vals[s_metrics].raw_len == strlen("{\"latency_ms\":42.75,\"status\":200}"));

    // Unicode surrogate pair unescape test: \uD83D\uDE80 -> U+1F680 (F0 9F 9A 80)
    const char *uni = "hi\\u00e9\\uD83D\\uDE80";
    size_t unilen = cjsonl_unescape_json_str(uni, strlen(uni), ubuf, sizeof(ubuf));
    CHECK(unilen == 8u);
    CHECK((unsigned char)ubuf[2] == 0xC3u && (unsigned char)ubuf[3] == 0xA9u);
    CHECK((unsigned char)ubuf[4] == 0xF0u && (unsigned char)ubuf[5] == 0x9Fu &&
          (unsigned char)ubuf[6] == 0x9Au && (unsigned char)ubuf[7] == 0x80u);

    cjsonl_plan_destroy(&plan);
}

static void test_predicates(void) {
    cjsonl_cfg_t cfg;
    cjsonl_cfg_init(&cfg);
    char err[128];

    CHECK(cjsonl_parse_pred(&cfg, "env=prod", err, sizeof(err)));
    CHECK(cjsonl_parse_pred(&cfg, "status==200", err, sizeof(err)));
    CHECK(cjsonl_parse_pred(&cfg, "level!=debug", err, sizeof(err)));
    CHECK(cjsonl_parse_pred(&cfg, "metrics.latency_ms>10.5", err, sizeof(err)));
    CHECK(cjsonl_parse_pred(&cfg, "metrics.latency_ms<=100", err, sizeof(err)));
    CHECK(cjsonl_parse_pred(&cfg, "msg~timeout", err, sizeof(err)));
    CHECK(cjsonl_parse_pred(&cfg, "msg!~healthcheck", err, sizeof(err)));
    CHECK(cjsonl_parse_pred(&cfg, "user.id?", err, sizeof(err)));

    const char *match_line =
        "{\"env\":\"prod\",\"status\":200.0,\"level\":\"error\","
        "\"metrics\":{\"latency_ms\":55.25},\"msg\":\"upstream timeout error\","
        "\"user\":{\"id\":42}}";
    const char *fail_num =
        "{\"env\":\"prod\",\"status\":200,\"level\":\"error\","
        "\"metrics\":{\"latency_ms\":10.5},\"msg\":\"upstream timeout\",\"user\":{\"id\":42}}";
    const char *fail_not_contains =
        "{\"env\":\"prod\",\"status\":200,\"level\":\"error\","
        "\"metrics\":{\"latency_ms\":50},\"msg\":\"healthcheck timeout\",\"user\":{\"id\":42}}";
    const char *fail_exists_null =
        "{\"env\":\"prod\",\"status\":200,\"level\":\"error\","
        "\"metrics\":{\"latency_ms\":50},\"msg\":\"timeout\",\"user\":{\"id\":null}}";
    // Escaped unicode spelling "prod": \u0070rod
    const char *escaped_match =
        "{\"env\":\"\\u0070rod\",\"status\":200,\"level\":\"warn\","
        "\"metrics\":{\"latency_ms\":20},\"msg\":\"timeout\",\"user\":{\"id\":1}}";

    cjsonl_row_t row;

    CHECK(cjsonl_line_prefilter(&cfg, match_line, strlen(match_line)));
    cjsonl_extract_line(&cfg.plan, match_line, strlen(match_line), &row);
    CHECK(cjsonl_eval_row(&cfg, &row));

    cjsonl_extract_line(&cfg.plan, fail_num, strlen(fail_num), &row);
    CHECK(!cjsonl_eval_row(&cfg, &row));

    cjsonl_extract_line(&cfg.plan, fail_not_contains, strlen(fail_not_contains), &row);
    CHECK(!cjsonl_eval_row(&cfg, &row));

    cjsonl_extract_line(&cfg.plan, fail_exists_null, strlen(fail_exists_null), &row);
    CHECK(!cjsonl_eval_row(&cfg, &row));

    // Prefilter MUST NOT reject when line has backslash escapes
    CHECK(cjsonl_line_prefilter(&cfg, escaped_match, strlen(escaped_match)));
    cjsonl_extract_line(&cfg.plan, escaped_match, strlen(escaped_match), &row);
    CHECK(cjsonl_eval_row(&cfg, &row));

    // Invalid predicate expressions
    CHECK(!cjsonl_parse_pred(&cfg, "nofieldop", err, sizeof(err)));
    CHECK(!cjsonl_parse_pred(&cfg, "latency>notanumber", err, sizeof(err)));

    cjsonl_cfg_destroy(&cfg);
}

static void test_timestamps(void) {
    int64_t t1 = 0, t2 = 0, t3 = 0, t4 = 0, t5 = 0;

    // 2026-04-12T10:00:00Z == 1775988000s
    CHECK(cjsonl_parse_ts_ns("2026-04-12T10:00:00Z", 20, &t1));
    CHECK(cjsonl_parse_ts_ns("1775988000", 10, &t2));
    CHECK(cjsonl_parse_ts_ns("1775988000000", 13, &t3));
    CHECK(cjsonl_parse_ts_ns("2026-04-12T12:00:00+02:00", 25, &t4));
    CHECK(cjsonl_parse_ts_ns("2026-04-12T10:00:00.500Z", 24, &t5));

    CHECK(t1 == t2);
    CHECK(t1 == t3);
    CHECK(t1 == t4);
    CHECK(t5 - t1 == 500000000LL);

    // Auto-detect ts / timestamp / time / @timestamp
    cjsonl_cfg_t cfg;
    cjsonl_cfg_init(&cfg);
    cfg.has_since = true;
    cfg.has_until = true;
    cfg.since_ns = t1;
    cfg.until_ns = t1 + 60LL * 1000000000LL;
    CHECK(cjsonl_plan_enable_auto_ts(&cfg.plan));

    const char *l_ts = "{\"ts\":\"2026-04-12T10:00:30Z\",\"v\":1}";
    const char *l_timestamp = "{\"timestamp\":1775988045000,\"v\":2}";
    const char *l_at_ts = "{\"@timestamp\":\"2026-04-12T10:01:00Z\",\"v\":3}";
    const char *l_early = "{\"time\":\"2026-04-12T09:59:59Z\",\"v\":4}";
    const char *l_late = "{\"ts\":1775988061,\"v\":5}";

    cjsonl_row_t row;
    cjsonl_extract_line(&cfg.plan, l_ts, strlen(l_ts), &row);
    CHECK(cjsonl_eval_row(&cfg, &row));
    cjsonl_extract_line(&cfg.plan, l_timestamp, strlen(l_timestamp), &row);
    CHECK(cjsonl_eval_row(&cfg, &row));
    cjsonl_extract_line(&cfg.plan, l_at_ts, strlen(l_at_ts), &row);
    CHECK(cjsonl_eval_row(&cfg, &row));
    cjsonl_extract_line(&cfg.plan, l_early, strlen(l_early), &row);
    CHECK(!cjsonl_eval_row(&cfg, &row));
    cjsonl_extract_line(&cfg.plan, l_late, strlen(l_late), &row);
    CHECK(!cjsonl_eval_row(&cfg, &row));

    cjsonl_cfg_destroy(&cfg);
}

static void test_exact_percentiles(void) {
    // 1..1000 exact R-7 linear interpolation
    double a[1000];
    for (size_t i = 0; i < 1000u; ++i) {
        a[i] = (double)(1000u - i);  // reverse sorted
    }
    cjsonl_stats_t st;
    cjsonl_compute_stats(a, 1000u, &st);
    CHECK(st.count == 1000u);
    CHECK_NEAR(st.min, 1.0, 1e-12);
    CHECK_NEAR(st.max, 1000.0, 1e-12);
    CHECK_NEAR(st.mean, 500.5, 1e-12);
    CHECK_NEAR(st.p50, 500.5, 1e-9);
    CHECK_NEAR(st.p90, 900.1, 1e-9);
    CHECK_NEAR(st.p95, 950.05, 1e-9);
    CHECK_NEAR(st.p99, 990.01, 1e-9);
    CHECK_NEAR(st.p999, 999.001, 1e-9);

    // All-equal adversarial input (tests 3-way partition)
    double eq[5000];
    for (size_t i = 0; i < 5000u; ++i) eq[i] = 7.25;
    cjsonl_compute_stats(eq, 5000u, &st);
    CHECK(st.count == 5000u);
    CHECK_NEAR(st.stddev, 0.0, 1e-12);
    CHECK_NEAR(st.p50, 7.25, 1e-12);
    CHECK_NEAR(st.p999, 7.25, 1e-12);

    // 50,000 pseudo-random samples vs full qsort reference
    constexpr size_t N = 50000u;
    double *r1 = (double *)malloc(N * sizeof(double));
    double *r2 = (double *)malloc(N * sizeof(double));
    CHECK(r1 != nullptr && r2 != nullptr);
    uint64_t rng = 0x123456789ABCDEF0ULL;
    for (size_t i = 0; i < N; ++i) {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        double v = (double)((rng * 0x2545F4914F6CDD1DULL) % 1000000ULL) / 100.0;
        r1[i] = v;
        r2[i] = v;
    }

    qsort(r2, N, sizeof(double), cmp_double_ref);
    cjsonl_compute_stats(r1, N, &st);
    CHECK(st.count == N);
    CHECK_NEAR(st.min, r2[0], 1e-12);
    CHECK_NEAR(st.max, r2[N - 1u], 1e-12);
    CHECK_NEAR(st.p50, ref_percentile(r2, N, 0.50), 1e-9);
    CHECK_NEAR(st.p90, ref_percentile(r2, N, 0.90), 1e-9);
    CHECK_NEAR(st.p95, ref_percentile(r2, N, 0.95), 1e-9);
    CHECK_NEAR(st.p99, ref_percentile(r2, N, 0.99), 1e-9);
    CHECK_NEAR(st.p999, ref_percentile(r2, N, 0.999), 1e-9);

    free(r1);
    free(r2);
}

static void test_robin_hood_groupby(void) {
    cjsonl_ht_t ht1, ht2;
    cjsonl_ht_init(&ht1, true);
    cjsonl_ht_init(&ht2, true);

    for (int i = 1; i <= 100; ++i) {
        CHECK(cjsonl_ht_add_sample(&ht1, "api", 3, (double)i));
        CHECK(cjsonl_ht_add_sample(&ht2, "api", 3, (double)(i + 100)));
        CHECK(cjsonl_ht_add_sample(&ht1, "db", 2, (double)i * 5.0));
    }
    for (int i = 0; i < 200; ++i) {
        char key[32];
        int klen = snprintf(key, sizeof(key), "svc-%03d", i);
        CHECK(cjsonl_ht_add_sample(&ht2, key, (size_t)klen, (double)i * 0.5));
    }

    CHECK(cjsonl_ht_merge(&ht1, &ht2));
    size_t n = 0;
    cjsonl_group_result_t *rows = cjsonl_ht_finalize(&ht1, true, &n);
    CHECK(n == 202u);
    CHECK(rows != nullptr);
    // "db" has highest p99 (~495.05), followed by "api" (~198.01)
    CHECK(rows[0].group_len == 2u && memcmp(rows[0].group, "db", 2) == 0);
    CHECK(rows[0].count == 100u);
    CHECK_NEAR(rows[0].stats.p99, 495.05, 1e-6);
    CHECK(rows[1].group_len == 3u && memcmp(rows[1].group, "api", 3) == 0);
    CHECK(rows[1].count == 200u);
    CHECK_NEAR(rows[1].stats.p50, 100.5, 1e-6);

    free(rows);
    cjsonl_ht_destroy(&ht1);
    cjsonl_ht_destroy(&ht2);
}

static void test_cli_modes_and_slicing(void) {
    char tmpl[] = "/tmp/cjsonl_small_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0);

    const char *sample =
        "{\"ts\":\"2026-04-12T10:00:01Z\",\"svc\":\"auth\",\"metrics\":{\"lat\":10},\"msg\":\"ok\"}\n"
        "{\"ts\":\"2026-04-12T10:00:02Z\",\"svc\":\"pay\",\"metrics\":{\"lat\":50},\"msg\":\"slow\"}\n"
        "{\"ts\":\"2026-04-12T10:00:03Z\",\"svc\":\"auth\",\"metrics\":{\"lat\":20},\"msg\":\"ok\"}\n"
        "{\"ts\":\"2026-04-12T10:00:04Z\",\"svc\":\"pay\",\"metrics\":{\"lat\":80},\"msg\":\"slow\"}\n"
        "{\"ts\":\"2026-04-12T10:00:05Z\",\"svc\":\"auth\",\"metrics\":{\"lat\":30},\"msg\":\"ok\"}\n";
    CHECK(ag_write_all_fd(fd, sample, strlen(sample)));
    close(fd);

    const char *paths[1] = {tmpl};
    char err[128];

    // 1. --fields JSON + --head 2
    {
        cjsonl_cfg_t cfg;
        cjsonl_cfg_init(&cfg);
        cfg.field_names[0] = "svc";
        cfg.field_slots[0] = cjsonl_plan_add_path(&cfg.plan, "svc", false);
        cfg.field_names[1] = "metrics.lat";
        cfg.field_slots[1] = cjsonl_plan_add_path(&cfg.plan, "metrics.lat", false);
        cfg.field_count = 2u;
        cfg.has_head = true;
        cfg.head_n = 2u;

        ag_buf_t out;
        ag_buf_init(&out);
        CHECK(run_capture(&cfg, paths, 1, &out) == 0);
        const char *exp = "{\"svc\":\"auth\",\"metrics.lat\":10}\n"
                          "{\"svc\":\"pay\",\"metrics.lat\":50}\n";
        CHECK(out.len == strlen(exp) && memcmp(out.data, exp, out.len) == 0);
        ag_buf_destroy(&out);
        cjsonl_cfg_destroy(&cfg);
    }

    // 2. --fields TSV + --tail 2
    {
        cjsonl_cfg_t cfg;
        cjsonl_cfg_init(&cfg);
        cfg.field_names[0] = "svc";
        cfg.field_slots[0] = cjsonl_plan_add_path(&cfg.plan, "svc", false);
        cfg.field_names[1] = "metrics.lat";
        cfg.field_slots[1] = cjsonl_plan_add_path(&cfg.plan, "metrics.lat", false);
        cfg.field_count = 2u;
        cfg.out_fmt = CJSONL_OUT_TSV;
        cfg.has_tail = true;
        cfg.tail_n = 2u;

        ag_buf_t out;
        ag_buf_init(&out);
        CHECK(run_capture(&cfg, paths, 1, &out) == 0);
        const char *exp = "pay\t80\nauth\t30\n";
        CHECK(out.len == strlen(exp) && memcmp(out.data, exp, out.len) == 0);
        ag_buf_destroy(&out);
        cjsonl_cfg_destroy(&cfg);
    }

    // 3. --count --json with --since & --where
    {
        cjsonl_cfg_t cfg;
        cjsonl_cfg_init(&cfg);
        cfg.mode = CJSONL_MODE_COUNT;
        cfg.json_output = true;
        CHECK(cjsonl_parse_pred(&cfg, "svc=auth", err, sizeof(err)));
        CHECK(cjsonl_parse_ts_ns("2026-04-12T10:00:02Z", 20, &cfg.since_ns));
        cfg.has_since = true;
        CHECK(cjsonl_plan_enable_auto_ts(&cfg.plan));

        ag_buf_t out;
        ag_buf_init(&out);
        CHECK(run_capture(&cfg, paths, 1, &out) == 0);
        const char *exp = "{\"count\":2}\n";
        CHECK(out.len == strlen(exp) && memcmp(out.data, exp, out.len) == 0);
        ag_buf_destroy(&out);
        cjsonl_cfg_destroy(&cfg);
    }

    // 4. --group-by svc --stats metrics.lat --json
    {
        cjsonl_cfg_t cfg;
        cjsonl_cfg_init(&cfg);
        cfg.mode = CJSONL_MODE_STATS;
        cfg.json_output = true;
        cfg.stats_field = "metrics.lat";
        cfg.stats_slot = cjsonl_plan_add_path(&cfg.plan, "metrics.lat", false);
        cfg.group_field = "svc";
        cfg.group_slot = cjsonl_plan_add_path(&cfg.plan, "svc", false);

        ag_buf_t out;
        ag_buf_init(&out);
        CHECK(run_capture(&cfg, paths, 1, &out) == 0);
        CHECK(strstr(out.data, "\"group\":\"pay\",\"count\":2") != nullptr);
        CHECK(strstr(out.data, "\"group\":\"auth\",\"count\":3") != nullptr);
        // pay has higher p99 than auth, so pay must come first
        CHECK(strstr(out.data, "\"pay\"") < strstr(out.data, "\"auth\""));
        ag_buf_destroy(&out);
        cjsonl_cfg_destroy(&cfg);
    }

    unlink(tmpl);
}

static void test_parallel_pread_large_file(void) {
    // Generate > 5 MiB NDJSON file to exercise parallel pread() (>= 4 MiB threshold)
    char tmpl[] = "/tmp/cjsonl_big_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0);

    static const char *const k_svcs[4] = {"api", "auth", "billing", "search"};
    ag_buf_t gen;
    ag_buf_init(&gen);
    constexpr size_t NLINES = 55000u;  // ~5.5 MiB
    char line[256];
    for (size_t i = 0; i < NLINES; ++i) {
        const char *svc = k_svcs[i & 3u];
        int status = ((i % 10u) == 0u) ? 500 : 200;
        double lat = (double)((i * 37u) % 1000u) + 0.5;
        int n = snprintf(line, sizeof(line),
                         "{\"id\":%zu,\"ts\":%llu,\"service\":\"%s\",\"status\":%d,"
                         "\"metrics\":{\"latency_ms\":%.1f},\"msg\":\"req-%zu-payload-pad\"}\n",
                         i, (unsigned long long)(1775988000ULL + i), svc, status, lat, i);
        CHECK(n > 0);
        CHECK(ag_buf_append(&gen, line, (size_t)n));
    }
    CHECK(gen.len >= CJSONL_PARALLEL_THRESHOLD);
    CHECK(ag_write_all_fd(fd, gen.data, gen.len));
    close(fd);
    ag_buf_destroy(&gen);

    const char *paths[1] = {tmpl};
    char err[128];

    // 1. Parallel --count vs serial --count
    {
        ag_buf_t out1, out4;
        ag_buf_init(&out1);
        ag_buf_init(&out4);
        for (int pass = 0; pass < 2; ++pass) {
            cjsonl_cfg_t cfg;
            cjsonl_cfg_init(&cfg);
            cfg.mode = CJSONL_MODE_COUNT;
            cfg.threads = (pass == 0) ? 1u : 4u;
            CHECK(cjsonl_parse_pred(&cfg, "status=500", err, sizeof(err)));
            CHECK(cjsonl_parse_pred(&cfg, "metrics.latency_ms>=500", err, sizeof(err)));
            CHECK(run_capture(&cfg, paths, 1, pass == 0 ? &out1 : &out4) == 0);
            cjsonl_cfg_destroy(&cfg);
        }
        CHECK(out1.len > 0 && out1.len == out4.len && memcmp(out1.data, out4.data, out1.len) == 0);
        ag_buf_destroy(&out1);
        ag_buf_destroy(&out4);
    }

    // 2. Parallel --group-by + --stats --json vs serial
    {
        ag_buf_t out1, out4;
        ag_buf_init(&out1);
        ag_buf_init(&out4);
        for (int pass = 0; pass < 2; ++pass) {
            cjsonl_cfg_t cfg;
            cjsonl_cfg_init(&cfg);
            cfg.mode = CJSONL_MODE_STATS;
            cfg.json_output = true;
            cfg.threads = (pass == 0) ? 1u : 4u;
            cfg.stats_field = "metrics.latency_ms";
            cfg.stats_slot = cjsonl_plan_add_path(&cfg.plan, "metrics.latency_ms", false);
            cfg.group_field = "service";
            cfg.group_slot = cjsonl_plan_add_path(&cfg.plan, "service", false);
            CHECK(run_capture(&cfg, paths, 1, pass == 0 ? &out1 : &out4) == 0);
            cjsonl_cfg_destroy(&cfg);
        }
        CHECK(out1.len > 0 && out1.len == out4.len && memcmp(out1.data, out4.data, out1.len) == 0);
        ag_buf_destroy(&out1);
        ag_buf_destroy(&out4);
    }

    // 3. Parallel order-preserving slice + projection vs serial
    {
        ag_buf_t out1, out4;
        ag_buf_init(&out1);
        ag_buf_init(&out4);
        for (int pass = 0; pass < 2; ++pass) {
            cjsonl_cfg_t cfg;
            cjsonl_cfg_init(&cfg);
            cfg.mode = CJSONL_MODE_SLICE;
            cfg.threads = (pass == 0) ? 1u : 4u;
            CHECK(cjsonl_parse_pred(&cfg, "status=500", err, sizeof(err)));
            cfg.field_names[0] = "id";
            cfg.field_slots[0] = cjsonl_plan_add_path(&cfg.plan, "id", false);
            cfg.field_names[1] = "service";
            cfg.field_slots[1] = cjsonl_plan_add_path(&cfg.plan, "service", false);
            cfg.field_count = 2u;
            cfg.out_fmt = CJSONL_OUT_TSV;
            CHECK(run_capture(&cfg, paths, 1, pass == 0 ? &out1 : &out4) == 0);
            cjsonl_cfg_destroy(&cfg);
        }
        CHECK(out1.len > 0 && out1.len == out4.len && memcmp(out1.data, out4.data, out1.len) == 0);
        ag_buf_destroy(&out1);
        ag_buf_destroy(&out4);
    }

    // 4. Parallel --tail 25 vs serial --tail 25
    {
        ag_buf_t out1, out4;
        ag_buf_init(&out1);
        ag_buf_init(&out4);
        for (int pass = 0; pass < 2; ++pass) {
            cjsonl_cfg_t cfg;
            cjsonl_cfg_init(&cfg);
            cfg.mode = CJSONL_MODE_SLICE;
            cfg.threads = (pass == 0) ? 1u : 4u;
            CHECK(cjsonl_parse_pred(&cfg, "service=billing", err, sizeof(err)));
            cfg.has_tail = true;
            cfg.tail_n = 25u;
            CHECK(run_capture(&cfg, paths, 1, pass == 0 ? &out1 : &out4) == 0);
            cjsonl_cfg_destroy(&cfg);
        }
        CHECK(out1.len > 0 && out1.len == out4.len && memcmp(out1.data, out4.data, out1.len) == 0);
        ag_buf_destroy(&out1);
        ag_buf_destroy(&out4);
    }

    unlink(tmpl);
}

static void test_fuzz_regressions(void) {
    // 1. Malformed JSON array containing '}' must NOT infinite-loop in scan_array
    {
        cjsonl_plan_t plan;
        cjsonl_plan_init(&plan);
        (void)cjsonl_plan_add_path(&plan, "items.0.val", false);
        (void)cjsonl_plan_add_path(&plan, "items.1.val", false);
        (void)cjsonl_plan_add_path(&plan, "level", false);

        const char *malformed1 =
            "{\"level\":\"error\",\"items\":[{\"vid\":1,\"name\":\"a\\nb\"},\"items\":00:00Z\"}";
        const char *malformed2 = "{\"items\":[}";
        const char *malformed3 = "{\"items\":[1,}";

        cjsonl_row_t row;
        cjsonl_extract_line(&plan, malformed1, strlen(malformed1), &row);
        CHECK(row.vals[2].kind == CJSONL_VAL_STRING);
        cjsonl_extract_line(&plan, malformed2, strlen(malformed2), &row);
        CHECK(row.vals[0].kind == CJSONL_VAL_MISSING);
        cjsonl_extract_line(&plan, malformed3, strlen(malformed3), &row);
        CHECK(row.vals[1].kind == CJSONL_VAL_MISSING);

        cjsonl_plan_destroy(&plan);
    }

    // 2. Extreme finite doubles in R-7 quantile interpolation must not overflow to Inf/NaN
    {
        double extremes[2] = {-DBL_MAX, DBL_MAX};
        cjsonl_stats_t st;
        cjsonl_compute_stats(extremes, 2, &st);
        CHECK(st.count == 2u);
        CHECK(isfinite(st.p50));
        CHECK(isfinite(st.p99));
        CHECK(isfinite(st.p999));

        cjsonl_ht_t ht;
        cjsonl_ht_init(&ht, true);
        CHECK(cjsonl_ht_add_sample(&ht, "g1", 2, -DBL_MAX));
        CHECK(cjsonl_ht_add_sample(&ht, "g1", 2, DBL_MAX));
        CHECK(cjsonl_ht_add_sample(&ht, "g2", 2, 1.0));
        size_t ng = 0;
        cjsonl_group_result_t *res = cjsonl_ht_finalize(&ht, true, &ng);
        CHECK(res != nullptr && ng == 2u);
        free(res);
        cjsonl_ht_destroy(&ht);
    }

    // 3. Edge timestamps and truncated escape sequences
    {
        int64_t ts = 0;
        CHECK(!cjsonl_parse_ts_ns("-9223372036854775808", 20, &ts));
        CHECK(!cjsonl_parse_ts_ns("9999999999999999999", 19, &ts));

        char ubuf[16];
        size_t n = cjsonl_unescape_json_str("\\uD83D\\u", 8, ubuf, sizeof(ubuf));
        CHECK(n <= sizeof(ubuf));
    }

    // 4. 20+ digit integer in flat numeric predicate fast path must not overflow signed int64_t
    {
        cjsonl_cfg_t cfg;
        cjsonl_cfg_init(&cfg);
        char errb[128];
        CHECK(cjsonl_parse_pred(&cfg, "ms>=40", errb, sizeof(errb)));
        const char *nd = "{\"ms\":99999999999999999999}\n{\"ms\":10}\n";
        CHECK(cjsonl_can_fast_flat_count_num(&cfg));
        CHECK(cjsonl_scan_buf_count_flat_num(&cfg, nd, strlen(nd)) == 1u);

        const char *nl = nullptr;
        CHECK(cjsonl_filter_flat_num_line_in_buf(&cfg, nd, nd + strlen(nd), &nl));
        CHECK(nl != nullptr && *nl == '\n');

        cfg.field_names[0] = "ms";
        cfg.field_slots[0] = cfg.preds[0].slot_id;
        cfg.field_count = 1;
        cjsonl_row_t row;
        CHECK(cjsonl_can_fast_flat_filter_proj(&cfg));
        CHECK(cjsonl_filter_flat_proj_line_in_buf(&cfg, nd, nd + strlen(nd), &row, &nl));
        CHECK(row.vals[0].kind == CJSONL_VAL_NUMBER);
        cjsonl_cfg_destroy(&cfg);
    }

    // 5. Leading-dot non-JSON number (.5) rejected consistently by flat fast path and scan_object
    {
        cjsonl_cfg_t cfg;
        cjsonl_cfg_init(&cfg);
        cfg.mode = CJSONL_MODE_STATS;
        cfg.stats_field = "ms";
        cfg.stats_slot = cjsonl_plan_add_path(&cfg.plan, "ms", false);
        const char *line = "{\"ms\":.5}\n";
        double dv = 0.0;
        CHECK(!cjsonl_extract_single_number(&cfg, cfg.stats_slot, line, strlen(line) - 1, &dv));
        cjsonl_dvec_t samples;
        cjsonl_dvec_init(&samples);
        uint64_t cnt = 0;
        double sum = 0.0, mn = DBL_MAX, mx = -DBL_MAX;
        CHECK(cjsonl_scan_buf_stats_flat(&cfg, line, strlen(line), &samples, &cnt, &sum, &mn, &mx));
        CHECK(cnt == 0u && samples.len == 0u);
        cjsonl_dvec_destroy(&samples);
        cjsonl_cfg_destroy(&cfg);
    }

    // 6. Block-Hoare multi_introselect on NaN/Inf/subnormals/all-equal + SwissTable & fmt bounds
    {
        double tricky[300];
        static const double k_vals[6] = {0.0, -0.0, INFINITY, -INFINITY, NAN, DBL_MIN / 2.0};
        for (size_t i = 0; i < 300u; ++i) tricky[i] = k_vals[i % 6u];
        cjsonl_stats_t st;
        cjsonl_compute_stats(tricky, 300u, &st);
        CHECK(st.count == 300u);

        for (size_t i = 0; i < 300u; ++i) tricky[i] = 42.5;
        cjsonl_compute_stats(tricky, 300u, &st);
        CHECK(st.p50 == 42.5 && st.p99 == 42.5 && st.p999 == 42.5);

        char tiny[3];
        CHECK(cjsonl_fmt_double(tiny, 0u, 123.456) == 0u);
        CHECK(cjsonl_fmt_double(tiny, sizeof(tiny), 123456789.123456) < sizeof(tiny));

        cjsonl_ht_t ht;
        cjsonl_ht_init(&ht, false);
        CHECK(!cjsonl_ht_reserve(&ht, SIZE_MAX / 4u));
        cjsonl_ht_destroy(&ht);
    }

    // 7. Parallel ring EPIPE handling must survive pthread_join/free/close(fd) errno clobbering
    {
        char tmp_path[] = "/tmp/cjsonl_epipe_test_XXXXXX";
        int fd = mkstemp(tmp_path);
        CHECK(fd >= 0);
        if (fd >= 0) {
            const char *row = "{\"svc\":\"api\",\"ms\":12}\n";
            size_t rlen = strlen(row);
            char chunk[4096];
            size_t clen = 0;
            while (clen + rlen <= sizeof(chunk)) {
                memcpy(chunk + clen, row, rlen);
                clen += rlen;
            }
            size_t written = 0;
            while (written < 4u * 1024u * 1024u) {
                ssize_t w = write(fd, chunk, clen);
                if (w <= 0) break;
                written += (size_t)w;
            }
            close(fd);

            void (*prev_sig)(int) = signal(SIGPIPE, SIG_IGN);
            int pfd[2];
            CHECK(pipe(pfd) == 0);
            if (pfd[0] >= 0) {
                close(pfd[0]);
                cjsonl_cfg_t cfg;
                cjsonl_cfg_init(&cfg);
                cfg.mode = CJSONL_MODE_SLICE;
                cfg.threads = 4;
                const char *paths[1] = {tmp_path};
                CHECK(cjsonl_run(&cfg, paths, 1, pfd[1]) == 0);
                cjsonl_cfg_destroy(&cfg);
                close(pfd[1]);
            }
            signal(SIGPIPE, prev_sig);
            unlink(tmp_path);
        }
    }

    // 8. PROT_NONE hardware guard-page SIMD boundary test (empty buffer + lengths 0..130, 255..260)
    //    Also guards common.c SIMD helpers and ag_arena_strndup overflow protection.
    {
        long ps = sysconf(_SC_PAGESIZE);
        size_t page_sz = (ps > 0) ? (size_t)ps : 4096u;
        unsigned char *mem = (unsigned char *)mmap(nullptr, page_sz * 3u, PROT_READ | PROT_WRITE,
                                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(mem != MAP_FAILED);
        if (mem != MAP_FAILED) {
            CHECK(mprotect(mem, page_sz, PROT_NONE) == 0);
            CHECK(mprotect(mem + page_sz * 2u, page_sz, PROT_NONE) == 0);
            unsigned char *guard_hi = mem + page_sz * 2u;

            cjsonl_cfg_t cfg_num, cfg_proj, cfg_stats, cfg_grp;
            cjsonl_cfg_init(&cfg_num);
            char perr[128];
            CHECK(cjsonl_parse_pred(&cfg_num, "ms>=100", perr, sizeof(perr)));
            cfg_num.mode = CJSONL_MODE_COUNT;

            cjsonl_cfg_init(&cfg_proj);
            CHECK(cjsonl_parse_pred(&cfg_proj, "ms>=100", perr, sizeof(perr)));
            cfg_proj.field_names[0] = "svc";
            cfg_proj.field_slots[0] = cjsonl_plan_add_path(&cfg_proj.plan, "svc", false);
            cfg_proj.field_names[1] = "ms";
            cfg_proj.field_slots[1] = cjsonl_plan_add_path(&cfg_proj.plan, "ms", false);
            cfg_proj.field_count = 2u;

            cjsonl_cfg_init(&cfg_stats);
            cfg_stats.mode = CJSONL_MODE_STATS;
            cfg_stats.stats_field = "ms";
            cfg_stats.stats_slot = cjsonl_plan_add_path(&cfg_stats.plan, "ms", false);

            cjsonl_cfg_init(&cfg_grp);
            cfg_grp.mode = CJSONL_MODE_STATS;
            cfg_grp.stats_field = "ms";
            cfg_grp.stats_slot = cjsonl_plan_add_path(&cfg_grp.plan, "ms", false);
            cfg_grp.group_field = "svc";
            cfg_grp.group_slot = cjsonl_plan_add_path(&cfg_grp.plan, "svc", false);

            char tmp[264];
            for (size_t len = 0u; len <= 260u; ++len) {
                if (len > 130u && len < 255u) continue;
                memset(tmp, 'x', len);
                const char *pfx = "{\"svc\":\"api\",\"p\":\"";
                const char *sfx = "\",\"ms\":123}";
                size_t pl = strlen(pfx), sl = strlen(sfx);
                if (len >= pl + sl) {
                    memcpy(tmp, pfx, pl);
                    memcpy(tmp + len - sl, sfx, sl);
                } else if (len >= 10u) {
                    memcpy(tmp, "{\"ms\":123}", 10u);
                } else if (len >= 2u) {
                    tmp[0] = '{';
                    tmp[len - 1u] = '\\';
                }

                char *p = (char *)(guard_hi - len);
                if (len > 0u) memcpy(p, tmp, len);

                // common.c SIMD checks flush against PROT_NONE
                (void)ag_simd_memchr(p, '\n', len);
                (void)ag_simd_find_lit(p, len, "ms\":123", 7u);
                (void)ag_simd_count_nl(p, len);

                // cjsonl SIMD & flat line-in-buf checks (including len == 0 regression!)
                (void)cjsonl_find_byte(p, len, '\n');
                cjsonl_row_t row;
                cjsonl_extract_line(&cfg_proj.plan, p, len, &row);
                (void)cjsonl_scan_buf_count_flat_num(&cfg_num, p, len);

                const char *nl_out = nullptr;
                bool m1 = cjsonl_filter_flat_num_line_in_buf(&cfg_num, p, p + len, &nl_out);
                bool m2 = cjsonl_filter_flat_proj_line_in_buf(&cfg_proj, p, p + len, &row, &nl_out);
                if (len == 0u) {
                    CHECK(!m1 && !m2 && nl_out == nullptr);
                }

                cjsonl_dvec_t dv;
                cjsonl_dvec_init(&dv);
                uint64_t sc = 0;
                double ssum = 0.0, smn = DBL_MAX, smx = -DBL_MAX;
                CHECK(cjsonl_scan_buf_stats_flat(&cfg_stats, p, len, &dv, &sc, &ssum, &smn, &smx));
                cjsonl_dvec_destroy(&dv);

                cjsonl_ht_t ht;
                cjsonl_ht_init(&ht, true);
                uint64_t gc = 0;
                CHECK(cjsonl_scan_buf_groupby_stats_flat(&cfg_grp, p, len, &ht, &gc));
                cjsonl_ht_destroy(&ht);
            }

            cjsonl_cfg_destroy(&cfg_num);
            cjsonl_cfg_destroy(&cfg_proj);
            cjsonl_cfg_destroy(&cfg_stats);
            cjsonl_cfg_destroy(&cfg_grp);
            munmap(mem, page_sz * 3u);
        }

        // ag_arena_strndup SIZE_MAX overflow check
        ag_arena_t arena;
        ag_arena_init(&arena, 4096u);
        CHECK(ag_arena_strndup(&arena, "", SIZE_MAX) == nullptr);
        ag_arena_destroy(&arena);
    }

    // 9. Extreme --tail values (lazy ring buffer: zero calloc-overflow, zero eager huge alloc)
    {
        char tmp_path[] = "/tmp/cjsonl_tail_extreme_XXXXXX";
        int fd = mkstemp(tmp_path);
        CHECK(fd >= 0);
        if (fd >= 0) {
            const char *data = "{\"id\":1}\n{\"id\":2}\n{\"id\":3}\n";
            CHECK(ag_write_all_fd(fd, data, strlen(data)));
            close(fd);

            static const uint64_t k_tails[] = {
                0ULL, 1ULL, 2ULL, 2147483647ULL, 4294967295ULL, 9223372036854775807ULL, UINT64_MAX,
            };
            for (size_t ti = 0; ti < sizeof(k_tails) / sizeof(k_tails[0]); ++ti) {
                char out_path[] = "/tmp/cjsonl_tail_out_XXXXXX";
                int ofd = mkstemp(out_path);
                CHECK(ofd >= 0);
                if (ofd >= 0) {
                    cjsonl_cfg_t cfg;
                    cjsonl_cfg_init(&cfg);
                    cfg.mode = CJSONL_MODE_SLICE;
                    cfg.has_tail = true;
                    cfg.tail_n = k_tails[ti];
                    const char *paths[1] = {tmp_path};
                    CHECK(cjsonl_run(&cfg, paths, 1, ofd) == 0);
                    cjsonl_cfg_destroy(&cfg);
                    close(ofd);

                    ag_buf_t got;
                    ag_buf_init(&got);
                    CHECK(ag_read_file(out_path, &got));
                    if (k_tails[ti] == 0ULL) {
                        CHECK(got.len == 0u);
                    } else if (k_tails[ti] == 1ULL) {
                        CHECK(got.len == 9u && memcmp(got.data, "{\"id\":3}\n", 9u) == 0);
                    } else if (k_tails[ti] == 2ULL) {
                        CHECK(got.len == 18u &&
                              memcmp(got.data, "{\"id\":2}\n{\"id\":3}\n", 18u) == 0);
                    } else {
                        CHECK(got.len == strlen(data) && memcmp(got.data, data, got.len) == 0);
                    }
                    ag_buf_destroy(&got);
                    unlink(out_path);
                }
            }
            unlink(tmp_path);
        }
    }
}

static void test_round5_upstream_cve_regressions(void) {
    // 1. CVE-2026-40164: per-process CSPRNG hash seed initialized & deterministic within process
    {
        uint64_t seed = atomic_load_explicit(&g_cjsonl_hash_seed, memory_order_relaxed);
        CHECK(seed != 0);
        CHECK(cjsonl_hash_key_public("svc_a", 5) == cjsonl_hash_key_public("svc_a", 5));
        CHECK(cjsonl_hash_key_public("svc_a", 5) != cjsonl_hash_key_public("svc_b", 5));
        CHECK(cjsonl_hash_key_public("a_very_long_group_key_exceeding_16_bytes", 40) ==
              cjsonl_hash_key_public("a_very_long_group_key_exceeding_16_bytes", 40));
        CHECK(cjsonl_hash_key_public("a_very_long_group_key_exceeding_16_bytes", 40) !=
              cjsonl_hash_key_public("a_very_long_group_key_exceeding_16_bytez", 40));
    }

    // 2. Lift 128-char cap in cjsonl_parse_double() with heap fallback
    {
        char long_num[256];
        // "3.141592653589793" + 180 trailing zeros -> 197 chars
        const char *pi_pfx = "3.141592653589793";
        size_t plen = strlen(pi_pfx);
        memcpy(long_num, pi_pfx, plen);
        memset(long_num + plen, '0', 180);
        long_num[plen + 180] = '\0';
        double d = 0.0;
        CHECK(cjsonl_parse_double(long_num, plen + 180, &d));
        CHECK(fabs(d - 3.141592653589793) < 1e-15);

        // "0." + 150 zeros + "125e151" -> 1.25 (159 chars)
        long_num[0] = '0';
        long_num[1] = '.';
        memset(long_num + 2, '0', 150);
        memcpy(long_num + 152, "125e151", 8);
        CHECK(cjsonl_parse_double(long_num, 159, &d));
        CHECK(fabs(d - 1.25) < 1e-12);

        // Reject invalid hex / trailing garbage >= 128 chars
        CHECK(!cjsonl_parse_double("0x10", 4, &d));
        memcpy(long_num, "123", 3);
        memset(long_num + 3, 'x', 140);
        CHECK(!cjsonl_parse_double(long_num, 143, &d));
    }

    // 3. qsv#4410 / xsv#337: --tsv escapes tabs, newlines, CR, NUL, backslash; -r stays raw
    {
        char tmp_path[] = "/tmp/cjsonl_tsv_esc_XXXXXX";
        int fd = mkstemp(tmp_path);
        CHECK(fd >= 0);
        if (fd >= 0) {
            const char *line =
                "{\"a\":\"col1\\tcol2\\nline2\\rret\\\\slash\\u0000nul\",\"b\":42,\"c\":{\"k\":\t1}}\n";
            CHECK(ag_write_all_fd(fd, line, strlen(line)));
            close(fd);
            const char *paths[1] = {tmp_path};

            // --tsv must escape \t, \n, \r, \0, \\ so output has strictly 3 tab-separated columns & 1 newline
            cjsonl_cfg_t cfg;
            cjsonl_cfg_init(&cfg);
            cfg.mode = CJSONL_MODE_SLICE;
            cfg.out_fmt = CJSONL_OUT_TSV;
            cfg.field_names[0] = "a";
            cfg.field_slots[0] = cjsonl_plan_add_path(&cfg.plan, "a", false);
            cfg.field_names[1] = "b";
            cfg.field_slots[1] = cjsonl_plan_add_path(&cfg.plan, "b", false);
            cfg.field_names[2] = "c";
            cfg.field_slots[2] = cjsonl_plan_add_path(&cfg.plan, "c", false);
            cfg.field_count = 3u;

            ag_buf_t out_tsv;
            ag_buf_init(&out_tsv);
            CHECK(run_capture(&cfg, paths, 1, &out_tsv) == 0);
            const char *exp_tsv = "col1\\tcol2\\nline2\\rret\\\\slash\\0nul\t42\t{\"k\":\\t1}\n";
            CHECK(out_tsv.len == strlen(exp_tsv) &&
                  memcmp(out_tsv.data, exp_tsv, out_tsv.len) == 0);
            ag_buf_destroy(&out_tsv);

            // -r (RAW) keeps literal unescaped characters
            cfg.out_fmt = CJSONL_OUT_RAW;
            ag_buf_t out_raw;
            ag_buf_init(&out_raw);
            CHECK(run_capture(&cfg, paths, 1, &out_raw) == 0);
            const char exp_raw[] = "col1\tcol2\nline2\rret\\slash\0nul\t42\t{\"k\":\t1}\n";
            CHECK(out_raw.len == sizeof(exp_raw) - 1 &&
                  memcmp(out_raw.data, exp_raw, out_raw.len) == 0);
            ag_buf_destroy(&out_raw);

            cjsonl_cfg_destroy(&cfg);
            unlink(tmp_path);
        }
    }
}

static void test_wishlist_features(void) {
    char err[256];

    // 1. Regex predicates (=~, !=~, !~=) + backward compat with ~ and !~
    {
        cjsonl_cfg_t cfg;
        cjsonl_cfg_init(&cfg);
        CHECK(cjsonl_parse_pred(&cfg, "svc=~^(api|auth)-[0-9]+$", err, sizeof(err)));
        CHECK(cjsonl_parse_pred(&cfg, "msg!=~debug|trace", err, sizeof(err)));
        CHECK(cjsonl_parse_pred(&cfg, "msg!~=^ignore", err, sizeof(err)));
        CHECK(cjsonl_parse_pred(&cfg, "msg!~skipme", err, sizeof(err)));

        const char *l_ok = "{\"svc\":\"api-42\",\"msg\":\"timeout error\"}";
        const char *l_bad_svc = "{\"svc\":\"billing-1\",\"msg\":\"timeout error\"}";
        const char *l_bad_msg = "{\"svc\":\"auth-7\",\"msg\":\"debug info\"}";
        const char *l_bad_msg2 = "{\"svc\":\"auth-7\",\"msg\":\"ignore this\"}";
        const char *l_bad_sub = "{\"svc\":\"auth-7\",\"msg\":\"please skipme\"}";

        cjsonl_row_t row;
        CHECK(cjsonl_extract_and_filter(&cfg, l_ok, strlen(l_ok), &row));
        CHECK(!cjsonl_extract_and_filter(&cfg, l_bad_svc, strlen(l_bad_svc), &row));
        CHECK(!cjsonl_extract_and_filter(&cfg, l_bad_msg, strlen(l_bad_msg), &row));
        CHECK(!cjsonl_extract_and_filter(&cfg, l_bad_msg2, strlen(l_bad_msg2), &row));
        CHECK(!cjsonl_extract_and_filter(&cfg, l_bad_sub, strlen(l_bad_sub), &row));

        // Invalid regex must be rejected cleanly
        CHECK(!cjsonl_parse_pred(&cfg, "svc=~[unclosed", err, sizeof(err)));

        cjsonl_cfg_destroy(&cfg);
    }

    // 2. --csv RFC-4180 export with header row & quoting
    {
        char tmpl[] = "/tmp/cjsonl_csv_XXXXXX";
        int fd = mkstemp(tmpl);
        CHECK(fd >= 0);
        const char *nd =
            "{\"id\":1,\"msg\":\"hello, \\\"world\\\"\",\"note\":\"line1\\nline2\"}\n"
            "{\"id\":2,\"msg\":\"plain\",\"note\":null}\n";
        CHECK(ag_write_all_fd(fd, nd, strlen(nd)));
        close(fd);

        cjsonl_cfg_t cfg;
        cjsonl_cfg_init(&cfg);
        cfg.mode = CJSONL_MODE_SLICE;
        cfg.out_fmt = CJSONL_OUT_CSV;
        cfg.field_names[0] = "id";
        cfg.field_slots[0] = cjsonl_plan_add_path(&cfg.plan, "id", false);
        cfg.field_names[1] = "msg";
        cfg.field_slots[1] = cjsonl_plan_add_path(&cfg.plan, "msg", false);
        cfg.field_names[2] = "note";
        cfg.field_slots[2] = cjsonl_plan_add_path(&cfg.plan, "note", false);
        cfg.field_count = 3u;

        const char *paths[1] = {tmpl};
        ag_buf_t out;
        ag_buf_init(&out);
        CHECK(run_capture(&cfg, paths, 1, &out) == 0);
        const char *exp =
            "id,msg,note\n"
            "1,\"hello, \"\"world\"\"\",\"line1\nline2\"\n"
            "2,plain,\n";
        CHECK(out.len == strlen(exp) && memcmp(out.data, exp, out.len) == 0);
        ag_buf_destroy(&out);
        cjsonl_cfg_destroy(&cfg);
        unlink(tmpl);
    }

    // 3. --schema streaming inference + --stats nulls/missing + --distinct + --top
    {
        char tmpl[] = "/tmp/cjsonl_wl_XXXXXX";
        int fd = mkstemp(tmpl);
        CHECK(fd >= 0);
        const char *nd =
            "{\"svc\":\"api\",\"lat\":10,\"meta\":{\"ok\":true},\"tags\":[\"a\"]}\n"
            "{\"svc\":\"api\",\"lat\":null,\"meta\":{\"ok\":false}}\n"
            "{\"svc\":\"db\",\"lat\":25.5,\"meta\":{\"ok\":true}}\n"
            "{\"svc\":\"api\",\"meta\":{\"ok\":true}}\n"
            "{\"svc\":\"cache\",\"lat\":5,\"meta\":{\"ok\":true}}\n"
            "{\"svc\":\"db\",\"lat\":30,\"meta\":{\"ok\":true}}\n";
        CHECK(ag_write_all_fd(fd, nd, strlen(nd)));
        close(fd);
        const char *paths[1] = {tmpl};

        // 3a. --schema --json
        {
            cjsonl_cfg_t cfg;
            cjsonl_cfg_init(&cfg);
            cfg.mode = CJSONL_MODE_SCHEMA;
            cfg.json_output = true;
            ag_buf_t out;
            ag_buf_init(&out);
            CHECK(run_capture(&cfg, paths, 1, &out) == 0);
            CHECK(strstr(out.data, "\"records\":6") != nullptr);
            CHECK(strstr(out.data, "\"path\":\"lat\",\"types\":[\"integer\",\"number\",\"null\"],"
                                   "\"present\":5,\"nulls\":1,\"missing\":1") != nullptr);
            CHECK(strstr(out.data, "\"path\":\"meta.ok\",\"types\":[\"boolean\"],\"present\":6") !=
                  nullptr);
            CHECK(strstr(out.data, "\"path\":\"tags\",\"types\":[\"array\"],\"present\":1,"
                                   "\"nulls\":0,\"missing\":5") != nullptr);
            ag_buf_destroy(&out);
            cjsonl_cfg_destroy(&cfg);
        }

        // 3b. --stats lat --json includes nulls=1, missing=1
        {
            cjsonl_cfg_t cfg;
            cjsonl_cfg_init(&cfg);
            cfg.mode = CJSONL_MODE_STATS;
            cfg.json_output = true;
            cfg.stats_field = "lat";
            cfg.stats_slot = cjsonl_plan_add_path(&cfg.plan, "lat", false);
            ag_buf_t out;
            ag_buf_init(&out);
            CHECK(run_capture(&cfg, paths, 1, &out) == 0);
            CHECK(strstr(out.data, "\"count\":4,\"nulls\":1,\"missing\":1") != nullptr);
            ag_buf_destroy(&out);
            cjsonl_cfg_destroy(&cfg);
        }

        // 3c. --distinct svc (order-preserving streaming dedup -> api, db, cache)
        {
            cjsonl_cfg_t cfg;
            cjsonl_cfg_init(&cfg);
            cfg.mode = CJSONL_MODE_SLICE;
            cfg.distinct_mode = true;
            cfg.distinct_field = "svc";
            cfg.distinct_slot = cjsonl_plan_add_path(&cfg.plan, "svc", false);
            cfg.field_names[0] = "svc";
            cfg.field_slots[0] = cfg.distinct_slot;
            cfg.field_count = 1u;
            cfg.out_fmt = CJSONL_OUT_RAW;
            ag_buf_t out;
            ag_buf_init(&out);
            CHECK(run_capture(&cfg, paths, 1, &out) == 0);
            const char *exp = "api\ndb\ncache\n";
            CHECK(out.len == strlen(exp) && memcmp(out.data, exp, out.len) == 0);
            ag_buf_destroy(&out);
            cjsonl_cfg_destroy(&cfg);
        }

        // 3d. --group-by svc --top 2 --json -> api (3), db (2)
        {
            cjsonl_cfg_t cfg;
            cjsonl_cfg_init(&cfg);
            cfg.mode = CJSONL_MODE_COUNT;
            cfg.json_output = true;
            cfg.group_field = "svc";
            cfg.group_slot = cjsonl_plan_add_path(&cfg.plan, "svc", false);
            cfg.has_top = true;
            cfg.top_n = 2u;
            ag_buf_t out;
            ag_buf_init(&out);
            CHECK(run_capture(&cfg, paths, 1, &out) == 0);
            const char *exp = "[{\"group\":\"api\",\"count\":3},{\"group\":\"db\",\"count\":2}]\n";
            CHECK(out.len == strlen(exp) && memcmp(out.data, exp, out.len) == 0);
            ag_buf_destroy(&out);
            cjsonl_cfg_destroy(&cfg);
        }

        unlink(tmpl);
    }

    // 4. Built-in RFC-1952 GZIP streaming decoder (valid .gz + corrupt CRC rejection)
    {
        // Minimal valid gzip of "{\"a\":1}\n{\"a\":2}\n" (16 bytes, stored DEFLATE block)
        // Generated via RFC-1952: ID1=1f ID2=8b CM=08 FLG=00 MTIME=0 XFL=0 OS=ff
        // Stored block: bfinal=1,btype=0 -> 0x01, len=16 (0x10,0x00), nlen=0xFFEF (0xEF,0xFF)
        // Payload: "{\"a\":1}\n{\"a\":2}\n"
        // CRC32 = 0x3b81f49f? Let's test via python/gzip in test_parity.py and test stored empty gz
        // + corrupt gz directly in C!
        // Empty gzip stream (valid 0-byte member: CRC32=0, ISIZE=0)
        static const uint8_t k_empty_gz[] = {
            0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03,
            0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        };
        char tmpl[] = "/tmp/cjsonl_empty_gz_XXXXXX";
        int fd = mkstemp(tmpl);
        CHECK(fd >= 0);
        CHECK(ag_write_all_fd(fd, (const char *)k_empty_gz, sizeof(k_empty_gz)));
        close(fd);

        cjsonl_cfg_t cfg;
        cjsonl_cfg_init(&cfg);
        cfg.mode = CJSONL_MODE_COUNT;
        const char *paths[1] = {tmpl};
        ag_buf_t out;
        ag_buf_init(&out);
        CHECK(run_capture(&cfg, paths, 1, &out) == 0);
        CHECK(out.len == 2u && memcmp(out.data, "0\n", 2u) == 0);
        ag_buf_destroy(&out);

        // Corrupt gzip CRC must return non-zero exit code cleanly
        uint8_t bad_gz[sizeof(k_empty_gz)];
        memcpy(bad_gz, k_empty_gz, sizeof(bad_gz));
        bad_gz[sizeof(bad_gz) - 5] ^= 0xFFu;
        fd = open(tmpl, O_WRONLY | O_TRUNC);
        CHECK(fd >= 0);
        CHECK(ag_write_all_fd(fd, (const char *)bad_gz, sizeof(bad_gz)));
        close(fd);

        ag_buf_init(&out);
        CHECK(run_capture(&cfg, paths, 1, &out) != 0);
        ag_buf_destroy(&out);
        cjsonl_cfg_destroy(&cfg);
        unlink(tmpl);
    }

    // 5. v0.4.0 fuzz regressions: RFC-1951 dynamic Huffman edge cases, cross-member isolation,
    //    1-byte chunk streaming, --schema parallel merge, and regex on escaped/non-string fields
    {
        static const uint8_t GZ_DYN_EMPTY_DIST[33] = {
            0x1Fu, 0x8Bu, 0x08u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0xFFu, 0x05u,
            0xDDu, 0x01u, 0x05u, 0x00u, 0x00u, 0x00u, 0x00u, 0xA0u, 0x6Du, 0xFDu, 0x3Fu,
            0xD5u, 0x13u, 0x01u, 0x8Bu, 0x9Eu, 0xD9u, 0xD3u, 0x01u, 0x00u, 0x00u, 0x00u,
        };
        static const uint8_t GZ_NO_EOB[31] = {
            0x1Fu, 0x8Bu, 0x08u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0xFFu, 0x05u,
            0xC0u, 0x01u, 0x05u, 0x00u, 0x00u, 0x00u, 0x00u, 0xA0u, 0x6Du, 0xFDu, 0x5Fu,
            0x05u, 0x8Bu, 0x9Eu, 0xD9u, 0xD3u, 0x01u, 0x00u, 0x00u, 0x00u,
        };
        static const uint8_t GZ_CROSS_MEMBER_BACKREF[44] = {
            0x1Fu, 0x8Bu, 0x08u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0xFFu, 0x73u,
            0x74u, 0x74u, 0x04u, 0x00u, 0xA7u, 0x31u, 0xA0u, 0x66u, 0x03u, 0x00u, 0x00u,
            0x00u, 0x1Fu, 0x8Bu, 0x08u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0xFFu,
            0x03u, 0x02u, 0x00u, 0xA7u, 0x31u, 0xA0u, 0x66u, 0x03u, 0x00u, 0x00u, 0x00u,
        };

        // Valid dynamic Huffman with empty distance tree read 1 byte at a time via pipe
        int pfd[2];
        CHECK(pipe(pfd) == 0);
        CHECK(ag_write_all_fd(pfd[1], (const char *)GZ_DYN_EMPTY_DIST, sizeof(GZ_DYN_EMPTY_DIST)));
        close(pfd[1]);
        cjsonl_reader_t *r = cjsonl_reader_create(pfd[0], err, sizeof(err));
        CHECK(r != nullptr);
        char ch = 0;
        CHECK(cjsonl_reader_read(r, &ch, 1u, err, sizeof(err)) == 1 && ch == 'A');
        CHECK(cjsonl_reader_read(r, &ch, 1u, err, sizeof(err)) == 0);
        cjsonl_reader_destroy(r);
        close(pfd[0]);

        // Missing EOB (sym 256 len == 0) rejected cleanly
        CHECK(pipe(pfd) == 0);
        CHECK(ag_write_all_fd(pfd[1], (const char *)GZ_NO_EOB, sizeof(GZ_NO_EOB)));
        close(pfd[1]);
        r = cjsonl_reader_create(pfd[0], err, sizeof(err));
        CHECK(r != nullptr);
        CHECK(cjsonl_reader_read(r, &ch, 1u, err, sizeof(err)) < 0);
        cjsonl_reader_destroy(r);
        close(pfd[0]);

        // Cross-member backref rejected cleanly
        CHECK(pipe(pfd) == 0);
        CHECK(ag_write_all_fd(pfd[1], (const char *)GZ_CROSS_MEMBER_BACKREF,
                              sizeof(GZ_CROSS_MEMBER_BACKREF)));
        close(pfd[1]);
        r = cjsonl_reader_create(pfd[0], err, sizeof(err));
        CHECK(r != nullptr);
        char mbuf[16];
        bool saw_err = false;
        for (;;) {
            ssize_t n = cjsonl_reader_read(r, mbuf, sizeof(mbuf), err, sizeof(err));
            if (n < 0) {
                saw_err = true;
                break;
            }
            if (n == 0) break;
        }
        CHECK(saw_err);
        cjsonl_reader_destroy(r);
        close(pfd[0]);

        // --schema parallel merge preserves earliest-slice sample & handles malformed lines
        cjsonl_schema_t *s1 = cjsonl_schema_create();
        cjsonl_schema_t *s2 = cjsonl_schema_create();
        CHECK(s1 != nullptr && s2 != nullptr);
        cjsonl_schema_set_slice(s1, 0u);
        cjsonl_schema_set_slice(s2, 1u);
        const char *m1 = "{\"k\":\"first\\tval\",\"dup\":1,\"dup\":\"two\"}\n";
        const char *m2 = "{\"k\":\"second\",\"unterminated\":\"oops";
        CHECK(cjsonl_schema_ingest_line(s1, m1, strlen(m1)));
        CHECK(cjsonl_schema_ingest_line(s2, m2, strlen(m2)));
        CHECK(cjsonl_schema_merge(s1, s2));
        ag_buf_t sout;
        ag_buf_init(&sout);
        CHECK(cjsonl_schema_format(s1, true, &sout));
        CHECK(strstr(sout.data, "\"sample\":\"first val\"") != nullptr);
        sout.len = 0;
        CHECK(cjsonl_schema_format(s1, false, &sout));
        CHECK(strstr(sout.data, "records  2") != nullptr);
        ag_buf_destroy(&sout);
        cjsonl_schema_destroy(s1);
        cjsonl_schema_destroy(s2);

        // Regex predicate on escaped string, numeric value, and null/missing
        cjsonl_cfg_t rcfg;
        cjsonl_cfg_init(&rcfg);
        CHECK(cjsonl_parse_pred(&rcfg, "msg=~^line1\\nline2$", err, sizeof(err)));
        CHECK(cjsonl_parse_pred(&rcfg, "code=~^5[0-9]{2}$", err, sizeof(err)));
        const char *rl_ok = "{\"msg\":\"line1\\nline2\",\"code\":503}";
        const char *rl_null = "{\"msg\":null,\"code\":503}";
        cjsonl_row_t rrow;
        CHECK(cjsonl_extract_and_filter(&rcfg, rl_ok, strlen(rl_ok), &rrow));
        CHECK(!cjsonl_extract_and_filter(&rcfg, rl_null, strlen(rl_null), &rrow));
        cjsonl_cfg_destroy(&rcfg);
    }
}

int main(void) {
    test_zero_dom_extract();
    test_predicates();
    test_timestamps();
    test_exact_percentiles();
    test_robin_hood_groupby();
    test_cli_modes_and_slicing();
    test_parallel_pread_large_file();
    test_fuzz_regressions();
    test_round5_upstream_cve_regressions();
    test_wishlist_features();

    printf("cjsonl_tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
