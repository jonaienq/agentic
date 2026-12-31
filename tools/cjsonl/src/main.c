#include "cjsonl.h"

#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void print_usage(FILE *fp) {
    fputs(
        "cjsonl " AGENTIC_VERSION " — high-speed streaming JSONL/NDJSON slicer, filter & stats\n"
        "\n"
        "Usage: cjsonl [OPTIONS] [FILE...]\n"
        "\n"
        "Filtering:\n"
        "  -w, --where EXPR       Filter by nested dotted field (repeatable, ANDed):\n"
        "                           field=val, field==val, field!=val\n"
        "                           field>N, field>=N, field<N, field<=N\n"
        "                           field~substr, field!~substr, field?\n"
        "                           field=~regex, field!=~regex, field!~=regex\n"
        "      --since TS         Keep records with timestamp >= TS (ISO-8601 or Unix s/ms)\n"
        "      --until TS         Keep records with timestamp <= TS (ISO-8601 or Unix s/ms)\n"
        "      --ts-field NAME    Timestamp field (default: auto ts/timestamp/time/@timestamp)\n"
        "\n"
        "Projection & Slicing:\n"
        "  -f, --fields F1,F2,... Project dotted fields as compact JSON (or CSV/TSV/raw)\n"
        "      --csv              Emit RFC-4180 CSV with header row (requires -f)\n"
        "      --tsv              Emit projected fields as tab-separated values\n"
        "  -r, --raw              Emit projected fields as raw unquoted values\n"
        "      --distinct [FIELD] Order-preserving streaming dedup (or dedup by FIELD)\n"
        "      --head N           Emit only first N matching records\n"
        "      --tail N           Emit only last N matching records (reverse EOF seek on files)\n"
        "      --last-ts          Print last matching record's timestamp (reverse EOF seek; --json for age_s)\n"
        "\n"
        "Aggregation, Schema & Latency Percentiles:\n"
        "  -c, --count            Count matching records (or distinct count with --distinct)\n"
        "      --stats FIELD      Compute count/nulls/missing/sum/min/mean/stddev/p50..max\n"
        "  -g, --group-by FIELD   Group --stats or --count by nested FIELD\n"
        "      --top N            Cap --group-by / --distinct output to top N by count desc\n"
        "      --schema           Infer streaming schema (paths, types, counts, samples)\n"
        "      --json             Emit count/stats/group-by/schema as compact JSON\n"
        "\n"
        "Input:\n"
        "  Transparently decompresses .gz (built-in) and .zst (lazy libzstd) files & stdin.\n"
        "\n"
        "Execution:\n"
        "  -j, --threads N        Worker threads for files >= 4 MiB (0 = auto, 1 = serial)\n"
        "  -V, --version          Show version\n"
        "  -h, --help             Show this help\n",
        fp);
}

static bool parse_u64_arg(const char *s, uint64_t *out) {
    if (s == nullptr || *s == '\0' || *s == '-') return false;
    errno = 0;
    char *ep = nullptr;
    unsigned long long v = strtoull(s, &ep, 10);
    if (errno != 0 || ep == s || *ep != '\0') return false;
    *out = (uint64_t)v;
    return true;
}

static bool add_fields_csv(cjsonl_cfg_t *cfg, const char *csv, char *err, size_t err_cap) {
    if (csv == nullptr || *csv == '\0') {
        snprintf(err, err_cap, "empty --fields argument");
        return false;
    }
    const char *p = csv;
    while (*p != '\0') {
        const char *comma = strchr(p, ',');
        size_t len = (comma != nullptr) ? (size_t)(comma - p) : strlen(p);
        while (len > 0 && (*p == ' ' || *p == '\t')) {
            p++;
            len--;
        }
        while (len > 0 && (p[len - 1u] == ' ' || p[len - 1u] == '\t')) {
            len--;
        }
        if (len == 0) {
            snprintf(err, err_cap, "empty field name in --fields '%s'", csv);
            return false;
        }
        if (cfg->field_count >= CJSONL_MAX_FIELDS) {
            snprintf(err, err_cap, "too many --fields (max %zu)", CJSONL_MAX_FIELDS);
            return false;
        }
        char *copy = ag_arena_strndup(&cfg->plan.arena, p, len);
        if (copy == nullptr) {
            snprintf(err, err_cap, "out of memory");
            return false;
        }
        uint16_t sid = cjsonl_plan_add_path(&cfg->plan, copy, false);
        if (sid == CJSONL_INVALID_SLOT) {
            snprintf(err, err_cap, "invalid field path '%s'", copy);
            return false;
        }
        cfg->field_names[cfg->field_count] = copy;
        cfg->field_slots[cfg->field_count] = sid;
        cfg->field_count++;

        if (comma == nullptr) break;
        p = comma + 1;
    }
    return true;
}

static bool match_opt_val(int argc, char **argv, int *idx, const char *long_name,
                          const char *short_name, const char **val_out) {
    const char *arg = argv[*idx];
    if (long_name != nullptr) {
        size_t llen = strlen(long_name);
        if (strcmp(arg, long_name) == 0) {
            if (*idx + 1 >= argc) {
                fprintf(stderr, "cjsonl: option '%s' requires an argument\n", long_name);
                *val_out = nullptr;
                return true;
            }
            *val_out = argv[++(*idx)];
            return true;
        }
        if (strncmp(arg, long_name, llen) == 0 && arg[llen] == '=') {
            *val_out = arg + llen + 1;
            return true;
        }
    }
    if (short_name != nullptr) {
        size_t slen = strlen(short_name);
        if (strcmp(arg, short_name) == 0) {
            if (*idx + 1 >= argc) {
                fprintf(stderr, "cjsonl: option '%s' requires an argument\n", short_name);
                *val_out = nullptr;
                return true;
            }
            *val_out = argv[++(*idx)];
            return true;
        }
        if (strncmp(arg, short_name, slen) == 0 && arg[slen] != '\0' && slen == 2u) {
            *val_out = arg + slen;
            return true;
        }
    }
    return false;
}

int main(int argc, char **argv) {
    signal(SIGPIPE, SIG_IGN);
    ag_linux_widen_stdout_pipe();

    cjsonl_cfg_t cfg;
    cjsonl_cfg_init(&cfg);

    const char *ts_field_name = nullptr;
    bool explicit_count = false;
    bool schema_mode = false;
    bool last_ts_mode = false;
    bool end_of_opts = false;

    const char **files = (const char **)malloc((size_t)(argc + 1) * sizeof(const char *));
    if (files == nullptr) {
        fprintf(stderr, "cjsonl: out of memory\n");
        cjsonl_cfg_destroy(&cfg);
        return 1;
    }
    size_t file_count = 0;

    char err[256];
    int rc = 0;

    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        if (end_of_opts || arg[0] != '-' || arg[1] == '\0') {
            files[file_count++] = arg;
            continue;
        }
        if (strcmp(arg, "--") == 0) {
            end_of_opts = true;
            continue;
        }
        if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            print_usage(stdout);
            goto cleanup;
        }
        if (strcmp(arg, "-V") == 0 || strcmp(arg, "--version") == 0) {
            printf("cjsonl %s\n", AGENTIC_VERSION);
            goto cleanup;
        }
        if (strcmp(arg, "-c") == 0 || strcmp(arg, "--count") == 0) {
            explicit_count = true;
            continue;
        }
        if (strcmp(arg, "--json") == 0) {
            cfg.json_output = true;
            continue;
        }
        if (strcmp(arg, "--tsv") == 0) {
            cfg.out_fmt = CJSONL_OUT_TSV;
            continue;
        }
        if (strcmp(arg, "--csv") == 0) {
            cfg.out_fmt = CJSONL_OUT_CSV;
            continue;
        }
        if (strcmp(arg, "-r") == 0 || strcmp(arg, "--raw") == 0) {
            cfg.out_fmt = CJSONL_OUT_RAW;
            continue;
        }
        if (strcmp(arg, "--schema") == 0) {
            schema_mode = true;
            continue;
        }
        if (strcmp(arg, "--last-ts") == 0) {
            last_ts_mode = true;
            continue;
        }
        if (strcmp(arg, "--distinct") == 0) {
            cfg.distinct_mode = true;
            if (i + 1 < argc && argv[i + 1][0] != '-' && access(argv[i + 1], F_OK) != 0) {
                cfg.distinct_field = argv[++i];
            }
            continue;
        }
        if (strncmp(arg, "--distinct=", 11) == 0) {
            cfg.distinct_mode = true;
            if (arg[11] != '\0') {
                cfg.distinct_field = arg + 11;
            }
            continue;
        }

        const char *val = nullptr;
        if (match_opt_val(argc, argv, &i, "--where", "-w", &val)) {
            if (val == nullptr) {
                rc = 2;
                goto cleanup;
            }
            if (!cjsonl_parse_pred(&cfg, val, err, sizeof(err))) {
                fprintf(stderr, "cjsonl: %s\n", err);
                rc = 2;
                goto cleanup;
            }
            continue;
        }
        if (match_opt_val(argc, argv, &i, "--since", nullptr, &val)) {
            if (val == nullptr) {
                rc = 2;
                goto cleanup;
            }
            if (!cjsonl_parse_ts_ns(val, strlen(val), &cfg.since_ns)) {
                fprintf(stderr, "cjsonl: invalid --since timestamp '%s'\n", val);
                rc = 2;
                goto cleanup;
            }
            cfg.has_since = true;
            continue;
        }
        if (match_opt_val(argc, argv, &i, "--until", nullptr, &val)) {
            if (val == nullptr) {
                rc = 2;
                goto cleanup;
            }
            if (!cjsonl_parse_ts_ns(val, strlen(val), &cfg.until_ns)) {
                fprintf(stderr, "cjsonl: invalid --until timestamp '%s'\n", val);
                rc = 2;
                goto cleanup;
            }
            cfg.has_until = true;
            continue;
        }
        if (match_opt_val(argc, argv, &i, "--ts-field", nullptr, &val)) {
            if (val == nullptr || *val == '\0') {
                fprintf(stderr, "cjsonl: invalid --ts-field\n");
                rc = 2;
                goto cleanup;
            }
            ts_field_name = val;
            continue;
        }
        if (match_opt_val(argc, argv, &i, "--fields", "-f", &val)) {
            if (val == nullptr) {
                rc = 2;
                goto cleanup;
            }
            if (!add_fields_csv(&cfg, val, err, sizeof(err))) {
                fprintf(stderr, "cjsonl: %s\n", err);
                rc = 2;
                goto cleanup;
            }
            continue;
        }
        if (match_opt_val(argc, argv, &i, "--head", nullptr, &val)) {
            if (val == nullptr || !parse_u64_arg(val, &cfg.head_n)) {
                fprintf(stderr, "cjsonl: invalid --head value '%s'\n", val ? val : "");
                rc = 2;
                goto cleanup;
            }
            cfg.has_head = true;
            continue;
        }
        if (match_opt_val(argc, argv, &i, "--tail", nullptr, &val)) {
            if (val == nullptr || !parse_u64_arg(val, &cfg.tail_n)) {
                fprintf(stderr, "cjsonl: invalid --tail value '%s'\n", val ? val : "");
                rc = 2;
                goto cleanup;
            }
            cfg.has_tail = true;
            continue;
        }
        if (match_opt_val(argc, argv, &i, "--stats", nullptr, &val)) {
            if (val == nullptr || *val == '\0') {
                fprintf(stderr, "cjsonl: invalid --stats field\n");
                rc = 2;
                goto cleanup;
            }
            cfg.stats_field = val;
            continue;
        }
        if (match_opt_val(argc, argv, &i, "--group-by", "-g", &val)) {
            if (val == nullptr || *val == '\0') {
                fprintf(stderr, "cjsonl: invalid --group-by field\n");
                rc = 2;
                goto cleanup;
            }
            cfg.group_field = val;
            continue;
        }
        if (match_opt_val(argc, argv, &i, "--top", nullptr, &val)) {
            if (val == nullptr || !parse_u64_arg(val, &cfg.top_n)) {
                fprintf(stderr, "cjsonl: invalid --top value '%s'\n", val ? val : "");
                rc = 2;
                goto cleanup;
            }
            cfg.has_top = true;
            continue;
        }
        if (match_opt_val(argc, argv, &i, "--threads", "-j", &val)) {
            uint64_t tn = 0;
            if (val == nullptr || !parse_u64_arg(val, &tn)) {
                fprintf(stderr, "cjsonl: invalid --threads value '%s'\n", val ? val : "");
                rc = 2;
                goto cleanup;
            }
            cfg.threads = (size_t)tn;
            continue;
        }

        fprintf(stderr, "cjsonl: unknown option '%s' (try --help)\n", arg);
        rc = 2;
        goto cleanup;
    }

    // Finalize mode & plan registrations
    if (cfg.out_fmt == CJSONL_OUT_CSV && cfg.field_count == 0) {
        fprintf(stderr, "cjsonl: --csv requires -f/--fields\n");
        rc = 2;
        goto cleanup;
    }

    if (last_ts_mode) {
        cfg.mode = CJSONL_MODE_LAST_TS;
    } else if (schema_mode) {
        cfg.mode = CJSONL_MODE_SCHEMA;
    } else if (cfg.stats_field != nullptr) {
        cfg.mode = CJSONL_MODE_STATS;
        cfg.stats_slot = cjsonl_plan_add_path(&cfg.plan, cfg.stats_field, false);
        if (cfg.stats_slot == CJSONL_INVALID_SLOT) {
            fprintf(stderr, "cjsonl: invalid --stats field '%s'\n", cfg.stats_field);
            rc = 2;
            goto cleanup;
        }
    } else if (explicit_count || cfg.group_field != nullptr ||
               (cfg.distinct_mode && cfg.has_top)) {
        cfg.mode = CJSONL_MODE_COUNT;
    } else {
        cfg.mode = CJSONL_MODE_SLICE;
    }

    if (cfg.group_field != nullptr) {
        cfg.group_slot = cjsonl_plan_add_path(&cfg.plan, cfg.group_field, false);
        if (cfg.group_slot == CJSONL_INVALID_SLOT) {
            fprintf(stderr, "cjsonl: invalid --group-by field '%s'\n", cfg.group_field);
            rc = 2;
            goto cleanup;
        }
    }

    if (cfg.distinct_field != nullptr) {
        cfg.distinct_slot = cjsonl_plan_add_path(&cfg.plan, cfg.distinct_field, false);
        if (cfg.distinct_slot == CJSONL_INVALID_SLOT) {
            fprintf(stderr, "cjsonl: invalid --distinct field '%s'\n", cfg.distinct_field);
            rc = 2;
            goto cleanup;
        }
    }

    if (cfg.has_since || cfg.has_until || cfg.mode == CJSONL_MODE_LAST_TS) {
        if (ts_field_name != nullptr) {
            cfg.ts_slot = cjsonl_plan_add_path(&cfg.plan, ts_field_name, false);
            if (cfg.ts_slot == CJSONL_INVALID_SLOT) {
                fprintf(stderr, "cjsonl: invalid --ts-field '%s'\n", ts_field_name);
                rc = 2;
                goto cleanup;
            }
        } else {
            if (!cjsonl_plan_enable_auto_ts(&cfg.plan)) {
                fprintf(stderr, "cjsonl: failed to configure timestamp fields\n");
                rc = 2;
                goto cleanup;
            }
        }
    }

    rc = cjsonl_run(&cfg, files, file_count, STDOUT_FILENO);

cleanup:
    free(files);
    cjsonl_cfg_destroy(&cfg);
    return rc;
}
