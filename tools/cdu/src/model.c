#include "model.h"

#include <inttypes.h>
#include <stdio.h>
#include <time.h>

// ---------------------------------------------------------------------------
// Saturating arithmetic helpers
// ---------------------------------------------------------------------------

CDU_INLINE uint64_t sat_add_u64(uint64_t a, uint64_t b) {
    uint64_t r = 0;
    return ckd_add(&r, a, b) ? UINT64_MAX : r;
}

CDU_INLINE uint64_t sat_sub_u64(uint64_t a, uint64_t b) {
    return a >= b ? (a - b) : 0ULL;
}

// ---------------------------------------------------------------------------
// Forest lifecycle & construction
// ---------------------------------------------------------------------------

void cdu_forest_init(cdu_forest_t *f) {
    if (f == nullptr) {
        return;
    }
    *f = (cdu_forest_t){0};
}

void cdu_forest_destroy(cdu_forest_t *f) {
    if (f == nullptr) {
        return;
    }
    free(f->nodes);
    free(f->names);
    free(f->roots);
    if (f->pre_exts != nullptr) {
        for (size_t i = 0; i < f->pre_ext_count; ++i) {
            free(f->pre_exts[i].ext);
        }
        free(f->pre_exts);
    }
    *f = (cdu_forest_t){0};
}

void cdu_sum_result_destroy(cdu_sum_result_t *res) {
    if (res == nullptr) {
        return;
    }
    for (size_t i = 0; i < res->root_count; ++i) {
        free(res->roots[i].path);
    }
    free(res->roots);
    *res = (cdu_sum_result_t){0};
}

uint32_t cdu_forest_add_node(cdu_forest_t *f, uint32_t parent, const char *name, size_t name_len,
                             cdu_node_kind_t kind) {
    if (f == nullptr || f->node_count >= UINT32_MAX - 1) {
        return CDU_NO_NODE;
    }
    if (name_len > UINT32_MAX || f->names_len > UINT32_MAX) {
        return CDU_NO_NODE;
    }

    // Reserve node slot
    if (f->node_count == f->node_cap) {
        uint32_t new_cap = f->node_cap == 0
                               ? 256u
                               : (f->node_cap <= (UINT32_MAX - 1) / 2 ? f->node_cap * 2
                                                                      : (UINT32_MAX - 1));
        size_t alloc_bytes = 0;
        if (ckd_mul(&alloc_bytes, (size_t)new_cap, sizeof(cdu_node_t))) {
            return CDU_NO_NODE;
        }
        cdu_node_t *new_nodes = realloc(f->nodes, alloc_bytes);
        if (new_nodes == nullptr) {
            return CDU_NO_NODE;
        }
        f->nodes = new_nodes;
        f->node_cap = new_cap;
    }

    // Reserve name bytes (+1 for NUL terminator); name_off is uint32_t (4 GiB arena ceiling)
    size_t need_names = 0;
    if (ckd_add(&need_names, f->names_len, name_len) ||
        ckd_add(&need_names, need_names, (size_t)1) || need_names > (size_t)UINT32_MAX) {
        return CDU_NO_NODE;
    }
    if (need_names > f->names_cap) {
        size_t new_cap = f->names_cap > 0 ? f->names_cap : 4096;
        while (new_cap < need_names) {
            size_t doubled = 0;
            if (ckd_mul(&doubled, new_cap, (size_t)2)) {
                new_cap = need_names;
                break;
            }
            new_cap = doubled;
        }
        char *new_names = realloc(f->names, new_cap);
        if (new_names == nullptr) {
            return CDU_NO_NODE;
        }
        f->names = new_names;
        f->names_cap = new_cap;
    }

    uint32_t name_off = (uint32_t)f->names_len;
    if (name_len > 0 && name != nullptr) {
        memcpy(f->names + name_off, name, name_len);
    }
    f->names[name_off + name_len] = '\0';
    f->names_len = need_names;

    uint32_t idx = f->node_count++;
    cdu_node_t *n = &f->nodes[idx];
    *n = (cdu_node_t){0};
    n->parent = parent;
    n->first_child = CDU_NO_NODE;
    n->next_sibling = CDU_NO_NODE;
    n->name_off = name_off;
    n->name_len = (uint32_t)name_len;
    n->kind = kind;

    if (parent != CDU_NO_NODE && parent < idx) {
        cdu_node_t *pn = &f->nodes[parent];
        n->depth = pn->depth + 1;
        n->next_sibling = pn->first_child;
        pn->first_child = idx;
    } else {
        n->parent = CDU_NO_NODE;
        n->depth = 0;
        n->flags = CDU_NF_ROOT;
    }

    return idx;
}

bool cdu_forest_add_root(cdu_forest_t *f, uint32_t root_idx) {
    if (f == nullptr || root_idx >= f->node_count) {
        return false;
    }
    if (f->root_count == f->root_cap) {
        uint32_t new_cap = f->root_cap == 0 ? 4u : f->root_cap * 2;
        size_t alloc_bytes = 0;
        if (new_cap < f->root_cap || ckd_mul(&alloc_bytes, (size_t)new_cap, sizeof(uint32_t))) {
            return false;
        }
        uint32_t *new_roots = realloc(f->roots, alloc_bytes);
        if (new_roots == nullptr) {
            return false;
        }
        f->roots = new_roots;
        f->root_cap = new_cap;
    }
    f->roots[f->root_count++] = root_idx;
    f->nodes[root_idx].flags |= CDU_NF_ROOT;
    return true;
}

void cdu_forest_build_path(const cdu_forest_t *f, uint32_t idx, cdu_buf_t *out) {
    if (out == nullptr) {
        return;
    }
    out->len = 0;
    if (out->data != nullptr) {
        out->data[0] = '\0';
    }
    if (f == nullptr || idx >= f->node_count) {
        return;
    }

    const cdu_node_t *target = &f->nodes[idx];
    if (target->parent == CDU_NO_NODE) {
        (void)cdu_buf_append(out, f->names + target->name_off, target->name_len);
        return;
    }

    // Collect ancestor chain in stack buffer; spill to heap if deeper than 128 levels.
    constexpr size_t STACK_CAP = 128;
    uint32_t stack_chain[STACK_CAP];
    size_t stack_len = 0;

    uint32_t *heap_chain = nullptr;
    size_t heap_len = 0;
    size_t heap_cap = 0;

    uint32_t cur = idx;
    while (cur != CDU_NO_NODE && cur < f->node_count) {
        if (stack_len < STACK_CAP) {
            stack_chain[stack_len++] = cur;
        } else {
            if (heap_len == heap_cap) {
                size_t new_cap = heap_cap == 0 ? 256 : heap_cap * 2;
                size_t bytes = 0;
                if (ckd_mul(&bytes, new_cap, sizeof(uint32_t))) {
                    free(heap_chain);
                    return;
                }
                uint32_t *p = realloc(heap_chain, bytes);
                if (p == nullptr) {
                    free(heap_chain);
                    return;
                }
                heap_chain = p;
                heap_cap = new_cap;
            }
            heap_chain[heap_len++] = cur;
        }
        cur = f->nodes[cur].parent;
    }

    bool first = true;
    for (size_t k = heap_len; k > 0; --k) {
        const cdu_node_t *n = &f->nodes[heap_chain[k - 1]];
        if (!first && out->len > 0 && out->data[out->len - 1] != '/') {
            (void)cdu_buf_append_ch(out, '/');
        }
        (void)cdu_buf_append(out, f->names + n->name_off, n->name_len);
        first = false;
    }
    for (size_t k = stack_len; k > 0; --k) {
        const cdu_node_t *n = &f->nodes[stack_chain[k - 1]];
        if (!first && out->len > 0 && out->data[out->len - 1] != '/') {
            (void)cdu_buf_append_ch(out, '/');
        }
        (void)cdu_buf_append(out, f->names + n->name_off, n->name_len);
        first = false;
    }

    free(heap_chain);
}

// ---------------------------------------------------------------------------
// Deterministic child sorting (portable introsort, zero qsort_r portability traps)
// ---------------------------------------------------------------------------

CDU_INLINE int cmp_node_name(const cdu_forest_t *f, uint32_t a, uint32_t b) {
    const cdu_node_t *na = &f->nodes[a];
    const cdu_node_t *nb = &f->nodes[b];
    size_t min_len = na->name_len < nb->name_len ? na->name_len : nb->name_len;
    if (min_len > 0) {
        int c = memcmp(f->names + na->name_off, f->names + nb->name_off, min_len);
        if (c != 0) {
            return c;
        }
    }
    if (na->name_len != nb->name_len) {
        return na->name_len < nb->name_len ? -1 : 1;
    }
    return a < b ? -1 : (a > b ? 1 : 0);
}

static void insertion_sort_nodes(const cdu_forest_t *f, uint32_t *arr, size_t n) {
    for (size_t i = 1; i < n; ++i) {
        uint32_t key = arr[i];
        size_t j = i;
        while (j > 0 && cmp_node_name(f, key, arr[j - 1]) < 0) {
            arr[j] = arr[j - 1];
            j--;
        }
        arr[j] = key;
    }
}

static void sift_down_nodes(const cdu_forest_t *f, uint32_t *arr, size_t start, size_t end) {
    size_t root = start;
    while (root * 2 + 1 < end) {
        size_t child = root * 2 + 1;
        size_t swap_idx = root;
        if (cmp_node_name(f, arr[swap_idx], arr[child]) < 0) {
            swap_idx = child;
        }
        if (child + 1 < end && cmp_node_name(f, arr[swap_idx], arr[child + 1]) < 0) {
            swap_idx = child + 1;
        }
        if (swap_idx == root) {
            return;
        }
        uint32_t tmp = arr[root];
        arr[root] = arr[swap_idx];
        arr[swap_idx] = tmp;
        root = swap_idx;
    }
}

static void heap_sort_nodes(const cdu_forest_t *f, uint32_t *arr, size_t n) {
    for (size_t i = n / 2; i > 0; --i) {
        sift_down_nodes(f, arr, i - 1, n);
    }
    for (size_t end = n; end > 1; --end) {
        uint32_t tmp = arr[0];
        arr[0] = arr[end - 1];
        arr[end - 1] = tmp;
        sift_down_nodes(f, arr, 0, end - 1);
    }
}

typedef struct {
    size_t lo;
    size_t hi;
    unsigned int depth_limit;
} sort_range_t;

static void sort_children_by_name(const cdu_forest_t *f, uint32_t *arr, size_t n) {
    if (n <= 16) {
        insertion_sort_nodes(f, arr, n);
        return;
    }

    unsigned int max_depth = 0;
    for (size_t v = n; v > 1; v >>= 1) {
        max_depth += 2;
    }

    sort_range_t stack[128];
    size_t sp = 0;
    stack[sp++] = (sort_range_t){.lo = 0, .hi = n, .depth_limit = max_depth};

    while (sp > 0) {
        sort_range_t cur = stack[--sp];
        size_t len = cur.hi - cur.lo;
        if (len <= 16) {
            insertion_sort_nodes(f, arr + cur.lo, len);
            continue;
        }
        if (cur.depth_limit == 0 || sp + 2 >= 128) {
            heap_sort_nodes(f, arr + cur.lo, len);
            continue;
        }

        // Median-of-three pivot
        size_t mid = cur.lo + len / 2;
        size_t last = cur.hi - 1;
        if (cmp_node_name(f, arr[mid], arr[cur.lo]) < 0) {
            uint32_t t = arr[mid];
            arr[mid] = arr[cur.lo];
            arr[cur.lo] = t;
        }
        if (cmp_node_name(f, arr[last], arr[cur.lo]) < 0) {
            uint32_t t = arr[last];
            arr[last] = arr[cur.lo];
            arr[cur.lo] = t;
        }
        if (cmp_node_name(f, arr[last], arr[mid]) < 0) {
            uint32_t t = arr[last];
            arr[last] = arr[mid];
            arr[mid] = t;
        }
        uint32_t pivot = arr[mid];

        // Hoare partition
        size_t i = cur.lo;
        size_t j = cur.hi;
        for (;;) {
            while (cmp_node_name(f, arr[i], pivot) < 0) {
                i++;
            }
            do {
                j--;
            } while (cmp_node_name(f, arr[j], pivot) > 0);
            if (i >= j) {
                break;
            }
            uint32_t t = arr[i];
            arr[i] = arr[j];
            arr[j] = t;
            i++;
        }

        size_t split = j + 1;
        size_t left_len = split - cur.lo;
        size_t right_len = cur.hi - split;
        unsigned int next_depth = cur.depth_limit - 1;

        // Push larger partition first so stack depth stays O(log n)
        if (left_len >= right_len) {
            if (left_len > 1) {
                stack[sp++] = (sort_range_t){.lo = cur.lo, .hi = split, .depth_limit = next_depth};
            }
            if (right_len > 1) {
                stack[sp++] = (sort_range_t){.lo = split, .hi = cur.hi, .depth_limit = next_depth};
            }
        } else {
            if (right_len > 1) {
                stack[sp++] = (sort_range_t){.lo = split, .hi = cur.hi, .depth_limit = next_depth};
            }
            if (left_len > 1) {
                stack[sp++] = (sort_range_t){.lo = cur.lo, .hi = split, .depth_limit = next_depth};
            }
        }
    }
}

// ---------------------------------------------------------------------------
// LCA hardlink deduplication & iterative bottom-up rollup
// ---------------------------------------------------------------------------

typedef struct {
    uint64_t dev;
    uint64_t ino;
    uint32_t first_node; // CDU_NO_NODE if empty
    uint32_t lca_dir;    // CDU_NO_NODE if single occurrence in first_node's root
} cdu_hl_slot_t;

typedef struct {
    uint32_t node;
    uint32_t next_child;
} cdu_dfs_frame_t;

static uint32_t cdu_lca_node(const cdu_forest_t *f, uint32_t a, uint32_t b) {
    if (a == b) {
        return a;
    }
    uint32_t da = f->nodes[a].depth;
    uint32_t db = f->nodes[b].depth;
    while (da > db && a != CDU_NO_NODE) {
        a = f->nodes[a].parent;
        da--;
    }
    while (db > da && b != CDU_NO_NODE) {
        b = f->nodes[b].parent;
        db--;
    }
    while (a != b && a != CDU_NO_NODE && b != CDU_NO_NODE) {
        a = f->nodes[a].parent;
        b = f->nodes[b].parent;
    }
    return a;
}

static size_t next_pow2_min16(size_t v) {
    size_t p = 16;
    while (p < v && p <= (SIZE_MAX >> 1)) {
        p <<= 1;
    }
    return p;
}

void cdu_forest_finalize(cdu_forest_t *f, bool count_links) {
    if (f == nullptr || f->node_count == 0) {
        return;
    }

    // 1. Sort every directory's children deterministically by raw name bytes.
    uint32_t *kids = nullptr;
    size_t kids_cap = 0;

    for (uint32_t u = 0; u < f->node_count; ++u) {
        uint32_t c = f->nodes[u].first_child;
        if (c == CDU_NO_NODE || f->nodes[c].next_sibling == CDU_NO_NODE) {
            continue;
        }
        size_t cnt = 0;
        for (uint32_t cur = c; cur != CDU_NO_NODE; cur = f->nodes[cur].next_sibling) {
            cnt++;
        }
        if (cnt > kids_cap) {
            size_t new_cap = kids_cap > 0 ? kids_cap : 64;
            while (new_cap < cnt) {
                if (ckd_mul(&new_cap, new_cap, (size_t)2)) {
                    new_cap = cnt;
                    break;
                }
            }
            size_t bytes = 0;
            if (ckd_mul(&bytes, new_cap, sizeof(uint32_t))) {
                free(kids);
                return;
            }
            uint32_t *p = realloc(kids, bytes);
            if (p == nullptr) {
                free(kids);
                return;
            }
            kids = p;
            kids_cap = new_cap;
        }
        size_t idx = 0;
        for (uint32_t cur = c; cur != CDU_NO_NODE; cur = f->nodes[cur].next_sibling) {
            kids[idx++] = cur;
        }
        sort_children_by_name(f, kids, cnt);
        f->nodes[u].first_child = kids[0];
        for (size_t i = 0; i + 1 < cnt; ++i) {
            f->nodes[kids[i]].next_sibling = kids[i + 1];
        }
        f->nodes[kids[cnt - 1]].next_sibling = CDU_NO_NODE;
    }
    free(kids);
    kids = nullptr;

    // Determine roots list (use f->roots if populated; otherwise discover parent==CDU_NO_NODE).
    const uint32_t *roots_ptr = f->roots;
    uint32_t roots_cnt = f->root_count;
    uint32_t *tmp_roots = nullptr;

    if (roots_cnt == 0) {
        size_t tr_cap = 4;
        tmp_roots = malloc(tr_cap * sizeof(uint32_t));
        if (tmp_roots == nullptr) {
            return;
        }
        for (uint32_t u = 0; u < f->node_count; ++u) {
            if (f->nodes[u].parent == CDU_NO_NODE) {
                if (roots_cnt == tr_cap) {
                    size_t new_cap = tr_cap * 2;
                    size_t bytes = 0;
                    if (ckd_mul(&bytes, new_cap, sizeof(uint32_t))) {
                        free(tmp_roots);
                        return;
                    }
                    uint32_t *p = realloc(tmp_roots, bytes);
                    if (p == nullptr) {
                        free(tmp_roots);
                        return;
                    }
                    tmp_roots = p;
                    tr_cap = new_cap;
                }
                tmp_roots[roots_cnt++] = u;
            }
        }
        roots_ptr = tmp_roots;
    }

    // 2. Build deterministic iterative DFS pre-order array (safe for 10,000+ deep trees).
    uint32_t *dfs_order = malloc((size_t)f->node_count * sizeof(uint32_t));
    uint32_t *root_of = (roots_cnt > 1u) ? malloc((size_t)f->node_count * sizeof(uint32_t)) : nullptr;
    size_t stack_cap = 256;
    cdu_dfs_frame_t *stack = malloc(stack_cap * sizeof(cdu_dfs_frame_t));
    if (dfs_order == nullptr || (roots_cnt > 1u && root_of == nullptr) || stack == nullptr) {
        free(tmp_roots);
        free(dfs_order);
        free(root_of);
        free(stack);
        return;
    }

    uint32_t visited = 0;
    size_t dedup_candidates = 0;
    bool fast_hl_only = f->trust_hardlink_flag && (roots_cnt == 1u);

    for (uint32_t r_idx = 0; r_idx < roots_cnt; ++r_idx) {
        uint32_t r = roots_ptr[r_idx];
        if (r >= f->node_count || visited >= f->node_count) {
            continue;
        }
        f->nodes[r].depth = 0;
        if (root_of != nullptr) {
            root_of[r] = r_idx;
        }
        dfs_order[visited++] = r;
        if ((f->nodes[r].flags & CDU_NF_EXCLUDED) == 0 && f->nodes[r].ino != 0 &&
            (!fast_hl_only || (f->nodes[r].flags & CDU_NF_HARDLINK) != 0)) {
            dedup_candidates++;
        }

        size_t sp = 0;
        if (f->nodes[r].first_child != CDU_NO_NODE) {
            stack[sp++] = (cdu_dfs_frame_t){.node = r, .next_child = f->nodes[r].first_child};
        }

        while (sp > 0) {
            cdu_dfs_frame_t *fr = &stack[sp - 1];
            uint32_t c = fr->next_child;
            if (c == CDU_NO_NODE) {
                sp--;
                continue;
            }
            fr->next_child = f->nodes[c].next_sibling;
            if (c >= f->node_count || visited >= f->node_count) {
                continue;
            }
            f->nodes[c].depth = f->nodes[fr->node].depth + 1;
            if (root_of != nullptr) {
                root_of[c] = r_idx;
            }
            dfs_order[visited++] = c;
            if ((f->nodes[c].flags & CDU_NF_EXCLUDED) == 0 && f->nodes[c].ino != 0 &&
                (!fast_hl_only || (f->nodes[c].flags & CDU_NF_HARDLINK) != 0)) {
                dedup_candidates++;
            }

            if (f->nodes[c].first_child != CDU_NO_NODE) {
                if (sp == stack_cap) {
                    size_t new_cap = stack_cap * 2;
                    size_t bytes = 0;
                    if (ckd_mul(&bytes, new_cap, sizeof(cdu_dfs_frame_t))) {
                        goto cleanup;
                    }
                    cdu_dfs_frame_t *ns = realloc(stack, bytes);
                    if (ns == nullptr) {
                        goto cleanup;
                    }
                    stack = ns;
                    stack_cap = new_cap;
                }
                stack[sp++] = (cdu_dfs_frame_t){.node = c, .next_child = f->nodes[c].first_child};
            }
        }
    }

    free(stack);
    stack = nullptr;

    // Reset rolled-up fields on all reachable nodes (preserving pre-seeded collapsed totals).
    for (uint32_t i = 0; i < visited; ++i) {
        cdu_node_t *n = &f->nodes[dfs_order[i]];
        if ((n->flags & CDU_NF_SEEDED) == 0) {
            n->sub_disk_bytes = 0;
            n->sub_apparent_bytes = 0;
            n->sub_files = 0;
            n->sub_dirs = 0;
            n->sub_inodes = 0;
            n->sub_mtime = (n->flags & CDU_NF_EXCLUDED) ? 0 : n->mtime;
        }
        n->flags &= (uint8_t)~CDU_NF_DUP_ZERO;
    }

    // 3. Hardlink & cross-operand (dev, ino) deduplication in deterministic DFS order.
    cdu_hl_slot_t *ht = nullptr;
    size_t ht_mask = 0;
    size_t *multi_slots = nullptr;
    size_t multi_len = 0;
    size_t multi_cap = 0;

    if (!count_links && dedup_candidates > 0) {
        size_t target_cap = dedup_candidates + (dedup_candidates / 2) + 8;
        size_t ht_cap = next_pow2_min16(target_cap);
        size_t ht_bytes = 0;
        if (ckd_mul(&ht_bytes, ht_cap, sizeof(cdu_hl_slot_t))) {
            goto cleanup;
        }
        ht = malloc(ht_bytes);
        if (ht == nullptr) {
            goto cleanup;
        }
        for (size_t s = 0; s < ht_cap; ++s) {
            ht[s].first_node = CDU_NO_NODE;
            ht[s].lca_dir = CDU_NO_NODE;
        }
        ht_mask = ht_cap - 1;

        for (uint32_t i = 0; i < visited; ++i) {
            uint32_t u = dfs_order[i];
            cdu_node_t *n = &f->nodes[u];
            if ((n->flags & CDU_NF_EXCLUDED) != 0 || n->ino == 0) {
                continue;
            }
            if (fast_hl_only && (n->flags & CDU_NF_HARDLINK) == 0) {
                continue;
            }
            uint64_t dev = n->dev;
            uint64_t ino = n->ino;
            size_t slot = (size_t)(cdu_hash_dev_ino(dev, ino) & ht_mask);

            for (;;) {
                cdu_hl_slot_t *e = &ht[slot];
                if (e->first_node == CDU_NO_NODE) {
                    e->dev = dev;
                    e->ino = ino;
                    e->first_node = u;
                    e->lca_dir = CDU_NO_NODE;
                    break;
                }
                if (e->dev == dev && e->ino == ino) {
                    // Duplicate occurrence of (dev, ino): mark CDU_NF_DUP_ZERO while keeping
                    // own disk_bytes/apparent_bytes intact for ncdu -o export & TUI handoff.
                    uint32_t first = e->first_node;
                    n->flags |= CDU_NF_DUP_ZERO;

                    // Same-root duplicate: update LCA so bytes are charged once at the LCA of all
                    // occurrences in that root (sibling subtrees are not arbitrarily charged).
                    // Cross-root duplicate: earlier root already paid for this inode.
                    if (root_of == nullptr || root_of[first] == root_of[u]) {
                        uint32_t p_first = f->nodes[first].parent != CDU_NO_NODE
                                               ? f->nodes[first].parent
                                               : first;
                        uint32_t p_u = n->parent != CDU_NO_NODE ? n->parent : u;
                        if (e->lca_dir == CDU_NO_NODE) {
                            e->lca_dir = cdu_lca_node(f, p_first, p_u);
                            if (multi_len == multi_cap) {
                                size_t new_cap = multi_cap == 0 ? 64 : multi_cap * 2;
                                size_t bytes = 0;
                                if (ckd_mul(&bytes, new_cap, sizeof(size_t))) {
                                    goto cleanup_ht;
                                }
                                size_t *p = realloc(multi_slots, bytes);
                                if (p == nullptr) {
                                    goto cleanup_ht;
                                }
                                multi_slots = p;
                                multi_cap = new_cap;
                            }
                            multi_slots[multi_len++] = slot;
                        } else {
                            e->lca_dir = cdu_lca_node(f, e->lca_dir, p_u);
                        }
                    }
                    break;
                }
                slot = (slot + 1) & ht_mask;
            }
        }
    }

    // 4. Iterative bottom-up post-order rollup (reverse DFS pre-order visits every child before parent).
    for (uint32_t rev = visited; rev > 0; --rev) {
        uint32_t u = dfs_order[rev - 1];
        cdu_node_t *n = &f->nodes[u];
        if ((n->flags & CDU_NF_EXCLUDED) != 0) {
            continue;
        }
        if (n->kind == CDU_NODE_DIR) {
            bool dup_dir = (n->flags & CDU_NF_DUP_ZERO) != 0;
            uint64_t sd = dup_dir ? 0ULL : n->disk_bytes;
            uint64_t sa = dup_dir ? 0ULL : n->apparent_bytes;
            uint64_t sf = 0;
            uint64_t sdir = 0;
            uint64_t sino = dup_dir ? 0ULL : 1ULL;
            int64_t smt = n->mtime;

            if ((n->flags & CDU_NF_SEEDED) != 0) {
                sd = sat_add_u64(sd, n->sub_disk_bytes);
                sa = sat_add_u64(sa, n->sub_apparent_bytes);
                sf = n->sub_files;
                sdir = n->sub_dirs;
                sino = sat_add_u64(sino, n->sub_inodes);
                if (n->sub_mtime > smt) {
                    smt = n->sub_mtime;
                }
                n->flags &= (uint8_t)~CDU_NF_SEEDED;
            }

            for (uint32_t c = n->first_child; c != CDU_NO_NODE; c = f->nodes[c].next_sibling) {
                const cdu_node_t *cn = &f->nodes[c];
                if ((cn->flags & CDU_NF_EXCLUDED) != 0) {
                    continue;
                }
                sd = sat_add_u64(sd, cn->sub_disk_bytes);
                sa = sat_add_u64(sa, cn->sub_apparent_bytes);
                sf = sat_add_u64(sf, cn->sub_files);
                sdir = sat_add_u64(sdir, cn->sub_dirs);
                if (cn->kind == CDU_NODE_DIR) {
                    sdir = sat_add_u64(sdir, 1ULL);
                }
                sino = sat_add_u64(sino, cn->sub_inodes);
                if (cn->sub_mtime > smt) {
                    smt = cn->sub_mtime;
                }
            }

            n->sub_disk_bytes = sd;
            n->sub_apparent_bytes = sa;
            n->sub_files = sf;
            n->sub_dirs = sdir;
            n->sub_inodes = sino;
            n->sub_mtime = smt;
        } else {
            bool dup = (n->flags & CDU_NF_DUP_ZERO) != 0;
            n->sub_disk_bytes = dup ? 0ULL : n->disk_bytes;
            n->sub_apparent_bytes = dup ? 0ULL : n->apparent_bytes;
            n->sub_files = 1ULL;
            n->sub_dirs = 0ULL;
            n->sub_inodes = dup ? 0ULL : 1ULL;
            n->sub_mtime = n->mtime;
        }
    }

    // 5. Relocate multi-link subtree byte charges from first_node's ancestors up to LCA.
    // first_node itself keeps its own bytes (for file listings), while directories strictly
    // below LCA do not get arbitrarily credited for a shared hardlink.
    for (size_t m = 0; m < multi_len; ++m) {
        const cdu_hl_slot_t *e = &ht[multi_slots[m]];
        uint32_t first = e->first_node;
        uint32_t lca = e->lca_dir;
        uint64_t d = f->nodes[first].disk_bytes;
        uint64_t a = f->nodes[first].apparent_bytes;
        uint32_t p = f->nodes[first].parent;
        while (p != CDU_NO_NODE && p != lca) {
            f->nodes[p].sub_disk_bytes = sat_sub_u64(f->nodes[p].sub_disk_bytes, d);
            f->nodes[p].sub_apparent_bytes = sat_sub_u64(f->nodes[p].sub_apparent_bytes, a);
            p = f->nodes[p].parent;
        }
    }

cleanup_ht:
    free(multi_slots);
    free(ht);
cleanup:
    free(stack);
    free(root_of);
    free(dfs_order);
    free(tmp_roots);
}

void cdu_forest_remove_node(cdu_forest_t *f, uint32_t target) {
    if (f == nullptr || target >= f->node_count) {
        return;
    }
    cdu_node_t *tn = &f->nodes[target];
    if ((tn->flags & CDU_NF_EXCLUDED) != 0) {
        return;
    }
    uint32_t parent = tn->parent;
    if (parent != CDU_NO_NODE && parent < f->node_count) {
        // Unlink from parent's sibling list
        uint32_t *link_ptr = &f->nodes[parent].first_child;
        while (*link_ptr != CDU_NO_NODE) {
            if (*link_ptr == target) {
                *link_ptr = tn->next_sibling;
                break;
            }
            link_ptr = &f->nodes[*link_ptr].next_sibling;
        }
    }
    tn->next_sibling = CDU_NO_NODE;

    bool target_is_dir = (tn->kind == CDU_NODE_DIR);
    bool target_counted_file =
        !target_is_dir && (tn->flags & CDU_NF_DUP_ZERO) == 0 && tn->ino != 0;
    uint64_t target_dev = tn->dev;
    uint64_t target_ino = tn->ino;

    uint64_t rm_disk = target_is_dir
                           ? tn->sub_disk_bytes
                           : ((tn->flags & CDU_NF_DUP_ZERO) ? 0ULL : tn->disk_bytes);
    uint64_t rm_app = target_is_dir
                          ? tn->sub_apparent_bytes
                          : ((tn->flags & CDU_NF_DUP_ZERO) ? 0ULL : tn->apparent_bytes);
    uint64_t rm_files = target_is_dir ? tn->sub_files : 1ULL;
    uint64_t rm_dirs = target_is_dir ? (tn->sub_dirs + 1ULL) : 0ULL;

    // Subtract totals up the ancestor chain
    for (uint32_t p = parent; p != CDU_NO_NODE && p < f->node_count; p = f->nodes[p].parent) {
        cdu_node_t *pn = &f->nodes[p];
        pn->sub_disk_bytes = sat_sub_u64(pn->sub_disk_bytes, rm_disk);
        pn->sub_apparent_bytes = sat_sub_u64(pn->sub_apparent_bytes, rm_app);
        pn->sub_files = sat_sub_u64(pn->sub_files, rm_files);
        pn->sub_dirs = sat_sub_u64(pn->sub_dirs, rm_dirs);
    }

    // Mark deleted subtree as excluded iteratively
    bool dir_deleted_counted_hl = false;
    size_t cap = 64;
    uint32_t *stack = malloc(cap * sizeof(uint32_t));
    if (stack == nullptr) {
        tn->flags |= CDU_NF_EXCLUDED;
    } else {
        size_t sp = 0;
        stack[sp++] = target;
        while (sp > 0) {
            uint32_t cur = stack[--sp];
            cdu_node_t *cn = &f->nodes[cur];
            if (target_is_dir && cn->kind != CDU_NODE_DIR &&
                (cn->flags & CDU_NF_DUP_ZERO) == 0 && cn->ino != 0) {
                dir_deleted_counted_hl = true;
            }
            cn->flags |= CDU_NF_EXCLUDED;
            for (uint32_t c = cn->first_child; c != CDU_NO_NODE && c < f->node_count;
                 c = f->nodes[c].next_sibling) {
                if (sp == cap) {
                    size_t nc = cap * 2;
                    uint32_t *ns = realloc(stack, nc * sizeof(uint32_t));
                    if (ns == nullptr) {
                        break;
                    }
                    stack = ns;
                    cap = nc;
                }
                stack[sp++] = c;
            }
        }
        free(stack);
    }

    // Hardlink sibling promotion (dundee/gdu#890):
    // When deleting the counted link of a hardlink group, promote the surviving sibling
    // CDU_NF_DUP_ZERO node(s) with matching (dev, ino) so remaining hardlinks keep accurate
    // disk and apparent byte totals.
    if (target_counted_file) {
        uint32_t first_sib = CDU_NO_NODE;
        uint32_t sib_count = 0;
        for (uint32_t i = 0; i < f->node_count; ++i) {
            cdu_node_t *sn = &f->nodes[i];
            if ((sn->flags & CDU_NF_EXCLUDED) != 0 || (sn->flags & CDU_NF_DUP_ZERO) == 0) {
                continue;
            }
            if (sn->dev == target_dev && sn->ino == target_ino) {
                if (first_sib == CDU_NO_NODE) {
                    first_sib = i;
                }
                sib_count++;
            }
        }
        if (sib_count == 1u && f->nodes[first_sib].parent == parent) {
            // Fast path: sole surviving sibling shares the same parent, so LCA is unchanged.
            cdu_node_t *sn = &f->nodes[first_sib];
            sn->flags &= (uint8_t)~CDU_NF_DUP_ZERO;
            sn->sub_disk_bytes = sn->disk_bytes;
            sn->sub_apparent_bytes = sn->apparent_bytes;
            sn->sub_inodes = 1ULL;
            for (uint32_t p = sn->parent; p != CDU_NO_NODE && p < f->node_count;
                 p = f->nodes[p].parent) {
                cdu_node_t *pn = &f->nodes[p];
                pn->sub_disk_bytes = sat_add_u64(pn->sub_disk_bytes, sn->disk_bytes);
                pn->sub_apparent_bytes = sat_add_u64(pn->sub_apparent_bytes, sn->apparent_bytes);
                pn->sub_inodes = sat_add_u64(pn->sub_inodes, 1ULL);
            }
        } else if (sib_count > 0u) {
            // Cross-directory or multi-sibling hardlink: re-finalize so LCA & every ancestor
            // directory total (including sibling files) remain exact.
            cdu_forest_finalize(f, false);
        }
    } else if (dir_deleted_counted_hl) {
        for (uint32_t i = 0; i < f->node_count; ++i) {
            if ((f->nodes[i].flags & CDU_NF_EXCLUDED) == 0 &&
                (f->nodes[i].flags & CDU_NF_DUP_ZERO) != 0) {
                cdu_forest_finalize(f, false);
                break;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Human size, count, and timestamp formatting
// ---------------------------------------------------------------------------

void cdu_fmt_size(char *dst, size_t cap, uint64_t bytes, bool si, bool du_style) {
    if (dst == nullptr || cap == 0) {
        return;
    }

    uint64_t base = si ? 1000ULL : 1024ULL;

    if (du_style) {
        // GNU du -h / --si compact style: ceiling rounding, 1 decimal below 10, 0 at >= 10,
        // promoting on ceiling overflow; lowercase 'k' for SI, uppercase 'K' for binary.
        if (bytes < base) {
            (void)snprintf(dst, cap, "%" PRIu64, bytes);
            return;
        }
        uint64_t div = base;
        size_t u = 0;
        while (u < 5 && bytes / div >= base) {
            div *= base;
            u++;
        }
        uint64_t whole = bytes / div;
        uint64_t rem = bytes % div;
        uint64_t ceil_whole = (rem == 0) ? whole : (whole + 1ULL);
        const char *letters = si ? "kMGTPE" : "KMGTPE";

        if (ceil_whole >= base && u < 5) {
            u++;
            (void)snprintf(dst, cap, "1.0%c", letters[u]);
        } else if (whole < 10ULL) {
            uint64_t tenth = (rem == 0) ? 0ULL : ((rem * 10ULL + div - 1ULL) / div);
            if (tenth >= 10ULL) {
                uint64_t bumped = whole + 1ULL;
                if (bumped >= 10ULL) {
                    (void)snprintf(dst, cap, "%" PRIu64 "%c", bumped, letters[u]);
                } else {
                    (void)snprintf(dst, cap, "%" PRIu64 ".0%c", bumped, letters[u]);
                }
            } else {
                (void)snprintf(dst, cap, "%" PRIu64 ".%" PRIu64 "%c", whole, tenth, letters[u]);
            }
        } else {
            (void)snprintf(dst, cap, "%" PRIu64 "%c", ceil_whole, letters[u]);
        }
        return;
    }

    // Ranked summary style: "4.0 KiB" / "4.0 kB" / "512 B"
    if (bytes < base) {
        (void)snprintf(dst, cap, "%" PRIu64 " B", bytes);
        return;
    }
    uint64_t div = base;
    size_t u = 0;
    while (u < 5 && bytes / div >= base) {
        div *= base;
        u++;
    }
    uint64_t extra = ((bytes % div) * 10ULL + div / 2ULL) / div;
    uint64_t whole = bytes / div + extra / 10ULL;
    uint64_t tenth = extra % 10ULL;
    if (whole >= base && u < 5) {
        whole = 1ULL;
        tenth = 0ULL;
        u++;
    }

    static const char *const bin_units[6] = {"KiB", "MiB", "GiB", "TiB", "PiB", "EiB"};
    static const char *const si_units[6] = {"kB", "MB", "GB", "TB", "PB", "EB"};
    const char *unit = si ? si_units[u] : bin_units[u];

    (void)snprintf(dst, cap, "%" PRIu64 ".%" PRIu64 " %s", whole, tenth, unit);
}

void cdu_fmt_count(char *dst, size_t cap, uint64_t count, bool si) {
    cdu_fmt_size(dst, cap, count, si, true);
}

void cdu_fmt_time(char *dst, size_t cap, int64_t epoch_sec) {
    if (dst == nullptr || cap == 0) {
        return;
    }
    if (epoch_sec < -62135596800LL || epoch_sec > 253402300799LL) {
        (void)snprintf(dst, cap, "0000-00-00 00:00");
        return;
    }
    time_t t = (time_t)epoch_sec;
    struct tm tm_buf;
    if (localtime_r(&t, &tm_buf) == nullptr && gmtime_r(&t, &tm_buf) == nullptr) {
        (void)snprintf(dst, cap, "0000-00-00 00:00");
        return;
    }
    long long year = (long long)tm_buf.tm_year + 1900LL;
    (void)snprintf(dst, cap, "%04lld-%02d-%02d %02d:%02d", year, tm_buf.tm_mon + 1, tm_buf.tm_mday,
                   tm_buf.tm_hour, tm_buf.tm_min);
}

size_t cdu_extract_ext_lower(const char *name, size_t len, bool is_root_path, char *out,
                             size_t cap) {
    size_t start = 0;
    size_t end = len;
    if (is_root_path) {
        while (end > 0 && name[end - 1] == '/') {
            end--;
        }
        start = end;
        while (start > 0 && name[start - 1] != '/') {
            start--;
        }
    }
    const char *base = name + start;
    size_t blen = end - start;

    // Strip trailing all-digit numeric segments like `.1`, `.2`
    size_t trim = blen;
    for (;;) {
        size_t dot = trim;
        size_t i = trim;
        while (i > 0) {
            i--;
            if (base[i] == '.') {
                dot = i;
                break;
            }
        }
        if (dot == 0 || dot + 1 >= trim) {
            break;
        }
        bool all_digits = true;
        for (size_t k = dot + 1; k < trim; ++k) {
            if (base[k] < '0' || base[k] > '9') {
                all_digits = false;
                break;
            }
        }
        if (all_digits) {
            trim = dot;
        } else {
            break;
        }
    }

    size_t dot = trim;
    for (size_t i = trim; i > 0; --i) {
        if (base[i - 1] == '.') {
            dot = i - 1;
            break;
        }
    }
    if (dot == trim || dot == 0 || dot + 1 >= trim) {
        static const char NO_EXT[] = "(no ext)";
        size_t n = sizeof(NO_EXT) - 1;
        if (n > cap) {
            n = cap;
        }
        memcpy(out, NO_EXT, n);
        return n;
    }

    size_t ext_len = trim - dot;
    if (ext_len > cap) {
        ext_len = cap;
    }
    for (size_t i = 0; i < ext_len; ++i) {
        unsigned char c = (unsigned char)base[dot + i];
        if (c >= 'A' && c <= 'Z') {
            c = (unsigned char)(c + ('a' - 'A'));
        }
        out[i] = (char)c;
    }
    return ext_len;
}
