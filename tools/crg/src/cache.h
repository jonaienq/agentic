#pragma once

#include "cli.h"
#include "common.h"
#include "output.h"
#include "pattern.h"

// Attempt to execute search using the opt-in trigram index cache.
// Returns true if handled completely via the cache (including cold build or incremental refresh).
// Returns false if the caller should transparently fall back to unindexed crg_walk_and_search().
bool crg_cache_try_search(const crg_config_t *cfg, const crg_pattern_t *pat, crg_output_t *out,
                          _Atomic uint8_t *stop_flag);

// Low-level codec & validation helpers exposed for unit testing.
size_t crg_cache_encode_postings(const uint32_t *fids, size_t count, uint8_t *dst);
bool crg_cache_decode_postings(const uint8_t *src, size_t src_len, uint32_t num_files,
                               uint32_t **out_fids, size_t *out_count, size_t *out_cap);
bool crg_cache_validate_blob(const void *data, size_t size, uint64_t expected_root_hash,
                             uint32_t expected_scope_flags);
