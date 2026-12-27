#pragma once

#include "common.h"

typedef enum : uint8_t {
    CRG_COMP_NONE = 0,
    CRG_COMP_GZIP = 1, // RFC 1952 (0x1F 0x8B)
    CRG_COMP_ZSTD = 2, // Zstandard (0x28 0xB5 0x2F 0xFD)
} crg_comp_kind_t;

typedef enum : uint8_t {
    CRG_DECOMP_OK = 0,
    CRG_DECOMP_ERR_CORRUPT = 1,
    CRG_DECOMP_ERR_TRUNCATED = 2,
    CRG_DECOMP_ERR_LIMIT = 3,   // output exceeded max_output cap
    CRG_DECOMP_ERR_BOMB = 4,    // expansion ratio exceeded zip-bomb threshold
    CRG_DECOMP_ERR_NO_ZSTD = 5, // libzstd not available via lazy dlopen
    CRG_DECOMP_ERR_OOM = 6,
    CRG_DECOMP_ERR_UNSUPPORTED = 7,
} crg_decomp_status_t;

constexpr size_t CRG_DECOMP_DEFAULT_MAX_OUT = 256ULL * 1024ULL * 1024ULL; // 256 MiB hard cap
constexpr uint64_t CRG_DECOMP_DEFAULT_MAX_RATIO = 256ULL;                 // max expansion ratio
constexpr size_t CRG_DECOMP_DEFAULT_RATIO_GRACE = 1024ULL * 1024ULL;      // 1 MiB grace window

typedef struct {
    size_t max_output;    // 0 -> CRG_DECOMP_DEFAULT_MAX_OUT
    uint64_t max_ratio;   // 0 -> CRG_DECOMP_DEFAULT_MAX_RATIO
    size_t ratio_grace;   // 0 -> CRG_DECOMP_DEFAULT_RATIO_GRACE
    bool has_stop_after;  // true -> stop cleanly once stop_after bytes are produced
    size_t stop_after;    // used by --max-bytes to cap decompressed output early
} crg_decomp_opts_t;

// Inspect leading magic bytes to detect gzip or zstd streams.
crg_comp_kind_t crg_detect_compression(const void *data, size_t len);

// Human-readable error message for a decompression status code.
const char *crg_decomp_strerror(crg_decomp_status_t st);

// Standard IEEE 802.3 CRC-32 (RFC 1952). Pass init=0 for initial call.
uint32_t crg_crc32(uint32_t init, const uint8_t *data, size_t len);

// Pure-C zero-dependency RFC 1952 GZIP + RFC 1951 DEFLATE decompressor.
// Supports stored, fixed Huffman, dynamic Huffman, and multi-member .gz files.
// Caller owns *out_buf and must free(*out_buf).
crg_decomp_status_t crg_gzip_decompress(const uint8_t *in, size_t in_len,
                                        const crg_decomp_opts_t *opts, uint8_t **out_buf,
                                        size_t *out_len);

// Lazy-dlopen libzstd streaming decompressor (zero link-time dependency).
// Caller owns *out_buf and must free(*out_buf).
crg_decomp_status_t crg_zstd_decompress(const uint8_t *in, size_t in_len,
                                        const crg_decomp_opts_t *opts, uint8_t **out_buf,
                                        size_t *out_len);

// Dispatch decompression for CRG_COMP_GZIP or CRG_COMP_ZSTD.
crg_decomp_status_t crg_decompress(crg_comp_kind_t kind, const uint8_t *in, size_t in_len,
                                   const crg_decomp_opts_t *opts, uint8_t **out_buf,
                                   size_t *out_len);

// Returns true if libzstd can be loaded via lazy dlopen on this host.
bool crg_zstd_available(void);
