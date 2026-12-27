#include "cjsonl.h"

#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// Zip-bomb guard thresholds
constexpr uint64_t CJSONL_BOMB_MIN_OUT = 1024ULL * 1024ULL;          // 1 MiB
constexpr uint64_t CJSONL_BOMB_MAX_RATIO = 512ULL;                   // max 512:1 expansion
constexpr uint64_t CJSONL_BOMB_HARD_CAP = 16ULL * 1024ULL * 1024ULL * 1024ULL; // 16 GiB

// ---------------------------------------------------------------------------
// IEEE 802.3 CRC-32 (RFC-1952 GZIP trailer verification)
// ---------------------------------------------------------------------------

static uint32_t g_crc32_table[256];
static pthread_once_t g_crc32_once = PTHREAD_ONCE_INIT;

static void init_crc32_table(void) {
    for (uint32_t i = 0; i < 256u; ++i) {
        uint32_t c = i;
        for (int b = 0; b < 8; ++b) {
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        }
        g_crc32_table[i] = c;
    }
}

static uint32_t crc32_update(uint32_t crc, const uint8_t *buf, size_t len) {
    uint32_t c = ~crc;
    for (size_t i = 0; i < len; ++i) {
        c = g_crc32_table[(c ^ buf[i]) & 0xFFu] ^ (c >> 8);
    }
    return ~c;
}

// ---------------------------------------------------------------------------
// Lazy dlopen libzstd streaming API (zero link-time dependency)
// ---------------------------------------------------------------------------

typedef struct {
    const void *src;
    size_t size;
    size_t pos;
} cjsonl_zstd_in_t;

typedef struct {
    void *dst;
    size_t size;
    size_t pos;
} cjsonl_zstd_out_t;

typedef void *(*fn_zstd_create_ds_t)(void);
typedef size_t (*fn_zstd_free_ds_t)(void *);
typedef size_t (*fn_zstd_init_ds_t)(void *);
typedef size_t (*fn_zstd_decompress_stream_t)(void *, cjsonl_zstd_out_t *, cjsonl_zstd_in_t *);
typedef unsigned (*fn_zstd_is_error_t)(size_t);
typedef const char *(*fn_zstd_get_error_name_t)(size_t);

typedef struct {
    bool available;
    void *handle;
    fn_zstd_create_ds_t create_ds;
    fn_zstd_free_ds_t free_ds;
    fn_zstd_init_ds_t init_ds;
    fn_zstd_decompress_stream_t decompress_stream;
    fn_zstd_is_error_t is_error;
    fn_zstd_get_error_name_t get_error_name;
} zstd_api_t;

static zstd_api_t g_zstd = {};
static pthread_once_t g_zstd_once = PTHREAD_ONCE_INIT;

static bool load_dl_sym(void *h, const char *name, void *out_fn, size_t sz) {
    void *sym = dlsym(h, name);
    if (sym == nullptr) return false;
    memcpy(out_fn, &sym, sz);
    return true;
}

static void zstd_load_once(void) {
    static const char *const k_candidates[] = {
#if defined(__APPLE__)
        "libzstd.1.dylib",
        "/opt/homebrew/lib/libzstd.1.dylib",
        "/usr/local/lib/libzstd.1.dylib",
#else
        "libzstd.so.1",
        "libzstd.so",
#endif
    };
    void *h = nullptr;
    for (size_t i = 0; i < sizeof(k_candidates) / sizeof(k_candidates[0]); ++i) {
        h = dlopen(k_candidates[i], RTLD_LAZY | RTLD_LOCAL);
        if (h != nullptr) break;
    }
    if (h == nullptr) {
        g_zstd.available = false;
        return;
    }

    bool ok = true;
    ok &= load_dl_sym(h, "ZSTD_createDStream", &g_zstd.create_ds, sizeof(g_zstd.create_ds));
    ok &= load_dl_sym(h, "ZSTD_freeDStream", &g_zstd.free_ds, sizeof(g_zstd.free_ds));
    ok &= load_dl_sym(h, "ZSTD_initDStream", &g_zstd.init_ds, sizeof(g_zstd.init_ds));
    ok &= load_dl_sym(h, "ZSTD_decompressStream", &g_zstd.decompress_stream,
                      sizeof(g_zstd.decompress_stream));
    ok &= load_dl_sym(h, "ZSTD_isError", &g_zstd.is_error, sizeof(g_zstd.is_error));
    (void)load_dl_sym(h, "ZSTD_getErrorName", &g_zstd.get_error_name,
                      sizeof(g_zstd.get_error_name));
    if (!ok) {
        dlclose(h);
        memset(&g_zstd, 0, sizeof(g_zstd));
        return;
    }
    g_zstd.handle = h;
    g_zstd.available = true;
}

static bool zstd_ensure_loaded(void) {
    (void)pthread_once(&g_zstd_once, zstd_load_once);
    return g_zstd.available;
}

// ---------------------------------------------------------------------------
// Pure-C RFC-1952 GZIP + RFC-1951 DEFLATE Streaming Decoder
// ---------------------------------------------------------------------------

constexpr size_t GZ_IN_BUF_SZ = 65536u;
constexpr size_t GZ_WIN_SIZE = 32768u;
constexpr size_t GZ_WIN_MASK = GZ_WIN_SIZE - 1u;
constexpr unsigned GZ_FAST_BITS = 9u;
constexpr size_t GZ_FAST_SIZE = 1u << GZ_FAST_BITS;

typedef struct {
    uint16_t fast[GZ_FAST_SIZE]; // low 11 bits: sym, high 5 bits: bitlen (0 = slow path)
    uint16_t count[16];
    uint16_t offs[16];
    uint16_t syms[320];
} gz_huff_t;

typedef enum : uint8_t {
    GZ_ST_HEADER = 0,
    GZ_ST_BLOCK_HDR,
    GZ_ST_STORED,
    GZ_ST_HUFF_DECODE,
    GZ_ST_MATCH_COPY,
    GZ_ST_TRAILER,
    GZ_ST_EOF,
    GZ_ST_ERROR,
} gz_state_t;

typedef struct {
    uint8_t in_buf[GZ_IN_BUF_SZ];
    size_t in_pos;
    size_t in_len;
    bool in_eof;

    uint64_t bitbuf;
    unsigned bitcnt;

    uint8_t win[GZ_WIN_SIZE];
    size_t win_pos;
    size_t win_filled;

    gz_state_t state;
    bool bfinal;
    uint32_t stored_rem;
    size_t match_dist;
    size_t match_rem;

    gz_huff_t lit_h;
    gz_huff_t dist_h;

    uint32_t member_crc;
    uint32_t member_isize;

    uint64_t total_in;
    uint64_t total_out;
} gz_stream_t;

static bool gz_huff_build(gz_huff_t *h, const uint8_t *lengths, int nsyms) {
    memset(h->count, 0, sizeof(h->count));
    memset(h->fast, 0, sizeof(h->fast));

    for (int i = 0; i < nsyms; ++i) {
        if (lengths[i] > 15u) return false;
        h->count[lengths[i]]++;
    }
    if (h->count[0] == (uint16_t)nsyms) {
        // Empty alphabet (allowed for distance tree when only literals exist)
        return true;
    }

    int left = 1;
    for (int bits = 1; bits <= 15; ++bits) {
        left <<= 1;
        left -= (int)h->count[bits];
        if (left < 0) return false; // Over-subscribed Huffman tree
    }

    uint16_t offs[16] = {};
    offs[1] = 0;
    for (int bits = 1; bits < 15; ++bits) {
        offs[bits + 1] = (uint16_t)(offs[bits] + h->count[bits]);
    }
    memcpy(h->offs, offs, sizeof(offs));

    for (int sym = 0; sym < nsyms; ++sym) {
        if (lengths[sym] != 0u) {
            h->syms[offs[lengths[sym]]++] = (uint16_t)sym;
        }
    }

    // Populate 9-bit reversed lookup table for O(1) decoding of short codes
    uint32_t code = 0;
    uint16_t idx = 0;
    for (unsigned bits = 1u; bits <= GZ_FAST_BITS; ++bits) {
        uint16_t cnt = h->count[bits];
        for (uint16_t k = 0; k < cnt; ++k) {
            uint16_t sym = h->syms[idx++];
            // Reverse `bits`-bit canonical code to LSB-first bit order
            uint32_t rev = 0;
            uint32_t c = code;
            for (unsigned b = 0; b < bits; ++b) {
                rev = (rev << 1) | (c & 1u);
                c >>= 1;
            }
            uint16_t entry = (uint16_t)((bits << 11) | (sym & 0x7FFu));
            uint32_t step = 1u << bits;
            for (uint32_t slot = rev; slot < GZ_FAST_SIZE; slot += step) {
                h->fast[slot] = entry;
            }
            code++;
        }
        code <<= 1;
    }
    return true;
}

static bool gz_refill(gz_stream_t *gz, int fd, char *err_buf, size_t err_cap) {
    if (gz->in_pos < gz->in_len) return true;
    if (gz->in_eof) return false;
    for (;;) {
        ssize_t n = read(fd, gz->in_buf, GZ_IN_BUF_SZ);
        if (n < 0) {
            if (errno == EINTR) continue;
            snprintf(err_buf, err_cap, "read error: %s", strerror(errno));
            gz->state = GZ_ST_ERROR;
            return false;
        }
        if (n == 0) {
            gz->in_eof = true;
            return false;
        }
        gz->in_pos = 0;
        gz->in_len = (size_t)n;
        gz->total_in += (uint64_t)n;
        return true;
    }
}

static int gz_read_byte_aligned(gz_stream_t *gz, int fd, char *err_buf, size_t err_cap) {
    if (gz->bitcnt >= 8u) {
        int b = (int)(gz->bitbuf & 0xFFu);
        gz->bitbuf >>= 8;
        gz->bitcnt -= 8u;
        return b;
    }
    if (gz->in_pos >= gz->in_len) {
        if (!gz_refill(gz, fd, err_buf, err_cap)) return -1;
    }
    return (int)gz->in_buf[gz->in_pos++];
}

static bool gz_skip_bytes_aligned(gz_stream_t *gz, int fd, size_t n, char *err_buf,
                                  size_t err_cap) {
    for (size_t i = 0; i < n; ++i) {
        if (gz_read_byte_aligned(gz, fd, err_buf, err_cap) < 0) return false;
    }
    return true;
}

static inline void gz_align_bits(gz_stream_t *gz) {
    unsigned drop = gz->bitcnt & 7u;
    gz->bitbuf >>= drop;
    gz->bitcnt -= drop;
}

static bool gz_fill_bits(gz_stream_t *gz, int fd, unsigned need, char *err_buf, size_t err_cap) {
    while (gz->bitcnt < need) {
        if (gz->in_pos >= gz->in_len) {
            if (!gz_refill(gz, fd, err_buf, err_cap)) {
                return gz->bitcnt >= need;
            }
        }
        gz->bitbuf |= ((uint64_t)gz->in_buf[gz->in_pos++]) << gz->bitcnt;
        gz->bitcnt += 8u;
    }
    return true;
}

static int gz_read_bits(gz_stream_t *gz, int fd, unsigned n, char *err_buf, size_t err_cap) {
    if (n == 0u) return 0;
    if (gz->bitcnt < n && !gz_fill_bits(gz, fd, n, err_buf, err_cap)) {
        return -1;
    }
    int v = (int)(gz->bitbuf & ((1ULL << n) - 1ULL));
    gz->bitbuf >>= n;
    gz->bitcnt -= n;
    return v;
}

static int gz_decode_sym(gz_stream_t *gz, int fd, const gz_huff_t *h, char *err_buf,
                         size_t err_cap) {
    if (gz->bitcnt < 15u) {
        (void)gz_fill_bits(gz, fd, 15u, err_buf, err_cap);
        if (gz->state == GZ_ST_ERROR) return -1;
    }
    if (gz->bitcnt == 0u) return -1;

    uint16_t fast_entry = h->fast[gz->bitbuf & (GZ_FAST_SIZE - 1u)];
    unsigned flen = fast_entry >> 11;
    if (AG_LIKELY(flen > 0u && flen <= gz->bitcnt)) {
        gz->bitbuf >>= flen;
        gz->bitcnt -= flen;
        return (int)(fast_entry & 0x7FFu);
    }

    // Slow path for 10..15-bit codes
    int code = 0;
    int first = 0;
    int index = 0;
    uint64_t bb = gz->bitbuf;
    unsigned bc = gz->bitcnt;
    for (unsigned len = 1u; len <= 15u; ++len) {
        if (bc < len) {
            return -1;
        }
        code = (code << 1) | (int)((bb >> (len - 1u)) & 1ULL);
        int cnt = h->count[len];
        if (code - cnt < first) {
            gz->bitbuf >>= len;
            gz->bitcnt -= len;
            return (int)h->syms[index + (code - first)];
        }
        index += cnt;
        first = (first + cnt) << 1;
    }
    return -1;
}

static bool gz_parse_header(gz_stream_t *gz, int fd, bool first_member, char *err_buf,
                            size_t err_cap) {
    gz_align_bits(gz);
    int id1 = gz_read_byte_aligned(gz, fd, err_buf, err_cap);
    if (id1 < 0) {
        if (!first_member && gz->state != GZ_ST_ERROR) {
            gz->state = GZ_ST_EOF;
            return true;
        }
        snprintf(err_buf, err_cap, "truncated gzip header");
        gz->state = GZ_ST_ERROR;
        return false;
    }
    int id2 = gz_read_byte_aligned(gz, fd, err_buf, err_cap);
    int cm = gz_read_byte_aligned(gz, fd, err_buf, err_cap);
    int flg = gz_read_byte_aligned(gz, fd, err_buf, err_cap);
    if (id2 < 0 || cm < 0 || flg < 0 || id1 != 0x1F || id2 != 0x8B || cm != 8 ||
        (flg & 0xE0) != 0) {
        snprintf(err_buf, err_cap, "invalid gzip header");
        gz->state = GZ_ST_ERROR;
        return false;
    }
    // Skip MTIME (4) + XFL (1) + OS (1) = 6 bytes
    if (!gz_skip_bytes_aligned(gz, fd, 6u, err_buf, err_cap)) {
        snprintf(err_buf, err_cap, "truncated gzip header");
        gz->state = GZ_ST_ERROR;
        return false;
    }
    // FEXTRA
    if ((flg & 0x04) != 0) {
        int xl0 = gz_read_byte_aligned(gz, fd, err_buf, err_cap);
        int xl1 = gz_read_byte_aligned(gz, fd, err_buf, err_cap);
        if (xl0 < 0 || xl1 < 0) {
            snprintf(err_buf, err_cap, "truncated gzip FEXTRA");
            gz->state = GZ_ST_ERROR;
            return false;
        }
        size_t xlen = (size_t)xl0 | ((size_t)xl1 << 8);
        if (!gz_skip_bytes_aligned(gz, fd, xlen, err_buf, err_cap)) {
            snprintf(err_buf, err_cap, "truncated gzip FEXTRA data");
            gz->state = GZ_ST_ERROR;
            return false;
        }
    }
    // FNAME (NUL-terminated)
    if ((flg & 0x08) != 0) {
        for (;;) {
            int c = gz_read_byte_aligned(gz, fd, err_buf, err_cap);
            if (c < 0) {
                snprintf(err_buf, err_cap, "truncated gzip FNAME");
                gz->state = GZ_ST_ERROR;
                return false;
            }
            if (c == 0) break;
        }
    }
    // FCOMMENT (NUL-terminated)
    if ((flg & 0x10) != 0) {
        for (;;) {
            int c = gz_read_byte_aligned(gz, fd, err_buf, err_cap);
            if (c < 0) {
                snprintf(err_buf, err_cap, "truncated gzip FCOMMENT");
                gz->state = GZ_ST_ERROR;
                return false;
            }
            if (c == 0) break;
        }
    }
    // FHCRC (2 bytes)
    if ((flg & 0x02) != 0) {
        if (!gz_skip_bytes_aligned(gz, fd, 2u, err_buf, err_cap)) {
            snprintf(err_buf, err_cap, "truncated gzip FHCRC");
            gz->state = GZ_ST_ERROR;
            return false;
        }
    }

    gz->member_crc = 0u;
    gz->member_isize = 0u;
    gz->bfinal = false;
    gz->win_pos = 0u;
    gz->win_filled = 0u;
    gz->state = GZ_ST_BLOCK_HDR;
    return true;
}

static bool gz_check_bomb(gz_stream_t *gz, char *err_buf, size_t err_cap) {
    if (gz->total_out > CJSONL_BOMB_HARD_CAP ||
        (gz->total_out > CJSONL_BOMB_MIN_OUT &&
         gz->total_out > (gz->total_in + 1ULL) * CJSONL_BOMB_MAX_RATIO)) {
        snprintf(err_buf, err_cap, "gzip decompression ratio/size limit exceeded (zip-bomb guard)");
        gz->state = GZ_ST_ERROR;
        return false;
    }
    return true;
}

static bool gz_init_block(gz_stream_t *gz, int fd, char *err_buf, size_t err_cap) {
    static const uint8_t k_clen_order[19] = {
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    };

    int bf = gz_read_bits(gz, fd, 1u, err_buf, err_cap);
    int bt = gz_read_bits(gz, fd, 2u, err_buf, err_cap);
    if (bf < 0 || bt < 0 || bt == 3) {
        snprintf(err_buf, err_cap, "corrupt deflate block header");
        gz->state = GZ_ST_ERROR;
        return false;
    }
    gz->bfinal = (bf != 0);

    if (bt == 0) {
        gz_align_bits(gz);
        int l0 = gz_read_byte_aligned(gz, fd, err_buf, err_cap);
        int l1 = gz_read_byte_aligned(gz, fd, err_buf, err_cap);
        int n0 = gz_read_byte_aligned(gz, fd, err_buf, err_cap);
        int n1 = gz_read_byte_aligned(gz, fd, err_buf, err_cap);
        if (l0 < 0 || l1 < 0 || n0 < 0 || n1 < 0) {
            snprintf(err_buf, err_cap, "truncated deflate stored block");
            gz->state = GZ_ST_ERROR;
            return false;
        }
        uint16_t len = (uint16_t)((uint16_t)l0 | ((uint16_t)l1 << 8));
        uint16_t nlen = (uint16_t)((uint16_t)n0 | ((uint16_t)n1 << 8));
        if ((uint16_t)(len ^ nlen) != 0xFFFFu) {
            snprintf(err_buf, err_cap, "corrupt deflate stored block length");
            gz->state = GZ_ST_ERROR;
            return false;
        }
        gz->stored_rem = len;
        gz->state = (len == 0u) ? (gz->bfinal ? GZ_ST_TRAILER : GZ_ST_BLOCK_HDR) : GZ_ST_STORED;
        return true;
    }

    if (bt == 1) {
        uint8_t ll[288];
        uint8_t dl[32];
        for (int i = 0; i <= 143; ++i) ll[i] = 8;
        for (int i = 144; i <= 255; ++i) ll[i] = 9;
        for (int i = 256; i <= 279; ++i) ll[i] = 7;
        for (int i = 280; i <= 287; ++i) ll[i] = 8;
        for (int i = 0; i < 32; ++i) dl[i] = 5;
        if (!gz_huff_build(&gz->lit_h, ll, 288) || !gz_huff_build(&gz->dist_h, dl, 32)) {
            snprintf(err_buf, err_cap, "internal deflate fixed table error");
            gz->state = GZ_ST_ERROR;
            return false;
        }
        gz->state = GZ_ST_HUFF_DECODE;
        return true;
    }

    // Dynamic Huffman block (BTYPE == 2)
    int hlit = gz_read_bits(gz, fd, 5u, err_buf, err_cap);
    int hdist = gz_read_bits(gz, fd, 5u, err_buf, err_cap);
    int hclen = gz_read_bits(gz, fd, 4u, err_buf, err_cap);
    if (hlit < 0 || hdist < 0 || hclen < 0) {
        snprintf(err_buf, err_cap, "truncated deflate dynamic header");
        gz->state = GZ_ST_ERROR;
        return false;
    }
    hlit += 257;
    hdist += 1;
    hclen += 4;
    if (hlit > 286 || hdist > 30) {
        snprintf(err_buf, err_cap, "invalid deflate dynamic counts");
        gz->state = GZ_ST_ERROR;
        return false;
    }

    uint8_t cl[19] = {};
    for (int i = 0; i < hclen; ++i) {
        int v = gz_read_bits(gz, fd, 3u, err_buf, err_cap);
        if (v < 0) {
            snprintf(err_buf, err_cap, "truncated deflate code lengths");
            gz->state = GZ_ST_ERROR;
            return false;
        }
        cl[k_clen_order[i]] = (uint8_t)v;
    }

    gz_huff_t cl_h;
    if (!gz_huff_build(&cl_h, cl, 19)) {
        snprintf(err_buf, err_cap, "invalid deflate code-length tree");
        gz->state = GZ_ST_ERROR;
        return false;
    }

    uint8_t lengths[320];
    int total_codes = hlit + hdist;
    int idx = 0;
    while (idx < total_codes) {
        int sym = gz_decode_sym(gz, fd, &cl_h, err_buf, err_cap);
        if (sym < 0) {
            snprintf(err_buf, err_cap, "corrupt deflate dynamic table");
            gz->state = GZ_ST_ERROR;
            return false;
        }
        if (sym < 16) {
            lengths[idx++] = (uint8_t)sym;
        } else {
            uint8_t rep_val = 0;
            int rep_cnt = 0;
            if (sym == 16) {
                if (idx == 0) {
                    snprintf(err_buf, err_cap, "invalid deflate repeat symbol");
                    gz->state = GZ_ST_ERROR;
                    return false;
                }
                int ex = gz_read_bits(gz, fd, 2u, err_buf, err_cap);
                if (ex < 0) {
                    snprintf(err_buf, err_cap, "truncated deflate repeat");
                    gz->state = GZ_ST_ERROR;
                    return false;
                }
                rep_val = lengths[idx - 1];
                rep_cnt = 3 + ex;
            } else if (sym == 17) {
                int ex = gz_read_bits(gz, fd, 3u, err_buf, err_cap);
                if (ex < 0) {
                    snprintf(err_buf, err_cap, "truncated deflate zero run");
                    gz->state = GZ_ST_ERROR;
                    return false;
                }
                rep_cnt = 3 + ex;
            } else {
                int ex = gz_read_bits(gz, fd, 7u, err_buf, err_cap);
                if (ex < 0) {
                    snprintf(err_buf, err_cap, "truncated deflate long zero run");
                    gz->state = GZ_ST_ERROR;
                    return false;
                }
                rep_cnt = 11 + ex;
            }
            if (idx + rep_cnt > total_codes) {
                snprintf(err_buf, err_cap, "deflate code length overflow");
                gz->state = GZ_ST_ERROR;
                return false;
            }
            memset(lengths + idx, rep_val, (size_t)rep_cnt);
            idx += rep_cnt;
        }
    }

    if (lengths[256] == 0u || !gz_huff_build(&gz->lit_h, lengths, hlit) ||
        !gz_huff_build(&gz->dist_h, lengths + hlit, hdist)) {
        snprintf(err_buf, err_cap, "invalid deflate literal/distance Huffman tree");
        gz->state = GZ_ST_ERROR;
        return false;
    }
    gz->state = GZ_ST_HUFF_DECODE;
    return true;
}

static bool gz_verify_trailer(gz_stream_t *gz, int fd, char *err_buf, size_t err_cap) {
    gz_align_bits(gz);
    uint8_t tr[8];
    for (int i = 0; i < 8; ++i) {
        int b = gz_read_byte_aligned(gz, fd, err_buf, err_cap);
        if (b < 0) {
            snprintf(err_buf, err_cap, "truncated gzip trailer");
            gz->state = GZ_ST_ERROR;
            return false;
        }
        tr[i] = (uint8_t)b;
    }
    uint32_t exp_crc = (uint32_t)tr[0] | ((uint32_t)tr[1] << 8) | ((uint32_t)tr[2] << 16) |
                       ((uint32_t)tr[3] << 24);
    uint32_t exp_isize = (uint32_t)tr[4] | ((uint32_t)tr[5] << 8) | ((uint32_t)tr[6] << 16) |
                         ((uint32_t)tr[7] << 24);
    if (exp_crc != gz->member_crc || exp_isize != gz->member_isize) {
        snprintf(err_buf, err_cap, "gzip CRC32/ISIZE mismatch");
        gz->state = GZ_ST_ERROR;
        return false;
    }
    // Check for concatenated gzip member
    gz->state = GZ_ST_HEADER;
    return gz_parse_header(gz, fd, false, err_buf, err_cap);
}

static ssize_t gz_stream_read(gz_stream_t *gz, int fd, uint8_t *dst, size_t cap, char *err_buf,
                              size_t err_cap) {
    static const uint16_t k_len_base[29] = {
        3,  4,  5,  6,  7,  8,  9,  10, 11,  13,  15,  17,  19,  23, 27,
        31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
    };
    static const uint8_t k_len_extra[29] = {
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    };
    static const uint16_t k_dist_base[30] = {
        1,    2,    3,    4,    5,    7,    9,    13,    17,    25,
        33,   49,   65,   97,   129,  193,  257,  385,   513,   769,
        1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    };
    static const uint8_t k_dist_extra[30] = {
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    };

    size_t out_pos = 0;

    while (out_pos < cap && gz->state != GZ_ST_EOF && gz->state != GZ_ST_ERROR) {
        switch (gz->state) {
        case GZ_ST_HEADER:
            if (!gz_parse_header(gz, fd, true, err_buf, err_cap)) return -1;
            break;

        case GZ_ST_BLOCK_HDR:
            if (!gz_init_block(gz, fd, err_buf, err_cap)) return -1;
            break;

        case GZ_ST_STORED: {
            while (out_pos < cap && gz->stored_rem > 0u) {
                int b = gz_read_byte_aligned(gz, fd, err_buf, err_cap);
                if (b < 0) {
                    snprintf(err_buf, err_cap, "truncated deflate stored payload");
                    gz->state = GZ_ST_ERROR;
                    return -1;
                }
                uint8_t ub = (uint8_t)b;
                dst[out_pos++] = ub;
                gz->win[gz->win_pos] = ub;
                gz->win_pos = (gz->win_pos + 1u) & GZ_WIN_MASK;
                if (gz->win_filled < GZ_WIN_SIZE) gz->win_filled++;
                gz->stored_rem--;
            }
            if (gz->stored_rem == 0u) {
                gz->state = gz->bfinal ? GZ_ST_TRAILER : GZ_ST_BLOCK_HDR;
            }
            break;
        }

        case GZ_ST_MATCH_COPY: {
            size_t dist = gz->match_dist;
            size_t rem = gz->match_rem;
            size_t space = cap - out_pos;
            size_t todo = (rem < space) ? rem : space;
            size_t wp = gz->win_pos;
            for (size_t k = 0; k < todo; ++k) {
                uint8_t b = gz->win[(wp - dist) & GZ_WIN_MASK];
                dst[out_pos++] = b;
                gz->win[wp] = b;
                wp = (wp + 1u) & GZ_WIN_MASK;
            }
            gz->win_pos = wp;
            if (gz->win_filled < GZ_WIN_SIZE) {
                gz->win_filled += todo;
                if (gz->win_filled > GZ_WIN_SIZE) gz->win_filled = GZ_WIN_SIZE;
            }
            gz->match_rem -= todo;
            if (gz->match_rem == 0u) {
                gz->state = GZ_ST_HUFF_DECODE;
            }
            break;
        }

        case GZ_ST_HUFF_DECODE: {
            while (out_pos < cap) {
                int sym = gz_decode_sym(gz, fd, &gz->lit_h, err_buf, err_cap);
                if (sym < 0) {
                    snprintf(err_buf, err_cap, "corrupt deflate symbol");
                    gz->state = GZ_ST_ERROR;
                    return -1;
                }
                if (sym < 256) {
                    uint8_t ub = (uint8_t)sym;
                    dst[out_pos++] = ub;
                    gz->win[gz->win_pos] = ub;
                    gz->win_pos = (gz->win_pos + 1u) & GZ_WIN_MASK;
                    if (gz->win_filled < GZ_WIN_SIZE) gz->win_filled++;
                } else if (sym == 256) {
                    gz->state = gz->bfinal ? GZ_ST_TRAILER : GZ_ST_BLOCK_HDR;
                    break;
                } else {
                    int lidx = sym - 257;
                    if (lidx < 0 || lidx >= 29) {
                        snprintf(err_buf, err_cap, "invalid deflate length code");
                        gz->state = GZ_ST_ERROR;
                        return -1;
                    }
                    int lex = gz_read_bits(gz, fd, k_len_extra[lidx], err_buf, err_cap);
                    int dsym = gz_decode_sym(gz, fd, &gz->dist_h, err_buf, err_cap);
                    if (lex < 0 || dsym < 0 || dsym >= 30) {
                        snprintf(err_buf, err_cap, "invalid deflate distance code");
                        gz->state = GZ_ST_ERROR;
                        return -1;
                    }
                    int dex = gz_read_bits(gz, fd, k_dist_extra[dsym], err_buf, err_cap);
                    if (dex < 0) {
                        snprintf(err_buf, err_cap, "truncated deflate distance extra bits");
                        gz->state = GZ_ST_ERROR;
                        return -1;
                    }
                    size_t mlen = (size_t)k_len_base[lidx] + (size_t)lex;
                    size_t dist = (size_t)k_dist_base[dsym] + (size_t)dex;
                    if (dist == 0u || dist > gz->win_filled) {
                        snprintf(err_buf, err_cap, "deflate back-reference out of range");
                        gz->state = GZ_ST_ERROR;
                        return -1;
                    }
                    gz->match_dist = dist;
                    gz->match_rem = mlen;
                    gz->state = GZ_ST_MATCH_COPY;
                    break;
                }
            }
            break;
        }

        case GZ_ST_TRAILER:
            if (out_pos > 0u) {
                // Flush member bytes to CRC/isize BEFORE trailer check!
                gz->member_crc = crc32_update(gz->member_crc, dst, out_pos);
                gz->member_isize += (uint32_t)out_pos;
                gz->total_out += (uint64_t)out_pos;
                if (!gz_check_bomb(gz, err_buf, err_cap)) return -1;
                return (ssize_t)out_pos;
            }
            if (!gz_verify_trailer(gz, fd, err_buf, err_cap)) return -1;
            break;

        case GZ_ST_EOF:
        case GZ_ST_ERROR:
            break;
        }
    }

    if (gz->state == GZ_ST_ERROR) return -1;
    if (out_pos > 0u) {
        gz->member_crc = crc32_update(gz->member_crc, dst, out_pos);
        gz->member_isize += (uint32_t)out_pos;
        gz->total_out += (uint64_t)out_pos;
        if (!gz_check_bomb(gz, err_buf, err_cap)) return -1;
    }
    return (ssize_t)out_pos;
}

// ---------------------------------------------------------------------------
// Unified Transparent Streaming Reader (plain / .gz / .zst)
// ---------------------------------------------------------------------------

struct cjsonl_reader {
    int fd;
    cjsonl_comp_t comp;
    uint8_t peek[4];
    size_t peek_len;
    size_t peek_pos;

    gz_stream_t *gz;

    void *zstd_ds;
    uint8_t *zstd_in_buf;
    size_t zstd_in_pos;
    size_t zstd_in_len;
    bool zstd_in_eof;
    bool zstd_frame_open;
    uint64_t zstd_total_in;
    uint64_t zstd_total_out;
};

cjsonl_comp_t cjsonl_detect_magic_fd(int fd) {
    uint8_t m[4] = {};
    ssize_t n = pread(fd, m, sizeof(m), 0);
    if (n >= 2 && m[0] == 0x1Fu && m[1] == 0x8Bu) {
        return CJSONL_COMP_GZIP;
    }
    if (n >= 4 && m[0] == 0x28u && m[1] == 0xB5u && m[2] == 0x2Fu && m[3] == 0xFDu) {
        return CJSONL_COMP_ZSTD;
    }
    return CJSONL_COMP_NONE;
}

cjsonl_reader_t *cjsonl_reader_create(int fd, char *err_buf, size_t err_cap) {
    (void)pthread_once(&g_crc32_once, init_crc32_table);

    cjsonl_reader_t *r = (cjsonl_reader_t *)calloc(1, sizeof(cjsonl_reader_t));
    if (r == nullptr) {
        snprintf(err_buf, err_cap, "out of memory");
        return nullptr;
    }
    r->fd = fd;

    // Read up to 4 magic bytes (works on pipes/stdin AND regular files)
    while (r->peek_len < 4u) {
        ssize_t n = read(fd, r->peek + r->peek_len, 4u - r->peek_len);
        if (n < 0) {
            if (errno == EINTR) continue;
            snprintf(err_buf, err_cap, "read error: %s", strerror(errno));
            free(r);
            return nullptr;
        }
        if (n == 0) break;
        r->peek_len += (size_t)n;
    }

    if (r->peek_len >= 2u && r->peek[0] == 0x1Fu && r->peek[1] == 0x8Bu) {
        r->comp = CJSONL_COMP_GZIP;
        r->gz = (gz_stream_t *)calloc(1, sizeof(gz_stream_t));
        if (r->gz == nullptr) {
            snprintf(err_buf, err_cap, "out of memory");
            free(r);
            return nullptr;
        }
        memcpy(r->gz->in_buf, r->peek, r->peek_len);
        r->gz->in_len = r->peek_len;
        r->gz->total_in = r->peek_len;
        r->gz->state = GZ_ST_HEADER;
        r->peek_pos = r->peek_len;
    } else if (r->peek_len >= 4u && r->peek[0] == 0x28u && r->peek[1] == 0xB5u &&
               r->peek[2] == 0x2Fu && r->peek[3] == 0xFDu) {
        r->comp = CJSONL_COMP_ZSTD;
        if (!zstd_ensure_loaded()) {
            snprintf(err_buf, err_cap, "zstd input requires libzstd (not installed on system)");
            free(r);
            return nullptr;
        }
        r->zstd_ds = g_zstd.create_ds();
        r->zstd_in_buf = (uint8_t *)malloc(GZ_IN_BUF_SZ);
        if (r->zstd_ds == nullptr || r->zstd_in_buf == nullptr) {
            if (r->zstd_ds != nullptr) g_zstd.free_ds(r->zstd_ds);
            free(r->zstd_in_buf);
            snprintf(err_buf, err_cap, "out of memory");
            free(r);
            return nullptr;
        }
        (void)g_zstd.init_ds(r->zstd_ds);
        memcpy(r->zstd_in_buf, r->peek, r->peek_len);
        r->zstd_in_len = r->peek_len;
        r->zstd_total_in = r->peek_len;
        r->peek_pos = r->peek_len;
    } else {
        r->comp = CJSONL_COMP_NONE;
    }

    return r;
}

void cjsonl_reader_destroy(cjsonl_reader_t *r) {
    if (r == nullptr) return;
    free(r->gz);
    if (r->zstd_ds != nullptr && g_zstd.free_ds != nullptr) {
        g_zstd.free_ds(r->zstd_ds);
    }
    free(r->zstd_in_buf);
    free(r);
}

static ssize_t zstd_stream_read(cjsonl_reader_t *r, uint8_t *dst, size_t cap, char *err_buf,
                                size_t err_cap) {
    cjsonl_zstd_out_t out = {.dst = dst, .size = cap, .pos = 0};
    while (out.pos == 0u) {
        if (r->zstd_in_pos >= r->zstd_in_len) {
            if (r->zstd_in_eof) {
                if (r->zstd_frame_open) {
                    snprintf(err_buf, err_cap, "truncated zstd stream");
                    return -1;
                }
                return 0;
            }
            for (;;) {
                ssize_t n = read(r->fd, r->zstd_in_buf, GZ_IN_BUF_SZ);
                if (n < 0) {
                    if (errno == EINTR) continue;
                    snprintf(err_buf, err_cap, "read error: %s", strerror(errno));
                    return -1;
                }
                if (n == 0) {
                    r->zstd_in_eof = true;
                    break;
                }
                r->zstd_in_pos = 0;
                r->zstd_in_len = (size_t)n;
                r->zstd_total_in += (uint64_t)n;
                break;
            }
            if (r->zstd_in_pos >= r->zstd_in_len) {
                if (r->zstd_frame_open) {
                    snprintf(err_buf, err_cap, "truncated zstd stream");
                    return -1;
                }
                return 0;
            }
        }

        cjsonl_zstd_in_t in = {
            .src = r->zstd_in_buf,
            .size = r->zstd_in_len,
            .pos = r->zstd_in_pos,
        };
        size_t prev_in_pos = r->zstd_in_pos;
        size_t ret = g_zstd.decompress_stream(r->zstd_ds, &out, &in);
        r->zstd_in_pos = in.pos;
        if (g_zstd.is_error(ret)) {
            const char *msg =
                g_zstd.get_error_name != nullptr ? g_zstd.get_error_name(ret) : "zstd error";
            snprintf(err_buf, err_cap, "zstd decompress failed: %s", msg);
            return -1;
        }
        r->zstd_frame_open = (ret != 0u);
        if (out.pos == 0u && r->zstd_in_pos == prev_in_pos && ret != 0u) {
            snprintf(err_buf, err_cap, "truncated zstd stream");
            return -1;
        }
    }

    r->zstd_total_out += (uint64_t)out.pos;
    if (r->zstd_total_out > CJSONL_BOMB_HARD_CAP ||
        (r->zstd_total_out > CJSONL_BOMB_MIN_OUT &&
         r->zstd_total_out > (r->zstd_total_in + 1ULL) * CJSONL_BOMB_MAX_RATIO)) {
        snprintf(err_buf, err_cap, "zstd decompression ratio/size limit exceeded (zip-bomb guard)");
        return -1;
    }
    return (ssize_t)out.pos;
}

ssize_t cjsonl_reader_read(cjsonl_reader_t *r, char *dst, size_t cap, char *err_buf,
                           size_t err_cap) {
    if (r == nullptr || cap == 0u) return 0;

    if (r->comp == CJSONL_COMP_GZIP) {
        return gz_stream_read(r->gz, r->fd, (uint8_t *)dst, cap, err_buf, err_cap);
    }
    if (r->comp == CJSONL_COMP_ZSTD) {
        return zstd_stream_read(r, (uint8_t *)dst, cap, err_buf, err_cap);
    }

    // Plain uncompressed pass-through
    if (r->peek_pos < r->peek_len) {
        size_t avail = r->peek_len - r->peek_pos;
        size_t take = (avail < cap) ? avail : cap;
        memcpy(dst, r->peek + r->peek_pos, take);
        r->peek_pos += take;
        return (ssize_t)take;
    }
    for (;;) {
        ssize_t n = read(r->fd, dst, cap);
        if (n < 0) {
            if (errno == EINTR) continue;
            snprintf(err_buf, err_cap, "read error: %s", strerror(errno));
            return -1;
        }
        return n;
    }
}
