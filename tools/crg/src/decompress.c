#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "decompress.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#if defined(__APPLE__) || defined(CRG_PCRE2_DLOPEN)
#define CRG_ZSTD_DLOPEN 1
#include <dlfcn.h>
#else
#define CRG_ZSTD_DLOPEN 0
#endif

/* ============================================================================
 * Magic Detection & Error Strings
 * ============================================================================ */

crg_comp_kind_t crg_detect_compression(const void *data, size_t len) {
    if (data == nullptr || len < 2) {
        return CRG_COMP_NONE;
    }
    const uint8_t *b = (const uint8_t *)data;
    if (b[0] == 0x1Fu && b[1] == 0x8Bu) {
        return CRG_COMP_GZIP;
    }
    if (len >= 4 && b[0] == 0x28u && b[1] == 0xB5u && b[2] == 0x2Fu && b[3] == 0xFDu) {
        return CRG_COMP_ZSTD;
    }
    return CRG_COMP_NONE;
}

const char *crg_decomp_strerror(crg_decomp_status_t st) {
    switch (st) {
    case CRG_DECOMP_OK:
        return "ok";
    case CRG_DECOMP_ERR_CORRUPT:
        return "corrupt compressed stream";
    case CRG_DECOMP_ERR_TRUNCATED:
        return "truncated compressed stream";
    case CRG_DECOMP_ERR_LIMIT:
        return "decompressed output exceeded safety size limit";
    case CRG_DECOMP_ERR_BOMB:
        return "compressed stream aborted (excessive expansion ratio / zip-bomb protection)";
    case CRG_DECOMP_ERR_NO_ZSTD:
        return "zstd decompression requires libzstd (not found on system)";
    case CRG_DECOMP_ERR_OOM:
        return "out of memory during decompression";
    case CRG_DECOMP_ERR_UNSUPPORTED:
        return "unsupported compression format";
    default:
        return "decompression error";
    }
}

/* ============================================================================
 * IEEE 802.3 CRC-32 (RFC 1952)
 * ============================================================================ */

static const uint32_t CRC32_TAB[256] = {
    0x00000000u, 0x77073096u, 0xEE0E612Cu, 0x990951BAu, 0x076DC419u, 0x706AF48Fu, 0xE963A535u,
    0x9E6495A3u, 0x0EDB8832u, 0x79DCB8A4u, 0xE0D5E91Eu, 0x97D2D988u, 0x09B64C2Bu, 0x7EB17CBDu,
    0xE7B82D07u, 0x90BF1D91u, 0x1DB71064u, 0x6AB020F2u, 0xF3B97148u, 0x84BE41DEu, 0x1ADAD47Du,
    0x6DDDE4EBu, 0xF4D4B551u, 0x83D385C7u, 0x136C9856u, 0x646BA8C0u, 0xFD62F97Au, 0x8A65C9ECu,
    0x14015C4Fu, 0x63066CD9u, 0xFA0F3D63u, 0x8D080DF5u, 0x3B6E20C8u, 0x4C69105Eu, 0xD56041E4u,
    0xA2677172u, 0x3C03E4D1u, 0x4B04D447u, 0xD20D85FDu, 0xA50AB56Bu, 0x35B5A8FAu, 0x42B2986Cu,
    0xDBBBC9D6u, 0xACBCF940u, 0x32D86CE3u, 0x45DF5C75u, 0xDCD60DCFu, 0xABD13D59u, 0x26D930ACu,
    0x51DE003Au, 0xC8D75180u, 0xBFD06116u, 0x21B4F4B5u, 0x56B3C423u, 0xCFBA9599u, 0xB8BDA50Fu,
    0x2802B89Eu, 0x5F058808u, 0xC60CD9B2u, 0xB10BE924u, 0x2F6F7C87u, 0x58684C11u, 0xC1611DABu,
    0xB6662D3Du, 0x76DC4190u, 0x01DB7106u, 0x98D220BCu, 0xEFD5102Au, 0x71B18589u, 0x06B6B51Fu,
    0x9FBFE4A5u, 0xE8B8D433u, 0x7807C9A2u, 0x0F00F934u, 0x9609A88Eu, 0xE10E9818u, 0x7F6A0DBBu,
    0x086D3D2Du, 0x91646C97u, 0xE6635C01u, 0x6B6B51F4u, 0x1C6C6162u, 0x856530D8u, 0xF262004Eu,
    0x6C0695EDu, 0x1B01A57Bu, 0x8208F4C1u, 0xF50FC457u, 0x65B0D9C6u, 0x12B7E950u, 0x8BBEB8EAu,
    0xFCB9887Cu, 0x62DD1DDFu, 0x15DA2D49u, 0x8CD37CF3u, 0xFBD44C65u, 0x4DB26158u, 0x3AB551CEu,
    0xA3BC0074u, 0xD4BB30E2u, 0x4ADFA541u, 0x3DD895D7u, 0xA4D1C46Du, 0xD3D6F4FBu, 0x4369E96Au,
    0x346ED9FCu, 0xAD678846u, 0xDA60B8D0u, 0x44042D73u, 0x33031DE5u, 0xAA0A4C5Fu, 0xDD0D7CC9u,
    0x5005713Cu, 0x270241AAu, 0xBE0B1010u, 0xC90C2086u, 0x5768B525u, 0x206F85B3u, 0xB966D409u,
    0xCE61E49Fu, 0x5EDEF90Eu, 0x29D9C998u, 0xB0D09822u, 0xC7D7A8B4u, 0x59B33D17u, 0x2EB40D81u,
    0xB7BD5C3Bu, 0xC0BA6CADu, 0xEDB88320u, 0x9ABFB3B6u, 0x03B6E20Cu, 0x74B1D29Au, 0xEAD54739u,
    0x9DD277AFu, 0x04DB2615u, 0x73DC1683u, 0xE3630B12u, 0x94643B84u, 0x0D6D6A3Eu, 0x7A6A5AA8u,
    0xE40ECF0Bu, 0x9309FF9Du, 0x0A00AE27u, 0x7D079EB1u, 0xF00F9344u, 0x8708A3D2u, 0x1E01F268u,
    0x6906C2FEu, 0xF762575Du, 0x806567CBu, 0x196C3671u, 0x6E6B06E7u, 0xFED41B76u, 0x89D32BE0u,
    0x10DA7A5Au, 0x67DD4ACCu, 0xF9B9DF6Fu, 0x8EBEEFF9u, 0x17B7BE43u, 0x60B08ED5u, 0xD6D6A3E8u,
    0xA1D1937Eu, 0x38D8C2C4u, 0x4FDFF252u, 0xD1BB67F1u, 0xA6BC5767u, 0x3FB506DDu, 0x48B2364Bu,
    0xD80D2BDAu, 0xAF0A1B4Cu, 0x36034AF6u, 0x41047A60u, 0xDF60EFC3u, 0xA867DF55u, 0x316E8EEFu,
    0x4669BE79u, 0xCB61B38Cu, 0xBC66831Au, 0x256FD2A0u, 0x5268E236u, 0xCC0C7795u, 0xBB0B4703u,
    0x220216B9u, 0x5505262Fu, 0xC5BA3BBEu, 0xB2BD0B28u, 0x2BB45A92u, 0x5CB36A04u, 0xC2D7FFA7u,
    0xB5D0CF31u, 0x2CD99E8Bu, 0x5BDEAE1Du, 0x9B64C2B0u, 0xEC63F226u, 0x756AA39Cu, 0x026D930Au,
    0x9C0906A9u, 0xEB0E363Fu, 0x72076785u, 0x05005713u, 0x95BF4A82u, 0xE2B87A14u, 0x7BB12BAEu,
    0x0CB61B38u, 0x92D28E9Bu, 0xE5D5BE0Du, 0x7CDCEFB7u, 0x0BDBDF21u, 0x86D3D2D4u, 0xF1D4E242u,
    0x68DDB3F8u, 0x1FDA836Eu, 0x81BE16CDu, 0xF6B9265Bu, 0x6FB077E1u, 0x18B74777u, 0x88085AE6u,
    0xFF0F6A70u, 0x66063BCAu, 0x11010B5Cu, 0x8F659EFFu, 0xF862AE69u, 0x616BFFD3u, 0x166CCF45u,
    0xA00AE278u, 0xD70DD2EEu, 0x4E048354u, 0x3903B3C2u, 0xA7672661u, 0xD06016F7u, 0x4969474Du,
    0x3E6E77DBu, 0xAED16A4Au, 0xD9D65ADCu, 0x40DF0B66u, 0x37D83BF0u, 0xA9BCAE53u, 0xDEBB9EC5u,
    0x47B2CF7Fu, 0x30B5FFE9u, 0xBDBDF21Cu, 0xCABAC28Au, 0x53B39330u, 0x24B4A3A6u, 0xBAD03605u,
    0xCDD70693u, 0x54DE5729u, 0x23D967BFu, 0xB3667A2Eu, 0xC4614AB8u, 0x5D681B02u, 0x2A6F2B94u,
    0xB40BBE37u, 0xC30C8EA1u, 0x5A05DF1Bu, 0x2D02EF8Du,
};

uint32_t crg_crc32(uint32_t init, const uint8_t *data, size_t len) {
    uint32_t crc = ~init;
    for (size_t i = 0; i < len; ++i) {
        crc = CRC32_TAB[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    }
    return ~crc;
}

/* ============================================================================
 * Shared Bounded Output Buffer with Zip-Bomb Protection
 * ============================================================================ */

typedef struct {
    uint8_t *data;
    size_t len;
    size_t cap;
    size_t max_output;
    uint64_t max_ratio;
    size_t ratio_grace;
    bool has_stop_after;
    size_t stop_after;
    bool stopped_early;
} decomp_out_t;

static void decomp_out_init(decomp_out_t *o, const crg_decomp_opts_t *opts) {
    memset(o, 0, sizeof(*o));
    o->max_output =
        (opts != nullptr && opts->max_output > 0) ? opts->max_output : CRG_DECOMP_DEFAULT_MAX_OUT;
    o->max_ratio =
        (opts != nullptr && opts->max_ratio > 0) ? opts->max_ratio : CRG_DECOMP_DEFAULT_MAX_RATIO;
    o->ratio_grace = (opts != nullptr && opts->ratio_grace > 0) ? opts->ratio_grace
                                                                : CRG_DECOMP_DEFAULT_RATIO_GRACE;
    if (opts != nullptr && opts->has_stop_after) {
        o->has_stop_after = true;
        o->stop_after = opts->stop_after;
    }
}

static crg_decomp_status_t decomp_out_check_limits(const decomp_out_t *o, size_t new_len,
                                                   size_t in_consumed) {
    if (new_len > o->max_output) {
        return CRG_DECOMP_ERR_LIMIT;
    }
    if (new_len > o->ratio_grace && o->max_ratio > 0) {
        size_t denom = (in_consumed > 0) ? in_consumed : 1u;
        if ((uint64_t)new_len / o->max_ratio > (uint64_t)denom) {
            return CRG_DECOMP_ERR_BOMB;
        }
    }
    return CRG_DECOMP_OK;
}

static crg_decomp_status_t decomp_out_reserve(decomp_out_t *o, size_t extra, size_t in_consumed) {
    size_t need = 0;
    if (ckd_add(&need, o->len, extra)) {
        return CRG_DECOMP_ERR_LIMIT;
    }
    crg_decomp_status_t lim = decomp_out_check_limits(o, need, in_consumed);
    if (lim != CRG_DECOMP_OK) {
        return lim;
    }
    if (CRG_LIKELY(need <= o->cap)) {
        return CRG_DECOMP_OK;
    }
    size_t ncap = (o->cap == 0) ? 4096u : o->cap;
    while (ncap < need) {
        if (ckd_mul(&ncap, ncap, (size_t)2)) {
            ncap = need;
            break;
        }
    }
    if (ncap > o->max_output) {
        ncap = o->max_output;
    }
    if (ncap < need) {
        return CRG_DECOMP_ERR_LIMIT;
    }
    uint8_t *nd = (uint8_t *)realloc(o->data, ncap);
    if (CRG_UNLIKELY(nd == nullptr)) {
        return CRG_DECOMP_ERR_OOM;
    }
    o->data = nd;
    o->cap = ncap;
    return CRG_DECOMP_OK;
}

/* ============================================================================
 * Pure-C RFC 1951 DEFLATE + RFC 1952 GZIP Inflater
 * ============================================================================ */

constexpr uint32_t HUFF_FAST_BITS = 9u;
constexpr uint32_t HUFF_FAST_SIZE = 1u << HUFF_FAST_BITS;
constexpr uint32_t HUFF_FAST_MASK = HUFF_FAST_SIZE - 1u;
constexpr uint32_t HUFF_MAX_BITS = 15u;

typedef struct {
    uint16_t fast[HUFF_FAST_SIZE]; // (len << 12) | sym for len <= 9, else 0
    uint16_t count[HUFF_MAX_BITS + 1];
    uint16_t first_code[HUFF_MAX_BITS + 1];
    uint16_t offset[HUFF_MAX_BITS + 1];
    uint16_t symbols[288];
    uint8_t max_bits;
} crg_huff_t;

typedef struct {
    const uint8_t *in;
    size_t in_len;
    size_t in_pos;
    uint64_t bitbuf;
    uint32_t bitcnt;
} bit_reader_t;

CRG_INLINE uint16_t bitrev16(uint16_t x) {
    uint32_t v = x;
    v = ((v & 0x5555u) << 1) | ((v >> 1) & 0x5555u);
    v = ((v & 0x3333u) << 2) | ((v >> 2) & 0x3333u);
    v = ((v & 0x0F0Fu) << 4) | ((v >> 4) & 0x0F0Fu);
    v = ((v & 0x00FFu) << 8) | ((v >> 8) & 0x00FFu);
    return (uint16_t)v;
}

CRG_INLINE void br_refill(bit_reader_t *br) {
    while (br->bitcnt <= 56u && br->in_pos < br->in_len) {
        br->bitbuf |= (uint64_t)br->in[br->in_pos++] << br->bitcnt;
        br->bitcnt += 8u;
    }
}

CRG_INLINE bool br_read_bits(bit_reader_t *br, uint32_t n, uint32_t *out) {
    if (n == 0) {
        *out = 0;
        return true;
    }
    if (CRG_UNLIKELY(br->bitcnt < n)) {
        br_refill(br);
        if (CRG_UNLIKELY(br->bitcnt < n)) {
            return false;
        }
    }
    *out = (uint32_t)(br->bitbuf & ((1ULL << n) - 1ULL));
    br->bitbuf >>= n;
    br->bitcnt -= n;
    return true;
}

CRG_INLINE size_t br_bytes_consumed(const bit_reader_t *br) {
    size_t buffered_bytes = (size_t)(br->bitcnt / 8u);
    return (br->in_pos >= buffered_bytes) ? (br->in_pos - buffered_bytes) : 0u;
}

static void br_align_byte(bit_reader_t *br) {
    uint32_t drop = br->bitcnt & 7u;
    br->bitbuf >>= drop;
    br->bitcnt -= drop;
    // Rewind whole unused bytes back into the input stream
    size_t whole = (size_t)(br->bitcnt / 8u);
    if (whole <= br->in_pos) {
        br->in_pos -= whole;
    }
    br->bitbuf = 0;
    br->bitcnt = 0;
}

static bool huff_build(crg_huff_t *h, const uint8_t *lengths, size_t num_syms, bool allow_empty) {
    memset(h, 0, sizeof(*h));
    if (num_syms > 288u) {
        return false;
    }

    size_t nonzero = 0;
    uint8_t max_b = 0;
    for (size_t i = 0; i < num_syms; ++i) {
        uint8_t l = lengths[i];
        if (l > HUFF_MAX_BITS) {
            return false;
        }
        if (l > 0) {
            h->count[l]++;
            nonzero++;
            if (l > max_b) {
                max_b = l;
            }
        }
    }

    if (nonzero == 0) {
        return allow_empty;
    }
    h->max_bits = max_b;

    // Validate canonical Huffman code space (no over-subscribed trees)
    int32_t left = 1;
    for (uint32_t b = 1; b <= HUFF_MAX_BITS; ++b) {
        left = (left << 1) - (int32_t)h->count[b];
        if (left < 0) {
            return false;
        }
    }

    uint16_t code = 0;
    uint16_t off = 0;
    uint16_t next_off[HUFF_MAX_BITS + 1];
    for (uint32_t b = 1; b <= HUFF_MAX_BITS; ++b) {
        code = (uint16_t)((code + h->count[b - 1]) << 1);
        h->first_code[b] = code;
        h->offset[b] = off;
        next_off[b] = off;
        off = (uint16_t)(off + h->count[b]);
    }

    uint16_t cur_code[HUFF_MAX_BITS + 1];
    memcpy(cur_code, h->first_code, sizeof(cur_code));

    for (size_t sym = 0; sym < num_syms; ++sym) {
        uint8_t l = lengths[sym];
        if (l == 0) {
            continue;
        }
        uint16_t c = cur_code[l]++;
        h->symbols[next_off[l]++] = (uint16_t)sym;

        if (l <= HUFF_FAST_BITS) {
            uint32_t rev = (uint32_t)bitrev16(c) >> (16u - l);
            uint32_t step = 1u << l;
            uint16_t entry = (uint16_t)(((uint32_t)l << 12u) | (uint32_t)sym);
            for (uint32_t idx = rev; idx < HUFF_FAST_SIZE; idx += step) {
                h->fast[idx] = entry;
            }
        }
    }

    return true;
}

// Returns >= 0 for decoded symbol, -1 for corrupt code, -2 for truncated input.
CRG_INLINE int32_t huff_decode(bit_reader_t *br, const crg_huff_t *h) {
    if (CRG_UNLIKELY(h->max_bits == 0)) {
        return -1;
    }
    if (CRG_UNLIKELY(br->bitcnt < HUFF_MAX_BITS)) {
        br_refill(br);
    }
    if (CRG_UNLIKELY(br->bitcnt == 0)) {
        return -2;
    }

    uint16_t entry = h->fast[br->bitbuf & HUFF_FAST_MASK];
    if (CRG_LIKELY(entry != 0)) {
        uint32_t len = (uint32_t)(entry >> 12u);
        if (CRG_UNLIKELY(len > br->bitcnt)) {
            return -2;
        }
        br->bitbuf >>= len;
        br->bitcnt -= len;
        return (int32_t)(entry & 0x0FFFu);
    }

    if (h->max_bits <= HUFF_FAST_BITS) {
        return (br->bitcnt < h->max_bits) ? -2 : -1;
    }

    // Slow path for 10..15-bit codes
    uint32_t msb = (uint32_t)bitrev16((uint16_t)(br->bitbuf & 0x7FFFu)) >> 1u;
    for (uint32_t len = HUFF_FAST_BITS + 1u; len <= h->max_bits; ++len) {
        uint32_t cnt = h->count[len];
        if (cnt == 0) {
            continue;
        }
        uint32_t cand = msb >> (HUFF_MAX_BITS - len);
        uint32_t fc = h->first_code[len];
        if (cand >= fc && cand < fc + cnt) {
            if (CRG_UNLIKELY(len > br->bitcnt)) {
                return -2;
            }
            br->bitbuf >>= len;
            br->bitcnt -= len;
            return (int32_t)h->symbols[h->offset[len] + (cand - fc)];
        }
    }
    return (br->bitcnt < h->max_bits) ? -2 : -1;
}

static bool build_fixed_huff(crg_huff_t *litlen, crg_huff_t *dist) {
    uint8_t ll_lens[288];
    for (size_t i = 0; i <= 143; ++i) {
        ll_lens[i] = 8;
    }
    for (size_t i = 144; i <= 255; ++i) {
        ll_lens[i] = 9;
    }
    for (size_t i = 256; i <= 279; ++i) {
        ll_lens[i] = 7;
    }
    for (size_t i = 280; i <= 287; ++i) {
        ll_lens[i] = 8;
    }
    uint8_t d_lens[32];
    memset(d_lens, 5, sizeof(d_lens));
    return huff_build(litlen, ll_lens, 288, false) && huff_build(dist, d_lens, 32, false);
}

static crg_decomp_status_t build_dynamic_huff(bit_reader_t *br, crg_huff_t *litlen,
                                              crg_huff_t *dist) {
    static constexpr uint8_t CL_ORDER[19] = {
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    };

    uint32_t hlit_raw = 0, hdist_raw = 0, hclen_raw = 0;
    if (!br_read_bits(br, 5, &hlit_raw) || !br_read_bits(br, 5, &hdist_raw) ||
        !br_read_bits(br, 4, &hclen_raw)) {
        return CRG_DECOMP_ERR_TRUNCATED;
    }

    size_t hlit = (size_t)hlit_raw + 257u;
    size_t hdist = (size_t)hdist_raw + 1u;
    size_t hclen = (size_t)hclen_raw + 4u;
    if (hlit > 286u || hdist > 32u || hclen > 19u) {
        return CRG_DECOMP_ERR_CORRUPT;
    }

    uint8_t cl_lens[19];
    memset(cl_lens, 0, sizeof(cl_lens));
    for (size_t i = 0; i < hclen; ++i) {
        uint32_t v = 0;
        if (!br_read_bits(br, 3, &v)) {
            return CRG_DECOMP_ERR_TRUNCATED;
        }
        cl_lens[CL_ORDER[i]] = (uint8_t)v;
    }

    crg_huff_t cl_huff;
    if (!huff_build(&cl_huff, cl_lens, 19, false)) {
        return CRG_DECOMP_ERR_CORRUPT;
    }

    uint8_t all_lens[286 + 32];
    size_t total = hlit + hdist;
    size_t idx = 0;
    while (idx < total) {
        int32_t sym = huff_decode(br, &cl_huff);
        if (sym == -2) {
            return CRG_DECOMP_ERR_TRUNCATED;
        }
        if (sym < 0 || sym > 18) {
            return CRG_DECOMP_ERR_CORRUPT;
        }
        if (sym < 16) {
            all_lens[idx++] = (uint8_t)sym;
        } else if (sym == 16) {
            if (idx == 0) {
                return CRG_DECOMP_ERR_CORRUPT;
            }
            uint32_t extra = 0;
            if (!br_read_bits(br, 2, &extra)) {
                return CRG_DECOMP_ERR_TRUNCATED;
            }
            size_t rep = (size_t)extra + 3u;
            if (idx + rep > total) {
                return CRG_DECOMP_ERR_CORRUPT;
            }
            uint8_t prev = all_lens[idx - 1];
            memset(all_lens + idx, prev, rep);
            idx += rep;
        } else if (sym == 17) {
            uint32_t extra = 0;
            if (!br_read_bits(br, 3, &extra)) {
                return CRG_DECOMP_ERR_TRUNCATED;
            }
            size_t rep = (size_t)extra + 3u;
            if (idx + rep > total) {
                return CRG_DECOMP_ERR_CORRUPT;
            }
            memset(all_lens + idx, 0, rep);
            idx += rep;
        } else {
            uint32_t extra = 0;
            if (!br_read_bits(br, 7, &extra)) {
                return CRG_DECOMP_ERR_TRUNCATED;
            }
            size_t rep = (size_t)extra + 11u;
            if (idx + rep > total) {
                return CRG_DECOMP_ERR_CORRUPT;
            }
            memset(all_lens + idx, 0, rep);
            idx += rep;
        }
    }

    // RFC 1951: End-of-block symbol (256) must be present in dynamic litlen tree
    if (all_lens[256] == 0) {
        return CRG_DECOMP_ERR_CORRUPT;
    }

    if (!huff_build(litlen, all_lens, hlit, false) ||
        !huff_build(dist, all_lens + hlit, hdist, true)) {
        return CRG_DECOMP_ERR_CORRUPT;
    }

    return CRG_DECOMP_OK;
}

static crg_decomp_status_t inflate_huff_block(bit_reader_t *br, const crg_huff_t *litlen,
                                              const crg_huff_t *dist_huff, decomp_out_t *out,
                                              size_t member_out_start) {
    static constexpr uint16_t LEN_BASE[29] = {
        3,  4,  5,  6,  7,  8,  9,  10, 11,  13,  15,  17,  19,  23, 27,
        31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
    };
    static constexpr uint8_t LEN_EXTRA[29] = {
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    };
    static constexpr uint16_t DIST_BASE[30] = {
        1,    2,    3,    4,    5,    7,    9,    13,    17,    25,
        33,   49,   65,   97,   129,  193,  257,  385,   513,   769,
        1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    };
    static constexpr uint8_t DIST_EXTRA[30] = {
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    };

    for (;;) {
        int32_t sym = huff_decode(br, litlen);
        if (CRG_UNLIKELY(sym < 0)) {
            return (sym == -2) ? CRG_DECOMP_ERR_TRUNCATED : CRG_DECOMP_ERR_CORRUPT;
        }
        if (sym < 256) {
            if (CRG_UNLIKELY(out->has_stop_after && out->len >= out->stop_after)) {
                out->stopped_early = true;
                return CRG_DECOMP_OK;
            }
            if (CRG_UNLIKELY(out->len == out->cap)) {
                crg_decomp_status_t st = decomp_out_reserve(out, 1u, br_bytes_consumed(br));
                if (st != CRG_DECOMP_OK) {
                    return st;
                }
            } else if (CRG_UNLIKELY(out->len + 1u > out->ratio_grace)) {
                crg_decomp_status_t st =
                    decomp_out_check_limits(out, out->len + 1u, br_bytes_consumed(br));
                if (st != CRG_DECOMP_OK) {
                    return st;
                }
            }
            out->data[out->len++] = (uint8_t)sym;
            continue;
        }
        if (sym == 256) {
            return CRG_DECOMP_OK;
        }
        if (CRG_UNLIKELY(sym > 285)) {
            return CRG_DECOMP_ERR_CORRUPT;
        }

        uint32_t lidx = (uint32_t)(sym - 257);
        uint32_t lextra = 0;
        if (LEN_EXTRA[lidx] > 0 && !br_read_bits(br, LEN_EXTRA[lidx], &lextra)) {
            return CRG_DECOMP_ERR_TRUNCATED;
        }
        size_t match_len = (size_t)LEN_BASE[lidx] + (size_t)lextra;

        int32_t dsym = huff_decode(br, dist_huff);
        if (CRG_UNLIKELY(dsym < 0)) {
            return (dsym == -2) ? CRG_DECOMP_ERR_TRUNCATED : CRG_DECOMP_ERR_CORRUPT;
        }
        if (CRG_UNLIKELY(dsym > 29)) {
            return CRG_DECOMP_ERR_CORRUPT;
        }

        uint32_t dextra = 0;
        if (DIST_EXTRA[dsym] > 0 && !br_read_bits(br, DIST_EXTRA[dsym], &dextra)) {
            return CRG_DECOMP_ERR_TRUNCATED;
        }
        size_t dist = (size_t)DIST_BASE[dsym] + (size_t)dextra;

        size_t member_avail = out->len - member_out_start;
        if (CRG_UNLIKELY(dist == 0 || dist > member_avail)) {
            return CRG_DECOMP_ERR_CORRUPT;
        }

        size_t copy_len = match_len;
        bool will_stop = false;
        if (CRG_UNLIKELY(out->has_stop_after)) {
            if (out->len >= out->stop_after) {
                out->stopped_early = true;
                return CRG_DECOMP_OK;
            }
            size_t rem = out->stop_after - out->len;
            if (copy_len >= rem) {
                copy_len = rem;
                will_stop = true;
            }
        }

        crg_decomp_status_t st = decomp_out_reserve(out, copy_len, br_bytes_consumed(br));
        if (CRG_UNLIKELY(st != CRG_DECOMP_OK)) {
            return st;
        }

        uint8_t *dst = out->data + out->len;
        const uint8_t *src = dst - dist;
        if (dist >= copy_len) {
            memcpy(dst, src, copy_len);
        } else if (dist == 1u) {
            memset(dst, src[0], copy_len);
        } else {
            for (size_t k = 0; k < copy_len; ++k) {
                dst[k] = src[k];
            }
        }
        out->len += copy_len;

        if (CRG_UNLIKELY(will_stop)) {
            out->stopped_early = true;
            return CRG_DECOMP_OK;
        }
    }
}

static crg_decomp_status_t inflate_deflate_stream(const uint8_t *in, size_t in_len, size_t *in_pos,
                                                  decomp_out_t *out, size_t member_out_start) {
    bit_reader_t br = {
        .in = in,
        .in_len = in_len,
        .in_pos = *in_pos,
        .bitbuf = 0,
        .bitcnt = 0,
    };

    for (;;) {
        uint32_t bfinal = 0, btype = 0;
        if (!br_read_bits(&br, 1, &bfinal) || !br_read_bits(&br, 2, &btype)) {
            return CRG_DECOMP_ERR_TRUNCATED;
        }

        if (btype == 0u) {
            // Stored (uncompressed) block
            br_align_byte(&br);
            if (br.in_pos + 4u > br.in_len) {
                return CRG_DECOMP_ERR_TRUNCATED;
            }
            uint16_t len = (uint16_t)((uint16_t)br.in[br.in_pos] |
                                      ((uint16_t)br.in[br.in_pos + 1] << 8u));
            uint16_t nlen = (uint16_t)((uint16_t)br.in[br.in_pos + 2] |
                                       ((uint16_t)br.in[br.in_pos + 3] << 8u));
            br.in_pos += 4u;
            if ((uint16_t)(len ^ nlen) != 0xFFFFu) {
                return CRG_DECOMP_ERR_CORRUPT;
            }
            if (br.in_pos + (size_t)len > br.in_len) {
                return CRG_DECOMP_ERR_TRUNCATED;
            }

            size_t copy_len = (size_t)len;
            bool will_stop = false;
            if (CRG_UNLIKELY(out->has_stop_after)) {
                if (out->len >= out->stop_after) {
                    out->stopped_early = true;
                    break;
                }
                size_t rem = out->stop_after - out->len;
                if (copy_len >= rem) {
                    copy_len = rem;
                    will_stop = true;
                }
            }

            if (copy_len > 0) {
                crg_decomp_status_t st = decomp_out_reserve(out, copy_len, br.in_pos + copy_len);
                if (st != CRG_DECOMP_OK) {
                    return st;
                }
                memcpy(out->data + out->len, br.in + br.in_pos, copy_len);
                out->len += copy_len;
            }
            br.in_pos += (size_t)len;
            if (will_stop) {
                out->stopped_early = true;
                break;
            }
        } else if (btype == 1u) {
            crg_huff_t litlen, dist_huff;
            if (!build_fixed_huff(&litlen, &dist_huff)) {
                return CRG_DECOMP_ERR_CORRUPT;
            }
            crg_decomp_status_t st =
                inflate_huff_block(&br, &litlen, &dist_huff, out, member_out_start);
            if (st != CRG_DECOMP_OK) {
                return st;
            }
            if (out->stopped_early) {
                break;
            }
        } else if (btype == 2u) {
            crg_huff_t litlen, dist_huff;
            crg_decomp_status_t st = build_dynamic_huff(&br, &litlen, &dist_huff);
            if (st != CRG_DECOMP_OK) {
                return st;
            }
            st = inflate_huff_block(&br, &litlen, &dist_huff, out, member_out_start);
            if (st != CRG_DECOMP_OK) {
                return st;
            }
            if (out->stopped_early) {
                break;
            }
        } else {
            return CRG_DECOMP_ERR_CORRUPT;
        }

        if (bfinal != 0u) {
            break;
        }
    }

    br_align_byte(&br);
    *in_pos = br.in_pos;
    return CRG_DECOMP_OK;
}

static uint32_t read_le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8u) | ((uint32_t)p[2] << 16u) |
           ((uint32_t)p[3] << 24u);
}

crg_decomp_status_t crg_gzip_decompress(const uint8_t *in, size_t in_len,
                                        const crg_decomp_opts_t *opts, uint8_t **out_buf,
                                        size_t *out_len) {
    *out_buf = nullptr;
    *out_len = 0;

    if (in == nullptr || in_len < 10u) {
        return CRG_DECOMP_ERR_TRUNCATED;
    }

    decomp_out_t out;
    decomp_out_init(&out, opts);

    if (out.has_stop_after && out.stop_after == 0) {
        return CRG_DECOMP_OK;
    }

    size_t pos = 0;
    size_t members = 0;

    while (pos < in_len) {
        size_t member_hdr_start = pos;
        if (pos + 10u > in_len) {
            free(out.data);
            return (members == 0) ? CRG_DECOMP_ERR_TRUNCATED : CRG_DECOMP_ERR_CORRUPT;
        }
        if (in[pos] != 0x1Fu || in[pos + 1] != 0x8Bu) {
            free(out.data);
            return CRG_DECOMP_ERR_CORRUPT;
        }
        if (in[pos + 2] != 8u) {
            free(out.data);
            return CRG_DECOMP_ERR_UNSUPPORTED;
        }
        uint8_t flg = in[pos + 3];
        if ((flg & 0xE0u) != 0u) {
            free(out.data);
            return CRG_DECOMP_ERR_CORRUPT;
        }
        pos += 10u;

        // Optional FEXTRA
        if ((flg & 0x04u) != 0u) {
            if (pos + 2u > in_len) {
                free(out.data);
                return CRG_DECOMP_ERR_TRUNCATED;
            }
            uint16_t xlen = (uint16_t)((uint16_t)in[pos] | ((uint16_t)in[pos + 1] << 8u));
            pos += 2u;
            if (pos + (size_t)xlen > in_len) {
                free(out.data);
                return CRG_DECOMP_ERR_TRUNCATED;
            }
            pos += (size_t)xlen;
        }

        // Optional FNAME (NUL-terminated)
        if ((flg & 0x08u) != 0u) {
            while (pos < in_len && in[pos] != 0u) {
                pos++;
            }
            if (pos >= in_len) {
                free(out.data);
                return CRG_DECOMP_ERR_TRUNCATED;
            }
            pos++; // skip NUL
        }

        // Optional FCOMMENT (NUL-terminated)
        if ((flg & 0x10u) != 0u) {
            while (pos < in_len && in[pos] != 0u) {
                pos++;
            }
            if (pos >= in_len) {
                free(out.data);
                return CRG_DECOMP_ERR_TRUNCATED;
            }
            pos++; // skip NUL
        }

        // Optional FHCRC (low 16 bits of header CRC32)
        if ((flg & 0x02u) != 0u) {
            if (pos + 2u > in_len) {
                free(out.data);
                return CRG_DECOMP_ERR_TRUNCATED;
            }
            uint16_t want_hcrc = (uint16_t)((uint16_t)in[pos] | ((uint16_t)in[pos + 1] << 8u));
            uint32_t got_hcrc = crg_crc32(0, in + member_hdr_start, pos - member_hdr_start);
            if ((uint16_t)(got_hcrc & 0xFFFFu) != want_hcrc) {
                free(out.data);
                return CRG_DECOMP_ERR_CORRUPT;
            }
            pos += 2u;
        }

        size_t member_out_start = out.len;
        crg_decomp_status_t st = inflate_deflate_stream(in, in_len, &pos, &out, member_out_start);
        if (st != CRG_DECOMP_OK) {
            free(out.data);
            return st;
        }

        if (out.stopped_early) {
            break;
        }

        // 8-byte RFC 1952 trailer: CRC32 + ISIZE
        if (pos + 8u > in_len) {
            free(out.data);
            return CRG_DECOMP_ERR_TRUNCATED;
        }
        uint32_t expected_crc = read_le32(in + pos);
        uint32_t expected_isize = read_le32(in + pos + 4u);
        pos += 8u;

        size_t member_out_len = out.len - member_out_start;
        uint32_t actual_crc =
            (member_out_len > 0) ? crg_crc32(0, out.data + member_out_start, member_out_len) : 0u;
        if (actual_crc != expected_crc || (uint32_t)member_out_len != expected_isize) {
            free(out.data);
            return CRG_DECOMP_ERR_CORRUPT;
        }

        members++;
    }

    *out_buf = out.data;
    *out_len = out.len;
    return CRG_DECOMP_OK;
}

/* ============================================================================
 * Lazy dlopen libzstd Streaming Decompressor (zero link-time dependency)
 * ============================================================================ */

#if CRG_ZSTD_DLOPEN

typedef struct ZSTD_DStream_s ZSTD_DStream;

typedef struct {
    const void *src;
    size_t size;
    size_t pos;
} crg_zstd_inbuf_t;

typedef struct {
    void *dst;
    size_t size;
    size_t pos;
} crg_zstd_outbuf_t;

typedef struct {
    bool loaded;
    ZSTD_DStream *(*create_dstream)(void);
    size_t (*free_dstream)(ZSTD_DStream *);
    size_t (*init_dstream)(ZSTD_DStream *);
    size_t (*decompress_stream)(ZSTD_DStream *, crg_zstd_outbuf_t *, crg_zstd_inbuf_t *);
    unsigned (*is_error)(size_t);
} crg_zstd_api_t;

static crg_zstd_api_t g_zstd = {0};
static pthread_once_t g_zstd_once = PTHREAD_ONCE_INIT;

static bool zstd_bind_sym(void *handle, const char *name, void *fn_slot, size_t fn_size) {
    void *sym = dlsym(handle, name);
    if (sym == nullptr || fn_size != sizeof(void *)) {
        return false;
    }
    memcpy(fn_slot, &sym, sizeof(void *));
    return true;
}

static bool zstd_load_from_handle(void *handle, crg_zstd_api_t *api) {
#define CRG_LOAD_ZSTD(field, sym_name)                                                             \
    do {                                                                                           \
        if (!zstd_bind_sym(handle, (sym_name), &api->field, sizeof(api->field))) {                 \
            return false;                                                                          \
        }                                                                                          \
    } while (0)

    CRG_LOAD_ZSTD(create_dstream, "ZSTD_createDStream");
    CRG_LOAD_ZSTD(free_dstream, "ZSTD_freeDStream");
    CRG_LOAD_ZSTD(init_dstream, "ZSTD_initDStream");
    CRG_LOAD_ZSTD(decompress_stream, "ZSTD_decompressStream");
    CRG_LOAD_ZSTD(is_error, "ZSTD_isError");

#undef CRG_LOAD_ZSTD
    api->loaded = true;
    return true;
}

static void zstd_load_once(void) {
    static const char *const candidates[] = {
#if defined(__APPLE__)
        "libzstd.1.dylib",
        "libzstd.dylib",
        "/opt/homebrew/lib/libzstd.1.dylib",
        "/opt/homebrew/lib/libzstd.dylib",
        "/usr/local/lib/libzstd.1.dylib",
        "/usr/local/lib/libzstd.dylib",
#else
        "libzstd.so.1",
        "libzstd.so",
#endif
    };

    for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i) {
        void *handle = dlopen(candidates[i], RTLD_LAZY | RTLD_LOCAL);
        if (handle == nullptr) {
            continue;
        }
        crg_zstd_api_t tmp = {0};
        if (zstd_load_from_handle(handle, &tmp)) {
            g_zstd = tmp;
            return;
        }
    }
}

bool crg_zstd_available(void) {
    pthread_once(&g_zstd_once, zstd_load_once);
    return g_zstd.loaded;
}

crg_decomp_status_t crg_zstd_decompress(const uint8_t *in, size_t in_len,
                                        const crg_decomp_opts_t *opts, uint8_t **out_buf,
                                        size_t *out_len) {
    *out_buf = nullptr;
    *out_len = 0;

    if (!crg_zstd_available()) {
        return CRG_DECOMP_ERR_NO_ZSTD;
    }
    if (in == nullptr || in_len < 4u) {
        return CRG_DECOMP_ERR_TRUNCATED;
    }

    decomp_out_t out;
    decomp_out_init(&out, opts);

    if (out.has_stop_after && out.stop_after == 0) {
        return CRG_DECOMP_OK;
    }

    ZSTD_DStream *ds = g_zstd.create_dstream();
    if (ds == nullptr) {
        return CRG_DECOMP_ERR_OOM;
    }
    size_t init_ret = g_zstd.init_dstream(ds);
    if (g_zstd.is_error(init_ret)) {
        g_zstd.free_dstream(ds);
        return CRG_DECOMP_ERR_CORRUPT;
    }

    crg_zstd_inbuf_t zin = {
        .src = in,
        .size = in_len,
        .pos = 0,
    };

    constexpr size_t ZSTD_CHUNK = 65536u;
    size_t last_ret = 1u;

    while (zin.pos < zin.size || last_ret != 0u) {
        size_t chunk = ZSTD_CHUNK;
        if (out.has_stop_after) {
            if (out.len >= out.stop_after) {
                out.stopped_early = true;
                break;
            }
            size_t rem = out.stop_after - out.len;
            if (chunk > rem) {
                chunk = rem;
            }
        }
        size_t max_add = (out.max_output > out.len) ? (out.max_output - out.len) : 0u;
        if (max_add == 0u) {
            // Check whether zstd actually needs to emit more bytes
            size_t prev_pos = zin.pos;
            uint8_t probe[1];
            crg_zstd_outbuf_t zprobe = {.dst = probe, .size = 1u, .pos = 0};
            size_t pret = g_zstd.decompress_stream(ds, &zprobe, &zin);
            if (g_zstd.is_error(pret)) {
                g_zstd.free_dstream(ds);
                free(out.data);
                return CRG_DECOMP_ERR_CORRUPT;
            }
            if (zprobe.pos > 0u) {
                g_zstd.free_dstream(ds);
                free(out.data);
                return CRG_DECOMP_ERR_LIMIT;
            }
            last_ret = pret;
            if (pret == 0u && zin.pos >= zin.size) {
                break;
            }
            if (zin.pos == prev_pos && pret != 0u) {
                g_zstd.free_dstream(ds);
                free(out.data);
                return CRG_DECOMP_ERR_TRUNCATED;
            }
            continue;
        }
        if (chunk > max_add) {
            chunk = max_add;
        }

        size_t need = out.len + chunk;
        if (need > out.cap) {
            size_t ncap = (out.cap == 0) ? ZSTD_CHUNK : out.cap;
            while (ncap < need) {
                if (ckd_mul(&ncap, ncap, (size_t)2)) {
                    ncap = need;
                    break;
                }
            }
            if (ncap > out.max_output) {
                ncap = out.max_output;
            }
            uint8_t *nd = (uint8_t *)realloc(out.data, ncap);
            if (nd == nullptr) {
                g_zstd.free_dstream(ds);
                free(out.data);
                return CRG_DECOMP_ERR_OOM;
            }
            out.data = nd;
            out.cap = ncap;
        }

        size_t prev_in_pos = zin.pos;
        crg_zstd_outbuf_t zout = {
            .dst = out.data + out.len,
            .size = chunk,
            .pos = 0,
        };
        last_ret = g_zstd.decompress_stream(ds, &zout, &zin);
        if (g_zstd.is_error(last_ret)) {
            g_zstd.free_dstream(ds);
            free(out.data);
            return CRG_DECOMP_ERR_CORRUPT;
        }
        out.len += zout.pos;

        crg_decomp_status_t lim = decomp_out_check_limits(&out, out.len, zin.pos);
        if (lim != CRG_DECOMP_OK) {
            g_zstd.free_dstream(ds);
            free(out.data);
            return lim;
        }

        if (out.has_stop_after && out.len >= out.stop_after) {
            out.stopped_early = true;
            break;
        }

        if (zout.pos == 0u && zin.pos == prev_in_pos && last_ret != 0u) {
            // No forward progress -> truncated frame
            g_zstd.free_dstream(ds);
            free(out.data);
            return CRG_DECOMP_ERR_TRUNCATED;
        }
    }

    g_zstd.free_dstream(ds);

    if (!out.stopped_early && last_ret != 0u) {
        free(out.data);
        return CRG_DECOMP_ERR_TRUNCATED;
    }

    *out_buf = out.data;
    *out_len = out.len;
    return CRG_DECOMP_OK;
}

#else

bool crg_zstd_available(void) {
    return false;
}

crg_decomp_status_t crg_zstd_decompress(const uint8_t *in, size_t in_len,
                                        const crg_decomp_opts_t *opts, uint8_t **out_buf,
                                        size_t *out_len) {
    (void)in;
    (void)in_len;
    (void)opts;
    *out_buf = nullptr;
    *out_len = 0;
    return CRG_DECOMP_ERR_NO_ZSTD;
}

#endif

crg_decomp_status_t crg_decompress(crg_comp_kind_t kind, const uint8_t *in, size_t in_len,
                                   const crg_decomp_opts_t *opts, uint8_t **out_buf,
                                   size_t *out_len) {
    switch (kind) {
    case CRG_COMP_GZIP:
        return crg_gzip_decompress(in, in_len, opts, out_buf, out_len);
    case CRG_COMP_ZSTD:
        return crg_zstd_decompress(in, in_len, opts, out_buf, out_len);
    case CRG_COMP_NONE:
    default:
        *out_buf = nullptr;
        *out_len = 0;
        return CRG_DECOMP_ERR_UNSUPPORTED;
    }
}
