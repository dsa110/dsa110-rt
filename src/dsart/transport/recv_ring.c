/*
 * recv_ring.c — POSIX-shm SPMC sparse receive ring (M4a chunk 4).
 *
 * Implements the CONC-1 contract from plan §4.4 lines 1463-1475.
 *
 * Layout overview
 * ===============
 *
 * The shm segment contains:
 *   [rx_ring_header (4 KiB padded)] [COO slot data]
 *
 * COO slot data is logically:
 *   [N_corr, N_coarse_DM, T_buf_samples, N_filled_per_corr * bytes_per_cell]
 *   plus per-slot scale/offset/validity sidecars immediately after each
 *   cell block.
 *
 * Slot layout per (corr, dm, t)  [VERSION 2, M7.4 — adds scale/offset]:
 *   offset 0              : payload (N_filled * bytes_per_cell bytes)
 *   offset N_filled*bpc   : float32 scale  (dequant: x = scale*q + offset_re/im)
 *   offset N_filled*bpc+4 : float32 offset (shared re/im — wire convention,
 *                                           symmetric cint8 → offset == 0)
 *   offset N_filled*bpc+8 : uint16 validity_flags
 *   total slot size       : N_filled*bpc + 10  (rounded up to 8 B alignment
 *                                               → +2 B padding worst case)
 *
 *   M7.4 motivation: the corr-side TX computes per-(cube, dm, t_idx) scale
 *   over the FILLED cells only (tx.py::_compute_scale_offset; symmetric
 *   cint8 ⇒ offset == 0). The search-side dense-scatter MUST dequantise
 *   each ring slot with the SAME scale that was used to encode it,
 *   otherwise per-slot dynamic range collapses. We persist the scale and
 *   offset into the ring slot as a sidecar so the search consumer
 *   (rx_ring_assemble_dense_block) can produce a per-(corr, t) dequant
 *   sidecar for the GPU imager. Prior to v2 the slot only carried the
 *   payload bytes + uint16 vf; M7.4_PLAN_FIXES.md and the comment block
 *   above `rx_ring_assemble_validity_block` (this file) called out the
 *   gap explicitly.
 *
 * Atomic write protocol (CONC-1 §4.4 line 1469; v2 amend):
 *   1. Write payload bytes.
 *   2. Store scale + offset (plain stores — atomicity is established by
 *      the validity_flags release store that follows; the consumer
 *      ALWAYS acquires on validity before reading scale/offset).
 *   3. Store validity_flags to slot header via atomic store release.
 *   4. Increment write_seq_per_corr[corr] with atomic store release.
 *
 * Compute reads write_seq_per_corr[corr] with atomic load acquire before
 * reading payload bytes, ensuring the compiler + CPU see the payload write
 * before the seq increment.
 *
 * SPMC: 1 writer (RX), N_compute=2 readers. RX never reads
 * read_seq_per_compute[] (plan §4.4 line 1471).
 *
 * Build: compiled via setuptools as _recv_ring extension (pyproject.toml).
 */

#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <stddef.h>
#include <time.h>
#include <unistd.h>

#include "recv_ring.h"

/* Try POSIX shm_open / shm_unlink from <sys/mman.h> (Linux). */
#ifndef SHM_NAME_MAX
#define SHM_NAME_MAX 255
#endif

/* -----------------------------------------------------------------------
 * Constants matching the plan contract
 * ---------------------------------------------------------------------- */
#define RX_RING_MAGIC    UINT32_C(0xD5A1107E)  /* "DSA110 7E" */
/* M7.4 amend (2026-05-20): bump RX_RING_VERSION to 2. The v2 slot layout
 * stores per-slot scale (f32) + offset (f32) immediately after the
 * payload bytes and before the uint16 validity_flags. Old (v1) attached
 * consumers will fail the version check at attach time — by design;
 * mixed-version producers/consumers cannot share the same shm. The
 * orchestrator-level cleanup (_m72_*_cleanup.sh) clears stale shm
 * segments on every fleet redeploy. */
/* n_sub amend (2026-09-23): bump to 3. The per-corr header arrays were
 * sized [16]; with sub-band streams (n_corr = 16 * n_sub = 64) stream
 * >= 16 wrote over read_seq / overrun / slot_stride / data_offset. They
 * are now [RX_RING_MAX_CORR]; the offsets moved, so a v2 peer must be
 * refused at attach. */
#define RX_RING_VERSION  UINT32_C(3)
#define RX_RING_MAX_CORR 64
#define N_COMPUTE        2                      /* plan §4.4 line 1471 */
#define HEADER_SIZE      4096                   /* 4 KiB header block */
#define CACHE_LINE       64

/* Sidecar byte sizes per slot (v2). Wire convention: symmetric cint8 →
 * offset == 0 for both re and im; we still ship offset on the wire (one
 * f32 in the ProdFrameHeader, mirrored here) so the dequant rule is
 * uniformly ``x = scale * q + offset`` regardless of quantiser choice. */
#define SCALE_OFFSET_BYTES (2u * sizeof(float))    /* 8 */
#define VF_BYTES           sizeof(uint16_t)        /* 2 */

/* Validity-flags bit positions (plan §4.4 line 1470). */
#define VF_DATA_PRESENT     (1 << 0)
#define VF_PATTERN_MISMATCH (1 << 1)
#define VF_RESERVED_B2      (1 << 2)
#define VF_RESERVED_B3      (1 << 3)
#define VF_RX_OVERRUN       (1 << 4)
#define VF_RFI_WARMING_UP   (1 << 5)

/* -----------------------------------------------------------------------
 * rx_ring_header — 4 KiB block at shm base
 *
 * All uint64 fields are 8-byte aligned and accessed via __atomic_*_n
 * (release/acquire) per the CONC-1 contract.
 * ---------------------------------------------------------------------- */
typedef struct __attribute__((packed)) rx_ring_header {
    /* Magic + version + dimensions */
    uint32_t magic;                      /* 0xD5A1107E */
    uint32_t version;                    /* 1 */
    uint32_t n_corr;                     /* 16 * n_sub, <= RX_RING_MAX_CORR */
    uint32_t n_coarse_dm;
    uint32_t t_buf_samples;
    uint32_t n_filled_per_corr;
    uint32_t bytes_per_cell;             /* 2 (cint8 cplx) or 4 (cfp16 cplx) */
    uint32_t _pad0;                      /* align next field to 8 B */

    /* Per-corr write sequence (atomic; release on write) */
    uint64_t write_seq_per_corr[RX_RING_MAX_CORR];     /* offset 32 */

    /* Per-compute-half read sequence (read by compute; NOT read by RX) */
    uint64_t read_seq_per_compute[N_COMPUTE]; /* offset 32 + 64*8 = 544 */

    /* Per-corr wrap counters */
    uint64_t wrap_counter_per_corr[RX_RING_MAX_CORR]; /* offset 560 */

    /* Per-consumer overrun counters [N_compute] */
    uint64_t overrun_count_per_compute[N_COMPUTE]; /* offset 1072 */

    /* Slot stride in bytes (per (dm, t) step for a given corr) */
    uint64_t slot_stride_bytes;          /* offset 1088 */

    /* Total data section offset from shm base */
    uint64_t data_offset;               /* offset 1096 */

    /* Padding to fill out 4 KiB */
    uint8_t _pad1[HEADER_SIZE - 1104];
} rx_ring_header_t;

_Static_assert(sizeof(rx_ring_header_t) == HEADER_SIZE,
               "rx_ring_header_t size must be exactly 4096 bytes");

/* -----------------------------------------------------------------------
 * rx_ring — opaque handle
 * ---------------------------------------------------------------------- */
typedef struct rx_ring {
    rx_ring_header_t *hdr;    /* points to shm base */
    void             *data;   /* points to hdr + HEADER_SIZE */
    size_t            shm_size;
    int               shm_fd;
    char              shm_name[SHM_NAME_MAX + 1];
    int               owner;  /* 1 = created; 0 = attached read-only */
} rx_ring_t;

/* -----------------------------------------------------------------------
 * Internal helpers
 * ---------------------------------------------------------------------- */

static inline size_t
_slot_stride(uint32_t n_filled, uint32_t bytes_per_cell)
{
    /* payload + f32 scale + f32 offset + uint16 validity_flags,
     * padded to 8-byte boundary (v2 layout). */
    size_t raw = (size_t)n_filled * bytes_per_cell
                 + SCALE_OFFSET_BYTES
                 + VF_BYTES;
    return (raw + 7) & ~(size_t)7;
}

static inline size_t
_ring_data_size(uint32_t n_corr, uint32_t n_coarse_dm,
                uint32_t t_buf, uint32_t n_filled, uint32_t bpc)
{
    return (size_t)n_corr * n_coarse_dm * t_buf * _slot_stride(n_filled, bpc);
}

static inline void *
_slot_ptr(rx_ring_t *ring, uint32_t corr, uint32_t dm, uint32_t t)
{
    rx_ring_header_t *h = ring->hdr;
    uint32_t t_idx = t % h->t_buf_samples;
    size_t offset = ((size_t)corr * h->n_coarse_dm * h->t_buf_samples
                     + (size_t)dm  * h->t_buf_samples
                     + (size_t)t_idx) * h->slot_stride_bytes;
    return (uint8_t *)ring->data + offset;
}

static inline size_t
_payload_bytes(const rx_ring_header_t *h)
{
    return (size_t)h->n_filled_per_corr * h->bytes_per_cell;
}

static inline float *
_scale_ptr(rx_ring_t *ring, uint32_t corr, uint32_t dm, uint32_t t)
{
    uint8_t *slot = (uint8_t *)_slot_ptr(ring, corr, dm, t);
    return (float *)(slot + _payload_bytes(ring->hdr));
}

static inline float *
_offset_ptr(rx_ring_t *ring, uint32_t corr, uint32_t dm, uint32_t t)
{
    uint8_t *slot = (uint8_t *)_slot_ptr(ring, corr, dm, t);
    return (float *)(slot + _payload_bytes(ring->hdr) + sizeof(float));
}

static inline uint16_t *
_vf_ptr(rx_ring_t *ring, uint32_t corr, uint32_t dm, uint32_t t)
{
    uint8_t *slot = (uint8_t *)_slot_ptr(ring, corr, dm, t);
    return (uint16_t *)(slot
                        + _payload_bytes(ring->hdr)
                        + SCALE_OFFSET_BYTES);
}

/* -----------------------------------------------------------------------
 * Public API: create / attach / destroy
 * ---------------------------------------------------------------------- */

/*
 * rx_ring_open_or_create — create (owner=1) or attach (owner=0).
 *
 * If owner=1, initialises the header + zeroes the data section.
 * If owner=0, maps read-only and validates magic/version/dims.
 *
 * Returns: pointer to a heap-allocated rx_ring_t on success, NULL on error.
 * Writes a human-readable error message to errbuf (if non-NULL).
 */
rx_ring_t *
rx_ring_open_or_create(
    const char *name,
    uint32_t    n_corr,
    uint32_t    n_coarse_dm,
    uint32_t    t_buf_samples,
    uint32_t    n_filled_per_corr,
    uint32_t    bytes_per_cell,  /* 2 or 4 */
    int         owner,           /* 1 = create/writer; 0 = attach/reader */
    char       *errbuf,
    size_t      errbuf_len
)
{
#define ERRF(fmt, ...) do { \
    if (errbuf && errbuf_len > 0) \
        snprintf(errbuf, errbuf_len, fmt, ##__VA_ARGS__); \
} while (0)

    if (!name || name[0] == '\0') {
        ERRF("rx_ring_open_or_create: name is empty");
        return NULL;
    }
    if (bytes_per_cell != 2 && bytes_per_cell != 4) {
        ERRF("bytes_per_cell must be 2 or 4, got %u", bytes_per_cell);
        return NULL;
    }
    if (n_corr == 0 || n_corr > RX_RING_MAX_CORR) {
        ERRF("n_corr must be in [1, %u], got %u", RX_RING_MAX_CORR, n_corr);
        return NULL;
    }

    rx_ring_t *ring = (rx_ring_t *)calloc(1, sizeof(rx_ring_t));
    if (!ring) {
        ERRF("out of memory");
        return NULL;
    }

    strncpy(ring->shm_name, name, SHM_NAME_MAX);
    ring->shm_name[SHM_NAME_MAX] = '\0';
    ring->owner = owner;

    size_t data_size = _ring_data_size(
        n_corr, n_coarse_dm, t_buf_samples, n_filled_per_corr, bytes_per_cell
    );
    ring->shm_size = HEADER_SIZE + data_size;

    /* CONSUMER WRITE PATHS:
     *   rx_ring_read_slot bumps overrun_count_per_compute[half] on overrun
     *   rx_ring_update_read_seq writes read_seq_per_compute[half] on every
     *   cube release.
     * Neither field is writable through PROT_READ — a "read-only" attach
     * therefore segfaults on the first overrun/release. We open the fd
     * O_RDWR and map PROT_READ|PROT_WRITE on both sides. The OS-level
     * isolation between writer and consumer is intentionally weak: the
     * SPMC contract is enforced by the C atomic protocol, not by
     * mmap protection bits.
     */
    int oflags = owner ? (O_CREAT | O_RDWR) : O_RDWR;
    mode_t mode = owner ? 0660 : 0;

    ring->shm_fd = shm_open(name, oflags, mode);
    if (ring->shm_fd < 0) {
        ERRF("shm_open(%s): %s", name, strerror(errno));
        free(ring);
        return NULL;
    }

    if (owner) {
        if (ftruncate(ring->shm_fd, (off_t)ring->shm_size) < 0) {
            ERRF("ftruncate: %s", strerror(errno));
            close(ring->shm_fd);
            free(ring);
            return NULL;
        }
    }

    int prot = PROT_READ | PROT_WRITE;
    int flags = MAP_SHARED;

    void *base = mmap(NULL, ring->shm_size, prot, flags, ring->shm_fd, 0);
    if (base == MAP_FAILED) {
        ERRF("mmap: %s", strerror(errno));
        close(ring->shm_fd);
        free(ring);
        return NULL;
    }

    ring->hdr  = (rx_ring_header_t *)base;
    ring->data = (uint8_t *)base + HEADER_SIZE;

    if (owner) {
        /* Zero-init header + data. */
        memset(base, 0, ring->shm_size);

        /* Fill header. */
        ring->hdr->magic             = RX_RING_MAGIC;
        ring->hdr->version           = RX_RING_VERSION;
        ring->hdr->n_corr            = n_corr;
        ring->hdr->n_coarse_dm       = n_coarse_dm;
        ring->hdr->t_buf_samples     = t_buf_samples;
        ring->hdr->n_filled_per_corr = n_filled_per_corr;
        ring->hdr->bytes_per_cell    = bytes_per_cell;
        ring->hdr->slot_stride_bytes = (uint64_t)_slot_stride(
            n_filled_per_corr, bytes_per_cell
        );
        ring->hdr->data_offset       = (uint64_t)HEADER_SIZE;

        /* Ensure header writes are visible before any slot writes. */
        atomic_thread_fence(memory_order_release);
    } else {
        /* Validate existing header. */
        uint32_t magic = __atomic_load_n(&ring->hdr->magic, __ATOMIC_ACQUIRE);
        if (magic != RX_RING_MAGIC) {
            ERRF("bad magic: 0x%08x", magic);
            munmap(base, ring->shm_size);
            close(ring->shm_fd);
            free(ring);
            return NULL;
        }
        uint32_t ver = ring->hdr->version;
        if (ver != RX_RING_VERSION) {
            ERRF("bad version: %u", ver);
            munmap(base, ring->shm_size);
            close(ring->shm_fd);
            free(ring);
            return NULL;
        }
    }

    return ring;
#undef ERRF
}


/*
 * rx_ring_close — unmap the shm segment; close fd. Does NOT unlink.
 */
void
rx_ring_close(rx_ring_t *ring)
{
    if (!ring) return;
    if (ring->hdr)
        munmap(ring->hdr, ring->shm_size);
    if (ring->shm_fd >= 0)
        close(ring->shm_fd);
    free(ring);
}


/*
 * rx_ring_unlink — remove the shm name from the namespace.
 * Call after rx_ring_close.
 */
int
rx_ring_unlink(const char *name)
{
    return shm_unlink(name);
}


/* -----------------------------------------------------------------------
 * Public API: write slot (RX side)
 * ---------------------------------------------------------------------- */

/*
 * rx_ring_write_slot — write one assembled COO slot (v2 layout, M7.4).
 *
 * CONC-1 atomic write protocol (v2 amend):
 *   1. Copy payload bytes to slot.
 *   2. Store per-slot scale + offset (plain stores; the release-store on
 *      validity_flags below establishes happens-before for the consumer's
 *      acquire load of validity).
 *   3. Atomic store (release) validity_flags.
 *   4. Atomic increment (release) write_seq_per_corr[corr].
 *
 * t_seq is the absolute sequence number; we index by t_seq % T_buf.
 *
 * Args:
 *   ring, corr, dm, t_seq, payload, payload_bytes, validity_flags — same
 *       as the v1 API.
 *   scale, offset                                                 — per-slot
 *       dequant parameters from the ProdFrame header (tx.py::
 *       _compute_scale_offset). The consumer's dequant rule is
 *       ``cell_f32 = scale * cint8 + offset``; for the standard
 *       symmetric cint8 path ``offset == 0``. Pass 0.0f / 0.0f for the
 *       legacy "no dequant info" case (validity drops to "stale" on the
 *       consumer side because dequant would be ambiguous).
 */
int
rx_ring_write_slot(
    rx_ring_t  *ring,
    uint32_t    corr,
    uint32_t    dm,
    uint64_t    t_seq,         /* absolute sequence; slot = t_seq % T_buf */
    const void *payload,
    size_t      payload_bytes,
    float       scale,
    float       offset,
    uint16_t    validity_flags
)
{
    if (!ring || !ring->hdr) return -1;
    rx_ring_header_t *h = ring->hdr;
    if (corr >= h->n_corr || dm >= h->n_coarse_dm) return -1;

    uint32_t t_idx = (uint32_t)(t_seq % h->t_buf_samples);
    void *slot = _slot_ptr(ring, corr, dm, t_idx);
    float *scp = _scale_ptr(ring, corr, dm, t_idx);
    float *offp = _offset_ptr(ring, corr, dm, t_idx);
    uint16_t *vfp = _vf_ptr(ring, corr, dm, t_idx);

    size_t expected = _payload_bytes(h);
    if (payload && payload_bytes > 0) {
        size_t copy_bytes = payload_bytes < expected ? payload_bytes : expected;
        memcpy(slot, payload, copy_bytes);
        if (copy_bytes < expected)
            memset((uint8_t *)slot + copy_bytes, 0, expected - copy_bytes);
    } else {
        memset(slot, 0, expected);
    }

    /* Step 2: persist per-slot dequant parameters. Plain stores; the
     * RELEASE store on validity_flags below sequences this BEFORE any
     * consumer acquires the slot. */
    *scp = scale;
    *offp = offset;

    /* Step 3: atomic store validity_flags (release). */
    __atomic_store_n(vfp, validity_flags, __ATOMIC_RELEASE);

    /* Step 4: atomic increment write_seq_per_corr (release). */
    __atomic_fetch_add(&h->write_seq_per_corr[corr], 1, __ATOMIC_RELEASE);

    /* Advance wrap counter if we've wrapped around T_buf. */
    if (t_idx == 0 && t_seq > 0)
        __atomic_fetch_add(&h->wrap_counter_per_corr[corr], 1, __ATOMIC_RELEASE);

    return 0;
}


/* -----------------------------------------------------------------------
 * Public API: read slot (compute side)
 * ---------------------------------------------------------------------- */

/*
 * rx_ring_read_slot — read one COO slot and its validity_flags.
 *
 * Uses acquire semantics on read_seq_check (the write_seq_per_corr value)
 * to ensure payload bytes are visible before reading them.
 *
 * out_payload: caller-provided buffer, at least n_filled * bytes_per_cell bytes.
 * out_validity: filled with the slot's validity_flags.
 *
 * Returns 0 on success, -1 on error.
 *
 * Compute callers MUST call rx_ring_update_read_seq after consuming the
 * slot to advance their own read_seq_per_compute[compute_half].
 */
int
rx_ring_read_slot(
    rx_ring_t *ring,
    uint32_t   corr,
    uint32_t   dm,
    uint64_t   t_seq,
    uint32_t   compute_half,   /* 0 or 1 */
    void      *out_payload,
    size_t     out_payload_bytes,
    uint16_t  *out_validity
)
{
    if (!ring || !ring->hdr) return -1;
    rx_ring_header_t *h = ring->hdr;
    if (corr >= h->n_corr || dm >= h->n_coarse_dm) return -1;
    if (compute_half >= N_COMPUTE) return -1;

    /* Acquire load on write_seq to synchronise with the writer's release
     * store (plan §4.4 line 1469). */
    uint64_t wseq = __atomic_load_n(&h->write_seq_per_corr[corr], __ATOMIC_ACQUIRE);

    /* Check for overrun: if write_seq advanced past t_seq + T_buf, the slot
     * was overwritten. */
    if (wseq > t_seq + h->t_buf_samples) {
        /* Overrun: bump counter for this compute half. */
        __atomic_fetch_add(
            &h->overrun_count_per_compute[compute_half], 1, __ATOMIC_RELAXED
        );
        if (out_validity) *out_validity = VF_RX_OVERRUN;
        return -1;
    }

    uint32_t t_idx = (uint32_t)(t_seq % h->t_buf_samples);
    void *slot = _slot_ptr(ring, corr, dm, t_idx);
    uint16_t *vfp = _vf_ptr(ring, corr, dm, t_idx);

    /* Read validity_flags with acquire. */
    uint16_t vf = __atomic_load_n(vfp, __ATOMIC_ACQUIRE);
    if (out_validity) *out_validity = vf;

    if (out_payload && out_payload_bytes > 0) {
        size_t slot_data_bytes = (size_t)h->n_filled_per_corr * h->bytes_per_cell;
        size_t copy_bytes =
            out_payload_bytes < slot_data_bytes ? out_payload_bytes : slot_data_bytes;
        memcpy(out_payload, slot, copy_bytes);
    }

    return 0;
}


/*
 * rx_ring_update_read_seq — advance a compute reader's read sequence.
 */
void
rx_ring_update_read_seq(
    rx_ring_t *ring,
    uint32_t   compute_half,
    uint64_t   new_read_seq
)
{
    if (!ring || !ring->hdr) return;
    if (compute_half >= N_COMPUTE) return;
    __atomic_store_n(
        &ring->hdr->read_seq_per_compute[compute_half],
        new_read_seq,
        __ATOMIC_RELEASE
    );
}


/*
 * rx_ring_get_write_seq — read current write_seq_per_corr[corr] (acquire).
 */
uint64_t
rx_ring_get_write_seq(rx_ring_t *ring, uint32_t corr)
{
    if (!ring || !ring->hdr || corr >= ring->hdr->n_corr) return 0;
    return __atomic_load_n(&ring->hdr->write_seq_per_corr[corr], __ATOMIC_ACQUIRE);
}


/*
 * rx_ring_get_overrun_count — per-compute-half overrun counter.
 */
uint64_t
rx_ring_get_overrun_count(rx_ring_t *ring, uint32_t compute_half)
{
    if (!ring || !ring->hdr || compute_half >= N_COMPUTE) return 0;
    return __atomic_load_n(
        &ring->hdr->overrun_count_per_compute[compute_half], __ATOMIC_ACQUIRE
    );
}


/*
 * rx_ring_memset_data — zero-fill entire data section (cmd: prepare).
 * Must only be called by the RX (owner) process.
 */
void
rx_ring_memset_data(rx_ring_t *ring)
{
    if (!ring || !ring->hdr || !ring->owner) return;
    memset(ring->data, 0, ring->shm_size - HEADER_SIZE);
    atomic_thread_fence(memory_order_release);
}


/*
 * rx_ring_assemble_validity_block — batched validity-walk over a cube's
 * detector window.
 *
 * Replaces the ~16K Python-level rx_ring_read_slot calls per cube that
 * ProductionRxRingSource._assemble_cube used to do (M7.2 hot path —
 * search_compute observed 0.12 cubes/s on n01 with the Python loop vs
 * the 7.45 cubes/s production target). We do NOT memcpy payloads: the
 * M7.2 bring-up consumer hands a pre-allocated zero-filled per-chgroup
 * streams cache to the downstream CubePipeline (synthetic TX ships
 * all-zero payloads), so only the per-slot vf flags are needed to
 * compute the validity_mask. M7.4 will add a companion
 * rx_ring_assemble_dense_block that ALSO scatters quantised cells into
 * the dense per-chgroup grid using a pattern_id-keyed LUT.
 *
 * Semantics MIRROR ProductionRxRingSource._assemble_cube exactly:
 *
 *   For each (corr, dm, t) with bit dm set in coarse_dm_mask, t in
 *   [0, t_det):
 *     - If wseq_per_corr[corr] has advanced past t_abs + t_buf_samples
 *       the slot was lapped by the writer -> n_overrun++, bump
 *       overrun_count_per_compute[half], mark this t-row invalid.
 *     - Else read vf with __ATOMIC_ACQUIRE. VF_RX_OVERRUN ⇒ n_overrun;
 *       VF_PATTERN_MISMATCH ⇒ n_pattern_mismatch; missing
 *       VF_DATA_PRESENT ⇒ n_no_data_present. Any of those marks the
 *       t-row invalid.
 *
 *   The Python loop is conservative: ANY bad slot at ANY (corr, dm) for
 *   a given t invalidates the WHOLE [t, :] row. We preserve that
 *   semantic by returning a single uint8 per t — the caller broadcasts
 *   across the N_fdm dimension. (Per-coarse-dm validity tracking
 *   becomes interesting in M7.4 when each search_compute half processes
 *   only its owned coarse_dm.)
 *
 * Search-overlap geometry (M7.2 perf gate):
 *
 *   cube_cadence_samples is the stride BETWEEN cube emits — how many
 *   "new" samples enter the cube per emit. t_det is the WINDOW the
 *   detector consumes per cube. Production runs at
 *   cube_cadence_samples=128, t_det=192 ⇒ 64-sample search overlap
 *   that covers any pulse up to b_max=64 samples wide straddling a
 *   cube boundary. The wseq wait in _iter() must already gate on
 *   t_det samples having been written, so this walk is guaranteed
 *   to see in-window slots regardless of which cube initially wrote
 *   them.
 *
 * Cost model (n_corr=16, n_coarse_dm=8, t_det=192, all 8 dms in the
 * mask): ~25K atomic acquire loads on the vf bytes + 16 atomic
 * acquires on write_seq_per_corr ≈ 75 μs per cube on a 2080Ti host —
 * still four orders of magnitude faster than the per-slot Python loop.
 *
 * Args:
 *   ring                 attached SPMC ring handle.
 *   specnum_start        absolute t for slot 0 of the cube's window.
 *   cube_cadence_samples reserved for future per-cube book-keeping;
 *                        the walk uses ``t_det`` exclusively.
 *   t_det                detector window length (samples walked).
 *   compute_half         0 or 1, for the per-half overrun bump.
 *   coarse_dm_mask       bit i set ⇒ include dm=i (e.g. 0xFF = all 8).
 *   out_validity_per_t   uint8[t_det]; initialised to 1 on entry by
 *                        the helper, cleared to 0 per t-row where any
 *                        slot is bad.
 *   out_n_overrun        if non-NULL, += per-cube overrun count.
 *   out_n_pattern_mismatch  if non-NULL, += per-cube pattern-mismatch count.
 *   out_n_no_data_present   if non-NULL, += per-cube no-data-present count.
 *
 * Returns:
 *   0 on success;
 *  -1 if ring/out_validity_per_t is NULL or compute_half ≥ N_COMPUTE.
 */
int
rx_ring_assemble_validity_block(
    rx_ring_t *ring,
    uint64_t   specnum_start,
    uint32_t   cube_cadence_samples,
    uint32_t   t_det,
    uint32_t   compute_half,
    uint32_t   coarse_dm_mask,
    uint32_t   n_active_dms_per_corr,
    uint8_t   *out_validity_per_t,
    uint64_t  *out_n_overrun,
    uint64_t  *out_n_pattern_mismatch,
    uint64_t  *out_n_no_data_present
)
{
    if (!ring || !ring->hdr || !out_validity_per_t) return -1;
    if (compute_half >= N_COMPUTE) return -1;
    /* cube_cadence_samples is currently unused inside the walk (the
     * search-overlap geometry uses ``t_det`` for the walk and the
     * cadence drives the wseq wait in the Python iterator). Reserve
     * the parameter for future per-cube book-keeping (e.g. statistics
     * tagged with "samples-since-last-emit"). */
    (void)cube_cadence_samples;

    rx_ring_header_t *h = ring->hdr;
    const uint32_t n_corr        = h->n_corr;
    const uint32_t n_coarse_dm   = h->n_coarse_dm;
    const uint64_t t_buf         = h->t_buf_samples;
    const uint64_t slot_stride   = h->slot_stride_bytes;
    /* v2 slot layout: ``[payload | scale f32 | offset f32 | vf u16]``.
     * The vf bytes sit AFTER the 8-byte scale/offset sidecar. M7.4
     * amend — pre-M7.4 this was just ``n_filled * bpc``. */
    const size_t   vf_off_in_slot =
        (size_t)h->n_filled_per_corr * h->bytes_per_cell
        + SCALE_OFFSET_BYTES;
    uint8_t *data_base = (uint8_t *)ring->data;

    /* Initialise t_det rows to "all valid"; callers do not need to
     * pre-clear. The output buffer must be sized to at least t_det
     * bytes (the Python wrapper enforces this). */
    memset(out_validity_per_t, 1, (size_t)t_det);

    uint64_t n_overrun = 0;
    uint64_t n_pattern_mismatch = 0;
    uint64_t n_no_data_present = 0;

    for (uint32_t corr = 0; corr < n_corr; corr++) {
        /* One acquire-load per (corr) — write_seq is monotone, so a
         * single read covers the whole t-loop. A later writer advance
         * is a normal sliding-race window that the next cube assembly
         * will catch on its own wseq probe. */
        uint64_t wseq = __atomic_load_n(
            &h->write_seq_per_corr[corr], __ATOMIC_ACQUIRE
        );

        for (uint32_t dm = 0; dm < n_coarse_dm; dm++) {
            if (!((coarse_dm_mask >> dm) & 1u)) continue;

            /* Base pointer to the (corr, dm) sub-block of the ring;
             * each t indexes by slot_stride and wraps mod t_buf. */
            uint8_t *col_base = data_base
                + ((size_t)corr * n_coarse_dm + dm) * t_buf * slot_stride;

            /* M7.4 amend (2026-05-26): wseq is in slot-write units
             * (1 increment per rx_ring_write_slot call), but t_abs is
             * in sample units. With n_active_dms_per_corr writes per
             * sample, wseq grows ``n_active_dms_per_corr`` × faster
             * than t_abs; comparing them directly trips overrun for
             * any t_abs > t_buf / (n_active_dms_per_corr - 1) which
             * collapses validity to 0 for the entire run. Scale the
             * lap threshold accordingly.
             *
             * Lap rule (2026-12-05): slot t_abs is overwritten by the
             * write of sample t_abs + t_buf, i.e. once
             * wseq > (t_abs + t_buf) * n_active -- the same rule as
             * rx_ring_read_slot (``wseq > t_seq + t_buf``) scaled by
             * n_active. The M7.4 amend also added ``+ t_det`` to the
             * threshold (unexplained; it looks copied from the
             * fan-in wait gate ``target_seq = (... + t_det) * n``),
             * which let up to t_det samples of already-overwritten
             * slots read back as valid data from a later lap. */
            const uint64_t n_active_safe =
                n_active_dms_per_corr > 0 ? n_active_dms_per_corr : 1;
            const uint64_t wseq_lap_threshold =
                (uint64_t)t_buf * n_active_safe;
            for (uint32_t t = 0; t < t_det; t++) {
                const uint64_t t_abs = specnum_start + (uint64_t)t;
                int bad = 0;

                if (wseq > t_abs * n_active_safe + wseq_lap_threshold) {
                    /* Slot was lapped by the writer (or never written
                     * within the ring window). Mirror
                     * rx_ring_read_slot's overrun semantics: bump the
                     * per-half overrun counter so the writer's
                     * back-pressure math stays consistent. */
                    n_overrun++;
                    __atomic_fetch_add(
                        &h->overrun_count_per_compute[compute_half],
                        1, __ATOMIC_RELAXED
                    );
                    bad = 1;
                } else {
                    const size_t t_idx = (size_t)(t_abs % t_buf);
                    /* vf is at (col_base + t_idx*stride + vf_off_in_slot)
                     * where vf_off_in_slot already includes the 8-byte
                     * scale/offset sidecar (v2 amend). */
                    uint16_t *vfp = (uint16_t *)(
                        col_base + t_idx * slot_stride + vf_off_in_slot
                    );
                    uint16_t vf = __atomic_load_n(vfp, __ATOMIC_ACQUIRE);
                    if (vf & VF_RX_OVERRUN) {
                        n_overrun++;
                        bad = 1;
                    } else if (vf & VF_PATTERN_MISMATCH) {
                        n_pattern_mismatch++;
                        bad = 1;
                    } else if (!(vf & VF_DATA_PRESENT)) {
                        n_no_data_present++;
                        bad = 1;
                    }
                }

                if (bad) {
                    /* t is bounded by the enclosing loop's `t < t_det`. */
                    out_validity_per_t[t] = 0;
                }
            }
        }
    }

    if (out_n_overrun)          *out_n_overrun          += n_overrun;
    if (out_n_pattern_mismatch) *out_n_pattern_mismatch += n_pattern_mismatch;
    if (out_n_no_data_present)  *out_n_no_data_present  += n_no_data_present;

    return 0;
}


/* -----------------------------------------------------------------------
 * rx_ring_assemble_dense_block (M7.4)
 *
 * Walks (corr, owned_dm, t) ring slots for the cube's t_det window and
 * scatters each slot's COO cint8 payload into a dense per-(corr, t)
 * plane via a caller-supplied linear-index LUT. Also captures the
 * per-slot scale + offset sidecar into per-(corr, t) sidecar arrays
 * for the GPU dequant kernel.
 *
 * Memory contract
 * ---------------
 * Inputs:
 *   - ring                 attached SPMC ring (v2 layout)
 *   - specnum_start        absolute t for slot 0 of the cube window
 *   - t_det                detector window length (rows walked)
 *   - n_grid               edge size of the dense grid (n_grid × n_grid)
 *   - n_filled_per_corr    int32[n_corr] — exact wire N_filled per corr
 *                          (each corr can have a different sparsity pattern
 *                          giving a different filled count; we walk only
 *                          the first n_filled_per_corr[corr] LUT entries)
 *   - linear_lut_strided   int32[n_corr * lut_stride] — per-corr LUT;
 *                          entry k for corr c is
 *                          ``linear_lut_strided[c*lut_stride + k]`` and
 *                          gives the flat ``ix_row*n_grid + ix_col``
 *                          target index in the dense [n_grid, n_grid]
 *                          plane. Padding entries (>= n_filled_per_corr[c])
 *                          are ignored.
 *   - lut_stride           leading dim of the LUT (≥ max n_filled).
 *   - owned_dm             coarse-DM index to scatter (one per call —
 *                          search compute halves own ONE coarse_dm each).
 *   - compute_half         0 or 1 (overrun counter bump).
 *
 * Outputs (caller-allocated, all stored as contiguous numpy arrays):
 *   - out_cint8            int8[n_corr * out_t_stride * 2 * n_grid * n_grid]
 *                          dense plane stack. The function ONLY writes
 *                          rows ``t in [0, t_det)`` AND only zeros
 *                          those same rows on entry (so the caller can
 *                          pre-allocate a larger T_stream-sized buffer
 *                          whose tail rows [t_det, T_stream) hold
 *                          carry-over from a previous cube — or stay
 *                          zero on cold start, which is what the
 *                          search-side currently uses). ``out_t_stride``
 *                          gives the leading T axis size of the dense
 *                          buffer so the corr-axis stride math is
 *                          correct even when t_stride > t_det.
 *                          Plane index 0 = re, 1 = im (split-plane;
 *                          matches the GPU kernel's expectations).
 *   - out_scale_per_t      float32[n_corr * out_t_stride]; per-(corr, t)
 *                          scale read from the slot's sidecar.
 *   - out_offset_re_per_t  float32[n_corr * out_t_stride]; per-(corr, t)
 *                          offset for the re plane. The wire ships ONE
 *                          offset per slot (symmetric cint8 → 0); we
 *                          duplicate it into the re/im outputs so the
 *                          GPU dequant kernel signature stays uniform.
 *   - out_offset_im_per_t  float32[n_corr * out_t_stride].
 *   - out_validity_per_t   uint8[t_det] (mirrors assemble_validity_block;
 *                          ANY (corr, t) bad slot ⇒ t-row invalid).
 *   - out_n_overrun        if non-NULL, += per-cube overrun count.
 *   - out_n_pattern_mismatch  if non-NULL, += per-cube pattern-mismatch count.
 *   - out_n_no_data_present   if non-NULL, += per-cube no-data-present count.
 *
 * Returns 0 on success; -1 on invalid args.
 *
 * Cost model (n_corr=16, t_det=192, n_filled≈3179, bpc=2):
 *   ~16 * 192 = 3072 atomic acquires on vf (one per (corr, t)) +
 *   ~3072 × 3179 byte stores (~10 MB) into the dense out_cint8 buffer.
 *   On a Skylake host this measures ~3-5 ms per cube — small compared
 *   to the 134 ms cube budget. The scatter is intentionally CPU-side
 *   (no GPU H2D dependency); the dense buffer is then passed to
 *   cube_pipeline._stage_h2d which performs ONE async H2D into the
 *   pinned GPU buffer.
 */
int
rx_ring_assemble_dense_block(
    rx_ring_t      *ring,
    uint64_t        specnum_start,
    uint32_t        t_det,
    uint32_t        out_t_stride,
    uint32_t        n_grid,
    uint32_t        owned_dm,
    uint32_t        compute_half,
    uint32_t        n_active_dms_per_corr,
    const int32_t  *n_filled_per_corr,
    const int32_t  *linear_lut_strided,
    uint32_t        lut_stride,
    int8_t         *out_cint8,
    float          *out_scale_per_t,
    float          *out_offset_re_per_t,
    float          *out_offset_im_per_t,
    uint8_t        *out_validity_per_t,
    uint64_t       *out_n_overrun,
    uint64_t       *out_n_pattern_mismatch,
    uint64_t       *out_n_no_data_present
)
{
    if (!ring || !ring->hdr) return -1;
    if (!n_filled_per_corr || !linear_lut_strided) return -1;
    if (!out_cint8 || !out_scale_per_t) return -1;
    if (!out_offset_re_per_t || !out_offset_im_per_t) return -1;
    if (!out_validity_per_t) return -1;
    if (compute_half >= N_COMPUTE) return -1;
    /* ``out_t_stride`` is the size of the T axis of the dense output
     * buffer the caller pre-allocated; we write rows [0, t_det) and
     * leave the tail rows [t_det, out_t_stride) untouched (so the
     * caller can carry T_stream lookahead from previous cubes). It
     * MUST be >= t_det. */
    if (out_t_stride < t_det) return -1;

    rx_ring_header_t *h = ring->hdr;
    const uint32_t n_corr        = h->n_corr;
    const uint32_t n_coarse_dm   = h->n_coarse_dm;
    const uint64_t t_buf         = h->t_buf_samples;
    const uint64_t slot_stride   = h->slot_stride_bytes;
    const uint32_t bpc           = h->bytes_per_cell;
    const size_t   payload_bytes = (size_t)h->n_filled_per_corr * bpc;
    uint8_t       *data_base     = (uint8_t *)ring->data;

    if (owned_dm >= n_coarse_dm) return -1;
    /* The wire layout is ``cint8 [re, im, re, im, ...]`` — see
     * tx.py::_encode_payload and rx.py::dequantise_cint8. Each cell is
     * exactly 2 bytes (re int8 + im int8). M7.4 v1 only supports the
     * cint8 path; the cfp16 wire variant would need a separate scatter
     * kernel (different element type, different dequant). */
    if (bpc != 2) return -1;

    const size_t n_grid_sq = (size_t)n_grid * n_grid;
    const size_t plane_bytes = n_grid_sq;            /* int8 */
    const size_t t_stride = 2 * n_grid_sq;
    const size_t corr_stride = (size_t)out_t_stride * t_stride;

    /* Initialise outputs. Dense cint8 MUST be cleared in the rows we
     * will read/write ([0, t_det)) because we may skip slots (bad
     * validity, overrun). Rows [t_det, out_t_stride) are NOT touched
     * — the caller owns their content (typically zeros from
     * fill(0) before each cube; or carry-over from a previous cube
     * if future M7.4 work wants lookahead). Scale / offset arrays
     * default to (0, 0, 0) — the GPU kernel treats zero scale as
     * "skip this (corr, t) contribution" so downstream sums stay
     * correct. */
    /* M7.4 perf (2026-05-27): considered parallelising the per-corr
     * memset + scatter with ``#pragma omp parallel for``, but the
     * extra threads SIGSEGV when ctypes calls in from CPython on
     * search nodes that own ``coarse_dm[7]`` (n13). Sticking with
     * single-threaded scatter for now; the dense memset is the
     * primary cost (~25 MiB/corr × 16 = 400 MiB of zero stores at
     * ~20 GiB/s → ~20 ms / cube). */
    for (uint32_t corr = 0; corr < n_corr; corr++) {
        int8_t *dense_corr = out_cint8 + (size_t)corr * corr_stride;
        memset(dense_corr, 0, (size_t)t_det * t_stride * sizeof(int8_t));
        memset(out_scale_per_t     + (size_t)corr * out_t_stride, 0,
               (size_t)t_det * sizeof(float));
        memset(out_offset_re_per_t + (size_t)corr * out_t_stride, 0,
               (size_t)t_det * sizeof(float));
        memset(out_offset_im_per_t + (size_t)corr * out_t_stride, 0,
               (size_t)t_det * sizeof(float));
    }
    memset(out_validity_per_t,  1, (size_t)t_det);

    uint64_t n_overrun = 0;
    uint64_t n_pattern_mismatch = 0;
    uint64_t n_no_data_present = 0;

    for (uint32_t corr = 0; corr < n_corr; corr++) {
        /* One acquire-load per corr — write_seq is monotone (see
         * assemble_validity_block for full rationale). */
        uint64_t wseq = __atomic_load_n(
            &h->write_seq_per_corr[corr], __ATOMIC_ACQUIRE
        );

        const int32_t nfilled_c = n_filled_per_corr[corr];
        if (nfilled_c < 0) continue;  /* corr is intentionally silent */
        const int32_t  *lut_c = linear_lut_strided
                                + (size_t)corr * lut_stride;

        /* Base pointer to the (corr, owned_dm) sub-block of the ring. */
        uint8_t *col_base = data_base
            + ((size_t)corr * n_coarse_dm + owned_dm) * t_buf * slot_stride;

        /* Dense output base for this corr (with out_t_stride leading
         * dim — matches the caller's T_stream-sized buffer). */
        int8_t *dense_corr = out_cint8 + (size_t)corr * corr_stride;
        float  *scale_corr  = out_scale_per_t
                              + (size_t)corr * out_t_stride;
        float  *offre_corr  = out_offset_re_per_t
                              + (size_t)corr * out_t_stride;
        float  *offim_corr  = out_offset_im_per_t
                              + (size_t)corr * out_t_stride;

        /* M7.4 amend (2026-05-26): wseq is in slot-write units; t_abs
         * is in sample units. See rx_ring_assemble_validity_block for
         * the full rationale. Scale the lap threshold by
         * ``n_active_dms_per_corr`` (no ``+ t_det`` slack; see the
         * lap-rule note there). */
        const uint64_t n_active_safe =
            n_active_dms_per_corr > 0 ? n_active_dms_per_corr : 1;
        const uint64_t wseq_lap_threshold =
            (uint64_t)t_buf * n_active_safe;
        for (uint32_t t = 0; t < t_det; t++) {
            const uint64_t t_abs = specnum_start + (uint64_t)t;

            if (wseq > t_abs * n_active_safe + wseq_lap_threshold) {
                /* Slot was lapped. Same overrun semantics as
                 * rx_ring_read_slot / assemble_validity_block. */
                n_overrun++;
                __atomic_fetch_add(
                    &h->overrun_count_per_compute[compute_half],
                    1, __ATOMIC_RELAXED
                );
                out_validity_per_t[t] = 0;
                /* Leave dense plane + scale = 0. */
                continue;
            }

            const size_t t_idx = (size_t)(t_abs % t_buf);
            uint8_t *slot_base = col_base + t_idx * slot_stride;

            /* Acquire-load on vf gates the reads of payload + scale +
             * offset (the writer release-stored vf AFTER those writes). */
            uint16_t *vfp = (uint16_t *)(slot_base
                                         + payload_bytes
                                         + SCALE_OFFSET_BYTES);
            uint16_t vf = __atomic_load_n(vfp, __ATOMIC_ACQUIRE);

            int bad = 0;
            if (vf & VF_RX_OVERRUN) {
                n_overrun++; bad = 1;
            } else if (vf & VF_PATTERN_MISMATCH) {
                n_pattern_mismatch++; bad = 1;
            } else if (!(vf & VF_DATA_PRESENT)) {
                n_no_data_present++; bad = 1;
            }

            if (bad) {
                out_validity_per_t[t] = 0;
                continue;  /* dense plane + scale stay 0 */
            }

            /* Good slot — scatter payload + record dequant params. */
            const float scale = *(float *)(slot_base + payload_bytes);
            const float off   = *(float *)(slot_base + payload_bytes
                                          + sizeof(float));
            scale_corr[t] = scale;
            offre_corr[t] = off;
            offim_corr[t] = off;

            /* Walk filled cells: payload is [re_0, im_0, re_1, im_1, ...]
             * (see rx.py::dequantise_cint8, n_filled × 2 int8 row-major).
             * We scatter into the [re plane, im plane] split-plane GPU
             * layout via lut_c[k] = ix_row * n_grid + ix_col. */
            int8_t *re_plane = dense_corr + (size_t)t * t_stride;
            int8_t *im_plane = re_plane + plane_bytes;
            const int8_t *src = (const int8_t *)slot_base;

            for (int32_t k = 0; k < nfilled_c; k++) {
                const int32_t lin = lut_c[k];
                if ((uint32_t)lin >= n_grid_sq) continue;  /* defensive */
                re_plane[lin] = src[2 * k];
                im_plane[lin] = src[2 * k + 1];
            }
        }
    }

    if (out_n_overrun)          *out_n_overrun          += n_overrun;
    if (out_n_pattern_mismatch) *out_n_pattern_mismatch += n_pattern_mismatch;
    if (out_n_no_data_present)  *out_n_no_data_present  += n_no_data_present;

    return 0;
}


/*
 * rx_ring_assemble_compact_block (M7.4.1)
 *
 * Compact-payload variant of rx_ring_assemble_dense_block. Walks the
 * same (corr, owned_dm, t in [0, t_det)) slot set, performs the same
 * vf-bit validation, and writes the SAME per-(corr, t) sidecar arrays
 * (scale, offset_re, offset_im) and the validity bitmap. Diverges only
 * in the payload destination: instead of scattering cells into a
 * [N_corr, out_t_stride, 2, N_grid, N_grid] dense int8 plane via a
 * per-corr LUT, it memcpy's the raw slot's [n_filled_max * 2] cint8
 * wire bytes into a compact [N_corr, t_det, n_filled_max * 2] buffer.
 *
 * Memory model
 * ------------
 * - The slot's "payload" is the leading ``n_filled_max * bpc`` bytes of
 *   the slot. With ``bpc=2`` (cint8 path) that's exactly ``n_filled_max
 *   * 2`` bytes laid out as ``[re_0, im_0, re_1, im_1, …]`` — see
 *   tx.py::_encode_payload + rx.py::dequantise_cint8.
 * - We blindly memcpy ALL ``n_filled_max * 2`` bytes for valid slots
 *   even though only the leading ``n_filled_per_corr[corr] * 2`` of
 *   them carry data; the tail is wire-padding the producer left at
 *   zero (slot allocation is np.zeros at startup; producer touches
 *   only the [0, n_filled_per_corr[corr]) prefix). The GPU scatter
 *   kernel ignores entries beyond ``n_filled_per_corr[corr]`` via the
 *   per-corr LUT length, so reading the wire-zero tail is harmless.
 *   Net win: ONE memcpy per slot instead of a per-cell loop. On a
 *   Skylake host this is ~3 GiB/s ⇒ for 3072 slots × 10 KiB =
 *   30 MiB ⇒ ~10 ms (vs the dense path's 38 ms memset + 30 ms scatter
 *   = ~68 ms; ~3× CPU speedup on the source side alone).
 * - The compact buffer is zeroed in [0, t_det) rows on entry so
 *   invalid slots land at zero — the GPU scatter kernel skips
 *   contribution when ``scale==0`` so this is consistent with the
 *   dense path's "invalid → dense plane stays zero" semantics.
 *
 * Returns 0 on success; -1 on invalid args.
 */
int
rx_ring_assemble_compact_block(
    rx_ring_t      *ring,
    uint64_t        specnum_start,
    uint32_t        t_det,
    uint32_t        sidecar_t_stride,
    uint32_t        owned_dm,
    uint32_t        compute_half,
    uint32_t        n_active_dms_per_corr,
    const int32_t  *n_filled_per_corr,
    int8_t         *out_cells_packed,
    uint32_t        n_filled_max,
    float          *out_scale_per_t,
    float          *out_offset_re_per_t,
    float          *out_offset_im_per_t,
    uint8_t        *out_validity_per_t,
    uint64_t       *out_n_overrun,
    uint64_t       *out_n_pattern_mismatch,
    uint64_t       *out_n_no_data_present
)
{
    if (!ring || !ring->hdr) return -1;
    if (!n_filled_per_corr) return -1;
    if (!out_cells_packed) return -1;
    if (!out_scale_per_t || !out_offset_re_per_t || !out_offset_im_per_t)
        return -1;
    if (!out_validity_per_t) return -1;
    if (compute_half >= N_COMPUTE) return -1;
    /* Sidecars must be >= t_det wide so the imager's per-(g, t) scale
     * lookup (with stride = T_stream) lands in-bounds even when the
     * GPU dense plane uses a T_stream > t_det lookahead. */
    if (sidecar_t_stride < t_det) return -1;

    rx_ring_header_t *h = ring->hdr;
    const uint32_t n_corr        = h->n_corr;
    const uint32_t n_coarse_dm   = h->n_coarse_dm;
    const uint64_t t_buf         = h->t_buf_samples;
    const uint64_t slot_stride   = h->slot_stride_bytes;
    const uint32_t bpc           = h->bytes_per_cell;
    const size_t   payload_bytes = (size_t)h->n_filled_per_corr * bpc;
    uint8_t       *data_base     = (uint8_t *)ring->data;

    if (owned_dm >= n_coarse_dm) return -1;
    if (bpc != 2) return -1;
    /* n_filled_max must match the wire-side header EXACTLY: we memcpy
     * a fixed payload_bytes per slot and the compact buffer's row
     * stride is sized at n_filled_max*2. A mismatch would either
     * overflow the destination or skip cells. */
    if (n_filled_max != h->n_filled_per_corr) return -1;

    const size_t row_bytes = (size_t)n_filled_max * 2;  /* bpc=2 enforced */

    /* Zero the compact buffer (full [0, t_det) rows) + sidecars (full
     * [0, sidecar_t_stride) so the [t_det, T_stream) tail lookups by
     * the imager kernel see scale==0 = skip) + validity. */
    memset(out_cells_packed, 0, (size_t)n_corr * t_det * row_bytes);
    memset(out_scale_per_t,
           0, (size_t)n_corr * sidecar_t_stride * sizeof(float));
    memset(out_offset_re_per_t,
           0, (size_t)n_corr * sidecar_t_stride * sizeof(float));
    memset(out_offset_im_per_t,
           0, (size_t)n_corr * sidecar_t_stride * sizeof(float));
    memset(out_validity_per_t,  1, (size_t)t_det);

    uint64_t n_overrun = 0;
    uint64_t n_pattern_mismatch = 0;
    uint64_t n_no_data_present = 0;

    for (uint32_t corr = 0; corr < n_corr; corr++) {
        uint64_t wseq = __atomic_load_n(
            &h->write_seq_per_corr[corr], __ATOMIC_ACQUIRE
        );
        const int32_t nfilled_c = n_filled_per_corr[corr];
        if (nfilled_c < 0) continue;  /* intentionally silent */

        /* Base pointer to the (corr, owned_dm) sub-block of the ring. */
        uint8_t *col_base = data_base
            + ((size_t)corr * n_coarse_dm + owned_dm) * t_buf * slot_stride;

        int8_t *cells_corr = out_cells_packed
            + (size_t)corr * (size_t)t_det * row_bytes;
        float  *scale_corr = out_scale_per_t     + (size_t)corr * sidecar_t_stride;
        float  *offre_corr = out_offset_re_per_t + (size_t)corr * sidecar_t_stride;
        float  *offim_corr = out_offset_im_per_t + (size_t)corr * sidecar_t_stride;

        /* Lap rule: see rx_ring_assemble_validity_block. */
        const uint64_t n_active_safe =
            n_active_dms_per_corr > 0 ? n_active_dms_per_corr : 1;
        const uint64_t wseq_lap_threshold =
            (uint64_t)t_buf * n_active_safe;

        for (uint32_t t = 0; t < t_det; t++) {
            const uint64_t t_abs = specnum_start + (uint64_t)t;

            if (wseq > t_abs * n_active_safe + wseq_lap_threshold) {
                n_overrun++;
                __atomic_fetch_add(
                    &h->overrun_count_per_compute[compute_half],
                    1, __ATOMIC_RELAXED
                );
                out_validity_per_t[t] = 0;
                continue;  /* leave compact row + scale = 0 */
            }

            const size_t t_idx = (size_t)(t_abs % t_buf);
            uint8_t *slot_base = col_base + t_idx * slot_stride;

            uint16_t *vfp = (uint16_t *)(slot_base
                                         + payload_bytes
                                         + SCALE_OFFSET_BYTES);
            uint16_t vf = __atomic_load_n(vfp, __ATOMIC_ACQUIRE);

            int bad = 0;
            if (vf & VF_RX_OVERRUN) {
                n_overrun++; bad = 1;
            } else if (vf & VF_PATTERN_MISMATCH) {
                n_pattern_mismatch++; bad = 1;
            } else if (!(vf & VF_DATA_PRESENT)) {
                n_no_data_present++; bad = 1;
            }

            if (bad) {
                out_validity_per_t[t] = 0;
                continue;
            }

            const float scale = *(float *)(slot_base + payload_bytes);
            const float off   = *(float *)(slot_base + payload_bytes
                                          + sizeof(float));
            scale_corr[t] = scale;
            offre_corr[t] = off;
            offim_corr[t] = off;

            /* COMPACT MEMCPY: ALL n_filled_max*2 bytes go to the dest
             * row. The tail beyond n_filled_per_corr[corr]*2 is
             * wire-zero (producer never writes there); reading it is
             * a benign small-memory waste and the GPU scatter ignores
             * those slots via the per-corr LUT length. */
            memcpy(cells_corr + (size_t)t * row_bytes,
                   slot_base,
                   row_bytes);
        }
    }

    if (out_n_overrun)          *out_n_overrun          += n_overrun;
    if (out_n_pattern_mismatch) *out_n_pattern_mismatch += n_pattern_mismatch;
    if (out_n_no_data_present)  *out_n_no_data_present  += n_no_data_present;

    return 0;
}


/*
 * rx_ring_get_dims — expose dimensions to callers (useful for Python ctypes).
 */
void
rx_ring_get_dims(
    rx_ring_t *ring,
    uint32_t  *out_n_corr,
    uint32_t  *out_n_coarse_dm,
    uint32_t  *out_t_buf_samples,
    uint32_t  *out_n_filled_per_corr,
    uint32_t  *out_bytes_per_cell,
    uint64_t  *out_slot_stride_bytes,
    size_t    *out_shm_size
)
{
    if (!ring || !ring->hdr) return;
    if (out_n_corr)            *out_n_corr            = ring->hdr->n_corr;
    if (out_n_coarse_dm)       *out_n_coarse_dm       = ring->hdr->n_coarse_dm;
    if (out_t_buf_samples)     *out_t_buf_samples     = ring->hdr->t_buf_samples;
    if (out_n_filled_per_corr) *out_n_filled_per_corr = ring->hdr->n_filled_per_corr;
    if (out_bytes_per_cell)    *out_bytes_per_cell    = ring->hdr->bytes_per_cell;
    if (out_slot_stride_bytes) *out_slot_stride_bytes = ring->hdr->slot_stride_bytes;
    if (out_shm_size)          *out_shm_size          = ring->shm_size;
}


/* =======================================================================
 * Ring v4 — x2 2x time resolution (docs/x2/SPEC.md §6, FROZEN)
 * =======================================================================
 *
 * Nothing above this line is touched by v4: a v4 ring is a separate shm
 * segment with version 4, written by the RX in v4 mode (recv_epoll.c) from
 * frame-v2 datagrams (prod_frame2.py).
 *
 * Segment layout (all offsets from the shm base, page aligned):
 *   [rx4_header_t 135168 B]
 *   [per owned DM: tags u64 [n_stream][t_buf], steps f32 [n_stream][t_buf][2]]
 *   [data: per owned DM uint8 [n_stream][t_buf][row_bytes]]
 * The steps sidecar holds the frame's (step_main, step_heavy) of each row
 * (0 for holes / mismatch rows), written inside the row seqlock.
 * Row (dm, stream, seq) lives at index seq % t_buf. seq is the tier-clock
 * sample index from the frame (= t0_native / t_int_factor), so rows are
 * aligned to absolute time; a (dm, stream) window is contiguous unless it
 * wraps.
 *
 * Row tag (u64): bits 0..55 = seq, bits 56..63 = row state
 *   PRESENT | HOLE | MISMATCH (one of; "final") + RFI_WARM / NOISE_WARM /
 *   ROW_GUARD (frame flags carried with PRESENT rows);
 *   0 = never written; all-ones = WRITING (a write is in progress).
 * Writer protocol per row (seqlock): tag = WRITING (relaxed); release
 * fence; write row bytes (zero padding to row_bytes); tag = seq | state
 * (release). Readers: t1 = acquire(tag); read; acquire fence; t2 = tag;
 * the row is good iff t1 == t2 == seq | PRESENT.
 *
 * Per (dm, stream) flow state (single writer, readers load-acquire):
 *   complete_through: every row < it is final (present, hole or mismatch);
 *   max_end: 1 + highest seq placed; last_progress_ns: when
 *   complete_through last moved (CLOCK_MONOTONIC); gap_since_ns: when the
 *   current gap at complete_through was first seen. A missing row becomes a
 *   HOLE (zero-filled) once it is reorder_rows behind max_end, or when the
 *   gap is older than hole_timeout_ns (rx4_sweep, every ~10 ms). Final rows
 *   never change until the writer laps them (seq + t_buf), so a zero-copy
 *   reader view of a final window is stable until then. Late data for a
 *   final row is dropped and counted.
 *
 * Readers never write: they map the segment PROT_READ and call the const
 * helpers (rx4_scan / rx4_window_validity / rx4_copy_window /
 * rx4_recheck). Reader-side counters (overruns, fan-in outcomes) live in
 * the reader process (recv_ring.py RxRingV4Reader), never in the segment.
 */

#define RX4_MAGIC          UINT32_C(0xD5A1107E)
#define RX4_VERSION        UINT32_C(4)
#define RX4_PAGE           UINT64_C(4096)
#define RX4_SEQ_MASK       ((UINT64_C(1) << 56) - 1)
#define RX4_TAG_WRITING    UINT64_MAX
#define RX4_TAG_PRESENT    (UINT64_C(0x01) << 56)
#define RX4_TAG_HOLE       (UINT64_C(0x02) << 56)
#define RX4_TAG_MISMATCH   (UINT64_C(0x04) << 56)
#define RX4_TAG_RFI_WARM   (UINT64_C(0x08) << 56)
#define RX4_TAG_NOISE_WARM (UINT64_C(0x10) << 56)
#define RX4_TAG_ROW_GUARD  (UINT64_C(0x20) << 56)
#define RX4_TAG_FINAL      (RX4_TAG_PRESENT | RX4_TAG_HOLE | RX4_TAG_MISMATCH)

#define RX4_STATE_INIT     UINT64_C(0)
#define RX4_STATE_READY    UINT64_C(1)
#define RX4_STATE_CLOSED   UINT64_C(2)

#define RX4_N_COUNTERS     32

/* Frame v2 — mirrors src/dsart/transport/prod_frame2.py. */
#define F2_MAGIC           UINT32_C(0xD5A1107E)
#define F2_VERSION         2
#define F2_HDR             72
#define F2_MAX_PAYLOAD     8900
#define F2_FLAG_QUANTIZED  (1u << 0)
#define F2_FLAG_LAST       (1u << 1)
#define F2_FLAG_RESERVED2  (1u << 2)
#define F2_FLAG_NOISE_WARM (1u << 3)
#define F2_FLAG_RFI_WARM   (1u << 4)
#define F2_FLAG_HEAVY      (1u << 5)
#define F2_FLAG_ROW_GUARD  (1u << 6)
#define F2_FLAGS_DEFINED   0x7Fu

typedef struct __attribute__((packed)) f2_hdr {
    uint32_t magic;          /* 0 */
    uint16_t version;        /* 4 */
    uint16_t flags;          /* 6 */
    uint64_t seq_first;      /* 8 */
    uint64_t t0_native;      /* 16 */
    uint16_t stream_id;      /* 24 */
    uint16_t dm_idx;         /* 26 */
    uint8_t  k;              /* 28 */
    uint8_t  n_sub;          /* 29 */
    uint8_t  bits_main;      /* 30 */
    uint8_t  bits_heavy;     /* 31 */
    uint16_t n_grid;         /* 32 */
    uint8_t  t_int_factor;   /* 34 */
    uint8_t  value_kind;     /* 35 */
    uint32_t n_values;       /* 36 */
    uint64_t pattern_id;     /* 40 */
    uint32_t n_heavy;        /* 48 */
    float    step_main;      /* 52 */
    float    step_heavy;     /* 56 */
    uint32_t payload_bytes;  /* 60 */
    float    s_main;         /* 64 */
    float    s_heavy;        /* 68 */
} f2_hdr_t;
_Static_assert(sizeof(f2_hdr_t) == F2_HDR, "frame v2 header must be 72 bytes");

typedef struct rx4_dm_desc {
    uint32_t dm_global;
    uint32_t t_int_factor;
    uint32_t t_buf;
    uint32_t reorder_rows;
    uint64_t data_off;
    uint64_t tags_off;
    uint64_t steps_off;      /* f32 [n_stream][t_buf][2]: step_main, step_heavy */
    uint64_t _pad[3];
} rx4_dm_desc_t;
_Static_assert(sizeof(rx4_dm_desc_t) == 64, "rx4_dm_desc_t is 64 B");

typedef struct rx4_stream_desc {
    uint32_t n_values;          /* 0 = unchecked */
    uint32_t n_heavy;
    uint32_t bytes_per_sample;  /* 0 = unchecked */
    uint32_t pid_set;           /* atomic */
    uint64_t pattern_id;        /* atomic */
    uint64_t _pad;
} rx4_stream_desc_t;
_Static_assert(sizeof(rx4_stream_desc_t) == 32, "rx4_stream_desc_t is 32 B");

typedef struct rx4_flow {
    uint64_t complete_through;
    uint64_t max_end;
    uint64_t last_progress_ns;
    uint64_t datagrams;
    uint64_t rows_written;
    uint64_t rows_late;
    uint64_t rows_dup;
    uint64_t rows_hole;
    uint64_t rows_mismatch;
    uint64_t resyncs;
    uint64_t first_seq;
    uint64_t started;
    uint64_t gap_since_ns;
    uint64_t _pad[3];
} rx4_flow_t;
_Static_assert(sizeof(rx4_flow_t) == 128, "rx4_flow_t is 128 B");

typedef struct rx4_header {
    uint32_t magic;             /* 0 */
    uint32_t version;           /* 4 */
    uint32_t header_bytes;      /* 8: == sizeof(rx4_header_t) */
    uint32_t n_dm;              /* 12 */
    uint32_t n_stream;          /* 16 */
    uint32_t n_sub;             /* 20 */
    uint32_t row_bytes;         /* 24 */
    uint32_t bits_main;         /* 28 */
    uint32_t bits_heavy;        /* 32 */
    uint32_t value_kind;        /* 36 */
    uint32_t n_grid;            /* 40 */
    uint32_t quant_mode;        /* 44 */
    float    s_main;            /* 48 */
    float    s_heavy;           /* 52 */
    uint32_t check_scales;      /* 56 */
    uint32_t _pad0;             /* 60 */
    uint64_t shm_size;          /* 64 */
    uint64_t data_start;        /* 72 */
    uint64_t create_unix_ns;    /* 80 */
    uint64_t writer_pid;        /* 88 */
    uint64_t generation;        /* 96 */
    uint64_t hole_timeout_ns;   /* 104 */
    uint64_t heartbeat_ns;      /* 112: atomic, CLOCK_MONOTONIC of the last sweep */
    uint64_t state;             /* 120: atomic, 0 init / 1 ready / 2 closed */
    uint64_t _pad1[48];         /* 128 */
    uint64_t counters[RX4_N_COUNTERS];               /* 512 */
    rx4_dm_desc_t dms[RX4_MAX_DM];                   /* 768 */
    rx4_stream_desc_t streams[RX4_MAX_STREAM];       /* 1792 */
    uint8_t  _pad2[256];                             /* 3840 */
    rx4_flow_t flows[RX4_MAX_DM][RX4_MAX_STREAM];    /* 4096 */
} rx4_header_t;
_Static_assert(offsetof(rx4_header_t, counters) == 512, "counters @512");
_Static_assert(offsetof(rx4_header_t, dms) == 768, "dms @768");
_Static_assert(offsetof(rx4_header_t, streams) == 1792, "streams @1792");
_Static_assert(offsetof(rx4_header_t, flows) == 4096, "flows @4096");
_Static_assert(sizeof(rx4_header_t) == 135168, "rx4 header is 33 pages");
_Static_assert(RX4_C_N <= RX4_N_COUNTERS, "counter array too small");

struct rx4_ring {
    rx4_header_t *hdr;
    uint8_t      *base;
    size_t        size;
    int           fd;
    char          name[SHM_NAME_MAX + 1];
    int8_t        dm_lut[65536];   /* global dm_idx -> local, -1 = not owned */
};

uint64_t
rx4_now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

static uint64_t
rx4_unix_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

static inline uint64_t
rx4_bps(uint32_t n_values, uint32_t n_heavy, uint32_t bits_main,
        uint32_t bits_heavy)
{
    return (uint64_t)n_heavy * bits_heavy / 8
           + ((uint64_t)(n_values - n_heavy) * bits_main + 7) / 8;
}

static inline int
rx4_valid_tif(uint32_t t)
{
    return t == 1 || t == 4 || t == 8 || t == 16 || t == 32 || t == 64
           || t == 128;
}

static inline uint64_t
rx4_round_up(uint64_t x, uint64_t a)
{
    return (x + a - 1) / a * a;
}

static inline void
rx4_cadd(rx4_header_t *h, int i, uint64_t v)
{
    __atomic_fetch_add(&h->counters[i], v, __ATOMIC_RELAXED);
}

static inline void
rx4_fadd(uint64_t *p, uint64_t v)
{
    __atomic_fetch_add(p, v, __ATOMIC_RELAXED);
}

static inline uint64_t *
rx4_tag_ptr(rx4_ring_t *r, uint32_t d, uint32_t s, uint64_t seq)
{
    const rx4_dm_desc_t *dd = &r->hdr->dms[d];
    return (uint64_t *)(r->base + dd->tags_off)
           + (size_t)s * dd->t_buf + (size_t)(seq % dd->t_buf);
}

static inline float *
rx4_steps_ptr(rx4_ring_t *r, uint32_t d, uint32_t s, uint64_t seq)
{
    const rx4_dm_desc_t *dd = &r->hdr->dms[d];
    return (float *)(r->base + dd->steps_off)
           + 2 * ((size_t)s * dd->t_buf + (size_t)(seq % dd->t_buf));
}

static inline uint8_t *
rx4_row_ptr(rx4_ring_t *r, uint32_t d, uint32_t s, uint64_t seq)
{
    const rx4_dm_desc_t *dd = &r->hdr->dms[d];
    return r->base + dd->data_off
           + ((size_t)s * dd->t_buf + (size_t)(seq % dd->t_buf))
             * (size_t)r->hdr->row_bytes;
}

static inline int
rx4_row_final(uint64_t t, uint64_t seq)
{
    return t != RX4_TAG_WRITING && (t & RX4_SEQ_MASK) == seq
           && (t & RX4_TAG_FINAL) != 0;
}

rx4_ring_t *
rx4_create(const char *name, const rx4_config_t *cfg, int prefault,
           char *errbuf, size_t errbuf_len)
{
#define E4(...) do { \
    if (errbuf && errbuf_len > 0) snprintf(errbuf, errbuf_len, __VA_ARGS__); \
} while (0)
    if (!name || !name[0]) { E4("rx4_create: empty name"); return NULL; }
    if (!cfg) { E4("rx4_create: NULL config"); return NULL; }
    if (cfg->n_dm < 1 || cfg->n_dm > RX4_MAX_DM) {
        E4("n_dm=%u not in [1, %d]", cfg->n_dm, RX4_MAX_DM); return NULL;
    }
    if (cfg->n_stream < 1 || cfg->n_stream > RX4_MAX_STREAM) {
        E4("n_stream=%u not in [1, %d]", cfg->n_stream, RX4_MAX_STREAM); return NULL;
    }
    if (cfg->n_sub != 1 && cfg->n_sub != 2 && cfg->n_sub != 4) {
        E4("n_sub=%u not in {1,2,4}", cfg->n_sub); return NULL;
    }
    if (cfg->row_bytes == 0 || cfg->row_bytes % 8 != 0) {
        E4("row_bytes=%u must be a positive multiple of 8", cfg->row_bytes); return NULL;
    }
    if (cfg->bits_main != 8 && cfg->bits_main != 10 && cfg->bits_main != 12) {
        E4("bits_main=%u not in {8,10,12}", cfg->bits_main); return NULL;
    }
    if (cfg->bits_heavy != 0 && cfg->bits_heavy != 16) {
        E4("bits_heavy=%u not in {0,16}", cfg->bits_heavy); return NULL;
    }
    if (cfg->value_kind > 1 || cfg->quant_mode != 0) {
        E4("value_kind=%u must be 0 or 1; quant_mode=%u must be 0 (mid-tread)",
           cfg->value_kind, cfg->quant_mode); return NULL;
    }
    if (cfg->hole_timeout_ns == 0) { E4("hole_timeout_ns must be > 0"); return NULL; }
    for (uint32_t d = 0; d < cfg->n_dm; d++) {
        if (cfg->dm_global[d] > 0xFFFF) { E4("dm_global[%u] > 65535", d); return NULL; }
        for (uint32_t e = 0; e < d; e++)
            if (cfg->dm_global[e] == cfg->dm_global[d]) {
                E4("dm_global %u listed twice", cfg->dm_global[d]); return NULL;
            }
        if (!rx4_valid_tif(cfg->t_int_factor[d])) {
            E4("t_int_factor[%u]=%u invalid", d, cfg->t_int_factor[d]); return NULL;
        }
        if (cfg->t_buf[d] < 2) { E4("t_buf[%u] < 2", d); return NULL; }
        if (cfg->reorder_rows[d] < 1 || cfg->reorder_rows[d] >= cfg->t_buf[d]) {
            E4("reorder_rows[%u]=%u not in [1, t_buf)", d, cfg->reorder_rows[d]);
            return NULL;
        }
    }
    for (uint32_t s = 0; s < cfg->n_stream; s++) {
        uint32_t nv = cfg->stream_n_values[s], nh = cfg->stream_n_heavy[s];
        if (!nv) continue;
        if (nh > nv || (cfg->bits_heavy == 0 && nh)) {
            E4("stream %u: n_heavy=%u invalid (n_values=%u)", s, nh, nv); return NULL;
        }
        uint64_t bps = rx4_bps(nv, nh, cfg->bits_main, cfg->bits_heavy);
        if (bps > cfg->row_bytes) {
            E4("stream %u: %llu B/sample > row_bytes=%u", s,
               (unsigned long long)bps, cfg->row_bytes); return NULL;
        }
    }

    /* Layout. */
    uint64_t off = sizeof(rx4_header_t);
    uint64_t tags_off[RX4_MAX_DM], steps_off[RX4_MAX_DM], data_off[RX4_MAX_DM];
    for (uint32_t d = 0; d < cfg->n_dm; d++) {
        tags_off[d] = off;
        off = rx4_round_up(off + (uint64_t)cfg->n_stream * cfg->t_buf[d] * 8, RX4_PAGE);
        steps_off[d] = off;
        off = rx4_round_up(off + (uint64_t)cfg->n_stream * cfg->t_buf[d] * 8, RX4_PAGE);
    }
    const uint64_t data_start = off;
    for (uint32_t d = 0; d < cfg->n_dm; d++) {
        data_off[d] = off;
        off = rx4_round_up(off + (uint64_t)cfg->n_stream * cfg->t_buf[d]
                                 * cfg->row_bytes, RX4_PAGE);
    }
    const uint64_t size = off;

    rx4_ring_t *r = (rx4_ring_t *)calloc(1, sizeof(rx4_ring_t));
    if (!r) { E4("out of memory"); return NULL; }
    strncpy(r->name, name, SHM_NAME_MAX);
    r->name[SHM_NAME_MAX] = '\0';
    r->fd = -1;

    (void)shm_unlink(name);   /* a fresh object: no stale rows, zero pages */
    r->fd = shm_open(name, O_CREAT | O_EXCL | O_RDWR, 0660);
    if (r->fd < 0) { E4("shm_open(%s): %s", name, strerror(errno)); free(r); return NULL; }
    if (ftruncate(r->fd, (off_t)size) < 0) {
        E4("ftruncate(%llu): %s", (unsigned long long)size, strerror(errno));
        close(r->fd); shm_unlink(name); free(r); return NULL;
    }
    void *base = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, r->fd, 0);
    if (base == MAP_FAILED) {
        E4("mmap(%llu): %s", (unsigned long long)size, strerror(errno));
        close(r->fd); shm_unlink(name); free(r); return NULL;
    }
    r->base = (uint8_t *)base;
    r->hdr = (rx4_header_t *)base;
    r->size = size;

    rx4_header_t *h = r->hdr;
    h->magic = RX4_MAGIC;
    h->version = RX4_VERSION;
    h->header_bytes = (uint32_t)sizeof(rx4_header_t);
    h->n_dm = cfg->n_dm;
    h->n_stream = cfg->n_stream;
    h->n_sub = cfg->n_sub;
    h->row_bytes = cfg->row_bytes;
    h->bits_main = cfg->bits_main;
    h->bits_heavy = cfg->bits_heavy;
    h->value_kind = cfg->value_kind;
    h->n_grid = cfg->n_grid;
    h->quant_mode = cfg->quant_mode;
    h->s_main = cfg->s_main;
    h->s_heavy = cfg->s_heavy;
    h->check_scales = cfg->check_scales ? 1u : 0u;
    h->shm_size = size;
    h->data_start = data_start;
    h->create_unix_ns = rx4_unix_ns();
    h->writer_pid = (uint64_t)getpid();
    h->hole_timeout_ns = cfg->hole_timeout_ns;
    uint64_t gen = 0;
    int ufd = open("/dev/urandom", O_RDONLY);
    if (ufd >= 0) {
        if (read(ufd, &gen, sizeof(gen)) != (ssize_t)sizeof(gen)) gen = 0;
        close(ufd);
    }
    if (!gen) gen = h->create_unix_ns ^ ((uint64_t)getpid() << 32);
    h->generation = gen;
    memset(r->dm_lut, -1, sizeof(r->dm_lut));
    for (uint32_t d = 0; d < cfg->n_dm; d++) {
        rx4_dm_desc_t *dd = &h->dms[d];
        dd->dm_global = cfg->dm_global[d];
        dd->t_int_factor = cfg->t_int_factor[d];
        dd->t_buf = cfg->t_buf[d];
        dd->reorder_rows = cfg->reorder_rows[d];
        dd->tags_off = tags_off[d];
        dd->steps_off = steps_off[d];
        dd->data_off = data_off[d];
        r->dm_lut[cfg->dm_global[d]] = (int8_t)d;
    }
    for (uint32_t s = 0; s < cfg->n_stream; s++) {
        rx4_stream_desc_t *sd = &h->streams[s];
        sd->n_values = cfg->stream_n_values[s];
        sd->n_heavy = cfg->stream_n_heavy[s];
        sd->bytes_per_sample = sd->n_values
            ? (uint32_t)rx4_bps(sd->n_values, sd->n_heavy, cfg->bits_main,
                                cfg->bits_heavy)
            : 0u;
    }
    if (prefault)
        memset(r->base + sizeof(rx4_header_t), 0, size - sizeof(rx4_header_t));
    __atomic_store_n(&h->heartbeat_ns, rx4_now_ns(), __ATOMIC_RELAXED);
    __atomic_store_n(&h->state, RX4_STATE_READY, __ATOMIC_RELEASE);
    return r;
#undef E4
}

void
rx4_close(rx4_ring_t *r)
{
    if (!r) return;
    if (r->hdr) {
        __atomic_store_n(&r->hdr->state, RX4_STATE_CLOSED, __ATOMIC_RELEASE);
        munmap(r->base, r->size);
    }
    if (r->fd >= 0) close(r->fd);
    free(r);
}

int
rx4_unlink(const char *name)
{
    return shm_unlink(name);
}

void *
rx4_base(rx4_ring_t *r)
{
    return r ? (void *)r->base : NULL;
}

uint64_t
rx4_size(rx4_ring_t *r)
{
    return r ? (uint64_t)r->size : 0;
}

/* One row, seqlock-style (see the section comment). src == NULL zero-fills. */
static void
rx4_write_row(rx4_ring_t *r, uint32_t d, uint32_t s, uint64_t seq,
              const uint8_t *src, uint64_t bps, uint64_t state,
              float step_main, float step_heavy)
{
    uint64_t *tp = rx4_tag_ptr(r, d, s, seq);
    uint8_t *row = rx4_row_ptr(r, d, s, seq);
    float *sp = rx4_steps_ptr(r, d, s, seq);
    const uint64_t rb = r->hdr->row_bytes;
    __atomic_store_n(tp, RX4_TAG_WRITING, __ATOMIC_RELAXED);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    sp[0] = src ? step_main : 0.0f;
    sp[1] = src ? step_heavy : 0.0f;
    if (src) {
        memcpy(row, src, bps);
        if (bps < rb) memset(row + bps, 0, rb - bps);
    } else {
        memset(row, 0, rb);
    }
    __atomic_store_n(tp, (seq & RX4_SEQ_MASK) | state, __ATOMIC_RELEASE);
}

/* Advance complete_through over final rows; declare holes for missing rows
 * that are reorder_rows behind max_end or below force_until. */
static void
rx4_advance(rx4_ring_t *r, uint32_t d, uint32_t s, uint64_t force_until,
            uint64_t now_ns)
{
    rx4_header_t *h = r->hdr;
    rx4_flow_t *f = &h->flows[d][s];
    const uint64_t rr = h->dms[d].reorder_rows;
    const uint64_t me = __atomic_load_n(&f->max_end, __ATOMIC_RELAXED);
    const uint64_t ct0 = __atomic_load_n(&f->complete_through, __ATOMIC_RELAXED);
    uint64_t ct = ct0, holes = 0;
    for (;;) {
        while (ct < me && rx4_row_final(
                   __atomic_load_n(rx4_tag_ptr(r, d, s, ct), __ATOMIC_RELAXED), ct))
            ct++;
        uint64_t hole_until = me > rr ? me - rr : 0;
        if (force_until > hole_until) hole_until = force_until;
        if (hole_until > me) hole_until = me;
        if (ct >= me || ct >= hole_until) break;
        rx4_write_row(r, d, s, ct, NULL, 0, RX4_TAG_HOLE, 0.0f, 0.0f);
        holes++;
        ct++;
    }
    if (holes) rx4_fadd(&f->rows_hole, holes);
    if (ct != ct0) {
        __atomic_store_n(&f->complete_through, ct, __ATOMIC_RELEASE);
        __atomic_store_n(&f->last_progress_ns, now_ns, __ATOMIC_RELEASE);
    }
    if (ct < me) {
        if (ct != ct0 || __atomic_load_n(&f->gap_since_ns, __ATOMIC_RELAXED) == 0)
            __atomic_store_n(&f->gap_since_ns, now_ns ? now_ns : 1, __ATOMIC_RELEASE);
    } else {
        __atomic_store_n(&f->gap_since_ns, 0, __ATOMIC_RELEASE);
    }
}

static void
rx4_flow_reset(rx4_flow_t *f, uint64_t seq, uint64_t now_ns)
{
    __atomic_store_n(&f->max_end, seq, __ATOMIC_RELEASE);
    __atomic_store_n(&f->complete_through, seq, __ATOMIC_RELEASE);
    __atomic_store_n(&f->last_progress_ns, now_ns, __ATOMIC_RELEASE);
    __atomic_store_n(&f->gap_since_ns, 0, __ATOMIC_RELEASE);
}

static void
rx4_place(rx4_ring_t *r, uint32_t d, uint32_t s, uint64_t seq_first,
          uint32_t k, const uint8_t *payload, uint64_t bps, uint64_t state,
          float step_main, float step_heavy, uint64_t now_ns)
{
    rx4_header_t *h = r->hdr;
    rx4_flow_t *f = &h->flows[d][s];
    const uint64_t tb = h->dms[d].t_buf;
    const uint64_t end = seq_first + k;
    rx4_fadd(&f->datagrams, 1);
    if (!__atomic_load_n(&f->started, __ATOMIC_RELAXED)) {
        __atomic_store_n(&f->first_seq, seq_first, __ATOMIC_RELAXED);
        rx4_flow_reset(f, seq_first, now_ns);
        __atomic_store_n(&f->started, 1, __ATOMIC_RELEASE);
    } else {
        const uint64_t ct = __atomic_load_n(&f->complete_through, __ATOMIC_RELAXED);
        const uint64_t me = __atomic_load_n(&f->max_end, __ATOMIC_RELAXED);
        if (seq_first >= me + tb || end + tb <= ct) {
            /* Jump beyond retention either way (sender restart / epoch
             * change / long outage): restart the flow at this datagram. */
            rx4_fadd(&f->resyncs, 1);
            rx4_flow_reset(f, seq_first, now_ns);
        } else if (end <= ct) {
            rx4_fadd(&f->rows_late, k);
            return;
        }
    }
    /* max_end first, so a reader seeing a WRITING tag can tell a lap. */
    if (end > __atomic_load_n(&f->max_end, __ATOMIC_RELAXED))
        __atomic_store_n(&f->max_end, end, __ATOMIC_RELEASE);
    const uint64_t ct = __atomic_load_n(&f->complete_through, __ATOMIC_RELAXED);
    uint64_t written = 0, late = 0, dup = 0;
    for (uint32_t i = 0; i < k; i++) {
        const uint64_t seq = seq_first + i;
        if (seq < ct) { late++; continue; }
        if (rx4_row_final(__atomic_load_n(rx4_tag_ptr(r, d, s, seq),
                                          __ATOMIC_RELAXED), seq)) {
            dup++;
            continue;
        }
        rx4_write_row(r, d, s, seq, payload ? payload + (size_t)i * bps : NULL,
                      bps, state, step_main, step_heavy);
        written++;
    }
    if (written)
        rx4_fadd((state & RX4_TAG_MISMATCH) ? &f->rows_mismatch : &f->rows_written,
                 written);
    if (late) rx4_fadd(&f->rows_late, late);
    if (dup) rx4_fadd(&f->rows_dup, dup);
    rx4_advance(r, d, s, 0, now_ns);
}

int
rx4_ingest(rx4_ring_t *r, const uint8_t *buf, size_t len, uint64_t now_ns,
           uint32_t port_chgroup)
{
    if (!r || !r->hdr || !buf) return -1;
    rx4_header_t *h = r->hdr;
    rx4_cadd(h, RX4_C_DATAGRAMS, 1);
    rx4_cadd(h, RX4_C_BYTES, (uint64_t)len);
#define REJECT(c) do { rx4_cadd(h, (c), 1); return (c); } while (0)
    if (len < F2_HDR) REJECT(RX4_C_BAD_LENGTH);
    f2_hdr_t fh;
    memcpy(&fh, buf, F2_HDR);
    if (fh.magic != F2_MAGIC) REJECT(RX4_C_BAD_MAGIC);
    if (fh.version != F2_VERSION) {
        if (fh.version == 1) rx4_cadd(h, RX4_C_V1_FRAMES, 1);
        REJECT(RX4_C_BAD_VERSION);
    }
    const uint32_t fl = fh.flags;
    if (!(fl & F2_FLAG_QUANTIZED) || (fl & F2_FLAG_RESERVED2)
        || (fl & ~F2_FLAGS_DEFINED)
        || (((fl & F2_FLAG_HEAVY) != 0) != (fh.n_heavy > 0)))
        REJECT(RX4_C_BAD_FLAGS);
    if (fh.k < 1
        || (fh.n_sub != 1 && fh.n_sub != 2 && fh.n_sub != 4)
        || (fh.bits_main != 8 && fh.bits_main != 10 && fh.bits_main != 12)
        || (fh.bits_heavy != 0 && fh.bits_heavy != 16)
        || fh.n_values < 1 || fh.n_heavy > fh.n_values
        || (fh.bits_heavy == 0 && fh.n_heavy > 0)
        || fh.value_kind > 1
        || !rx4_valid_tif(fh.t_int_factor)
        || fh.stream_id >= 16u * fh.n_sub
        || fh.seq_first >= RX4_SEQ_MASK - fh.k)
        REJECT(RX4_C_BAD_FIELD);
    const uint64_t bps = rx4_bps(fh.n_values, fh.n_heavy, fh.bits_main,
                                 fh.bits_heavy);
    if ((uint64_t)fh.payload_bytes != (uint64_t)(len - F2_HDR)
        || (uint64_t)fh.payload_bytes != (uint64_t)fh.k * bps
        || fh.payload_bytes > F2_MAX_PAYLOAD)
        REJECT(RX4_C_BAD_LENGTH);
    if (fh.t0_native != fh.seq_first * (uint64_t)fh.t_int_factor)
        REJECT(RX4_C_BAD_TIME);
    if (fh.n_sub != h->n_sub || fh.bits_main != h->bits_main
        || (fh.bits_heavy != 0 && fh.bits_heavy != h->bits_heavy)
        || fh.value_kind != h->value_kind || fh.n_grid != h->n_grid
        || bps > h->row_bytes)
        REJECT(RX4_C_FORMAT_MISMATCH);
    if (h->check_scales
        && (memcmp(&fh.s_main, &h->s_main, sizeof(float)) != 0
            || memcmp(&fh.s_heavy, &h->s_heavy, sizeof(float)) != 0))
        REJECT(RX4_C_FORMAT_MISMATCH);
    if (fh.stream_id >= h->n_stream) REJECT(RX4_C_BAD_FIELD);
    if (port_chgroup != UINT32_MAX && fh.stream_id / fh.n_sub != port_chgroup)
        REJECT(RX4_C_PORT_MISMATCH);
    const int d = r->dm_lut[fh.dm_idx];
    if (d < 0) REJECT(RX4_C_NOT_OWNED);
    if (fh.t_int_factor != h->dms[d].t_int_factor) REJECT(RX4_C_TIER_MISMATCH);
    const rx4_stream_desc_t *sd = &h->streams[fh.stream_id];
    if (sd->n_values && (fh.n_values != sd->n_values || fh.n_heavy != sd->n_heavy))
        REJECT(RX4_C_STREAM_MISMATCH);
    int mismatch = 0;
    if (__atomic_load_n(&sd->pid_set, __ATOMIC_ACQUIRE)
        && fh.pattern_id != __atomic_load_n(&sd->pattern_id, __ATOMIC_RELAXED))
        mismatch = 1;
    uint64_t state;
    if (mismatch) {
        state = RX4_TAG_MISMATCH;
    } else {
        state = RX4_TAG_PRESENT;
        if (fl & F2_FLAG_RFI_WARM) state |= RX4_TAG_RFI_WARM;
        if (fl & F2_FLAG_NOISE_WARM) state |= RX4_TAG_NOISE_WARM;
        if (fl & F2_FLAG_ROW_GUARD) state |= RX4_TAG_ROW_GUARD;
    }
    rx4_place(r, (uint32_t)d, fh.stream_id, fh.seq_first, fh.k,
              mismatch ? NULL : buf + F2_HDR, bps, state,
              fh.step_main, fh.step_heavy, now_ns);
    if (mismatch) REJECT(RX4_C_PATTERN_MISMATCH);
    rx4_cadd(h, RX4_C_OK, 1);
    return RX4_C_OK;
#undef REJECT
}

void
rx4_sweep(rx4_ring_t *r, uint64_t now_ns, uint64_t stream_mask)
{
    if (!r || !r->hdr) return;
    rx4_header_t *h = r->hdr;
    __atomic_store_n(&h->heartbeat_ns, now_ns, __ATOMIC_RELEASE);
    rx4_cadd(h, RX4_C_SWEEPS, 1);
    const uint64_t to = h->hole_timeout_ns;
    for (uint32_t d = 0; d < h->n_dm; d++) {
        for (uint32_t s = 0; s < h->n_stream; s++) {
            if (!((stream_mask >> s) & 1u)) continue;
            rx4_flow_t *f = &h->flows[d][s];
            if (!__atomic_load_n(&f->started, __ATOMIC_RELAXED)) continue;
            const uint64_t ct = __atomic_load_n(&f->complete_through, __ATOMIC_RELAXED);
            const uint64_t me = __atomic_load_n(&f->max_end, __ATOMIC_RELAXED);
            if (ct >= me) continue;
            const uint64_t gs = __atomic_load_n(&f->gap_since_ns, __ATOMIC_RELAXED);
            if (gs && now_ns > gs && now_ns - gs >= to)
                rx4_advance(r, d, s, me, now_ns);
        }
    }
}

int
rx4_set_expected_pid(rx4_ring_t *r, uint32_t stream, uint64_t pid)
{
    if (!r || !r->hdr || stream >= r->hdr->n_stream) return -1;
    rx4_stream_desc_t *sd = &r->hdr->streams[stream];
    __atomic_store_n(&sd->pattern_id, pid, __ATOMIC_RELAXED);
    __atomic_store_n(&sd->pid_set, 1u, __ATOMIC_RELEASE);
    return 0;
}

int
rx4_clear_expected_pid(rx4_ring_t *r, uint32_t stream)
{
    if (!r || !r->hdr || stream >= r->hdr->n_stream) return -1;
    __atomic_store_n(&r->hdr->streams[stream].pid_set, 0u, __ATOMIC_RELEASE);
    return 0;
}

/* ABI description for the Python reader (layout cross-check). */
int
rx4_abi(uint64_t *out, uint32_t n)
{
    const uint64_t v[] = {
        sizeof(rx4_header_t),
        offsetof(rx4_header_t, counters),
        offsetof(rx4_header_t, dms),
        offsetof(rx4_header_t, streams),
        offsetof(rx4_header_t, flows),
        sizeof(rx4_dm_desc_t),
        sizeof(rx4_stream_desc_t),
        sizeof(rx4_flow_t),
        RX4_N_COUNTERS,
        RX4_C_N,
        offsetof(rx4_header_t, heartbeat_ns),
        offsetof(rx4_header_t, state),
        F2_HDR,
        sizeof(rx4_config_t),
        offsetof(rx4_flow_t, gap_since_ns),
        offsetof(rx4_dm_desc_t, steps_off),
    };
    const uint32_t m = (uint32_t)(sizeof(v) / sizeof(v[0]));
    if (out)
        for (uint32_t i = 0; i < n && i < m; i++) out[i] = v[i];
    return (int)m;
}

static inline int
rx4_reader_ok(const rx4_header_t *h, uint32_t d)
{
    return h && h->magic == RX4_MAGIC && h->version == RX4_VERSION
           && d < h->n_dm;
}

int
rx4_scan(const void *base, uint32_t d, uint64_t *out_ct, uint64_t *out_me,
         uint64_t *out_lp)
{
    const rx4_header_t *h = (const rx4_header_t *)base;
    if (!rx4_reader_ok(h, d)) return -1;
    for (uint32_t s = 0; s < h->n_stream; s++) {
        const rx4_flow_t *f = &h->flows[d][s];
        if (out_ct) out_ct[s] = __atomic_load_n(&f->complete_through, __ATOMIC_ACQUIRE);
        if (out_me) out_me[s] = __atomic_load_n(&f->max_end, __ATOMIC_ACQUIRE);
        if (out_lp) out_lp[s] = __atomic_load_n(&f->last_progress_ns, __ATOMIC_ACQUIRE);
    }
    return 0;
}

static inline uint8_t
rx4_classify(uint64_t t, uint64_t seq, uint64_t me, uint64_t tb)
{
    if (t == RX4_TAG_WRITING)
        return me > seq + tb ? (uint8_t)RX4_RV_LAPPED : (uint8_t)RX4_RV_MISSING;
    const uint64_t ts = t & RX4_SEQ_MASK;
    if (ts == seq) {
        if (t & RX4_TAG_PRESENT) {
            uint8_t v = RX4_RV_PRESENT;
            if (t & RX4_TAG_RFI_WARM) v |= RX4_RV_RFI_WARMING_UP;
            if (t & RX4_TAG_NOISE_WARM) v |= RX4_RV_NOISE_WARMUP;
            if (t & RX4_TAG_ROW_GUARD) v |= RX4_RV_ROW_GUARD;
            return v;
        }
        if (t & RX4_TAG_HOLE) return RX4_RV_HOLE;
        if (t & RX4_TAG_MISMATCH) return RX4_RV_PATTERN_MISMATCH;
        return RX4_RV_MISSING;
    }
    if (ts > seq && (t & RX4_TAG_FINAL)) return RX4_RV_LAPPED;
    return RX4_RV_MISSING;
}

static inline void
rx4_count(uint64_t *c, uint8_t v)
{
    if (v & RX4_RV_PRESENT) c[0]++;
    if (v & RX4_RV_HOLE) c[1]++;
    if (v & RX4_RV_PATTERN_MISMATCH) c[2]++;
    if (v & RX4_RV_MISSING) c[3]++;
    if (v & RX4_RV_LAPPED) c[4]++;
    if (v & RX4_RV_RFI_WARMING_UP) c[5]++;
    if (v & RX4_RV_NOISE_WARMUP) c[6]++;
    if (v & RX4_RV_ROW_GUARD) c[7]++;
}

/* out_validity: uint8 [n_stream][n_rows]; out_counts (optional): u64[8]
 * += {present, hole, mismatch, missing, lapped, rfi_warm, noise_warm, 0}. */
int
rx4_window_validity(const void *base, uint32_t d, uint64_t t_first,
                    uint32_t n_rows, uint8_t *out_v, uint64_t *out_counts)
{
    const rx4_header_t *h = (const rx4_header_t *)base;
    if (!rx4_reader_ok(h, d) || !out_v) return -1;
    const rx4_dm_desc_t *dd = &h->dms[d];
    const uint64_t tb = dd->t_buf;
    if (n_rows > tb) return -2;
    const uint64_t *tags = (const uint64_t *)((const uint8_t *)base + dd->tags_off);
    uint64_t c[8] = {0};
    for (uint32_t s = 0; s < h->n_stream; s++) {
        const uint64_t me = __atomic_load_n(&h->flows[d][s].max_end, __ATOMIC_ACQUIRE);
        const uint64_t *ts = tags + (size_t)s * tb;
        for (uint32_t i = 0; i < n_rows; i++) {
            const uint64_t seq = t_first + i;
            const uint64_t t = __atomic_load_n(&ts[seq % tb], __ATOMIC_ACQUIRE);
            const uint8_t v = rx4_classify(t, seq, me, tb);
            out_v[(size_t)s * n_rows + i] = v;
            rx4_count(c, v);
        }
    }
    if (out_counts)
        for (int j = 0; j < 8; j++) out_counts[j] += c[j];
    return 0;
}

/* Copy a window into out_rows [n_stream][n_rows][row_bytes]; every row that
 * is not PRESENT (or is lapped during the copy) is zero-filled. */
int
rx4_copy_window(const void *base, uint32_t d, uint64_t t_first,
                uint32_t n_rows, uint8_t *out_rows, float *out_steps,
                uint8_t *out_v, uint64_t *out_counts)
{
    const rx4_header_t *h = (const rx4_header_t *)base;
    if (!rx4_reader_ok(h, d) || !out_v || !out_rows) return -1;
    const rx4_dm_desc_t *dd = &h->dms[d];
    const uint64_t tb = dd->t_buf;
    const size_t rb = h->row_bytes;
    if (n_rows > tb) return -2;
    const uint64_t *tags = (const uint64_t *)((const uint8_t *)base + dd->tags_off);
    const uint8_t *data = (const uint8_t *)base + dd->data_off;
    const float *steps = (const float *)((const uint8_t *)base + dd->steps_off);
    uint64_t c[8] = {0};
    for (uint32_t s = 0; s < h->n_stream; s++) {
        const uint64_t me = __atomic_load_n(&h->flows[d][s].max_end, __ATOMIC_ACQUIRE);
        for (uint32_t i = 0; i < n_rows; i++) {
            const uint64_t seq = t_first + i;
            const size_t idx = (size_t)s * tb + (size_t)(seq % tb);
            const uint64_t t1 = __atomic_load_n(&tags[idx], __ATOMIC_ACQUIRE);
            uint8_t v = rx4_classify(t1, seq, me, tb);
            uint8_t *dst = out_rows + ((size_t)s * n_rows + i) * rb;
            float *sdst = out_steps ? out_steps + 2 * ((size_t)s * n_rows + i) : NULL;
            if (v & RX4_RV_PRESENT) {
                memcpy(dst, data + idx * rb, rb);
                if (sdst) { sdst[0] = steps[2 * idx]; sdst[1] = steps[2 * idx + 1]; }
                __atomic_thread_fence(__ATOMIC_ACQUIRE);
                const uint64_t t2 = __atomic_load_n(&tags[idx], __ATOMIC_RELAXED);
                if (t2 != t1) {
                    v = RX4_RV_LAPPED;
                    memset(dst, 0, rb);
                    if (sdst) { sdst[0] = 0.0f; sdst[1] = 0.0f; }
                }
            } else {
                memset(dst, 0, rb);
                if (sdst) { sdst[0] = 0.0f; sdst[1] = 0.0f; }
            }
            out_v[(size_t)s * n_rows + i] = v;
            rx4_count(c, v);
        }
    }
    if (out_counts)
        for (int j = 0; j < 8; j++) out_counts[j] += c[j];
    return 0;
}

/* After a zero-copy consumer has read a window: rows marked PRESENT whose
 * tag changed since are re-marked LAPPED (their bytes were overwritten). */
int
rx4_recheck(const void *base, uint32_t d, uint64_t t_first, uint32_t n_rows,
            uint8_t *v, uint64_t *out_n_changed)
{
    const rx4_header_t *h = (const rx4_header_t *)base;
    if (!rx4_reader_ok(h, d) || !v) return -1;
    const rx4_dm_desc_t *dd = &h->dms[d];
    const uint64_t tb = dd->t_buf;
    if (n_rows > tb) return -2;
    const uint64_t *tags = (const uint64_t *)((const uint8_t *)base + dd->tags_off);
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    uint64_t changed = 0;
    for (uint32_t s = 0; s < h->n_stream; s++) {
        for (uint32_t i = 0; i < n_rows; i++) {
            uint8_t *vp = &v[(size_t)s * n_rows + i];
            if (!(*vp & RX4_RV_PRESENT)) continue;
            const uint64_t seq = t_first + i;
            const uint64_t t = __atomic_load_n(
                &tags[(size_t)s * tb + (size_t)(seq % tb)], __ATOMIC_ACQUIRE);
            if (!(t != RX4_TAG_WRITING && (t & RX4_SEQ_MASK) == seq
                  && (t & RX4_TAG_PRESENT))) {
                *vp = RX4_RV_LAPPED;
                changed++;
            }
        }
    }
    if (out_n_changed) *out_n_changed += changed;
    return 0;
}

/* ---- pread(2) access ---------------------------------------------------------
 * The production reader never maps the segment (minor faults on a live ring
 * cost real data, 2026-10-22), so it copies with pread. In numpy that is ~3
 * preads per stream plus a dozen array ops per call, every pread dropping and
 * retaking the GIL while the overlap engine's copy threads contend with its
 * cycle thread (gridkern RESULTS §6.3, 2026-12-05). rx4_pread_copy is the same
 * copy in ONE call -- ctypes releases the GIL for all of it -- and returns what
 * the numpy path (recv_ring.py _copy_streams) returns
 * (tests/x2/test_rx4_pread_copy.py):
 *   1. max_end of streams [s0, s1) of DM slot d (flows);
 *   2. tags t1 of rows [t_first, t_first + n_rows), per stream 1-2 preads;
 *   3. classify (rx4_classify);
 *   4. every row's bytes, per stream 1-2 preads, into out_rows (stream j at
 *      out_rows + j * out_stride, rows contiguous at row_bytes), and steps
 *      (f32 [2] per row, stream j at out_steps + j * steps_stride bytes) if
 *      out_steps;
 *   5. tags t2: a PRESENT row whose tag changed meanwhile is LAPPED;
 *   6. every non-PRESENT row zero-filled (bytes and steps);
 *   7. out_counts[b] += rows carrying RV bit b (b = 0..7), and *out_n_final =
 *      streams of the DM (all n_stream) final through t_first + n_rows, from
 *      the flows re-read after the copy.
 * The layout (t_buf, region offsets, row_bytes, n_stream) is the caller's
 * parsed header. Returns 0; -1 bad arguments; -2 n_rows > t_buf; -3 pread
 * error or short read; -4 out of memory. */

static int
rx4_pread_full(int fd, void *dst, size_t n, uint64_t off)
{
    uint8_t *p = (uint8_t *)dst;
    while (n) {
        const ssize_t got = pread(fd, p, n, (off_t)off);
        if (got < 0) {
            if (errno == EINTR) continue;
            return -3;
        }
        if (got == 0) return -3;
        p += got;
        n -= (size_t)got;
        off += (uint64_t)got;
    }
    return 0;
}

/* rows [t_first, t_first + n_rows) of stream s of a [n_stream][tb] x item region */
static int
rx4_pread_rows(int fd, uint64_t region_off, uint64_t tb, size_t item, uint32_t s,
               uint64_t t_first, uint32_t n_rows, uint8_t *dst)
{
    const uint64_t base = region_off + (uint64_t)s * tb * item;
    const uint64_t i0 = t_first % tb;
    const uint64_t n1 = (uint64_t)n_rows < tb - i0 ? (uint64_t)n_rows : tb - i0;
    if (rx4_pread_full(fd, dst, (size_t)(n1 * item), base + i0 * item)) return -3;
    if (n1 < n_rows
        && rx4_pread_full(fd, dst + n1 * item, (size_t)((n_rows - n1) * item), base))
        return -3;
    return 0;
}

/* Steps 1-6 for per-stream row ranges (the core of rx4_pread_copy and
 * rx4_pread_copy_ragged): stream s0 + j (j < m) copies window rows [lo_j, hi_j)
 * (absolute rows t_first + i), lo_j = lo ? lo[j] : 0 and hi_j = hi ? hi[j] : n_rows;
 * hi_j <= lo_j copies nothing for that stream. Row i of stream j lands at
 * out_rows + j * out_stride + i * row_bytes, its steps at out_steps + j *
 * steps_stride + 8 i bytes, its validity at out_v[j * v_stride + i]: the RV bits,
 * or with v_present 1 / 0 = PRESENT or not (a numpy bool). c[b] += rows carrying
 * RV bit b. The phases run over every stream in rx4_pread_copy's order (flows,
 * all t1, all bytes, all t2, classify), so a uniform range is that function. */
static int
rx4_pread_ranges(int fd, uint32_t d, uint64_t t_buf, uint64_t tags_off,
                 uint64_t data_off, uint64_t steps_off, uint32_t row_bytes,
                 uint64_t t_first, uint32_t n_rows, uint32_t s0, uint32_t m,
                 const int64_t *lo, const int64_t *hi, uint8_t *out_rows,
                 uint64_t out_stride, float *out_steps, uint64_t steps_stride,
                 uint8_t *out_v, uint64_t v_stride, int v_present, uint64_t *c)
{
    size_t nv = 0;
    for (uint32_t j = 0; j < m; j++) {
        const int64_t a = lo ? lo[j] : 0, b = hi ? hi[j] : (int64_t)n_rows;
        if (b <= a) continue;
        if (a < 0) return -1;
        if (b > (int64_t)n_rows) return -2;
        nv += (size_t)(b - a);
    }
    if (!nv) return 0;
    const size_t rb = row_bytes;
    const uint64_t flows_off = offsetof(rx4_header_t, flows)
                               + (uint64_t)d * RX4_MAX_STREAM * sizeof(rx4_flow_t);
    rx4_flow_t *fl = (rx4_flow_t *)malloc((size_t)m * sizeof(rx4_flow_t));
    uint64_t *t1 = (uint64_t *)malloc(2 * nv * sizeof(uint64_t));
    if (!fl || !t1) {
        free(fl);
        free(t1);
        return -4;
    }
    uint64_t *t2 = t1 + nv;
    int rc = rx4_pread_full(fd, fl, (size_t)m * sizeof(rx4_flow_t),
                            flows_off + (uint64_t)s0 * sizeof(rx4_flow_t));
    size_t k = 0;
    for (uint32_t j = 0; !rc && j < m; j++) {
        const int64_t a = lo ? lo[j] : 0, b = hi ? hi[j] : (int64_t)n_rows;
        if (b <= a) continue;
        rc = rx4_pread_rows(fd, tags_off, t_buf, 8, s0 + j, t_first + (uint64_t)a,
                            (uint32_t)(b - a), (uint8_t *)(t1 + k));
        k += (size_t)(b - a);
    }
    for (uint32_t j = 0; !rc && j < m; j++) {
        const int64_t a = lo ? lo[j] : 0, b = hi ? hi[j] : (int64_t)n_rows;
        if (b <= a) continue;
        rc = rx4_pread_rows(fd, data_off, t_buf, rb, s0 + j, t_first + (uint64_t)a,
                            (uint32_t)(b - a),
                            out_rows + (size_t)j * out_stride + (size_t)a * rb);
        if (!rc && out_steps)
            rc = rx4_pread_rows(fd, steps_off, t_buf, 8, s0 + j, t_first + (uint64_t)a,
                                (uint32_t)(b - a),
                                (uint8_t *)out_steps + (size_t)j * steps_stride
                                + (size_t)a * 8);
    }
    k = 0;
    for (uint32_t j = 0; !rc && j < m; j++) {
        const int64_t a = lo ? lo[j] : 0, b = hi ? hi[j] : (int64_t)n_rows;
        if (b <= a) continue;
        rc = rx4_pread_rows(fd, tags_off, t_buf, 8, s0 + j, t_first + (uint64_t)a,
                            (uint32_t)(b - a), (uint8_t *)(t2 + k));
        k += (size_t)(b - a);
    }
    if (rc) {
        free(fl);
        free(t1);
        return rc;
    }
    k = 0;
    for (uint32_t j = 0; j < m; j++) {
        const int64_t a = lo ? lo[j] : 0, b = hi ? hi[j] : (int64_t)n_rows;
        if (b <= a) continue;
        const uint64_t me = fl[j].max_end;
        uint8_t *row = out_rows + (size_t)j * out_stride;
        float *st = out_steps ? (float *)((uint8_t *)out_steps + (size_t)j * steps_stride) : NULL;
        uint8_t *vj = out_v + (size_t)j * v_stride;
        for (int64_t i = a; i < b; i++, k++) {
            uint8_t v = rx4_classify(t1[k], t_first + (uint64_t)i, me, t_buf);
            if ((v & RX4_RV_PRESENT) && t2[k] != t1[k]) v = RX4_RV_LAPPED;
            if (!(v & RX4_RV_PRESENT)) {
                memset(row + (size_t)i * rb, 0, rb);
                if (st) st[2 * i] = st[2 * i + 1] = 0.0f;
            }
            vj[i] = v_present ? (uint8_t)(v & RX4_RV_PRESENT) : v;
            for (int bit = 0; bit < 8; bit++) c[bit] += (v >> bit) & 1u;
        }
    }
    free(fl);
    free(t1);
    return 0;
}

int
rx4_pread_copy(int fd, uint32_t d, uint32_t n_stream, uint64_t t_buf,
               uint64_t tags_off, uint64_t data_off, uint64_t steps_off,
               uint32_t row_bytes, uint64_t t_first, uint32_t n_rows,
               uint32_t s0, uint32_t s1, uint8_t *out_rows, uint64_t out_stride,
               float *out_steps, uint64_t steps_stride, uint8_t *out_v,
               uint64_t *out_counts, uint32_t *out_n_final)
{
    if (fd < 0 || d >= RX4_MAX_DM || n_stream < 1 || n_stream > RX4_MAX_STREAM
        || s0 >= s1 || s1 > n_stream || n_rows == 0 || t_buf == 0 || !out_rows || !out_v)
        return -1;
    if (n_rows > t_buf) return -2;
    uint64_t c[8] = {0};
    int rc = rx4_pread_ranges(fd, d, t_buf, tags_off, data_off, steps_off, row_bytes,
                              t_first, n_rows, s0, s1 - s0, NULL, NULL, out_rows,
                              out_stride, out_steps, steps_stride, out_v, n_rows, 0, c);
    if (rc) return rc;
    if (out_n_final) {
        rx4_flow_t *fl = (rx4_flow_t *)malloc((size_t)n_stream * sizeof(rx4_flow_t));
        if (!fl) return -4;
        rc = rx4_pread_full(fd, fl, (size_t)n_stream * sizeof(rx4_flow_t),
                            offsetof(rx4_header_t, flows)
                            + (uint64_t)d * RX4_MAX_STREAM * sizeof(rx4_flow_t));
        if (!rc) {
            uint32_t nf = 0;
            for (uint32_t s = 0; s < n_stream; s++)
                nf += fl[s].complete_through >= t_first + n_rows;
            *out_n_final = nf;
        }
        free(fl);
        if (rc) return rc;
    }
    if (out_counts)
        for (int b = 0; b < 8; b++) out_counts[b] += c[b];
    return 0;
}

/* The streamed prefetch's increment in ONE call (gridkern RESULTS §6.6 "fewer,
 * larger calls", 2026-12-05): stream s0 + j copies window rows [lo[j], hi[j]) of
 * [t_first, t_first + n_rows) -- every stream its own range, hi[j] <= lo[j] skips
 * it -- into out_rows + j * out_stride + lo[j] * row_bytes (the staging window's
 * rows), steps likewise if out_steps, validity at out_v + j * v_stride + lo[j]
 * (RV bits, or 1 / 0 = PRESENT with v_present: a numpy bool window). Per stream
 * exactly what rx4_pread_copy does for that stream's range (shared core;
 * tests/x2/test_rx4_pread_copy.py); no n_final (the caller has the release state).
 * out_counts[b] += rows carrying RV bit b. Returns 0; -1 bad arguments; -2 a range
 * past n_rows or n_rows > t_buf; -3 pread error or short read; -4 out of memory. */
int
rx4_pread_copy_ragged(int fd, uint32_t d, uint32_t n_stream, uint64_t t_buf,
                      uint64_t tags_off, uint64_t data_off, uint64_t steps_off,
                      uint32_t row_bytes, uint64_t t_first, uint32_t n_rows,
                      uint32_t s0, uint32_t s1, const int64_t *lo, const int64_t *hi,
                      uint8_t *out_rows, uint64_t out_stride, float *out_steps,
                      uint64_t steps_stride, uint8_t *out_v, uint64_t v_stride,
                      uint32_t v_present, uint64_t *out_counts)
{
    if (fd < 0 || d >= RX4_MAX_DM || n_stream < 1 || n_stream > RX4_MAX_STREAM
        || s0 >= s1 || s1 > n_stream || n_rows == 0 || t_buf == 0 || !lo || !hi
        || !out_rows || !out_v)
        return -1;
    if (n_rows > t_buf) return -2;
    uint64_t c[8] = {0};
    const int rc = rx4_pread_ranges(fd, d, t_buf, tags_off, data_off, steps_off,
                                    row_bytes, t_first, n_rows, s0, s1 - s0, lo, hi,
                                    out_rows, out_stride, out_steps, steps_stride,
                                    out_v, v_stride, v_present != 0, c);
    if (rc) return rc;
    if (out_counts)
        for (int b = 0; b < 8; b++) out_counts[b] += c[b];
    return 0;
}
