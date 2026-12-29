#include <stdint.h>
#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

/*
 * microbot: freestanding, zero-dependency, deterministic signed-integer neural kernel.
 * Compiled twice from identical source:
 *   - microbot-simd.wasm:   clang --target=wasm32 -O3 -msimd128 ...
 *   - microbot-scalar.wasm: clang --target=wasm32 -O3 ...
 *
 * All operations are 0-bit identical across WASM SIMD, WASM Scalar, and JsMicroKernel.
 *
 * Arena layout (256 KB, 16-byte aligned, zero malloc, zero libc):
 *   0x00000 .. 0x2FFFF (192 KB): Descriptors, weights, biases, FiLM chips
 *   0x30000 .. 0x31FFF (  8 KB): Scratch A
 *   0x32000 .. 0x33FFF (  8 KB): Scratch B
 *   0x34000 .. 0x34FFF (  4 KB): Input / Polar / Set / Output buffers
 *   0x35000 .. 0x3507F (128  B): Fast-Weights (int16_t[64], exact 2 CPU cache lines)
 *   0x35080 .. 0x35FFF (3.8 KB): Active FiLM (gamma, beta) buffer
 */

#define ARENA_BYTES 262144u
#define FAST_OFF    0x35000u
#define FAST_LEN    64u
#define MEM_OFF     0x36000u
#define MEM_LEN     256u

static uint8_t arena[ARENA_BYTES] __attribute__((aligned(16)));

enum {
  OP_DENSE_I8      = 1,
  OP_DENSE_TERNARY = 2,
  OP_POLAR_CONV1D  = 3,
  OP_POLAR_POOL    = 4,
  OP_SET_POOL      = 5,
  OP_FILM          = 6,
  OP_FAST_APPLY    = 7,
  OP_ADD           = 8,
  OP_EMA_STATE     = 9,
  OP_SET_ATTN      = 10,
};

typedef struct {
  uint8_t op;
  uint8_t act_mode; /* 0=linear(i32), 1=ReLU(i8), 2=HardTanh(i8) */
  uint8_t shift;    /* post_shift or out_shift */
  uint8_t pad;
  int16_t mul;
  uint16_t p0;      /* in_dim / n_rays / n_items */
  uint16_t p1;      /* out_dim / c_in / d_in */
  uint16_t p2;      /* c_out / d_out / unused */
  uint32_t w_off;   /* weight offset (or g_off for OP_FILM) */
  uint32_t b_off;   /* bias offset (or b_off for OP_FILM) */
  uint32_t in_off;  /* input offset (or buf_off for OP_FILM, feat_off for OP_FAST_APPLY) */
  uint32_t out_off; /* output offset (or out32_off for OP_FAST_APPLY) */
} OpDesc;

__attribute__((export_name("arena_ptr")))
uint32_t arena_ptr(void) {
  return (uint32_t)(uintptr_t)arena;
}

__attribute__((export_name("fast_ptr")))
uint32_t fast_ptr(void) {
  return (uint32_t)(uintptr_t)(arena + FAST_OFF);
}

__attribute__((export_name("mem_ptr")))
uint32_t mem_ptr(void) {
  return (uint32_t)(uintptr_t)(arena + MEM_OFF);
}

__attribute__((export_name("mem_reset")))
void mem_reset(void) {
  int8_t* mem = (int8_t*)(arena + MEM_OFF);
  for (uint32_t i = 0; i < MEM_LEN; i++) mem[i] = 0;
}

__attribute__((export_name("arena_bytes")))
uint32_t arena_bytes(void) {
  return ARENA_BYTES;
}

__attribute__((export_name("is_simd")))
uint32_t is_simd(void) {
#ifdef __wasm_simd128__
  return 1u;
#else
  return 0u;
#endif
}

static inline int8_t clamp_i8(int32_t v, int32_t lo, int32_t hi) {
  if (v < lo) return (int8_t)lo;
  if (v > hi) return (int8_t)hi;
  return (int8_t)v;
}

static inline int16_t clamp_i16(int32_t v, int32_t lo, int32_t hi) {
  if (v < lo) return (int16_t)lo;
  if (v > hi) return (int16_t)hi;
  return (int16_t)v;
}

static inline int32_t dot_i8(const int8_t* w, const int8_t* x, int32_t len) {
#ifdef __wasm_simd128__
  v128_t acc = wasm_i32x4_splat(0);
  int32_t i = 0;
  for (; i + 16 <= len; i += 16) {
    v128_t vw = wasm_v128_load(w + i);
    v128_t vx = wasm_v128_load(x + i);
    v128_t wl = wasm_i16x8_extend_low_i8x16(vw);
    v128_t xl = wasm_i16x8_extend_low_i8x16(vx);
    v128_t wh = wasm_i16x8_extend_high_i8x16(vw);
    v128_t xh = wasm_i16x8_extend_high_i8x16(vx);
    acc = wasm_i32x4_add(acc, wasm_i32x4_dot_i16x8(wl, xl));
    acc = wasm_i32x4_add(acc, wasm_i32x4_dot_i16x8(wh, xh));
  }
  int32_t sum = wasm_i32x4_extract_lane(acc, 0)
              + wasm_i32x4_extract_lane(acc, 1)
              + wasm_i32x4_extract_lane(acc, 2)
              + wasm_i32x4_extract_lane(acc, 3);
  for (; i < len; i++) {
    sum += (int32_t)w[i] * (int32_t)x[i];
  }
  return sum;
#else
  int32_t sum = 0;
  for (int32_t i = 0; i < len; i++) {
    sum += (int32_t)w[i] * (int32_t)x[i];
  }
  return sum;
#endif
}

/*
 * Zero-multiply 2-bit packed ternary dot product.
 * Each byte holds 4 trits: 00=0, 01=+1, 10=-1, 11=0.
 * Under WASM SIMD v128, decodes 4 bytes -> 16 trits using swizzle + bit masks
 * and accumulates +x / -x with ZERO hardware multiply instructions.
 */
static inline int32_t dot_ternary_2b(const uint8_t* w_packed, const int8_t* x, int32_t len) {
#ifdef __wasm_simd128__
  const v128_t dup_idx = wasm_i8x16_const(
    0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3
  );
  const v128_t bit_mask = wasm_u8x16_const(
    0x03, 0x0C, 0x30, 0xC0,
    0x03, 0x0C, 0x30, 0xC0,
    0x03, 0x0C, 0x30, 0xC0,
    0x03, 0x0C, 0x30, 0xC0
  );
  const v128_t p1_pat = wasm_u8x16_const(
    0x01, 0x04, 0x10, 0x40,
    0x01, 0x04, 0x10, 0x40,
    0x01, 0x04, 0x10, 0x40,
    0x01, 0x04, 0x10, 0x40
  );
  const v128_t m1_pat = wasm_u8x16_const(
    0x02, 0x08, 0x20, 0x80,
    0x02, 0x08, 0x20, 0x80,
    0x02, 0x08, 0x20, 0x80,
    0x02, 0x08, 0x20, 0x80
  );
  v128_t acc = wasm_i32x4_splat(0);
  int32_t i = 0;
  for (; i + 16 <= len; i += 16) {
    const uint8_t* p = w_packed + (i >> 2);
    uint32_t word = (uint32_t)p[0]
                  | ((uint32_t)p[1] << 8)
                  | ((uint32_t)p[2] << 16)
                  | ((uint32_t)p[3] << 24);
    v128_t b = wasm_i8x16_swizzle(wasm_i32x4_make((int32_t)word, 0, 0, 0), dup_idx);
    v128_t masked = wasm_v128_and(b, bit_mask);
    v128_t pos_m = wasm_i8x16_eq(masked, p1_pat);
    v128_t neg_m = wasm_i8x16_eq(masked, m1_pat);
    v128_t vx = wasm_v128_load(x + i);
    v128_t xl = wasm_i16x8_extend_low_i8x16(vx);
    v128_t xh = wasm_i16x8_extend_high_i8x16(vx);
    v128_t pl = wasm_i16x8_extend_low_i8x16(pos_m);
    v128_t ml = wasm_i16x8_extend_low_i8x16(neg_m);
    v128_t ph = wasm_i16x8_extend_high_i8x16(pos_m);
    v128_t mh = wasm_i16x8_extend_high_i8x16(neg_m);
    v128_t dl = wasm_i16x8_sub(wasm_v128_and(xl, pl), wasm_v128_and(xl, ml));
    v128_t dh = wasm_i16x8_sub(wasm_v128_and(xh, ph), wasm_v128_and(xh, mh));
    acc = wasm_i32x4_add(acc, wasm_i32x4_extadd_pairwise_i16x8(dl));
    acc = wasm_i32x4_add(acc, wasm_i32x4_extadd_pairwise_i16x8(dh));
  }
  int32_t sum = wasm_i32x4_extract_lane(acc, 0)
              + wasm_i32x4_extract_lane(acc, 1)
              + wasm_i32x4_extract_lane(acc, 2)
              + wasm_i32x4_extract_lane(acc, 3);
  for (; i < len; i++) {
    uint8_t code = (w_packed[i >> 2] >> ((i & 3) << 1)) & 3u;
    if (code == 1u) sum += (int32_t)x[i];
    else if (code == 2u) sum -= (int32_t)x[i];
  }
  return sum;
#else
  int32_t sum = 0;
  for (int32_t i = 0; i < len; i++) {
    uint8_t code = (w_packed[i >> 2] >> ((i & 3) << 1)) & 3u;
    if (code == 1u) sum += (int32_t)x[i];
    else if (code == 2u) sum -= (int32_t)x[i];
  }
  return sum;
#endif
}

__attribute__((noinline, export_name("op_dense_i8")))
void op_dense_i8(
    uint32_t w_off, uint32_t b_off, uint32_t in_off, uint32_t out_off,
    uint32_t in_dim, uint32_t out_dim, int32_t mul, uint32_t shift, uint32_t act_mode
) {
  const int8_t* w = (const int8_t*)(arena + w_off);
  const int16_t* b = (const int16_t*)(arena + b_off);
  const int8_t* x = (const int8_t*)(arena + in_off);
  if (act_mode == 0u) {
    int32_t* out32 = (int32_t*)(arena + out_off);
    for (uint32_t j = 0; j < out_dim; j++) {
      int32_t acc = dot_i8(w + j * in_dim, x, (int32_t)in_dim);
      int32_t t = (acc >> 4) + (int32_t)b[j];
      out32[j] = (t * mul) >> shift;
    }
  } else {
    int8_t* out8 = (int8_t*)(arena + out_off);
    int32_t lo = act_mode == 1u ? 0 : -127;
    for (uint32_t j = 0; j < out_dim; j++) {
      int32_t acc = dot_i8(w + j * in_dim, x, (int32_t)in_dim);
      int32_t t = (acc >> 4) + (int32_t)b[j];
      out8[j] = clamp_i8((t * mul) >> shift, lo, 127);
    }
  }
}

__attribute__((noinline, export_name("op_dense_ternary")))
void op_dense_ternary(
    uint32_t w_off, uint32_t b_off, uint32_t in_off, uint32_t out_off,
    uint32_t in_dim, uint32_t out_dim, int32_t mul, uint32_t shift, uint32_t act_mode
) {
  const uint8_t* w = (const uint8_t*)(arena + w_off);
  const int16_t* b = (const int16_t*)(arena + b_off);
  const int8_t* x = (const int8_t*)(arena + in_off);
  uint32_t row_bytes = (in_dim + 3u) >> 2;
  if (act_mode == 0u) {
    int32_t* out32 = (int32_t*)(arena + out_off);
    for (uint32_t j = 0; j < out_dim; j++) {
      int32_t acc = dot_ternary_2b(w + j * row_bytes, x, (int32_t)in_dim);
      int32_t t = acc + (int32_t)b[j];
      out32[j] = (t * mul) >> shift;
    }
  } else {
    int8_t* out8 = (int8_t*)(arena + out_off);
    int32_t lo = act_mode == 1u ? 0 : -127;
    for (uint32_t j = 0; j < out_dim; j++) {
      int32_t acc = dot_ternary_2b(w + j * row_bytes, x, (int32_t)in_dim);
      int32_t t = acc + (int32_t)b[j];
      out8[j] = clamp_i8((t * mul) >> shift, lo, 127);
    }
  }
}

/* Circular 1D polar convolution (K=3 wrap-around). */
__attribute__((noinline, export_name("op_polar_conv1d")))
void op_polar_conv1d(
    uint32_t w_off, uint32_t b_off, uint32_t in_off, uint32_t out_off,
    uint32_t n_rays, uint32_t c_in, uint32_t c_out,
    int32_t mul, uint32_t shift, uint32_t act_mode
) {
  if (n_rays == 0u) return;
  const int8_t* w = (const int8_t*)(arena + w_off);
  const int16_t* b = (const int16_t*)(arena + b_off);
  const int8_t* x = (const int8_t*)(arena + in_off);
  uint32_t kw = 3u * c_in;
  int32_t lo = act_mode == 1u ? 0 : -127;

  for (uint32_t r = 0; r < n_rays; r++) {
    uint32_t rp = (r + n_rays - 1u) % n_rays;
    uint32_t rn = (r + 1u) % n_rays;
    const int8_t* xp = x + rp * c_in;
    const int8_t* xc = x + r * c_in;
    const int8_t* xn = x + rn * c_in;

    for (uint32_t co = 0; co < c_out; co++) {
      const int8_t* wc = w + co * kw;
      int32_t acc = dot_i8(wc, xp, (int32_t)c_in)
                  + dot_i8(wc + c_in, xc, (int32_t)c_in)
                  + dot_i8(wc + 2u * c_in, xn, (int32_t)c_in);
      int32_t t = (acc >> 4) + (int32_t)b[co];
      int32_t y = (t * mul) >> shift;
      uint32_t idx = r * c_out + co;
      if (act_mode == 0u) {
        ((int32_t*)(arena + out_off))[idx] = y;
      } else {
        ((int8_t*)(arena + out_off))[idx] = clamp_i8(y, lo, 127);
      }
    }
  }
}

/* Global [mean, max] pooling over a polar ring -> 2 * channels int8_t. */
__attribute__((noinline, export_name("op_polar_pool")))
void op_polar_pool(uint32_t in_off, uint32_t out_off, uint32_t n_rays, uint32_t channels) {
  const int8_t* x = (const int8_t*)(arena + in_off);
  int8_t* out = (int8_t*)(arena + out_off);
  if (n_rays == 0u) {
    for (uint32_t c = 0; c < channels * 2u; c++) out[c] = 0;
    return;
  }
  for (uint32_t c = 0; c < channels; c++) {
    int32_t sum = 0;
    int32_t mx = -128;
    for (uint32_t r = 0; r < n_rays; r++) {
      int32_t v = (int32_t)x[r * channels + c];
      sum += v;
      if (v > mx) mx = v;
    }
    int32_t avg = sum / (int32_t)n_rays;
    out[c] = clamp_i8(avg, -127, 127);
    out[channels + c] = clamp_i8(mx, -127, 127);
  }
}

/* DeepSets / variable-count entity encoder: shared dense+ReLU per item, then [mean, max] -> 2 * d_out int8_t. */
__attribute__((noinline, export_name("op_set_pool")))
void op_set_pool(
    uint32_t w_off, uint32_t b_off, uint32_t in_off, uint32_t out_off,
    uint32_t n_items, uint32_t d_in, uint32_t d_out, int32_t mul, uint32_t shift
) {
  int8_t* out = (int8_t*)(arena + out_off);
  if (n_items == 0u) {
    for (uint32_t j = 0; j < d_out * 2u; j++) out[j] = 0;
    return;
  }
  const int8_t* w = (const int8_t*)(arena + w_off);
  const int16_t* b = (const int16_t*)(arena + b_off);
  const int8_t* x = (const int8_t*)(arena + in_off);
  for (uint32_t j = 0; j < d_out; j++) {
    const int8_t* wj = w + j * d_in;
    int32_t bj = (int32_t)b[j];
    int32_t sum = 0;
    int32_t mx = 0;
    for (uint32_t n = 0; n < n_items; n++) {
      int32_t acc = dot_i8(wj, x + n * d_in, (int32_t)d_in);
      int32_t t = (acc >> 4) + bj;
      int32_t y = (t * mul) >> shift;
      if (y < 0) y = 0;
      else if (y > 127) y = 127;
      sum += y;
      if (y > mx) mx = y;
    }
    int32_t avg = sum / (int32_t)n_items;
    out[j] = (int8_t)avg;
    out[d_out + j] = (int8_t)mx;
  }
}

/* FiLM conditioning: y = ((x[j] * (128 + g[j])) >> 7) + b[j], clamped by act_mode. */
__attribute__((noinline, export_name("op_film")))
void op_film(uint32_t buf_off, uint32_t g_off, uint32_t b_off, uint32_t dim, uint32_t act_mode) {
  int8_t* x = (int8_t*)(arena + buf_off);
  const int8_t* g = (const int8_t*)(arena + g_off);
  const int8_t* b = (const int8_t*)(arena + b_off);
  int32_t lo = act_mode == 1u ? 0 : -127;
  for (uint32_t j = 0; j < dim; j++) {
    int32_t y = (((int32_t)x[j] * (128 + (int32_t)g[j])) >> 7) + (int32_t)b[j];
    x[j] = clamp_i8(y, lo, 127);
  }
}

/* 128-byte Fast-Weights (64 x int16_t = exact 2 CPU cache lines). */
__attribute__((export_name("fast_reset")))
void fast_reset(void) {
  int16_t* fw = (int16_t*)(arena + FAST_OFF);
  for (uint32_t i = 0; i < FAST_LEN; i++) fw[i] = 0;
}

__attribute__((noinline, export_name("fast_apply")))
void fast_apply(
    uint32_t feat_off, uint32_t out32_off, uint32_t in_dim, uint32_t out_dim, uint32_t out_shift
) {
  if (in_dim * out_dim > FAST_LEN) return;
  const int16_t* fw = (const int16_t*)(arena + FAST_OFF);
  const int8_t* feat = (const int8_t*)(arena + feat_off);
  int32_t* out32 = (int32_t*)(arena + out32_off);
  for (uint32_t o = 0; o < out_dim; o++) {
    int32_t sum = 0;
    const int16_t* row = fw + o * in_dim;
    for (uint32_t i = 0; i < in_dim; i++) {
      sum += (int32_t)row[i] * (int32_t)feat[i];
    }
    out32[o] += (sum >> out_shift);
  }
}

__attribute__((export_name("fast_update")))
void fast_update(
    uint32_t feat_off, uint32_t err_off,
    uint32_t in_dim, uint32_t out_dim, uint32_t lr_shift, uint32_t decay_q8
) {
  if (in_dim * out_dim > FAST_LEN) return;
  int16_t* fw = (int16_t*)(arena + FAST_OFF);
  const int8_t* feat = (const int8_t*)(arena + feat_off);
  const int8_t* err = (const int8_t*)(arena + err_off);
  int32_t dq = (int32_t)decay_q8;
  for (uint32_t o = 0; o < out_dim; o++) {
    int32_t eo = (int32_t)err[o];
    int16_t* row = fw + o * in_dim;
    for (uint32_t i = 0; i < in_dim; i++) {
      int32_t decayed = ((int32_t)row[i] * dq) >> 8;
      int32_t delta = (eo * (int32_t)feat[i]) >> lr_shift;
      row[i] = clamp_i16(decayed + delta, -1024, 1024);
    }
  }
}

/* Residual elementwise add: out[j] = clamp((a[j] + b[j]) >> shift, lo, 127). */
__attribute__((noinline, export_name("op_add")))
void op_add(
    uint32_t in_off, uint32_t src2_off, uint32_t out_off,
    uint32_t dim, uint32_t shift, uint32_t act_mode
) {
  const int8_t* a = (const int8_t*)(arena + in_off);
  const int8_t* b = (const int8_t*)(arena + src2_off);
  int8_t* out = (int8_t*)(arena + out_off);
  int32_t lo = act_mode == 1u ? 0 : -127;
  for (uint32_t j = 0; j < dim; j++) {
    int32_t y = ((int32_t)a[j] + (int32_t)b[j]) >> shift;
    out[j] = clamp_i8(y, lo, 127);
  }
}

/* Lightweight recurrent EMA state cell:
 *   alpha = clamp(128 + w[j], 8, 248)
 *   h[j]  = clamp((mem[slot+j] * alpha + x[j] * (256 - alpha)) >> 8, lo, 127)
 * Writes h[j] to both persistent mem[slot+j] and out[j]. */
__attribute__((noinline, export_name("op_ema_state")))
void op_ema_state(
    uint32_t w_off, uint32_t in_off, uint32_t out_off,
    uint32_t dim, uint32_t mem_slot, uint32_t act_mode
) {
  if (mem_slot + dim > MEM_LEN) return;
  const int8_t* w = (const int8_t*)(arena + w_off);
  const int8_t* x = (const int8_t*)(arena + in_off);
  int8_t* out = (int8_t*)(arena + out_off);
  int8_t* mem = (int8_t*)(arena + MEM_OFF + mem_slot);
  int32_t lo = act_mode == 1u ? 0 : -127;
  for (uint32_t j = 0; j < dim; j++) {
    int32_t alpha = 128 + (int32_t)w[j];
    if (alpha < 8) alpha = 8;
    else if (alpha > 248) alpha = 248;
    int32_t y = ((int32_t)mem[j] * alpha + (int32_t)x[j] * (256 - alpha)) >> 8;
    int8_t h = clamp_i8(y, lo, 127);
    mem[j] = h;
    out[j] = h;
  }
}

/* Attention-gated DeepSets encoder: row d_out scores each entity's importance (1..127),
 * then outputs [weighted_avg, max] -> 2 * d_out int8_t. */
__attribute__((noinline, export_name("op_set_attn")))
void op_set_attn(
    uint32_t w_off, uint32_t b_off, uint32_t in_off, uint32_t out_off,
    uint32_t n_items, uint32_t d_in, uint32_t d_out, int32_t mul, uint32_t shift
) {
  int8_t* out = (int8_t*)(arena + out_off);
  if (n_items == 0u) {
    for (uint32_t j = 0; j < d_out * 2u; j++) out[j] = 0;
    return;
  }
  if (n_items > 32u) n_items = 32u;
  const int8_t* w = (const int8_t*)(arena + w_off);
  const int16_t* b = (const int16_t*)(arena + b_off);
  const int8_t* x = (const int8_t*)(arena + in_off);

  int32_t scores[32];
  int32_t s_sum = 0;
  const int8_t* ws = w + d_out * d_in;
  int32_t bs = (int32_t)b[d_out];
  for (uint32_t n = 0; n < n_items; n++) {
    int32_t acc = dot_i8(ws, x + n * d_in, (int32_t)d_in);
    int32_t t = (acc >> 4) + bs;
    int32_t s = (t * mul) >> shift;
    if (s < 1) s = 1;
    else if (s > 127) s = 127;
    scores[n] = s;
    s_sum += s;
  }
  if (s_sum < 1) s_sum = 1;

  for (uint32_t j = 0; j < d_out; j++) {
    const int8_t* wj = w + j * d_in;
    int32_t bj = (int32_t)b[j];
    int32_t wsum = 0;
    int32_t mx = 0;
    for (uint32_t n = 0; n < n_items; n++) {
      int32_t acc = dot_i8(wj, x + n * d_in, (int32_t)d_in);
      int32_t t = (acc >> 4) + bj;
      int32_t y = (t * mul) >> shift;
      if (y < 0) y = 0;
      else if (y > 127) y = 127;
      wsum += scores[n] * y;
      if (y > mx) mx = y;
    }
    out[j] = (int8_t)(wsum / s_sum);
    out[d_out + j] = (int8_t)mx;
  }
}

/* Single JS->WASM boundary crossing for an entire graph. */
__attribute__((export_name("run_graph")))
void run_graph(uint32_t desc_off, uint32_t num_ops) {
  const OpDesc* ops = (const OpDesc*)(arena + desc_off);
  for (uint32_t k = 0; k < num_ops; k++) {
    const OpDesc* d = &ops[k];
    switch (d->op) {
      case OP_DENSE_I8:
        op_dense_i8(d->w_off, d->b_off, d->in_off, d->out_off, d->p0, d->p1, (int32_t)d->mul, d->shift, d->act_mode);
        break;
      case OP_DENSE_TERNARY:
        op_dense_ternary(d->w_off, d->b_off, d->in_off, d->out_off, d->p0, d->p1, (int32_t)d->mul, d->shift, d->act_mode);
        break;
      case OP_POLAR_CONV1D:
        op_polar_conv1d(d->w_off, d->b_off, d->in_off, d->out_off, d->p0, d->p1, d->p2, (int32_t)d->mul, d->shift, d->act_mode);
        break;
      case OP_POLAR_POOL:
        op_polar_pool(d->in_off, d->out_off, d->p0, d->p1);
        break;
      case OP_SET_POOL:
        op_set_pool(d->w_off, d->b_off, d->in_off, d->out_off, d->p0, d->p1, d->p2, (int32_t)d->mul, d->shift);
        break;
      case OP_FILM:
        op_film(d->in_off, d->w_off, d->b_off, d->p0, d->act_mode);
        break;
      case OP_FAST_APPLY:
        fast_apply(d->in_off, d->out_off, d->p0, d->p1, d->shift);
        break;
      case OP_ADD:
        op_add(d->in_off, d->b_off, d->out_off, d->p0, d->shift, d->act_mode);
        break;
      case OP_EMA_STATE:
        op_ema_state(d->w_off, d->in_off, d->out_off, d->p0, d->p1, d->act_mode);
        break;
      case OP_SET_ATTN:
        op_set_attn(d->w_off, d->b_off, d->in_off, d->out_off, d->p0, d->p1, d->p2, (int32_t)d->mul, d->shift);
        break;
      default:
        break;
    }
  }
}
