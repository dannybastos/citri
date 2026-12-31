#extension GL_EXT_control_flow_attributes : require
// Integer-dot chunk decoders for the Inkling2 quantized matvecs: a chunk is 32
// consecutive weights of a GGUF block, decoded to packed int8 codes dotted
// against the Q8_0 activation chunks written by quantize_x (10-word records:
// [d][8 words][bsum]). Each loader fills the chunk multipliers so that
//   contribution = dx * (dot(f, (lo, hi)) - m * bsum)
// where lo/hi are the two 16-element integer dots of the chunk, dx the
// activation scale and bsum the sum of the 32 activation quants.
//
// The codes are named scalars (never an array): a struct array reached through
// an out parameter lands in Function (local) storage and costs an order of
// magnitude (INKLING2.md lesson 17/18).

struct Chunk {
    uint c0, c1, c2, c3, c4, c5, c6, c7;
    vec2 f;
    float m;
};

// IQ grids live in the shared table buffer. Byte offsets follow the layout of
// build/iq-tables.bin: iq2xxs (256x8), iq3s (512x4), iq3xxs (256x4),
// iq2s (1024x8), iq2xs (512x8), iq1s (2048x8).
const uint T_IQ2XXS = 0u, T_IQ3S = 2048u, T_IQ3XXS = 4096u, T_IQ2S = 5120u, T_IQ2XS = 13312u, T_IQ1S = 17408u;

uint table_word(uint byteoff) { return w[p.tables + (byteoff >> 2)]; }

// IQ4_NL/XS byte-pair LUT appended after the grid tables (byte 33792 = word
// 8448 of the tables area): T[b] byte0 = level(low nibble), byte1 = level(high
// nibble). Replaces 8 dynamic-index iq4_levels calls (~44 ops each) per chunk
// with 4 table loads.
const uint T_IQ4PAIR = 8448u;
const uint T_Q2_0_LUT = 8704u;
void iq4_pair(uint v, out uint lo, out uint hi) {
    uint base = p.tables + T_IQ4PAIR;
    uint t0 = w[base + (v & 0xffu)];
    uint t1 = w[base + ((v >> 8u) & 0xffu)];
    uint t2 = w[base + ((v >> 16u) & 0xffu)];
    uint t3 = w[base + (v >> 24u)];
    lo = (t0 & 0xffu) | ((t1 & 0xffu) << 8u) | ((t2 & 0xffu) << 16u) | ((t3 & 0xffu) << 24u);
    hi = ((t0 >> 8u) & 0xffu) | (((t1 >> 8u) & 0xffu) << 8u) |
         (((t2 >> 8u) & 0xffu) << 16u) | (((t3 >> 8u) & 0xffu) << 24u);
}

// Negates the lanes of a packed word whose bit is set in the 4-bit nibble.
// Grid values are at least 4, so the packed negation never carries between
// lanes (mirrors Qwen4's compact_dot.glsl negate_bytes).
uint negate_bytes(uint v, uint signs) {
    uint sign = ((signs & 15u) * 0x00204081u) & 0x01010101u;
    return (v ^ (sign * 255u)) + sign;
}

// Weight types with an integer-dot chunk decoder (see load_chunk).
bool int_qtype(uint q) {
    return q == 8u || q == 20u || q == 42u || q == 12u || q == 13u || q == 14u || q == 23u ||
           q == 16u || q == 17u || q == 22u || q == 18u || q == 21u || q == 19u;
}

// Chunks per weight block: 1 (block 32), 2 (block 64) or 8 (block 256).
uint chunk_shift(uint qtype) {
    return (qtype == 8u || qtype == 20u) ? 0u : (qtype == 42u ? 1u : 3u);
}

// A 4-element signed IQ grid word: two table words each negated by nibble.
uint grid_pair_lo(uint gb, uint signs) { return negate_bytes(table_word(gb), signs); }
uint grid_pair_hi(uint gb, uint signs) { return negate_bytes(table_word(gb + 4u), signs >> 4u); }

// Decodes chunk c (32 elements) of the row starting at byte offset `base`.
void load_chunk(uint qtype, uint base, uint c, out Chunk ch) {
    ch.c0 = 0u; ch.c1 = 0u; ch.c2 = 0u; ch.c3 = 0u;
    ch.c4 = 0u; ch.c5 = 0u; ch.c6 = 0u; ch.c7 = 0u;
    ch.f = vec2(0.0);
    ch.m = 0.0;
    uint cshift = chunk_shift(qtype);
    uint blk = base + (c >> cshift) * quant_block_bytes(qtype);
    uint lc = c & ((1u << cshift) - 1u);
    if (qtype == 8u) {
        ch.f = vec2(half_at(blk));
        ch.c0 = u32_at(blk + 2u); ch.c1 = u32_at(blk + 6u);
        ch.c2 = u32_at(blk + 10u); ch.c3 = u32_at(blk + 14u);
        ch.c4 = u32_at(blk + 18u); ch.c5 = u32_at(blk + 22u);
        ch.c6 = u32_at(blk + 26u); ch.c7 = u32_at(blk + 30u);
    } else if (qtype == 20u) {
        ch.f = vec2(half_at(blk));
        iq4_pair(u32_at(blk + 2u), ch.c0, ch.c4);
        iq4_pair(u32_at(blk + 6u), ch.c1, ch.c5);
        iq4_pair(u32_at(blk + 10u), ch.c2, ch.c6);
        iq4_pair(u32_at(blk + 14u), ch.c3, ch.c7);
    } else if (qtype == 42u) {
        // Q2_0: 2-bit fields code {0..3}; the -1 offset is the bsum term. The
        // byte -> four packed codes LUT is appended at word 8704.
        float d = half_at(blk);
        ch.f = vec2(d);
        ch.m = d;
        uint qb = blk + 2u + 8u * lc;
        uint base = p.tables + T_Q2_0_LUT;
        ch.c0 = w[base + byte_at(qb)];
        ch.c1 = w[base + byte_at(qb + 1u)];
        ch.c2 = w[base + byte_at(qb + 2u)];
        ch.c3 = w[base + byte_at(qb + 3u)];
        ch.c4 = w[base + byte_at(qb + 4u)];
        ch.c5 = w[base + byte_at(qb + 5u)];
        ch.c6 = w[base + byte_at(qb + 6u)];
        ch.c7 = w[base + byte_at(qb + 7u)];
    } else if (qtype == 12u || qtype == 13u) {
        float d = half_at(blk), dmin = half_at(blk + 2u);
        ch.f = vec2(d * float(k4_scale(blk + 4u, lc)));
        ch.m = dmin * float(k4_min(blk + 4u, lc));
        uint qb = blk + (qtype == 13u ? 48u : 16u) + (lc >> 1u) * 32u;
        uint hb = blk + 16u;
        bool high = (lc & 1u) != 0u;
        bool five = qtype == 13u;
        uint v, qh;
        v = u32_at(qb + 0u);  qh = five ? ((u32_at(hb + 0u) >> lc) & 0x01010101u) << 4u : 0u;
        ch.c0 = (high ? ((v >> 4u) & 0x0f0f0f0fu) : (v & 0x0f0f0f0fu)) | qh;
        v = u32_at(qb + 4u);  qh = five ? ((u32_at(hb + 4u) >> lc) & 0x01010101u) << 4u : 0u;
        ch.c1 = (high ? ((v >> 4u) & 0x0f0f0f0fu) : (v & 0x0f0f0f0fu)) | qh;
        v = u32_at(qb + 8u);  qh = five ? ((u32_at(hb + 8u) >> lc) & 0x01010101u) << 4u : 0u;
        ch.c2 = (high ? ((v >> 4u) & 0x0f0f0f0fu) : (v & 0x0f0f0f0fu)) | qh;
        v = u32_at(qb + 12u); qh = five ? ((u32_at(hb + 12u) >> lc) & 0x01010101u) << 4u : 0u;
        ch.c3 = (high ? ((v >> 4u) & 0x0f0f0f0fu) : (v & 0x0f0f0f0fu)) | qh;
        v = u32_at(qb + 16u); qh = five ? ((u32_at(hb + 16u) >> lc) & 0x01010101u) << 4u : 0u;
        ch.c4 = (high ? ((v >> 4u) & 0x0f0f0f0fu) : (v & 0x0f0f0f0fu)) | qh;
        v = u32_at(qb + 20u); qh = five ? ((u32_at(hb + 20u) >> lc) & 0x01010101u) << 4u : 0u;
        ch.c5 = (high ? ((v >> 4u) & 0x0f0f0f0fu) : (v & 0x0f0f0f0fu)) | qh;
        v = u32_at(qb + 24u); qh = five ? ((u32_at(hb + 24u) >> lc) & 0x01010101u) << 4u : 0u;
        ch.c6 = (high ? ((v >> 4u) & 0x0f0f0f0fu) : (v & 0x0f0f0f0fu)) | qh;
        v = u32_at(qb + 28u); qh = five ? ((u32_at(hb + 28u) >> lc) & 0x01010101u) << 4u : 0u;
        ch.c7 = (high ? ((v >> 4u) & 0x0f0f0f0fu) : (v & 0x0f0f0f0fu)) | qh;
    } else if (qtype == 14u) {
        // Q6_K: 6-bit codes centered by -32 (two's complement lane flip).
        uint n = lc >> 2u, q = lc & 3u;
        float d = half_at(blk + 208u);
        ch.f = vec2(d * float(s8_at(blk + 192u + 2u * lc)), d * float(s8_at(blk + 193u + 2u * lc)));
        uint qlb = blk + n * 64u + (q & 1u) * 32u;
        uint qhb = blk + 128u + n * 32u;
        [[unroll]] for (uint j = 0u; j < 8u; ++j) {
            uint v = u32_at(qlb + 4u * j);
            uint code = (q & 2u) == 0u ? (v & 0x0f0f0f0fu) : ((v >> 4u) & 0x0f0f0f0fu);
            code |= ((u32_at(qhb + 4u * j) >> (2u * q)) & 0x03030303u) << 4u;
            code = ((code | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
            if (j == 0u) ch.c0 = code; else if (j == 1u) ch.c1 = code;
            else if (j == 2u) ch.c2 = code; else if (j == 3u) ch.c3 = code;
            else if (j == 4u) ch.c4 = code; else if (j == 5u) ch.c5 = code;
            else if (j == 6u) ch.c6 = code; else ch.c7 = code;
        }
    } else if (qtype == 23u) {
        float d = half_at(blk);
        uint sh = u16_at(blk + 2u) >> (4u * (lc >> 1u));
        uint sl = byte_at(blk + 4u + (lc >> 1u));
        uint ls = (lc & 1u) == 0u ? ((sl & 15u) | ((sh << 4u) & 0x30u)) : ((sl >> 4u) | ((sh << 2u) & 0x30u));
        ch.f = vec2(d * (float(ls) - 32.0));
        uint qb = blk + 8u + 16u * lc;
        iq4_pair(u32_at(qb + 0u), ch.c0, ch.c4);
        iq4_pair(u32_at(qb + 4u), ch.c1, ch.c5);
        iq4_pair(u32_at(qb + 8u), ch.c2, ch.c6);
        iq4_pair(u32_at(qb + 12u), ch.c3, ch.c7);
    } else if (qtype == 16u) {
        float d = half_at(blk);
        uint qb = blk + 2u + 8u * lc;
        uint aux = u32_at(qb + 4u);
        ch.f = vec2(d * 0.125 * float(2u * (aux >> 28u) + 1u));
        uint g0 = T_IQ2XXS + byte_at(qb) * 8u, g1 = T_IQ2XXS + byte_at(qb + 1u) * 8u;
        uint g2 = T_IQ2XXS + byte_at(qb + 2u) * 8u, g3 = T_IQ2XXS + byte_at(qb + 3u) * 8u;
        uint s0 = ksigns(aux & 127u), s1 = ksigns((aux >> 7u) & 127u);
        uint s2 = ksigns((aux >> 14u) & 127u), s3 = ksigns((aux >> 21u) & 127u);
        ch.c0 = grid_pair_lo(g0, s0); ch.c1 = grid_pair_hi(g0, s0);
        ch.c2 = grid_pair_lo(g1, s1); ch.c3 = grid_pair_hi(g1, s1);
        ch.c4 = grid_pair_lo(g2, s2); ch.c5 = grid_pair_hi(g2, s2);
        ch.c6 = grid_pair_lo(g3, s3); ch.c7 = grid_pair_hi(g3, s3);
    } else if (qtype == 17u) {
        float d = half_at(blk);
        uint qb = blk + 2u + 8u * lc;
        uint sc = byte_at(blk + 66u + lc);
        ch.f = vec2(d * 0.125 * float(2u * (sc & 15u) + 1u), d * 0.125 * float(2u * (sc >> 4u) + 1u));
        uint q0 = u16_at(qb), q1 = u16_at(qb + 2u), q2 = u16_at(qb + 4u), q3 = u16_at(qb + 6u);
        uint g0 = T_IQ2XS + (q0 & 511u) * 8u, g1 = T_IQ2XS + (q1 & 511u) * 8u;
        uint g2 = T_IQ2XS + (q2 & 511u) * 8u, g3 = T_IQ2XS + (q3 & 511u) * 8u;
        uint s0 = ksigns(q0 >> 9u), s1 = ksigns(q1 >> 9u);
        uint s2 = ksigns(q2 >> 9u), s3 = ksigns(q3 >> 9u);
        ch.c0 = grid_pair_lo(g0, s0); ch.c1 = grid_pair_hi(g0, s0);
        ch.c2 = grid_pair_lo(g1, s1); ch.c3 = grid_pair_hi(g1, s1);
        ch.c4 = grid_pair_lo(g2, s2); ch.c5 = grid_pair_hi(g2, s2);
        ch.c6 = grid_pair_lo(g3, s3); ch.c7 = grid_pair_hi(g3, s3);
    } else if (qtype == 22u) {
        float d = half_at(blk);
        uint qb = blk + 2u + 4u * lc, sb = blk + 34u + 4u * lc;
        uint qh = byte_at(blk + 66u + lc), sc = byte_at(blk + 74u + lc);
        ch.f = vec2(d * 0.125 * float(1u + 2u * (sc & 15u)), d * 0.125 * float(1u + 2u * (sc >> 4u)));
        [[unroll]] for (uint l = 0u; l < 4u; ++l) {
            uint idx = byte_at(qb + l) | ((qh << (8u - 2u * l)) & 0x300u);
            uint signs = byte_at(sb + l);
            uint gb = T_IQ2S + idx * 8u;
            uint lo = grid_pair_lo(gb, signs), hi = grid_pair_hi(gb, signs);
            if (l == 0u) { ch.c0 = lo; ch.c1 = hi; }
            else if (l == 1u) { ch.c2 = lo; ch.c3 = hi; }
            else if (l == 2u) { ch.c4 = lo; ch.c5 = hi; }
            else { ch.c6 = lo; ch.c7 = hi; }
        }
    } else if (qtype == 18u) {
        float d = half_at(blk);
        uint qb = blk + 2u + 8u * lc;
        uint aux = u32_at(blk + 66u + 4u * lc);
        ch.f = vec2(d * 0.25 * float(2u * (aux >> 28u) + 1u));
        [[unroll]] for (uint l = 0u; l < 4u; ++l) {
            uint signs = ksigns((aux >> (7u * l)) & 127u);
            uint lo = negate_bytes(table_word(T_IQ3XXS + byte_at(qb + 2u * l) * 4u), signs);
            uint hi = negate_bytes(table_word(T_IQ3XXS + byte_at(qb + 2u * l + 1u) * 4u), signs >> 4u);
            if (l == 0u) { ch.c0 = lo; ch.c1 = hi; }
            else if (l == 1u) { ch.c2 = lo; ch.c3 = hi; }
            else if (l == 2u) { ch.c4 = lo; ch.c5 = hi; }
            else { ch.c6 = lo; ch.c7 = hi; }
        }
    } else if (qtype == 21u) {
        float d = half_at(blk);
        uint qb = blk + 2u + 8u * lc, sb = blk + 74u + 4u * lc;
        uint qh = byte_at(blk + 66u + lc), sc = byte_at(blk + 106u + (lc >> 1u));
        ch.f = vec2(d * float(2u * ((lc & 1u) == 0u ? (sc & 15u) : (sc >> 4u)) + 1u));
        [[unroll]] for (uint l = 0u; l < 4u; ++l) {
            uint signs = byte_at(sb + l);
            uint i1 = byte_at(qb + 2u * l) | ((qh << (8u - 2u * l)) & 256u);
            uint i2 = byte_at(qb + 2u * l + 1u) | ((qh << (7u - 2u * l)) & 256u);
            uint lo = negate_bytes(table_word(T_IQ3S + i1 * 4u), signs);
            uint hi = negate_bytes(table_word(T_IQ3S + i2 * 4u), signs >> 4u);
            if (l == 0u) { ch.c0 = lo; ch.c1 = hi; }
            else if (l == 1u) { ch.c2 = lo; ch.c3 = hi; }
            else if (l == 2u) { ch.c4 = lo; ch.c5 = hi; }
            else { ch.c6 = lo; ch.c7 = hi; }
        }
    } else if (qtype == 19u) {
        float d = half_at(blk);
        uint qh = u16_at(blk + 34u + 2u * lc);
        uint qb = blk + 2u + 4u * lc;
        uint ls = 2u * ((qh >> 12u) & 7u) + 1u;
        ch.f = vec2(d * float(ls));
        ch.m = -d * float(ls) * ((qh & 0x8000u) != 0u ? -0.125 : 0.125);
        [[unroll]] for (uint l = 0u; l < 4u; ++l) {
            uint gb = T_IQ1S + (byte_at(qb + l) | (((qh >> (3u * l)) & 7u) << 8u)) * 8u;
            uint lo = table_word(gb), hi = table_word(gb + 4u);
            if (l == 0u) { ch.c0 = lo; ch.c1 = hi; }
            else if (l == 1u) { ch.c2 = lo; ch.c3 = hi; }
            else if (l == 2u) { ch.c4 = lo; ch.c5 = hi; }
            else { ch.c6 = lo; ch.c7 = hi; }
        }
    }
}

// The activation Q8_0 record of one chunk (the 10 words quantize_x writes):
// loaded once and dotted against several weight chunks, so row-blocked kernels
// read it once per tile instead of once per output row. All fields are named
// scalars (INKLING2.md lesson 17/18).
struct Qx {
    uint w0, w1, w2, w3, w4, w5, w6, w7;
    float dx;
    int bsum;
};

void load_qx(uint qxbase, out Qx q) {
    q.dx = f32_at(qxbase);
    q.w0 = w[qxbase + 1u]; q.w1 = w[qxbase + 2u]; q.w2 = w[qxbase + 3u]; q.w3 = w[qxbase + 4u];
    q.w4 = w[qxbase + 5u]; q.w5 = w[qxbase + 6u]; q.w6 = w[qxbase + 7u]; q.w7 = w[qxbase + 8u];
    q.bsum = int(w[qxbase + 9u]);
}

// The chunk dot against a loaded activation record (includes the weight scales
// in ch.f/ch.m and the activation scale in q.dx).
float chunk_dot_q(in Chunk ch, in Qx q) {
    int lo = dotPacked4x8EXT(int(ch.c0), int(q.w0)) + dotPacked4x8EXT(int(ch.c1), int(q.w1)) +
             dotPacked4x8EXT(int(ch.c2), int(q.w2)) + dotPacked4x8EXT(int(ch.c3), int(q.w3));
    int hi = dotPacked4x8EXT(int(ch.c4), int(q.w4)) + dotPacked4x8EXT(int(ch.c5), int(q.w5)) +
             dotPacked4x8EXT(int(ch.c6), int(q.w6)) + dotPacked4x8EXT(int(ch.c7), int(q.w7));
    return q.dx * (dot(ch.f, vec2(float(lo), float(hi))) - ch.m * float(q.bsum));
}

// The chunk dot against the activation chunk at qxbase.
float chunk_dot(in Chunk ch, uint qxbase) {
    Qx q;
    load_qx(qxbase, q);
    return chunk_dot_q(ch, q);
}
