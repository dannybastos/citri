// Raw GGUF block decoders for Inkling2 quantized matvecs. Both the full-row
// kernel (many rows, one thread per row) and the tiled kernel (one workgroup
// per row for few rows) share these block functions.
uint u32_at(uint off) {
    uint shift = (off & 3u) * 8u;
    uint w0 = w[off >> 2];
    if (shift == 0u) return w0;
    return (w0 >> shift) | (w[(off >> 2) + 1u] << (32u - shift));
}

int s8_at(uint off) {
    uint b = byte_at(off);
    return b > 127u ? int(b) - 256 : int(b);
}

int iq4_value(uint nibble) {
    const uvec4 lut = uvec4(0xbfad9881u, 0xf6eaddcfu, 0x26190d01u, 0x71594535u);
    uint b = (lut[nibble >> 2] >> (8u * (nibble & 3u))) & 0xffu;
    return int(b) > 127 ? int(b) - 256 : int(b);
}

uint iq4_levels(uint nibbles) {
    const uvec4 lut = uvec4(0xbfad9881u, 0xf6eaddcfu, 0x26190d01u, 0x71594535u);
    uint levels = 0u;
    for (uint i = 0u; i < 4u; ++i) {
        uint k = (nibbles >> (8u * i)) & 15u;
        levels |= ((lut[k >> 2] >> (8u * (k & 3u))) & 255u) << (8u * i);
    }
    return levels;
}

float grid_u64(uint table, uint idx, uint j) {
    uint wd = w[table + idx * 2u + (j >> 2)];
    return float((wd >> (8u * (j & 3u))) & 255u);
}

float grid_i8(uint table, uint idx, uint j) {
    uint wd = w[table + idx * 2u + (j >> 2)];
    uint b = (wd >> (8u * (j & 3u))) & 255u;
    return b > 127u ? float(int(b) - 256) : float(b);
}

float grid_u32(uint table, uint idx, uint j) {
    uint wd = w[table + idx];
    return float((wd >> (8u * j)) & 255u);
}

float sign_bit(uint mask, uint bit) {
    return ((mask >> bit) & 1u) != 0u ? -1.0 : 1.0;
}

uint ksigns(uint m) {
    return m | ((uint(bitCount(m)) & 1u) << 7u);
}

uint k4_scale(uint base, uint j) {
    if (j < 4u) return byte_at(base + j) & 63u;
    return (byte_at(base + j + 4u) & 15u) | ((byte_at(base + j - 4u) >> 6u) << 4u);
}

uint k4_min(uint base, uint j) {
    if (j < 4u) return byte_at(base + j + 4u) & 63u;
    return (byte_at(base + j + 4u) >> 4u) | ((byte_at(base + j) >> 6u) << 4u);
}

uint quant_block_elems(uint qtype) {
    if (qtype == 42u) return 64u;
    if (qtype == 8u || qtype == 20u || qtype == 1u || qtype == 30u) return 32u;
    return 256u;
}

uint quant_block_bytes(uint qtype) {
    switch (qtype) {
        case 8u: return 34u;
        case 20u: return 18u;
        case 42u: return 18u;
        case 12u: return 144u;
        case 13u: return 176u;
        case 14u: return 210u;
        case 23u: return 136u;
        case 16u: return 66u;
        case 17u: return 74u;
        case 22u: return 82u;
        case 18u: return 98u;
        case 21u: return 110u;
        case 19u: return 50u;
        case 29u: return 56u;
        case 1u: return 64u;
        case 30u: return 64u;
        default: return 0u;
    }
}

// F16/BF16 blocks read two elements per 32-bit weight word (the old per-element
// u16_at cost two byte loads each; the blocks are 64 bytes and word aligned):
// same accumulation order, ~3x fewer loads.
float f16_block(uint base, uint xbase) {
    float sum = 0.0;
    for (uint k = 0u; k < 16u; ++k) {
        vec2 hv = unpackHalf2x16(u32_at(base + 4u * k));
        sum += hv.x * f32_at(xbase + 2u * k);
        sum += hv.y * f32_at(xbase + 2u * k + 1u);
    }
    return sum;
}

float bf16_block(uint base, uint xbase) {
    float sum = 0.0;
    for (uint k = 0u; k < 16u; ++k) {
        uint v = u32_at(base + 4u * k);
        sum += uintBitsToFloat(v << 16u) * f32_at(xbase + 2u * k);
        sum += uintBitsToFloat(v & 0xffff0000u) * f32_at(xbase + 2u * k + 1u);
    }
    return sum;
}

float q8_0_block(uint base, uint xbase) {
    float d = half_at(base);
    float sum = 0.0;
    for (uint i = 0u; i < 32u; ++i) sum += d * float(s8_at(base + 2u + i)) * f32_at(xbase + i);
    return sum;
}

float q8_0_block_qx_at(uint base, uint qbase) {
    float dw = half_at(base);
    float dx = f32_at(qbase);
    int acc = 0;
    for (uint k = 0u; k < 8u; ++k)
        acc += dotPacked4x8EXT(int(u32_at(base + 2u + 4u * k)), int(w[qbase + 1u + k]));
    return dw * dx * float(acc);
}

float iq4_nl_block(uint base, uint xbase) {
    float d = half_at(base);
    float sum = 0.0;
    for (uint i = 0u; i < 16u; ++i) {
        uint qs = byte_at(base + 2u + i);
        sum += d * float(iq4_value(qs & 15u)) * f32_at(xbase + i);
        sum += d * float(iq4_value(qs >> 4)) * f32_at(xbase + 16u + i);
    }
    return sum;
}

float iq4_nl_block_qx_at(uint base, uint qbase) {
    float dw = half_at(base);
    float dx = f32_at(qbase);
    int acc = 0;
    for (uint j = 0u; j < 4u; ++j) {
        uint qs = u32_at(base + 2u + 4u * j);
        uint lo = iq4_levels(qs & 0x0f0f0f0fu);
        uint hi = iq4_levels((qs >> 4u) & 0x0f0f0f0fu);
        acc += dotPacked4x8EXT(int(lo), int(w[qbase + 1u + j]));
        acc += dotPacked4x8EXT(int(hi), int(w[qbase + 5u + j]));
    }
    return dw * dx * float(acc);
}

float q2_0_block(uint base, uint xbase) {
    float d = half_at(base);
    float sum = 0.0;
    for (uint j = 0u; j < 64u; ++j) {
        uint q = (byte_at(base + 2u + (j >> 2)) >> (2u * (j & 3u))) & 3u;
        sum += (float(q) - 1.0) * d * f32_at(xbase + j);
    }
    return sum;
}

float q4_k_block(uint base, uint xbase) {
    float d = half_at(base);
    float dmin = half_at(base + 2u);
    uint scbase = base + 4u;
    float sum = 0.0;
    for (uint g = 0u; g < 4u; ++g) {
        uint is = g * 2u;
        float d1 = d * float(k4_scale(scbase, is));
        float m1 = dmin * float(k4_min(scbase, is));
        float d2 = d * float(k4_scale(scbase, is + 1u));
        float m2 = dmin * float(k4_min(scbase, is + 1u));
        uint qbase = base + 16u + g * 32u;
        uint xb = xbase + g * 64u;
        for (uint l = 0u; l < 32u; ++l) {
            uint qv = byte_at(qbase + l);
            sum += (d1 * float(qv & 15u) - m1) * f32_at(xb + l);
            sum += (d2 * float(qv >> 4) - m2) * f32_at(xb + 32u + l);
        }
    }
    return sum;
}

float q5_k_block(uint base, uint xbase) {
    float d = half_at(base);
    float dmin = half_at(base + 2u);
    uint scbase = base + 4u;
    uint qhbase = base + 16u;
    float sum = 0.0;
    for (uint g = 0u; g < 4u; ++g) {
        uint is = g * 2u;
        float d1 = d * float(k4_scale(scbase, is));
        float m1 = dmin * float(k4_min(scbase, is));
        float d2 = d * float(k4_scale(scbase, is + 1u));
        float m2 = dmin * float(k4_min(scbase, is + 1u));
        uint u1 = 1u << (2u * g);
        uint u2 = 2u << (2u * g);
        uint qbase = base + 48u + g * 32u;
        uint xb = xbase + g * 64u;
        for (uint l = 0u; l < 32u; ++l) {
            uint ql = byte_at(qbase + l);
            uint qh = byte_at(qhbase + l);
            uint lo = (ql & 15u) + ((qh & u1) != 0u ? 16u : 0u);
            uint hi = (ql >> 4) + ((qh & u2) != 0u ? 16u : 0u);
            sum += (d1 * float(lo) - m1) * f32_at(xb + l);
            sum += (d2 * float(hi) - m2) * f32_at(xb + 32u + l);
        }
    }
    return sum;
}

float q6_k_block(uint base, uint xbase) {
    float d = half_at(base + 208u);
    float sum = 0.0;
    for (uint n = 0u; n < 2u; ++n) {
        uint ql = base + n * 64u;
        uint qh = base + 128u + n * 32u;
        uint sc = base + 192u + n * 8u;
        uint xb = xbase + n * 128u;
        for (uint l = 0u; l < 32u; ++l) {
            uint is = l / 16u;
            uint qlb0 = byte_at(ql + l);
            uint qlb1 = byte_at(ql + 32u + l);
            uint qhb = byte_at(qh + l);
            float q1 = float((qlb0 & 15u) | (((qhb >> 0u) & 3u) << 4u)) - 32.0;
            float q2 = float((qlb1 & 15u) | (((qhb >> 2u) & 3u) << 4u)) - 32.0;
            float q3 = float((qlb0 >> 4u) | (((qhb >> 4u) & 3u) << 4u)) - 32.0;
            float q4 = float((qlb1 >> 4u) | (((qhb >> 6u) & 3u) << 4u)) - 32.0;
            sum += d * float(s8_at(sc + is + 0u)) * q1 * f32_at(xb + l);
            sum += d * float(s8_at(sc + is + 2u)) * q2 * f32_at(xb + 32u + l);
            sum += d * float(s8_at(sc + is + 4u)) * q3 * f32_at(xb + 64u + l);
            sum += d * float(s8_at(sc + is + 6u)) * q4 * f32_at(xb + 96u + l);
        }
    }
    return sum;
}

float iq4_xs_block(uint base, uint xbase) {
    float d = half_at(base);
    uint sh = u16_at(base + 2u);
    float sum = 0.0;
    for (uint ib = 0u; ib < 8u; ++ib) {
        uint sl = byte_at(base + 4u + ib / 2u);
        uint ls = ((sl >> (4u * (ib & 1u))) & 15u) | (((sh >> (2u * ib)) & 3u) << 4u);
        float dl = d * (float(ls) - 32.0);
        uint qbase = base + 8u + ib * 16u;
        uint xb = xbase + ib * 32u;
        for (uint j = 0u; j < 16u; ++j) {
            uint qs = byte_at(qbase + j);
            sum += dl * float(iq4_value(qs & 15u)) * f32_at(xb + j);
            sum += dl * float(iq4_value(qs >> 4)) * f32_at(xb + 16u + j);
        }
    }
    return sum;
}

float iq2_xxs_block(uint base, uint xbase) {
    float d = half_at(base);
    uint table = p.tables + 0u;
    float sum = 0.0;
    for (uint ib = 0u; ib < 8u; ++ib) {
        uint qbase = base + 2u + ib * 8u;
        uint aux1 = u32_at(qbase + 4u);
        float db = d * (0.5 + float(aux1 >> 28u)) * 0.25;
        for (uint l = 0u; l < 4u; ++l) {
            uint idx = byte_at(qbase + l);
            uint signs = ksigns((aux1 >> (7u * l)) & 127u);
            uint xb = xbase + ib * 32u + l * 8u;
            for (uint j = 0u; j < 8u; ++j)
                sum += db * grid_u64(table, idx, j) * sign_bit(signs, j) * f32_at(xb + j);
        }
    }
    return sum;
}

float iq2_xs_block(uint base, uint xbase) {
    float d = half_at(base);
    uint table = p.tables + 3328u;
    float sum = 0.0;
    for (uint ib = 0u; ib < 8u; ++ib) {
        uint sc = byte_at(base + 66u + ib);
        float db0 = d * (0.5 + float(sc & 15u)) * 0.25;
        float db1 = d * (0.5 + float(sc >> 4u)) * 0.25;
        for (uint l = 0u; l < 4u; ++l) {
            uint qv = u16_at(base + 2u + ib * 8u + 2u * l);
            uint idx = qv & 511u;
            uint signs = ksigns((qv >> 9u) & 127u);
            float db = l < 2u ? db0 : db1;
            uint xb = xbase + ib * 32u + l * 8u;
            for (uint j = 0u; j < 8u; ++j)
                sum += db * grid_u64(table, idx, j) * sign_bit(signs, j) * f32_at(xb + j);
        }
    }
    return sum;
}

float iq2_s_block(uint base, uint xbase) {
    float d = half_at(base);
    uint table = p.tables + 1280u;
    float sum = 0.0;
    for (uint ib = 0u; ib < 8u; ++ib) {
        uint sc = byte_at(base + 74u + ib);
        float db0 = d * (0.5 + float(sc & 15u)) * 0.25;
        float db1 = d * (0.5 + float(sc >> 4u)) * 0.25;
        uint qh = byte_at(base + 66u + ib);
        for (uint l = 0u; l < 4u; ++l) {
            uint qs = byte_at(base + 2u + ib * 4u + l);
            uint idx = qs | ((qh << (8u - 2u * l)) & 0x300u);
            uint signs = byte_at(base + 2u + 32u + ib * 4u + l);
            float db = l < 2u ? db0 : db1;
            uint xb = xbase + ib * 32u + l * 8u;
            for (uint j = 0u; j < 8u; ++j)
                sum += db * grid_u64(table, idx, j) * sign_bit(signs, j) * f32_at(xb + j);
        }
    }
    return sum;
}

float iq3_xxs_block(uint base, uint xbase) {
    float d = half_at(base);
    uint table = p.tables + 1024u;
    float sum = 0.0;
    for (uint ib = 0u; ib < 8u; ++ib) {
        uint aux = u32_at(base + 66u + ib * 4u);
        float db = d * (0.5 + float(aux >> 28u)) * 0.5;
        for (uint l = 0u; l < 4u; ++l) {
            uint signs = ksigns((aux >> (7u * l)) & 127u);
            uint idx1 = byte_at(base + 2u + ib * 8u + 2u * l);
            uint idx2 = byte_at(base + 2u + ib * 8u + 2u * l + 1u);
            uint xb = xbase + ib * 32u + l * 8u;
            for (uint j = 0u; j < 4u; ++j) {
                sum += db * grid_u32(table, idx1, j) * sign_bit(signs, j) * f32_at(xb + j);
                sum += db * grid_u32(table, idx2, j) * sign_bit(signs, j + 4u) * f32_at(xb + 4u + j);
            }
        }
    }
    return sum;
}

float iq3_s_block(uint base, uint xbase) {
    float d = half_at(base);
    uint table = p.tables + 512u;
    float sum = 0.0;
    for (uint g = 0u; g < 8u; ++g) {
        uint sc = byte_at(base + 106u + g / 2u);
        float db = d * (1.0 + 2.0 * float((g & 1u) == 0u ? (sc & 15u) : (sc >> 4u)));
        uint qh = byte_at(base + 66u + g);
        for (uint l = 0u; l < 4u; ++l) {
            uint qs0 = byte_at(base + 2u + g * 8u + 2u * l);
            uint qs1 = byte_at(base + 2u + g * 8u + 2u * l + 1u);
            uint idx1 = qs0 | ((qh << (8u - 2u * l)) & 256u);
            uint idx2 = qs1 | ((qh << (7u - 2u * l)) & 256u);
            uint signs = byte_at(base + 74u + g * 4u + l);
            uint xb = xbase + g * 32u + l * 8u;
            for (uint j = 0u; j < 4u; ++j) {
                sum += db * grid_u32(table, idx1, j) * sign_bit(signs, j) * f32_at(xb + j);
                sum += db * grid_u32(table, idx2, j) * sign_bit(signs, j + 4u) * f32_at(xb + 4u + j);
            }
        }
    }
    return sum;
}

float iq1_s_block(uint base, uint xbase) {
    float d = half_at(base);
    uint table = p.tables + 4352u;
    float sum = 0.0;
    for (uint ib = 0u; ib < 8u; ++ib) {
        uint qh = u16_at(base + 34u + 2u * ib);
        float dl = d * float(2u * ((qh >> 12u) & 7u) + 1u);
        float delta = (qh & 0x8000u) != 0u ? -0.125 : 0.125;
        for (uint l = 0u; l < 4u; ++l) {
            uint idx = byte_at(base + 2u + 4u * ib + l) | (((qh >> (3u * l)) & 7u) << 8u);
            uint xb = xbase + ib * 32u + l * 8u;
            for (uint j = 0u; j < 8u; ++j)
                sum += dl * (grid_i8(table, idx, j) + delta) * f32_at(xb + j);
        }
    }
    return sum;
}

float iq1_m_block(uint base, uint xbase) {
    uint table = p.tables + 4352u;
    uint sc0 = u16_at(base + 48u);
    uint sc1 = u16_at(base + 50u);
    uint sc2 = u16_at(base + 52u);
    uint sc3 = u16_at(base + 54u);
    uint dbits = (sc0 >> 12u) | ((sc1 >> 8u) & 0xf0u) | ((sc2 >> 4u) & 0xf00u) | (sc3 & 0xf000u);
    float d = unpackHalf2x16(dbits).x;
    float sum = 0.0;
    for (uint ib = 0u; ib < 8u; ++ib) {
        uint sc = ib < 2u ? sc0 : ib < 4u ? sc1 : ib < 6u ? sc2 : sc3;
        uint shift = 6u * (ib & 1u);
        float dl1 = d * float(2u * ((sc >> shift) & 7u) + 1u);
        float dl2 = d * float(2u * ((sc >> (shift + 3u)) & 7u) + 1u);
        uint qh0 = byte_at(base + 32u + 2u * ib);
        uint qh1 = byte_at(base + 32u + 2u * ib + 1u);
        uint qbase = base + 4u * ib;
        uint idx0 = byte_at(qbase + 0u) | ((qh0 << 8u) & 0x700u);
        uint idx1 = byte_at(qbase + 1u) | ((qh0 << 4u) & 0x700u);
        uint idx2 = byte_at(qbase + 2u) | ((qh1 << 8u) & 0x700u);
        uint idx3 = byte_at(qbase + 3u) | ((qh1 << 4u) & 0x700u);
        float d0 = (qh0 & 0x08u) != 0u ? -0.125 : 0.125;
        float d1 = (qh0 & 0x80u) != 0u ? -0.125 : 0.125;
        float d2 = (qh1 & 0x08u) != 0u ? -0.125 : 0.125;
        float d3 = (qh1 & 0x80u) != 0u ? -0.125 : 0.125;
        uint xb = xbase + ib * 32u;
        for (uint j = 0u; j < 8u; ++j) {
            sum += dl1 * (grid_i8(table, idx0, j) + d0) * f32_at(xb + j);
            sum += dl1 * (grid_i8(table, idx1, j) + d1) * f32_at(xb + 8u + j);
            sum += dl2 * (grid_i8(table, idx2, j) + d2) * f32_at(xb + 16u + j);
            sum += dl2 * (grid_i8(table, idx3, j) + d3) * f32_at(xb + 24u + j);
        }
    }
    return sum;
}

// One block's dot product (p.qx != 0 selects the integer-dot activation path
// for Q8_0 and IQ4_NL, at qx + block * 9).
float scalar_block_dot(uint qtype, uint base, uint block, uint xbase) {
    switch (qtype) {
        case 8u: return p.qx != 0u ? q8_0_block_qx_at(base, p.qx + block * 9u) : q8_0_block(base, xbase);
        case 20u: return p.qx != 0u ? iq4_nl_block_qx_at(base, p.qx + block * 9u) : iq4_nl_block(base, xbase);
        case 42u: return q2_0_block(base, xbase);
        case 12u: return q4_k_block(base, xbase);
        case 13u: return q5_k_block(base, xbase);
        case 14u: return q6_k_block(base, xbase);
        case 23u: return iq4_xs_block(base, xbase);
        case 16u: return iq2_xxs_block(base, xbase);
        case 17u: return iq2_xs_block(base, xbase);
        case 22u: return iq2_s_block(base, xbase);
        case 18u: return iq3_xxs_block(base, xbase);
        case 21u: return iq3_s_block(base, xbase);
        case 19u: return iq1_s_block(base, xbase);
        case 29u: return iq1_m_block(base, xbase);
        case 1u: return f16_block(base, xbase);
        case 30u: return bf16_block(base, xbase);
        default: return 0.0;
    }
}

// The Q8_0-quantized activation of a particular block at qbase (0: F32 path).
float block_dot_at(uint qtype, uint base, uint block, uint xbase, uint qbase) {
    if (qbase != 0u) {
        if (qtype == 8u) return q8_0_block_qx_at(base, qbase);
        if (qtype == 20u) return iq4_nl_block_qx_at(base, qbase);
    }
    return scalar_block_dot(qtype, base, block, xbase);
}
