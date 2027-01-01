// Shared helpers for Inkling2 compute shaders: the whole arena is a word
// array; byte-addressed reads reach quantized GGUF rows at any alignment.
uint byte_at(uint byteoff) {
    return (w[byteoff >> 2] >> (8u * (byteoff & 3u))) & 0xffu;
}

uint u16_at(uint byteoff) {
    return byte_at(byteoff) | (byte_at(byteoff + 1u) << 8u);
}

float half_at(uint byteoff) {
    return unpackHalf2x16(u16_at(byteoff)).x;
}

float f32_at(uint wordoff) {
    return uintBitsToFloat(w[wordoff]);
}

// Dequantized element `elem` (0..N-1) of a Q8_0 KV head stored with the
// aligned block layout documented in kv_layout.rb: each 32-element block is
// 9 words (word 0 = half d + q[0..1], words 1..7 = q[2..29], word 8 = q[30..31]).
// The scale d is per 32-element block.
float q8_value(uint base_word, uint elem) {
    uint block = elem >> 5u;
    uint within = elem & 31u;
    uint bw = base_word + block * 9u;
    float d = unpackHalf2x16(w[bw] & 0xffffu).x;
    uint qbyte;
    if (within < 2u) {
        qbyte = (w[bw] >> (16u + 8u * within)) & 0xffu;
    } else {
        uint bpos = 2u + within;
        qbyte = (w[bw + (bpos >> 2u)] >> (8u * (bpos & 3u))) & 0xffu;
    }
    int q = int(qbyte);
    if (q >= 128) q -= 256;
    return d * float(q);
}
