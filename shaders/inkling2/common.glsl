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
