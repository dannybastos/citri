// Cooperative-matrix fragment indexing for the 16x16 wave32 tiles.
//
// Both generations map lane n to column n%16; the row rule differs. gfx11
// (RDNA3) reads accumulator elements as strided pairs, rows 2*e+n/16, while
// gfx12 (RDNA4) fills eight consecutive rows per lane, e+8*(n/16) with the
// upper half-wave owning rows 8..15. Measured lane-by-lane with
// diagnostics/wmma-layout-probe (256/256 bijections for f16->f32 and
// s8->s32; see rdna4-port-analysis.md section 2b).
//
// Kernels keep their original gfx11 expressions verbatim in #else branches,
// so RDNA3 builds stay byte-identical; only -DRDNA4_ACC builds use this macro.
#ifndef WMMA_LAYOUT_GLSL
#define WMMA_LAYOUT_GLSL
#define ACC_ROW_RDNA4(e,lane) ((e) + 8*((lane)/16))
#endif
