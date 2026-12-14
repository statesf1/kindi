/* FEASIBILITY STUB ONLY: no-op 2-D block reads so the backend (ocloc) can be tested on the remaining instructions. */
#define STUB2D(name) static inline void name(global void *p, int w, int h, int pitch, int2 c, private void *dst) {}
STUB2D(intel_sub_group_2d_block_read_16b_32r16x1c)
STUB2D(intel_sub_group_2d_block_read_8b_32r32x1c)
STUB2D(intel_sub_group_2d_block_read_32b_8r16x1c)
STUB2D(intel_sub_group_2d_block_read_16b_8r16x1c)
STUB2D(intel_sub_group_2d_block_read_transform_16b_16r16x1c)
STUB2D(intel_sub_group_2d_block_read_transpose_32b_16r8x1c)
