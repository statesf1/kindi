/* bf16 matrix_mad_k16 at sub-group size 8 (the DG2 / Xe-LPG+ shape: A 8x16, B 16x8, C 8x8). Lane m of a holds row m of A
   (16 bf16 as 8 ints, k = 2v, 2v+1); lane n of b holds column n of B likewise; c[m] of lane n = C[m][n]. */
__attribute__((intel_reqd_sub_group_size(8))) kernel void dp8(global const uint* A, global const uint* B, global float* C) {
    const int l = get_sub_group_local_id();
    int8 a, b;
    for (int v = 0; v < 8; v++) { a[v] = (int)A[l * 8 + v]; b[v] = (int)B[l * 8 + v]; }
    float8 c = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, (float8)0.f);
    for (int m = 0; m < 8; m++) C[l * 8 + m] = c[m];
}
/* the same at sub-group size 16 as Xe2 wants it (short8 a: lane = k, m = row), for a random check against numpy */
__attribute__((intel_reqd_sub_group_size(16))) kernel void dp16(global const ushort* A, global const uint* B, global float* C) {
    const int l = get_sub_group_local_id();
    short8 a; int8 b;
    for (int m = 0; m < 8; m++) a[m] = as_short(A[l * 8 + m]);
    for (int v = 0; v < 8; v++) b[v] = (int)B[l * 8 + v];
    float8 c = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, (float8)0.f);
    for (int m = 0; m < 8; m++) C[l * 8 + m] = c[m];
}
