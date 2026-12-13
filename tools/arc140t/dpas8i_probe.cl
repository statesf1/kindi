/* int8 matrix_mad_k32 at sub-group size 8: C 8x8 += A 8x32 B 32x8. a[v] of lane l = the 4 K bytes 4l .. 4l + 3 of row v
   (signed); b[v] of lane n = the 4 K bytes 4v .. 4v + 3 of column n (unsigned for i8_u8, signed for i8_i8);
   c[m] of lane n = C[m][n]. */
__attribute__((intel_reqd_sub_group_size(8))) kernel void dp8_us(global const uint* A, global const uint* B, global int* C) {
    const int l = get_sub_group_local_id();
    int8 a; uint8 b;
    for (int v = 0; v < 8; v++) { a[v] = (int)A[l * 8 + v]; b[v] = B[l * 8 + v]; }
    int8 c = intel_sub_group_i8_u8_matrix_mad_k32(a, b, (int8)0);
    for (int m = 0; m < 8; m++) C[l * 8 + m] = c[m];
}
__attribute__((intel_reqd_sub_group_size(8))) kernel void dp8_ss(global const uint* A, global const uint* B, global int* C) {
    const int l = get_sub_group_local_id();
    int8 a, b;
    for (int v = 0; v < 8; v++) { a[v] = (int)A[l * 8 + v]; b[v] = (int)B[l * 8 + v]; }
    int8 c = intel_sub_group_i8_i8_matrix_mad_k32(a, b, (int8)0);
    for (int m = 0; m < 8; m++) C[l * 8 + m] = c[m];
}
