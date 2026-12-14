/* Probe of intel_sub_group_bf16_bf16_matrix_mad_k16 at sub-group size 16: one work-group of 16 lanes. */
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
__attribute__((intel_reqd_sub_group_size(16))) kernel void dp(global const ushort* A, global const uint* B, global float* C) {
    const int l = get_sub_group_local_id();
    short8 a; int8 b; float8 c = (float8)0.f;
    for (int m = 0; m < 8; m++) a[m] = as_short(A[l * 8 + m]);
    for (int v = 0; v < 8; v++) b[v] = (int)B[l * 8 + v];
    c = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, c);
    for (int m = 0; m < 8; m++) C[l * 8 + m] = c[m];
}
