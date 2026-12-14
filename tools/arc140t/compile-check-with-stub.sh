#!/bin/bash
cd /opt/cl
for f in ternary attn kq moe qwen4 qwen4p; do
  cat stub2d.h $f.cl > s_$f.cl
  rm -rf o7; mkdir o7
  ocloc compile -file s_$f.cl -device 0x7d51 -options "-cl-std=CL3.0 -I /opt/cl -DMAXQ=8 -DKT -DBT=96 -DGI=32" -out_dir o7 > s_$f.log 2>&1; rc=$?
  echo "== $f: exit $rc  $(ls o7 | grep -c '\.bin') bin"
  grep -iE "error|fail|sub.?group|not support|unsupported" s_$f.log | sed -E 's/^[^ ]*:[0-9]+:[0-9]+: //;s/^[0-9]+:[0-9]+: //' | sort | uniq -c | sort -rn | head -5 | cut -c1-250
done
