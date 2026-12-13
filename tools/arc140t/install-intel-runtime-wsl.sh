#!/bin/bash
set -e
mkdir -p /opt/intel-debs && cd /opt/intel-debs
CR=https://github.com/intel/compute-runtime/releases/download/26.44.40734.8
IGC=https://github.com/intel/intel-graphics-compiler/releases/download/v2.43.9
for f in intel-ocloc_26.44.40734.8-0_amd64.deb intel-opencl-icd_26.44.40734.8-0_amd64.deb libigdgmm12_22.10.2_amd64.deb libze-intel-gpu1_26.44.40734.8-0_amd64.deb ww44.sum; do curl -fsSLO "$CR/$f"; done
curl -fsSL -o intel-igc-core-2_2.43.9+23453_amd64.deb "$IGC/intel-igc-core-2_2.43.9%2B23453_amd64.deb"
curl -fsSL -o intel-igc-opencl-2_2.43.9+23453_amd64.deb "$IGC/intel-igc-opencl-2_2.43.9%2B23453_amd64.deb"
echo "--- sha256 check against ww44.sum"; sha256sum -c ww44.sum 2>&1 | grep -v "No such file" | head
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ./libigdgmm12_22.10.2_amd64.deb ./intel-igc-core-2_2.43.9+23453_amd64.deb ./intel-igc-opencl-2_2.43.9+23453_amd64.deb ./intel-ocloc_26.44.40734.8-0_amd64.deb ./intel-opencl-icd_26.44.40734.8-0_amd64.deb ./libze-intel-gpu1_26.44.40734.8-0_amd64.deb 2>&1 | tail -4
echo "--- versions"; ocloc query OCL_DRIVER_VERSION 2>&1 | head -2; clinfo -l
ocloc compile --help | grep -o "arl[a-z-]*\|ptl[a-z-]*\|lnl[a-z-]*\|bmg[a-z0-9-]*" | sort -u | tr '\n' ' '
