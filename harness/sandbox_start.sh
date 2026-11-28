#!/bin/bash
# Start (or restart) the processes of one WSP run inside its Modal Sandbox. Run as root by the driver.
#   bash /harness/sandbox_start.sh all | kernel | gpu
# Layout: /model (read-only, in the image), /practice and /start (root, read-only to the editor's user `agent`),
# /work (the editor's folder), /requests (root only: the GPU server's queue), /ctl (kernel socket).
set -e
what=${1:-all}
mkdir -p /work/edited /start /practice /requests /ctl /logs
chown -R agent:agent /work /ctl
chmod 700 /requests /logs
chmod -R a+rX,go-w /practice /start /model /harness

start_kernel() {
  pkill -f kernel_server.py || true
  rm -f /ctl/kernel.sock
  # CUDA hidden; address space capped at ${WSP_KERNEL_GB:-24} GB, so running out raises MemoryError.
  setsid runuser -u agent -- env -i HOME=/home/agent PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 \
    CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 OMP_NUM_THREADS=12 PYTHONPATH=/harness \
    prlimit --as=$(( ${WSP_KERNEL_GB:-24} * 1024 * 1024 * 1024 )) \
    python3 -W ignore /harness/kernel_server.py > /logs/kernel.log 2>&1 < /dev/null &
}

start_gpu() {
  pkill -f gpu_server.py || true
  rm -f /requests/server.ready /requests/server.alive
  setsid env PYTHONPATH=/harness HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 \
    WSP_TEMPERATURE=${WSP_TEMPERATURE:-0.2} WSP_MAX_NEW=${WSP_MAX_NEW:-1024} WSP_GPU_MEMORY=${WSP_GPU_MEMORY:-0.45} \
    python3 -W ignore /harness/gpu_server.py > /logs/gpu_server.log 2>&1 < /dev/null &
}

case "$what" in
  all) start_gpu; start_kernel ;;
  kernel) start_kernel ;;
  gpu) start_gpu ;;
esac
echo started "$what"
