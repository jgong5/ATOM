#!/bin/bash
# In vLLM's image, one MI308X visible: run.sh OUT VLLM_SRC (a checkout of vLLM v0.35.0). Writes bench.txt, bench.json, step_*.txt and counters under OUT.
set -eu
ulimit -c 0
here=$(cd "$(dirname "$0")" && pwd) out=$1 src=$2
mkdir -p "$out"
export HF_HUB_OFFLINE=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_DISABLE_COMPILE_CACHE=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
sed -n '/Used to copy\/convert one element/,/^}$/p' "$src/csrc/cache_kernels.cu" >"$out/source.inc"
sed 's/^  const int h_block_count = .*/  if (x != 8) __builtin_unreachable();\n&/' "$out/source.inc" >"$out/known.inc"
torch=$(python3 -c "import torch; print(torch.__path__[0])")
hipcc -O3 -shared -fPIC --offload-arch=gfx942 -I"$out" -I"$src" -I"$torch/include" "$here/kernels.hip" -o "$out/kvwrite.so"
cd "$out"
python3 "$here/bench.py" "$out/kvwrite.so" "$out/bench.json" >bench.txt 2>bench.err
# All 80 compute units, two sets of 40, two of 20, and one a die. A set is given as ranges: single numbers are not obeyed.
for u in 0-79 0-39 0-19,40-59 0-19 60-79 0-3; do
  HSA_CU_MASK=0:$u python3 "$here/bench.py" "$out/kvwrite.so" - --units >>units.txt 2>>units.err
done
for c in "TCP_TCC_WRITE_REQ_sum TCP_TCC_READ_REQ_sum TCC_REQ_sum" "TCP_TCR_TCP_STALL_CYCLES_sum TCP_PENDING_STALL_CYCLES_sum GRBM_GUI_ACTIVE" \
  "TCC_EA0_WRREQ_sum TCC_EA0_WRREQ_64B_sum TCC_TAG_STALL_sum" "TCP_UTCL1_TRANSLATION_MISS_sum TCP_UTCL1_REQUEST_sum"; do
  rocprofv3 --pmc $c --kernel-include-regex "reshape|write" -d "$out/pmc" -o "${c%% *}" --output-format csv -- \
    python3 "$here/bench.py" "$out/kvwrite.so" - --count >>pmc.txt 2>&1
done
step() { python3 "$here/step.py" "$here/$2" "$out/prof_$1" $3 >"step_$1.txt" 2>"step_$1.err"; }
step mc mc ""
step qwen qwen ""
# No graph compilation, as in the reading that asked the question; here the controls reach 1 and 32 rows too.
step mc_mode1 mc 1
step qwen_mode1 qwen 1
grep -h "median\|clock" bench.txt units.txt step_*.txt
