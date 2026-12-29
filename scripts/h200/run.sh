#!/bin/bash
# Checks on one GPU of a SLURM cluster that broken answers of real vLLM servers are completed.
#
#   tar xzf llm-serving-<commit>.tar.gz && cd llm-serving-<commit>
#   sbatch --partition=<with GPU> --gres=gpu:h200:1 scripts/h200/run.sh
#
# bundle.sh makes the archive. The job starts two servers with the same model on the GPU, which needs 110 GB of its
# memory. It breaks answers after every event and lets the other server continue them. At the end, it kills one server
# while it is writing. A smaller model can be named after run.sh, with its revision and its tool parser:
#
#   ... scripts/h200/run.sh Qwen/Qwen3-4B-Instruct-2507 cdbee75f17c01a7cc42f958dc650907174af0554 hermes
#
# Packages and model are downloaded to a disk of the node, about 40 GB that need 60 GB there. That is the disk of /tmp,
# or of the folder in SLURM_TMPDIR. If /tmp is in memory, it counts as memory of the job. The folder in which the job was
# submitted gets:
#
#   cut-answers-<job>.json     the report, written again after every question
#   cut-answers-<job>.tar.gz   the report, the answers, and the logs of the servers
#   cut-answers-<job>.log      what the job says
#SBATCH --job-name=cut-answers
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=01:30:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=cut-answers-%j.log
set -euo pipefail

UV=https://github.com/astral-sh/uv/releases/download/0.13.0/uv-x86_64-unknown-linux-gnu.tar.gz
UV_SHA256=1468ebd5a5541121837c5a2817b9972ba6090fa6caa3d142620850a47fb75154
HUB=huggingface-hub==2.8.0

model=${1:-Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8}
revision=${2:-dcaee4d4dfc5ee71ad501f01f530e5652438fde0}
parser=${3:-qwen3_coder}

say() { echo "$(date +%T) $1"; }
fail() {
    say "$1" >&2
    exit 1
}

size() { du -sm "$1" 2> /dev/null | cut -f 1 | grep . || echo 0; }

results=${SLURM_SUBMIT_DIR:-$PWD}
name=cut-answers-${SLURM_JOB_ID:-local}
[ -x "$results/bin/cutcheck" ] || fail "submit the job in the folder that has bin/cutcheck"

# A folder on this node. TMPDIR would be the one of the computer that sent the job.
here=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/cut-answers-XXXXXX")
logs=$here/$name
mkdir "$here/bin" "$here/home" "$here/tmp" "$logs"
finish() {
    # shellcheck disable=SC2046
    kill $(jobs -p) 2> /dev/null || true
    # The servers get a moment to end.
    for _ in $(seq 20); do [ -z "$(jobs -pr)" ] || sleep 1; done
    cp "$results/$name.json" "$logs" 2> /dev/null || true
    tar czf "$results/$name.tar.gz" -C "$here" "$name" || say "could not save the logs" >&2
    # A server that is about to end can still write something.
    rm -rf "${here:?}" 2> /dev/null || { sleep 10 && rm -rf "${here:?}"; }
}
trap finish EXIT
trap 'say "the time is up"; exit 143' TERM

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv | tee "$logs/gpu.txt"
free=$(df -Pk "$here" | awk 'NR == 2 { print int($4 / 1000000) }')
((free >= ${SPACE:-60})) || fail "this needs 60 GB on a disk of the node, and $here has $free GB"
cp "$results/bin/cutcheck" "$here/bin"
cp -R "$results/scripts/h200/server" "$here/project"

curl --silent --show-error --fail --location --retry 5 --max-time 600 --output "$here/uv.tar.gz" "$UV" ||
    fail "this node cannot download uv from github.com"
[ "$(sha256sum "$here/uv.tar.gz" | cut -d ' ' -f 1)" = "$UV_SHA256" ] || fail "uv is not the expected file"
tar xzf "$here/uv.tar.gz" -C "$here/bin" --strip-components=1
# The home folder is on the shared disk, and libraries keep things there.
export HOME=$here/home PATH=$here/bin:$PATH TMPDIR=$here/tmp XDG_CACHE_HOME=$here/cache HF_HOME=$here/hf
export UV_CACHE_DIR=$here/uv UV_PYTHON_INSTALL_DIR=$here/python UV_PYTHON=3.13.16 UV_PYTHON_PREFERENCE=only-managed

say "downloading packages and $model to $here, which has $free GB"
UV_PROJECT_ENVIRONMENT=$here/server timeout 40m uv sync --frozen --project "$here/project" > "$logs/packages.log" 2>&1 &
packages=$!
UV_EXCLUDE_NEWER=2026-12-28T16:00:00Z HF_XET_HIGH_PERFORMANCE=1 timeout 40m uvx --from "$HUB" \
    hf download "$model" --revision "$revision" --local-dir "$here/model" > "$logs/model.log" 2>&1 &
weights=$!
while kill -0 $packages 2> /dev/null || kill -0 $weights 2> /dev/null; do
    sleep "${EVERY:-15}"
    say "$(size "$here/model") MB of the model, $(size "$here/uv") MB of packages"
done
wait $packages || { tail -n 20 "$logs/packages.log" >&2 && fail "cannot install the packages"; }
wait $weights || { tail -n 20 "$logs/model.log" >&2 && fail "cannot download the model"; }
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1

# vLLM tries out its sampler when it starts. The one from FlashInfer is compiled at that moment, with nvcc and ninja, and
# stops everything if one of them is missing.
export VLLM_USE_FLASHINFER_SAMPLER=0
# On an H200, FP8 models use DeepGEMM, which compiles with nvcc at run time. Without nvcc, vLLM has other code.
command -v nvcc > /dev/null || export VLLM_USE_DEEP_GEMM=0

# Both servers start at the same time, so neither can measure how much memory is free. That is why the size of the cache
# is given: 16 GB, room for all answers at once.
serve="$here/server/bin/vllm serve $here/model --served-model-name $model --host 127.0.0.1 --seed 0
    --enable-auto-tool-choice --tool-call-parser $parser --enable-scale-out --disable-uvicorn-access-log
    --max-model-len 32768 --gpu-memory-utilization 0.4 --kv-cache-memory-bytes 17179869184"
say "starting two servers"
# In the background, because the shell only listens to signals while it waits.
"$here/bin/cutcheck" -start "$serve" -model "$model" -logs "$logs" -parallel 32 -cuts "${CUTS:-300}" -kill 24 \
    -note "$(tail -n 1 "$logs/gpu.txt"), revision $revision, parser $parser" \
    -record "$logs/answers.json" -out "$results/$name.json" &
wait $!
say "finished, the results are in $name.tar.gz"
