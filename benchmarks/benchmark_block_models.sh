#!/usr/bin/env bash
# Run with --help for the description and the options.
set -euo pipefail

usage() {
  cat <<'HELP'
usage: benchmarks/benchmark_block_models.sh [-h] [-o OUTPUT_DIR] [-v VERBOSE]
                                            [-m MODEL_ID]... [-n NEW_TOKENS]
                                            [-d DTYPE] [-p PROVIDER]
                                            [-l NUM_LAYERS] [-R REPEAT]
                                            [-r MODULE]... [-D]

Benchmarks the models supported by the yobx BlockBuilder with
"python -m onnx_light benchmark":

  * float models (--dtype) exported by the benchmark, opset 18 and 24
    (Attention),
  * int4 and int8 models exported by "yobx export --block-quantization",
    with (--block-contrib-ops yes) and without (no) com.microsoft operators.

The kernels of the selected provider are required and registered:
onnx_light_cpu for cpu, onnx_light_cuda for cuda, both for all. The script
fails if one of them is not installed.

Every configuration runs with prefill lengths 128 and 512, plus 2048 for the
models other than arnir0/Tiny-LLM (max_position_embeddings=1024). The number
of threads is the benchmark default (one per physical core). With
--provider all, every benchmark runs once per device, each with its own
number of timed runs and its own result file.

Gemma3ForConditionalGeneration and WhisperForConditionalGeneration are not
included: their decoders take inputs (image_features, cross_key_values.*) the
benchmark does not support yet.

options:
  -h, --help            show this help message and exit
  -o, --output DIR      output directory (default: bench); results go to
                        DIR/results/*-<device>.csv, DIR/summary.xlsx and
                        DIR/benchmark.log
  -v, --verbose N       verbosity (default: 2), passed to the benchmark
                        (-v repeated N times) and to yobx export (-v N)
  -m, --model MODEL_ID  Hugging Face model ID, repeat for several models
                        (default: arnir0/Tiny-LLM Qwen/Qwen2.5-0.5B-Instruct
                        Qwen/Qwen3-0.6B)
  -n, --new-tokens N    generated tokens (default: 32)
  -d, --dtype DTYPE     model, activation and KV-cache dtype: float32,
                        float16 or bfloat16 (default: float32); quantized
                        models keep it for activations
  -p, --provider P      cpu, cuda or all (default: cpu)
  -R, --repeat N        number of timed runs (default: 4 on cpu, 10 on cuda)
  -l, --num-hidden-layers N
                        number of decoder layers kept from the pretrained
                        model (default: the model's depth)
  -r, --register MODULE[:FUNCTION]
                        passed to the benchmark --register, repeat for
                        several modules
  -D, --dry-run         prints the commands as a shell script instead of
                        running them; nothing is checked, created or run

example:
  benchmarks/benchmark_block_models.sh -o ~/bench -m Qwen/Qwen3-0.6B -v 1
  benchmarks/benchmark_block_models.sh -d float16 -p cuda -l 4
  benchmarks/benchmark_block_models.sh -D -m Qwen/Qwen3-0.6B > commands.sh

supported model IDs (architectures handled by the yobx checkpoint export;
the first three are the default list):
  arnir0/Tiny-LLM              LlamaForCausalLM
  Qwen/Qwen2.5-0.5B-Instruct   Qwen2ForCausalLM
  Qwen/Qwen3-0.6B              Qwen3ForCausalLM
  Qwen/Qwen3-32B               Qwen3ForCausalLM (not in the default list,
                               64 layers, ~128 GB in float32)
  Qwen/Qwen3.5-27B, Qwen/Qwen3.6-27B, Qwen/Qwen3.8-27B
                               Qwen3_5ForConditionalGeneration, text decoder
                               only (not in the default list, 64 layers)
Other checkpoints of these architectures should work too.
Not supported: Gemma3ForConditionalGeneration (google/gemma-3-4b-it,
xadupre/onnx-light#6350) and WhisperForConditionalGeneration
(openai/whisper-tiny, xadupre/onnx-light#6351).
HELP
}

OUTPUT=bench
MODELS=""
NEW_TOKENS=32
VERBOSE=2
DTYPE=float32
PROVIDER=cpu
LAYERS=""
REPEAT=""
REGISTER=()
DRY_RUN=0

while [ $# -gt 0 ]; do
  case $1 in
    -h|--help) usage; exit 0 ;;
    -o|--output) OUTPUT=$2; shift 2 ;;
    -v|--verbose) VERBOSE=$2; shift 2 ;;
    -m|--model) MODELS="$MODELS $2"; shift 2 ;;
    -n|--new-tokens) NEW_TOKENS=$2; shift 2 ;;
    -d|--dtype) DTYPE=$2; shift 2 ;;
    -p|--provider) PROVIDER=$2; shift 2 ;;
    -l|--num-hidden-layers) LAYERS=$2; shift 2 ;;
    -R|--repeat) REPEAT=$2; shift 2 ;;
    -r|--register) REGISTER+=(--register "$2"); shift 2 ;;
    -D|--dry-run) DRY_RUN=1; shift ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done
MODELS=${MODELS:-"arnir0/Tiny-LLM Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen3-0.6B"}
case $DTYPE in
  float32|float16|bfloat16) ;;
  *) echo "unsupported dtype: $DTYPE" >&2; exit 2 ;;
esac
case $PROVIDER in
  cpu|cuda) DEVICES=$PROVIDER ;;
  all) DEVICES="cpu cuda" ;;
  *) echo "unsupported provider: $PROVIDER" >&2; exit 2 ;;
esac
for D in $DEVICES; do
  [ "$DRY_RUN" -eq 1 ] && break
  if ! python -c "import onnx_light_$D" 2>/dev/null; then
    echo "error: provider '$PROVIDER' requires the package onnx_light_$D, which cannot be imported." >&2
    exit 1
  fi
done
if [ -n "$LAYERS" ]; then
  BENCH_LAYERS=(--num-hidden-layers "$LAYERS")
  TAG="$DTYPE-l$LAYERS"
else
  BENCH_LAYERS=()
  TAG="$DTYPE"
fi

if [ "$DRY_RUN" -eq 1 ]; then
  echo "#!/usr/bin/env bash"
  echo "set -euo pipefail"
  printf 'mkdir -p %q\n' "$OUTPUT/results"
  printf 'cd %q\n' "$OUTPUT"
else
  mkdir -p "$OUTPUT/results"
  cd "$OUTPUT"
  exec > >(tee -a benchmark.log) 2>&1
fi

if [ "$VERBOSE" -gt 0 ]; then
  BENCH_VERBOSE="-$(printf 'v%.0s' $(seq "$VERBOSE"))"
else
  BENCH_VERBOSE="-q"
fi

step() {
  echo
  if [ "$DRY_RUN" -eq 1 ]; then
    echo "# ==== $*"
  else
    echo "==== [$(date '+%F %T')] $*"
  fi
}

# quoted ARGS...: prints ARGS as a shell command line.
quoted() {
  local sep=""
  for a in "$@"; do
    printf '%s%q' "$sep" "$a"
    sep=" "
  done
  echo
}

run() {
  if [ "$DRY_RUN" -eq 1 ]; then
    quoted "$@"
    return
  fi
  echo "+ $*"
  local start=$SECONDS
  "$@"
  echo "---- done in $((SECONDS - start))s"
}

# bench CSV_STEM ARGS...: runs the benchmark once per device, writes
# results/CSV_STEM-<device>.csv unless CSV_STEM is empty.
bench() {
  local stem=$1 device repeat
  shift
  for device in $DEVICES; do
    case $device in
      cpu) repeat=${REPEAT:-4} ;;
      cuda) repeat=${REPEAT:-10} ;;
    esac
    run python -m onnx_light benchmark --device "$device" --register "onnx_light_$device" \
      "${REGISTER[@]}" "$BENCH_VERBOSE" --repeat "$repeat" "$@" \
      ${stem:+--output "results/$stem-$device.csv"}
  done
}

prefills() {
  # arnir0/Tiny-LLM has max_position_embeddings=1024.
  case $1 in
    arnir0/Tiny-LLM) echo "128 512" ;;
    *) echo "128 512 2048" ;;
  esac
}

step "offline check"
bench "" --test-model qwen2 --model-dtype "$DTYPE" --mode all --no-compare

# Float models exported by the benchmark itself.
for M in $MODELS; do
  for OPSET in 18 24; do
    for P in $(prefills "$M"); do
      step "$M $TAG opset $OPSET prefill $P"
      bench "$(basename "$M")-$TAG-opset$OPSET-p$P" --model-id "$M" --pretrained \
        --model-dtype "$DTYPE" --model-opset "$OPSET" "${BENCH_LAYERS[@]}" \
        --mode all --prefill-length "$P" --new-tokens "$NEW_TOKENS"
    done
  done
done

# Quantized models exported by yobx.
for M in $MODELS; do
  N=$(basename "$M")
  CHECKPOINT="$N-checkpoint${LAYERS:+-l$LAYERS}"
  step "$M download checkpoint"
  if [ "$DRY_RUN" -eq 1 ]; then
    printf '[ -d %q ] || ' "$CHECKPOINT"
    run python -m yobx model-id -m "$M" -o "$CHECKPOINT" ${LAYERS:+--num-hidden-layers "$LAYERS"}
  elif [ ! -d "$CHECKPOINT" ]; then
    run python -m yobx model-id -m "$M" -o "$CHECKPOINT" ${LAYERS:+--num-hidden-layers "$LAYERS"}
  fi
  for Q in int4 int8; do
    for C in yes no; do
      E="$N-$TAG-$Q-$C"
      step "$M export $Q contrib=$C $TAG"
      run python -m yobx export "$CHECKPOINT" -v "$VERBOSE" --format transformers --opset 18 \
        --dtype "$DTYPE" --block-quantization "$Q" --block-contrib-ops "$C" -o "$E.pipeline"
      run python -m onnx_light pipeline-export "$E.pipeline" -o "$E-onnx" \
        --prefix "$N" --external-data
      for P in $(prefills "$M"); do
        step "$M $Q contrib=$C $TAG prefill $P"
        bench "$E-p$P" "$E-onnx/$N.prefill.onnx" --mode all \
          --prefill-length "$P" --new-tokens "$NEW_TOKENS"
      done
    done
  done
done

step "summary"
run python -c "
import glob
import pandas
files = sorted(glob.glob('results/*.csv'))
pandas.concat([pandas.read_csv(f).assign(file=f) for f in files]).to_excel('summary.xlsx')
print(f'{len(files)} result files gathered into summary.xlsx')
"
