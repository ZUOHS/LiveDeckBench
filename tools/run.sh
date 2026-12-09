#!/usr/bin/env bash
set -euo pipefail
L=model
MODE="${1:-all}"
[[ "$L" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
case "$MODE" in generate|evaluate|all|dry-run) ;; *) echo "Unknown mode: $MODE" >&2; exit 2;; esac
SELF=$(cd "$(dirname "$0")/agent_loop" && pwd)
source "$SELF/COMMON.sh"
ROOT="$O/$L"; MAN="$ROOT/manifest.csv"
mkdir -p "$ROOT"
exec 9>"$ROOT/.run.lock"
flock -n 9 || { echo "A benchmark run is already active" >&2; exit 3; }
if [ "$MODE" != evaluate ] && [ ! -f "$MAN" ]; then
  "$PY" "$B/tools/vf_eval/build_generation_manifest.py" --model-key "$L" --gen-root "$ROOT" --case-order "$LDB_CONFIG"
fi
if [ "$MODE" != evaluate ]; then
  if [ "$MODE" != dry-run ] && [ -z "$KEY" ]; then
    echo "Set one of: $KEY_ENVS" >&2; exit 2
  fi
  if [ -z "$BASE" ]; then echo "Set MODEL_API_BASE_URL (including /v1)" >&2; exit 2; fi
  if [ "$DRIVER" = chat ]; then
    MODULE=dynamic_eval.generate_chat
    ARGS=(--manifest "$MAN" --vllm-url "$BASE" --model "$MODEL" --model-key "$L"
          --model-label "$MODEL"
          --parallel "$PARALLEL" --max-tokens "$MAXTOK" --max-turns "$TURNS"
          --temperature "$STUDIO_TEMPERATURE" --timeout-s "$TIMEOUT_S"
          --api-retries "$API_RETRIES" --disable-image-gen)
  else
    export ANTHROPIC_API_KEY="$KEY" CLAUDE_API_KEY="$KEY"
    export ANTHROPIC_BASE_URL="${BASE%/v1}" AGENTIC_CLAUDE_ENDPOINT="$EP"
    export AGENTIC_CLAUDE_DISABLE_BETA=1 AGENTIC_CLAUDE_PROMPT_CACHE=0
    export AGENTIC_CLAUDE_TOOL_PROMPT_CACHE=0 AGENTIC_CLAUDE_MESSAGE_PROMPT_CACHE=0
    if [ "$EP" = openai ]; then
      export CLAUDE_OPENAI_BASE_URL="$BASE" CLAUDE_OPENAI_API_KEY="$KEY"
      export AGENTIC_OPENAI_API_STYLE="$OAISTYLE"
    else unset AGENTIC_OPENAI_API_STYLE; fi
    MODULE=dynamic_eval.generate_native
    ARGS=(--manifest "$MAN" --model "$MODEL" --model-key "$L"
          --model-label "$MODEL"
          --batch "agent_loop_$L" --parallel "$PARALLEL"
          --max-tokens "$MAXTOK" --max-turns "$TURNS" --effort high)
  fi
  [ -z "${LDB_CASE_IDS:-}" ] || ARGS+=(--ids "$LDB_CASE_IDS")
  if [ "$MODE" = dry-run ]; then
    printf 'ctx=%s warn=%s turns=%s max_tokens=%s skill=%s\n' "$STUDIO_CTX_LIMIT" "$STUDIO_CTX_WARN" "$TURNS" "$MAXTOK" "$AGENTIC_SKILLS_DIR"
    "$PY" -m "$MODULE" "${ARGS[@]}" --dry-run
    exit
  fi
  "$PY" -m "$MODULE" "${ARGS[@]}"
fi
if [ "$MODE" = evaluate ] || [ "$MODE" = all ]; then
  export GENROOT="$ROOT" LOCALBASE="$O/evaluation"
  bash "$SELF/run_vf_model.sh" "$L" "$CW"
fi
