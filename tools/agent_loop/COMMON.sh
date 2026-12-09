#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export NOVAPPT_BENCH_ROOT="${NOVAPPT_BENCH_ROOT:-$(cd "$HERE/../.." && pwd)}"
export B="$NOVAPPT_BENCH_ROOT"
for envf in "${LDB_ENV_FILE:-$B/.env.local}" "$B/.env"; do
  if [ -f "$envf" ]; then set -a; source "$envf"; set +a; break; fi
done
export PY="${NOVAPPT_PYTHON:-$B/.venv/bin/python}"
export O="${LDB_RUN_ROOT:-$B/runs}"
export LDB_CONFIG="${LDB_CONFIG:-$B/configs/benchmark.json}"
export PYTHONPATH="$HERE:$B/src:$B/vendor${PYTHONPATH:+:$PYTHONPATH}"
export LDB_HARNESS_ROOT="$B/vendor/harness"
export DYNAMIC_PPT_PYTHON="$PY" DYNAMIC_PPT_AGENT_PYTHON="$PY" GENERATION_PYTHON="$PY"
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-$B/.cache/ms-playwright}"
export PLAYWRIGHT_REEXEC=1 PYTHONUNBUFFERED=1
export NOVAPPTBENCH_EVALUATION_FONT_ROOT="${NOVAPPTBENCH_EVALUATION_FONT_ROOT:-$B/assets/fonts}"
export GEMINI_API_KEY="${GEMINI_API_KEY:-}"
export TOKENHUB_BASE_URL="${JUDGE_BASE_URL:-https://generativelanguage.googleapis.com}"
export ENABLE_WEB=0 ENABLE_IMAGE_GEN=0
unset SERPER_API_KEY OPENAI_API_KEY OPANAI_API_KEY IMAGE_MODEL
unset AGENTIC_CLAUDE_INLINE_DAZZLE_SKILL

CONFIG_EXPORTS=$("$PY" - "$LDB_CONFIG" <<'PY'
import json, shlex, sys
cfg=json.load(open(sys.argv[1])); s=cfg['shared']; m=cfg['model']; j=cfg['judge']
protocol=m['protocol']
if protocol not in {'openai-chat','openai-responses','anthropic-messages'}: raise SystemExit('Unsupported model protocol: '+protocol)
out={'AGENTIC_SKILLS_DIR':__import__('os').environ['B']+'/'+s['skill'],
     'MODEL':m['model'], 'DRIVER':'chat' if protocol=='openai-chat' else 'native', 'B8_ADAPTER':m.get('adapter','vllm'),
     'THINK':int(s['thinking']), 'EFFORT':s.get('reasoning_effort') or '',
     'KEY_ENVS':'GENERATION_API_KEY',
     'EP':'anthropic_http' if protocol=='anthropic-messages' else 'openai', 'OAISTYLE':'responses' if protocol=='openai-responses' else 'messages',
     'STUDIO_IMG_OUT_OF_TOOL_MSG':int(m.get('image_out_of_tool',False)),
     'VLLM_OPENAI_COMPAT_STRICT':int(m.get('openai_compat_strict',False)),
     'GEMINI_MODEL':__import__('os').environ.get('JUDGE_MODEL') or j['model'],
     'DYNAMIC_EVAL_GEMINI_OMIT_THINKING_BUDGET':int(j.get('omit_thinking_budget',True)),
     'TURNS':s['max_turns'], 'MAXTOK':s['max_tokens'], 'PARALLEL':s['generation_workers'],
     'CW':s['capture_workers'], 'JUDGE_W':s['judge_workers'],
     'RETRY_BUDGET':s['capture_retry_budget'], 'API_RETRIES':s['generation_api_retries'],
     'TIMEOUT_S':s['timeout_s'], 'STUDIO_MAX_HEALS':s['max_heals'],
     'STUDIO_TEMPERATURE':s['temperature'], 'STUDIO_TOP_P':s['top_p'],
     'STUDIO_TOP_K':s['top_k'], 'STUDIO_REP_PENALTY':s['repetition_penalty'],
     'STUDIO_IMG_MODE':s['image_mode'], 'STUDIO_CTX_LIMIT':m['context_limit'],
     'STUDIO_CTX_WARN':m['context_limit']*s['context_warning_percent']//100,
     'AGENTIC_CTX_FORCE':s['context_force']}
for k,v in out.items(): print('export '+k+'='+shlex.quote(str(v)))
PY
)
eval "$CONFIG_EXPORTS"
export QUERY_V7_JUDGE_MODEL="$GEMINI_MODEL" DYNAMIC_EVAL_LOCATOR_MODEL="$GEMINI_MODEL"
export STUDIO_MAX_TURNS="$TURNS" STUDIO_MAX_TOKENS="$MAXTOK"
export AGENTIC_MAX_TURNS="$TURNS" AGENTIC_MAX_TOKENS="$MAXTOK" AGENTIC_MAX_HEALS="$STUDIO_MAX_HEALS"
export AGENTIC_CTX_WINDOW="$STUDIO_CTX_LIMIT" AGENTIC_CTX_WARN="$STUDIO_CTX_WARN"
export AGENTIC_EFFORT=high AGENTIC_THINKING_MODE=adaptive
export VLLM_ENABLE_THINKING="$THINK" B8_MODEL="${GENERATION_MODEL:-$MODEL}"
MODEL="$B8_MODEL"
if [ -n "$EFFORT" ]; then export VLLM_REASONING_EFFORT="$EFFORT"; else unset VLLM_REASONING_EFFORT; fi
if [ "$B8_ADAPTER" = glm ] && [ "$EFFORT" = high ]; then export B8_GLM_EFFORT=high; else unset B8_GLM_EFFORT; fi
KEY=''
for name in $KEY_ENVS; do if [ -n "${!name:-}" ]; then KEY="${!name}"; break; fi; done
export VLLM_API_KEY="$KEY"
BASE="${MODEL_API_BASE_URL:-}"
