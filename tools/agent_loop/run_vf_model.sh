#!/usr/bin/env bash
set +e
REPO="$NOVAPPT_BENCH_ROOT"
PY="${NOVAPPT_PYTHON:-$REPO/.venv/bin/python}"
export PYTHONPATH="$REPO/src:$REPO/vendor:$REPO/tools${PYTHONPATH:+:$PYTHONPATH}"
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-$REPO/.cache/ms-playwright}"
export DYNAMIC_PPT_CHROMIUM_EXECUTABLE="${DYNAMIC_PPT_CHROMIUM_EXECUTABLE:-$PLAYWRIGHT_BROWSERS_PATH/chromium-1228/chrome-linux64/chrome}"
export PLAYWRIGHT_CHROMIUM_EXECUTABLE="$DYNAMIC_PPT_CHROMIUM_EXECUTABLE"
export NOVAPPTBENCH_EVALUATION_CHROMIUM_EXECUTABLE="$DYNAMIC_PPT_CHROMIUM_EXECUTABLE"
export NOVAPPTBENCH_EVALUATION_FONT_ROOT="${NOVAPPTBENCH_EVALUATION_FONT_ROOT:-$REPO/assets/fonts}"
export DYNAMIC_PPT_PYTHON="$PY" DYNAMIC_PPT_AGENT_PYTHON="$PY"
if [ -z "${GEMINI_API_KEY:-}" ]; then echo "Set GEMINI_API_KEY (or GMI_API_KEY)" >&2; exit 2; fi
if [ ! -x "$DYNAMIC_PPT_CHROMIUM_EXECUTABLE" ]; then echo "Install the pinned Playwright Chromium runtime" >&2; exit 2; fi
export NOVAPPTBENCH_TURBO_WORKER=1

MODEL="${1:?model profile}"; CW="${2:-20}"
RETRY_TIERS=(20 20 20 20 20)
JUDGE_W="${JUDGE_W:-128}"
LOCALBASE="${LOCALBASE:-$REPO/runs/agent-loop/vf-$MODEL}"
MDIR="$LOCALBASE/meta"
SDIR="$LOCALBASE/out"
SHARDROOT="$LOCALBASE/shards"
mkdir -p "$MDIR" "$SDIR" "$SHARDROOT"
export TMPDIR="/tmp/novapptbench-vf-${MODEL}-$$"
export TMP="$TMPDIR"; export TEMP="$TMPDIR"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR" 2>/dev/null' EXIT
LOCK="$MDIR/.run.lock"
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "another run for $MODEL is already running (lock held); abort" >&2
  exit 3
fi
MAN="$MDIR/source-manifest.json"
SHARDS="$SDIR/shards"
EVMAN="$SDIR/evidence.json"
SCORES="$SDIR/scores"
L="$MDIR/run.log"
mkdir -p "$SCORES"; touch "$L"

echo "=== VF-MM MODEL $MODEL start $(date -Is) main_cw=$CW retry_tiers=${RETRY_TIERS[*]} scores=$SCORES ===" >>"$L"

NEXPECTED=""
if [[ -f "$GENROOT/manifest.csv" ]]; then
  "$PY" "$REPO/tools/vf_eval/score_missing_outputs.py" \
    --manifest "$GENROOT/manifest.csv" --model "$MODEL" --scores "$SCORES" >>"$L" 2>&1 || exit 1
  NEXPECTED=$("$PY" -c "import csv;print(len(list(csv.DictReader(open('$GENROOT/manifest.csv')))))")
fi


"$PY" "$REPO/tools/vf_eval/build_source_manifest.py" "$GENROOT" "$MODEL" "$MAN" >>"$L" 2>&1
MAN_RC=$?
if [[ "$MAN_RC" != 0 && "$MAN_RC" != 2 ]]; then exit "$MAN_RC"; fi
NSRC=$("$PY" -c "import json;print(json.load(open('$MAN'))['artifact_count'])" 2>/dev/null)
echo "source artifacts: $NSRC" >>"$L"
NEXPECTED="${NEXPECTED:-${NSRC:-80}}"

NZERO=$("$PY" - "$SCORES" <<'PYZERO'
import json,sys
from pathlib import Path
print(sum(json.loads(f.read_text()).get('score_origin')=='generation_failure' for f in Path(sys.argv[1]).glob('*/*/score.json')))
PYZERO
)
echo "expected requests: $NEXPECTED; generation failure zero scores: $NZERO" >>"$L"
[[ "${NSRC:-0}" -ge 1 || "${NZERO:-0}" -eq "$NEXPECTED" ]] || { echo "FATAL no evaluable output or confirmed model failure for $MODEL" >>"$L"; exit 1; }

compute_missing() {
  local MODE="${1:-final}"
  "$PY" - "$MAN" "$SCORES" "$MDIR/missing.json" "$MODE" "$SDIR" "$MDIR" <<'PYEOF' 2>>"$L"
import json,os,glob,re,sys
from pathlib import Path
man,scores,out,mode,sdir,mdir=sys.argv[1:7]
want={a["case_id"] for a in json.load(open(man))["artifacts"]}
scored=set()
for f in glob.glob(os.path.join(scores,'*','*','score.json')):
    if 'retry-history' in f: continue
    try:
        d=json.load(open(f))
        if d.get('total_0_to_100') is not None: scored.add(f.split('/')[-3])
    except: pass
have=set(scored)
if mode=="degrade_aware":
    really=set(); degraded_only=set(); failures={}
    for mf in glob.glob(os.path.join(sdir,'evidence-*.json'))+glob.glob(os.path.join(mdir,'evidence-retry-*.json')):
        try:
            arts=json.load(open(mf)).get('artifacts',[])
        except: continue
        for a in arts:
            cid=a.get('case_id')
            if not cid: continue
            if a.get('degraded') is True:
                degraded_only.add(cid)
                failures.setdefault(cid,{})[a.get('evidence_model_dir')]=a
            else: really.add(cid)
    bounded=('probe stalled without new evidence for ','probe budget exhausted after ')
    for cid, history in failures.items():
        if cid in really or len(history)<2: continue
        signatures=[]
        for a in list(history.values())[-2:]:
            try:
                root=Path(a['evidence_model_dir'])
                summary=json.loads((root/'case_summary.json').read_text())
                prior=json.loads((root/'probe-attempts/attempt-1/attempt.json').read_text())
                reasons=tuple(w.removeprefix('runtime/page errors: ') for w in summary.get('warnings',[]) if w.startswith('runtime/page errors: '))
                coverage=frozenset(re.sub(r'(_keyframe_\d+)_\d+(?:p\d+)?s(\.[^/.]+)$',r'\1\2',f['path']) for f in prior.get('files',[]))
                if summary.get('status')!='evaluator_invalid' or prior.get('outcome')!='evaluator_timeout': break
                if not reasons or not all(r.startswith(bounded) for r in reasons) or not str(prior.get('reason','')).startswith(bounded) or not coverage: break
                signatures.append((prior['outcome'],coverage))
            except (OSError,ValueError,KeyError,TypeError): break
        if len(signatures)==2 and signatures[0]==signatures[1]: really.add(cid)
    have = {c for c in scored if (c in really) or (c not in degraded_only)}
miss=sorted(want-have)
json.dump(miss,open(out,'w'))
print(' '.join(miss))
PYEOF
}

RUNTAG="main-$$"
FIRST_MISS=$(compute_missing)
if [[ -z "$FIRST_MISS" ]]; then
  echo "=== MAIN: nothing missing, all cases already scored ===" >>"$L"
else
  NFM=$(wc -w <<<"$FIRST_MISS")
  echo "=== CAPTURE start $(date -Is) cw=$CW cases=$NFM (missing-only, run=$RUNTAG) ===" >>"$L"
  CAM=(); for c in $FIRST_MISS; do CAM+=(--case "$c"); done
  "$PY" "$REPO/tools/collect_evidence.py" \
    --source-manifest "$MAN" "${CAM[@]}" \
    --run-id "vfmm-$MODEL-$RUNTAG" \
    --run-root "$SHARDROOT/shards-$RUNTAG" \
    --output-manifest "$SDIR/evidence-$RUNTAG.json" \
    --parallel-cases --case-workers "$CW" --probe-role all --degrade-incomplete >>"$L" 2>&1
  echo "=== CAPTURE rc=$? done $(date -Is) ===" >>"$L"
  if [[ -f "$SDIR/evidence-$RUNTAG.json" ]]; then
    NART=$("$PY" -c "import json;print(len(json.load(open('$SDIR/evidence-$RUNTAG.json')).get('artifacts',[])))" 2>/dev/null)
    echo "captured artifacts: $NART" >>"$L"
    echo "=== JUDGE start $(date -Is) workers=$JUDGE_W ===" >>"$L"
    "$PY" "$REPO/tools/run_hard_scoring_batch.py" \
      --manifest "$SDIR/evidence-$RUNTAG.json" --output-root "$SCORES" \
      --definitions "$REPO/definitions" --workers "$JUDGE_W" --retry-evaluator-invalid >>"$L" 2>&1
    echo "=== JUDGE rc=$? done $(date -Is) ===" >>"$L"
  else
    echo "  MAIN capture produced no manifest (all cases may have degraded); retry rounds will recover" >>"$L"
  fi
fi


NTIERS=${#RETRY_TIERS[@]}
RN=0
for TIER in "${RETRY_TIERS[@]}"; do
  RN=$((RN+1))
  if "$PY" - "$MAN" "$SCORES" "$SDIR" "$MDIR" "$RN" "${RETRY_BUDGET:-2}" <<'PYBUDGET'
import json,re,sys
from pathlib import Path
want={a['case_id'] for a in json.load(open(sys.argv[1]))['artifacts']}
if int(sys.argv[5]) <= int(sys.argv[6]):
    captured=set()
    failures={}
    manifests=sorted(Path(sys.argv[3]).glob('evidence-*.json'))+sorted(Path(sys.argv[4]).glob('evidence-retry-*.json'))
    for mf in manifests:
        try: artifacts=json.loads(mf.read_text()).get('artifacts',[])
        except (OSError,ValueError): continue
        captured.update(a.get('case_id') for a in artifacts if a.get('degraded') is not True)
        for a in artifacts:
            if a.get('degraded') is True:
                failures.setdefault(a.get('case_id'),{})[a.get('evidence_model_dir')]=a
    bounded=('probe stalled without new evidence for ','probe budget exhausted after ')
    for cid, history in failures.items():
        if cid in captured or len(history)<2: continue
        signatures=[]
        for a in list(history.values())[-2:]:
            try:
                root=Path(a['evidence_model_dir'])
                summary=json.loads((root/'case_summary.json').read_text())
                prior=json.loads((root/'probe-attempts/attempt-1/attempt.json').read_text())
                reasons=tuple(w.removeprefix('runtime/page errors: ') for w in summary.get('warnings',[]) if w.startswith('runtime/page errors: '))
                coverage=frozenset(re.sub(r'(_keyframe_\d+)_\d+(?:p\d+)?s(\.[^/.]+)$',r'\1\2',f['path']) for f in prior.get('files',[]))
                if summary.get('status')!='evaluator_invalid' or prior.get('outcome')!='evaluator_timeout': break
                if not reasons or not all(r.startswith(bounded) for r in reasons) or not str(prior.get('reason','')).startswith(bounded) or not coverage: break
                signatures.append((prior['outcome'],coverage))
            except (OSError,ValueError,KeyError,TypeError): break
        if len(signatures)==2 and signatures[0]==signatures[1]: captured.add(cid)
    if not want <= captured: sys.exit(1)
scores={}
for f in Path(sys.argv[2]).glob('*/*/score.json'):
    try: scores[f.parent.parent.name]=json.loads(f.read_text())
    except (OSError,ValueError): pass
if not want or not want <= scores.keys(): sys.exit(1)
for cid in want:
    j=scores[cid]
    if j.get('state')=='valid' and isinstance(j.get('total_0_to_100'),(int,float)): continue
    calls=j.get('invalid_calls',[])
    if j.get('state')!='evaluator_invalid' or not calls: sys.exit(1)
    for call in calls:
        reasons=call.get('invalid_reasons',[])
        if not reasons or not all(r.startswith('judge_failed:V12TransportError:') for r in reasons): sys.exit(1)
PYBUDGET
  then
    echo "CAPTURE_RETRY_BUDGET_DONE=1 model=$MODEL completed_rounds=$((RN-1)) reason=valid_or_judge_transport_error_or_repeated_bounded_capture_failure $(date -Is)" >>"$L"
    break
  fi
  if [[ "$RN" -lt "$NTIERS" ]]; then GATE="degrade_aware"; else GATE="final"; fi
  MISS=$(compute_missing "$GATE")
  [[ -z "$MISS" ]] && { echo "=== ALL CASES SCORED before retry round $RN (cw=$TIER, gate=$GATE) ===" >>"$L"; break; }
  NMISS=$(wc -w <<<"$MISS")
  echo "=== RETRY round $RN cw=$TIER gate=$GATE : $NMISS case(s) still missing: $MISS ===" >>"$L"
  CA=(); for c in $MISS; do CA+=(--case "$c"); done
  FMAN="$MDIR/evidence-retry-r$RN-$$.json"
  "$PY" "$REPO/tools/collect_evidence.py" \
    --source-manifest "$MAN" "${CA[@]}" \
    --run-id "vfmm-$MODEL-retry-r$RN-$$" --run-root "$SHARDROOT/shards-retry-r$RN-$$" \
    --output-manifest "$FMAN" \
    --parallel-cases --case-workers "$TIER" --probe-role all --degrade-incomplete >>"$L" 2>&1
  if [[ -f "$FMAN" ]]; then
    "$PY" "$REPO/tools/run_hard_scoring_batch.py" \
      --manifest "$FMAN" --output-root "$SCORES" \
      --definitions "$REPO/definitions" --workers "$JUDGE_W" --retry-evaluator-invalid >>"$L" 2>&1
  else
    echo "  retry round $RN produced no manifest; trying rebuild" >>"$L"
    RB="$MDIR/evidence-retry-r$RN-$$-rebuild.json"
    "$PY" "$REPO/tools/collect_evidence.py" \
      --source-manifest "$MAN" "${CA[@]}" \
      --run-id "vfmm-$MODEL-retry-r$RN-$$-rb" --run-root "$SHARDROOT/shards-retry-r$RN-$$" \
      --output-manifest "$RB" --probe-role all --degrade-incomplete >>"$L" 2>&1
    [[ -f "$RB" ]] && "$PY" "$REPO/tools/run_hard_scoring_batch.py" \
      --manifest "$RB" --output-root "$SCORES" \
      --definitions "$REPO/definitions" --workers "$JUDGE_W" --retry-evaluator-invalid >>"$L" 2>&1
  fi
  echo "=== RETRY round $RN cw=$TIER done $(date -Is) ===" >>"$L"
done

MISS=$(compute_missing)
if [[ -n "$MISS" ]]; then
  echo "=== RESIDUAL still-missing after all retry tiers: $MISS ===" >>"$L"
else
  echo "=== NO RESIDUAL: all cases scored ===" >>"$L"
fi

echo "=== VF MEAN $MODEL ===" >>"$L"
"$PY" - "$SCORES" "$MODEL" "$SDIR/vf-summary.staging.json" <<'PYEOF' >>"$L" 2>&1
import json,os,glob,sys
scores,model,out=sys.argv[1],sys.argv[2],sys.argv[3]
tots=[];axes={'content_anchors':[],'fixed_static':[],'declared_dynamic':[],'fixed_entry':[]};n=0
for f in glob.glob(os.path.join(scores,'*','*','score.json')):
    if 'retry-history' in f: continue
    try:
        d=json.load(open(f));t=d.get('total_0_to_100')
        if t is None: continue
        tots.append(t);n+=1
        gs=d.get('group_scores_0_to_1',{})
        for k in axes:
            if gs.get(k) is not None: axes[k].append(gs[k])
    except: pass
summ={"model":model,"cases_scored":n,
      "mean_total":round(sum(tots)/len(tots),4) if tots else None,
      "mean_SC_content_anchors":round(sum(axes['content_anchors'])/len(axes['content_anchors']),4) if axes['content_anchors'] else None,
      "mean_SR_fixed_static":round(sum(axes['fixed_static'])/len(axes['fixed_static']),4) if axes['fixed_static'] else None,
      "mean_DC_declared_dynamic":round(sum(axes['declared_dynamic'])/len(axes['declared_dynamic']),4) if axes['declared_dynamic'] else None,
      "mean_DR_fixed_entry":round(sum(axes['fixed_entry'])/len(axes['fixed_entry']),4) if axes['fixed_entry'] else None}
json.dump(summ,open(out,'w'),indent=2)
print(json.dumps(summ,ensure_ascii=False))
PYEOF

NSCORED=$("$PY" -c "import json;print(json.load(open('$SDIR/vf-summary.staging.json'))['cases_scored'])" 2>/dev/null)
if [[ "${NSCORED:-0}" -ge "$NEXPECTED" ]]; then
  mv -f "$SDIR/vf-summary.staging.json" "$SDIR/vf-summary.json"
  rm -f "$SDIR/vf-partial.json" 2>/dev/null
  echo "VF_SUMMARY $MODEL COMPLETE ${NSCORED}/${NEXPECTED} $(cat "$SDIR/vf-summary.json" | tr -d '\n')" >>"$L"
  echo "=== KEEP shards for $MODEL (complete; traces + videos preserved per user) ===" >>"$L"
else
  mv -f "$SDIR/vf-summary.staging.json" "$SDIR/vf-partial.json"
  echo "VF_PARTIAL $MODEL INCOMPLETE ${NSCORED:-0}/${NEXPECTED} -> NOT marking done; shards kept for retry. $(cat "$SDIR/vf-partial.json" | tr -d '\n')" >>"$L"
fi
echo "VFMM_DONE=1 model=$MODEL scored=${NSCORED:-0}/${NEXPECTED} scores=$SCORES $(date -Is)" >>"$L"
[[ "${NSCORED:-0}" -ge "$NEXPECTED" ]]
