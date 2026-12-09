# LiveDeckBench

Generate dynamic HTML decks, collect browser evidence, and score them
automatically on 80 frozen requests: 40 English and 40 Chinese.

## Quick start

Use Docker with `linux/amd64` support. You need a generation API supporting
tool calls and image input, and a native Gemini API accepting video and
structured JSON responses. The default judge is **Gemini 3.5 Flash** at
temperature 0. Supply your own API keys.

### 1. Configure

```bash
cp .env.example .env.local
```

Edit `.env.local`:

| Variable | Value |
|---|---|
| `GENERATION_MODEL` | Your generation model ID |
| `MODEL_API_BASE_URL` | Generation API base URL, including `/v1` |
| `GENERATION_API_KEY` | Generation API key |
| `JUDGE_BASE_URL` | Native Gemini base URL; keep the default for Google's API |
| `GEMINI_API_KEY` | Judge API key |

Set your connection in the single configuration, `configs/benchmark.json`:

- `model.protocol`: `openai-chat`, `openai-responses`, or `anthropic-messages`.
- `model.context_limit`: the generation model's native context capacity.
- For Chat endpoints, `model.adapter` is `vllm` by default; use `bailian` for
  Alibaba Cloud's top-level thinking parameter. Set `model.openai_compat_strict`
  to `true` if your endpoint rejects Qwen-specific sampling extensions.

Adjust `shared.generation_workers`, `capture_workers`, and `judge_workers`
to your machine's capacity and API limits.

### 2. Build and run

```bash
docker build --platform linux/amd64 -t livedeckbench .
mkdir -p runs
docker run --rm --platform linux/amd64 --shm-size=2g \
  --env-file .env.local \
  -v "$PWD/runs:/opt/livedeckbench/runs" \
  livedeckbench all
```

The container uses the single entry point, `bash tools/run.sh all`, to generate
all 80 decks, collect evidence, call the judge, and aggregate scores.
Use a fresh output directory for each model or experiment.

The image installs Ubuntu 22.04, Python 3.10.20, Playwright 1.61.0,
Chromium 149.0.7827.55 (revision 1228), FFmpeg, and the fixed font bundle.
Fonts are downloaded from pinned upstream sources during installation;
building requires network access.

### 3. Read the results

- Generated decks and authoring traces: `runs/model/`.
- Browser evidence and per-request scores: `runs/evaluation/`.
- Aggregate scores: `runs/evaluation/out/vf-summary.json`.

To select a stage, replace the final `all` with `generate`, `evaluate`, or
`dry-run`.

## Scores

| Axis | Meaning |
|---|---|
| SC / Content | Request-specific content anchors |
| SR / Visual | Static visual rubric and deck-level domain quality |
| DR / Entry | Fixed page-entry rubric |
| DC / Behavior | Declared animations and interactions |

Children are binary. A parent scores 1 with no failed children, 0.5 with one
failed child, and 0 with two or more. Applicable parents are normalized within
each axis. SR combines page visual quality (90%) and deck-level domain quality
(10%).

```text
Static = (SC + SR) / 2
Dynamic = (DC + DR) / 2
Total_request = 100 × Static × Dynamic
Total_model = mean(Total_request over the 80 requests)
```

## Protocol

The Harness loads the `dazzle-deck` Skill and exposes five tools:
`read_file`, `write_file`, `edit`, `bash`, and `vision_analyze`.
Web search and image generation are disabled.

Shared settings are `max_turns=100000`, `max_tokens=40960`, `max_heals=2`,
`temperature=0.6`, `top_p=0.95`, `top_k=20`, and `repetition_penalty=1.0`.
At 70% of the configured context capacity, the Harness adds a convergence
reminder without compacting history. The forced-context stop is disabled.
API adapters serialize the fields supported by their protocol.
Native Messages/Responses adapters use `high` effort.

The evaluator captures decks in Chromium at 1280×720 and 6 FPS.
It sends the frozen contracts, domain prompts, rubrics, and evidence to
the judge. Bounded visual target localization can also call the judge during
capture.

## License

Code, including the bundled Harness and Skill, is licensed under [MIT](LICENSE).
Benchmark requests, rubrics, and judge prompts in `cases/`, `definitions/`, and
`prompts/` are licensed under [CC BY 4.0](licenses/CC-BY-4.0.txt).
Fonts and installed dependencies retain their upstream licenses.
Font license identifiers are in `configs/runtime/evaluation.yaml`, with the
custom [Liberation Fonts license](licenses/Liberation-Fonts-1.07.4.txt) in `licenses/`.
