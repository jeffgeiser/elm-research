# ELM Research

> ELMs (Expert Language Models) > LLMs for narrow enterprise tasks.

This repo documents my ongoing work building and releasing small, specialized models fine-tuned for specific domains. The thesis: a 4B model trained on the right data beats a 70B general model on a narrow task — and runs locally for free.

## Why ELMs

Most enterprise AI spend goes to frontier API calls for tasks that don't need frontier intelligence. Meeting prep. Account summaries. Structured data extraction. These are synthesis tasks with predictable inputs and outputs. A well-trained small model handles them faster, cheaper, and with better schema adherence than a general model prompted at runtime.

The goal of this repo is to build the methodology for doing that well — dataset design, eval harness, fine-tuning loop, honest release — and document every step publicly.

## Current projects

### Account intelligence (`schemas/account-intelligence/`)

A fine-tuned model that synthesizes Salesforce, Confluence, Slack, and internal APIs into structured JSON account briefs across six enterprise surfaces:

- `meeting_prep` — pre-call brief with must-address items, pipeline, stakeholder map
- `qbr` — quarterly business review pack with trend deltas
- `handoff` — account history and landmines for rep transitions
- `renewal_alert` — risk assessment triggered by approaching renewal date
- `onboarding` — relationship history for new reps
- `escalation` — context pack for CSM during active incidents

**Status (as of the last commit, 2026-10-09):**

- Schema locked at v0.1.0.
- **Data:** ~572 legacy "Path A" examples (brief + generator knobs only) plus newer **Path B** examples that pair a realistic `source_bundle` (CRM rows, activities, cases, Teams messages, news) with the `brief`. Path B is the correct production framing and is now the generator default.
- **Eval split:** 110 held-out IDs (50 Path A + 60 Path B), stratified by surface and account shape (`datasets/account-intelligence/eval_split.txt`).
- **Training:** LoRA on `Qwen2.5-7B-Instruct` (Unsloth + TRL, seq len 16384, 2 epochs). The Qwen3-14B migration described in `docs/account-intelligence/finetuning-methodology.md` §13 has **not** been done yet.
- **Inference:** Outlines schema-constrained decoding is implemented (`constrained.py`); `infer_eval.py` can score the adapter, the untuned base model, or a quantized GGUF.
- **Not yet recorded in this repo:** eval scores for any Path B run (schema adherence vs. the 95% gate, coverage, attribution), and the automated hallucination metric.

**Target release:** `account-intelligence-7b-v1` — Q4_K_M GGUF for 16GB Apple Silicon (`train/export_gguf.sh`), validated against Claude on schema adherence and hallucination rate. A larger private-deployment profile (Qwen3-14B on vLLM FP8, distilled from a 32B teacher) is the alternative under consideration; the choice is open and should follow the Path B eval results.

## Methodology

The approach that makes this work is schema-first design with eval-driven iteration:

1. **Lock the output contract first.** `schema.json` defines every field, type, and optionality before any training data is generated. The schema is the product spec.

2. **Build gold examples by hand.** Before generating synthetic data, build 20-50 examples manually from real data. These become the frozen eval set — every checkpoint is scored against them.

3. **Generate synthetic data at scale.** Claude as teacher model. In Path B it makes two calls per example: first a realistic source bundle, then the brief that summarizes it. This trains the real task (source data → brief) rather than cloning the generator. Examples cover the full distribution of account shapes, data sparsity levels, and edge cases.

4. **Eval-driven training loop.** DeepEval + LLM-as-judge harness scores every checkpoint against 8 locked metrics. Schema adherence is the floor gate (must clear 95% before anything else is reported). Hallucination rate is the product story metric.

5. **Middleware as the safety net.** Outlines constrained decoding (implemented, on by default in `infer_eval.py`) keeps output on a schema-valid path. It cannot guarantee termination, so truncated generations still need handling. The retry middleware is not built yet.

6. **Pick the deploy size from the numbers.** Today's adapter is Qwen2.5-7B. Whether to ship that (Q4_K_M, 16GB) or move to Qwen3-14B distilled from a 32B teacher (vLLM FP8) is open until Path B eval results are in.

## Repo structure

```
schemas/          # Output JSON contracts — the product spec per domain
prompts/          # Generator prompts (Path A system prompt, Path B source-bundle generator) and the production inference system prompt
datasets/         # Generated examples (gitignored — may contain customer data); eval_split.txt is tracked
docs/             # Methodology, eval specs, data audit, findings
generate.py       # Synthetic data generator — OpenAI-compatible gateway or Anthropic, schema validation + retry loop
constrained.py    # Outlines schema-constrained decoding built from schema.json
infer_eval.py     # Generate predictions for the held-out split (adapter, base model, or GGUF)
eval.py           # Score predictions against the locked metrics (M1/M3/M5 automated)
train/            # format_jsonl.py, train_lora.py, run.sh, export_gguf.sh
```

(`models/` for released model cards does not exist yet.)

## Running the generator

```bash
# Install dependencies
uv sync

# Dry run — no API calls
uv run python generate.py --dry-run --surface qbr --count 5

# Generate examples
uv run python generate.py --surface qbr --count 10 --cost-cap 5.00

# All surfaces
uv run python generate.py --surface meeting_prep --count 20
uv run python generate.py --surface handoff --count 10
uv run python generate.py --surface renewal_alert --count 10
uv run python generate.py --surface onboarding --count 10
uv run python generate.py --surface escalation --count 10
```

`--mode path-b` is the default (source bundle + brief); pass `--mode path-a` for the legacy knob-only format.

Set `GATEWAY_API_KEY` (and optionally `GATEWAY_BASE_URL`) in a `.env` file at the repo root. `ANTHROPIC_API_KEY` works as a fallback, and is used directly when the base URL is `api.anthropic.com`.

## Train, evaluate, export

```bash
uv run python train/format_jsonl.py [--path-b-only]   # → train/data/{train,eval}.jsonl
./train/run.sh <run-name>                              # LoRA fine-tune (Linux/CUDA only)

# Predictions for the held-out split, then score
uv run python infer_eval.py --adapter train/runs/<run>/final --out train/runs/<run>/eval_outputs
uv run python infer_eval.py --no-adapter --out train/runs/baseline/eval_outputs   # untuned base
uv run python eval.py --model train/runs/<run>/eval_outputs

# Merge + quantize to Q4_K_M, then eval the GGUF through llama-server
./train/export_gguf.sh <run-name>
uv run python infer_eval.py --gguf <file>.Q4_K_M.gguf --out train/runs/gguf_eval
```

Add `--unconstrained` to `infer_eval.py` to turn off Outlines and get the free-running baseline.

## Eval metrics

Eight metrics with locked thresholds at v0.1 / v0.5 / v1.0. Full spec in `docs/account-intelligence/evaluation.md`.

| Metric | Gate | Why it matters |
|--------|------|----------------|
| Schema adherence | Floor — 95% before others reported | Structural correctness |
| Hallucination rate | Product story metric | Trust |
| Section coverage | Secondary | Completeness |
| Empty sections accuracy | Secondary | Honesty about data gaps |
| Source attribution rate | Secondary | Grounding |
| Action specificity | Secondary | Usefulness |
| Confidence calibration | Secondary | Reliability |
| Surface-section alignment | Secondary | Correctness |

## Hardware

Fine-tuning ran on a DGX Spark (GB10, unified memory) using Unsloth + QLoRA; a move to a bare-metal CUDA box is planned or under way (training deps in `pyproject.toml` are Linux/CUDA-only, `cu128`). Dataset generation and base-model/GGUF inference run on an Apple M4 Mac Mini (16GB). The 7B release target is Q4_K_M GGUF for 16GB deployment.

## Background

I run a production agentic system (Zenlayer Central) that already uses a local Qwen2.5-32B alongside Claude for enterprise synthesis tasks. 22 paired eval runs showed local was faster but Claude was better on quality. This repo is the work to close that gap through fine-tuning.

Related writing:
- [Substack](https://substack.com/@jeffgeiser) — methodology posts, benchmark findings, model releases
- Llama 3.1 8B quantization benchmark — what Q8_0 on 16GB actually does (and why it's not swap)

## Roadmap

- [x] Account intelligence dataset — ~572 Path A examples across 6 surfaces
- [x] Path B data pipeline (source bundle → brief), inference system prompt, Path B eval holdout
- [~] Eval harness — M1/M3/M5 automated in `eval.py`; M2/M4/M6 (hallucination, empty-section accuracy, calibration) need an LLM judge over the source bundle and are not built
- [x] LoRA fine-tune pipeline (Qwen2.5-7B, rounds 1+; completion-only loss, 16K seq)
- [x] Outlines constrained decoding (`constrained.py`)
- [x] GGUF export + `--gguf` eval path
- [ ] Record Path B eval results (base vs. adapter, constrained vs. unconstrained) and check the 95% schema gate
- [ ] Decide 7B vs. Qwen3-14B (+32B teacher) and migrate if needed
- [ ] Retry middleware
- [ ] Release `account-intelligence-7b-v1`
- [ ] Quantization advisor ELM — Apple Silicon scoped v0.1

## License

Apache 2.0
