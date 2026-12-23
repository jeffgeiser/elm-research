# Fine-Tuning Methodology — Account Intelligence ELM

> **Purpose of this document.** A complete, self-contained handoff of how we
> fine-tune a small Expert Language Model (ELM) for the account-intelligence
> task, written so another engineer or model can reconstruct, run, or extend
> the training pipeline. It captures the *why* behind each choice, the exact
> configuration, the data flow, the eval harness, and the failure modes we
> already hit and fixed. Read the "Known issues & open decisions" section
> before building on this.
>
> **State as of 2026-10-09 (last commit).** Read this first; sections below are
> annotated where they differ from the original plan.
> - **Input framing (§9.1) is resolved in code:** Path B (source bundle → brief)
>   is implemented and is the generator default. Legacy Path A data is still in
>   the dataset.
> - **Constrained decoding (§9.2) is implemented** (`constrained.py`, on by
>   default in `infer_eval.py`).
> - **The code still trains `Qwen2.5-7B-Instruct`.** The Qwen3-14B plan (§1, §13)
>   is a design intent, not done. Treat §1 and §13 as the *option under
>   consideration*, not the current state.
> - **No eval results are recorded in the repo** (run outputs are gitignored).
>   Whether Path B + Outlines clears the 95% schema gate is unknown from the
>   repo alone.

---

## 1. Thesis and goal

**ELMs > LLMs for narrow enterprise tasks.** A small model fine-tuned on
the right data should beat a frontier general model *prompted at runtime* on a
narrow, schema-bound synthesis task — faster, cheaper, privately hosted, with
better schema adherence.

**Target product:** `account-intelligence-v1` — a model that synthesizes
account data into structured JSON "briefs" across six enterprise surfaces.

> **Two deployment targets exist and the choice is open.** The code and
> `train/export_gguf.sh` still build the original **7B → Q4_K_M GGUF for 16GB
> Apple Silicon** release. The profile below (Qwen3-14B, vLLM FP8, private
> enterprise) was proposed in 2026-06 as a replacement but has not been
> implemented. Decide after the Path B eval numbers (§12).

**Proposed deployment profile (2026-06 — would supersede the 16GB edge target if adopted):**
- **Private enterprise deployment**, served on **vLLM** (FP8).
- **~64 GB VRAM** available on the serving host — no longer 16GB-constrained.
- **Low latency is the priority**; concurrency is low (**2–3 typical, <10**).
- Because the workload is **long structured outputs (3k–8k JSON tokens) over
  long inputs (~13k tokens)**, latency is dominated by per-token decode +
  prefill → driven by **active parameters**, not total size.
- **Chosen base: `Qwen3-14B-Instruct` (dense)**, thinking-mode **off**. Best
  accuracy/latency balance for low concurrency; fine-tunes reliably on the
  small dataset; FP8 (~14GB) leaves large KV headroom in 64GB. See §4/§7.1.
- **MoE was considered and rejected:** its benefit (quality-per-active-param at
  concurrency) is moot at 2–3 sessions, and MoE LoRA is less sample-efficient
  on a ~520-example set + tooling-finicky — likely *costs* trained accuracy
  here, not gains it.
- **Qwen3-32B reserved as teacher/judge** (generate + score data), distilled to
  the 14B that ships.

**The six surfaces** (each has its own expected section set — see the schema):
`meeting_prep`, `qbr`, `handoff`, `renewal_alert`, `onboarding`, `escalation`.

**Success bar:** schema adherence ≥ 95% (the floor gate), then low
hallucination, good section coverage, sourced claims. See §6.

---

## 2. The methodology in one paragraph

Lock the output contract first (a strict JSON Schema). Build a handful of gold
examples by hand. Use a frontier model (Claude) as a teacher to generate
synthetic input/output pairs at scale that cover the full distribution of
account shapes, data-sparsity levels, and edge cases. Freeze a held-out eval
split. QLoRA-fine-tune a small dense base on the pairs with **completion-only loss**.
Score every checkpoint against locked metrics, with schema adherence as a hard
gate. Guarantee valid JSON at inference with constrained decoding as a safety
net. Then quantize for release.

---

## 3. Hardware & environment (and its sharp edges)

**Training is moving to a bare-metal server (2026-06).** Rounds 1–4 ran on a
DGX Spark, whose constraints (below) forced compromises — most notably an 8192
seq-length cap. The bare-metal target removes those: standard datacenter GPU
with **working flash attention**, no unified-memory OOM, so we train at **full
sequence length** (16K+, covering the max ~13.4k-token records) and faster.

### Prior box (DGX Spark) — what it forced, kept here as a cautionary record
| Component | Value | Notes |
|---|---|---|
| Box | NVIDIA **DGX Spark**, GB10 Grace-Blackwell | **Unified memory** — GPU shares system RAM |
| Memory | **121 GB** unified | `nvidia-smi --query-gpu=memory.*` returns **N/A**; use `free -h` instead |
| CUDA capability | **12.1** (Blackwell) | Newer than that PyTorch build officially supports (max 12.0) — warns but runs |
| Torch / CUDA | torch 2.10.0+cu128, CUDA toolkit 12.8 | From the `pytorch-cu128` index (see `pyproject.toml`) |
| Key libs | unsloth 2026.5.7, transformers 5.5.0, trl 0.24.0, peft, bitsandbytes, accelerate | Pinned in `pyproject.toml` |
| Package manager | **uv** | Always run via `uv run python …` so the `.venv` is active |
| Data-gen box | Apple M4 Mac Mini, 16GB | Runs `generate.py` (Claude API), not training |

### Sharp edges that shaped the design (Spark-specific — should NOT recur on bare metal)
- **Flash Attention 2 did not work on the GB10** in that build. Unsloth fell
  back (`FA [Xformers = None. FA2 = False]`) to **eager / naive O(n²)
  attention** → quadratic attention cost made long contexts brutally slow and
  drove the 8192 cap. *Note: vLLM served Qwen on the same GB10 fine with
  `--attention-backend FLASHINFER` — so a working Blackwell kernel exists; the
  gap was in the Unsloth/training stack.* On bare metal with FA2, train long.
- **Unified memory** meant "VRAM" and system RAM were one pool; a co-resident
  vLLM server + training run exceeded it and hard-crashed the box ("round 4
  OOM"). Standard discrete-GPU VRAM removes this failure mode.
- **No co-tenancy assumption.** Training assumed sole-tenant use of the GPU.

---

## 4. The stack

- **Base model (current):** `unsloth/Qwen2.5-7B-Instruct-bnb-4bit`
  (`BASE_MODEL` in `train/train_lora.py`; `infer_eval.py` defaults to
  `Qwen/Qwen2.5-7B-Instruct`, `export_gguf.sh` merges into the same).
- **Base model (proposed):** `Qwen3-14B` (dense), thinking-mode off, per the §1
  profile. Not yet adopted; see §13 for the migration.
- **Method:** QLoRA (4-bit frozen base + trainable LoRA adapters) via **Unsloth**
  `FastLanguageModel` for the patched kernels + memory savings. (With more VRAM
  on bare metal, full bf16 LoRA or a higher-rank adapter is also on the table.)
- **Trainer:** TRL **`SFTTrainer`** with **`SFTConfig`** (not bare
  `TrainingArguments` — see the gotcha in §7).
- **Chat template:** Qwen3 ChatML (`<|im_start|>role\n…<|im_end|>`). Same
  family as Qwen2.5, but **re-verify the collator token IDs** (§13).

---

## 5. Data pipeline

```
schemas/account-intelligence/schema.json   # THE contract (strict)
prompts/account-intelligence/              # generator system + user prompts
generate.py                                # Claude teacher → synthetic examples
datasets/account-intelligence/             # example-NNN.json (~572 Path A + Path B additions)
  └─ eval_split.txt                        # held-out IDs (110: 50 path-a + 60 path-b)
train/format_jsonl.py                      # examples → train.jsonl / eval.jsonl
train/data/{train.jsonl, eval.jsonl}       # chat-format training records
```

Prompts live in `prompts/account-intelligence/`: `system-prompt.md` (Path A
generator), `source-bundle-generator.md` (Path B call 1), and
`inference-system-prompt.md` (the production prompt Path B trains with).

### 5.1 Schema-first (`schema.json`)
- The schema is the **product spec**. It defines every field, type, and
  optionality before any data is generated.
- It is **strict**: `additionalProperties: false` at the object levels. Any
  field the model emits that isn't in the schema → **schema-invalid**. (This is
  deliberate and is what makes M1 meaningful — but it also means the model must
  learn *exact* section membership; see the cross-section-leak failure in §9.)
- Each surface has an expected set of sections (encoded in `eval.py`
  `SURFACE_SECTIONS`). Claim-bearing sections carry a `sources[]` array per
  item (encoded in `eval.py` `CLAIM_PATHS`).

### 5.2 Synthetic generation (`generate.py`)
- Claude is the **teacher model**, called through an OpenAI-compatible
  interface (`GATEWAY_API_KEY` / `GATEWAY_BASE_URL`; falls back to
  `ANTHROPIC_API_KEY`, used directly when the base URL is `api.anthropic.com`).
  Default model `claude-sonnet-4-5-20250929`.
- **`--mode path-b` (default):** two calls per example. Call 1 generates a
  realistic **source bundle** from the knobs (`surface`, `account_shape`,
  `edge_cases`, `source_mix`) using `source-bundle-generator.md`. Call 2
  generates the **brief** from that bundle, given the schema, with the full
  `max_tokens` budget (24000) and truncation detection/correction. Up to 8
  validation retries.
- **`--mode path-a` (legacy):** one call, knobs -> brief only, using
  `system-prompt.md`. Produced the original ~572 examples.
- Output is JSON-validated against the schema with a retry loop; there is a
  cost cap (`--cost-cap`) and a `--dry-run`.
- Each generated `example-NNN.json` carries a top-level **`_meta`** block:
  generator bookkeeping (`synthetic: true`, `shape_constraints`,
  `edge_cases_included`, `surface`, ...). **`_meta` is annotation, not contract.**
  Path B examples additionally carry `source_bundle` and nest the output under
  `brief`.

### 5.3 Formatting to training records (`format_jsonl.py`)
For each example, `build_record` produces a 3-message chat record. It branches
on whether the example has a `source_bundle`:

**Path B (examples with `source_bundle`):**
- **system** = `inference-system-prompt.md`, the short production prompt, which
  lists the allowed enum values.
- **user** = the source bundle.
- **assistant** = the brief as JSON, `_meta` stripped.

**Path A (legacy, no `source_bundle`):**
- **system** = the generator's system prompt (verbatim, ~25KB).
- **user** = `reconstruct_user_prompt(meta, surface)`, the knob-based request.
- **assistant** = the brief as JSON, `_meta` stripped.

Records whose ID is in `eval_split.txt` go to `eval.jsonl`; the rest to
`train.jsonl`. The split is now **110 held-out IDs** (50 Path A + 60 Path B,
stratified by surface and shape, seed 42). `--path-b-only` drops all legacy
Path A records from both outputs.

> Path A records teach the model to impersonate the data generator (section
> 9.1). They remain in the dataset by default. Use `--path-b-only` for a
> production-faithful run; whether to keep them in the mix is an open question.

---

## 6. Eval harness (`eval.py`) — eight metrics, schema is the gate

`eval.py` **scores** a directory of pre-generated prediction files
(`<eval_id>.json`) against the held-out split. It does **not** run the model —
generation is a separate step (see §8). Run with `uv run python eval.py
--model <dir>` (or `--gold` to score the gold set as a Claude baseline).

| # | Metric | v0.1 gate | Automated? | Notes |
|---|---|---|---|---|
| M1 | **Schema adherence** | **≥ 95% (FLOOR)** | ✅ | jsonschema Draft2020-12. Hard gate — report nothing else until cleared |
| M2 | Hallucination rate | product-story metric | ❌ | needs the input source data |
| M3 | Section coverage | ≥ 90% | ✅ | populated-or-declared-empty over the surface's relevant sections |
| M4 | Empty-sections accuracy | secondary | ❌ | needs input source data |
| M5 | Source attribution rate | ≥ 80% | ✅ | fraction of claim items carrying a non-empty `sources[]` |
| M6 | Confidence calibration | secondary | ❌ | derived from M2 |
| M7 | Latency | secondary | ❌ | measured at inference time |
| M8 | Style | secondary | ❌ | manual review |

The report card breaks down per-surface and overall, and lists schema-failure
details. Full metric spec: `docs/account-intelligence/evaluation.md`.

---

## 7. Training script (`train/train_lora.py`)

Run via `train/run.sh <run-name> [extra args…]` (wraps it in tmux + a log file
so it survives SSH drops; forwards extra args to the script).

### 7.1 Hyperparameters (locked in-file, versioned with the run)
> Values below match `train/train_lora.py` as committed. Lines marked
> `# PROPOSED` are what the Qwen3-14B plan (§13) would change; they are **not**
> in the code.
```
BASE_MODEL        = unsloth/Qwen2.5-7B-Instruct-bnb-4bit   # PROPOSED: Qwen/Qwen3-14B
MAX_SEQ_LENGTH    = 16384                   # restored from 8192 (Spark cap) for sole-tenant runs
LORA_RANK         = 16
LORA_ALPHA        = 32
LORA_DROPOUT      = 0.0           # Unsloth-recommended for speed
TARGET_MODULES    = q,k,v,o,gate,up,down  (all attention + MLP projections)
LEARNING_RATE     = 1e-4          # dropped from 2e-4 after round 1 over-memorized
PER_DEVICE_BATCH  = 1
GRAD_ACCUM_STEPS  = 16            # effective batch = 16
NUM_EPOCHS        = 2             # was 1; warmup/step counts below are from the 1-epoch era
WARMUP_STEPS      = 5
WEIGHT_DECAY      = 0.01
LR_SCHEDULER      = cosine
OPTIM             = adamw_8bit
PRECISION         = bf16
SAVE_STEPS = 10 ; LOGGING_STEPS = 1 ; eval_strategy = "no"   # in-loop eval removed
```

### 7.2 Completion-only loss (the `CompletionOnlyCollator`)
Loss must be computed **only on the assistant turn**, not the prompt. Without
this, the model learns to regurgitate the (huge) system prompt and collapses
into repetition (observed in round 1).

Implementation detail that matters: the collator masks the prefix using
**Qwen special token IDs directly** (`<|im_start|>` id + the BPE pieces of
`"assistant"` + the following newline), **not** by string-matching a rendered
template. Rationale: the BPE tokenization of a standalone template string can
differ from how those tokens appear mid-sequence after `apply_chat_template`,
which silently broke masking before. **On the Qwen2.5→Qwen3 move, re-verify
these IDs** — the collator's init self-test will fail loudly if they drifted
(see §13).

The collator **self-tests on init** against a synthetic chat sequence and
**refuses to construct** if masking would mask everything or nothing — this is
a guardrail against the round-2 failure (`train_loss=0` because everything was
masked). It also dumps the first real batch once for inspection.

### 7.3 The `SFTConfig` gotcha (do not regress this)
`max_seq_length` **must** be passed via `SFTConfig`, not to `SFTTrainer` or
`TrainingArguments`. In TRL 0.20+, a `max_seq_length` passed elsewhere is
**silently ignored** and defaults to ~1024, truncating every long record. This
cost us "round 3" (everything quietly truncated to 1024). `dataset_text_field`
is `"text"` (we pre-apply the chat template into a `text` column because
auto-detection from `messages` is unreliable across TRL/Unsloth versions);
`packing=False`.

### 7.4 Sequence length — 16384 on bare metal (was 8192 on the Spark)
The dataset has records up to ~13.4K tokens (p95 ~12K), so seq_len must reach
**16384** to avoid truncating the longest targets. On the DGX Spark this was
**impossible in practice**: with no working flash attention (§3), 16384 made
attention quadratically slow, so rounds 1–4 ran at **8192** and *truncated* the
longest records — and because this is completion-only training with the JSON at
the *end*, that cut off part of the target for the biggest accounts (a real
quality cost we knowingly accepted).

**On bare metal with FA2 this compromise goes away — train at 16384.** Qwen3's
native context (32K, 128K w/ YaRN) covers it comfortably, and FA2 keeps
attention tractable. Re-check VRAM at 14B + 16384: gradient checkpointing on,
start `PER_DEVICE_BATCH=1`/`GRAD_ACCUM=16`, raise batch if headroom allows.

### 7.5 Callbacks
- **`VramLogCallback`** — logs peak alloc/reserved/free every N steps to
  `vram.log`. (Confirms headroom; we run at ~11.6GB peak.)
- **`SanityCheckCallback`** — on each save, generates output for **exactly 3**
  eval examples into `<checkpoint>/sanity_outputs/` (`max_new_tokens=512`, so
  these are prefixes, not full briefs). **No scoring, no parsing,
  no eval.py.** Just a "model isn't broken" smoke test (minutes, not hours).
  - *This replaced a `PostCheckpointEvalCallback` that ran full generation on
    all 50 eval examples at every checkpoint and wedged training for 8+ hours.*
    **Do not put heavy generation/eval inside the training loop.** Full eval is
    a separate manual step after training.

### 7.6 Resume
Resume support is `--resume-from-checkpoint <dir>`, routed to
`trainer.train(resume_from_checkpoint=…)`. **Note:** the
`resume_from_checkpoint` field on `SFTConfig`/`TrainingArguments` is **not read
by the Trainer** (HF docs: "not directly used by Trainer") — it only works when
passed to `train()`. The checkpoint dir must contain optimizer/scheduler/
`trainer_state.json`, not just the adapter, or step state won't restore.

### 7.7 GPU preflight
`preflight_gpu_check` refuses to start unless ≥60GB is free (via
`torch.cuda.mem_get_info`, which *does* work on unified memory even though the
nvidia-smi CSV query returns N/A). `--force` overrides — don't, it's what the
OOM crash was about. **The 60GB threshold was sized for the Spark's 121GB
unified pool with a co-resident vLLM risk; retune it for the bare-metal GPU**
(on a dedicated training box the contention that motivated it shouldn't exist).

---

## 8. Inference for eval (`infer_eval.py`)

Because generation was deliberately removed from the training loop (§7.5),
there is a standalone script to produce predictions for the held-out set. It
has three mutually exclusive sources:

```bash
# Fine-tuned adapter (Unsloth resolves base + adapter from adapter_config)
uv run python infer_eval.py --adapter train/runs/<run>/final \
    --out train/runs/<run>/eval_outputs [--limit N]

# Untuned base model — the before-fine-tuning baseline (plain transformers,
# CUDA or Apple MPS, no Unsloth)
uv run python infer_eval.py --no-adapter --out train/runs/baseline/eval_outputs

# Quantized GGUF through a local llama.cpp llama-server (needs it on PATH)
uv run python infer_eval.py --gguf <file>.Q4_K_M.gguf --out train/runs/gguf_eval

uv run python eval.py --model <out dir>
```

Generation is **schema-constrained by default**: `constrained.py` builds an
Outlines generator from `schema.json` (minus `_meta`), so every token keeps the
output on a schema-valid path. `--gguf` applies the same cleaned schema via
llama.cpp's JSON-schema grammar. `--unconstrained` reproduces the free-running
`generate()` baseline. Limits of constraining: `uniqueItems` isn't expressible
(arrays are length-capped and deduped after parsing), property order is fixed to
`schema.json`'s order, and a generation cut off at `--max-new-tokens` is still a
truncated, unparseable prefix.

> ⚠️ `--max-seq-length` defaults to **8192** in `infer_eval.py` while training
> now runs at 16384. Pass `--max-seq-length 16384` for long records, or inputs
> will be truncated differently than in training.

It writes `<id>.raw.txt` (always) and `<id>.json` (if parseable). Key
robustness details learned the hard way:
- **Greedy decoding degenerates** into repetition loops (`"0000…"`,
  `"sf_activity"…`). Mitigated with `--repetition-penalty` (default 1.15).
- **The model appends a trailing `{"_meta": …}` object**, so a naive
  `json.loads` of the whole string dies with "Extra data". We use
  `JSONDecoder().raw_decode` to take the **first** JSON object, tolerating
  trailing junk and leading prose / ```json fences.
- `--limit N` does a quick subset read (schema signal in ~15 min) before
  committing to the full 50.

---

## 9. Known issues & open decisions (READ BEFORE EXTENDING)

### 9.1 The model is a clone of the *generator*, not an inference model — Path B implemented, results not yet recorded
**Status:** Path B (below) is built: `generate.py --mode path-b` is the default,
`format_jsonl.py` pairs source bundle → brief with `inference-system-prompt.md`,
and the eval split includes 60 Path B holdouts. Legacy Path A records are still
in the default training mix. **Open:** run a Path B (ideally `--path-b-only`)
round and record whether invented accounts and generator-vocabulary leakage are
actually gone. The rest of this section is the original problem statement.

Training pairs for Path A are
`(generator system prompt + generation knobs) → brief`. There is **no real
account-data input** in the training records — the synthetic generator invented
the account *and* its evidence from knobs in one shot, so the only "input" is
the knobs. Consequences observed in eval:
- The model **invents accounts** from knobs (same fake names recur under greedy
  decoding because there's no account in the 200-char user prompt).
- It **leaks generator vocabulary** (`_meta`, `synthetic`, `shape_constraints`)
  into output even though `_meta` is stripped from targets — because that
  vocabulary lives in the 25KB *system* prompt it sees every example.

**Two paths:**
- **Path A (cheap, closed-loop):** keep the generator-clone framing; lean on
  decoding fixes + constrained decoding (Outlines) to force schema-valid JSON;
  report v0.1 on "reproduce the teacher's brief from knobs."
- **Path B (correct for production):** change `generate.py` to emit **both** a
  raw source bundle (the CRM rows, Slack/Teams messages, news, KB snippets) and
  the brief. Then `format_jsonl.py` pairs **`source bundle → brief`** with a
  production *inference* system prompt (not the generator prompt). This is what
  makes the model usable on live accounts. Requires regen + reformat + retrain.

The README's production vision ("synthesize Salesforce/Slack/Confluence into
briefs") requires **Path B**. Decision made: Path B is the default.

### 9.2 Strict schema + cross-section leaks — constrained decoding implemented
With `additionalProperties: false`, the model fails M1 if it places a *valid*
field in the *wrong* section (observed: `open_in_meeting`/`watch_for` leaking
from `must_address` items into `pipeline` items). `constrained.py` now masks
tokens to the schema via Outlines, and `infer_eval.py` uses it by default.
**Open:** measure constrained vs. `--unconstrained` M1, and watch for a side
effect: key order is fixed to `schema.json`'s `properties` order, so a section
can't be emitted "late".

### 9.3 Truncation at 8192 — training side fixed; inference default still 8192
Training now runs at `MAX_SEQ_LENGTH = 16384` (`train_lora.py`), which covers the
longest ~13.4k-token records. Note `infer_eval.py --max-seq-length` still
defaults to 8192; pass 16384 explicitly (§8). Whether the original FA2 problem
is gone depends on the training box, which the repo doesn't record.

### 9.4 Output length / termination
Long surfaces (escalation, meeting_prep) produce very large briefs that can hit
the token cap or fail to terminate cleanly. Repetition penalty helps. Outlines
does **not** fix this: a generation cut off at `--max-new-tokens` is still a
truncated, unparseable prefix, so callers must handle parse failures (the retry
middleware that would do so is not built).

---

## 10. Run history (what each round taught us)

| Round | Symptom | Root cause / fix |
|---|---|---|
| 1 | Model regurgitated the prompt, repetition loops | LR too high (2e-4) **and** no completion masking → loss on prompt. Fix: completion-only collator + LR 1e-4 |
| 2 | `train_loss = 0` | Collator masked **everything** (string-template token mismatch). Fix: rewrite collator to use Qwen2.5 token IDs + self-test guard |
| 3 | Quietly truncated to 1024 | `max_seq_length` passed to the wrong place; ignored. Fix: pass via **`SFTConfig`** |
| 4 | OOM hard-crash; then 8h-per-checkpoint stall | vLLM co-resident in unified memory (added preflight); eval callback ran full 50-example generation inline (replaced with 3-example SanityCheck); seq 16384 too slow on eager attention (dropped to 8192) |
| (post-4 eval) | parse rate 1/8 | trailing `_meta` object + greedy repetition (fixed in `infer_eval.py`); + the §9.1 framing issue (addressed by Path B, results not yet recorded) |
| 5+ | not recorded | Later rounds (the GGUF export script cites `round10`) happened on Qwen2.5-7B at 16384 seq / 2 epochs, but run logs and eval scores are gitignored (`train/runs/`) and not in the repo. **Fill this table in from the training box.** |

---

## 11. End-to-end runbook

```bash
# 0. Environment — bare-metal (dedicated GPU): just confirm VRAM is free
nvidia-smi --query-gpu=memory.free --format=csv
#   (Spark-era only: pkill -9 -f vllm + free -h, because vLLM shared the
#    unified-memory pool. Not needed on a dedicated training box.)

# 1. (If data changed) regenerate training records
uv run python train/format_jsonl.py        # → train/data/{train,eval}.jsonl

# 2. Train (tmux-wrapped, survives disconnect)
./train/run.sh round5
#   resume:  ./train/run.sh round5 --resume-from-checkpoint train/runs/<r>/checkpoint-N
tail -f train/runs/round5/train.log
#   healthy log: [preflight] passes ; [collator] self-test OK ; loss descending

# 3. Sanity eyeball (already produced by SanityCheckCallback)
ls train/runs/round5/checkpoint-*/sanity_outputs/

# 4. Full manual eval (generation is OUTSIDE the training loop)
uv run python infer_eval.py --adapter train/runs/round5/final \
    --out train/runs/round5/eval_outputs
uv run python eval.py --model train/runs/round5/eval_outputs
#   M1 (schema) must clear 95% before reporting anything else
```

---

## 12. Roadmap context

- [x] Resolve §9.1 (Path A vs B) — Path B implemented and default
- [ ] Record Path B eval results: base vs. adapter, constrained vs. unconstrained, M1 ≥ 95%
- [x] Outlines constrained decoding (`constrained.py`)
- [ ] Retry middleware (handle truncated/unparseable generations)
- [x] GGUF export (`train/export_gguf.sh`) and `--gguf` eval path
- [ ] Automate M2/M4/M6 (LLM judge over the source bundle)
- [ ] Decide 7B (current) vs. Qwen3-14B, then migrate if needed (see §13)
- [ ] Fine-tune **Qwen3-32B teacher → distill to Qwen3-14B** (the deploy model)
- [ ] Serve on **vLLM at FP8** for private enterprise deployment (~64GB VRAM, low concurrency)
- [ ] Release `account-intelligence-v1` (internal/private; HF optional)

### Accuracy levers, in priority order (don't over-invest in model size)
1. **§9.1 input framing (Path B)** — implemented; the gain is unmeasured until a Path B round is scored.
2. **Outlines constrained decoding** — implemented; should remove the structural failures (field placement, enums, trailing `_meta`). Unmeasured.
3. **More/cleaner data** — ~520 examples is thin.
4. **Base upgrade (Qwen2.5-7B → Qwen3-14B)** — real but smallest marginal gain.

---

## 13. Migration: Qwen2.5-7B → Qwen3-14B (bare metal) — NOT STARTED

> None of the steps below are done: `train_lora.py` still uses Qwen2.5-7B.
> `pyproject.toml` already splits Linux/CUDA training deps from cross-platform
> inference deps, and `torchvision` is pinned to the cu128 index on Linux.
> Also update `infer_eval.py` (`DEFAULT_BASE_MODEL`) and `train/export_gguf.sh`
> (`BASE_MODEL`, output name `account-intelligence-7b-*`) when switching.

Touchpoints when switching the base model (do these in order; the first run is a
shakedown, not a quality run):

1. **`BASE_MODEL`** in `train/train_lora.py` → `Qwen/Qwen3-14B` (or an Unsloth
   4-bit build if staying on QLoRA). With more VRAM, consider full bf16 LoRA.
2. **`MAX_SEQ_LENGTH`** → `16384` (§7.4). Confirm FA2 is actually active in the
   training stack (the Spark's whole problem was that it wasn't).
3. **Thinking mode OFF.** Qwen3 ships dual-mode reasoning. For structured JSON
   you must disable it (e.g. `enable_thinking=False` in the chat-template call /
   the `/no_think` convention), or the model wraps output in `<think>…</think>`
   and breaks parsing. Verify the rendered `text` column has **no** think block.
4. **`CompletionOnlyCollator` token IDs (§7.2).** Qwen3 is ChatML like Qwen2.5,
   but re-verify `<|im_start|>` id + the BPE pieces of `"assistant"` + newline.
   The collator's init self-test fails loudly if they drifted — trust it.
5. **Re-tune hyperparameters** for 14B: LR may want to drop (larger model),
   re-check warmup vs. total steps if the dataset grows. Treat §7.1 values as
   starting points, not gospel.
6. **`infer_eval.py` / serving:** generation can run via vLLM (FP8) now rather
   than Unsloth in-process; keep `--repetition-penalty` tunable and the
   `raw_decode` salvage. Pair inference with **Outlines** for schema validity.
7. **Update `pyproject.toml`** for the bare-metal CUDA/driver (the `cu128`
   pin + `pytorch-cu128` index were Spark-specific).
8. **Sanity first.** Run a tiny shakedown (few steps, `--limit` eval) to confirm
   collator masking, thinking-off, and seq length before a full run.
```
