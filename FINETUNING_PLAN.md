# Fine-tuning Plan — DeFi Coding Assistant

**Goal:** QLoRA fine-tune of `Qwen/Qwen3.8-27B` into a DeFi coding assistant that knows:
Solidity, Morpho protocol, Hyperliquid (HyperEVM + exchange API), ZKP theory (RareSkills), and my own `liquidation_bot` codebase.

**Infra:** Runpod pod (RTX 6000 Ada 48 GB), 100 GB network volume at `/workspace`.
See `.github/skills/runpod-llm-ops/SKILL.md` for ops runbook (serve, restart, gotchas).

---

## 1. Data sources → `/workspace/datasets/`

| Dir | Content | How to get |
|---|---|---|
| `zkp/` | RareSkills ZK book | `git clone --depth 1 https://github.com/rareskills/zk-book` |
| `solidity/` | OpenZeppelin lib + Solidity docs | clone `OpenZeppelin/openzeppelin-contracts`, `ethereum/solidity` |
| `morpho/` | Morpho Blue protocol | clone `morpho-org/morpho-blue`, `morpho-blue-irm`, `metamorpho`, `morpho-blue-oracles`, `docs` |
| `hyperliquid/` | SDK + docs | clone `hyperliquid-dex/hyperliquid-python-sdk`; scrape HyperEVM docs (gitbook) |
| `liquidation_bot/` | my own repo | `git clone` my private repo (or upload) |

## 2. Data pipeline → JSONL

One mixed dataset (recommended over separate adapters — domains overlap: a liquidation bot on HyperEVM that reads Morpho-style markets).

For each source, generate instruction/response pairs:
- **Docs/markdown** → Q&A pairs (self-instruct: the pod's own running model generates questions per chunk, answers them with the chunk as context)
- **Code (.sol/.py)** → tasks: "explain this function", "complete this function", "write a test for X", "what does this precompile call do"
- **liquidation_bot** → "where is the liquidation trigger computed", "add a safety check to X", "explain the architecture" — pairs grounded in MY code so the model learns my conventions

Output format: JSONL, one per line:
```json
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```
Target: 3–10K pairs total. Destination: `/workspace/datasets/train.jsonl`

⚠️ Watch for: garbage pairs (dedupe, filter too-short answers), secrets in my repo (`.env`, private keys — scrub before training), license/copyright (private use only, don't share the model).

## 3. Training (QLoRA via Unsloth)

- Base: `Qwen/Qwen3.8-27B` bf16 (already on volume), loaded 4-bit in memory
- LoRA: r=16, alpha=32, target all linear modules
- seq len 4096, gradient checkpointing, batch 1 + grad accum 8
- ~2 epochs, lr 2e-4, cosine
- Checkpoints → `/workspace/output/`, `save_total_limit=3`
- Script: `train.py` (write it tomorrow; verify `datasets` version accepts huggingface-hub 2.x first — see requirements-pod.txt note)

Smoke test first: 50 examples, ~20 steps, confirm loss decreases and VRAM < 48 GB.

## 4. Serve the result

```bash
vllm serve Qwen/Qwen3.8-27B-FP8 --port 8000 --max-model-len 131072 \
  --gpu-memory-utilization 0.92 --max-num-seqs 200 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --enable-lora --lora-modules defi=/workspace/output/final
```
Then select model `defi` in Cline.

## 5. Evaluate

Before/after comparison on fixed prompts:
- "Explain how Morpho Blue's liquidation incentive works"
- "Write a HyperEVM contract that reads mark price via precompile"
- "In my liquidation_bot, where would I add a cooldown between liquidations?"

---

## Prep checklist (done tonight)

- [ ] `cp ~/.ssh/authorized_keys /workspace/authorized_keys` (on pod)
- [ ] Copy updated `serve.sh` + `requirements-pod.txt` to `/workspace`
- [ ] Clone all repos above into `/workspace/datasets/`
- [ ] Upload/clone `liquidation_bot` into `/workspace/datasets/liquidation_bot`
- [ ] Scrub secrets from liquidation_bot copy (`.env`, keys, API secrets)
- [ ] Update `commands.txt` with current pod ID
