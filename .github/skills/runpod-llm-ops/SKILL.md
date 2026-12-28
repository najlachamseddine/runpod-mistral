---
name: runpod-llm-ops
description: 'Operate the Runpod GPU pod for the Qwen3.8-27B coding assistant: start/stop pod, verify network volume, serve with vLLM, connect from VS Code via SSH tunnel, recover after pod stop/migration, prepare QLoRA fine-tuning. Use when: runpod, pod, network volume, vllm, serve model, fine-tune, Qwen, SSH tunnel, Cline, Claude Code, GPU availability, migration.'
---

# Runpod LLM Ops

Operational runbook for the self-hosted Qwen3.8-27B coding assistant on Runpod.

## Infrastructure Facts

| Item | Value |
|---|---|
| Pod | `pxgitkbm7j80oy` (`woujoud-migration`) — pod ID/host CHANGE on migration, re-query |
| GPU | 1× NVIDIA RTX 6000 Ada (48 GB), $1.09/hr |
| Data center | `US-WA-1` (volume is DC-locked; pod must be in same DC) |
| Network volume | `3ors2px1f5` (`delightful_lavender_koala`), 100 GB, mounted at `/workspace` |
| Models on volume | `Qwen/Qwen3.8-27B` (bf16, ~52 GB, for QLoRA training) + `Qwen/Qwen3.8-27B-FP8` (~28 GB, for serving) |
| API key | in `.env` (`RUNPOD_API_KEY`) — `export $(grep -v '^#' .env \| xargs)` |
| SSH key | `id_ed25519_runpod` (registered in Runpod console) |

## Pod Management

```bash
# list pods
runpodctl pod list

# get pod details (datacenter, host, volume attachment) — GraphQL (runpodctl hides these)
curl -s "https://api.runpod.io/graphql?api_key=$RUNPOD_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"query":"query { pod(input: {podId: \"<POD_ID>\"}) { id desiredStatus networkVolumeId machine { dataCenterId podHostId } } }"}'
```

- SSH user string = `machine.podHostId` → `ssh <podHostId>@ssh.runpod.io -i id_ed25519_runpod`
- Stop pod when idle (GPU bills $1.09/hr; volume keeps billing ~$9/mo but preserves data)
- If GPU unavailable at start: choose **migration** (volume follows within same DC). Never CPU-only. Pod ID changes → re-query with the GraphQL command above.
- Stopping/restarting loses all pip packages (container disk is ephemeral). Models persist on the volume.

## Serve the Model (on the pod)

vLLM serving requires the **FP8** variant — bf16 (54 GB) OOMs the 48 GB GPU.

**One-command start** (handles reinstall, HF cache, tmux, health check — safe after restart/migration):

```bash
bash <skill_folder>/scripts/serve.sh            # full setup + serve
bash <skill_folder>/scripts/serve.sh --skip-install   # packages already present
```

The pinned environment lives in `requirements-pod.txt` at the repo root (verified working 2026-12-27, serving + training compatible). Copy it and `serve.sh` to `/workspace/` once per pod lifetime so they survive restarts.

Manual equivalent:

```bash
pip install --ignore-installed PyJWT -r requirements-pod.txt
# if inductor "duplicate template name" error (stale files from a botched install):
pip uninstall -y torch triton && pip cache purge && pip install --no-cache-dir "torch==2.14.0" "triton==3.8.0"

export HF_HOME=/workspace/.cache/huggingface

tmux new -s vllm
vllm serve Qwen/Qwen3.8-27B-FP8 \
  --port 8000 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 200 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder
```

Wait for `Application startup complete.` Then test:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3.8-27B-FP8", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100}'
```

## Known Gotchas (learned the hard way)

1. **bf16 OOM**: 27B at bf16 ≈ 54 GB > 48 GB VRAM → always serve the FP8 variant.
2. **Mamba cache limit**: Qwen3.8 is a hybrid DeltaNet model; vLLM default `--max-num-seqs 256` exceeds available Mamba cache blocks → must pass `--max-num-seqs 200` or lower.
3. **PyJWT**: Debian-installed, pip can't uninstall → always `--ignore-installed PyJWT`.
4. **Dependency pins**: full pinned set in `requirements-pod.txt`. vLLM pulls `transformers 5.27.x` which breaks Unsloth (needs `<=5.18.0`) and `huggingface-hub 1.x` breaks vLLM (needs `>=2.4`). **Never float torch** — the "duplicate template name" inductor crash is caused by *stale files from a botched/partial torch install*, not just the version; fix = `pip uninstall -y torch triton && pip cache purge && pip install --no-cache-dir torch==2.14.0 triton==3.8.0`.
5. **torchaudio conflict**: harmless for text workloads; ignore or `pip uninstall -y torchaudio`.
6. **HF cache**: must set `HF_HOME=/workspace/.cache/huggingface` or downloads land on the ephemeral container disk.
7. **Downloads**: use `hf download <repo>` — resumable, ~1.7 GB/s in DC. Use tmux for long operations.
8. **Pod migration**: pod ID and podHostId change; `runpodctl pod list` + GraphQL to get new values; volume attachment survives; pip packages do not. Direct IP/port also change.
9. **No tunnels through proxy**: `ssh -L` via `ssh.runpod.io` fails ("channel open failed: unsupported channel type"). Use direct IP + public SSH port for tunnels (see Connect from Local Machine).
10. **Migration loses authorized_keys**: after pod migration, direct-IP SSH may prompt for a password (key not injected). Fix via console Web Terminal: `mkdir -p ~/.ssh && echo "<pubkey>" >> ~/.ssh/authorized_keys && chmod 700 ~/.ssh && chmod 600 ~/.ssh/authorized_keys`. **Permanent fix**: `cp ~/.ssh/authorized_keys /workspace/authorized_keys` once — `serve.sh` auto-restores it on every pod start.
11. **Cline config**: Base URL must be `http://localhost:8000/v1` (with `/v1`, no trailing slash); API key cannot be blank or `EMPTY` — use any string e.g. `sk-local`; model ID is case-sensitive, must exactly match `Qwen/Qwen3.8-27B-FP8`.

## Connect from Local Machine

⚠️ **Runpod's SSH proxy (`ssh.runpod.io`) blocks `-L` port forwarding** ("channel open failed"). You MUST use the pod's **direct IP + public SSH port** for tunnels.

Get current IP/port (changes on restart/migration):

```bash
curl -s "https://api.runpod.io/graphql?api_key=$RUNPOD_API_KEY" -H 'Content-Type: application/json' \
  -d '{"query":"query { pod(input: {podId: \"<POD_ID>\"}) { runtime { ports { ip isIpPublic privatePort publicPort type } } } }"}'
# → use the entry with isIpPublic=true, privatePort=22
```

```bash
# 1. tunnel (keep running) — root@<public_ip> -p <publicPort>
ssh -L 8000:localhost:8000 root@<PUBLIC_IP> -p <PUBLIC_PORT> -i id_ed25519_runpod

# 2. verify
curl http://localhost:8000/v1/models
```

**VS Code via Cline** (OpenAI-compatible, no proxy needed):
- API Provider: OpenAI Compatible
- Base URL: `http://localhost:8000/v1`
- API Key: `EMPTY`
- Model: `Qwen/Qwen3.8-27B-FP8`

**Claude Code** (needs Anthropic-format adapter):
```bash
pip install "litellm[proxy]"
litellm --model openai/Qwen/Qwen3.8-27B-FP8 --api_base http://localhost:8000/v1 --api_key EMPTY --port 4000

export ANTHROPIC_BASE_URL=http://localhost:4000
export ANTHROPIC_API_KEY=EMPTY
export ANTHROPIC_MODEL=Qwen/Qwen3.8-27B-FP8
claude
```

## Fine-Tuning (QLoRA) — Planned

- Train from the **bf16** model (`Qwen/Qwen3.8-27B` on volume), NOT the FP8 — Unsloth quantizes to 4-bit in memory.
- Unsloth QLoRA on 48 GB: feasible (4-bit weights ~16 GB + adapters + activations at seq 4096 ≈ 35–40 GB VRAM).
- Adapter checkpoints (~100–500 MB each) go to `/workspace/output/` with `save_total_limit=3`.
- Qwen3.8 hybrid architecture support in Unsloth is new — if it fails, fall back to vanilla TRL+PEFT with smaller seq len.
- After training, serve adapter: `vllm serve Qwen/Qwen3.8-27B-FP8 --enable-lora --lora-modules my-adapter=/workspace/output/<adapter>` (note: serve LoRA on bf16 base may OOM; may need merged FP8 or quantized merge).
- `datasets` 4.8.5 pins `huggingface-hub<2.0` — conflicts with vLLM's hub>=2.4; resolve at training time (upgrade datasets or separate venv).

## Dataset (To Be Defined)

User will provide training data for the coding assistant. Target format: JSONL with instruction/response (or chat messages) pairs under `/workspace/datasets/`.
