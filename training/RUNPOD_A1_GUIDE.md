# CyberLLM experiment A1: RunPod guide (macOS, zsh)

A1 continues pretraining the 1B base (`pretrained_1b.pt`) for 100M tokens:

- **next-token objective**: the double label shift is fixed (PR #19), so the
  model must relearn t+1 prediction (it was pretrained on t+2);
- **option A+ tokeniser**: same vocabulary, but newlines, tabs and runs of
  spaces are kept (`tokenizer/variants.py`);
- **2,048-token sequences**: the full context, which the original run never
  trained;
- **data**: 50% Primus-FineWeb, 10% Primus-Seed, 25% FineWeb-Edu (sample-10BT),
  15% codeparrot-clean, with formatting kept. Code is limited to 15% because
  each indentation space is its own token. 2M tokens are held out for
  validation.

One script, `training/a1_runpod.sh`, does everything on the pod. Commands
marked **Mac** run in your terminal; **Pod** runs over SSH. Run each block on
its own.

## Cost and time (estimate)

| Stage | Time |
|---|---|
| Packages, downloads (4.5 GB), tests | about 15 min |
| Shard build (102M tokens, CPU) | about 10–15 min |
| Training, 508 steps | about 4–6 h (the original run did ~7,000 tok/s at 1,024; 2,048 costs ~8% more per token) |
| Evaluation | about 10 min |

On an **A40 on demand** at about US$0.44–0.46/h, expect **US$2.50–3.50**.
Training is capped at 8 h (`A1_MAX_HOURS`), so the worst case is about
9 h, or **about US$4.20**. Check the price on RunPod's pricing page before you
start: it changes. A 100 GB volume left after the run costs extra per month,
so delete the pod and volume once you've copied the results.

## Criteria (fixed before the run)

`scripts/a1_summary.py` checks these at the end:

- **C1** next-token val loss on non-whitespace tokens ≤ 3.0 nats
  (3.0–3.4: borderline, consider extending to ~300M tokens; > 3.4: fail, go to B)
- **C2** val loss on newline/tab/CR tokens ≤ C1's loss
- **C3** `<0x0A>` is the top prediction at ≥ 50% of newlines in the recon fixtures
- **C4** a greedy nmap continuation emits at least 2 newlines

## 1. Before you start (browser, once)

- Make sure your Hugging Face account has accepted the terms of
  `trendmicro-ailab/Primus-FineWeb` and `trendmicro-ailab/Primus-Seed`
  (you did this for the original run).
- Have a `read` token ready (Settings → Access Tokens). Add `write` scope
  only if you want the script to upload results as a Hugging Face PR.
- Your Mac's SSH public key must be in RunPod → Settings → SSH Public Keys.
  Show it with:

```bash
cat ~/.ssh/id_ed25519.pub
```

## 2. Create the pod (RunPod web)

- GPU: **A40 48 GB**, **On-Demand**.
- Template: **RunPod PyTorch 2.x**.
- **Volume disk 100 GB** at `/workspace`; container disk 30 GB.
- Start it, then open Connect → "SSH over exposed TCP" and note the IP and port.

## 3. Connect (Mac)

```bash
ssh root@POD_IP -p POD_PORT -i ~/.ssh/id_ed25519
```

## 4. Get the code (Pod)

```bash
cd /workspace && git clone https://github.com/Omkarth/CyberLLM.git cyberllm
```

```bash
cd /workspace/cyberllm && git checkout a1-continued-pretraining
```

Once the A1 PR is merged, use `main` instead of the second command.

## 5. Run inside tmux (Pod)

tmux keeps the job running if SSH drops. Detach with Ctrl+B then D; reattach
with `tmux attach -t a1`.

```bash
tmux new -s a1
```

```bash
export HF_TOKEN="hf_..."
```

```bash
bash training/a1_runpod.sh
```

To upload results to `Omk07/CyberLLM-1B` as a **pull request** (never to
`main`), run this before the script instead:

```bash
export A1_UPLOAD=1
```

### What to watch

- Stage 3 should end with `9 passed, 20 xfailed` and `2 passed`.
- Stage 4 prints each source's newline rate. Primus-FineWeb should show
  newlines (a few per 1,000 characters); if it shows 0, stop and tell me.
- Stage 5 first prints `[val] step 0`: next-token loss of the unchanged base,
  expected to be high (about 6+). Then every 5 steps it prints `tok/s` and
  `ETA`. **If tok/s is below about 4,500 after the first 20 steps, the run
  won't finish inside the cap**: stop it (Ctrl+C) and tell me.
- `[val]` lines every 25 steps should fall quickly in the first 100 steps.

If it runs out of GPU memory at the start of training, stop and re-run with:

```bash
export A1_BATCH=1 A1_ACCUM=96
```

```bash
bash training/a1_runpod.sh
```

Re-running the script is always safe: finished stages are skipped and training
resumes from the latest checkpoint.

## 6. Copy the results to your Mac (Mac)

```bash
mkdir -p ~/cyberllm-a1
```

```bash
scp -P POD_PORT -i ~/.ssh/id_ed25519 -r root@POD_IP:/workspace/a1/results ~/cyberllm-a1/
```

The final weights (4.5 GB), if you want them locally:

```bash
scp -P POD_PORT -i ~/.ssh/id_ed25519 root@POD_IP:/workspace/a1/ckpt/final_model/model.pt ~/cyberllm-a1/
```

## 7. Stop paying

Stop **and delete** the pod in the RunPod web console once the results are on
your Mac (or uploaded). A stopped pod with a volume still costs storage.

## 8. Next

Send me `results/summary.txt` (or the folder). It reports C1–C4 and the
recommendation: A viable, extend, or B.
