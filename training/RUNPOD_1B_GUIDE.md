# CyberLLM 1B — RunPod Deployment Guide (Windows PowerShell)

Pretraining runs on a RunPod **A40 48GB (on-demand)**. Everything below is run
either **(L)** locally in Windows PowerShell on the Legion, or **(P)** on the pod
over SSH. The GitHub commit happens **after** training (with results in the README).

The 4 new/changed files not yet on GitHub (copied to the pod via scp):
`configs/model_1b.yaml`, `training/train_1b.sh`, `training/pretrain.py`, `scripts/check_data_mix.py`

---

## 0. One-time local setup (L)

SSH key (skip if you already have `~/.ssh/id_ed25519`):
```powershell
ssh-keygen -t ed25519            # press Enter at each prompt (default path, no passphrase)
Get-Content "$env:USERPROFILE\.ssh\id_ed25519.pub"   # copy this line
```
Paste that public key into RunPod → **Settings → SSH Public Keys**.

## 1. Accept the gated dataset terms (browser, once)
Log into HuggingFace, then visit and click "Agree":
- https://huggingface.co/datasets/trendmicro-ailab/Primus-FineWeb
- https://huggingface.co/datasets/trendmicro-ailab/Primus-Seed

Have an HF token ready (Settings → Access Tokens, `read` scope): `hf_xxx`.

## 2. Create the pod (RunPod web)
- GPU: **A40 48 GB**, **On-Demand** (not Spot).
- Template: **RunPod PyTorch 2.x** (ships CUDA torch).
- **Volume Disk: 150 GB**, mounted at `/workspace`.
- Enable **SSH** (needed for scp). After it starts, open **Connect → "SSH over
  exposed TCP"** — it shows `ssh root@<POD_IP> -p <PORT>`. Note the IP and PORT.

## 3. Connect and get the code onto the pod

Connect (L):
```powershell
$key = "$env:USERPROFILE\.ssh\id_ed25519"
ssh root@<POD_IP> -p <PORT> -i $key
```

On the pod (P), clone the base repo (and make sure `scripts/` exists for the copy):
```bash
cd /workspace && git clone https://github.com/Omkarth/CyberLLM.git cyberllm
mkdir -p /workspace/cyberllm/scripts
```

Back on the Legion, in a **second** PowerShell window (L), copy the 4 files
(run from inside `C:\cyberllm` so scp doesn't choke on the `C:` drive colon):
```powershell
cd C:\cyberllm
$key = "$env:USERPROFILE\.ssh\id_ed25519"
scp -P <PORT> -i $key configs/model_1b.yaml     root@<POD_IP>:/workspace/cyberllm/configs/
scp -P <PORT> -i $key training/train_1b.sh      root@<POD_IP>:/workspace/cyberllm/training/
scp -P <PORT> -i $key training/pretrain.py      root@<POD_IP>:/workspace/cyberllm/training/
scp -P <PORT> -i $key scripts/check_data_mix.py root@<POD_IP>:/workspace/cyberllm/scripts/
```

## 4. Run inside tmux (P)
tmux keeps the job alive if SSH drops. HF_TOKEN must be exported **inside** tmux.
```bash
cd /workspace/cyberllm
tmux new -s train                 # detach: Ctrl+B then D  |  reattach: tmux attach -t train
export HF_TOKEN="hf_xxx"

# Step A — download + verify the mix (cheap; ~$2-4, no training yet):
bash training/train_1b.sh --download-only

# Read the check_data_mix.py output. If security/general/code are ~60/30/10, continue.
# If off, adjust (raise --security-oversample, add code repos) and re-run --download-only.

# Step B — full run (stages -> mix GATE -> clean -> tokenize -> pretrain):
bash training/train_1b.sh
```
**Watch the first log lines of pretraining** — `pretrain.py` prints live `tok/s`
and `ETA`. At ~16K tok/s the 7B-token run is ~120h/$54; if it's ~6-9K tok/s expect
~220-320h/$95-140. Decide early whether the budget holds. The mix GATE will abort
before training if the data mix is wrong, so you won't burn GPU on a bad corpus.

Monitor anytime: `tmux attach -t train`, or `nvidia-smi`.

## 5. Get the trained model off the pod (P) — avoid slow scp
Upload the ~4.5 GB checkpoint to HuggingFace from the pod (fast), then pull it locally:
```bash
# On the pod:
python -c "from huggingface_hub import HfApi; HfApi().create_repo('Omk07/CyberLLM-1B', repo_type='model', private=True, exist_ok=True); HfApi().upload_file(path_or_fileobj='checkpoints/1b/final_model/model.pt', path_in_repo='pretrained_1b.pt', repo_id='Omk07/CyberLLM-1B', repo_type='model')"
```
```powershell
# On the Legion:
cd C:\cyberllm
python -c "from huggingface_hub import hf_hub_download; hf_hub_download(repo_id='Omk07/CyberLLM-1B', filename='pretrained_1b.pt', local_dir='checkpoints')"
```
**Then STOP/terminate the pod** so billing ends. (Download before terminating!)

## 6. After pretraining
- SFT: recommended on the pod right before teardown (48 GB fits full fine-tuning;
  12 GB is too tight for a 1B). Or locally with tradeoffs — we'll decide then.
- Test with the 8 eval prompts, then **commit to GitHub** with the 1B results in the
  README (loss curve, sample answers, cost), authored by you only.

## Budget guardrails
- A40 on-demand ≈ $0.44/hr. Credits: ~$14 + top-up. **Set a spending alert.**
- The `--download-only` + mix-gate flow means the first real spend is a short
  download you can abort on — you never pay for training on a broken corpus.
