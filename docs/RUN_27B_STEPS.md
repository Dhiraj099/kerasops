# 27B tier: steps for Dhiraj (`PHASE2B_SCALING_PROTOCOL.md`)

Training runs on Adaption's servers (run `12d2388c-fc2f-4039-b0f4-20431f896e45`). Generation needs one 80 GB GPU
with bf16 (A100 80GB, H100 or newer). Grading happens on Claude's side, as for every other run.

**Cutoff:** the fine-tuned 27B's generation must **start by Dec 17, 10:00 IST**, or the phase stops.

## 0. Check training (on your Mac, any time)
```
cd ~/Downloads/kerasops
python scripts/adaption_run.py status --state state_r27b.json
```

## 1. Rent the GPU (vast.ai, about $1.5–3 an hour)
- Template: a PyTorch image with CUDA 12 or newer. Disk: at least **120 GB** (the 27B weights are about 55 GB).
- GPU: 1x A100 80GB or 1x H100 (SXM or PCIe).
- Open a terminal on the instance.

## 2. Set up the instance
```
git clone https://github.com/Dhiraj099/kerasops kops && cd kops
git log -1 --format=%h          # must be the commit Claude names (one that has scripts/vast_27b.py with "r27b")
pip install -q -U transformers accelerate peft safetensors zstandard
pip install -q flash-linear-attention      # optional, faster; recorded in runs/env_<tag>.json
python scripts/vast_27b.py check            # 2-task smoke test with the base 27B
```
`check` must end with "CHECK OK if both answers above contain a ```python block and no <think> text".

## 3. Base 27B (this can run before training finishes)
```
python scripts/vast_27b.py base             # about 30-60 min -> runs_base27b.zip
```
Download `runs_base27b.zip` (vast.ai's file browser, or `scp`) and send it to Claude.

## 4. Fine-tuned 27B (once training has succeeded)
The adapter can go straight onto the instance. Your key stays on the instance only for this step:
```
pip install -q adaption
export ADAPTION_API_KEY=...                  # yours; do not paste it anywhere else
echo '{"run_id": "12d2388c-fc2f-4039-b0f4-20431f896e45"}' > state_r27b.json
python scripts/adaption_run.py wait --state state_r27b.json --out adapter_27b.tar
unset ADAPTION_API_KEY
python scripts/vast_27b.py r27b --adapter-archive adapter_27b.tar    # about 30-60 min -> runs_r27b.zip
```
Send `runs_r27b.zip` and the printed `wait` output (best hyperparameters, win rate) to Claude.

## 5. Stop the instance
Destroy it in vast.ai as soon as both zips are downloaded, so it stops billing.
