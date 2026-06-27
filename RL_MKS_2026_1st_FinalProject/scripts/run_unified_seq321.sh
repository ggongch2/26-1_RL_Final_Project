#!/usr/bin/env bash
# =============================================================================
# Unified from-scratch training for all sequences (regulation: SAME reward / net /
# hyperparameters for every sequence; only `sequence_name` differs). This is the
# exact command used to produce the submitted checkpoints — kept as reproduction
# evidence. Order seq3 -> seq1 -> seq2, each from scratch, then renders a play video.
#
# Reward : unified_grasp_lift  (load-bearing demo-contact gated; identical for all seqs)
# Seed   : RSI demo-conditioned closed grasp (rsi_closed_grasp * (0.3 + 0.7*demo_contact))
#
# RUN:   tmux new-session -d -s unified 'bash scripts/run_unified_seq321.sh'
# ABORT: tmux kill-session -t unified   (then: rmdir logs/queues/.unified.lock)
# =============================================================================
set -uo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"
PY="${PY:-python}"
SRCDIR=source/gr/gr/tasks/direct/gr
mkdir -p logs/queues
LOCK=logs/queues/.unified.lock

OV_BASE="env.reward_mode=unified_grasp_lift env.obs_mode=grasp_rel env.rsi_mode=uniform env.rsi_min_frame=0 env.rsi_max_frame=300 env.rsi_reset_object=true env.wrist_rsi=true env.rsi_closed_grasp=0.6 env.rsi_closed_grasp_demo=true env.early_terminate_distance=0.4"

if ! mkdir "$LOCK" 2>/dev/null; then echo "[$(date -Is)] another unified runner holds lock; exit"; exit 0; fi
trap 'rmdir "$LOCK" 2>/dev/null || true' EXIT
echo "[$(date -Is)] unified start. order=seq3,seq1,seq2  (same reward/net/hp; only sequence differs)"
"$PY" -m py_compile "$SRCDIR/gr_env.py" "$SRCDIR/gr_env_cfg.py" || { echo "ABORT: no compile"; exit 1; }

wait_gpu() { while true; do local u; u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null|head -1); u=${u:-99999}; [ "$u" -lt 1500 ] && { echo "[$(date -Is)] gpu free ${u}MiB"; return; }; sleep 60; done; }

run_one() {
  local seq="$1" vlen="$2"
  local exp="unified_sequence${seq}_scratch_2048_5k"
  local tlog="logs/queues/${exp}.log"; local vlog="logs/queues/${exp}_video.log"
  local ckpt="logs/rl_games/shadow_hand_train/${exp}/nn/shadow_hand_train.pth"
  local ov="env.sequence_name=sequence${seq} $OV_BASE"

  echo "[$(date -Is)] ===== sequence${seq}: guards+SMOKE ====="
  wait_gpu
  local avail; avail=$(df --output=avail -BG / 2>/dev/null|tail -1|tr -dc '0-9'); [ "${avail:-0}" -lt 6 ] && { echo "[$(date -Is)] ABORT seq${seq}: disk ${avail}G<6"; return 1; }
  $PY -u scripts/rl_games/train.py --task Gr_shadow_train --num_envs 128 --headless --max_iterations 1 --exp_name "smoke_${exp}" $ov > "$tlog.smoke" 2>&1
  grep -q "MAX EPOCHS NUM" "$tlog.smoke" || { echo "[$(date -Is)] seq${seq} SMOKE FAILED"; tail -25 "$tlog.smoke"; return 1; }
  echo "[$(date -Is)] seq${seq} smoke OK (disk ${avail}G). TRAIN."

  $PY -u scripts/rl_games/train.py --task Gr_shadow_train --num_envs 2048 --headless --max_iterations 5000 --exp_name "$exp" $ov > "$tlog" 2>&1
  grep -q "MAX EPOCHS NUM" "$tlog" || { echo "[$(date -Is)] seq${seq} TRAIN FAILED"; tail -25 "$tlog"; return 1; }
  echo "[$(date -Is)] seq${seq} train done. $(grep -E 'saving next best' "$tlog"|tail -1)"

  echo "[$(date -Is)] ===== sequence${seq}: VIDEO (Gr_shadow_play = default physics, RSI/seed OFF) ====="
  $PY -u scripts/rl_games/play.py --task Gr_shadow_play --num_envs 1 --headless --video --video_length "$vlen" --checkpoint "$ckpt" \
    env.sequence_name=sequence${seq} \
    'env.viewer.eye=[0.95,-1.15,0.85]' 'env.viewer.lookat=[0.03,-0.15,0.12]' > "$vlog" 2>&1 || true
  echo "[$(date -Is)] seq${seq} video=$(find logs/rl_games/shadow_hand_train -name '*.mp4' -newermt '-3 min' 2>/dev/null|tail -1||echo none)"
}

run_one 3 510 || true
run_one 1 250 || true
run_one 2 660 || true
echo "[$(date -Is)] ===== unified QUEUE COMPLETE ====="
