# scripts/ — 실행 가이드

최종 해법은 **전 시퀀스가 동일한 reward/net/hp** (`reward_mode=unified_grasp_lift`)로 from-scratch 학습한 결과입니다 (시퀀스만 다름 = 규정 준수).

## 핵심 스크립트
| 파일 | 용도 |
|---|---|
| `rl_games/train.py` | 학습 엔트리포인트 (Isaac Lab + rl_games PPO, 과제 제공) |
| `rl_games/play.py` | 재생/영상 엔트리포인트 (`Gr_shadow_play`, play=True → RSI/시드 OFF, 과제 제공) |
| `run_unified_seq321.sh` | ★통합 러너 — seq3→seq1→seq2 from-scratch + 영상 (재현 증빙) |
| `list_envs.py` / `random_agent.py` / `zero_agent.py` | 과제 제공 유틸 |

기본값(cfg): `obs_mode=grasp_rel`, `reward_mode=unified_grasp_lift` — 정책이 학습된 설정이라 아래 명령에서 생략 가능(명시해도 동일).

## 최종 모델 재현
```bash
# 학습 (시퀀스만 다름, reward/net/hp 동일 — 규정 준수)
python scripts/rl_games/train.py --task Gr_shadow_train --num_envs 2048 --headless \
  --max_iterations 5000 --exp_name <name> \
  env.sequence_name=sequenceN \
  env.rsi_mode=uniform env.rsi_min_frame=0 env.rsi_max_frame=300 \
  env.rsi_reset_object=true env.wrist_rsi=true env.rsi_closed_grasp=0.6 env.rsi_closed_grasp_demo=true

# 평가 영상 (기본 물리, play=True가 RSI/시드 구조적 OFF)
python scripts/rl_games/play.py --task Gr_shadow_play --num_envs 1 --headless \
  --video --video_length <250|660|510> --checkpoint <best.pth> \
  env.sequence_name=sequenceN
```

## archive_experiments/
프로젝트 진행 중 쓰인 일회성 실험 러너·분석 스크립트(개발 히스토리). **최종 해법엔 불필요** — 보존용이며 제출 zip에서는 제외.
