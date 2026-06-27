# 시연 기반 강화학습으로 학습한 Shadow Hand 잡기-들기

**Isaac Lab** 환경에서 떠 있는 **Shadow Hand**가 HOCAP 시연을 모방하여 실제 **잡기 → 들기 → 회전**을 수행하도록 PPO로 학습한 프로젝트입니다. 각 시연은 21개 키포인트의 손 궤적과 물체의 6-DoF 궤적을 제공합니다.

세 개의 시퀀스를 각각 from-scratch로 학습하되, **관측, 리워드, 네트워크, 하이퍼파라미터는 모두 동일하게 유지**하고 `sequence_name`만 변경하였습니다. 즉, 시퀀스별 튜닝 없이 하나의 설계로 모든 시퀀스를 해결하는 것을 목표로 하였습니다.

| 시퀀스       | 프레임 |  최대 들기 | 최대 회전 | 특징                          |
| --------- | --: | -----: | ----: | --------------------------- |
| sequence1 | 250 | 0.13 m |  135° | 테이블 근처에서 집어 이동 및 회전         |
| sequence2 | 660 | 0.14 m |  180° | 얇은 도구를 중심이 벗어난 그립으로 집은 뒤 운반 |
| sequence3 | 510 | 0.27 m |  180° | 크게 들어 올린 뒤 공중에서 완전 재배향      |

## 데모 영상

|        sequence1       |        sequence2       |        sequence3       |
| :--------------------: | :--------------------: | :--------------------: |
| ![seq1](videos/seq1.gif) | ![seq2](videos/seq2.gif) | ![seq3](videos/seq3.gif) |

영상은 `Gr_shadow_play` 환경(기본 물리, RSI 및 시드 OFF)에서 렌더링한 결과이며, **정책이 스스로 물체를 들어 올린 결과**입니다.

## 핵심 아이디어

본 프로젝트의 핵심 문제는 **리워드 게이밍(reward gaming)**입니다. 단순한 시연 추종 리워드만 사용할 경우 손은 궤적만 따라가고 실제로는 물체를 잡지 않는 정책을 학습하게 됩니다. 이를 방지하기 위해 다음과 같은 세 가지 설계를 적용하였습니다.

### 1. 리워드 설계 — load-bearing × 시연 접촉 게이팅 (`reward_mode=unified_grasp_lift`)

높은 가치의 추종 및 회전 리워드는 **시연과 일치하는 그립으로 물체를 실제로 테이블에서 들어 올렸을 때만** 지급하도록 설계하였습니다.

```text
load_bearing = abs_lift_gate * demo_contact_grasp * fingertip_relative
```

* `abs_lift_gate`: 물체가 실제로 공중에 떠야 활성화되므로, 단순히 시연만 따라가서는 보상을 받을 수 없습니다.
* `demo_contact_grasp`: 시연마다 다른 **손가락별 접촉 스케줄**을 사용하여 그립 리워드를 계산합니다. 손가락을 하드코딩하지 않고 하나의 리워드 설계로 모든 시퀀스를 처리합니다.
* 관측 또한 물체 기준 좌표계(`obs_mode=grasp_rel`, 244차원)를 사용하여 물체가 움직여도 그립 자체를 학습할 수 있도록 하였습니다.

### 2. RSI (Reset-State Initialization)

에피소드를 시연의 **공중 들기 구간**에서 초기화하고, 손을 시연에 기반한 닫힌 그립 상태로 초기화하였습니다.

```text
curl = 0.6 * (0.3 + 0.7 * demo_contact_at_reset)
```

접근 구간에서는 손을 열린 상태로, 잡기 및 들기 구간에서는 닫힌 상태로 초기화합니다.

물체를 들어 올리는 운동학적 "레일"을 사용하는 대신 RSI를 적용한 이유는, RSI는 리셋 직후 제어를 즉시 물리 엔진에 넘기므로 **정책이 첫 스텝부터 스스로 물체를 들어 올리는 힘을 생성해야 하기 때문**입니다. 반면 레일 방식은 들기 동작 자체를 대신 수행하여 리워드 게이밍을 유발하였습니다.

### 3. ET (Early Termination)

손과 물체 사이의 거리가 **0.4 m**를 초과하면 에피소드를 즉시 종료하도록 설정하였습니다.

이를 통해 물체를 놓친 이후에도 빈손으로 시연 궤적만 따라가며 보상을 얻는 경로를 차단하고, 실패한 롤아웃을 빠르게 종료하여 학습을 실제 잡기 및 들기 상황에 집중시켰습니다.

## 결과

성공 여부는 **리워드가 아닌** 진단 지표와 보조 없이 실행한 play 영상으로 평가하였습니다. 리워드는 게이밍이 가능하며 정의에 따라 직접적인 비교가 어렵기 때문입니다.

| 시퀀스       | 키포인트 오차 | 물체 위치 오차 |      들기 | 판정                              |
| --------- | ------: | -------: | ------: | ------------------------------- |
| sequence1 |   0.098 |    0.094 | 0.097 m | 자세 목표 구간까지 도달, 들기는 경계 수준        |
| sequence2 |   0.144 |    0.124 | 0.105 m | 안정적인 들기 성공, 긴 궤적에서 자세 추종은 다소 느슨 |
| sequence3 |   0.053 |    0.047 | 0.182 m | 안정적인 잡기·들기 및 약 180° 재배향 성공      |

반복적인 설계 과정과 추가 실험 결과는 `2022320326_RL_Final_project_report.pdf`에서 확인할 수 있습니다.

## 설치

Isaac Lab(및 Isaac Sim)이 필요합니다. Isaac Lab Python 환경에서 다음 명령을 실행합니다.

```bash
python -m pip install -e source/gr
python scripts/list_envs.py   # Gr_shadow_train / Gr_shadow_play 등록 확인
```

## 학습

제출한 세 개의 체크포인트는 리워드, 네트워크, 하이퍼파라미터를 동일하게 유지한 상태에서 시퀀스만 변경하여 재현할 수 있습니다.

```bash
bash scripts/run_unified_seq321.sh
```

단일 시퀀스를 학습하는 경우에는 다음 명령을 사용합니다.

```bash
python scripts/rl_games/train.py --task Gr_shadow_train --num_envs 2048 --headless \
  --max_iterations 5000 --exp_name unified_sequence3 \
  env.sequence_name=sequence3 \
  env.reward_mode=unified_grasp_lift env.obs_mode=grasp_rel \
  env.rsi_mode=uniform env.rsi_min_frame=0 env.rsi_max_frame=300 \
  env.rsi_reset_object=true env.wrist_rsi=true \
  env.rsi_closed_grasp=0.6 env.rsi_closed_grasp_demo=true \
  env.early_terminate_distance=0.4
```

## 재생 및 영상 렌더링

`Gr_shadow_play`는 **기본 물리 환경에서 RSI와 시드를 모두 비활성화**하여 정책 자체의 성능을 평가합니다.

```bash
python scripts/rl_games/play.py --task Gr_shadow_play --num_envs 1 --headless --video \
  --video_length 510 --checkpoint <경로/shadow_hand_train.pth> \
  env.sequence_name=sequence3
```

## 학습 설정 (PPO, rl_games)

* MLP: `[1024, 1024, 512, 512]` + ELU + D2RL
* 고정 표준편차: 0.22
* γ = 0.96
* GAE λ = 0.95
* Learning rate = 3e-4 (Adaptive KL 0.016)
* Entropy coefficient = 0.005
* Horizon = 8
* Minibatch = 1024
* PPO epochs = 5
* 2048 environments × 5000 iterations

## 구조

```text
source/gr/gr/tasks/direct/gr/   # 환경: gr_env.py, gr_env_cfg.py, gr_env_cfg_play.py
source/gr/gr/asset/             # shadow_hand.py + usd
scripts/rl_games/               # train.py, play.py
scripts/run_unified_seq321.sh   # 전체 재현 (seq3 → seq1 → seq2)
data/HOCAP/                     # 시연 .pt 궤적 + 물체 .usd
docs/                           # 데모 gif
```

## 한계

본 프로젝트의 리워드는 시연으로부터 얻은 정보(손가락별 접촉 시점, 들기 높이, 그립 형태 등)를 직접 활용하여 설계되었습니다. 따라서 새로운 물체나 다른 접촉 스케줄에서는 이러한 가정을 만족하지 않아 리워드 게이밍이 다시 발생할 가능성이 있습니다. 즉, 학습한 세 개의 시퀀스에서는 안정적으로 동작하지만, 재튜닝 없이 미지의 조작 작업까지 일반화할 수 있는 단일 리워드 설계에는 아직 한계가 있습니다.
