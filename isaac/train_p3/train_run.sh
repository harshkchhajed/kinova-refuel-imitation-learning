#!/usr/bin/env bash
# train_run.sh M|N|S : ACT on the Isaac phase 3 segment datasets, config of REVIEW_dataset_train_plan.md section 2.
# Start each run in its own tmux session (kinova_train_M / _N / _S). GPU 1 (RTX PRO 6000) only; CPUs 0 and 16 idle.
#   M: train split (347 episodes), 100k steps      N: nominal minus the 5 val seeds (44), 30k steps
#   S: train episodes with deadband < 2.3 mm (163, episodes.json), 60k steps
# chunk 50 / execute 25, no temporal ensembling, wrist 240x320 + 7-value state, MEAN_STD state/action (dataset stats),
# ImageNet stats for the image, pretrained ResNet18 (cached torchvision weight), VAE kl 10, batch 64, AdamW 2e-5
# (backbone 1e-5, wd 1e-4, no scheduler), seed 1000, checkpoint every 10k. Augmentation tfs.json: brightness,
# contrast, saturation 0.8-1.2, sharpness 0.5-1.5, translate 0.025 (8 px), rotation 0, no hue; at most 2 per sample.
# num_workers 4 per run (coordinator 12-09: A2 physics + a render share the box from 10:00; the review said 10).
set -eu
RUN=$1; H=${TRAIN_DIR:?set TRAIN_DIR}; D=${DATASET_DIR:?set DATASET_DIR}
case $RUN in
  M) SPLIT=train; STEPS=100000; EPS="" ;;
  N) SPLIT=nominal; STEPS=30000; EPS=$($ACT_VENV/bin/python -c "import json;print(json.load(open('$H/episodes.json'))['N'])" | tr -d ' ') ;;
  S) SPLIT=train; STEPS=60000; EPS=$($ACT_VENV/bin/python -c "import json;print(json.load(open('$H/episodes.json'))['S'])" | tr -d ' ') ;;
  *) echo "usage: $0 M|N|S"; exit 2 ;;
esac
OUT=$H/runs/act_$RUN
if [ -e "$OUT" ]; then echo "$OUT exists, not overwriting"; exit 3; fi
mkdir -p $H/runs $H/logs
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
ARGS="--policy.type=act --dataset.repo_id=local/isaac_p3_$SPLIT --dataset.root=$D/$SPLIT --output_dir=$OUT
  --job_name=act_p3_$RUN --policy.device=cuda --policy.push_to_hub=false --wandb.enable=false
  --policy.chunk_size=50 --policy.n_action_steps=25 --policy.kl_weight=10 --policy.use_vae=true --policy.latent_dim=32
  --policy.vision_backbone=resnet18 --policy.pretrained_backbone_weights=ResNet18_Weights.IMAGENET1K_V1
  --policy.optimizer_lr=2e-5 --policy.optimizer_lr_backbone=1e-5 --policy.optimizer_weight_decay=1e-4
  --dataset.use_imagenet_stats=true --dataset.image_transforms.enable=true
  --dataset.image_transforms.max_num_transforms=2 --dataset.image_transforms.random_order=false
  --seed=1000 --batch_size=64 --steps=$STEPS --save_freq=10000 --log_freq=200 --num_workers=4 --eval_freq=0"
[ -n "$EPS" ] && ARGS="$ARGS --dataset.episodes=$EPS"
echo "[train_run] $RUN $(date '+%F %T') split=$SPLIT steps=$STEPS episodes=${EPS:-all}"
exec taskset -c 1-15,17-31 nice -n 19 $ACT_VENV/bin/lerobot-train $ARGS \
  "--dataset.image_transforms.tfs=$(cat $H/tfs.json)"
