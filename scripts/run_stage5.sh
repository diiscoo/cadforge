#!/bin/zsh
# Этап 5: оценка основного GRPO, затем обучение и оценка вариантов награды.
source "${0:A:h}/stage5_lib.sh"
evaluate grpo_v1 val_hard
evaluate grpo_v1 test_hard
others grpo_v1; echo "готово: grpo_v1"
for name in exec iou chamfer; do
  train grpo_mlx configs/grpo/v1_$name.yaml grpo_v1_$name
  for set in val_hard test_hard; do evaluate grpo_v1_$name $set; done
  echo "готово: grpo_v1_$name"
done
others grpo_v1_chamfer
