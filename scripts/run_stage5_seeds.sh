#!/bin/zsh
# Повтор GRPO с другим seed: насколько результат зависит от случайности. Аргументы: v1 v1_chamfer v1_iou.
source "${0:A:h}/stage5_lib.sh"
for name in $@; do
  run=grpo_${name}_seed1
  train grpo_mlx configs/grpo/${name}_seed1.yaml $run
  for set in val_hard test_hard; do evaluate $run $set; done
  echo "готово: $run"
done
