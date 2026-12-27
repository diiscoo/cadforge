#!/bin/zsh
# GRPO поверх моделей, которые уже дообучены на сложных деталях.
source "${0:A:h}/stage5_lib.sh"
for name in v2 v2_800; do
  train grpo_mlx configs/grpo/$name.yaml grpo_$name
  for set in val_hard test_hard; do evaluate grpo_$name $set; done
  others grpo_$name; echo "готово: grpo_$name"
done
# Точка отсчёта на сложных деталях, выбирать модель по ней не нужно.
for name in base_few_shot sft_v1; do evaluate $name test_hard; done
