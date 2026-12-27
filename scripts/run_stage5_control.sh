#!/bin/zsh
# Контроль для GRPO: обычное дообучение на тех же сложных деталях.
source "${0:A:h}/stage5_lib.sh"
for name in hard hard800; do
  train sft_mlx configs/sft_mlx/$name.yaml sft_$name
  for set in val_hard test_hard; do evaluate sft_$name $set; done
  others sft_$name; echo "готово: sft_$name"
done
