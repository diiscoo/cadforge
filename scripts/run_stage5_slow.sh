#!/bin/zsh
# grpo_v2 с меньшей скоростью обучения: держится ли сильная модель, если шаги меньше.
source "${0:A:h}/stage5_lib.sh"
train grpo_mlx configs/grpo/v2_slow.yaml grpo_v2_slow
for set in val_hard test_hard; do evaluate grpo_v2_slow $set; done
others grpo_v2_slow; echo "готово: grpo_v2_slow"
