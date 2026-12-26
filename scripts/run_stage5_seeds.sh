#!/bin/zsh
# Повтор главных запусков GRPO с другим seed: насколько результат зависит от случайности.
set -e
cd "${0:A:h}/.."
py=.venv/bin/python
for name in v1 v1_iou; do
  run=grpo_${name}_seed1
  [[ -f outputs/adapters/${run}_mlx/train_state.json ]] ||
    $py -m cadforge.train.grpo_mlx --config configs/grpo/${name}_seed1.yaml > outputs/grpo/$run.txt 2>&1
  for set in val_hard test_hard; do
    $py -m cadforge.eval.run --config configs/eval/$run.yaml --set $set --workers 4 > outputs/grpo/eval_${run}_$set.txt 2>&1
  done
  echo "готово: $run"
done
