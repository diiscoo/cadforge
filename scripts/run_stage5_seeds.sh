#!/bin/zsh
# Лучшая на val_hard награда на остальных наборах, затем повтор вариантов GRPO с другим seed:
# насколько результат зависит от случайности.
set -e
cd "${0:A:h}/.."
py=.venv/bin/python
evaluate() { $py -m cadforge.eval.run --config configs/eval/$1.yaml --set $2 --workers 4 ${@:3} > outputs/grpo/eval_$1_$2.txt 2>&1 }
for set in testset val val_combo test_combo; do evaluate grpo_v1_chamfer $set; done
evaluate grpo_v1_chamfer test_ood --limit 150
echo "готово: grpo_v1_chamfer на остальных наборах"
for name in v1 v1_chamfer v1_iou; do
  run=grpo_${name}_seed1
  [[ -f outputs/adapters/${run}_mlx/train_state.json ]] ||
    $py -m cadforge.train.grpo_mlx --config configs/grpo/${name}_seed1.yaml > outputs/grpo/$run.txt 2>&1
  for set in val_hard test_hard; do evaluate $run $set; done
  echo "готово: $run"
done
