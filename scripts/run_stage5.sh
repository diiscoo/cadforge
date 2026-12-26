#!/bin/zsh
# Этап 5 целиком: оценка основного GRPO, затем обучение и оценка вариантов награды.
# Повторный запуск продолжает с места обрыва: обучение с чекпоинта, оценка с сохранённых ответов.
set -e
cd "${0:A:h}/.."
py=.venv/bin/python
evaluate() { $py -m cadforge.eval.run --config configs/eval/$1.yaml --set $2 --workers 4 ${@:3} > outputs/grpo/eval_$1_$2.txt 2>&1 }
for set in test_hard val_combo test_combo testset val; do evaluate grpo_v1 $set; echo "готово: grpo_v1 $set"; done
evaluate grpo_v1 test_ood --limit 150; echo "готово: grpo_v1 test_ood"
for name in exec iou chamfer; do
  [[ -f outputs/adapters/grpo_v1_${name}_mlx/train_state.json ]] ||
    $py -m cadforge.train.grpo_mlx --config configs/grpo/v1_$name.yaml > outputs/grpo/grpo_v1_$name.txt 2>&1
  evaluate grpo_v1_$name val_hard
  evaluate grpo_v1_$name test_hard
  echo "готово: grpo_v1_$name"
done
