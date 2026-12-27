# Общее для очередей этапа 5. Повторный запуск продолжает с места обрыва: обучение с чекпоинта,
# готовые обучения и оценки пропускаются.
set -e
cd "${0:A:h}/.."
py=.venv/bin/python
evaluate() {  # модель, набор, при желании размер выборки
  local folder=$2${3:+_sample$3}
  [[ -f outputs/eval/$folder/$1/summary.json ]] && return 0
  $py -m cadforge.eval.run --config configs/eval/$1.yaml --set $2 --workers 4 ${3:+--limit} $3 > outputs/grpo/eval_$1_$2.txt 2>&1
}
others() {
  for set in testset val val_combo test_combo; do evaluate $1 $set; done
  evaluate $1 test_ood 150
}
train() {  # модуль, конфиг, имя адаптера
  [[ -f outputs/adapters/$3_mlx/train_state.json ]] ||
    $py -m cadforge.train.$1 --config $2 > outputs/grpo/$3.txt 2>&1
}
