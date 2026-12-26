#!/bin/zsh
# Вторая очередь этапа 5: контрольные модели на остальных наборах и GRPO поверх них.
# Сама ждёт конца первой очереди: на Mac помещается одна модель за раз.
# Запуск: nohup scripts/run_stage5_final.sh > outputs/grpo/final.txt 2>&1 &
# Остановка: kill $(cat outputs/grpo/final.pid)   Продолжение: та же команда запуска.
cd "${0:A:h}/.."
if [[ -f outputs/grpo/final.pid ]] && kill -0 $(<outputs/grpo/final.pid) 2>/dev/null; then
  echo "вторая очередь уже идёт"; exit 1
fi
echo $$ > outputs/grpo/final.pid
trap 'pkill -P $$; rm -f outputs/grpo/final.pid' EXIT
trap 'exit 143' TERM INT
caffeinate -i -m -s -w $$ &
py=.venv/bin/python
evaluate() { $py -m cadforge.eval.run --config configs/eval/$1.yaml --set $2 --workers 4 ${@:3} > outputs/grpo/eval_$1_$2.txt 2>&1 }
others() {
  for set in val val_combo test_combo; do evaluate $1 $set || return 1; done
  evaluate $1 test_ood --limit 150
}
work() {
  while [[ -f outputs/grpo/queue.pid ]] && kill -0 $(<outputs/grpo/queue.pid) 2>/dev/null; do sleep 20; done
  for name in sft_hard sft_hard800; do others $name || return 1; echo "готово: $name на остальных наборах"; done
  for name in v2 v2_800; do
    [[ -f outputs/adapters/grpo_${name}_mlx/train_state.json ]] ||
      $py -m cadforge.train.grpo_mlx --config configs/grpo/$name.yaml > outputs/grpo/grpo_$name.txt 2>&1 || return 1
    for set in val_hard test_hard testset; do evaluate grpo_$name $set || return 1; done
    others grpo_$name || return 1
    echo "готово: grpo_$name"
  done
}
{ work && echo "ВТОРАЯ ОЧЕРЕДЬ ЗАВЕРШЕНА" || echo "ВТОРАЯ ОЧЕРЕДЬ ОБОРВАЛАСЬ"; } &
wait $!
