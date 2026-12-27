#!/bin/zsh
# Вся очередь этапа 5 без привязки к терминалу. Mac не уснёт, пока она идёт, если он на зарядке
# и крышка открыта: сон от закрытой крышки не отменить.
# Запуск: nohup scripts/run_stage5_all.sh > outputs/grpo/queue.txt 2>&1 &
# Остановка: kill $(cat outputs/grpo/queue.pid)   Продолжение: та же команда запуска.
cd "${0:A:h}/.."
if [[ -f outputs/grpo/queue.pid ]] && kill -0 $(<outputs/grpo/queue.pid) 2>/dev/null; then
  echo "очередь уже идёт"; exit 1
fi
echo $$ > outputs/grpo/queue.pid
stop_tree() {  # сначала потомки, иначе обучение останется работать без очереди
  local child
  for child in $(pgrep -P $1); do stop_tree $child; kill $child 2>/dev/null; done
}
trap 'stop_tree $$; rm -f outputs/grpo/queue.pid' EXIT
trap 'exit 143' TERM INT
caffeinate -i -m -s -w $$ &
{ scripts/run_stage5.sh && scripts/run_stage5_control.sh && scripts/run_stage5_seeds.sh v1 &&
    scripts/run_stage5_after_sft.sh && scripts/run_stage5_slow.sh &&
    scripts/run_stage5_seeds.sh v1_chamfer v1_iou &&
    echo "ОЧЕРЕДЬ ЗАВЕРШЕНА" || echo "ОЧЕРЕДЬ ОБОРВАЛАСЬ"; } &
wait $!
