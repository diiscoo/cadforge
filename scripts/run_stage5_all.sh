#!/bin/zsh
# Вся очередь этапа 5 без привязки к терминалу; Mac не уснёт, пока она идёт.
# Запуск: nohup scripts/run_stage5_all.sh > outputs/grpo/queue.txt 2>&1 &
# Остановка: kill $(cat outputs/grpo/queue.pid)   Продолжение: та же команда запуска.
cd "${0:A:h}/.."
if [[ -f outputs/grpo/queue.pid ]] && kill -0 $(<outputs/grpo/queue.pid) 2>/dev/null; then
  echo "очередь уже идёт"; exit 1
fi
echo $$ > outputs/grpo/queue.pid
trap 'pkill -P $$; rm -f outputs/grpo/queue.pid' EXIT
trap 'exit 143' TERM INT
caffeinate -i -m -s -w $$ &
{ scripts/run_stage5.sh && scripts/run_stage5_control.sh && echo "ОЧЕРЕДЬ ЗАВЕРШЕНА" || echo "ОЧЕРЕДЬ ОБОРВАЛАСЬ"; } &
wait $!
