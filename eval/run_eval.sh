#!/bin/bash
# Полный замер качества и стабильности (нужен ключ LLM в .env). Запуск из корня репозитория:
#   bash eval/run_eval.sh [число прогонов для стабильности, по умолч. 3]
set -e
N=${1:-3}
mkdir -p eval/out
for i in $(seq 1 "$N"); do
  python main.py docs/requirements.md "eval/out/requirements_run$i.md"
done
python main.py eval/specs/transfer_limit.md eval/out/transfer_limit.md
echo; echo "=== Качество: документ организаторов (прогон 1) ==="
python eval/score.py eval/out/requirements_run1.json eval/golden/requirements.json
echo; echo "=== Качество: синтетическое ТЗ ==="
python eval/score.py eval/out/transfer_limit.json eval/golden/transfer_limit.json
echo; echo "=== Стабильность: $N прогонов ==="
python eval/score.py --stability eval/out/requirements_run*.json
