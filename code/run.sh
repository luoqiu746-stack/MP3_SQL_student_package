#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
course=${MP3_COURSE:-/Users/qiu/Documents/courses/7506/MP3_SQL_student_package}
case "${1:-}" in train|validation|test|coverage) ;; *) exit 2 ;; esac
docker run --rm --network=none --cpus=4 --memory=2g -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$PWD:/bundle:ro" -v "$course/mp3_sql:/official:ro" -v "$PWD/outputs:/runs" -w /work mp3-sql:latest sh -ec '
ulimit -v 2097152
mkdir mp3_sql
for m in __init__ common predict score sqlite_tool environment; do cp "/official/$m.py" mp3_sql/; done
ln -s /official/data mp3_sql/data
(cd /bundle && sha256sum -c frozen.sha256 >/dev/null)
sha256sum -c /bundle/official.sha256 >/dev/null
export PYTHONPATH=/work:/bundle/submission
if [ "$1" = coverage ]; then python /bundle/research/coverage.py; exit; fi
if [ "$1" = train ]; then python /bundle/research/develop.py; else
python -m mp3_sql.predict --split "$1" --workers 4 --method /bundle/submission/submission.py --checkpoint /bundle/submission/repair_v16/model_v5.json --output "/runs/$1.json"
fi
python -m mp3_sql.score --split "$1" --workers 4 --predictions "/runs/$1.json" --output "/runs/$1-score.json"
echo peak_container_bytes
cat /sys/fs/cgroup/memory.peak /sys/fs/cgroup/cpu.stat
' sh "$1"
