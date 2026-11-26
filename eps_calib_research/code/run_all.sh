#!/usr/bin/env bash
# Все расчёты отчёта. Запуск из каталога eps_calib_research:
#   bash code/run_all.sh '/путь/к/polarized/*_hist.npz'
set -euo pipefail
DATA=${1:?укажите шаблон файлов _hist.npz}
EPS=data/epsilon.txt
G=10
python code/gem_calib.py "$EPS" --flip none --save fig/calib_none
python code/gem_calib.py "$EPS" --flip y    --save fig/calib_y
python code/gem_calib.py "$EPS" --check-hist $(python -c "import sys,glob;print(' '.join(sorted(glob.glob(sys.argv[1]))[:10]))" "$DATA") > results/check_hist_10files.txt
python code/scan.py --data "$DATA" --group $G --outdir fig --tag scan
python code/scan.py --data "$DATA" --group $G --outdir results --tag scan_legacy --legacy-shift
for f in y none x xy; do
  python code/residual_check.py --data "$DATA" --group $G --flip $f --outdir results --tag residual_$f
done
python code/residual_check.py --data "$DATA" --group $G --flip y --eps-one --outdir results --tag residual_y_eps1
python code/residual_check.py --data "$DATA" --group $G --flip y --legacy-shift --outdir results --tag residual_y_legacy
python code/shift_probe.py --data "$DATA" --files $G > results/shift_probe.txt
mv fig/scan.csv results/
