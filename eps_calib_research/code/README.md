# Код исследования калибровки GEM (eps, фон) — автономный

Не зависит от остального кода daq. Метод подгонки 3 и обвязка перенесены из daq
без изменений в вычислениях; совпадение с daq проверено до бита на 16 подгонках
(исправленный метод и `--legacy-shift` против прогонов daq до и после 3beff47).

## Зависимости

Python ≥ 3.10, `numpy`, `iminuit` (2.x), `pyyaml`, `matplotlib`.
В репозитории daq подходит `nix develop` из корня проекта.

## Файлы

| файл | что делает |
|---|---|
| `compton_fit.py` | сечение Комптона, метод 3 (деконволюция Винера), `make_fit`; `legacy_shift=True` — ошибка fftshift 2026 г. |
| `fit_method3.yml` | параметры метода 3 (копия `lib/fit_methods/fit_method3.yml`) |
| `hist_io.py` | чтение `*_hist.npz`, группы по N файлов |
| `gem_calib.py` | калибровка: чтение файла, отражения, поправка, карты; `--check-hist` — подбор отражения по нулям мёртвых каналов |
| `scan.py` | подгонки групп в 4 вариантах (без поправок, eps, bg, eps+bg) × отражения, CSV и листы χ²/ndf, P, Q от времени |
| `residual_check.py` | карта остатков асимметрии против предсказания от ε |
| `shift_probe.py` | разложение модели на вклад данных и продолжения cb0, со сдвигом и без |
| `run_all.sh` | все расчёты отчёта |

## Запуск

Из каталога `doc/eps_calib_research`:

```bash
bash code/run_all.sh '/путь/к/polarized/*_hist.npz'
```

Отдельно:

```bash
python code/scan.py --data '/путь/*_hist.npz' --group 10 --outdir out
python code/scan.py --replot out/scan.csv --outdir out
python code/residual_check.py --data '/путь/*_hist.npz' --flip y --group 10 --outdir out
python code/gem_calib.py data/epsilon.txt --flip y --save out
```

На 8 ядрах: `scan.py` по 540 файлам (54 группы × 16 подгонок) — около 4 мин,
`residual_check.py` — около 1 мин.
