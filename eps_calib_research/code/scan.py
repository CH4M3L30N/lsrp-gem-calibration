#!/usr/bin/env python3
"""
scan.py — подгонки групп _hist.npz в четырёх вариантах калибровки GEM для каждого
отражения падов; графики χ²/ndf, P, Q от времени (лист на отражение).

Варианты: без поправок | eps | bg | eps+bg. Каналы dead_flag=1 из калибровки
обнуляются во всех вариантах (одинаковый набор плохих каналов).
Поправка: n' = max(n − max(b,0)·T/2, 0)/eps для L и R отдельно (T — время группы).

    python scan.py --data '/путь/*_hist.npz' --eps-file epsilon.txt --group 10 --outdir out
    python scan.py --replot out/scan.csv --outdir out          # только графики
Опции: --flips none x y xy, --legacy-shift (ошибка fftshift 2026 г.), --jobs N.
"""

import argparse
import csv
import datetime
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)

from compton_fit import load_model_params, make_fit  # noqa: E402
from gem_calib import FLIPS, apply_calib, read_calib  # noqa: E402
from hist_io import list_files, make_groups, read_group  # noqa: E402

VARIANTS = [('без поправок', False, False), ('eps', True, False),
            ('bg', False, True), ('eps+bg', True, True)]
FIELDS = ['file', 'n_files', 'time', 'flip', 'variant', 'chi2', 'ndf',
          'P', 'P_err', 'Q', 'Q_err', 'valid']

_W = {}


def _init(eps_file, flips, model_params, padding, legacy):
    _W.update(calib={f: read_calib(eps_file, flip=f) for f in flips},
              mp=model_params, padding=padding, legacy=legacy)


def _fit_group(paths):
    h0 = read_group(paths)
    T = h0['endtime'] - h0['begintime']
    t_mid = 0.5 * (h0['begintime'] + h0['endtime'])
    rows = []
    for flip, calib in _W['calib'].items():
        for label, ae, ab in VARIANTS:
            h = apply_calib(dict(h0), calib, apply_eps=ae, apply_bg=ab, exposure=T)
            row = dict(file=os.path.basename(paths[0]), n_files=len(paths), time=t_mid,
                       flip=flip, variant=label, chi2=np.nan, ndf=0, P=np.nan,
                       P_err=np.nan, Q=np.nan, Q_err=np.nan, valid=False)
            try:
                fm = make_fit(h, _W['mp'], _W['padding'], _W['legacy'])
                m = fm.minuit
                row.update(chi2=float(fm.chi2), ndf=int(fm.ndf), P=m.values['P'], P_err=m.errors['P'],
                           Q=m.values['Q'], Q_err=m.errors['Q'], valid=bool(m.valid))
            except Exception as e:
                print(f'\n{row["file"]} {flip} {label}: {e}', file=sys.stderr)
            rows.append(row)
    return rows


def save_csv(rows, path):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def load_csv(path):
    rows = []
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            for k in ('time', 'chi2', 'P', 'P_err', 'Q', 'Q_err'):
                r[k] = float(r[k])
            r['ndf'], r['n_files'] = int(r['ndf']), int(r['n_files'])
            r['valid'] = r['valid'] == 'True'
            rows.append(r)
    return rows


def summary(rows):
    """{(flip, вариант): (Σχ²/Σndf, ⟨P⟩, σ⟨P⟩, ⟨Q⟩, σ⟨Q⟩, невалидных)} — средние с весами 1/σ²."""
    out = {}
    for flip in FLIPS:
        for label, _, _ in VARIANTS:
            rs = [r for r in rows if r['flip'] == flip and r['variant'] == label]
            if not rs:
                continue
            ok = [r for r in rs if r['valid']]
            c = sum(r['chi2'] for r in rs) / sum(r['ndf'] for r in rs)

            def wm(k):
                w = np.array([1 / r[k + '_err']**2 for r in ok])
                x = np.array([r[k] for r in ok])
                return float(np.sum(w * x) / np.sum(w)), float(1 / np.sqrt(np.sum(w)))
            P, dP = wm('P')
            Q, dQ = wm('Q')
            out[(flip, label)] = (c, P, dP, Q, dQ, len(rs) - len(ok))
    return out


def plot_flip(rows, flip, title):
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    fig.suptitle(f'{title}, flip={flip}')
    for label, _, _ in VARIANTS:
        sel = sorted((r for r in rows if r['flip'] == flip and r['variant'] == label),
                     key=lambda r: r['time'])
        if not sel:
            continue
        t = [datetime.datetime.fromtimestamp(r['time']) for r in sel]
        c = np.array([r['chi2'] / r['ndf'] if r['ndf'] > 0 else np.nan for r in sel])
        P, dP = np.array([r['P'] for r in sel]), np.array([r['P_err'] for r in sel])
        Q, dQ = np.array([r['Q'] for r in sel]), np.array([r['Q_err'] for r in sel])
        axes[0].plot(t, c, '.-', ms=3, lw=0.7, label=f'{label}: ⟨χ²/ndf⟩={np.nanmean(c):.3f}')
        axes[1].errorbar(t, P, dP, fmt='.', ms=3, lw=0.6, label=f'{label}: ⟨P⟩={np.nanmean(P):.3f}')
        axes[2].errorbar(t, Q, dQ, fmt='.', ms=3, lw=0.6, label=f'{label}: ⟨Q⟩={np.nanmean(Q):.3f}')
    for ax, name in zip(axes, ['χ²/ndf', 'P', 'Q']):
        ax.set_ylabel(name)
        ax.grid(alpha=0.4)
        ax.legend(fontsize=9, ncol=4, loc='upper left')
    axes[-1].set_xlabel('время')
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    fig.tight_layout()
    return fig


def main():
    p = argparse.ArgumentParser('scan.py', description=__doc__.split('\n\n')[0])
    p.add_argument('--data', help="Шаблон файлов, например '/data/polarized/*_hist.npz'")
    p.add_argument('--eps-file', dest='eps_file', default=os.path.join(HERE, '..', 'data', 'epsilon.txt'))
    p.add_argument('--params', default=os.path.join(HERE, 'fit_method3.yml'))
    p.add_argument('--group', type=int, default=10, help='Файлов в группе (по умолчанию 10)')
    p.add_argument('--flips', nargs='+', choices=FLIPS, default=list(FLIPS))
    p.add_argument('--legacy-shift', dest='legacy', action='store_true',
                   help='Воспроизвести ошибку fftshift в свёртке (daq v1.3.0 … 3beff47)')
    p.add_argument('--jobs', type=int, default=len(os.sched_getaffinity(0)))
    p.add_argument('--outdir', default='.')
    p.add_argument('--tag', default='scan', help='Префикс имён выходных файлов')
    p.add_argument('--replot', metavar='CSV')
    args = p.parse_args()

    import matplotlib
    matplotlib.use('Agg')
    os.makedirs(args.outdir, exist_ok=True)

    if args.replot:
        rows = load_csv(args.replot)
        title = os.path.basename(args.replot)
    else:
        if not args.data:
            sys.exit('Нужен --data или --replot')
        import yaml
        with open(args.params) as f:
            padding = tuple(yaml.safe_load(f).get('padding', (22, 16)))
        groups = make_groups(list_files(args.data), args.group)
        if not groups:
            sys.exit(f'Нет полных групп по шаблону {args.data}')
        print(f'Групп по {args.group}: {len(groups)}, отражения: {" ".join(args.flips)}, '
              f'подгонок: {len(groups) * len(args.flips) * len(VARIANTS)}, процессов: {args.jobs}'
              + (', legacy-shift' if args.legacy else ''))
        rows, t0 = [], time.time()
        with ProcessPoolExecutor(args.jobs, initializer=_init,
                                 initargs=(args.eps_file, args.flips, load_model_params(args.params),
                                           padding, args.legacy)) as ex:
            for i, r in enumerate(ex.map(_fit_group, groups), 1):
                rows.extend(r)
                print(f'\r{i}/{len(groups)} групп, {time.time() - t0:.0f} с', end='', flush=True)
        print()
        csv_path = os.path.join(args.outdir, f'{args.tag}.csv')
        save_csv(rows, csv_path)
        print(csv_path)
        title = f'{len(groups)} групп по {args.group} файлов, метод 3' + (' (legacy-shift)' if args.legacy else '')

    print(f'{"flip":4s} {"вариант":13s} {"χ²/ndf":>7s} {"⟨P⟩":>8s} {"±":>6s} {"⟨Q⟩":>8s} {"±":>6s} невал')
    for (flip, label), (c, P, dP, Q, dQ, nb) in summary(rows).items():
        print(f'{flip:4s} {label:13s} {c:7.4f} {P:8.4f} {dP:6.4f} {Q:8.4f} {dQ:6.4f} {nb}')

    for flip in [f for f in FLIPS if any(r['flip'] == f for r in rows)]:
        out = os.path.join(args.outdir, f'{args.tag}_flip-{flip}.png')
        plot_flip(rows, flip, title).savefig(out, dpi=110)
        print(out)


if __name__ == '__main__':
    main()
