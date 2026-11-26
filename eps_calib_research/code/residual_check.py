#!/usr/bin/env python3
"""
residual_check.py — проверка гипотезы «неучтённая эффективность падов ε уходит
в восстановленную функцию пучка B» по картам остатков асимметрии (метод 3).

Модель метода: D = B∗C; реальность: D = ε·(B∗C). Пусть g = B∗C₀ — истинная
сумма L+R, h — ядро с h∗C₀ = C₁. Пучок восстанавливается из суммы, поэтому
CB₀ ≈ ε·g, а модель разности CB₁ = h∗(ε·g) вместо ε·(h∗g).

Для каждой группы:
  1) подгонка без поправки (dead-каналы обнулены) → r_data = D₁/D₀ − CB₁/CB₀;
  2) при тех же параметрах модель на D/ε → r_pred = CB₁′/CB₀′ − CB₁/CB₀.
Обе модели стартуют из cb0 подгонки и делают одно обновление cb0 (cb0 — продолжение
суммы за край детектора, зависит от истории migrad). Контроль: при ε ≡ 1 r_pred = 0.
Средние карты (веса 1/σ²): корреляция, наклон r_data = a·r_pred, χ² до/после.

    python residual_check.py --data '/путь/*_hist.npz' --eps-file epsilon.txt --flip y --group 10
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)

from compton_fit import FitMethod3, centers, load_model_params, make_fit  # noqa: E402
from gem_calib import FLIPS, X_EDGES, Y_EDGES, apply_calib, read_calib  # noqa: E402
from hist_io import list_files, make_groups, read_group  # noqa: E402

_W = {}


def _init(eps_file, flip, mp, padding, legacy, eps_one):
    calib = read_calib(eps_file, flip=flip)
    if eps_one:
        calib.eps[:] = 1.0
    _W.update(calib=calib, mp=mp, padding=padding, legacy=legacy)


def _model(fm, values):
    """(D0, D1, CB0, CB1, σ_r) на детекторе после одного обновления cb0."""
    pars = [values[p] for p in fm.parlist]
    fm(*pars)
    fm.cb0 = fm.CB0.copy()
    fm(*pars)
    D0, D1 = fm.data_sum, fm.data_diff
    CB0, CB1 = fm.shrink(fm.CB0), fm.shrink(fm.CB1)
    with np.errstate(divide='ignore', invalid='ignore'):
        sig = fm.data_diff_error / np.abs(D0 * CB0)
    return D0, D1, CB0, CB1, sig


def _group(paths):
    calib = _W['calib']
    h = read_group(paths)
    hu = apply_calib(dict(h), calib)
    hc = apply_calib(dict(h), calib, apply_eps=True)
    fm_u = make_fit(hu, _W['mp'], _W['padding'], _W['legacy'])
    values = {p: fm_u.minuit.values[p] for p in fm_u.parlist}
    cb0_fit = fm_u.cb0.copy()
    D0, D1, CB0, CB1, sig = _model(fm_u, values)

    fm_c = FitMethod3([centers(hc['xc']), centers(hc['yc'])], (hc['hc_l'], hc['hc_r']),
                      padding=_W['padding'], legacy_shift=_W['legacy'])
    mp = {k: list(v) for k, v in _W['mp'].items()}
    mp['E'][0] = values['E']
    fm_c.setup(mp)
    fm_c.cb0 = cb0_fit * (fm_u.N / fm_c.N)
    _, _, CB0c, CB1c, _ = _model(fm_c, values)

    S = hu['hc_l'] + hu['hc_r']
    with np.errstate(divide='ignore', invalid='ignore'):
        r_data = D1 / D0 - CB1 / CB0
        r_pred = CB1c / CB0c - CB1 / CB0
    good = (~fm_u.bad_mask & (S > 0.02 * S.max()) & np.isfinite(sig) & (sig > 0)
            & np.isfinite(r_data) & np.isfinite(r_pred))
    w = np.where(good, 1.0 / np.where(good, sig, 1.0)**2, 0.0)
    r_data, r_pred = np.where(good, r_data, 0.0), np.where(good, r_pred, 0.0)
    return dict(w=w, wr=w * r_data, wp=w * r_pred, n=int(good.sum()),
                chi2_0=float(np.sum(w * r_data**2)), chi2_1=float(np.sum(w * (r_data - r_pred)**2)),
                chi2_fit=float(fm_u.chi2), ndf=int(fm_u.ndf), valid=bool(fm_u.minuit.valid))


def _heat(ax, data, mask, title, vmax):
    import matplotlib.pyplot as plt
    cm = plt.get_cmap('seismic').copy()
    cm.set_bad('lightgrey')
    im = ax.imshow(np.ma.masked_where(~mask, data), cmap=cm, vmin=-vmax, vmax=vmax,
                   interpolation='none', origin='lower',
                   extent=[X_EDGES[0], X_EDGES[-1], Y_EDGES[0], Y_EDGES[-1]])
    ax.set_aspect('equal')
    ax.set_title(title, fontsize=10)
    ax.set_xlabel('x, мм')
    ax.set_ylabel('y, мм')
    ax.figure.colorbar(im, ax=ax, orientation='horizontal', pad=0.22, shrink=0.85)


def main():
    p = argparse.ArgumentParser('residual_check.py', description='Карта остатков против предсказания от ε')
    p.add_argument('--data', required=True)
    p.add_argument('--eps-file', dest='eps_file', default=os.path.join(HERE, '..', 'data', 'epsilon.txt'))
    p.add_argument('--params', default=os.path.join(HERE, 'fit_method3.yml'))
    p.add_argument('--flip', choices=FLIPS, default='y')
    p.add_argument('--group', type=int, default=10)
    p.add_argument('--legacy-shift', dest='legacy', action='store_true')
    p.add_argument('--eps-one', action='store_true', help='Контроль: ε ≡ 1 (r_pred должен быть 0)')
    p.add_argument('--jobs', type=int, default=len(os.sched_getaffinity(0)))
    p.add_argument('--outdir', default='.')
    p.add_argument('--tag', default='residual')
    args = p.parse_args()

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import yaml

    with open(args.params) as f:
        padding = tuple(yaml.safe_load(f).get('padding', (22, 16)))
    groups = make_groups(list_files(args.data), args.group)
    print(f'Групп по {args.group}: {len(groups)}, flip={args.flip}'
          + (', legacy-shift' if args.legacy else '') + (', ε≡1' if args.eps_one else ''))
    res, t0 = [], time.time()
    with ProcessPoolExecutor(args.jobs, initializer=_init,
                             initargs=(args.eps_file, args.flip, load_model_params(args.params),
                                       padding, args.legacy, args.eps_one)) as ex:
        for i, r in enumerate(ex.map(_group, groups), 1):
            res.append(r)
            print(f'\r{i}/{len(groups)} групп, {time.time() - t0:.0f} с', end='', flush=True)
    print()

    W = sum(r['w'] for r in res)
    good = W > 0
    Wg = np.where(good, W, 1.0)
    R_data = np.where(good, sum(r['wr'] for r in res) / Wg, 0.0)
    R_pred = np.where(good, sum(r['wp'] for r in res) / Wg, 0.0)
    sig_R = np.where(good, 1.0 / np.sqrt(Wg), np.inf)

    x, y, w = R_pred[good], R_data[good], W[good]
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    corr = (np.average((x - mx) * (y - my), weights=w)
            / np.sqrt(np.average((x - mx)**2, weights=w) * np.average((y - my)**2, weights=w)))
    a = float(np.sum(w * x * y) / np.sum(w * x * x)) if np.any(x) else float('nan')
    a_err = float(1 / np.sqrt(np.sum(w * x * x))) if np.any(x) else float('nan')
    n_g = sum(r['n'] for r in res)
    summ = dict(
        groups=len(res), group_size=args.group, flip=args.flip, legacy_shift=args.legacy,
        eps_one=args.eps_one, valid=sum(r['valid'] for r in res), pads=int(good.sum()),
        chi2ndf_fit=sum(r['chi2_fit'] for r in res) / sum(r['ndf'] for r in res),
        rms_r_data=float(np.sqrt(np.average(y**2, weights=w))),
        rms_r_pred=float(np.sqrt(np.average(x**2, weights=w))),
        sigma_mean=float(np.median(sig_R[good])),
        corr=float(corr), slope=a, slope_err=a_err,
        chi2_mean_data=float(np.sum(w * y**2)),
        chi2_mean_minus_pred=float(np.sum(w * (y - x)**2)),
        chi2_mean_minus_apred=float(np.sum(w * (y - a * x)**2)) if np.isfinite(a) else float('nan'),
        chi2n_groups_data=sum(r['chi2_0'] for r in res) / n_g,
        chi2n_groups_minus_pred=sum(r['chi2_1'] for r in res) / n_g,
    )
    for k, v in summ.items():
        print(f'{k:24s} {v:.5g}' if isinstance(v, float) else f'{k:24s} {v}')

    os.makedirs(args.outdir, exist_ok=True)
    with open(os.path.join(args.outdir, f'{args.tag}.json'), 'w') as f:
        json.dump(summ, f, indent=1, ensure_ascii=False)
    np.savez(os.path.join(args.outdir, f'{args.tag}.npz'), R_data=R_data, R_pred=R_pred, sig_R=sig_R, W=W)

    fig = plt.figure(figsize=(16, 10))
    vmax = np.nanpercentile(np.abs(np.concatenate([y, x])), 99)
    aa = a if np.isfinite(a) else 0.0
    _heat(fig.add_subplot(2, 3, 1), R_data, good, 'r_data: D₁/D₀ − CB₁/CB₀ (среднее)', vmax)
    _heat(fig.add_subplot(2, 3, 2), R_pred, good, 'r_pred: предсказание от ε', vmax)
    _heat(fig.add_subplot(2, 3, 3), R_data - aa * R_pred, good, f'r_data − a·r_pred (a={aa:.2f})', vmax)
    _heat(fig.add_subplot(2, 3, 4), R_data / np.where(good, sig_R, 1), good, 'r_data / σ', 5)
    _heat(fig.add_subplot(2, 3, 5), (R_data - aa * R_pred) / np.where(good, sig_R, 1), good,
          '(r_data − a·r_pred) / σ', 5)
    ax = fig.add_subplot(2, 3, 6)
    ax.errorbar(x, y, sig_R[good], fmt='.', ms=3, lw=0.5, alpha=0.6)
    if np.any(x):
        xx = np.array([x.min(), x.max()])
        ax.plot(xx, xx, 'k--', lw=1, label='a = 1')
        ax.plot(xx, a * xx, 'r-', lw=1, label=f'a = {a:.2f}')
        ax.legend()
    ax.set_xlabel('r_pred')
    ax.set_ylabel('r_data')
    ax.grid(alpha=0.4)
    fig.tight_layout()
    out = os.path.join(args.outdir, f'{args.tag}.png')
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == '__main__':
    main()
