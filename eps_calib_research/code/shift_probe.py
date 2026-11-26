#!/usr/bin/env python3
"""
shift_probe.py — откуда берётся модель CB на детекторе: из данных или из продолжения cb0.

Свёртка линейна по продолжённой сумме D0ext = [данные на детекторе] + [cb0 вне его],
поэтому CB раскладывается на вклад данных и вклад cb0. Сравниваются свёртка
по несдвинутому fB (исправленный метод) и по сдвинутому на полпериода (ошибка
2026 г.). Также: положение максимумов C0 и B, тест чувствительности асимметрии
модели к искажению данных при фиксированном cb0.

    python shift_probe.py --data '/путь/*_hist.npz' [--files 10]
"""

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)

from compton_fit import FitMethod3, centers, load_model_params, make_fit  # noqa: E402
from hist_io import list_files, read_group  # noqa: E402


def main():
    p = argparse.ArgumentParser('shift_probe.py')
    p.add_argument('--data', required=True)
    p.add_argument('--files', type=int, default=10, help='Сколько первых файлов суммировать')
    p.add_argument('--params', default=os.path.join(HERE, 'fit_method3.yml'))
    args = p.parse_args()
    mp = load_model_params(args.params)

    h = read_group(list_files(args.data)[:args.files])
    for legacy in (True, False):
        print(f'\n=== {"со сдвигом (ошибка 2026 г.)" if legacy else "без сдвига (исправлено)"} ===')
        fm = make_fit(h, mp, legacy_shift=legacy)
        v = [fm.minuit.values[q] for q in fm.parlist]
        k = fm.minuit.values['k']
        fm(*v)
        print(f'подгонка: χ²/ndf = {fm.chi2 / fm.ndf:.3f}, P = {v[2]:.4f}, Q = {v[4]:.4f}')
        C0 = fm.compton_sum
        if legacy:
            iy, ix = np.unravel_index(np.argmax(C0), C0.shape)
            print(f'сетка {C0.shape}; максимум C0 в ячейке ({iy},{ix}) — центр массива')
        D0 = fm.data_sum
        m = ~fm.bad_mask & (D0 > 0.05 * D0.max())
        fC0, fC1 = np.fft.fft2(C0), np.fft.fft2(fm.compton_diff)
        fC02 = np.abs(fC0)**2

        def conv(ext):
            fB = np.fft.fft2(ext) * np.conj(fC0) / (fC02 + k * np.sum(fC02) + 1e-15)
            fBc = fm.fftshift(fB, [1., 1.]) if legacy else fB
            return (fm.shrink(np.real(np.fft.ifft2(fC0 * fBc))),
                    fm.shrink(np.real(np.fft.ifft2(fC1 * fBc))), fB)

        zero = np.zeros_like(fm.cb0)
        d0, d1, fB = conv(fm.extend_from_base(fm._inpaint(D0), zero))
        b0, b1, _ = conv(fm.extend_from_base(np.zeros_like(D0), fm.cb0))
        if legacy:
            B = np.real(np.fft.ifft2(fB))
            by, bx = np.unravel_index(np.argmax(B), B.shape)
            print(f'B = D ⊘ C без сдвига: максимум в ячейке ({by},{bx}) — начало координат (с учётом периодичности)')
        print(f'CB0 на детекторе: rms вклада данных {np.std(d0[m]):.3g}, вклада cb0 {np.std(b0[m]):.3g}')
        print(f'Σ CB0(только данные) / Σ D0 на детекторе = {d0[m].sum() / D0[m].sum():.3g}')

        # чувствительность асимметрии модели к данным при фиксированном cb0
        rng = np.random.default_rng(1)
        A_ref = (fm.shrink(fm.CB1) / fm.shrink(fm.CB0))
        cb_fixed = fm.cb0.copy()
        for lab, f in [('шум 30 %', np.abs(1 + 0.3 * rng.standard_normal(D0.shape))),
                       ('градиент по x ±50 %', np.tile(np.linspace(0.5, 1.5, D0.shape[1]), (D0.shape[0], 1)))]:
            ft = FitMethod3([centers(h['xc']), centers(h['yc'])], (h['hc_l'] * f, h['hc_r'] * f),
                            legacy_shift=legacy)
            mp2 = {q: list(x) for q, x in mp.items()}
            mp2['E'][0] = v[0]
            ft.setup(mp2)
            ft.cb0 = cb_fixed * (fm.N / ft.N)
            ft(*v)
            A = ft.shrink(ft.CB1) / ft.shrink(ft.CB0)
            print(f'  {lab}: изменение асимметрии модели CB1/CB0, rms = {np.std((A - A_ref)[m]):.2e}')


if __name__ == '__main__':
    main()
