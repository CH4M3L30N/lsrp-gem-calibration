#!/usr/bin/env python3
"""
gem_calib.py — калибровка GEM-детектора: относительная эффективность падов (eps)
и фон (b) из текстового файла, рисование карт и поправка гистограмм перед подгонкой.

Формат файла (пробелы, строка-комментарий с '#'):
    x y eps sigma_stat sigma_sys sigma_tot dead_flag b
x = 0..31, y = 0..19 — индексы падов (не мм); dead_flag=1 — канал выключен в детекторе;
b — фон в Гц, сумма для двух поляризаций.

Массивы хранятся в порядке гистограмм hc_l/hc_r: a[y, x], форма (20, 32).
Координаты падов калибровки могут отличаться от принятых в spotfit, поэтому
предусмотрено зеркальное отражение: flip = none | x | y | xy (x → 31−x, y → 19−y).

Поправка для каждой поляризации (L, R) отдельно:
    n' = (n − max(b, 0)·T/2) / eps,  n' < 0 → 0,  dead_flag=1 → 0
T — время накопления, с. Ошибки подгонка считает по дробным n' как по пуассоновским.

Запуск отдельно — рисование карт:
    python lib/gem_calib.py tmp/epsilon.txt [--flip x] [--save DIR]
Подбор отражения по нулям выключенных каналов в сырых гистограммах (карты не рисуются):
    python lib/gem_calib.py tmp/epsilon.txt --check-hist A_hist.npz [B_hist.npz ...]
"""

import os
import sys
from dataclasses import dataclass

import numpy as np

NX, NY = 32, 20
FLIPS = ('none', 'x', 'y', 'xy')

# Края падов в мм — как в spotfit/preprocess (ChannelMapper.get_grid()['xc'/'yc'])
X_EDGES = np.linspace(-32, 32, num=NX + 1)
Y_EDGES = np.linspace(-10, 10, num=NY + 1)


@dataclass
class GemCalib:
    eps: np.ndarray          # (20, 32) относительная эффективность
    sigma_stat: np.ndarray   # (20, 32) статистическая ошибка eps (nan — нет)
    sigma_sys: np.ndarray
    sigma_tot: np.ndarray
    dead: np.ndarray         # (20, 32) bool, канал выключен в детекторе
    b: np.ndarray            # (20, 32) фон, Гц (сумма L+R)
    path: str = ''
    flip: str = 'none'


def flip_map(a, flip):
    """Зеркальное отражение карты a[y, x]: none | x | y | xy."""
    if flip not in FLIPS:
        raise ValueError(f'Неизвестное отражение "{flip}", допустимо: {", ".join(FLIPS)}')
    if 'x' in flip:
        a = a[:, ::-1]
    if 'y' in flip:
        a = a[::-1, :]
    return np.ascontiguousarray(a)


def read_calib(path, flip='none'):
    """Прочитать файл калибровки, вернуть GemCalib с картами a[y, x] после отражения."""
    d = np.loadtxt(path, comments='#', ndmin=2)
    if d.shape[1] != 8:
        raise ValueError(f'{path}: ожидается 8 колонок, найдено {d.shape[1]}')
    ix = d[:, 0].astype(int)
    iy = d[:, 1].astype(int)
    if ix.min() < 0 or ix.max() >= NX or iy.min() < 0 or iy.max() >= NY:
        raise ValueError(f'{path}: индексы падов вне сетки {NX}×{NY}')

    def to_map(col, fill):
        m = np.full((NY, NX), fill, dtype=float)
        m[iy, ix] = d[:, col]
        return flip_map(m, flip)

    # Пады, которых нет в файле, считаем выключенными
    present = np.zeros((NY, NX), dtype=bool)
    present[iy, ix] = True
    present = flip_map(present, flip)

    calib = GemCalib(
        eps=to_map(2, np.nan),
        sigma_stat=to_map(3, np.nan),
        sigma_sys=to_map(4, np.nan),
        sigma_tot=to_map(5, np.nan),
        dead=(to_map(6, 1) != 0) | ~present,
        b=to_map(7, 0.0),
        path=path,
        flip=flip,
    )
    # Живой канал без разумной эффективности делить нельзя — считаем выключенным
    bad_eps = ~calib.dead & ~(calib.eps > 0)
    calib.dead |= bad_eps
    return calib


def apply_calib(h_dict, calib, apply_eps=False, apply_bg=False, exposure=None):
    """Поправить hc_l, hc_r в h_dict (возвращает тот же словарь).

    Каналы dead обнуляются всегда (тогда подгонка видит тот же набор плохих каналов,
    что и с поправкой). apply_bg: n − max(b,0)·T/2, T = exposure или endtime − begintime.
    apply_eps: деление на eps. Отрицательные результаты обрезаются до 0.
    """
    if apply_bg and exposure is None:
        env = h_dict['env_params']
        exposure = float(env['endtime']) - float(env['begintime'])
    bg = np.clip(np.nan_to_num(calib.b), 0.0, None) * exposure / 2.0 if apply_bg else None

    for key in ('hc_l', 'hc_r'):
        h = np.asarray(h_dict[key])
        if h.shape != calib.dead.shape:
            raise ValueError(f'{key}: форма {h.shape} не совпадает с калибровкой {calib.dead.shape}')
        if apply_bg or apply_eps:
            h = h.astype(float)
            if apply_bg:
                h = np.clip(h - bg, 0.0, None)
            if apply_eps:
                h = np.divide(h, calib.eps, out=np.zeros_like(h), where=~calib.dead)
        else:
            h = h.copy()
        h[calib.dead] = 0
        h_dict[key] = h
    return h_dict


def describe(calib):
    """Короткая сводка для журнала."""
    alive = ~calib.dead
    return (f'калибровка GEM {os.path.basename(calib.path)} (flip={calib.flip}): '
            f'выключено {int(calib.dead.sum())} каналов, '
            f'eps {np.nanmin(calib.eps[alive]):.3f}..{np.nanmax(calib.eps[alive]):.3f}, '
            f'фон Σmax(b,0)={np.clip(calib.b[alive], 0, None).sum():.1f} Гц')


def check_hist(path, hist_files):
    """Подбор отражения: при каком flip каналы dead_flag=1 попадают на нули гистограммы.

    hist_files суммируются (hc_l + hc_r). Выключенный в детекторе канал даёт ноль,
    если preprocess не заменил его средним соседей (impute_broken_ch).
    Возвращает {flip: (совпало, всего_dead, dead_с_счётом[(y,x)], нули_не_dead[(y,x)])}.
    """
    h = None
    for f in hist_files:
        d = np.load(f, allow_pickle=True)
        hf = np.asarray(d['hc_l']) + np.asarray(d['hc_r'])
        h = hf if h is None else h + hf
    zero = h == 0
    result = {}
    for flip in FLIPS:
        dead = read_calib(path, flip=flip).dead
        hit = int((dead & zero).sum())
        dead_nonzero = list(zip(*map(np.ndarray.tolist, np.where(dead & ~zero))))
        zero_alive = list(zip(*map(np.ndarray.tolist, np.where(zero & ~dead))))
        result[flip] = (hit, int(dead.sum()), dead_nonzero, zero_alive)
    return result, int(zero.sum()), float(np.median(h))


def print_check_hist(path, hist_files):
    result, n_zero, med = check_hist(path, hist_files)
    print(f'Гистограмм: {len(hist_files)}, пустых каналов: {n_zero}, медиана счёта (L+R): {med:g}')
    print('flip  dead с нулём')
    for flip, (hit, n_dead, _, _) in result.items():
        print(f'{flip:4s}  {hit}/{n_dead}')
    best = max(result, key=lambda f: result[f][0])
    hit, n_dead, dead_nonzero, zero_alive = result[best]
    print(f'Лучший вариант: --eps-flip {best} ({hit}/{n_dead})')
    if dead_nonzero:
        print(f'  dead со счётом (y,x): {dead_nonzero}')
    if zero_alive:
        print(f'  нули не из dead (y,x): {zero_alive}')
    if hit == 0:
        print('  Совпадений нет: мёртвые каналы, видимо, заменены средним (impute_broken_ch)')


# ───────────────────────────── рисование ─────────────────────────────

def _centers(edges):
    return (edges[1:] + edges[:-1]) / 2


def plot_heatmap(ax, data, dead, title='', cmap='viridis', unit=''):
    """Тепловая карта в мм, геометрия как в spotfit/preprocess (origin lower, aspect equal)."""
    import matplotlib.pyplot as plt
    m = np.ma.masked_where(dead | ~np.isfinite(data), data)
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad('lightgrey')
    im = ax.imshow(m, cmap=cm, interpolation='none', origin='lower',
                   extent=[X_EDGES[0], X_EDGES[-1], Y_EDGES[0], Y_EDGES[-1]])
    ax.set_aspect('equal')
    yy, xx = np.where(dead)
    ax.plot(_centers(X_EDGES)[xx], _centers(Y_EDGES)[yy], 'x', color='k', ms=5, mew=1.0,
            label='dead')
    ax.set_xlabel('x, мм')
    ax.set_ylabel('y, мм')
    ax.set_title(title)
    cb = ax.figure.colorbar(im, ax=ax, orientation='horizontal', pad=0.18, shrink=0.8)
    cb.set_label(unit)
    return im


def plot_3d(ax, data, dead, err=None, title='', zlabel='', cmap='viridis'):
    """Трёхмерная карта: точки в центрах падов, вертикальные отрезки ±err (если задано).
    Масштаб x:y как у пада в мм (2:1), выключенные каналы не рисуются."""
    import matplotlib.pyplot as plt
    xc, yc = np.meshgrid(_centers(X_EDGES), _centers(Y_EDGES))
    ok = ~dead & np.isfinite(data)
    # Поверхность для наглядности (выключенные — разрыв)
    ax.plot_wireframe(xc, yc, np.where(ok, data, np.nan), color='grey', lw=0.3, alpha=0.6)
    sc = ax.scatter(xc[ok], yc[ok], data[ok], c=data[ok], cmap=cmap, s=8, depthshade=False)
    if err is not None:
        e_ok = ok & np.isfinite(err)
        for x, y, z, e in zip(xc[e_ok], yc[e_ok], data[e_ok], err[e_ok]):
            ax.plot([x, x], [y, y], [z - e, z + e], color='k', lw=0.7)
    ax.set_xlim(X_EDGES[0], X_EDGES[-1])
    ax.set_ylim(Y_EDGES[0], Y_EDGES[-1])
    ax.set_box_aspect((X_EDGES[-1] - X_EDGES[0], Y_EDGES[-1] - Y_EDGES[0], 30))
    ax.set_xlabel('x, мм')
    ax.set_ylabel('y, мм')
    ax.set_zlabel(zlabel)
    ax.set_title(title)
    plt.colorbar(sc, ax=ax, shrink=0.5, pad=0.1)
    return sc


def plot_calib(calib, what='eps'):
    """Фигура: тепловая карта + 3D для what = 'eps' (с ±sigma_stat) или 'b' (фон, Гц)."""
    import matplotlib.pyplot as plt
    name = os.path.basename(calib.path)
    if what == 'eps':
        data, err, unit, cmap = calib.eps, calib.sigma_stat, 'eps', 'viridis'
        title = 'Эффективность eps'
    elif what == 'b':
        data, err, unit, cmap = calib.b, None, 'Гц', 'magma'
        title = 'Фон b (L+R)'
    else:
        raise ValueError(what)
    fig = plt.figure(figsize=(16, 7))
    fig.suptitle(f'{title}: {name}, flip={calib.flip}')
    ax2 = fig.add_subplot(1, 2, 1)
    plot_heatmap(ax2, data, calib.dead, title=title, cmap=cmap, unit=unit)
    ax3 = fig.add_subplot(1, 2, 2, projection='3d')
    plot_3d(ax3, data, calib.dead, err=err,
            title=title + (' ± σ_stat' if err is not None else ''), zlabel=unit, cmap=cmap)
    fig.tight_layout()
    return fig


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser('gem_calib.py', description='Карты eps и фона GEM-детектора')
    p.add_argument('file', help='Файл калибровки (x y eps sigma_stat sigma_sys sigma_tot dead_flag b)')
    p.add_argument('--flip', choices=FLIPS, default='none', help='Зеркальное отражение падов')
    p.add_argument('--save', metavar='DIR', help='Сохранить PNG в каталог вместо показа на экране')
    p.add_argument('--check-hist', nargs='+', metavar='HIST', dest='check_hist',
                   help='Подобрать отражение по нулям выключенных каналов в _hist.npz (суммируются); карты не рисуются')
    args = p.parse_args(argv)

    if args.check_hist:
        print_check_hist(args.file, args.check_hist)
        return

    if args.save:
        import matplotlib
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    calib = read_calib(args.file, flip=args.flip)
    print(describe(calib))
    figs = {w: plot_calib(calib, w) for w in ('eps', 'b')}
    if args.save:
        os.makedirs(args.save, exist_ok=True)
        stem = os.path.splitext(os.path.basename(args.file))[0]
        for w, fig in figs.items():
            out = os.path.join(args.save, f'{stem}_{w}_flip-{args.flip}.png')
            fig.savefig(out, dpi=100)
            print(out)
    else:
        plt.show()


if __name__ == '__main__':
    sys.exit(main())
