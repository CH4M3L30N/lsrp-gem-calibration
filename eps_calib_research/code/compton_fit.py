"""
compton_fit.py — автономная копия метода подгонки 3 (деконволюция Винера) из daq
(lib/fit_methods/fit_method_base.py + fit_method3.py, состояние после 3beff47)
и обвязка make_fit из spotfit.py. Не зависит от остального кода daq.

Модель: восстановить функцию пучка B из суммы L+R делением в фурье-области
на сечение Комптона C0 (регуляризация Винера), свернуть B с C0 и C1 и сравнить
разностный канал: χ² по D1·CB0 − D0·CB1.

legacy_shift=True воспроизводит ошибку правки 3bfe279 (26.01.2026–25.11.2026):
fftshift(fB, [1, 1]) применялся до свёртки, и CB на детекторе строилась из
продолжения cb0, а не из данных.
"""

import math

import numpy as np
import yaml
from iminuit import Minuit


def compton_pdf(x, y, E, L, P, V, Q, beta, alpha):
    """Дифференциальное сечение комптоновского рассеяния на детекторе (x, y в мм)."""
    me = 0.5109989461e6
    gamma = E * 1.0e6 / me
    omega = 2.3526413364

    r = np.hypot(x, y)
    phi = np.arctan2(y, x)

    eta = gamma * r / L
    eta2 = np.power(eta, 2.0)
    kappa = 4.0 * gamma * omega / me
    t = 1. + eta2 + kappa

    A = np.power(1.0 + kappa, 2.0) / (1.0 + 0.5 * kappa**2 / (1 + kappa))

    return A / np.power(t, 2.) * (
        1. + 0.5 * (kappa**2.) / (t * (1. + eta2))
        - 2. * (eta / (1. + eta2))**2 * (1.0 - Q * np.cos(2. * (phi - beta)))
        + P * V * eta * kappa / (t * (1. + eta2)) * np.sin(phi - alpha)
    )


PARLIST = ['E', 'L', 'P', 'V', 'Q', 'beta', 'alpha', 'DN', 'k']


class FitMethod3:
    """Метод 3: деконволюция Винера, χ² по разностному каналу D1·CB0 − D0·CB1."""

    def __init__(self, xy_centers, data, padding=(22, 16), legacy_shift=False):
        self.x = xy_centers
        self.raw_data_left, self.raw_data_right = (np.asarray(a, float) for a in data)
        self.shape = self.raw_data_left.shape
        self.padding = tuple(padding)
        self.ext_shape = (self.shape[0] + 2 * self.padding[0], self.shape[1] + 2 * self.padding[1])
        self.bad_mask = (self.raw_data_left <= 0) & (self.raw_data_right <= 0)
        self.xx, self.yy = self._extend_grid2(self.x[0], self.x[1], self.padding)
        self.legacy_shift = legacy_shift

        self.parlist = PARLIST
        self.minuit = Minuit(self, **dict.fromkeys(PARLIST, 1.0))
        self.minuit.print_level = 0
        self.minuit.errordef = 1
        self.minuit.tol = 10.0
        self.cb0 = np.zeros(self.ext_shape)

    # ── вспомогательные ──

    @staticmethod
    def fftshift(data, phases):
        """Умножение на exp(−iπ(i·φy + j·φx)); при [1, 1] — сдвиг на полпериода."""
        idx = np.indices(np.shape(data))
        return data * np.exp(-1.0j * np.pi * (idx[0] * phases[0] + idx[1] * phases[1]))

    def shrink(self, data):
        py, px = self.padding
        ly, lx = self.shape
        return data[py:py + ly, px:px + lx]

    @staticmethod
    def extend_from_base(data, base):
        new = base.copy()
        p = ((base.shape[0] - data.shape[0]) // 2, (base.shape[1] - data.shape[1]) // 2)
        new[p[0]:-p[0], p[1]:-p[1]] = data
        return new

    @staticmethod
    def _extend_grid1(x, n):
        step = x[1] - x[0]
        x_left = np.linspace(x[0] - n * step, x[0], num=n, endpoint=False)
        x_right = np.linspace(x[-1] + step, x[-1] + (n + 1) * step, num=n, endpoint=False)
        return np.concatenate((x_left, x, x_right))

    def _extend_grid2(self, x, y, padding):
        return np.meshgrid(self._extend_grid1(x, padding[1]), self._extend_grid1(y, padding[0]))

    def _inpaint(self, data):
        """Плохие каналы — среднее хороших соседей (только для восстановления B)."""
        if not np.any(self.bad_mask):
            return data
        result = data.copy()
        for iy, ix in zip(*np.where(self.bad_mask)):
            y0, y1 = max(0, iy - 1), min(data.shape[0], iy + 2)
            x0, x1 = max(0, ix - 1), min(data.shape[1], ix + 2)
            good = data[y0:y1, x0:x1][~self.bad_mask[y0:y1, x0:x1]]
            result[iy, ix] = np.mean(good) if len(good) > 0 else 0.0
        return result

    @staticmethod
    def calc_chi2(data, fit, error):
        with np.errstate(divide='ignore', invalid='ignore'):   # error = 0 у плохих каналов
            return np.sum(np.where(error > 0, np.power((data - fit) / error, 2.0), 0.0))

    # ── χ² ──

    def __call__(self, E, L, P, V, Q, beta, alpha, DN, k):
        NL = self.N * (1.0 + 0.5 * DN)
        NR = self.N * (1.0 - 0.5 * DN)
        if self.tied_VQ:
            V = np.sqrt(1. - Q * Q)

        self.compton_left = compton_pdf(self.xx, self.yy, E, L, P, V, Q, beta, alpha)
        self.compton_right = compton_pdf(self.xx, self.yy, E, L, P, -V, -Q, beta, alpha)
        self.compton_sum = self.compton_left + self.compton_right
        self.compton_diff = self.compton_left - self.compton_right

        self.data_left = self.raw_data_left / NL
        self.data_right = self.raw_data_right / NR
        self.data_sum = self.data_left + self.data_right
        self.data_diff = self.data_left - self.data_right

        fC0 = np.fft.fft2(self.compton_sum)
        fC1 = np.fft.fft2(self.compton_diff)
        fD0 = np.fft.fft2(self.extend_from_base(self._inpaint(self.data_sum), self.cb0))

        fC02 = np.abs(fC0)**2
        fB = fD0 * np.conj(fC0) / (fC02 + k * np.sum(fC02) + 1e-15)

        # B = D ⊘ C имеет начало в индексе 0: свёртка с центрированной C даёт
        # центрированную CB. Сдвиг на полпериода нужен только для показа B.
        fB_conv = self.fftshift(fB, [1.0, 1.0]) if self.legacy_shift else fB
        CB0 = np.real(np.fft.ifft2(fC0 * fB_conv))
        CB1 = np.real(np.fft.ifft2(fC1 * fB_conv))
        self.CB0 = CB0.copy()
        self.CB1 = CB1.copy()
        self.beam_shape = self.shrink(np.real(np.fft.ifft2(self.fftshift(fB, [1.0, 1.0]))))

        D0, D1 = self.data_sum, self.data_diff
        CB0, CB1 = self.shrink(CB0), self.shrink(CB1)

        self.fit_diff = D0 * CB1
        self.data_diff_cp = D1 * CB0
        self.data_diff_error = np.sqrt(np.power(CB0 - CB1, 2.0) * self.data_left / NL
                                       + np.power(CB0 + CB1, 2.0) * self.data_right / NR)
        self.data_diff_error[self.bad_mask] = 0.0
        self.fit_sum = CB0

        chi2 = self.calc_chi2(self.data_diff_cp, self.fit_diff, self.data_diff_error)
        chi2 += ((L - self.L0) / self.Lerror)**2
        return 1e100 if np.isnan(chi2) else chi2

    # ── подгонка ──

    def setup(self, model_params):
        """Начальные значения/ошибки/пределы/фиксация: {имя: [знач, ошибка, [мин, макс], фикс]}."""
        for p, (val, err, lim, fix) in model_params.items():
            if p not in PARLIST:
                continue
            self.minuit.values[p] = val
            self.minuit.errors[p] = err
            self.minuit.limits[p] = lim
            self.minuit.fixed[p] = fix
        self._fixed_k = self.minuit.fixed['k']
        self.Lerror = self.minuit.errors['L']
        self.L0 = self.minuit.values['L']
        self.cb0 = np.zeros(self.ext_shape)
        self.tied_VQ = self.minuit.fixed['V'] and abs(self.minuit.values['V']) < 1e-5
        self.N = 0.5 * np.amax(self.raw_data_left + self.raw_data_right)

    def fit(self):
        def migrad():
            self.minuit.migrad()
            self.cb0 = self.CB0.copy()   # продолжение суммы за край детектора — с прошлого шага

        self.minuit.fixed['k'] = True
        for _ in range(10):
            migrad()
        self.minuit.fixed['k'] = self._fixed_k
        self.minuit.strategy = 2
        migrad()
        self.minuit.hesse()

        if self.tied_VQ:
            Q = self.minuit.values['Q']
            V = np.sqrt(1.0 - Q**2)
            self.minuit.values['V'] = V
            self.minuit.errors['V'] = abs(Q / V * self.minuit.errors['Q'])
        n_bad = int(np.sum(self.bad_mask))
        self.ndf = len(self.x[0]) * len(self.x[1]) - self.minuit.nfit - n_bad
        self.chi2 = self.minuit.fval
        return self.minuit


def load_model_params(path):
    with open(path) as f:
        return yaml.safe_load(f)['model_params']


def centers(edges):
    edges = np.asarray(edges, float)
    return (edges[1:] + edges[:-1]) / 2


def make_fit(h, model_params, padding=(22, 16), legacy_shift=False):
    """Подгонка гистограмм h = {'hc_l', 'hc_r', 'xc', 'yc', 'vepp4E'} методом 3.

    Энергия E < 1000 в model_params берётся из h['vepp4E']. После подгонки beta
    приводится к [0, π/2) (модель инвариантна к (β,Q)→(β+kπ,Q) и (β,Q)→(β+π/2,−Q)).
    """
    mp = {k: list(v) for k, v in model_params.items()}
    if mp['E'][0] < 1000:
        mp['E'][0] = float(h['vepp4E'])
    fm = FitMethod3([centers(h['xc']), centers(h['yc'])], (h['hc_l'], h['hc_r']),
                    padding=padding, legacy_shift=legacy_shift)
    fm.setup(mp)
    fm.fit()

    m = fm.minuit
    if not m.fixed['beta']:
        b = ((m.values['beta'] + math.pi / 2) % math.pi) - math.pi / 2
        if b < 0 and not m.fixed['Q']:
            b += math.pi / 2
            m.values['Q'] = -m.values['Q']
        m.values['beta'] = b
    return fm
