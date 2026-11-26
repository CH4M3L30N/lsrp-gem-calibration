"""
hist_io.py — чтение файлов <время>_hist.npz (выход preprocess в daq) и объединение
в группы. Аналог read_batch из spotfit.py; не зависит от daq.

Ключи файла: hc_l, hc_r (20×32, счета для двух спиральностей), xc, yc (края падов, мм),
env_params (словарь: begintime, endtime, vepp4E, ...).
"""

import datetime
import glob
import os
import re
import statistics

import numpy as np

_TIME_RE = re.compile(r'(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?)')


def file_time(path):
    """Unix-время из имени файла (локальное время)."""
    m = _TIME_RE.search(os.path.basename(path))
    if not m:
        raise ValueError(f'В имени нет времени: {path}')
    return datetime.datetime.fromisoformat(m.group(1)).timestamp()


def list_files(pattern):
    """Файлы по шаблону, отсортированные по времени из имени."""
    return sorted(glob.glob(pattern), key=file_time)


def make_groups(files, n):
    """Группы по n файлов подряд; неполная последняя группа отбрасывается."""
    groups = [files[i:i + n] for i in range(0, len(files), n)]
    if groups and len(groups[-1]) < n:
        groups.pop()
    return groups


def read_group(files):
    """Сумма гистограмм группы файлов.

    Возвращает dict: hc_l, hc_r (float), xc, yc, begintime (первого файла),
    endtime (последнего), vepp4E (медиана по файлам).
    """
    hl = hr = None
    env = []
    xc = yc = None
    for f in files:
        d = np.load(f, allow_pickle=True)
        l, r = np.asarray(d['hc_l'], float), np.asarray(d['hc_r'], float)
        hl = l if hl is None else hl + l
        hr = r if hr is None else hr + r
        env.append(d['env_params'].item())
        if xc is None:
            xc, yc = np.asarray(d['xc']), np.asarray(d['yc'])
    return dict(hc_l=hl, hc_r=hr, xc=xc, yc=yc,
                begintime=float(env[0]['begintime']), endtime=float(env[-1]['endtime']),
                vepp4E=statistics.median(e['vepp4E'] for e in env))
