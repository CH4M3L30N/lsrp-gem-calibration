import numpy as np
import matplotlib.pyplot as plt

# ---------- 1. Чтение данных ----------
data = np.loadtxt('epsilon.txt', comments='#')
# столбцы: 0=x, 1=y, 2=eps, 3=sigma_stat, 4=sigma_sys, 5=sigma_tot, 6=dead_flag, 7=b

eps      = data[:, 2]
dead     = data[:, 6]

# ---------- 2. Отбор "живых" каналов с eps > 0 ----------
mask = (dead == 0) & (eps > 0)
eps_good = eps[mask]

# ---------- 3. Статистика ----------
mean = np.mean(eps_good)
rms  = np.sqrt(np.mean(eps_good**2))          # RMS = sqrt(<eps^2>)
std  = np.std(eps_good, ddof=1)               # стандартное отклонение
rms_centered = np.sqrt(np.mean((eps_good - mean)**2))  # RMS относительно среднего = std (ddof=0)

print(f"N = {len(eps_good)}")
print(f"Mean = {mean:.6f}")
print(f"RMS  = {rms:.6f}   (sqrt(<eps^2>))")
print(f"Std  = {std:.6f}   (ddof=1)")
print(f"RMS(centered) = {rms_centered:.6f}")
print(f"Min = {eps_good.min():.6f}, Max = {eps_good.max():.6f}")

# ---------- 4. Гистограмма ----------
fig, ax = plt.subplots(figsize=(8, 5))

bins = np.linspace(0.6, 1.4, 41)   # подберите диапазон под ваши данные
ax.hist(eps_good, bins=bins, histtype='stepfilled',
        alpha=0.6, color='steelblue', edgecolor='black', label='epsilon')

ax.axvline(mean, color='red',   lw=2, label=f'Mean = {mean:.4f}')
ax.axvline(mean + rms, color='green', ls='--', lw=1.5, label=f'STD = {std:.4f}')
ax.axvline(mean - rms, color='green', ls='--', lw=1.5)

ax.set_xlim(0.5, 1.5)
ax.set_xlabel('epsilon')
ax.set_ylabel('N')
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('eps_hist.png', dpi=150)
plt.show()
