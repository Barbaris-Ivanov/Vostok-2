import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

root = Path(__file__).resolve().parent

model = pd.read_csv(root / 'simulation_results_v6/full_mission.csv')
ksp = pd.read_csv(root / 'vostok2_telemetry_1797621562.csv')
capsule = pd.read_csv(root / 'simulation_results_v6/capsule_after_eva.csv')

output = root / 'Graphs'
output.mkdir(exist_ok=True)


# Графики параметров полёта
def graph(column, label, name, scale=1, end=None):
    plt.figure(figsize=(10, 5))

    for data, title in [(model, 'Модель'), (ksp, 'KSP')]:
        if end is not None:
            data = data[data.time <= end]
        plt.plot(data.time / 60, data[column] / scale, label=title)

    # Расчёт погрешности
    m = model[model.time.between(ksp.time.min(), ksp.time.max())]

    if end is not None:
        m = m[m.time <= end]

    values = np.interp(m.time, ksp.time, ksp[column])
    error = np.abs(m[column] - values)

    plt.plot(m.time / 60, error / scale,
             'r--', label='Погрешность')

    plt.xlabel('Время, мин')
    plt.ylabel(label)
    plt.grid()
    plt.legend()
    plt.tight_layout()
    plt.savefig(output / (name + '.png'), dpi=200)
    plt.close()


graph('altitude', 'Высота, км', 'height', 1000)
graph('surface_speed', 'Скорость, м/с', 'speed')
graph('mass', 'Масса, кг', 'mass')
graph('thrust', 'Тяга, кН', 'thrust', 1000, 300)
graph('dynamic_pressure', 'Скоростной напор, кПа', 'pressure', 1000, 300)
graph('apoapsis', 'Апоцентр, км', 'apoapsis', 1000, 300)
graph('periapsis', 'Перицентр, км', 'periapsis', 1000, 300)


# Общее сравнение результатов миссии
a = model[model.phase == 'ORBITAL_FLIGHT'].iloc[0]
b = ksp[ksp.phase == 'ORBITAL FLIGHT'].iloc[0]


def period(row):
    r = 600000 + (row.apoapsis + row.periapsis) / 2
    return 2 * np.pi * np.sqrt(r**3 / 3.5316e12)


parameters = [
    ('Апоцентр', a.apoapsis, b.apoapsis),
    ('Перицентр', a.periapsis, b.periapsis),
    ('Период обращения', period(a), period(b)),
    ('Время выхода на орбиту', a.time, b.time),
    ('Масса на орбите', a.mass, b.mass),
    ('Продолжительность миссии', model.time.iloc[-1], ksp.time.iloc[-1])
]

errors = [abs(m - k) / abs(k) * 100 for _, m, k in parameters]

plt.figure(figsize=(10, 5))
bars = plt.barh([p[0] for p in parameters], errors)
plt.bar_label(bars, fmt='%.2f%%', padding=4)
plt.xlabel('Относительная погрешность, %')
plt.title('Сравнение результатов модели и KSP')
plt.grid(axis='x', alpha=0.3)
plt.margins(x=0.2)
plt.tight_layout()
plt.savefig(output / 'comparison.png', dpi=200)
plt.close()


# Трёхмерная траектория
ax = plt.figure(figsize=(10, 10)).add_subplot(
    projection='3d', computed_zorder=False)

# Поверхность планеты
R = 600
u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 60),
                   np.linspace(0, np.pi, 30))

ax.plot_surface(R * np.cos(u) * np.sin(v),
                R * np.sin(u) * np.sin(v),
                R * np.cos(v),
                color='steelblue', alpha=0.15, zorder=1)

# Траектории
ax.plot(model.x / 1000, model.y / 1000, model.z / 1000,
        color='orange', label='Модель', zorder=2)

ax.scatter(ksp.x / 1000, ksp.z / 1000, ksp.y / 1000,
           color='blue', s=2, label='KSP', zorder=3)

ax.plot(capsule.x / 1000, capsule.y / 1000, capsule.z / 1000,
        color='green', linewidth=3, label='Капсула (модель)', zorder=4)

# Начало и конец траектории капсулы
for i, marker in [(0, 'o'), (-1, 'X')]:
    ax.scatter(capsule.x.iloc[i] / 1000,
               capsule.y.iloc[i] / 1000,
               capsule.z.iloc[i] / 1000,
               color='green', marker=marker, s=60, zorder=5)

ax.set(xlabel='X, км', ylabel='Y, км', zlabel='Z, км',
       xlim=(-1200, 1200), ylim=(-1200, 1200), zlim=(-1200, 1200))

ax.set_box_aspect((1, 1, 1))
ax.view_init(elev=35, azim=45)
ax.set_title('Пространственная траектория полёта')
ax.legend()

plt.tight_layout()
plt.savefig(output / 'trajectory.png', dpi=200)
plt.close()

print('Все графики построены')