"""траектория в инерциальной системе с центром Кербина.

Запуск: python trajectory.py
Вход: simulation_results/full_mission.csv, mission_events.csv, ksp_log.csv.
Выход: Graphs/trajectory/ (PNG, 200 dpi).
"""

# ==========================================================================
# 01. БИБЛИОТЕКИ И ТИПЫ
# ==========================================================================

import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle
import numpy as np

# ==========================================================================
# 02. ПУТИ, ФИЗИЧЕСКИЕ КОНСТАНТЫ И ЭТАПЫ ПОЛЁТА
# ==========================================================================

ROOT = Path(__file__).resolve().parent
R = 600.0  # Радиус Кербина, км
H_ATM = 70.0  # Граница атмосферы, км
MU = 3.5316e12  # Гравитационный параметр, м³/с²
BLUE = 'tab:blue'
ORANGE = 'tab:orange'
ASCENT = ('ASCENT_BOOSTERS', 'ASCENT_CORE', 'COAST_TO_ORBIT_BURN',
          'ORBIT_BURN_UPPER', 'ORBIT_BURN_FINAL')
ORBIT = ('ORBITAL_FLIGHT', 'COAST_TO_RETRO')
RETURN = ('RETRO_BURN', 'VACUUM_DESCENT', 'ATMOSPHERIC_DESCENT',
          'EVA_FREE_DESCENT', 'EVA_PARACHUTE')


# ==========================================================================
# 03. ЧТЕНИЕ CSV
# ==========================================================================

def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding='utf-8-sig', newline='') as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f'Нет данных в {path.name}')
    return rows


# ==========================================================================
# 04. СОЗДАНИЕ ГРАФИКА И ИЗОБРАЖЕНИЕ КЕРБИНА
# ==========================================================================

def new_plot(title: str) -> tuple[Figure, Axes]:
    fig, ax = plt.subplots(figsize=(8, 7.5))
    # Одинаковый масштаб осей сохраняет геометрическую форму орбиты.
    ax.set(title=title, xlabel='x, км', ylabel='y, км', aspect='equal')
    # Круги с центром (0, 0): поверхность Кербина и граница атмосферы.
    ax.add_patch(Circle((0, 0), R, facecolor='#dce8f1',
                        edgecolor='#617b91', linewidth=1, label='Кербин'))
    ax.add_patch(Circle((0, 0), R + H_ATM, fill=False,
                        edgecolor='#8c9ca9', linestyle='--', linewidth=1,
                        label='Граница атмосферы'))
    ax.grid(True, alpha=0.25)
    return fig, ax


# ==========================================================================
# 05. МАСШТАБ, ЛИНИИ ТРАЕКТОРИИ И МЕТКИ СОБЫТИЙ
# ==========================================================================

def set_limits(ax: Axes, xy: np.ndarray, margin: float = 25.0) -> None:
    ax.set_xlim(float(xy[:, 0].min()) - margin, float(xy[:, 0].max()) + margin)
    ax.set_ylim(float(xy[:, 1].min()) - margin, float(xy[:, 1].max()) + margin)


def draw_path(ax: Axes, xy: np.ndarray, label: str, style: str = '-',
              width: float = 1.8) -> None:
    if len(xy) < 2:
        raise ValueError(f'Недостаточно точек: {label}')
    ax.plot(xy[:, 0], xy[:, 1], color=BLUE, linestyle=style,
            linewidth=width, label=label, zorder=3)


def mark(ax: Axes, xy: np.ndarray, label: str, offset: tuple[int, int]) -> None:
    point = (float(xy[0]), float(xy[1]))
    ax.scatter(*point, color=BLUE, s=22, zorder=5)
    ax.annotate(label, xy=point, xytext=offset, textcoords='offset points',
                fontsize=8.5, ha='right' if offset[0] < 0 else 'left',
                arrowprops={'arrowstyle': '-', 'color': '#657080', 'lw': 0.8},
                zorder=6)


# ==========================================================================
# 06. ОФОРМЛЕНИЕ И СОХРАНЕНИЕ ГРАФИКОВ
# ==========================================================================

def save_plot(fig: Figure, ax: Axes, path: Path, note: str) -> None:
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.10),
              ncol=2, fontsize=8.5, frameon=False)
    fig.text(0.06, 0.025, note, fontsize=8.5, va='bottom')
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(path, dpi=200, facecolor='white')
    plt.close(fig)
    print(f'  {path.name}')


# ==========================================================================
# 07. ЗАГРУЗКА КООРДИНАТ И ПОДГОТОВКА ДАННЫХ
# ==========================================================================

def make_graphs(results: Path, output: Path) -> None:
    rows = read_csv(results / 'full_mission.csv')
    events = {row['event']: float(row['time_s'])
              for row in read_csv(results / 'mission_events.csv')}
    times = np.array([float(row['time_s']) for row in rows])
    phases = np.array([row['phase'] for row in rows])
    # Считываем три координаты в метрах и переводим их в километры.
    xyz = np.array([[float(row[k]) for k in ('x_m', 'y_m', 'z_m')]
                    for row in rows]) / 1000
    # Для плоской траектории используем только столбцы x и y.
    xy = xyz[:, :2]
    if not np.all(np.isfinite(xyz)) or np.any(np.diff(times) < 0):
        raise ValueError('Некорректные координаты или порядок времени')
    # Убеждаемся, что все точки лежат в плоскости z ≈ 0.
    if not np.allclose(xyz[:, 2], 0, atol=1e-6):
        raise ValueError('Модель не плоская: требуется отдельная 3D-визуализация')
    output.mkdir(parents=True, exist_ok=True)

    def select(group: tuple[str, ...]) -> np.ndarray:
        # Булева маска выбирает координаты нужных этапов полёта.
        return xy[np.isin(phases, group)]

    def event_point(name: str) -> np.ndarray:
        # Ищем индекс записи, ближайшей по времени к событию.
        index = int(np.argmin(np.abs(times - events[name])))
        if abs(times[index] - events[name]) > 1e-5:
            raise ValueError(f'Нет координат события {name}')
        return xy[index]

    ascent, orbit, returning = select(ASCENT), select(ORBIT), select(RETURN)

    # ==========================================================================
    # 08. ПОЛНАЯ ТРАЕКТОРИЯ МИССИИ
    # ==========================================================================

    # 1. Вся миссия. Витки почти совпадают в инерциальной плоскости.
    fig, ax = new_plot('Полная траектория миссии «Восток-2»')
    draw_path(ax, orbit, 'Орбитальный полёт', width=1.2)
    draw_path(ax, ascent, 'Взлёт и выведение', '--', 2.2)
    draw_path(ax, returning, 'Возвращение и спуск', '-.', 2.2)
    mark(ax, event_point('RELEASE'), 'Старт', (-12, -30))
    mark(ax, event_point('ORBIT_ESTABLISHED'), 'Выведение', (10, 15))
    mark(ax, returning[0], 'Торможение', (-10, 10))
    mark(ax, event_point('COSMONAUT_LANDED'), 'Приземление', (15, -12))
    set_limits(ax, xy, 85)
    save_plot(fig, ax, output / '01_trajectory_full.png',
              'Инерциальная плоскость XY. Витки накладываются друг на друга.\n'
              'После EVA показано движение космонавта, а не капсулы.')

    # ==========================================================================
    # 09. ТРАЕКТОРИЯ ВЗЛЁТА И ВЫВЕДЕНИЯ
    # ==========================================================================

    # 2. Увеличение взлёта; одинаковый масштаб обеих осей.
    fig, ax = new_plot('Взлёт и выведение на орбиту')
    draw_path(ax, ascent, 'Математическая модель')
    mark(ax, event_point('RELEASE'), 'Старт', (-10, 12))
    mark(ax, event_point('BOOSTER_SEPARATION'), 'Отделение боковых блоков', (-12, 12))
    mark(ax, event_point('CORE_SEPARATION'), 'Отделение центрального блока', (12, -18))
    mark(ax, event_point('UPPER_SEPARATION'), 'Отделение верхней ступени', (-12, -20))
    mark(ax, event_point('ORBIT_ESTABLISHED'), 'Орбита сформирована', (12, 14))
    set_limits(ax, ascent, 65)
    save_plot(fig, ax, output / '02_trajectory_ascent.png',
              'Координаты из модели. В журнале KSP нет координат для сравнения.')

    # ==========================================================================
    # 10. СРАВНЕНИЕ ФОРМЫ ОРБИТ МОДЕЛИ И KSP
    # ==========================================================================

    # 3. Один виток модели. Ось x направлена к перицентру модели.
    # Вектор эксцентриситета задаёт направление перицентра.
    # Индексы всех записей орбитального участка модели.
    indices = np.flatnonzero(phases == 'ORBITAL_FLIGHT')
    i = int(indices[0])
    # Эквивалентная скалярная запись вектора эксцентриситета.
    x, y, z = (float(value) * 1000 for value in xyz[i])
    vx, vy, vz = (float(rows[i][k]) for k in ('vx_m_s', 'vy_m_s', 'vz_m_s'))
    r_norm = math.hypot(x, y, z)
    v_squared = vx * vx + vy * vy + vz * vz
    rv = x * vx + y * vy + z * vz
    # Вектор эксцентриситета направлен к перицентру; его длина равна e.
    factor = v_squared - MU / r_norm
    ex = (factor * x - rv * vx) / MU
    ey = (factor * y - rv * vy) / MU
    ez = (factor * z - rv * vz) / MU
    ecc_model = math.hypot(ex, ey, ez)
    # Формула vis-viva даёт обратную величину большой полуоси.
    inverse_a = 2 / r_norm - v_squared / MU
    if inverse_a <= 0 or not 1e-8 <= ecc_model < 1:
        raise ValueError('Нужна эллиптическая орбита с определённым перицентром')
    a = 1 / inverse_a
    # Период эллиптической орбиты по третьему закону Кеплера.
    period = 2 * math.pi * math.sqrt(a ** 3 / MU)
    end = times[i] + period
    if end > times[indices[-1]]:
        raise ValueError('В модели нет полного орбитального витка')
    one = indices[times[indices] <= end]
    # Добавляем интерполированную точку точно в конце одного периода.
    coords = np.vstack((xy[one], [np.interp(end, times[indices], xy[indices, j])
                                 for j in (0, 1)]))
    # Находим угол направления перицентра относительно оси x.
    angle = math.atan2(ey, ex)
    rotation = np.array([[np.cos(angle), -np.sin(angle)],
                         [np.sin(angle), np.cos(angle)]])
    # Поворачиваем строки координат так, чтобы перицентр лежал на положительной оси x.
    aligned = coords @ rotation
    fig, ax = new_plot('Сравнение формы установившейся орбиты')
    draw_path(ax, aligned, 'Один виток модели')
    ksp_path = results / 'ksp_log.csv'
    ksp_xy = np.empty((0, 2))
    if ksp_path.is_file():
        log = read_csv(ksp_path)
        stable = [row for row in log if float(row['mission_time_s']) > 600
                  and float(row['stage']) == 2
                  and float(row['periapsis_altitude_m']) >= 70000]
        if stable:
            # Берём медианы высот апсид KSP и переводим их в радиусы в километрах.
            rp = R + float(np.median([float(row['periapsis_altitude_m']) for row in stable])) / 1000
            ra = R + float(np.median([float(row['apoapsis_altitude_m']) for row in stable])) / 1000
            if not ra >= rp > 0:
                raise ValueError('Некорректные апсиды KSP')
            # Восстанавливаем эксцентриситет эллипса по двум апсидам.
            ecc = (ra - rp) / (ra + rp)
            # Задаём углы от 0 до 2π и строим эллипс в полярных координатах.
            theta = np.linspace(0, 2 * np.pi, 721)
            radius = (2 * ra * rp / (ra + rp)) / (1 + ecc * np.cos(theta))
            # Переводим полярные координаты в декартовы x и y; это не измеренные координаты KSP.
            ksp_xy = np.column_stack((radius * np.cos(theta), radius * np.sin(theta)))
            ax.plot(*ksp_xy.T, color=ORANGE, linestyle='--', linewidth=1.6,
                    label='KSP (эллипс по апсидам)', zorder=4)
    mark(ax, np.array([a * (1 - ecc_model) / 1000, 0]),
         'Перицентр модели', (10, -14))
    mark(ax, np.array([-a * (1 + ecc_model) / 1000, 0]),
         'Апоцентр модели', (10, 14))
    set_limits(ax, np.vstack((aligned, ksp_xy)), 85)
    save_plot(fig, ax, output / '03_trajectory_orbit.png',
              'Перицентры совмещены по направлению; оранжевый эллипс восстановлен\n'
              'по апсидам KSP. Фактическая ориентация и координаты KSP неизвестны.'
              if len(ksp_xy) else 'Только модель: данные установившейся орбиты KSP отсутствуют.')

    # ==========================================================================
    # 11. ТРАЕКТОРИЯ ВОЗВРАЩЕНИЯ И СПУСКА
    # ==========================================================================

    # 4. Возвращение: от тормозного импульса до посадки космонавта.
    fig, ax = new_plot('Торможение, сход с орбиты и спуск')
    draw_path(ax, select(('RETRO_BURN', 'VACUUM_DESCENT')), 'Торможение и вакуумный спуск')
    draw_path(ax, select(('ATMOSPHERIC_DESCENT',)), 'Атмосферный спуск', '--', 2.0)
    draw_path(ax, select(('EVA_FREE_DESCENT', 'EVA_PARACHUTE')), 'Спуск космонавта', '-.', 2.0)
    mark(ax, returning[0], 'Начало торможения', (10, 10))
    mark(ax, event_point('ATMOSPHERIC_ENTRY'), 'Вход в атмосферу', (-10, -18))
    mark(ax, event_point('EVA_EXIT'), 'Выход из капсулы', (12, 22))
    mark(ax, event_point('COSMONAUT_LANDED'), 'Приземление', (-12, -22))
    set_limits(ax, returning, 70)
    save_plot(fig, ax, output / '04_trajectory_return.png',
              'Координаты из модели. После выхода из капсулы показан космонавт.\n'
              'Точки посадки KSP по имеющемуся журналу определить нельзя.')


# ==========================================================================
# 12. ГЛАВНАЯ ФУНКЦИЯ И ЗАПУСК ПРОГРАММЫ
# ==========================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description='Восток-2 — траектория полёта')
    parser.add_argument('--results', type=Path, default=ROOT / 'simulation_results')
    parser.add_argument('--out', type=Path, default=ROOT / 'Graphs' / 'trajectory')
    args = parser.parse_args()
    print('ВОСТОК-2 | ТРАЕКТОРИЯ ПОЛЁТА')
    try:
        make_graphs(args.results, args.out)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f'Ошибка: {error}\nСначала запусти simulation.py.\n')
    print(f'Готово: {args.out.resolve()}')


if __name__ == '__main__':
    main()
