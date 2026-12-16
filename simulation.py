"""математическая модель полной миссии на Кербине.

Запуск: python simulation.py --plots
Вход: Vostok 2.craft, Vostok 2.loadmeta; logs.txt для сравнения.
Зависимости: numpy, scipy; для графиков — matplotlib.
Результаты: каталог simulation_results (CSV, JSON, PNG).

"""

# ==========================================================================
# 01. БИБЛИОТЕКИ И ТИПЫ
# NumPy — векторы; SciPy — численное решение ОДУ; CSV/JSON — результаты.
# ==========================================================================

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol, cast

import numpy as np
from scipy.integrate import solve_ivp


class IntegrationResult(Protocol):
    """Поля результата solve_ivp, используемые в программе."""

    t: np.ndarray
    y: np.ndarray
    success: bool
    message: str
    sol: Callable[[np.ndarray], np.ndarray] | None
    t_events: list[np.ndarray] | None


# Явно описываем контракт SciPy для анализаторов типов.
# solve_ivp принимает как одно событие, так и список событий.
solve_ode = cast(Callable[..., IntegrationResult], solve_ivp)


# ==========================================================================
# 02. ФИЗИЧЕСКИЕ КОНСТАНТЫ
# Радиус, гравитационный параметр и атмосфера Кербина. Единицы СИ.
# ==========================================================================

# Физические параметры Кербина, единицы СИ.
R = 600_000.0
MU = 3.5316e12
H_ATM = 70_000.0
G0 = 9.80665
G_SURFACE = MU / R ** 2
ROOT = Path(__file__).resolve().parent



# ==========================================================================
# 03. ЧТЕНИЕ ЖУРНАЛА KSP
# Извлекаем наблюдения из logs.txt для контрольных расчётов.
# ==========================================================================

def read_log_text(path: Path) -> str:
    """Читаем журнал KSP, определяя подходящую кодировку."""
    for encoding in ('utf-8-sig', 'cp1251', 'utf-16'):
        try:
            text = path.read_text(encoding=encoding)
        except UnicodeError:
            continue
        if 'ЭТАП:' in text:
            return text
    raise ValueError('Не удалось распознать кодировку журнала KSP')


def read_log(path: Path):
    """Читаем текстовый журнал, не подменяя отсутствующие измерения."""
    text = read_log_text(path)
    if 'МИССИЯ ВОСТОК-2 ЗАВЕРШЕНА' not in text:
        raise ValueError('В журнале нет отметки об успешном завершении миссии')
    # Регулярное выражение выделяет время, высоту, апоцентр, перицентр и стадию.
    pattern = 't=(\\d+)\\s+[cс]\\s*\\|\\s*h=(-?\\d+)\\s*м\\s*\\|\\s*Ap=(-?\\d+)\\s*м\\s*\\|\\s*Pe=(-?\\d+)\\s*м\\s*\\|\\s*stage=(\\d+)'
    rows = np.array(re.findall(pattern, text), dtype=float).reshape(-1, 5)
    eva = np.array(
        re.findall('Космонавт\\s*\\|\\s*h=(\\d+)\\s*м\\s*\\|\\s*Vy=(-?[\\d.]+)\\s*м/с', text),
        dtype=float
    ).reshape(-1, 2)
    orbit_text = text.split('ЭТАП: ORBITAL FLIGHT', 1)[-1].split('ЭТАП: FINAL ORBIT', 1)[0]
    orbit_rows = np.array(re.findall(pattern, orbit_text), dtype=float).reshape(-1, 5)
    period_match = re.search('Период орбиты:\\s*([\\d.,]+)\\s*мин', orbit_text)
    retro_match = re.search('ТОРМОЖЕНИЕ ЗАВЕРШЕНО\\s*Перицентр:\\s*(-?\\d+)\\s*м', text)
    if len(rows) == 0 or len(eva) == 0 or len(orbit_rows) == 0 or (not period_match) or (not retro_match):
        raise ValueError('В журнале отсутствуют необходимые данные орбиты, торможения или EVA')
    return (rows, orbit_rows, eva, float(period_match[1].replace(',', '.')), float(retro_match[1]))



# ==========================================================================
# 04. УРАВНЕНИЯ ДВИЖЕНИЯ И ИНТЕГРАТОР
# Орбитальные формулы, силы, события остановки и сохранение траектории.
# ==========================================================================

def orbital_parameters(ap, pe):
    """ap, pe — высоты; ra, rp — расстояния от центра планеты."""
    ra, rp = (R + ap, R + pe)
    if not ra >= rp > 0:
        raise ValueError('Некорректные параметры эллипса')
    a = (ra + rp) / 2
    e = (ra - rp) / (ra + rp)
    period = 2 * math.pi * math.sqrt(a ** 3 / MU)
    va = math.sqrt(MU * (2 / ra - 1 / a))
    vp = math.sqrt(MU * (2 / rp - 1 / a))
    return (ra, rp, a, e, period, va, vp)


# Вакуумная модель: две координаты и две компоненты скорости.
def equations(_time, y):
    """Двухтельная задача в плоскости движения: y = (x, y, vx, vy)."""
    r = y[:2]
    v = y[2:]
    return np.r_[v, -MU * r / np.linalg.norm(r) ** 3]


def equations_3d(t, y, thrust, mass_flow, density, cd_area, omega):
    """Общая система из 7 уравнений.

    thrust(t,y): вектор тяги, Н; mass_flow(t,y): расход, кг/с (>=0);
    density(h): плотность, кг/м³; cd_area(t,y): C_D*A, м²;
    omega: вектор угловой скорости атмосферы, рад/с.
    Данные передаёт вызывающая программа. Для текущих численных тестов
    используем эквивалентную плоскую вакуумную систему equations().
    """
    # Разделяем состояние на радиус-вектор r, скорость v и массу m.
    r, v, m = (y[:3], y[3:6], y[6])
    radius = np.linalg.norm(r)
    if m <= 0 or radius <= 0:
        raise ValueError('Масса и радиус должны быть положительными')
    h = radius - R
    # Скорость относительно вращающейся атмосферы: v - omega × r.
    v_rel = v - np.cross(omega, r)
    rho = density(h) if h < H_ATM else 0.0
    # Сила сопротивления направлена против относительной скорости.
    drag = -0.5 * rho * cd_area(t, y) * np.linalg.norm(v_rel) * v_rel
    # Ускорение = гравитация + (тяга + сопротивление) / масса.
    accel = -MU * r / radius ** 3 + (np.asarray(thrust(t, y)) + drag) / m
    return np.r_[v, accel, -mass_flow(t, y)]


# Событие — функция, ноль которой ищет интегратор; direction задаёт сторону пересечения.
@dataclass(frozen=True)
class Event:
    """Условие завершения этапа для solve_ivp."""
    function: Callable[[np.ndarray], float]
    direction: float = 0.0
    terminal: bool = True

    def __call__(self, _time: float, state: np.ndarray) -> float:
        return float(self.function(state))


def fuel_empty_event(index: int) -> Event:
    """Создаёт отдельное событие исчерпания топлива для каждой ступени."""
    def remaining_fuel(state: np.ndarray) -> float:
        return float(state[index])

    return Event(remaining_fuel, direction=-1.0)


def atmosphere_height_difference(state: np.ndarray) -> float:
    """Разность текущей высоты и высоты границы атмосферы."""
    return float(np.linalg.norm(state[:2]) - R - H_ATM)


atmosphere_event = Event(atmosphere_height_difference, direction=-1.0)


# RK45 автоматически выбирает шаг для соблюдения заданных допусков.
def integrate(initial, duration, **options):
    solution = solve_ode(equations, (0, duration), initial, method='RK45', **options)
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution


# В вакуумной задаче контролируем сохранение удельной энергии и момента импульса.
def invariants(y):
    r, v = (y[:2], y[2:])
    energy = np.sum(v * v, axis=0) / 2 - MU / np.linalg.norm(r, axis=0)
    angular = r[0] * v[1] - r[1] * v[0]
    return (energy, angular)


def state_rows(times, y):
    """Вычисленная траектория в условной плоскости z=0."""
    for t, (x, yy, vx, vy) in zip(times, y.T):
        yield (t, x, yy, 0.0, vx, vy, 0.0, math.hypot(x, yy) - R, math.hypot(vx, vy))
STATE_HEADER = (
    'time_s',
    'x_m',
    'y_m',
    'z_m',
    'vx_m_s',
    'vy_m_s',
    'vz_m_s',
    'altitude_m',
    'orbital_speed_m_s'
)


def save_csv(path, header, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)



# ==========================================================================
# 05. ЛОКАЛЬНЫЕ КОНТРОЛЬНЫЕ РАСЧЁТЫ
# Отдельная проверка участков с начальными данными из журнала KSP.
# ==========================================================================

def calculate(log, output):
    rows, orbit_rows, eva, period_ksp_min, retro_pe = read_log(log)
    output.mkdir(parents=True, exist_ok=True)
    ap, pe = orbit_rows[-1, 2:4]
    if pe < H_ATM:
        raise ValueError('Орбита пересекает атмосферу')
    ra, rp, a, e, period, va, vp = orbital_parameters(ap, pe)
    # Начальное состояние в перицентре: координаты (rp, 0), скорость (0, vp).
    initial = [rp, 0.0, 0.0, vp]
    convergence = []
    # Три значения допуска RK45: сравниваем замыкание орбиты и дрейф инвариантов.
    for tol in (1e-07, 1e-09, 1e-11):
        solution = integrate(initial, period, rtol=tol, atol=tol * 0.01)
        energy, angular = invariants(solution.y)
        closure = np.linalg.norm(solution.y[:2, -1] - solution.y[:2, 0])
        de = np.max(np.abs(energy - energy[0])) / abs(energy[0])
        dl = np.max(np.abs(angular - angular[0])) / abs(angular[0])
        convergence.append((tol, tol * 0.01, len(solution.t) - 1, closure, de, dl))
    save_csv(
        output / 'convergence.csv',
        (
            'rtol',
            'atol',
            'steps',
            'closure_m',
            'relative_energy_drift',
            'relative_angular_momentum_drift'
        ),
        convergence
    )
    # Непрерывное решение для построения 500 точек орбиты.
    solution = integrate(initial, period, rtol=1e-09, atol=1e-11, dense_output=True)
    tt = np.linspace(0, period, 500)
    if solution.sol is None:
        raise RuntimeError('Не построено непрерывное решение орбиты')
    yy = solution.sol(tt)
    save_csv(output / 'orbit.csv', STATE_HEADER, state_rows(tt, yy))
    _, _, _, _, _, va_after, _ = orbital_parameters(ap, retro_pe)
    retro_dv = va - va_after
    # Выбираем записи спуска капсулы выше атмосферы (стадия 0).
    passive = rows[(rows[:, 4] == 0) & (rows[:, 1] >= H_ATM)]
    if len(passive) < 3:
        raise ValueError('Недостаточно точек пассивного спуска')
    vac = passive[1:]
    t0, h0, ap0, pe0, _ = vac[0]
    ra0, rp0, a0, _, _, _, _ = orbital_parameters(ap0, pe0)
    r0 = R + h0
    if not rp0 <= r0 <= ra0 or pe0 >= H_ATM:
        raise ValueError('Начальное состояние спуска не согласуется с орбитой')
    # Восстанавливаем тангенциальную и радиальную скорости из элементов орбиты.
    ell = math.sqrt(MU * ra0 * rp0 / a0)
    vt = ell / r0
    vr = -math.sqrt(max(0.0, MU * (2 / r0 - 1 / a0) - vt ** 2))
    descent = integrate(
        [r0, 0.0, vr, vt],
        2000,
        rtol=1e-10,
        atol=1e-08,
        max_step=10,
        dense_output=True,
        events=atmosphere_event
    )
    if descent.t_events is None or descent.sol is None or len(descent.t_events[0]) != 1:
        raise RuntimeError('Граница атмосферы не достигнута за расчётное время')
    end = descent.t_events[0][0]
    if np.any(vac[:, 0] - t0 > end):
        raise ValueError('В журнале есть контрольные точки за пределами расчётного входа в атмосферу')
    # Сравниваем высоты в те же моменты времени; начальную точку исключаем из ошибок.
    prediction = np.linalg.norm(descent.sol(vac[:, 0] - t0)[:2], axis=0) - R
    residual = prediction - vac[:, 1]
    errors = residual[1:]
    save_csv(
        output / 'descent_comparison.csv',
        (
            'mission_time_s',
            'relative_time_s',
            'ksp_altitude_m',
            'model_altitude_m',
            'model_minus_ksp_m',
            'initial_point'
        ),
        (
            (t, t - t0, h, p, d, int(i == 0)) for i,
            (t, h, p, d) in enumerate(zip(vac[:, 0], vac[:, 1], prediction, residual))
        )
    )
    dt = np.linspace(0, end, 400)
    dy = descent.sol(dt)
    save_csv(output / 'descent.csv', STATE_HEADER, state_rows(dt, dy))
    # Парашют: 750–950 м — калибровка; ниже 750 м — контроль того же полёта.
    cal = eva[(eva[:, 0] >= 750) & (eva[:, 0] <= 950)]
    test = eva[eva[:, 0] < 750]
    if len(cal) == 0 or len(test) == 0 or np.any(cal[:, 1] >= 0):
        raise ValueError('Недостаточно данных установившегося снижения')
    # Средний модуль скорости снижения w; эффективный коэффициент k = g / w².
    w = -cal[:, 1].mean()
    k = G_SURFACE / w ** 2
    eva_error = -test[:, 1] - w
    save_csv(
        output / 'eva_comparison.csv',
        (
            'surface_altitude_m',
            'ksp_vertical_speed_m_s',
            'model_vertical_speed_m_s',
            'model_minus_ksp_m_s',
            'subset'
        ),
        (
            (h, v, -w, -w - v, label) for data,
            label in ((cal, 'calibration'), (test, 'validation')) for h,
            v in data
        )
    )
    save_csv(
        output / 'ksp_log.csv',
        ('mission_time_s', 'altitude_m', 'apoapsis_altitude_m', 'periapsis_altitude_m', 'stage'),
        rows
    )
    save_csv(output / 'eva_log.csv', ('surface_altitude_m', 'vertical_speed_m_s'), eva)
    summary = {
        'input': log.name,
        'coordinate_note': 'Условная орбитальная плоскость, z=0; не реальные координаты KSP',
        'orbit': {
            'apoapsis_altitude_m': float(ap),
            'periapsis_altitude_m': float(pe),
            'semi_major_axis_m': float(a),
            'eccentricity': float(e),
            'period_s': float(period),
            'period_min': float(period / 60),
            'period_ksp_min_rounded': period_ksp_min,
            'period_error_s': abs(period - period_ksp_min * 60),
            'period_error_percent': abs(period / 60 - period_ksp_min) / period_ksp_min * 100,
            'apoapsis_speed_m_s': float(va),
            'periapsis_speed_m_s': float(vp),
            'sixteen_orbits_h': period * 16 / 3600,
            'ideal_retro_delta_v_m_s': float(retro_dv)
        },
        'vacuum_descent': {
            'initial_mission_time_s': float(t0),
            'initial_radial_speed_m_s': vr,
            'initial_tangential_speed_m_s': vt,
            'entry_mission_time_s': float(t0 + end),
            'validation_count': len(errors),
            'mae_m': float(np.mean(np.abs(errors))),
            'rmse_m': float(np.sqrt(np.mean(errors ** 2))),
            'max_abs_m': float(np.max(np.abs(errors))),
            'mean_signed_m': float(np.mean(errors))
        },
        'eva': {
            'calibration_count': len(cal),
            'validation_count': len(test),
            'terminal_speed_m_s': float(w),
            'effective_k_per_m': float(k),
            'mae_m_s': float(np.mean(np.abs(eva_error))),
            'max_abs_m_s': float(np.max(np.abs(eva_error)))
        },
        'limitations': [
            'Орбитальные начальные условия восстановлены из KSP',
            'Данный набор контрольных тестов охватывает орбиту, вакуумный спуск и локальную модель парашюта; непрерывный расчёт всех этапов выполняет full_mission()',
            'EVA: калиброванная локальная модель, без временной динамики раскрытия'
        ]
    }
    (output / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding='utf-8'
    )
    return (summary, (tt, yy, dt, dy, vac, t0, residual, cal, test, w))



# ==========================================================================
# 06. ГРАФИКИ КОНТРОЛЬНЫХ РАСЧЁТОВ
# Орбита, высота, вакуумный спуск, его ошибка и локальная модель EVA.
# ==========================================================================

def plot_results(output, data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle
    tt, yy, dt, dy, vac, t0, residual, cal, test, w = data

    def finish(fig: Figure, ax: Axes, name: str) -> None:
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(output / name, dpi=160)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(yy[0] / 1000, yy[1] / 1000, label='RK45')
    ax.add_patch(Circle((0, 0), R / 1000, alpha=0.2, label='Кербин'))
    ax.add_patch(Circle((0, 0), (R + H_ATM) / 1000, fill=False, ls='--', label='Граница атмосферы'))
    ax.set(xlabel='x, км', ylabel='y, км', aspect='equal')
    ax.legend()
    finish(fig, ax, 'orbit.png')
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(tt / 60, (np.linalg.norm(yy[:2], axis=0) - R) / 1000)
    ax.set(xlabel='Время от перицентра, мин', ylabel='Высота, км')
    finish(fig, ax, 'orbit_height.png')
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(dt, (np.linalg.norm(dy[:2], axis=0) - R) / 1000, label='RK45')
    ax.scatter(vac[:, 0] - t0, vac[:, 1] / 1000, s=12, label='KSP')
    ax.axhline(H_ATM / 1000, ls='--', label='Граница атмосферы')
    ax.set(xlabel='Время от начальной точки, с', ylabel='Высота, км')
    ax.legend()
    finish(fig, ax, 'descent.png')
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(vac[1:, 0] - t0, residual[1:], '.-')
    ax.axhline(0, ls='--')
    ax.set(xlabel='Время от начальной точки, с', ylabel='Расчёт − KSP, м')
    finish(fig, ax, 'descent_error.png')
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(cal[:, 0], -cal[:, 1], label='Калибровка KSP')
    ax.scatter(test[:, 0], -test[:, 1], label='Контроль KSP')
    ax.axhline(w, ls='--', label='Модель')
    ax.invert_xaxis()
    ax.set(xlabel='Высота над рельефом, м', ylabel='Скорость снижения, м/с')
    ax.legend()
    finish(fig, ax, 'eva.png')

# ==========================================================================
# 07. ПАРАМЕТРЫ ПОЛНОЙ МОДЕЛИ
# Столбцы телеметрии, текущие элементы орбиты, двигатели и оценки параметров.
# ==========================================================================

FULL_HEADER = (
    'time_s',
    'phase',
    'x_m',
    'y_m',
    'z_m',
    'vx_m_s',
    'vy_m_s',
    'vz_m_s',
    'altitude_m',
    'orbital_speed_m_s',
    'surface_speed_m_s',
    'vertical_speed_m_s',
    'mass_kg',
    'thrust_n',
    'throttle',
    'density_kg_m3',
    'dynamic_pressure_pa',
    'apoapsis_altitude_m',
    'periapsis_altitude_m',
    'proper_acceleration_g'
)


# Оскулирующая орбита — мгновенная кеплерова орбита по текущим r и v.
def osculating(y):
    r, v = (y[:3], y[3:6])
    radius = np.linalg.norm(r)
    energy = np.dot(v, v) / 2 - MU / radius
    L = np.linalg.norm(np.cross(r, v))
    e = math.sqrt(max(0.0, 1 + 2 * energy * L ** 2 / MU ** 2))
    rp = L ** 2 / (MU * (1 + e))
    ra = -MU / energy - rp if energy < 0 else math.inf
    return (ra - R, rp - R, energy, e)

# Тройки значений: вакуумная тяга (Н), Isp в вакууме и у поверхности (с).
ENGINE_SPECS = {
    'LiquidEngineRK-7': (260000.0, 300.0, 285.0),
    'LiquidEngineRV-1': (32000.0, 310.0, 280.0),
    'liquidEngine3.v2': (60000.0, 345.0, 85.0),
    'liquidEngineMini.v2': (20000.0, 320.0, 270.0)
}
# Четыре группы топлива/двигателей: боковые, центральная, верхняя, служебная.
BANKS = ('boosters', 'core', 'upper', 'service')

# Настраиваемые эффективные параметры модели. Массы и аэродинамические
# Часть параметров оценена и откалибрована по KSP, а не измерена напрямую.
CRAFT_CONFIG = {
    'launch_altitude_m': 70.0,
    'launch_time_offset_s': 4.5,
    'rotation_period_s': 21549.425,
    'rho0_kg_m3': 1.225,
    'density_scale_m': 6000.0,
    'pressure_scale_m': 5000.0,
    'ascent_cd_area_m2': 14.0,
    'core_cd_area_m2': 3.0,
    'upper_cd_area_m2': 8.0,
    'capsule_cd_area_m2': 3.2,
    'eva_mass_kg': 100.0,
    'eva_cd_area_m2': 0.6,
    'chute_cd_area_m2': 82.3,
    'chute_open_altitude_m': 1000.0,
    'booster_dry_kg': 9860.0,
    'core_dry_kg': 4310.0,
    'upper_dry_kg': 1912.2,
    'capsule_mass_kg': 900.0,
    'clamp_mass_each_kg': 100.0,
    'prelaunch_propellant_kg': 1165.9,
    'booster_separation_s': 65.0,
    'target_ap_m': 100000.0,
    'target_pe_m': 75000.0,
    'deorbit_pe_m': 25000.0,
    'orbit_count': 17.0,
    'capsule_separation_dv_m_s': 5.27
}



# ==========================================================================
# 08. ЧТЕНИЕ КОНСТРУКЦИИ И НАСТРОЕК
# Из craft берём детали, ресурсы и двигатели; из loadmeta — массу и метаданные.
# ==========================================================================

def parse_craft(craft, meta):
    from collections import Counter
    import hashlib
    text = craft.read_text(encoding='utf-8-sig')
    metadata = dict(re.findall(
        '^([^\\n=]+?)\\s*=\\s*(.*?)\\s*$',
        meta.read_text(encoding='utf-8-sig'),
        re.M
    ))
    header = dict(re.findall('^([^\\n=]+?)\\s*=\\s*(.*?)\\s*$', text.split('\nPART\n', 1)[0], re.M))
    parts = []
    # Разбираем каждый блок PART и его вложенные ресурсы/модули двигателя.
    for block in re.findall('^PART\\s*\\n\\{\\n(.*?)^\\}', text, re.M | re.S):
        d = dict(re.findall('^\\t([^\\n=]+?) = (.*)$', block, re.M))
        name = d['part'].rsplit('_', 1)[0]
        res = {}
        for r in re.findall('^\\tRESOURCE\\s*\\n\\t\\{\\n(.*?)^\\t\\}', block, re.M | re.S):
            rd = dict(re.findall('^\\t\\t([^\\n=]+?) = (.*)$', r, re.M))
            res[rd['name']] = float(rd['amount'])
        engines = []
        for m in re.findall('^\\tMODULE\\s*\\n\\t\\{\\n(.*?)^\\t\\}', block, re.M | re.S):
            md = dict(re.findall('^\\t\\t([^\\n=]+?) = (.*)$', m, re.M))
            if md.get('name', '').startswith('ModuleEngines'):
                engines.append(float(md.get('thrustPercentage', 100)) / 100)
        parts.append({
            'name': name,
            'id': d['part'],
            'istg': int(d['istg']),
            'sepI': int(d['sepI']),
            'dstg': int(d['dstg']),
            'resources': res,
            'engine_limits': engines
        })
    if not parts:
        raise ValueError('В craft не найдено деталей')
    counts = Counter((p['name'] for p in parts))
    # Группируем баки и двигатели по ступеням заданной конструкции.
    fuel = {g: 0.0 for g in BANKS}
    engine_groups = {g: [] for g in BANKS}
    units = Counter()
    tanks = {
        'Size1p5.Tank.05': 'boosters',
        'Size1p5.Tank.04': 'core',
        'Size1p5.Size1.Adapter.01': 'core',
        'fuelTank': 'core',
        'fuelTank.long': 'core',
        'Size1p5.Tank.01': 'upper',
        'Size1p5.Tank.02': 'upper',
        'Size1p5.Size0.Adapter.01': 'service',
        'Size1p5.Size1.Adapter.02': 'service'
    }
    for part in parts:
        name = part['name']
        res = part['resources']
        units.update(res)
        lf = res.get('LiquidFuel', 0.0)
        ox = res.get('Oxidizer', 0.0)
        # Проверяем соотношение компонентов LFO и переводим условные единицы в кг.
        if lf or ox:
            if name not in tanks:
                raise ValueError('Неизвестный бак: ' + name)
            if not math.isclose(lf / 0.45, ox / 0.55, rel_tol=1e-05):
                raise ValueError('Несбалансированная смесь LFO в ' + name)
            fuel[tanks[name]] += 5 * (lf + ox)
        if name in ENGINE_SPECS:
            if len(part['engine_limits']) != 1:
                raise ValueError('Неожиданный модуль двигателя: ' + name)
            if name == 'liquidEngineMini.v2':
                g = 'service'
            elif name == 'liquidEngine3.v2' or part['istg'] == 2:
                g = 'upper'
            elif part['sepI'] == 3:
                g = 'boosters'
            elif part['istg'] == 5:
                g = 'core'
            else:
                raise ValueError('Неизвестная группа двигателя: ' + name)
            tv, iv, isl = ENGINE_SPECS[name]
            engine_groups[g].append((tv * part['engine_limits'][0], iv, isl))
    # Контроль количества двигателей по группам и числа деталей.
    expected = {'boosters': 12, 'core': 5, 'upper': 5, 'service': 1}
    if {g: len(v) for g, v in engine_groups.items()} != expected:
        raise ValueError('Состав двигателей отличается от схемы Vostok; проверь группировку')
    if int(metadata['partCount']) != len(parts):
        raise ValueError('Количество деталей в craft и loadmeta различается')
    mass = float(metadata['totalMass']) * 1000
    return {
        'craft_name': header.get('ship'),
        'craft_version': header.get('version'),
        'meta_name': metadata.get('shipName'),
        'meta_version': metadata.get('version'),
        'part_count': len(parts),
        'stage_count_meta': int(metadata['stageCount']),
        'size_m': [float(x) for x in metadata['shipSize'].split(',')],
        'metadata_mass_kg': mass,
        'resources_units': dict(units),
        'part_counts': dict(counts),
        'fuel_kg': fuel,
        'engine_groups': engine_groups,
        'craft_sha256': hashlib.sha256(craft.read_bytes()).hexdigest(),
        'mission_name': 'Vostok 2',
        'model_notes': [
            'Тяга и Isp — справочные штатные значения, не измерения конкретной установки KSP.',
            'Распределение топлива по группам приближённое: отдельные баки LFO, без перетока через ступени.'
        ]
    }


def craft_configuration(path):
    c = CRAFT_CONFIG.copy()
    if path:
        overrides = json.loads(path.read_text(encoding='utf-8-sig'))
        if not isinstance(overrides, dict):
            raise ValueError('Конфигурация должна быть JSON-объектом')
        unknown = set(overrides) - set(c)
        if unknown:
            raise ValueError('Неизвестные параметры craft: ' + ', '.join(sorted(unknown)))
        c.update(overrides)
    for k, v in c.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or (not math.isfinite(v)) or (v < 0):
            raise ValueError('Некорректный параметр ' + k)
        if v == 0 and k not in (
            'prelaunch_propellant_kg',
            'clamp_mass_each_kg',
            'launch_time_offset_s',
            'capsule_separation_dv_m_s'
        ):
            raise ValueError('Параметр должен быть положительным: ' + k)
    if not 0 <= c['launch_time_offset_s'] < c['booster_separation_s'] or not 1 <= c['orbit_count'] == int(c['orbit_count']):
        raise ValueError('Некорректное время/число витков')
    if not 0 < c['chute_open_altitude_m'] < 2800 or not 0 < c['eva_mass_kg'] < c['capsule_mass_kg'] or (not c['deorbit_pe_m'] < H_ATM < c['target_pe_m']) or (c['target_ap_m'] < c['target_pe_m']):
        raise ValueError('Некорректная конфигурация миссии')
    return c



# ==========================================================================
# 09. ПОЛНАЯ МИССИЯ — ОСНОВНОЙ РАСЧЁТ
# Здесь рассчитывается движение от освобождения креплений до посадки.
# ==========================================================================

def full_mission(c, output, craft):
    omega = np.array([0.0, 0.0, 2 * math.pi / c['rotation_period_s']])
    groups = craft['engine_groups']
    # Номинальный расход: тяга в вакууме / (Isp * g0); далее сумма по группе.
    rates = {g: sum((tv / (iv * G0) for tv, iv, isl in groups[g])) for g in BANKS}
    vac = {g: sum((tv for tv, iv, isl in groups[g])) for g in BANKS}
    fuel = np.array([craft['fuel_kg'][g] for g in BANKS])
    # Расход топлива до освобождения креплений.
    fuel[:2] -= c['prelaunch_propellant_kg'] * np.array([rates[g] for g in BANKS[:2]]) / sum((rates[g] for g in BANKS[:2]))
    if min(fuel) < 0:
        raise ValueError('Расход до старта превышает запас')
    # Начальная масса после учёта креплений и топлива, израсходованного до старта.
    initial_mass = craft['metadata_mass_kg'] - c['clamp_mass_each_kg'] * craft['part_counts'].get('launchClamp1', 0) - c['prelaunch_propellant_kg']
    dry = {'boosters': c['booster_dry_kg'], 'core': c['core_dry_kg'], 'upper': c['upper_dry_kg']}
    dry['service'] = initial_mass - float(sum(fuel)) - sum(dry.values()) - c['capsule_mass_kg']
    if dry['service'] <= 0:
        raise ValueError('Несогласованный баланс сухой массы; уточни конфигурацию')
    model_notes = list(craft['model_notes'])
    model_notes.append('Сухие массы групп, расход до освобождения креплений, коэффициенты сопротивления и масса EVA — оценки, а не значения из файла.')
    model_notes.append('Эффективные C_D A, масштаб плотности и смещение времени старта откалиброваны по журналу KSP; параметры по умолчанию выбраны сравнением высот, оскулирующих апсид и моментов смены стадий. Площадь парашюта уточнена по скорости снижения. Поправка скорости отделения капсулы 5,27 м/с получена из изменения перицентра около апоцентра (24 923 → 18 926 м). Причина изменения орбиты отдельно не измерена.')

    # Приближённые функции среды: плотность и давление уменьшаются экспоненциально.
    def density(h):
        return c['rho0_kg_m3'] * math.exp(-max(h, 0) / c['density_scale_m']) if h < H_ATM else 0.0

    def pressure_ratio(h):
        return math.exp(-max(h, 0) / c['pressure_scale_m']) if h < H_ATM else 0.0

    def height(s):
        return float(np.linalg.norm(s[:3]) - R)

    def up(s):
        return s[:3] / np.linalg.norm(s[:3])

    # Относительная скорость нужна для сопротивления и динамического давления.
    def relative(s):
        return s[3:6] - np.cross(omega, s[:3])

    def radial(s):
        return float(np.dot(up(s), s[3:6]))

    def pressure(s):
        return 0.5 * density(height(s)) * np.dot(relative(s), relative(s))

    def prograde(s):
        return s[3:6] / np.linalg.norm(s[3:6])

    def retrograde(s):
        return -prograde(s)

    # Программа тангажа: от 90° до 8°; вектор тяги складывается из направлений вверх и на восток.
    def ascent_direction(s):
        pitch = math.radians(90 - 82 * np.clip((height(s) - 1200) / 46800, 0, 1))
        east = np.cross([0.0, 0.0, 1.0], up(s))
        east /= np.linalg.norm(east)
        return math.sin(pitch) * up(s) + math.cos(pitch) * east

    # Команды тяги повторяют правила автопилота: давление при взлёте, перицентр на орбите.
    def ascent_throttle(s):
        return float(np.clip(35000 / max(pressure(s), 1), 0.55, 1.0))

    def orbital_throttle(s):
        d = c['target_pe_m'] - osculating(s)[1]
        return 0.2 if d < 5000 else 0.5 if d < 20000 else 1.0

    def retro_throttle(s):
        d = osculating(s)[1] - c['deorbit_pe_m']
        return 0.1 if d < 10000 else 0.2 if d < 30000 else 0.4
    ground = Event(height, -1)
    r0 = np.array([R + c['launch_altitude_m'], 0.0, 0.0])
    # Вектор состояния из 11 величин: x,y,z, vx,vy,vz, общая масса, четыре запаса топлива.
    y = np.r_[r0, np.cross(omega, r0), initial_mass, fuel]
    t = 0.0
    records = []
    events = []
    capsule_records = []
    fuel_events = []
    attached = set(BANKS)

    # Тяга группы зависит от приближённого атмосферного давления.
    def thrust_bank(g, s):
        p = pressure_ratio(height(s))
        return sum((tv * (1 + (isl / iv - 1) * p) for tv, iv, isl in groups[g]))

    # mark сохраняет событие миссии, параметры орбиты и остатки топлива.
    def mark(name, old=None):
        events.append((
            t,
            name,
            height(y),
            y[6],
            '' if old is None else old - y[6],
            osculating(y)[0],
            osculating(y)[1],
            np.linalg.norm(relative(y)),
            radial(y)
        ))
        fuel_events.append((t, name, *y[7:11]))

    # drop отделяет группу: удаляет сухую массу и оставшееся топливо этой ступени.
    def drop(g, name):
        nonlocal y
        if g not in attached:
            raise RuntimeError('Повторное отделение ' + g)
        before = y[6]
        i = BANKS.index(g)
        discarded = dry[g] + max(0.0, y[7 + i])
        y = y.copy()
        y[6] -= discarded
        y[7 + i] = 0.0
        attached.remove(g)
        if y[6] <= 0:
            raise RuntimeError('Неположительная масса после отделения')
        mark(name, before)

    # segment — универсальный расчёт одного участка миссии.
    # Получает длительность, C_D*A, группы двигателей, направление и закон тяги.
    # Останавливается при целевом событии, исчерпании топлива или конце интервала.
    def segment(
        name,
        duration,
        area,
        banks=(),
        direction=prograde,
        throttle=lambda s: 1.0,
        stop: Event | None = None,
        required=False,
        step=1.0,
        fuel_stop=False
    ):
        nonlocal t, y
        until = t + duration
        hit = False
        while t < until - 1e-08:
            # Определяем, какие двигательные группы ещё подключены и имеют топливо.
            active = [g for g in banks if g in attached and y[7 + BANKS.index(g)] > 1e-06]
            if banks and (not active) and fuel_stop:
                break

            def u(s):
                return float(throttle(s)) if active else 0.0

            def force(tt, s):
                return sum((thrust_bank(g, s) for g in active)) * u(s) * direction(s) if active else np.zeros(3)

            def flow(tt, s):
                return sum((rates[g] for g in active)) * u(s)

            # Правая часть ОДУ: 7 компонент движения/массы + 4 производные запасов топлива.
            def rhs(tt, s):
                f = np.zeros(4)
                for g in active:
                    f[BANKS.index(g)] = -rates[g] * u(s)
                return np.r_[equations_3d(tt, s, force, flow, density, lambda tt, s: area, omega), f]
            # События интегрирования: достижение цели, поверхности, исчерпание отдельных баков.
            ev: list[Event] = []
            kinds: list[str] = []
            if stop is not None:
                ev.append(stop)
                kinds.append('target')
            if stop is not ground:
                ev.append(ground)
                kinds.append('ground')
            for g in active:
                fuel_index = 7 + BANKS.index(g)
                ev.append(fuel_empty_event(fuel_index))
                kinds.append(g)
            # Вызов численного решателя: RK45 интегрирует состояние до события или конца участка.
            sol = solve_ode(
                rhs,
                (t, until),
                y,
                rtol=2e-08,
                atol=1e-07,
                method='RK45',
                max_step=step,
                dense_output=True,
                events=ev
            )
            if not sol.success:
                raise RuntimeError(name + ': ' + sol.message)
            if sol.sol is None or sol.t_events is None:
                raise RuntimeError(f'{name}: отсутствует решение или события интегрирования')
            end = float(sol.t[-1])
            # Сохраняем расчётные точки, силы, давление, апсиды, перегрузку и топливо.
            times = np.r_[np.arange(t, end, max(step, 1.0)), end]
            dest = records if name != 'CAPSULE_AFTER_EVA' else capsule_records
            for ti, s in zip(times, sol.sol(times).T):
                vr = relative(s)
                h = height(s)
                rho = density(h)
                q = pressure(s)
                ap, pe, _, _ = osculating(s)
                drag = -0.5 * rho * area * np.linalg.norm(vr) * vr
                proper = np.linalg.norm(force(ti, s) + drag) / s[6] / G0
                dest.append((
                    ti,
                    name,
                    *s[:6],
                    h,
                    np.linalg.norm(s[3:6]),
                    np.linalg.norm(vr),
                    radial(s),
                    s[6],
                    sum((thrust_bank(g, s) for g in active)) * u(s),
                    u(s),
                    rho,
                    q,
                    ap,
                    pe,
                    proper,
                    *np.maximum(s[7:11], 0.0)
                ))
            t = end
            # Передаём конечное состояние следующему участку без сброса времени.
            y = sol.y[:, -1].copy()
            fired = [k for k, arr in zip(kinds, sol.t_events) if len(arr)]
            if 'ground' in fired:
                raise RuntimeError(name + ': преждевременное достижение поверхности')
            depleted = [g for g in active if g in fired]
            for g in depleted:
                i = 7 + BANKS.index(g)
                y[i] = 0.0
                mark('FUEL_DEPLETED_' + g.upper())
            # Проверяем баланс массы: капсула + присоединённые сухие массы + остатки топлива.
            if name not in ('EVA_FREE_DESCENT', 'EVA_PARACHUTE', 'CAPSULE_AFTER_EVA'):
                expected = c['capsule_mass_kg'] + sum((dry[g] + max(0.0, y[7 + BANKS.index(g)]) for g in attached))
                if abs(expected - y[6]) > 0.02:
                    raise RuntimeError('Нарушен баланс массы')
            if 'target' in fired:
                hit = True
                break
            if not depleted:
                break
        if required and (not hit):
            raise RuntimeError(name + ': цель не достигнута (возможно, исчерпано топливо)')
        return hit
    # 1. Старт и работа боковых блоков.
    mark('RELEASE')
    initial_twr = sum((thrust_bank(g, y) for g in BANKS[:2])) / (initial_mass * G_SURFACE)
    if initial_twr <= 1:
        raise RuntimeError('Недостаточная тяговооружённость')
    segment(
        'ASCENT_BOOSTERS',
        c['booster_separation_s'] - c['launch_time_offset_s'],
        c['ascent_cd_area_m2'],
        BANKS[:2],
        ascent_direction,
        ascent_throttle
    )
    drop('boosters', 'BOOSTER_SEPARATION')
    # 2. Работа центрального блока.
    ap_target = Event(lambda s: osculating(s)[0] - c['target_ap_m'], 1)
    if osculating(y)[0] < c['target_ap_m']:
        hit = segment(
            'ASCENT_CORE',
            180,
            c['core_cd_area_m2'],
            ('core',),
            ascent_direction,
            ascent_throttle,
            stop=ap_target,
            fuel_stop=True
        )
        if not hit:
            model_notes.append('Центральная ступень не достигла целевого апоцентра; продолжение после выключения/исчерпания топлива.')
    drop('core', 'CORE_SEPARATION')

    # Время до апоцентра из текущей эллиптической орбиты: через аномалии и среднее движение.
    def time_to_apo(s):
        ap, _, energy, e = osculating(s)
        if not np.isfinite(ap) or energy >= 0:
            raise RuntimeError('Орбита не замкнута')
        a = -MU / (2 * energy)
        n = math.sqrt(MU / a ** 3)
        if e < 1e-09:
            return 0.0
        E = math.atan2(
            np.dot(s[:3], s[3:6]) / (e * math.sqrt(MU * a)),
            (1 - np.linalg.norm(s[:3]) / a) / e
        )
        M = E - e * math.sin(E)
        return (math.pi - M) % (2 * math.pi) / n
    # 3. Выведение на орбиту.
    ap, pe, _, _ = osculating(y)
    _, _, _, _, _, va, _ = orbital_parameters(ap, pe)
    # Оценка delta-v до круговой скорости и времени разгона; начало примерно за половину этого времени.
    dv = max(0.0, math.sqrt(MU / (R + ap)) - va)
    burn_est = dv * y[6] / vac['upper']
    coast = max(0.0, time_to_apo(y) - burn_est / 2)
    if coast:
        segment('COAST_TO_ORBIT_BURN', coast, c['upper_cd_area_m2'])
    pe_target = Event(lambda s: osculating(s)[1] - c['target_pe_m'], 1)
    hit = segment(
        'ORBIT_BURN_UPPER',
        350,
        c['upper_cd_area_m2'],
        ('upper',),
        prograde,
        orbital_throttle,
        stop=pe_target,
        step=0.5,
        fuel_stop=True
    )
    # Для данного сценария ожидается исчерпание верхней ступени до достижения цели.
    if hit:
        raise RuntimeError('Перицентр достигнут до исчерпания верхней ступени: исходный автопилот не переключил бы её на этом этапе. Сценарий не соответствует последовательности v12; уточни параметры.')
    if y[7 + BANKS.index('upper')] > 1e-05:
        raise RuntimeError('Верхняя ступень не исчерпала топливо за расчётное время')
    drop('upper', 'UPPER_SEPARATION')
    if osculating(y)[1] < c['target_pe_m'] - 0.0001:
        segment(
            'ORBIT_BURN_FINAL',
            350,
            c['upper_cd_area_m2'],
            ('service',),
            prograde,
            orbital_throttle,
            stop=pe_target,
            required=True,
            step=0.5,
            fuel_stop=True
        )
    mark('ORBIT_ESTABLISHED')
    ap, pe, _, _ = osculating(y)
    if pe < H_ATM:
        raise RuntimeError('Орбита пересекает атмосферу')
    _, _, _, _, period, _, _ = orbital_parameters(ap, pe)
    # 4. Орбитальный полёт.
    # 16 полных расчётных периодов; затем возвращение на 17-м витке.
    segment('ORBITAL_FLIGHT', (int(c['orbit_count']) - 1) * period, c['upper_cd_area_m2'], step=30.0)
    mark('FINAL_ORBIT')
    coast = time_to_apo(y)
    if coast < 240:
        coast += period
        model_notes.append('Ближайший апоцентр слишком близок: торможение перенесено на следующий апоцентр, как в автопилоте.')
    if coast > 10:
        segment('COAST_TO_RETRO', coast - 10, c['upper_cd_area_m2'], step=10.0)
    # 5. Торможение и отделение капсулы.
    # Снижаем перицентр обратной тягой; сначала 30%, затем ступенчатое регулирование.
    retro_stop = Event(lambda s: osculating(s)[1] - c['deorbit_pe_m'], -1)
    retro_start = t
    hit = segment(
        'RETRO_BURN',
        2.0,
        c['upper_cd_area_m2'],
        ('service',),
        retrograde,
        lambda s: 0.3,
        stop=retro_stop,
        step=0.5,
        fuel_stop=True
    )
    if not hit:
        segment(
            'RETRO_BURN',
            248.0,
            c['upper_cd_area_m2'],
            ('service',),
            retrograde,
            retro_throttle,
            stop=retro_stop,
            required=True,
            step=0.5,
            fuel_stop=True
        )
    mark('RETRO_COMPLETE')
    retro_duration = t - retro_start
    drop('service', 'CAPSULE_SEPARATION')
    # Изменение орбиты после отделения: эквивалентная поправка скорости.
    # Калиброванная эквивалентная поправка скорости капсулы после разделения.
    y[3:6] += c['capsule_separation_dv_m_s'] * retrograde(y)
    mark('CAPSULE_SEPARATION_IMPULSE')
    # 6. Вход в атмосферу и спуск.
    segment(
        'VACUUM_DESCENT',
        3500,
        c['capsule_cd_area_m2'],
        stop=Event(lambda s: height(s) - H_ATM, -1),
        required=True,
        step=5.0
    )
    mark('ATMOSPHERIC_ENTRY')
    # Условия EVA в модели: высота по сфере <= 7000 м и относительная скорость <= 200 м/с.
    segment(
        'ATMOSPHERIC_DESCENT',
        1500,
        c['capsule_cd_area_m2'],
        stop=Event(
            lambda s: max((height(s) - 7000) / 7000, (float(np.linalg.norm(relative(s))) - 200) / 200),
            -1
        ),
        required=True,
        step=0.5
    )
    if height(y) < 2800:
        raise RuntimeError('Условия EVA выполнены слишком низко')
    # 7. Независимое движение космонавта и капсулы.
    mark('EVA_EXIT')
    eva_speed = float(np.linalg.norm(relative(y)))
    eva_alt = height(y)
    t_eva = t
    # Капсула и космонавт получают отдельные состояния; начальная скорость одинакова.
    capsule = y.copy()
    capsule[6] -= c['eva_mass_kg']
    if capsule[6] <= 0:
        raise RuntimeError('Неположительная масса капсулы после EVA')
    y = y.copy()
    y[6] = c['eva_mass_kg']
    # 8. Раскрытие парашюта и приземление.
    segment(
        'EVA_FREE_DESCENT',
        1000,
        c['eva_cd_area_m2'],
        stop=Event(lambda s: height(s) - c['chute_open_altitude_m'], -1),
        required=True,
        step=0.3
    )
    # В модели сопротивление меняется скачком на заданной высоте раскрытия парашюта.
    mark('PARACHUTE_OPEN')
    segment('EVA_PARACHUTE', 2000, c['chute_cd_area_m2'], stop=ground, required=True, step=0.5)
    mark('COSMONAUT_LANDED')
    landing = t
    landing_speed = float(np.linalg.norm(relative(y)))
    landing_v = radial(y)
    # Возвращаемся к моменту EVA и отдельно рассчитываем движение оставленной капсулы.
    t = t_eva
    y = capsule
    segment('CAPSULE_AFTER_EVA', 1500, c['capsule_cd_area_m2'], stop=ground, required=True, step=0.5)
    header = FULL_HEADER + tuple((g + '_fuel_kg' for g in BANKS))
    save_csv(output / 'full_mission.csv', header, records)
    save_csv(output / 'capsule_after_eva.csv', header, capsule_records)
    save_csv(
        output / 'mission_events.csv',
        (
            'time_s',
            'event',
            'altitude_m',
            'mass_kg',
            'mass_drop_kg',
            'apoapsis_altitude_m',
            'periapsis_altitude_m',
            'surface_speed_m_s',
            'vertical_speed_m_s'
        ),
        events
    )
    save_csv(
        output / 'fuel_events.csv',
        ('time_s', 'event', *tuple((g + '_fuel_kg' for g in BANKS))),
        fuel_events
    )
    return {
        'status': 'completed',
        'time_from_release_s': landing,
        'time_from_release_h': landing / 3600,
        'landing_surface_speed_m_s': landing_speed,
        'landing_vertical_speed_m_s': landing_v,
        'orbit_ap_m': float(ap),
        'orbit_pe_m': float(pe),
        'orbit_period_min': period / 60,
        'retro_duration_s': retro_duration,
        'eva_altitude_m': eva_alt,
        'eva_surface_speed_m_s': eva_speed,
        'capsule_ground_time_s': t,
        'initial_mass_kg': initial_mass,
        'initial_twr_estimate': initial_twr,
        'dry_mass_estimates_kg': dry,
        'initial_fuel_after_prelaunch_kg': dict(zip(BANKS, fuel.tolist())),
        'vacuum_thrust_n': vac,
        'nominal_fuel_flow_kg_s': rates,
        'parameters': c,
        'model_notes': model_notes,
        'assumptions': [
            'Плоский экваториальный полёт, сферическая поверхность.',
            'Линейная интерполяция Isp по приближённому давлению, постоянный номинальный массовый расход; без точных кривых из GameData.',
            'Без перетока между группами, динамики ориентации, нагрева и изменения массы теплозащиты. Импульс разделения ступеней не учитывается; для капсулы используется калиброванная эквивалентная поправка скорости.',
            'EVA без импульса, раскрытие парашюта мгновенное.',
            'Капсула после EVA моделируется до касания без её собственного парашюта; выживаемость капсулы не оценивается.'
        ]
    }



# ==========================================================================
# 10. ГРАФИКИ ПОЛНОЙ МИССИИ
# Читаем full_mission.csv и строим графики; с журналом сравниваем доступные данные.
# ==========================================================================

def full_plots(output, log, config):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle
    with (output / 'full_mission.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))

    def col(k):
        return np.array([float(r[k]) for r in rows])
    t = col('time_s')
    h = col('altitude_m')
    phase = np.array([r['phase'] for r in rows])

    def finish(fig: Figure, ax: Axes, name: str) -> None:
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(output / name, dpi=150)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t / 3600, h / 1000, label='Модель (сценарные параметры)')
    if log is not None:
        measured = read_log(log)[0]
        ax.scatter(
            (measured[:, 0] - config['launch_time_offset_s']) / 3600,
            measured[:, 1] / 1000,
            s=9,
            label='KSP (редкие записи)'
        )
    ax.set(xlabel='Время от освобождения креплений, ч', ylabel='Высота над сферой, км')
    ax.legend()
    finish(fig, ax, 'full_height.png')
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t / 3600, col('surface_speed_m_s'), label='Относительно поверхности')
    ax.plot(t / 3600, col('orbital_speed_m_s'), label='Инерциальная')
    ax.set(xlabel='Время, ч', ylabel='Скорость, м/с')
    ax.legend()
    finish(fig, ax, 'full_speed.png')
    if 'boosters_fuel_kg' in rows[0]:
        fig, ax = plt.subplots(figsize=(10, 4))
        for g, label in zip(
            BANKS,
            ['Боковые блоки', 'Центральный блок', 'Верхняя ступень', 'Служебный отсек']
        ):
            ax.plot(t / 3600, col(g + '_fuel_kg') / 1000, label=label)
        ax.set(xlabel='Время, ч', ylabel='Остаток LFO, т')
        ax.legend()
        finish(fig, ax, 'full_fuel.png')
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t / 3600, col('mass_kg') / 1000)
    ax.set(xlabel='Время, ч', ylabel='Масса активного тела, т')
    finish(fig, ax, 'full_mass.png')
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t / 3600, col('thrust_n') / 1000)
    ax.set(xlabel='Время, ч', ylabel='Тяга, кН')
    finish(fig, ax, 'full_thrust.png')
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t / 3600, col('proper_acceleration_g'))
    ax.set(xlabel='Время, ч', ylabel='Кажущееся ускорение, g₀')
    finish(fig, ax, 'full_overload.png')
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.add_patch(Circle((0, 0), R / 1000, alpha=0.15, label='Кербин'))
    ax.add_patch(Circle((0, 0), (R + H_ATM) / 1000, fill=False, ls='--', label='Атмосфера'))
    ax.plot(col('x_m') / 1000, col('y_m') / 1000, lw=1, label='Расчётная траектория')
    ax.set(xlabel='x, км', ylabel='y, км', aspect='equal')
    ax.legend()
    finish(fig, ax, 'full_trajectory.png')
    fig, ax = plt.subplots(figsize=(8, 4))
    mask = np.char.startswith(phase.astype(str), 'EVA_')
    ax.plot(h[mask], -col('vertical_speed_m_s')[mask], label='Динамическая модель EVA')
    if log is not None:
        eva = read_log(log)[2]
        ax.scatter(eva[:, 0], -eva[:, 1], s=9, label='KSP (высота над рельефом)')
    ax.invert_xaxis()
    ax.set(xlabel='Высота, м (модель: сферическая поверхность)', ylabel='Скорость снижения, м/с')
    ax.legend()
    finish(fig, ax, 'full_eva.png')
    fig, ax = plt.subplots(figsize=(8, 4))
    mask = np.isin(
        phase,
        ['ASCENT_BOOSTERS', 'ASCENT_CORE', 'COAST_TO_ORBIT_BURN', 'ORBIT_BURN_UPPER', 'ORBIT_BURN_FINAL']
    )
    ax.plot(t[mask], h[mask] / 1000, label='Модель')
    if log is not None:
        m = read_log(log)[0]
        m = m[m[:, 0] < 600]
        ax.scatter(m[:, 0] - config['launch_time_offset_s'], m[:, 1] / 1000, s=12, label='KSP')
    ax.set(
        xlabel='Время от освобождения креплений, с (KSP: приблизительное согласование)',
        ylabel='Высота, км'
    )
    ax.legend()
    finish(fig, ax, 'full_ascent.png')



# ==========================================================================
# 11. СРАВНЕНИЕ С ЭКСПЕРИМЕНТОМ
# Сравниваем итоговые показатели и высоту на общих моментах времени.
# ==========================================================================

def compare_full(full, log, output, c):
    text = read_log_text(log)

    def value(pattern):
        match = re.search(pattern, text)
        if not match:
            raise ValueError('Нет значения в журнале: ' + pattern)
        return float(match[1].replace(',', '.'))
    rows = [
        (
            'Апоцентр сформированной орбиты',
            'м',
            full['orbit_ap_m'],
            value('ОРБИТА СФОРМИРОВАНА\\s*Апоцентр:\\s*([\\d.]+)')
        ),
        (
            'Перицентр сформированной орбиты',
            'м',
            full['orbit_pe_m'],
            value('ОРБИТА СФОРМИРОВАНА\\s*Апоцентр:[^\\n]+\\s*Перицентр:\\s*([\\d.]+)')
        ),
        ('Период', 'мин', full['orbit_period_min'], value('Период орбиты:\\s*([\\d.,]+)')),
        (
            'Высота EVA (сфера / рельеф)',
            'м',
            full['eva_altitude_m'],
            value('УСЛОВИЯ ВЫХОДА ДОСТИГНУТЫ\\s*Высота:\\s*([\\d.,]+)')
        ),
        (
            'Скорость относительно поверхности при EVA',
            'м/с',
            full['eva_surface_speed_m_s'],
            value('УСЛОВИЯ ВЫХОДА ДОСТИГНУТЫ\\s*Высота:[^\\n]+\\s*Скорость:\\s*([\\d.,]+)')
        ),
        (
            'Модуль вертикальной скорости перед касанием (KSP: последняя запись)',
            'м/с',
            abs(full['landing_vertical_speed_m_s']),
            abs(float(read_log(log)[2][-1, 1]))
        ),
        (
            'Длительность от начала программы (модель: оценка смещения времени)',
            'ч',
            (full['time_from_release_s'] + c['launch_time_offset_s']) / 3600,
            value('Время с начала миссии:\\s*([\\d.,]+)')
        )
    ]
    save_csv(
        output / 'full_comparison.csv',
        ('parameter', 'unit', 'model', 'ksp', 'absolute_difference', 'relative_difference_pct'),
        [(n, u, a, b, abs(a - b), abs(a - b) / abs(b) * 100 if b else '') for n, u, a, b in rows]
    )


def compare_ascent(log, output, config):
    """Сопоставление высот при выведении на орбиту по времени от старта."""
    measured = read_log(log)[0]
    measured = measured[measured[:, 0] < 600]
    ascent_phases = {
        'ASCENT_BOOSTERS',
        'ASCENT_CORE',
        'COAST_TO_ORBIT_BURN',
        'ORBIT_BURN_UPPER',
        'ORBIT_BURN_FINAL'
    }
    with (output / 'full_mission.csv').open(encoding='utf-8', newline='') as file:
        trajectory = np.array([(
            float(row['time_s']),
            float(row['altitude_m'])
        ) for row in csv.DictReader(file) if row['phase'] in ascent_phases])
    if len(trajectory) < 2:
        raise ValueError('Недостаточно данных расчётной траектории взлёта')
    unique_times, indexes = np.unique(trajectory[:, 0], return_index=True)
    model_heights = trajectory[indexes, 1]
    times = measured[:, 0] - config['launch_time_offset_s']
    mask = (times >= unique_times[0]) & (times <= unique_times[-1])
    if not np.any(mask):
        raise ValueError('Нет общих моментов времени для сравнения взлёта')
    # np.interp восстанавливает высоту модели в моменты записей KSP.
    predicted = np.interp(times[mask], unique_times, model_heights)
    actual = measured[mask, 1]
    residual = predicted - actual
    save_csv(
        output / 'ascent_comparison.csv',
        ('ksp_time_s', 'time_from_release_s', 'ksp_altitude_m', 'model_altitude_m', 'model_minus_ksp_m'),
        zip(measured[mask, 0], times[mask], actual, predicted, residual)
    )
    return float(np.mean(np.abs(residual)))



# ==========================================================================
# 12. ГЛАВНАЯ ПРОГРАММА
# Чтение параметров -> полная миссия -> контрольные расчёты -> сохранение результатов.
# ==========================================================================

def main():
    """Запуск математического моделирования и сохранение результатов."""
    parser = argparse.ArgumentParser(description='Восток-2 — математическое моделирование полёта')
    parser.add_argument('--log', type=Path, default=ROOT / 'logs.txt', help='Журнал полёта KSP')
    parser.add_argument(
        '--out',
        type=Path,
        default=ROOT / 'simulation_results',
        help='Каталог результатов'
    )
    parser.add_argument('--config', type=Path, help='Дополнительные параметры JSON')
    parser.add_argument('--craft', type=Path, default=ROOT / 'Vostok 2.craft', help='Файл конструкции')
    parser.add_argument(
        '--meta',
        type=Path,
        default=ROOT / 'Vostok 2.loadmeta',
        help='Файл характеристик'
    )
    parser.add_argument('--plots', action='store_true', help='Сохранить графики PNG')
    args = parser.parse_args()
    try:
        config = craft_configuration(args.config)
        craft = parse_craft(args.craft, args.meta)
        args.out.mkdir(parents=True, exist_ok=True)
        for name in RESULT_FILES:
            (args.out / name).unlink(missing_ok=True)
        write_json(args.out / 'model_parameters.json', config)
        write_json(args.out / 'craft_inventory.json', craft)
        print('ВОСТОК-2 | МАТЕМАТИЧЕСКОЕ МОДЕЛИРОВАНИЕ')
        print('=' * 70)
        print(f"Стартовая масса по файлу: {craft['metadata_mass_kg']:.1f} кг")
        print('Метод интегрирования: RK45')
        print('Расчёт всех этапов миссии...', flush=True)
        # Полный расчёт не требует запуска игры; журнал нужен для сравнения.
        full = full_mission(config, args.out, craft)
        write_json(args.out / 'full_mission_summary.json', full)
        log = args.log if args.log.is_file() else None
        if log is not None:
            summary, data = calculate(log, args.out)
            compare_full(full, log, args.out, config)
            ascent_mae = compare_ascent(log, args.out, config)
            print('\nСравнение с KSP (калибровочный полёт)')
            print('-' * 70)
            print(f"{'Параметр':<34} {'Модель':>10} {'KSP':>10} {'Разница':>10}")
            print('-' * 70)
            labels = [
                ('Апоцентр, км', 1000),
                ('Перицентр, км', 1000),
                ('Период, мин', 1),
                ('Высота EVA, м', 1),
                ('Скорость EVA, м/с', 1),
                ('Скорость снижения, м/с', 1),
                ('Длительность миссии, ч', 1)
            ]
            with (args.out / 'full_comparison.csv').open(encoding='utf-8', newline='') as file:
                for (label, scale), row in zip(labels, csv.DictReader(file)):
                    model = float(row['model']) / scale
                    reference = float(row['ksp']) / scale
                    diff = float(row['relative_difference_pct'])
                    print(f'{label:<34} {model:>10.3f} {reference:>10.3f} {diff:>9.2f}%')
            print('-' * 70)
            if args.plots:
                plot_results(args.out, data)
            print('\nКонтрольные расчёты:')
            print(f'  Взлёт и выведение: среднее расхождение высоты {ascent_mae:.2f} м')
            print(f"  Вакуумный спуск: среднее расхождение {summary['vacuum_descent']['mae_m']:.2f} м")
            print(f"  Парашютный спуск: среднее расхождение {summary['eva']['mae_m_s']:.3f} м/с")
        else:
            print(f"Орбита: {full['orbit_ap_m'] / 1000:.3f} × {full['orbit_pe_m'] / 1000:.3f} км")
            print(f"Продолжительность от старта: {full['time_from_release_h']:.3f} ч")
            print('Журнал KSP отсутствует; сравнение не выполнялось.')
        if args.plots:
            full_plots(args.out, log, config)
        print('\nМИССИЯ РАССЧИТАНА. КОСМОНАВТ ДОСТИГ ПОВЕРХНОСТИ.')
        print(f'Результаты: {args.out.resolve()}')
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as error:
        parser.exit(1, f'Ошибка: {error}\n')
RESULT_FILES = (
    'full_mission_summary.json',
    'craft_inventory.json',
    'model_parameters.json',
    'fuel_events.csv',
    'full_comparison.csv',
    'full_mission.csv',
    'ascent_comparison.csv',
    'capsule_after_eva.csv',
    'mission_events.csv',
    'summary.json',
    'convergence.csv',
    'orbit.csv',
    'descent.csv',
    'descent_comparison.csv',
    'eva_comparison.csv',
    'ksp_log.csv',
    'eva_log.csv',
    'full_fuel.png',
    'full_height.png',
    'full_speed.png',
    'full_mass.png',
    'full_thrust.png',
    'full_overload.png',
    'full_trajectory.png',
    'full_eva.png',
    'full_ascent.png',
    'orbit.png',
    'orbit_height.png',
    'descent.png',
    'descent_error.png',
    'eva.png'
)


def write_json(path, data):
    """Сохраняет параметры и результаты в читаемом формате."""
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
