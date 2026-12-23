import csv
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

# 01. ПАРАМЕТРЫ ПЛАНЕТЫ И АППАРАТА (СИ)
# Параметры планеты
R = 600000                  # Радиус планеты
MU = 3.5316e12              # Гравитационный параметр планеты
G0 = 9.80665                # Стандартное ускорение свободного падения
ATMOSPHERE = 70000          # Верхняя граница атмосферы
ROTATION_PERIOD = 21549.425 # Период вращения планеты
OMEGA = np.array([0, 0, 2 * np.pi / ROTATION_PERIOD])  # Вектор угловой скорости

# Параметры атмосферы
DENSITY_HEIGHT = np.array([0, 5000, 10000, 15000, 20000, 30000, 40000, 50000, 60000, 69900, 70000])  # Узловые высоты
DENSITY_VALUE = np.array([1.128, .602585, .281833, .107922, .0400046, .00570945,
                          .00100076, .000221782, .0000380363, 1.225e-8, 1e-10])  # Плотность на этих высотах

# Двигатели и масса аппарата
MAX_THRUST = np.array([1296000, 388000, 188000, 20000])  # Максимальная тяга в вакууме
SEA_THRUST = np.array([1219225.806, 362612.903, 130395.512, 16875.0])  # Тяга на уровне моря
ISP = np.array([301.923847867, 303.226891917, 320.372850998, 320.000016625])  # Удельный импульс в вакууме
FUEL_FLOW = MAX_THRUST / (G0 * ISP)  # Массовый расход топлива при полной тяге
DRY_MASS = np.array([9860., 4779.632812, 1912.7, 624.8])  # Масса блоков без топлива
FULL_FUEL = np.array([24000., 18000., 3300., 1600.])  # Полный запас топлива по блокам
PRELAUNCH_BURN = 5.26  # Время работы двигателей до освобождения креплений
INITIAL_FUEL = FULL_FUEL.copy()  # Копирование полного запаса топлива
INITIAL_FUEL[:2] -= PRELAUNCH_BURN * FUEL_FLOW[:2]  # Вычитание топлива, потраченного до взлёта
CAPSULE_MASS = 900  # Масса капсулы вместе с космонавтом
EVA_MASS = 94      # Масса космонавта со снаряжением

# Аэродинамические параметры ракеты
DRAG_SPEED = np.array([0, 200, 300, 450, 700, 900, 1100])  # Узловые скорости для сопротивления
DRAG_AREA = 1.0384 * np.array([7.5, 6.3, 7.0, 7.9, 7.6, 9.0, 10.2])  # Эффективные площади сопротивления
NORMAL_SPEED = np.array([0, 280, 350, 450, 700, 1000])  # Узловые скорости для нормальной силы
NORMAL_AREA = 0.9419 * np.array([0, 7, 10, 20, 24, 28])  # Эффективные площади нормальной силы
CORE_NORMAL_AREA = 11.5  # Эффективная площадь нормальной силы центрального блока

# Отделение ступеней
CORE_SEPARATION_DV = np.array([-11.9, 57.4])  # Поправка скорости при отделении центрального блока
UPPER_SEPARATION_DV = np.array([1.2, 11.])  # Поправка скорости при отделении верхней ступени

# Параметры ориентации аппарата
BURN_ALIGNMENT_ANGLE = 103.2  # Начальная ошибка ориентации при орбитальном разгоне
BURN_ALIGNMENT_TIME = 0.720   # Постоянная времени затухания ошибки ориентации
BURN_PITCH_BIAS = 0.612       # Базовое отклонение направления тяги при разгоне
BURN_BIAS_CHANGE = 0.371      # Уменьшение ошибки ориентации с ростом скорости
SERVICE_BIAS = 0.605         # Установившаяся ошибка ориентации служебного двигателя
SERVICE_ALIGNMENT_ANGLE = 1.519  # Амплитуда начальной поправки ориентации служебного двигателя
SERVICE_ALIGNMENT_TIME = 9.956   # Постоянная времени затухания этой поправки
UPPER_SEPARATION_DELAY = 1.6      # Задержка при переключении ступени

# Атмосферное давление и аэродинамическое сопротивление
PRESSURE_SCALE = 5267  # Характерный масштаб уменьшения атмосферного давления
ASCENT_AREA = 7.8      # Базовая эффективная площадь сопротивления ракеты
CORE_AREA = 5.64       # Эффективная площадь сопротивления центрального блока
UPPER_AREA = 8         # Эффективная площадь сопротивления верхней ступени
CAPSULE_AREA = 2.65    # Базовая эффективная площадь сопротивления капсулы

CAPSULE_SPEED = np.array([0, 200, 270, 350, 400, 600, 1000, 1500, 2000, 2350])  # Узловые скорости капсулы
CAPSULE_DRAG = np.array([2.65, 2.65, 2.9, 8.0, 7.8, 5.5, 5.34, 5.4, 5.65, 7.0])  # Эффективные площади сопротивления капсулы

EVA_AREA = 0.687        # Эффективная площадь сопротивления космонавта
CHUTE_AREA = 0.403      # Эффективная площадь сопротивления парашюта
CHUTE_LIFT_AREA = 2.338 # Эффективная площадь подъёмной силы парашюта

# Параметры миссии и управления
TARGET_AP = 100000         # Целевая высота апоцентра при выведении
TARGET_PE = 75000          # Целевая высота перицентра при выходе на орбиту
DEORBIT_PE = 25000         # Целевая высота перицентра после торможения
ORBIT_COUNT = 16           # Количество полных оборотов вокруг планеты
HEADING = 90               # Курс полёта на восток
TURN_START = 1200          # Высота начала наклона ракеты
TURN_END = 48000           # Высота завершения программного наклона
MAX_Q = 35000              # Целевой предел скоростного напора
BOOSTER_TIME = 65          # Момент отделения боковых блоков от начала миссии

# Параметры спуска и приземления
EJECTION_ALT = 7000        # Верхняя допустимая высота выхода космонавта над рельефом
MIN_EJECTION_ALT = 2800    # Минимальная высота выхода космонавта над рельефом
MAX_EJECTION_SPEED = 200   # Максимальная скорость выхода космонавта
CHUTE_ALT = 6500           # Высота подачи команды на раскрытие парашюта
CHUTE_OPEN_ALT = 1000      # Расчётная высота фактического раскрытия парашюта
GROUND_ALT = 1650          # Приближённая высота местного рельефа над уровнем моря



# 02. НАЧАЛЬНЫЕ УСЛОВИЯ (ПЕРВАЯ ЗАПИСЬ ПОСЛЕ ОСВОБОЖДЕНИЯ КРЕПЛЕНИЙ)
START_TIME = 7.36  # Время начала моделирования после освобождения креплений
START_POSITION = np.array([596227.905643, 68064.115533, -1018.835258])  # Начальные координаты ракеты (x, y, z)
START_VELOCITY = np.array([4.954540, 176.632399, -0.044138])  # Начальный вектор скорости ракеты (vx, vy, vz)
START_MASS = CAPSULE_MASS + sum(DRY_MASS) + sum(INITIAL_FUEL)  # Полная начальная масса ракеты
RTOL = 1e-9        # Относительный допуск локальной ошибки интегрирования
ATOL = 1e-7        # Абсолютный допуск локальной ошибки интегрирования
ACTIVE_STEP = 0.25 # Максимальный шаг интегрирования при работающих двигателях

# 03. ГЕОМЕТРИЯ, АТМОСФЕРА И ОРБИТА
def height(state):
    return np.linalg.norm(state[:3]) - R

def relative_velocity(state):
    # Скорость ракеты относительно вращающейся атмосферы
    return state[3:6] - np.cross(OMEGA, state[:3])

def radial_speed(state):
    r = state[:3]
    return np.dot(r, state[3:6]) / np.linalg.norm(r)

def density(h):
    if h >= ATMOSPHERE:
        return 0.0
    return np.exp(np.interp(max(h, 0), DENSITY_HEIGHT, np.log(DENSITY_VALUE))) # interp - промежуточное значение

# расчет параметров орбиты
def orbit(state):
    r, v = state[:3], state[3:6]
    radius = np.linalg.norm(r)
    energy = np.dot(v, v) / 2 - MU / radius # удельная механическая энергия аппарата
    angular = np.cross(r, v) # вектор удельного момента импульса
    eccentricity = np.linalg.norm(np.cross(v, angular) / MU - r / radius) # эксцентриситет орбиты
    rp = np.dot(angular, angular) / (MU * (1 + eccentricity)) # радиус перицентра
    if energy >= 0:
        return np.inf, rp - R, np.inf
    a = -MU / (2 * energy) # большая полуось
    ra = 2 * a - rp
    period = 2 * np.pi * np.sqrt(a**3 / MU) # третий закон Кеплера
    return ra - R, rp - R, period

# 04. ПРОГРАММА УПРАВЛЕНИЯ
def time_to_apoapsis(state):
    ap, pe, period = orbit(state)
    a = R + (ap + pe) / 2 # большая полуось
    e = (ap - pe) / (2 * a) # эксцентриситет
    r, v = state[:3], state[3:6]
    E = np.arctan2(np.dot(r, v) / np.sqrt(MU * a), 1 - np.linalg.norm(r) / a) # эксцентрическая аномалия
    return (np.pi - (E - e * np.sin(E))) % (2 * np.pi) * period / (2 * np.pi)

# функция определяет направление тяги двигателей в трёхмерном пространстве
def direction(state, mode, elapsed=0, active=()):
    r, v = state[:3], state[3:6]
    if mode == "retro":  # режим торможения
        return -v / np.linalg.norm(v)
    if mode == "prograde": # при орбитальном разгоне
        along = v / np.linalg.norm(v)
        up = r / np.linalg.norm(r)
        normal = up - np.dot(up, along) * along
        normal /= np.linalg.norm(normal)
        # расчёт угла отклонения тяги
        angle = SERVICE_BIAS - SERVICE_ALIGNMENT_ANGLE * np.exp(-elapsed / SERVICE_ALIGNMENT_TIME)
        if 2 in active:
            angle = BURN_PITCH_BIAS
            angle += BURN_ALIGNMENT_ANGLE * np.exp(-elapsed / BURN_ALIGNMENT_TIME)
            angle -= BURN_BIAS_CHANGE * np.clip((np.linalg.norm(v) - 800) / 1500, 0, 1)
        angle = np.radians(angle)
        return along * np.cos(angle) + normal * np.sin(angle)
    # выведение ракеты
    up = r / np.linalg.norm(r)
    east = np.cross([0, 0, 1], up)
    east /= np.linalg.norm(east)
    north = np.cross(up, east)
    delay = 0.9 if height(state) < 8000 else 0.45
    portion = np.clip((height(state) - delay * radial_speed(state) - TURN_START) / (TURN_END - TURN_START), 0, 1) # Доля выполнения поворота с учётом задержки
    pitch = np.radians(90 - 82 * portion)  # Угол наклона ракеты от горизонта (от 90 до 8 градусов)
    heading = np.radians(HEADING)
    horizontal = np.cos(heading) * north + np.sin(heading) * east # Направление движения в горизонтальной плоскости
    return np.sin(pitch) * up + np.cos(pitch) * horizontal  # Итоговый единичный вектор направления тяги

# определяет, на какую долю максимальной тяги должны работать двигатели в зависимости от этапа полёта.
def throttle(state, mode):
    if mode == "ascent": # при взлёте
        v_rel = relative_velocity(state)
        q = density(height(state)) * np.dot(v_rel, v_rel) / 2 # Рассчитываем скоростной напор
        return np.clip(MAX_Q / max(q, 1), 0.55, 1)
    if mode == "prograde": # при орбитальном разгоне
        remaining = TARGET_PE - orbit(state)[1]
        if remaining < 5000:
            return 0.2
        if remaining < 20000:
            return 0.5
        return 1.0

    # Управление тягой при сходе с орбиты
    remaining = orbit(state)[1] - DEORBIT_PE
    if remaining < 10000:
        return 0.1
    if remaining < 30000:
        return 0.2
    return 0.4

# вектор силы тяги работающих двигателей и расход топлива каждой группы двигателей
def engine(state, active, mode, elapsed=0): # elapsed время с начала текущего этапа
    rates = np.zeros(4)
    if not active:
        return np.zeros(3), rates
    u = throttle(state, mode)
    rates[list(active)] = FUEL_FLOW[list(active)] * u # Расход топлива работающих двигателей с учётом доли тяги
    pressure_ratio = np.exp(-max(height(state), 0) / PRESSURE_SCALE) if height(state) < ATMOSPHERE else 0 # отношение текущего атмосферного давления к давлению на поверхности планеты.
    thrust = sum(MAX_THRUST[list(active)] - (MAX_THRUST[list(active)] - SEA_THRUST[list(active)]) * pressure_ratio) * u # рассчитываем суммарную тягу работающих двигателей с учётом атмосферного давления и установленной доли тяги.
    return thrust * direction(state, mode, elapsed, active), rates

# 05. СИСТЕМА ОБЫКНОВЕННЫХ ДИФФЕРЕНЦИАЛЬНЫХ УРАВНЕНИЙ
def equations(t, state, active=(), mode="ascent", area=0, beginning=0):
    r = state[:3]
    v = state[3:6]
    m = state[6]
    radius = np.linalg.norm(r)

    gravity = -MU * r / radius**3
    thrust, rates = engine(state, active, mode, t - beginning)
    v_rel = relative_velocity(state)
    speed = np.linalg.norm(v_rel)
    q = 0.5 * density(radius - R) * speed**2 # скоростной напор
    drag = np.zeros(3) # сила аэродинамического сопротивления
    normal_force = np.zeros(3) # поперечная аэродинамическая сила
    if speed > 0:
        along = v_rel / speed
        if mode == "ascent" and active:
            axis = direction(state, mode)
            normal = axis - np.dot(axis, along) * along # Из вектора направления ракеты вычитаем его проекцию на направление относительной скорости.
            if 0 in active:
                area = np.interp(speed, DRAG_SPEED, DRAG_AREA) # эффективная площадь продольного сопротивления.
                normal_area = np.interp(speed, NORMAL_SPEED, NORMAL_AREA) # эффективная площадь для поперечной силы.
            else:
                normal_area = CORE_NORMAL_AREA
            normal_force = q * normal_area * normal # рассчитываем поперечную силу
        if mode == "capsule":
            area = np.interp(speed, CAPSULE_SPEED, CAPSULE_DRAG) # определяем эффективную площадь сопротивления в зависимости от скорости.
        if mode == "chute":
            up = r / radius
            normal = up - np.dot(up, along) * along
            if np.linalg.norm(normal) > 1e-8: # Проверяем, что длина вектора не слишком близка к нулю, чтобы избежать некорректной нормализации.
                normal_force = q * CHUTE_LIFT_AREA * normal / np.linalg.norm(normal) # Рассчитываем подъёмную силу
        drag = -q * area * along # Сила аэродинамического сопротивления

    acceleration = gravity + (thrust + drag + normal_force) / m # Расчёт итогового ускорения
    return np.concatenate((v, acceleration, [-sum(rates)], -rates)) # Возвращаем производные всех 11 переменных

#06. ЧИСЛЕННОЕ РЕШЕНИЕ И СОБЫТИЯ

# создаёт условие остановки численного решения.
def event(function, crossing):
    def check(t, state):
        return function(state)  # Вычисление значения условия события
    check.terminal = True  # Остановка интегрирования при наступлении события
    check.direction = crossing  # Направление пересечения нуля
    return check  # Возвращаем настроенную функцию события

# рассчитывает движение ракеты на определённом этапе с помощью RK45.
# t — текущее время, state — состояние ракеты, duration — максимальная длительность этапа, name — название этапа, records — список результатов, area — эффективная площадь сопротивления, active — работающие группы двигателей, mode — режим движения, stop — дополнительное событие остановки, step — параметр шага интегрирования и записи результатов
def integrate(t, state, duration, name, records, area=0, active=(), mode="ascent", stop=None, step=1):
    end = t + duration # Вычисляем максимально допустимое время окончания текущего этапа.
    beginning = t
    active = list(active)
    while t < end - 1e-8:
        ground = GROUND_ALT if name.startswith(("ATMOSPHERIC", "EVA", "CAPSULE")) else 0 # Определяем высоту поверхности
        events = [event(lambda s: height(s) - ground, -1)] # возвращает разницу между текущей высотой и высотой поверхности.
        if stop is not None:
            events.append(stop)
        for group in active:
            events.append(event(lambda s, g=group: s[7 + g], -1)) # Для каждой работающей группы двигателей создаём событие исчерпания топлива.

        sol = solve_ivp(
            lambda time, s: equations(time, s, active, mode, area, beginning),
            (t, end), state, method="RK45", rtol=RTOL, atol=ATOL,
            max_step=min(step, ACTIVE_STEP) if active else step, events=events, dense_output=True)

        if not sol.success:
            raise RuntimeError(sol.message)

        # Сохраняем расчётные точки.
        times = np.r_[np.arange(t, sol.t[-1], max(1, step)), sol.t[-1]]
        for time, s in zip(times, sol.sol(times).T):
            force, _ = engine(s, active, mode, time - beginning)
            ap, pe, _ = orbit(s)
            vr = relative_velocity(s)
            rho = density(height(s))
            records.append([time, name, *s[:7], *s[7:11], height(s),
                            np.linalg.norm(s[3:6]), np.linalg.norm(vr),
                            radial_speed(s), np.linalg.norm(force), rho,
                            rho * np.dot(vr, vr) / 2, ap, pe])
        t, state = sol.t[-1], sol.y[:, -1].copy()

        if len(sol.t_events[0]):
            return t, state, "ground"
        offset = 1
        if stop is not None:
            if len(sol.t_events[1]):
                return t, state, "target"
            offset = 2
        empty = [g for g, hits in zip(active, sol.t_events[offset:]) if len(hits)]
        if not empty:
            break
        for group in empty:
            state[7 + group] = 0
            active.remove(group)
        if not active:
            return t, state, "fuel"
    return t, state, "time"


def detach(state, group, dv=None): # - group — индекс отделяемой группы двигателей. dv — поправка скорости при отделении ступени. Если None, скорость не изменяется.
    state = state.copy()
    state[6] -= DRY_MASS[group] + state[7 + group] # Уменьшает общую массу ракеты
    state[7 + group] = 0 # Обнуляет запас топлива отделённой ступени
    if dv is not None:
        up = state[:3] / np.linalg.norm(state[:3])
        along = state[3:6] - np.dot(state[3:6], up) * up
        along /= np.linalg.norm(along)
        state[3:6] += dv[0] * up + dv[1] * along # При необходимости изменяет скорость ракеты
    return state

# ==========================================================================
# 07. ПРОХОЖДЕНИЕ ЭТАПОВ МИССИИ
# ==========================================================================

def mission(records, capsule_records):
    state = np.r_[START_POSITION, START_VELOCITY, START_MASS, INITIAL_FUEL]
    t = START_TIME

    # выполнение одного этапа полёта
    def segment(name, duration, **options):
        nonlocal t, state
        t, state, reason = integrate(t, state, duration, name, records, **options)
        print(f"{name}: t={t:.1f} с, h={height(state):.1f} м, {reason}")
        if reason == "ground" and name != "EVA_PARACHUTE":
            raise RuntimeError("Преждевременное достижение поверхности")
        return reason

    # 1. Взлёт; боковые блоки отделяются в 65 с от начала автопилота.
    segment("ASCENT_BOOSTERS", BOOSTER_TIME - t, area=ASCENT_AREA, active=(0, 1))
    state = detach(state, 0)
    ap_stop = event(lambda s: orbit(s)[0] - TARGET_AP, 1)
    if orbit(state)[0] < TARGET_AP:
        segment("ASCENT_CORE", 180, area=CORE_AREA, active=(1,), stop=ap_stop)
    if orbit(state)[0] < TARGET_AP - 1:
        raise RuntimeError("Не достигнут целевой апоцентр")
    state = detach(state, 1, CORE_SEPARATION_DV)

    # 2. Разгон до орбиты: приближённое время до апоцентра из закона Кеплера.
    ap, pe, period = orbit(state)
    a = (2 * R + ap + pe) / 2
    va = np.sqrt(MU * (2 / (R + ap) - 1 / a))
    dv = max(0, np.sqrt(MU / (R + ap)) - va)
    half_burn = dv * state[6] / MAX_THRUST[2] / 2
    if time_to_apoapsis(state) > half_burn:
        if segment("COAST", 600, area=UPPER_AREA,
                   stop=event(lambda s: time_to_apoapsis(s) - half_burn, -1)) != "target":
            raise RuntimeError("Не достигнут момент начала орбитального разгона")
    pe_stop = event(lambda s: orbit(s)[1] - TARGET_PE, 1)
    segment("ORBITAL_BURN_UPPER", 350, active=(2,), mode="prograde", area=UPPER_AREA, stop=pe_stop)
    # Отделение допустимо только после выработки топлива верхней ступени.
    if state[9] > 0.01:
        raise RuntimeError("Цель достигнута до выработки верхней ступени; схема возврата требует отдельной проверки")
    state = detach(state, 2, UPPER_SEPARATION_DV)
    segment("UPPER_SEPARATION", UPPER_SEPARATION_DELAY, area=UPPER_AREA)
    if orbit(state)[1] < TARGET_PE - 0.1:
        segment("ORBITAL_BURN_FINAL", 350, active=(3,), mode="prograde", area=UPPER_AREA, stop=pe_stop)
    ap, pe, period = orbit(state)
    if not np.isfinite(period) or pe < TARGET_PE - 1:
        raise RuntimeError("Устойчивая орбита не сформирована")
    print(f"Орбита: Ap={ap/1000:.2f} км, Pe={pe/1000:.2f} км, T={period/60:.2f} мин")

    # 3. Орбитальный полёт и ожидание апоцентра для торможения.
    segment("ORBITAL_FLIGHT", ORBIT_COUNT * period, step=30)
    # Время до апоцентра вычисляем из текущего состояния, без телеметрии.
    time_to_ap = time_to_apoapsis(state)
    if time_to_ap < 240:
        time_to_ap += period
    segment("DEORBIT_PREPARATION", time_to_ap - 10, step=10)

    # 4. Торможение, отделение капсулы, вход в атмосферу.
    retro_stop = event(lambda s: orbit(s)[1] - DEORBIT_PE, -1)
    segment("RETRO_BURN", 350, active=(3,), mode="retro", stop=retro_stop)
    if orbit(state)[1] > DEORBIT_PE + 1:
        raise RuntimeError("Не достигнут целевой перицентр торможения")
    state = detach(state, 3)

    if segment("VACUUM_DESCENT", 5000, area=CAPSULE_AREA, mode="capsule", step=5,
               stop=event(lambda s: height(s) - ATMOSPHERE, -1)) != "target":
        raise RuntimeError("Не достигнута граница атмосферы")
    # Высота над условной поверхностью в районе спуска; карты рельефа нет.
    def ejection(s):
        return max((height(s) - GROUND_ALT - EJECTION_ALT) / EJECTION_ALT,
                   (np.linalg.norm(relative_velocity(s)) - MAX_EJECTION_SPEED) / MAX_EJECTION_SPEED,
                   radial_speed(s) / MAX_EJECTION_SPEED)

    reason = segment("ATMOSPHERIC_DESCENT", 2000, area=CAPSULE_AREA, mode="capsule",
                     stop=event(ejection, -1))
    if reason != "target" or height(state) - GROUND_ALT < MIN_EJECTION_ALT:
        raise RuntimeError("Не выполнены условия выхода космонавта")

    # 5. Отдельные задачи Коши для капсулы и космонавта, без импульса выхода.
    capsule = state.copy()
    capsule[6] -= EVA_MASS
    t_eva = t
    state[6] = EVA_MASS
    # Подача команды и физическое раскрытие — разные события.
    if height(state) - GROUND_ALT > CHUTE_ALT:
        if segment("EVA_FREE_DESCENT", 1000, area=EVA_AREA,
                   stop=event(lambda s: height(s) - GROUND_ALT - CHUTE_ALT, -1)) != "target":
            raise RuntimeError("Не достигнута высота команды парашюту")
    if height(state) - GROUND_ALT > CHUTE_OPEN_ALT:
        if segment("EVA_CHUTE_ARMED", 1000, area=EVA_AREA,
                   stop=event(lambda s: height(s) - GROUND_ALT - CHUTE_OPEN_ALT, -1)) != "target":
            raise RuntimeError("Не достигнута высота раскрытия парашюта")
    reason = segment("EVA_PARACHUTE", 4000, area=CHUTE_AREA, mode="chute")
    if reason != "ground":
        raise RuntimeError("Посадка не достигнута")
    print(f"Скорость перед поверхностью: {np.linalg.norm(relative_velocity(state)):.2f} м/с; вертикальная: {radial_speed(state):.2f} м/с")
    _, _, capsule_end = integrate(t_eva, capsule, 2000, "CAPSULE_AFTER_EVA", capsule_records, area=CAPSULE_AREA, mode="capsule")
    if capsule_end != "ground":
        raise RuntimeError("Не достигнута поверхность для капсулы")


# ==========================================================================
# 08. СОХРАНЕНИЕ РЕЗУЛЬТАТОВ
# ==========================================================================

def save(path, records):
    with open(path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["time", "phase", "x", "y", "z", "vx", "vy", "vz", "mass",
                         "fuel_boosters", "fuel_core", "fuel_upper", "fuel_service",
                         "altitude", "inertial_speed", "surface_speed", "vertical_speed",
                         "thrust", "density", "dynamic_pressure", "apoapsis", "periapsis"])
        writer.writerows(records)


if __name__ == "__main__":
    output = Path(__file__).resolve().parent / "simulation_results_v6"
    output.mkdir(exist_ok=True)
    records, capsule_records = [], []
    try:
        mission(records, capsule_records)
    finally:
        save(output / "full_mission.csv", records)
        save(output / "capsule_after_eva.csv", capsule_records)
        print("Результаты:", output)
