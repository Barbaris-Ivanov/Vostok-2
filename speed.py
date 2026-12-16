"""графики скорости по результатам simulation.py.

Запуск: python speed.py
Вход: simulation_results/ (результаты расчёта с logs.txt).
Выход: Graphs/speed/ (PNG, 200 dpi).
"""

# ==========================================================================
# 01. БИБЛИОТЕКИ И ТИПЫ
# ==========================================================================

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure


# ==========================================================================
# 02. ПУТИ, ФИЗИЧЕСКИЕ КОНСТАНТЫ И ЭТАПЫ ПОЛЁТА
# ==========================================================================

ROOT = Path(__file__).resolve().parent
R = 600_000.0  # Радиус Кербина, м.
MU = 3.5316e12  # Гравитационный параметр Кербина, м³/с².
ASCENT = {
    'ASCENT_BOOSTERS', 'ASCENT_CORE', 'COAST_TO_ORBIT_BURN',
    'ORBIT_BURN_UPPER', 'ORBIT_BURN_FINAL',
}
EVA = {'EVA_FREE_DESCENT', 'EVA_PARACHUTE'}
MODEL_COLOR = 'tab:blue'
KSP_COLOR = 'tab:orange'
KSP_LABEL = 'Скорость по параметрам орбиты KSP'


# ==========================================================================
# 03. СТРУКТУРЫ ДАННЫХ МОДЕЛИ И KSP
# ==========================================================================

@dataclass(frozen=True)
class ModelPoint:
    """Точка рассчитанной траектории."""

    time: float
    height: float
    speed: float
    surface_speed: float
    vertical_speed: float
    phase: str


@dataclass(frozen=True)
class KspPoint:
    """Запись журнала и восстановленная инерциальная скорость."""

    time: float
    height: float
    apoapsis: float
    periapsis: float
    stage: int
    speed: float


# ==========================================================================
# 04. ЧТЕНИЕ CSV И JSON
# ==========================================================================

def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding='utf-8-sig', newline='') as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f'Нет данных в {path.name}')
    return rows


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


# ==========================================================================
# 05. ВОССТАНОВЛЕНИЕ СКОРОСТИ ПО ФОРМУЛЕ VIS-VIVA
# ==========================================================================

def orbital_speed(height: float, apoapsis: float, periapsis: float) -> float:
    # Переводим высоты в расстояния от центра Кербина.
    r = R + height
    ra = R + apoapsis
    rp = R + periapsis
    # Большая полуось эллипса: среднее расстояний до двух апсид.
    a = (ra + rp) / 2.0
    if r <= 0 or ra < rp or rp <= 0 or a <= 0:
        raise ValueError('Некорректные параметры оскулирующей орбиты')
    # Уравнение vis-viva: v² = μ(2/r − 1/a). Это расчёт, а не измерение скорости.
    speed_squared = MU * (2.0 / r - 1.0 / a)
    if not math.isfinite(speed_squared) or speed_squared < 0:
        raise ValueError('Невозможно восстановить скорость из параметров орбиты')
    return math.sqrt(speed_squared)


# ==========================================================================
# 06. ЗАГРУЗКА ТРАЕКТОРИЙ МОДЕЛИ И KSP
# ==========================================================================

def load_model(path: Path, offset: float) -> list[ModelPoint]:
    # Смещение согласует начало отсчёта времени модели и журнала KSP.
    return [
        ModelPoint(
            float(row['time_s']) + offset,
            float(row['altitude_m']),
            float(row['orbital_speed_m_s']),
            float(row['surface_speed_m_s']),
            float(row['vertical_speed_m_s']),
            row['phase'],
        )
        for row in read_csv(path)
    ]


def load_ksp(path: Path) -> list[KspPoint]:
    points = []
    for row in read_csv(path):
        time = float(row['mission_time_s'])
        height = float(row['altitude_m'])
        apoapsis = float(row['apoapsis_altitude_m'])
        periapsis = float(row['periapsis_altitude_m'])
        stage = int(float(row['stage']))
        # В журнале нет прямого измерения инерциальной скорости: восстанавливаем её.
        speed = orbital_speed(height, apoapsis, periapsis)
        points.append(KspPoint(time, height, apoapsis, periapsis, stage, speed))
    return sorted(points, key=lambda point: point.time)


# ==========================================================================
# 07. СОЗДАНИЕ ГРАФИКА
# ==========================================================================

def new_plot(title: str, xlabel: str,
             ylabel: str = 'Инерциальная скорость, м/с') -> tuple[Figure, Axes]:
    fig = plt.figure(figsize=(10, 5.2))
    ax = fig.add_subplot(1, 1, 1)
    ax.set_title(title, fontsize=14, pad=12)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)
    return fig, ax


# ==========================================================================
# 08. ПОСТРОЕНИЕ ЛИНИИ МАТЕМАТИЧЕСКОЙ МОДЕЛИ
# ==========================================================================

def plot_model(ax: Axes, points: list[ModelPoint], scale: float = 1.0,
               origin: float = 0.0) -> None:
    if not points:
        raise ValueError('Нет данных модели для выбранного этапа')
    ax.plot([(p.time - origin) / scale for p in points],
            [p.speed for p in points], color=MODEL_COLOR,
            linewidth=1.6, label='Математическая модель')


# ==========================================================================
# 09. ПОСТРОЕНИЕ ЛИНИЙ И ОТДЕЛЬНЫХ ТОЧЕК KSP
# ==========================================================================

def plot_ksp(ax: Axes, points: list[KspPoint], scale: float = 1.0,
             origin: float = 0.0, max_gap: float = 180.0) -> None:
    """Соединяет частые записи линией, редкие оставляет точками."""
    if not points:
        return
    # Сортируем записи и не соединяем их через промежутки больше max_gap.
    ordered = sorted(points, key=lambda point: point.time)
    groups: list[list[KspPoint]] = [[ordered[0]]]
    for point in ordered[1:]:
        if point.time - groups[-1][-1].time > max_gap:
            groups.append([])
        groups[-1].append(point)

    label = KSP_LABEL
    isolated: list[KspPoint] = []
    for group in groups:
        if len(group) == 1:
            isolated.extend(group)
            continue
        ax.plot([(p.time - origin) / scale for p in group],
                [p.speed for p in group], color=KSP_COLOR,
                linewidth=1.8, zorder=3, label=label)
        label = '_nolegend_'

    # Одиночные записи показываем отдельными точками.
    if isolated:
        ax.plot([(p.time - origin) / scale for p in isolated],
                [p.speed for p in isolated], color=KSP_COLOR,
                linestyle='None', marker='o', markersize=4,
                zorder=4, label='KSP (отдельные расчётные значения)')


# ==========================================================================
# 10. ОФОРМЛЕНИЕ И СОХРАНЕНИЕ ГРАФИКОВ
# ==========================================================================

def save_plot(fig: Figure, ax: Axes, path: Path, note: str) -> None:
    ax.legend(loc='best', fontsize=9)
    fig.text(0.06, 0.035, note, fontsize=8.5, ha='left', va='bottom')
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(path, dpi=200, facecolor='white')
    plt.close(fig)
    print(f'  {path.name}')


# ==========================================================================
# 11. ПОДГОТОВКА ДАННЫХ И ПОСТРОЕНИЕ ШЕСТИ ГРАФИКОВ
# ==========================================================================

def make_graphs(results: Path, output: Path) -> None:
    config = read_json(results / 'model_parameters.json')
    summary = read_json(results / 'full_mission_summary.json')
    offset = float(config['launch_time_offset_s'])
    model = load_model(results / 'full_mission.csv', offset)
    ksp = load_ksp(results / 'ksp_log.csv')
    events = {row['event']: float(row['time_s']) + offset
              for row in read_csv(results / 'mission_events.csv')}
    output.mkdir(parents=True, exist_ok=True)
    speed_note = 'KSP: скорость восстановлена по формуле vis-viva; линии соединяют записи.'
    time_note = f'Смещение начала отсчёта модели: {offset:g} с (оценка из настроек).'

    # 1. Вся миссия. Инерциальная скорость остаётся ненулевой при посадке:
    # вместе с поверхностью космонавт вращается вокруг центра Кербина.
    fig, ax = new_plot('Скорость на протяжении всей миссии', 'Время миссии, ч')
    plot_model(ax, model, scale=3600)
    plot_ksp(ax, ksp, scale=3600)
    save_plot(fig, ax, output / '01_speed_full.png',
              speed_note + '\nПосле EVA модель описывает космонавта; KSP до EVA. ' + time_note)

    # 2. Активный разгон и формирование орбиты.
    ascent = [p for p in model if p.phase in ASCENT]
    ksp_ascent = [p for p in ksp if p.time < 600]
    fig, ax = new_plot('Скорость при взлёте и выведении на орбиту', 'Время миссии, с')
    plot_model(ax, ascent)
    plot_ksp(ax, ksp_ascent)
    save_plot(fig, ax, output / '02_speed_ascent.png', speed_note + '\n' + time_note)

    # 3. Один виток модели.
    orbit_start = events['ORBIT_ESTABLISHED']
    period = float(summary['orbit_period_min']) * 60.0
    orbit = [p for p in model if p.phase == 'ORBITAL_FLIGHT'
             and orbit_start <= p.time <= orbit_start + period]
    ksp_orbit = [p for p in ksp if p.time > 600 and p.stage == 2
                 and p.periapsis >= 70_000]
    if not ksp_orbit:
        raise ValueError('Нет записей установившейся орбиты KSP')
    # Для одного витка используем медианные апсиды KSP, а не выдуманную кривую.
    ap = median(p.apoapsis for p in ksp_orbit)
    pe = median(p.periapsis for p in ksp_orbit)
    v_ap = orbital_speed(ap, ap, pe)
    v_pe = orbital_speed(pe, ap, pe)
    fig, ax = new_plot('Изменение скорости за один орбитальный виток',
                       'Время от начала витка, мин')
    plot_model(ax, orbit, scale=60, origin=orbit_start)
    ax.axhline(v_ap, color=KSP_COLOR, linestyle='--',
               label='Скорость в апоцентре KSP (расчёт)')
    ax.axhline(v_pe, color=KSP_COLOR, linestyle=':',
               label='Скорость в перицентре KSP (расчёт)')
    ax.set_xlim(0, period / 60)
    save_plot(fig, ax, output / '03_speed_orbit.png',
              'Границы скорости вычислены из зарегистрированных апсид KSP.\n'
              'Непрерывных экспериментальных измерений за один виток нет.')

    # 4. Торможение: выделяем короткий манёвр отдельным графиком.
    braking = [p for p in model if p.phase == 'RETRO_BURN']
    ksp_braking = [p for p in ksp if p.time > 600 and p.stage == 2
                   and p.periapsis < pe - 1000]
    if not braking or not ksp_braking:
        raise ValueError('Нет данных этапа торможения')
    # Общий ноль времени для расчётной и экспериментальной серий.
    origin = min(braking[0].time, ksp_braking[0].time)
    fig, ax = new_plot('Скорость при торможении с орбиты',
                       'Время от начала показанного интервала, с')
    plot_model(ax, braking, origin=origin)
    plot_ksp(ax, ksp_braking, origin=origin)
    save_plot(fig, ax, output / '04_speed_braking.png',
              speed_note + f'\nОбщий нуль графика: {origin:.1f} с времени миссии. ' + time_note)

    # 5. Атмосферный спуск: сравниваем одну и ту же систему отсчёта.
    atmosphere = [p for p in model if p.phase == 'ATMOSPHERIC_DESCENT']
    ksp_atmosphere = [p for p in ksp if p.stage == 0 and p.height <= 70_000]
    if not atmosphere or not ksp_atmosphere:
        raise ValueError('Нет данных атмосферного спуска')
    origin = min(atmosphere[0].time, ksp_atmosphere[0].time)
    fig, ax = new_plot('Скорость при атмосферном спуске капсулы',
                       'Время от начала показанного интервала, с')
    plot_model(ax, atmosphere, origin=origin)
    plot_ksp(ax, ksp_atmosphere, origin=origin)
    save_plot(fig, ax, output / '05_speed_atmosphere.png',
              speed_note + f'\nОбщий нуль графика: {origin:.1f} с времени миссии. ' + time_note)

    # 6. EVA: сравниваем непосредственно записанные вертикальные скорости.
    # В журнале нет времени записей, поэтому независимая переменная — высота.
    eva = [p for p in model if p.phase in EVA]
    eva_log = read_csv(results / 'eva_log.csv')
    if not eva:
        raise ValueError('Нет данных спуска космонавта')
    fig, ax = new_plot('Вертикальная скорость спуска космонавта',
                       'Высота, км', 'Скорость вниз, м/с')
    ax.plot([p.height / 1000 for p in eva],
            [-p.vertical_speed for p in eva], color=MODEL_COLOR,
            linewidth=1.6, label='Математическая модель')
    ax.plot([float(row['surface_altitude_m']) / 1000 for row in eva_log],
            [-float(row['vertical_speed_m_s']) for row in eva_log],
            color=KSP_COLOR, linewidth=1.8, label='KSP (записи журнала)')
    ax.axvline(float(config['chute_open_altitude_m']) / 1000,
               color='0.45', linestyle='--', linewidth=1,
               label='Раскрытие парашюта (модель)')
    # Высота уменьшается слева направо, как при спуске космонавта.
    ax.invert_xaxis()
    save_plot(fig, ax, output / '06_speed_eva.png',
              'Скорость вниз = −Vy. KSP: высота над рельефом; модель: над сферической поверхностью.\n'
              'По оси X — высота, поскольку временных меток EVA в журнале нет.')


# ==========================================================================
# 12. ГЛАВНАЯ ФУНКЦИЯ И ЗАПУСК ПРОГРАММЫ
# ==========================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description='Восток-2 — графики скорости')
    parser.add_argument('--results', type=Path, default=ROOT / 'simulation_results',
                        help='Каталог результатов simulation.py')
    parser.add_argument('--out', type=Path, default=ROOT / 'Graphs' / 'speed',
                        help='Каталог для графиков')
    args = parser.parse_args()
    print('ВОСТОК-2 | ГРАФИКИ СКОРОСТИ')
    try:
        make_graphs(args.results, args.out)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f'Ошибка: {error}\nСначала выполни simulation.py с logs.txt.\n')
    print(f'Готово: {args.out.resolve()}')


if __name__ == '__main__':
    main()

