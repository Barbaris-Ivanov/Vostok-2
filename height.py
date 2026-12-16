"""графики высоты по результатам simulation.py.

Запуск: python height.py
Вход: simulation_results/ (сначала запустить simulation.py с logs.txt).
Выход: Graphs/height/ (PNG, 200 dpi).
"""

# ==========================================================================
# 01. БИБЛИОТЕКИ И ТИПЫ
# ==========================================================================

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure


# ==========================================================================
# 02. ПУТИ К ФАЙЛАМ И ЭТАПЫ ПОЛЁТА
# ==========================================================================

ROOT = Path(__file__).resolve().parent
ASCENT = {
    'ASCENT_BOOSTERS', 'ASCENT_CORE', 'COAST_TO_ORBIT_BURN',
    'ORBIT_BURN_UPPER', 'ORBIT_BURN_FINAL',
}
RETURN = {'RETRO_BURN', 'VACUUM_DESCENT', 'ATMOSPHERIC_DESCENT'}
EVA = {'EVA_FREE_DESCENT', 'EVA_PARACHUTE'}


# ==========================================================================
# 03. СТРУКТУРЫ ДАННЫХ МОДЕЛИ И KSP
# ==========================================================================

@dataclass(frozen=True)
class ModelPoint:
    """Точка непрерывной расчётной траектории."""

    time: float
    height: float
    phase: str


@dataclass(frozen=True)
class KspPoint:
    """Запись журнала KSP с фактическим временем записи."""

    time: float
    height: float
    apoapsis: float
    periapsis: float
    stage: int


# ==========================================================================
# 04. ЧТЕНИЕ CSV И ЗАГРУЗКА ДАННЫХ
# ==========================================================================

def read_csv(path: Path) -> list[dict[str, str]]:
    """Читает CSV с заголовком, проверяет наличие данных."""
    with path.open(encoding='utf-8-sig', newline='') as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f'Нет данных в {path.name}')
    return rows


def load_model(path: Path, offset: float) -> list[ModelPoint]:
    # Модель отсчитывает время от освобождения креплений, KSP — от
    # начала автопилота.
    return [
        ModelPoint(float(row['time_s']) + offset,
                   float(row['altitude_m']), row['phase'])
        for row in read_csv(path)
    ]


def load_ksp(path: Path) -> list[KspPoint]:
    return [
        KspPoint(float(row['mission_time_s']), float(row['altitude_m']),
                 float(row['apoapsis_altitude_m']),
                 float(row['periapsis_altitude_m']),
                 int(float(row['stage'])))
        for row in read_csv(path)
    ]


# ==========================================================================
# 05. СОЗДАНИЕ ГРАФИКА
# ==========================================================================

def new_plot(title: str, xlabel: str) -> tuple[Figure, Axes]:
    fig = plt.figure(figsize=(10, 5.2))
    ax = fig.add_subplot(1, 1, 1)
    ax.set_title(title, fontsize=14, pad=12)
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Высота, км')
    ax.grid(True, alpha=0.25)
    return fig, ax


# ==========================================================================
# 06. ПОСТРОЕНИЕ ЛИНИИ МАТЕМАТИЧЕСКОЙ МОДЕЛИ
# ==========================================================================

def plot_model(ax: Axes, points: list[ModelPoint], scale: float = 1.0,
               origin: float = 0.0) -> None:
    if not points:
        raise ValueError('Нет точек модели для выбранного этапа')
    ax.plot([(p.time - origin) / scale for p in points],
            [p.height / 1000 for p in points],
            linewidth=1.6, label='Математическая модель')


# ==========================================================================
# 07. ПОСТРОЕНИЕ ЛИНИЙ И ТОЧЕК KSP
# ==========================================================================

def plot_ksp(ax: Axes, points: list[KspPoint], scale: float = 1.0,
             origin: float = 0.0, max_gap: float = 180.0,
             show_isolated: bool = False) -> None:
    """Соединяет соседние записи KSP, не перекрывая большие пробелы."""
    if not points:
        return

    ordered = sorted(points, key=lambda point: point.time)
    groups: list[list[KspPoint]] = [[ordered[0]]]
    for point in ordered[1:]:
        if point.time - groups[-1][-1].time > max_gap:
            groups.append([])
        groups[-1].append(point)

    label = 'KSP (линейная интерполяция)'
    isolated = []
    for group in groups:
        if len(group) < 2:
            isolated.extend(group)
            continue
        ax.plot(
            [(point.time - origin) / scale for point in group],
            [point.height / 1000 for point in group],
            color='tab:orange', linestyle='-',
            linewidth=1.8, zorder=3, label=label,
        )
        label = '_nolegend_'

    if show_isolated and isolated:
        ax.plot(
            [(point.time - origin) / scale for point in isolated],
            [point.height / 1000 for point in isolated],
            color='tab:orange', linestyle='None', marker='o',
            markersize=4, zorder=4, label='KSP (отдельные записи)',
        )


# ==========================================================================
# 08. ОФОРМЛЕНИЕ И СОХРАНЕНИЕ ГРАФИКА
# ==========================================================================

def save_plot(fig: Figure, ax: Axes, path: Path, note: str) -> None:
    ax.legend(loc='best', fontsize=9)
    fig.text(0.06, 0.035, note, fontsize=8.5, ha='left', va='bottom')
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    fig.savefig(path, dpi=200, facecolor='white')
    plt.close(fig)
    print(f'  {path.name}')


# ==========================================================================
# 09. ПОСТРОЕНИЕ ШЕСТИ ГРАФИКОВ МИССИИ
# ==========================================================================

def make_graphs(results: Path, output: Path) -> None:
    config = json.loads((results / 'model_parameters.json').read_text(encoding='utf-8'))
    summary = json.loads((results / 'full_mission_summary.json').read_text(encoding='utf-8'))
    offset = float(config['launch_time_offset_s'])
    model = load_model(results / 'full_mission.csv', offset)
    ksp = load_ksp(results / 'ksp_log.csv')
    events = {row['event']: float(row['time_s']) + offset
              for row in read_csv(results / 'mission_events.csv')}
    output.mkdir(parents=True, exist_ok=True)
    time_note = f'Смещение начала отсчёта модели: {offset:g} с (оценка из настроек).'

    # 1. Вся миссия. После EVA линия модели относится к космонавту.
    fig, ax = new_plot('Высота на протяжении всей миссии', 'Время миссии, ч')
    plot_model(ax, model, scale=3600)
    plot_ksp(ax, ksp, scale=3600, show_isolated=True)
    save_plot(fig, ax, output / '01_height_full.png',
              'После EVA линия модели показывает движение космонавта.\n'
              'KSP: соседние записи соединены; редкие орбитальные записи показаны точками.\n' + time_note)

    # 2. Выведение. Оставляем весь расчётный участок и записи KSP до орбиты.
    ascent = [p for p in model if p.phase in ASCENT]
    ksp_ascent = [p for p in ksp if p.time < 600]
    fig, ax = new_plot('Взлёт и выведение на орбиту', 'Время миссии, с')
    plot_model(ax, ascent)
    plot_ksp(ax, ksp_ascent)
    save_plot(fig, ax, output / '02_height_ascent.png',
              'Линия KSP — линейная интерполяция записей. ' + time_note)

    # 3. Один виток модели. В KSP запись раз в виток, поэтому используем
    # только зарегистрированные апоцентр и перицентр установившейся орбиты.
    start = events['ORBIT_ESTABLISHED']
    period = float(summary['orbit_period_min']) * 60
    orbit = [p for p in model if p.phase == 'ORBITAL_FLIGHT'
             and start <= p.time <= start + period]
    ksp_orbit = [p for p in ksp if p.time > 600 and p.stage == 2
                 and p.periapsis >= 70000]
    if not ksp_orbit:
        raise ValueError('Нет записей установившейся орбиты KSP')
    fig, ax = new_plot('Изменение высоты за один орбитальный виток',
                       'Время от начала витка, мин')
    plot_model(ax, orbit, scale=60, origin=start)
    stable_pe = median(p.periapsis for p in ksp_orbit)
    ax.axhline(median(p.apoapsis for p in ksp_orbit) / 1000,
               color='tab:orange', linestyle='--', label='Апоцентр KSP')
    ax.axhline(stable_pe / 1000,
               color='tab:orange', linestyle=':', label='Перицентр KSP')
    ax.set_xlim(0, period / 60)
    save_plot(fig, ax, output / '03_height_orbit.png',
              'Время относится к модели.\n'
              'Линии KSP показывают медианы апсид на установившейся орбите.')

    # 4. Возвращение: торможение, вакуумный и атмосферный спуск капсулы.
    returning = [p for p in model if p.phase in RETURN]
    ksp_return = [p for p in ksp if p.stage == 0
                  or (p.time > 600 and p.stage == 2 and p.periapsis < stable_pe - 1000)]
    origin = min(returning[0].time, ksp_return[0].time) if ksp_return else returning[0].time
    fig, ax = new_plot('Торможение и спуск капсулы',
                       'Время от начала показанного интервала, мин')
    plot_model(ax, returning, scale=60, origin=origin)
    plot_ksp(ax, ksp_return, scale=60, origin=origin)
    ax.axhline(70, linestyle='--', linewidth=1, label='Граница атмосферы')
    save_plot(fig, ax, output / '04_height_return.png',
              f'Общий нуль графика: {origin:.1f} с времени миссии. ' + time_note)

    # 5. Увеличенный участок атмосферного спуска до выхода из капсулы.
    atmosphere = [p for p in model if p.phase == 'ATMOSPHERIC_DESCENT']
    ksp_atmosphere = [p for p in ksp if p.stage == 0 and p.height <= 70000]
    origin = min(atmosphere[0].time, ksp_atmosphere[0].time) if ksp_atmosphere else atmosphere[0].time
    fig, ax = new_plot('Атмосферный спуск капсулы',
                       'Время от начала показанного интервала, с')
    plot_model(ax, atmosphere, origin=origin)
    plot_ksp(ax, ksp_atmosphere, origin=origin)
    save_plot(fig, ax, output / '05_height_atmosphere.png',
              f'Общий нуль графика: {origin:.1f} с времени миссии. ' + time_note)

    # 6. Спуск космонавта. В консольном журнале EVA нет временных меток,
    # поэтому экспериментальную зависимость h(t) не восстанавливаем.
    eva = [p for p in model if p.phase in EVA]
    origin = events['EVA_EXIT']
    fig, ax = new_plot('Спуск космонавта после выхода из капсулы',
                       'Время после выхода, с')
    plot_model(ax, eva, origin=origin)
    ax.axvline(events['PARACHUTE_OPEN'] - origin, linestyle='--',
               linewidth=1, label='Раскрытие парашюта (модель)')
    save_plot(fig, ax, output / '06_height_eva.png',
              'Только расчётная траектория: в журнале KSP нет времени отдельных записей EVA.')


# ==========================================================================
# 10. ГЛАВНАЯ ФУНКЦИЯ И ЗАПУСК ПРОГРАММЫ
# ==========================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description='Восток-2 — графики высоты')
    parser.add_argument('--results', type=Path, default=ROOT / 'simulation_results',
                        help='Каталог результатов simulation.py')
    parser.add_argument('--out', type=Path, default=ROOT / 'Graphs' / 'height',
                        help='Каталог для графиков')
    args = parser.parse_args()
    print('ВОСТОК-2 | ГРАФИКИ ВЫСОТЫ')
    try:
        make_graphs(args.results, args.out)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f'Ошибка: {error}\nСначала выполни simulation.py с logs.txt.\n')
    print(f'Готово: {args.out.resolve()}')


if __name__ == '__main__':
    main()
