"""характеристическая скорость и баланс топлива.

Запуск: python delta_v.py
Вход: simulation_results/full_mission.csv, craft_inventory.json,
      model_parameters.json.
Выход: Graphs/delta_v/ (PNG, 200 dpi, CSV).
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

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

# ==========================================================================
# 02. ПУТИ, КОНСТАНТЫ И ЭТАПЫ МИССИИ
# ==========================================================================
ROOT = Path(__file__).resolve().parent
G0 = 9.80665
H_ATM = 70_000.0
BANKS = ('boosters', 'core', 'upper', 'service')
BANK_NAMES = ('Боковые блоки', 'Центральный блок', 'Верхняя ступень', 'Служебный блок')
PHASE_NAMES = {
    'ASCENT_BOOSTERS': 'Взлёт (боковые\nи центральный)',
    'ASCENT_CORE': 'Центральный\nблок',
    'ORBIT_BURN_UPPER': 'Верхняя\nступень',
    'ORBIT_BURN_FINAL': 'Довыведение',
    'RETRO_BURN': 'Торможение',
}
BLUE = 'tab:blue'
ORANGE = 'tab:orange'


# ==========================================================================
# 03. СТРУКТУРЫ ДАННЫХ: ДВИГАТЕЛИ И БАЛАНС
# ==========================================================================
@dataclass(frozen=True)
class EngineBank:
    """Эффективные параметры группы двигателей из simulation.py."""

    mass_flow: float
    vacuum_thrust: float
    sea_thrust: float

    @property
    def vacuum_isp(self) -> float:
        return self.vacuum_thrust / (self.mass_flow * G0)

    def exhaust_velocity(self, pressure_ratio: float) -> float:
        thrust = self.vacuum_thrust + (self.sea_thrust - self.vacuum_thrust) * pressure_ratio
        return thrust / self.mass_flow


@dataclass
class Balance:
    burned: float = 0.0
    discarded: float = 0.0
    dv: float = 0.0
    dv_vacuum: float = 0.0


# ==========================================================================
# 04. ЧТЕНИЕ JSON И CSV
# ==========================================================================
def load_json(path: Path) -> dict:
    with path.open(encoding='utf-8-sig') as file:
        return json.load(file)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding='utf-8-sig', newline='') as file:
        rows = list(csv.DictReader(file))
    if len(rows) < 2:
        raise ValueError(f'Недостаточно данных в {path.name}')
    return rows


# ==========================================================================
# 05. ПАРАМЕТРЫ ДВИГАТЕЛЬНЫХ ГРУПП
# ==========================================================================
def engine_parameters(inventory: dict) -> dict[str, EngineBank]:
    engines = {}
    for bank in BANKS:
        group = inventory['engine_groups'][bank]
        if not group or any(min(tv, iv, isl) <= 0 for tv, iv, isl in group):
            raise ValueError(f'Некорректные параметры двигателей: {bank}')
        engines[bank] = EngineBank(
            sum(tv / (iv * G0) for tv, iv, isl in group),
            sum(tv for tv, iv, isl in group),
            sum(tv * isl / iv for tv, iv, isl in group),
        )
    return engines


# ==========================================================================
# 06. МОДЕЛЬ АТМОСФЕРНОГО ДАВЛЕНИЯ
# ==========================================================================
def pressure_ratio(height: float, scale: float) -> float:
    return math.exp(-max(height, 0.0) / scale) if height < H_ATM else 0.0


# ==========================================================================
# 07. РАСЧЁТ Δv И БАЛАНСА ТОПЛИВА
# ==========================================================================
def calculate(rows: list[dict[str, str]], engines: dict[str, EngineBank],
              pressure_scale: float) -> tuple[dict[str, Balance], dict[str, Balance], list[float], float, float]:
    """Суммирование Isp*g0*ln(m0/m1) на интервалах расхода топлива.

    При параллельной работе вклад каждой группы пропорционален её расходу.
    Isp зависит от давления; используем среднее на концах малого интервала.
    Скачки массы при отделении не считаются расходом через двигатель.
    """
    if pressure_scale <= 0:
        raise ValueError('Некорректный масштаб давления')
    banks = {bank: Balance() for bank in BANKS}
    phases = {phase: Balance() for phase in PHASE_NAMES}
    cumulative = [0.0]
    integral = 0.0
    service_reserve = 0.0

    # Перебираем соседние точки расчётной траектории.
    for a, b in zip(rows, rows[1:]):
        dt = float(b['time_s']) - float(a['time_s'])
        m0, m1 = float(a['mass_kg']), float(b['mass_kg'])
        fuel = {bank: float(a[f'{bank}_fuel_kg']) - float(b[f'{bank}_fuel_kg'])
                for bank in BANKS}
        if dt < 0 or min(m0, m1) <= 0 or min(fuel.values()) < -1e-5:
            raise ValueError('Некорректная последовательность времени, массы или топлива')
        fuel = {bank: max(0.0, value) for bank, value in fuel.items()}
        consumed = sum(fuel.values())
        cumulative.append(cumulative[-1])

        # При мгновенном отделении топливо сбрасывается, а не сгорает.
        if dt == 0:
            # Повторная метка времени: отделение или переключение двигателя.
            if consumed > m0 - m1 + 0.02:
                raise ValueError('Нарушен баланс при отделении')
            for bank, value in fuel.items():
                banks[bank].discarded += value
            if fuel['service'] > 1e-5:
                # Гипотетический дополнительный запас до отделения капсулы.
                service_reserve += engines['service'].vacuum_isp * G0 * math.log(
                    m0 / (m0 - fuel['service']))
            continue

        # Проверяем непрерывность этапа и баланс массы.
        if a['phase'] != b['phase']:
            raise ValueError('На границе фаз отсутствует повторная метка времени')
        if abs(m0 - m1 - consumed) > 0.02:
            raise ValueError('Нарушен баланс массы при непрерывном движении')
        if consumed < 1e-8:
            continue
        phase = a['phase']
        if phase not in phases:
            raise ValueError(f'Неизвестный активный этап: {phase}')
        # Среднее давление на концах интервала и логарифм отношения масс.
        p = (pressure_ratio(float(a['altitude_m']), pressure_scale) +
             pressure_ratio(float(b['altitude_m']), pressure_scale)) / 2
        log_ratio = math.log(m0 / m1)
        phases[phase].burned += consumed
        # Распределяем тяговую Δv пропорционально расходу каждой группы.
        for bank, value in fuel.items():
            if value <= 0:
                continue
            fraction = value / consumed
            dv = engines[bank].exhaust_velocity(p) * fraction * log_ratio
            dv_vacuum = engines[bank].vacuum_isp * G0 * fraction * log_ratio
            banks[bank].burned += value
            banks[bank].dv += dv
            banks[bank].dv_vacuum += dv_vacuum
            phases[phase].dv += dv
            phases[phase].dv_vacuum += dv_vacuum
            cumulative[-1] += dv
        # Независимая контрольная квадратура по записанной тяге F/m.
        integral += 0.5 * dt * (float(a['thrust_n']) / m0 + float(b['thrust_n']) / m1)

    # Проверяем итоговый баланс топлива каждой группы.
    for bank, balance in banks.items():
        initial = float(rows[0][f'{bank}_fuel_kg'])
        final = float(rows[-1][f'{bank}_fuel_kg'])
        if abs(initial - balance.burned - balance.discarded - final) > 0.02:
            raise ValueError(f'Нарушен итоговый баланс топлива: {bank}')
    return banks, phases, cumulative, integral, service_reserve


# ==========================================================================
# 08. СОЗДАНИЕ И СОХРАНЕНИЕ ГРАФИКОВ
# ==========================================================================
def new_plot(title: str, xlabel: str, ylabel: str) -> tuple[Figure, Axes]:
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(axis='y', alpha=0.25)
    ax.set_axisbelow(True)
    return fig, ax


def save_plot(fig: Figure, ax: Axes, path: Path, note: str) -> None:
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, loc='best', fontsize=9)
    fig.text(0.08, 0.025, note, fontsize=9, va='bottom')
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    fig.savefig(path, dpi=200, facecolor='white')
    plt.close(fig)
    print(f'  {path.name}')


# ==========================================================================
# 09. ИЗМЕНЕНИЕ МОДУЛЯ ИНЕРЦИАЛЬНОЙ СКОРОСТИ
# ==========================================================================
def speed_change(rows: list[dict[str, str]], phase: str) -> float | None:
    """Изменение модуля инерциальной скорости за этап, не тяговая Δv."""
    points = [row for row in rows if row['phase'] == phase]
    if not points:
        return None
    return float(points[-1]['orbital_speed_m_s']) - float(points[0]['orbital_speed_m_s'])


# ==========================================================================
# 10. СОХРАНЕНИЕ ТАБЛИЦ CSV
# ==========================================================================
def write_tables(output: Path, banks: dict[str, Balance], phases: dict[str, Balance],
                 engines: dict[str, EngineBank], rows: list[dict[str, str]]) -> None:
    with (output / 'delta_v_banks.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['bank', 'vacuum_isp_s', 'fuel_at_release_kg', 'burned_kg',
                         'discarded_kg', 'fuel_at_end_kg', 'delta_v_m_s', 'vacuum_delta_v_m_s'])
        for bank in BANKS:
            b = banks[bank]
            writer.writerow([bank, engines[bank].vacuum_isp, rows[0][f'{bank}_fuel_kg'],
                             b.burned, b.discarded, rows[-1][f'{bank}_fuel_kg'], b.dv, b.dv_vacuum])
    with (output / 'delta_v_phases.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['phase', 'burned_kg', 'delta_v_m_s', 'vacuum_delta_v_m_s',
                         'orbital_speed_change_m_s'])
        for phase, b in phases.items():
            writer.writerow([phase, b.burned, b.dv, b.dv_vacuum, speed_change(rows, phase)])


# ==========================================================================
# 11. ПОДГОТОВКА ДАННЫХ И ПОСТРОЕНИЕ ГРАФИКОВ
# ==========================================================================
def make_graphs(results: Path, output: Path) -> None:
    # 11.1. Чтение результатов моделирования и расчёт характеристик.
    rows = read_csv(results / 'full_mission.csv')
    inventory = load_json(results / 'craft_inventory.json')
    config = load_json(results / 'model_parameters.json')
    engines = engine_parameters(inventory)
    banks, phases, cumulative, integral, reserve = calculate(
        rows, engines, float(config['pressure_scale_m']))
    total = sum(b.dv for b in banks.values())
    vacuum = sum(b.dv_vacuum for b in banks.values())
    output.mkdir(parents=True, exist_ok=True)
    write_tables(output, banks, phases, engines, rows)

    # 11.2. Вывод результатов и сохранение JSON.
    print('\nВклад двигательных групп (от освобождения креплений)')
    print(f'{"Группа":<22}{"Isp вак., с":>12}{"Сгорело, кг":>14}{"Сброс, кг":>12}{"Δv, м/с":>12}')
    for bank, name in zip(BANKS, BANK_NAMES):
        b = banks[bank]
        print(f'{name:<22}{engines[bank].vacuum_isp:>12.2f}{b.burned:>14.2f}{b.discarded:>12.2f}{b.dv:>12.2f}')
    print('\nΔv по этапам и изменение модуля инерциальной скорости:')
    for phase, b in phases.items():
        name = PHASE_NAMES[phase].replace('\n', ' ')
        change = speed_change(rows, phase)
        change_text = 'нет этапа' if change is None else f'{change:+.2f} м/с'
        print(f'  {name:<30} Δv {b.dv:9.2f} м/с; Δ|v| {change_text}')
    print(f'\nРеализованная тяговая Δv: {total:.2f} м/с')
    print(f'Вакуумный эквивалент израсходованного топлива: {vacuum:.2f} м/с')
    print(f'Дополнительный вакуумный запас служебного блока перед отделением: {reserve:.2f} м/с')
    print(f'Условный вакуумный бюджет (эквивалент + запас служебного блока): {vacuum + reserve:.2f} м/с')
    print('Это не максимальный запас ракеты: сброшенное ранее топливо центрального блока не включено.')
    print(f'Контроль по интегралу F/m dt: {integral:.2f} м/с')
    print(f'Расхождение способов квадратуры: {abs(total - integral):.2f} м/с')
    print(f'Сгорело топлива: {sum(b.burned for b in banks.values()):.2f} кг')
    print(f'Отделено неизрасходованного топлива: {sum(b.discarded for b in banks.values()):.2f} кг')
    print('KSP: прямых записей расхода и тяги по группам нет; сравнение не выполняется.')
    (output / 'delta_v_summary.json').write_text(json.dumps({
        'propulsive_delta_v_m_s': total,
        'vacuum_equivalent_m_s': vacuum,
        'additional_service_reserve_m_s': reserve,
        'conditional_vacuum_budget_m_s': vacuum + reserve,
        'thrust_integral_m_s': integral,
        'quadrature_difference_m_s': abs(total - integral),
        'burned_kg': sum(b.burned for b in banks.values()),
        'discarded_kg': sum(b.discarded for b in banks.values()),
        'note': 'Бюджет исключает топливо, сброшенное ранее; это не максимум ракеты.',
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    print('\nГрафики:')

    # 11.3. График Δv по группам двигателей.
    fig, ax = new_plot('Характеристическая скорость по двигательным группам', 'Группа двигателей', 'Δv, м/с')
    x = list(range(len(BANKS)))
    ax.bar([i - .18 for i in x], [banks[g].dv for g in BANKS], width=.36,
           color=BLUE, label='С учётом давления в модели')
    ax.bar([i + .18 for i in x], [banks[g].dv_vacuum for g in BANKS], width=.36,
           color='0.55', alpha=.85, label='Вакуумный эквивалент')
    ax.set_xticks(x, BANK_NAMES)
    save_plot(fig, ax, output / '01_delta_v_banks.png',
              'Обе серии расчётные. При совместной работе учтена общая масса ракеты.\n'
              'Вакуумный эквивалент рассчитан для того же расхода топлива и истории массы.')

    # 11.4. График расхода, сброса и остатка топлива.
    fig, ax = new_plot('Баланс топлива по двигательным группам', 'Группа двигателей', 'Масса топлива, кг')
    used = [banks[g].burned for g in BANKS]
    discarded = [banks[g].discarded for g in BANKS]
    final = [float(rows[-1][f'{g}_fuel_kg']) for g in BANKS]
    ax.bar(x, used, color=BLUE, label='Израсходовано двигателями')
    ax.bar(x, discarded, bottom=used, color=ORANGE, label='Отделено без сгорания')
    if any(v > 1e-5 for v in final):
        ax.bar(x, final, bottom=[u + d for u, d in zip(used, discarded)], color='0.6', label='Остаток в конце')
    ax.set_xticks(x, BANK_NAMES)
    save_plot(fig, ax, output / '02_fuel_balance.png',
              'Баланс от освобождения креплений до приземления космонавта.\n'
              'Предстартовый расход и сухая масса отделённых конструкций не включены.')

    # 11.5. График Δv по активным этапам миссии.
    fig, ax = new_plot('Характеристическая скорость по активным этапам', 'Этап миссии', 'Δv, м/с')
    bars = ax.bar(list(PHASE_NAMES.values()), [b.dv for b in phases.values()], color=BLUE, width=.65)
    ax.bar_label(bars, fmt='%.1f', padding=4, fontsize=9)
    ax.margins(y=.16)
    save_plot(fig, ax, output / '03_delta_v_phases.png',
              'Взлёт включает совместную работу боковых и центрального блоков.\n'
              'При торможении Δv положительна как величина импульса, хотя скорость уменьшается.')

    # 11.6. График накопленной тяговой Δv за всю миссию.
    fig, ax = new_plot('Накопленная характеристическая скорость', 'Время от освобождения креплений, ч', 'Суммарная Δv, м/с')
    ax.plot([float(r['time_s']) / 3600 for r in rows], cumulative,
            color=BLUE, linewidth=1.8, label='Математическая модель')
    save_plot(fig, ax, output / '04_delta_v_cumulative.png',
              'Δv накапливается только при работе двигателей; на пассивных участках остаётся постоянной.\n'
              'Гравитация, сопротивление и калиброванный импульс отделения капсулы в сумму не входят.')


# ==========================================================================
# 12. ГЛАВНАЯ ФУНКЦИЯ И ЗАПУСК ПРОГРАММЫ
# ==========================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description='Восток-2 — характеристическая скорость и топливо')
    parser.add_argument('--results', type=Path, default=ROOT / 'simulation_results', help='Результаты simulation.py')
    parser.add_argument('--out', type=Path, default=ROOT / 'Graphs' / 'delta_v', help='Каталог графиков и CSV')
    args = parser.parse_args()
    print('ВОСТОК-2 | ХАРАКТЕРИСТИЧЕСКАЯ СКОРОСТЬ')
    try:
        make_graphs(args.results, args.out)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f'Ошибка: {error}\nПроверь результаты simulation.py.\n')
    print(f'Готово: {args.out.resolve()}')


if __name__ == '__main__':
    main()
