"""анализ расхождений и сходимости RK45.

Запуск: python errors.py
Вход: CSV из simulation_results/ (сначала запустить simulation.py с logs.txt).
Выход: Graphs/errors/ (графики, таблицы и текстовый отчёт).
"""

# ==========================================================================
# 01. БИБЛИОТЕКИ И ТИПЫ
# ==========================================================================
import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

# ==========================================================================
# 02. ПУТИ К ФАЙЛАМ И ЦВЕТА ГРАФИКОВ
# ==========================================================================
ROOT = Path(__file__).resolve().parent
BLUE = 'tab:blue'
ORANGE = 'tab:orange'


# ==========================================================================
# 03. СТРУКТУРЫ ДАННЫХ: ТОЧКИ, СТАТИСТИКА, СХОДИМОСТЬ
# ==========================================================================
@dataclass(frozen=True)
class Sample:
    x: float
    model: float
    ksp: float
    subset: str = ''

    @property
    def error(self) -> float:
        return self.model - self.ksp


@dataclass(frozen=True)
class Statistics:
    name: str
    unit: str
    count: int
    mae: float
    rmse: float
    max_abs: float
    bias: float


@dataclass(frozen=True)
class Convergence:
    rtol: float
    atol: float
    steps: int
    closure: float
    energy: float
    momentum: float


# ==========================================================================
# 04. ЧТЕНИЕ CSV И ПРОВЕРКА ЧИСЕЛ
# ==========================================================================
def read_rows(path: Path, required: set[str]) -> list[dict[str, str]]:
    """Читает CSV с проверкой заголовков и длины строк."""
    rows: list[dict[str, str]] = []
    with path.open(encoding='utf-8-sig', newline='') as file:
        reader = csv.reader(file)
        header = next(reader, [])
        if not required.issubset(header) or len(set(header)) != len(header):
            raise ValueError(f'Некорректный заголовок {path.name}')
        for values in reader:
            if not values:
                continue
            if len(values) != len(header):
                raise ValueError(f'{path.name}: некорректная строка {reader.line_num}')
            row: dict[str, str] = dict(zip(header, values))
            rows.append(row)
    if not rows:
        raise ValueError(f'Нет данных: {path.name}')
    return rows


def number(row: dict[str, str], key: str) -> float:
    value = float(row[key])
    if not math.isfinite(value):
        raise ValueError(f'Некорректное число в столбце {key}')
    return value


# ==========================================================================
# 05. ЗАГРУЗКА ТОЧЕК И ПРОВЕРКА НЕВЯЗОК
# ==========================================================================
def load_samples(path: Path, x_key: str, model_key: str, ksp_key: str,
                 error_key: str, subset_key: str = '') -> list[Sample]:
    """Пересчитывает разность исходных величин и проверяет столбец невязки."""
    required = {x_key, model_key, ksp_key, error_key}
    if subset_key:
        required.add(subset_key)
    samples: list[Sample] = []
    for row in read_rows(path, required):
        sample = Sample(number(row, x_key), number(row, model_key),
                        number(row, ksp_key), row[subset_key] if subset_key else '')
        if not math.isclose(sample.error, number(row, error_key),
                            rel_tol=1e-8, abs_tol=1e-7):
            raise ValueError(f'{path.name}: исходные значения и невязка не согласуются')
        samples.append(sample)
    return samples


# ==========================================================================
# 06. РАСЧЁТ MAE, RMSE, MAX И BIAS
# ==========================================================================
def statistics(name: str, unit: str, samples: list[Sample]) -> Statistics:
    """MAE, RMSE, максимальное абсолютное и среднее знаковое отклонения."""
    if not samples:
        raise ValueError(f'Нет контрольных точек: {name}')
    errors = [sample.error for sample in samples]
    return Statistics(name, unit, len(errors), fmean(abs(e) for e in errors),
                      math.sqrt(fmean(e * e for e in errors)),
                      max(abs(e) for e in errors), fmean(errors))


# ==========================================================================
# 07. ЗАГРУЗКА РЕЗУЛЬТАТОВ СХОДИМОСТИ RK45
# ==========================================================================
def load_convergence(path: Path) -> list[Convergence]:
    """Читает результаты трёх контрольных интегрирований одной орбиты."""
    required = {'rtol', 'atol', 'steps', 'closure_m', 'relative_energy_drift',
                'relative_angular_momentum_drift'}
    data: list[Convergence] = []
    for row in read_rows(path, required):
        item = Convergence(number(row, 'rtol'), number(row, 'atol'), int(row['steps']),
                           number(row, 'closure_m'), number(row, 'relative_energy_drift'),
                           number(row, 'relative_angular_momentum_drift'))
        if min(item.rtol, item.atol, item.steps) <= 0 or min(item.closure, item.energy, item.momentum) < 0:
            raise ValueError('Некорректные данные исследования сходимости')
        data.append(item)
    if len(data) < 2 or len({p.rtol for p in data}) != len(data):
        raise ValueError('Для исследования сходимости нужны разные допуски')
    return sorted(data, key=lambda p: p.rtol, reverse=True)


# ==========================================================================
# 08. СОХРАНЕНИЕ И ОФОРМЛЕНИЕ ГРАФИКОВ
# ==========================================================================
def save_plot(fig: Figure, path: Path, note: str) -> None:
    fig.text(0.06, 0.025, note, fontsize=8.5, color='dimgray', va='bottom')
    fig.tight_layout(rect=(0.03, 0.105, 0.99, 0.99))
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ==========================================================================
# 09. ГРАФИКИ ПОГРЕШНОСТЕЙ ВЗЛЁТА И СПУСКА
# ==========================================================================
def plot_residual(samples: list[Sample], summary: Statistics, title: str,
                  xlabel: str, path: Path, note: str) -> None:
    fig = plt.figure(figsize=(10, 5.2))
    ax: Axes = fig.add_subplot(1, 1, 1)
    points = sorted(samples, key=lambda p: p.x)
    ax.plot([p.x for p in points], [p.error for p in points], color=BLUE,
            linewidth=1.6, label='Модель − KSP')
    ax.axhline(0, color='gray', linewidth=0.9)
    ax.axhline(summary.bias, color=ORANGE, linestyle='--', linewidth=1.3,
                label=f'<e> = {summary.bias:.2f} {summary.unit}')
    ax.set(title=title, xlabel=xlabel, ylabel=f'Отклонение, {summary.unit}')
    ax.grid(alpha=0.25)
    ax.legend(loc='best', fontsize=9)
    save_plot(fig, path, note)


# ==========================================================================
# 10. ГРАФИК ПОГРЕШНОСТЕЙ СПУСКА КОСМОНАВТА
# ==========================================================================
def plot_eva(calibration: list[Sample], control: list[Sample], path: Path) -> None:
    fig = plt.figure(figsize=(10, 5.2))
    ax: Axes = fig.add_subplot(1, 1, 1)
    for samples, color, label in ((calibration, ORANGE, 'Калибровочные точки'),
                                  (control, BLUE, 'Контрольные точки')):
        points = sorted(samples, key=lambda p: p.x, reverse=True)
        ax.plot([p.x for p in points], [p.error for p in points], color=color,
                linewidth=1.6, label=label)
    ax.axhline(0, color='gray', linewidth=0.9)
    ax.invert_xaxis()
    ax.set(title='Отклонение вертикальной скорости космонавта',
           xlabel='Высота над поверхностью, м', ylabel='Модель − KSP, м/с')
    ax.grid(alpha=0.25)
    ax.legend(loc='best', fontsize=9)
    save_plot(fig, path, 'Локальная модель установившегося снижения; не вся динамика раскрытия парашюта.\n'
              'Калибровка: 750–950 м; контроль: ниже 750 м. Обе выборки из одного полёта.')


# ==========================================================================
# 11. ГРАФИКИ СХОДИМОСТИ RK45
# ==========================================================================
def plot_convergence(data: list[Convergence], out: Path) -> None:
    # По оси X показан фактический относительный допуск.
    x = [p.rtol for p in data]
    fig = plt.figure(figsize=(10, 5.2))
    ax: Axes = fig.add_subplot(1, 1, 1)
    ax.plot(x, [p.closure for p in data], 'o-', color=BLUE, linewidth=1.6)
    ax.set_xscale('log')
    if all(p.closure > 0 for p in data):
        ax.set_yscale('log')
    ax.invert_xaxis()
    ax.margins(x=0.12, y=0.15)
    for i, point in enumerate(data):
        last = i == len(data) - 1
        ax.annotate(f'{point.closure:.3g} м; {point.steps} шагов',
                    xy=(point.rtol, point.closure), xytext=(-5 if last else 5, 9),
                    ha='right' if last else 'left', textcoords='offset points', fontsize=9)
    ax.set(title='Сходимость RK45: невязка замыкания орбиты',
           xlabel='Относительный допуск rtol (уменьшается вправо)',
           ylabel='Расстояние между началом и концом витка, м')
    ax.grid(alpha=0.25, which='both')
    save_plot(fig, out / '04_convergence_closure.png',
              'Контрольная задача: один виток в центральном поле, начальное состояние из KSP.\n'
              'Это численная невязка, не расхождение полной модели с KSP.')

    fig = plt.figure(figsize=(10, 5.2))
    ax = fig.add_subplot(1, 1, 1)
    ax.plot(x, [p.energy for p in data], 'o-', color=BLUE, label='Энергия')
    ax.plot(x, [p.momentum for p in data], 'o-', color=ORANGE, label='Момент импульса')
    ax.set_xscale('log')
    if all(min(p.energy, p.momentum) > 0 for p in data):
        ax.set_yscale('log')
    ax.invert_xaxis()
    ax.set(title='Сходимость RK45: сохранение орбитальных инвариантов',
           xlabel='Относительный допуск rtol (уменьшается вправо)',
           ylabel='Максимальное относительное отклонение (доля)')
    ax.grid(alpha=0.25, which='both')
    ax.legend(loc='best', fontsize=9)
    save_plot(fig, out / '05_convergence_invariants.png',
              'Относительное отклонение от начального значения на узлах интегрирования.\n'
              'Проверка численного метода только для идеальной орбитальной задачи.')


# ==========================================================================
# 12. ФОРМИРОВАНИЕ ТАБЛИЦ И ТЕКСТОВОГО ОТЧЁТА
# ==========================================================================
def save_report(stats: list[Statistics], convergence: list[Convergence], out: Path) -> None:
    # Сохранение статистики погрешностей в CSV.
    with (out / 'error_statistics.csv').open('w', encoding='utf-8', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['stage', 'unit', 'count', 'mae', 'rmse', 'max_abs', 'mean_signed'])
        for s in stats:
            writer.writerow([s.name, s.unit, s.count, s.mae, s.rmse, s.max_abs, s.bias])
    # Сохранение результатов исследования сходимости в CSV.
    with (out / 'rk45_convergence.csv').open('w', encoding='utf-8', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['rtol', 'atol', 'steps', 'closure_m', 'relative_energy_drift',
                         'relative_angular_momentum_drift'])
        for p in convergence:
            writer.writerow([p.rtol, p.atol, p.steps, p.closure, p.energy, p.momentum])

    # Формирование текстового отчёта со статистикой.
    lines = ['ВОСТОК-2 | АНАЛИЗ ПОГРЕШНОСТЕЙ', '=' * 70,
              'Невязка e = модель − KSP. MAE = <|e|>, RMSE = sqrt(<e²>).',
              'MAX = max(|e|), BIAS = <e>. Все точки имеют одинаковый вес.',
             '', f'{"Участок":<28} {"N":>4} {"MAE":>9} {"RMSE":>9} {"MAX":>9} {"BIAS":>9}  Ед.']
    for s in stats:
        lines.append(f'{s.name:<28} {s.count:>4} {s.mae:>9.3f} {s.rmse:>9.3f} '
                     f'{s.max_abs:>9.3f} {s.bias:>9.3f}  {s.unit}')
    # Добавление таблицы сходимости.
    lines.extend(['', 'Сходимость RK45 (один виток)',
                  f'{"rtol":>10} {"atol":>10} {"Шаги":>7} {"Замыкание, м":>15} {"dE/E":>12} {"dL/L":>12}'])
    for p in convergence:
        lines.append(f'{p.rtol:>10.1e} {p.atol:>10.1e} {p.steps:>7} {p.closure:>15.6g} '
                     f'{p.energy:>12.3e} {p.momentum:>12.3e}')
    # Проверка последовательного уменьшения всех трёх невязок.
    decreased = all(b.closure < a.closure and b.energy < a.energy and b.momentum < a.momentum
                    for a, b in zip(convergence, convergence[1:]))
    # Добавление вывода о сходимости и ограничений модели.
    lines.extend(['', 'При уменьшении допуска все три невязки последовательно уменьшаются.' if decreased
                  else 'Не все невязки последовательно уменьшаются: требуется дополнительный анализ.',
                  '', 'Ограничения:',
                  '1. Взлёт: интерполяция полной модели в моменты записей KSP с поправкой времени старта.',
                  '2. Вакуумный спуск: отдельная задача с начальными условиями KSP; начальная точка исключена.',
                  '3. EVA: локальная модель установившегося снижения; контрольная выборка из того же полёта.',
                  '4. RK45: тест замыкания и инвариантов одной идеальной орбиты, не всей миссии.',
                  '5. MAE и RMSE рассчитаны по записям, а не с весами по времени.',
                  '6. Калибровочный полёт не является независимой валидацией модели.'])
    # Объединение строк и сохранение отчёта.
    report = '\n'.join(lines) + '\n'
    (out / 'errors.txt').write_text(report, encoding='utf-8')
    print(report)


# ==========================================================================
# 13. ГЛАВНАЯ ФУНКЦИЯ И ЗАПУСК ПРОГРАММЫ
# ==========================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description='Восток-2 — анализ погрешностей')
    parser.add_argument('--results', type=Path, default=ROOT / 'simulation_results',
                        help='Каталог результатов simulation.py')
    parser.add_argument('--out', type=Path, default=ROOT / 'Graphs' / 'errors',
                        help='Каталог отчёта и графиков')
    args = parser.parse_args()
    try:
        # Загрузка экспериментальных и расчётных данных.
        ascent = load_samples(args.results / 'ascent_comparison.csv', 'time_from_release_s',
                              'model_altitude_m', 'ksp_altitude_m', 'model_minus_ksp_m')
        descent_all = load_samples(args.results / 'descent_comparison.csv', 'relative_time_s',
                                   'model_altitude_m', 'ksp_altitude_m', 'model_minus_ksp_m', 'initial_point')
        if any(p.subset not in ('0', '1') for p in descent_all) or sum(p.subset == '1' for p in descent_all) != 1:
            raise ValueError('Некорректная маркировка начальной точки спуска')
        # Исключение начальной точки вакуумного спуска.
        descent = [p for p in descent_all if p.subset == '0']
        eva = load_samples(args.results / 'eva_comparison.csv', 'surface_altitude_m',
                           'model_vertical_speed_m_s', 'ksp_vertical_speed_m_s', 'model_minus_ksp_m_s', 'subset')
        if any(p.subset not in ('calibration', 'validation') for p in eva):
            raise ValueError('Неизвестная группа данных EVA')
        # Разделение EVA на калибровочные и контрольные точки.
        calibration = [p for p in eva if p.subset == 'calibration']
        control = [p for p in eva if p.subset == 'validation']
        # Расчёт статистики для четырёх наборов данных.
        stats = [statistics('Взлёт и выведение', 'м', ascent),
                 statistics('Вакуумный спуск', 'м', descent),
                 statistics('EVA: калибровка', 'м/с', calibration),
                 statistics('EVA: контроль', 'м/с', control)]
        # Загрузка результатов теста RK45 и создание папки.
        convergence = load_convergence(args.results / 'convergence.csv')
        args.out.mkdir(parents=True, exist_ok=True)
        # Построение пяти графиков и сохранение отчёта.
        plot_residual(ascent, stats[0], 'Расхождение высоты при взлёте и выведении',
                      'Время от освобождения креплений, с', args.out / '01_ascent_errors.png',
                      'Сравнение с калибровочным полётом KSP; время приведено к моменту старта.')
        plot_residual(descent, stats[1], 'Расхождение высоты при вакуумном спуске',
                      'Время от контрольной начальной точки, с', args.out / '02_descent_errors.png',
                      'Локальная модель спуска с начальными условиями KSP. Начальная точка исключена.')
        plot_eva(calibration, control, args.out / '03_eva_errors.png')
        plot_convergence(convergence, args.out)
        save_report(stats, convergence, args.out)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f'Ошибка: {error}\nСначала запусти simulation.py с logs.txt.\n')
    print(f'Готово: {args.out.resolve()}')


if __name__ == '__main__':
    main()
