"""сравнение математической модели, KSP и полёта 1961 года.

Запуск: python comparison.py
Вход: simulation_results/full_comparison.csv (результат simulation.py).
Выход: Graphs/comparison/ (HTML, PNG, CSV, TXT).

Погрешности рассчитываются только относительно калибровочного полёта KSP.
Источники и алгоритм реконструкции находятся в vostok_history.py.
"""

# ==========================================================================
# 01. БИБЛИОТЕКИ И ТИПЫ
# ==========================================================================

import argparse
import csv
import math
import webbrowser
from base64 import b64encode
from dataclasses import dataclass
from html import escape
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from vostok_history import export_history

# ==========================================================================
# 02. ПУТИ, ЦВЕТА И НАБОР СРАВНИВАЕМЫХ ПАРАМЕТРОВ
# ==========================================================================

ROOT = Path(__file__).resolve().parent
BLUE = 'tab:blue'
ORANGE = 'tab:orange'
NOTE = 'Сравнение с калибровочным полётом KSP; не независимая валидация.'

METRICS = {
    'Апоцентр сформированной орбиты': ('Апоцентр', 'м', 'км', 1000.0),
    'Перицентр сформированной орбиты': ('Перицентр', 'м', 'км', 1000.0),
    'Период': ('Период орбиты', 'мин', 'мин', 1.0),
    'Высота EVA (сфера / рельеф)': ('Высота EVA', 'м', 'м', 1.0),
    'Скорость относительно поверхности при EVA': ('Скорость EVA', 'м/с', 'м/с', 1.0),
    'Модуль вертикальной скорости перед касанием (KSP: последняя запись)': (
        'Скорость снижения', 'м/с', 'м/с', 1.0),
    'Длительность от начала программы (модель: оценка смещения времени)': (
        'Длительность миссии', 'ч', 'ч', 1.0),
}


# ==========================================================================
# 03. СТРУКТУРА ДАННЫХ И ФОРМУЛЫ РАСХОЖДЕНИЙ
# ==========================================================================

@dataclass(frozen=True)
class Metric:
    source: str
    name: str
    unit: str
    model: float
    ksp: float

    @property
    def signed_difference(self) -> float:
        # Знаковая разность: показывает, выше или ниже расчёт относительно KSP.
        return self.model - self.ksp

    @property
    def absolute_difference(self) -> float:
        # Абсолютное расхождение не зависит от знака разности.
        return abs(self.signed_difference)

    @property
    def relative_difference(self) -> float | None:
        # При нулевом значении KSP относительное расхождение не определено.
        if self.ksp == 0:
            return None
        # Относительное расхождение в процентах от модуля значения KSP.
        return self.absolute_difference / abs(self.ksp) * 100.0


# ==========================================================================
# 04. ЧТЕНИЕ CSV И ПРОВЕРКА ИСХОДНЫХ ДАННЫХ
# ==========================================================================

def load_metrics(path: Path) -> list[Metric]:
    """Читает исходные значения без округления и проверяет набор параметров."""
    found: dict[str, Metric] = {}
    with path.open(encoding='utf-8-sig', newline='') as file:
        reader = csv.reader(file)
        header = next(reader, [])
        required = {'parameter', 'unit', 'model', 'ksp'}
        if not required.issubset(header) or len(set(header)) != len(header):
            raise ValueError(f'Некорректный заголовок {path.name}')
        for values in reader:
            if not values:
                continue
            if len(values) != len(header):
                raise ValueError(f'Некорректная строка CSV: {reader.line_num}')
            # Явно создаём словарь, чтобы анализатор типов видел строковые ключи.
            row: dict[str, str] = dict(zip(header, values))
            source = row['parameter']
            if source not in METRICS:
                raise ValueError(f'Неизвестный параметр: {source}')
            if source in found:
                raise ValueError(f'Повтор параметра: {source}')
            name, source_unit, unit, scale = METRICS[source]
            if row['unit'] != source_unit:
                raise ValueError(f'Неожиданная единица измерения: {source}')
            # Переводим обе величины в одинаковые единицы без округления.
            model = float(row['model']) / scale
            ksp = float(row['ksp']) / scale
            if not (math.isfinite(model) and math.isfinite(ksp)):
                raise ValueError(f'Некорректное число: {source}')
            found[source] = Metric(source, name, unit, model, ksp)
    # Проверяем, что присутствуют все семь ожидаемых параметров.
    missing = set(METRICS) - set(found)
    if missing:
        raise ValueError('Отсутствуют параметры: ' + ', '.join(sorted(missing)))
    return [found[source] for source in METRICS]


# ==========================================================================
# 05. ФОРМАТИРОВАНИЕ И СОХРАНЕНИЕ ТАБЛИЦ И ОТЧЁТА
# ==========================================================================

def format_percent(value: float | None) -> str:
    return 'н/д' if value is None else f'{value:.3f}%'


def save_table(metrics: list[Metric], output: Path) -> None:
    # UTF-8 BOM облегчает открытие русских заголовков в Excel.
    with (output / 'comparison.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['parameter', 'source_parameter', 'unit', 'model', 'ksp',
                         'model_minus_ksp', 'absolute_difference', 'relative_difference_pct'])
        for metric in metrics:
            writer.writerow([metric.name, metric.source, metric.unit, metric.model, metric.ksp,
                             metric.signed_difference, metric.absolute_difference,
                             metric.relative_difference if metric.relative_difference is not None else ''])

    lines = [NOTE, '',
             f"{'Параметр':<30} {'Модель':>12} {'KSP':>12} {'Абс. разн.':>13} {'Отн. разн.':>12}",
             '-' * 84]
    for metric in metrics:
        label = f'{metric.name}, {metric.unit}'
        lines.append(f'{label:<30} {metric.model:>12.3f} {metric.ksp:>12.3f} '
                     f'{metric.absolute_difference:>13.6f} {format_percent(metric.relative_difference):>12}')
    lines.extend(['-' * 84,
                  'EVA: высота модели над сферой, KSP — над рельефом.',
                  'Скорость снижения: последняя запись KSP перед касанием.',
                  'Длительность: в модели учтена оценка смещения момента старта.',
                  'Расхождения рассчитаны до округления значений.'])
    # Ищем максимальное относительное расхождение только среди определённых значений.
    valid = [m for m in metrics if m.relative_difference is not None]
    if valid:
        largest = max(valid, key=lambda m: m.relative_difference or 0.0)
        lines.append(f'Наибольшее относительное расхождение: {largest.name} — '
                     f'{format_percent(largest.relative_difference)}.')
    report = '\n'.join(lines) + '\n'
    (output / 'comparison.txt').write_text(report, encoding='utf-8')
    print(report)


# ==========================================================================
# 06. ОФОРМЛЕНИЕ И СОХРАНЕНИЕ ГРАФИКОВ
# ==========================================================================

def save_plot(fig: Figure, path: Path, note: str = NOTE) -> None:
    fig.text(0.06, 0.025, note, fontsize=8.5, ha='left', va='bottom')
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    fig.savefig(path, dpi=200, facecolor='white')
    plt.close(fig)
    print(f'  {path.name}')


# ==========================================================================
# 07. СТОЛБЧАТЫЕ ГРАФИКИ МОДЕЛИ И KSP
# ==========================================================================

def plot_values(metrics: list[Metric], title: str, path: Path, note: str = NOTE) -> None:
    """Парные столбцы только для величин с одинаковой единицей измерения."""
    if len({m.unit for m in metrics}) != 1:
        raise ValueError('Нельзя сравнивать разные единицы на общей шкале')
    fig = plt.figure(figsize=(10, 5.2))
    ax: Axes = fig.add_subplot(1, 1, 1)
    x = list(range(len(metrics)))
    width = 0.32
    # Столбцы модели и KSP располагаются рядом, со смещением от центра.
    model = ax.bar([i - width / 2 for i in x], [m.model for m in metrics],
                   width, color=BLUE, label='Математическая модель')
    ksp = ax.bar([i + width / 2 for i in x], [m.ksp for m in metrics],
                 width, color=ORANGE, label='KSP')
    ax.bar_label(model, fmt='%.3f', padding=3, fontsize=9)
    ax.bar_label(ksp, fmt='%.3f', padding=3, fontsize=9)
    ax.set_xticks(x, [m.name for m in metrics])
    ax.set_ylabel(metrics[0].unit)
    ax.set_title(title, fontsize=14, pad=12)
    ax.margins(y=0.22)
    ax.grid(axis='y', alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(loc='upper right', fontsize=9)
    save_plot(fig, path, note)


# ==========================================================================
# 08. ГРАФИК ОТНОСИТЕЛЬНЫХ РАСХОЖДЕНИЙ
# ==========================================================================

def plot_differences(metrics: list[Metric], path: Path) -> None:
    # Исключаем параметры, для которых процентное расхождение не определено.
    valid = [(m, m.relative_difference) for m in metrics]
    valid = [(m, p) for m, p in valid if p is not None]
    if not valid:
        print('  Относительные расхождения не определены.')
        return
    names = [m.name for m, _ in valid]
    values = [float(p) for _, p in valid if p is not None]
    fig = plt.figure(figsize=(10, 5.2))
    ax: Axes = fig.add_subplot(1, 1, 1)
    bars = ax.barh(names, values, color=BLUE)
    ax.bar_label(bars, labels=[f'{p:.3f}%' for p in values], padding=5, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, max(max(values) * 1.22, 0.01))
    ax.set_xlabel('Абсолютное относительное расхождение, %')
    ax.set_title('Расхождения итоговых параметров миссии', fontsize=14, pad=12)
    ax.grid(axis='x', alpha=0.25)
    ax.set_axisbelow(True)
    save_plot(fig, path)


# ==========================================================================
# 09. ФОРМИРОВАНИЕ HTML-ОТЧЁТА
# ==========================================================================

def save_html(output: Path, include_differences: bool) -> Path:
    charts = [
        ('01_period.png', 'Период витка'),
        ('02_duration.png', 'Длительность миссии'),
        ('03_orbit_count.png', 'Число витков по отношению длительности к периоду'),
        ('04_ejection_height.png', 'Высота катапультирования'),
        ('01_orbit_comparison.png', 'Высоты апоцентра и перицентра: модель и KSP'),
        ('02_eva_speed_comparison.png', 'Скорость при выходе и перед приземлением'),
    ]
    if include_differences:
        charts.append(('03_relative_differences.png', 'Расхождения модели и KSP'))

    sections = []
    for number, (filename, title) in enumerate(charts, start=1):
        # Кодируем PNG в Base64, чтобы встроить изображение прямо в HTML.
        image_data = b64encode((output / filename).read_bytes()).decode('ascii')
        # Экранируем специальные символы HTML в заголовке.
        heading = escape(title)
        sections.append(
            f'<section><h2>{number:02d}. {heading}</h2>'
            f'<img src="data:image/png;base64,{image_data}" alt="{heading}" loading="lazy">'
            '</section>'
        )

    path = output / 'charts.html'
    path.write_text(
        """<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Восток-2 · Сравнение полётов</title>
<style>
body { font: 16px/1.5 system-ui, sans-serif; color: #18354a; background: #eef4f7;
       margin: 0 auto; max-width: 1040px; padding: 16px; }
h1 { line-height: 1.15; }
h2 { color: #176865; font-size: 1rem; margin: 0 0 8px; }
p { max-width: 75ch; }
section { background: white; margin: 16px 0; padding: 16px;
          border-radius: 14px; break-inside: avoid; }
img { display: block; width: 100%; height: auto; }
@media print { body { background: white; } section { margin: 0; } }
</style>
</head>
<body>
<main>
<h1>Восток-2 · Сравнение полётов</h1>
<p>С историческим полётом сопоставлены четыре показателя: период витка,
длительность миссии, расчётное число витков и высота катапультирования.
Период и длительность исторического полёта пересчитаны на гравитационный
масштаб времени Кербина √(R³/μ). Исходные исторические значения указаны
на графиках. Число витков вычислено как отношение длительности к периоду.
Историческая высота катапультирования опубликована приблизительно.</p>
"""
        + '\n'.join(sections)
        + '\n</main>\n</body>\n</html>\n',
        encoding='utf-8',
    )
    return path


# ==========================================================================
# 10. ГЛАВНАЯ ФУНКЦИЯ И ИСТОРИЧЕСКОЕ СРАВНЕНИЕ
# ==========================================================================

def main() -> None:
    global html_path
    parser = argparse.ArgumentParser(description='Восток-2 — модель, KSP и исторический полёт')
    parser.add_argument('--results', type=Path, default=ROOT / 'simulation_results',
                        help='Каталог результатов simulation.py')
    parser.add_argument('--out', type=Path, default=ROOT / 'Graphs' / 'comparison',
                        help='Каталог таблиц и графиков')
    parser.add_argument('--no-browser', action='store_true',
                        help='Сохранить HTML без открытия браузера')
    args = parser.parse_args()
    print('ВОСТОК-2 | МОДЕЛЬ, KSP И ПОЛЁТ 1961 ГОДА')
    try:
        metrics = load_metrics(args.results / 'full_comparison.csv')
        args.out.mkdir(parents=True, exist_ok=True)
        save_table(metrics, args.out)
        # Историческое сравнение выполняется отдельным модулем vostok_history.py.
        export_history(metrics, args.out)
        plot_values(metrics[:2], 'Высоты апоцентра и перицентра', args.out / '01_orbit_comparison.png')
        plot_values(metrics[4:6], 'Скорость при выходе и перед приземлением',
                    args.out / '02_eva_speed_comparison.png',
                    NOTE + '\nПеред касанием: модуль вертикальной скорости, последняя запись KSP.')
        plot_differences(metrics, args.out / '03_relative_differences.png')
        # Собираем исторические и расчётные графики в одну HTML-страницу.
        html_path = save_html(args.out, any(m.relative_difference is not None for m in metrics))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f'Ошибка: {error}\nСначала запусти simulation.py с logs.txt.\n')
    print(f'Готово: {args.out.resolve()}')
    print(f'HTML: {html_path.resolve()}')
    # Открываем отчёт в браузере, если это не запрещено параметром запуска.
    if not args.no_browser and not webbrowser.open(html_path.resolve().as_uri()):
        print('Автоматическое открытие браузера недоступно. Открой charts.html из папки результатов.')


if __name__ == '__main__':
    main()
