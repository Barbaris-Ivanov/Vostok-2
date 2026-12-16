"""Четыре сопоставимых показателя полёта «Востока-2» и KSP."""

# ==========================================================================
# 01. БИБЛИОТЕКИ
# ==========================================================================
import csv
from math import sqrt
from pathlib import Path

import matplotlib.pyplot as plt


# ==========================================================================
# 02. ИСТОРИЧЕСКИЕ ИСТОЧНИКИ И ИСХОДНЫЕ ДАННЫЕ
# ==========================================================================
REFERENCE = 'https://astronaut.ru/bookcase/books/goldovsky/text/06.htm'
ARCHIVE = 'https://rgantd.ru/arh-docs/cosmos/k-60-letiyu-kosmicheskogo-polyeta-germana-titova/'
PERIOD_MIN = 88.46
FLIGHT_H = 25.3
EJECTION_M = 7000

# ==========================================================================
# 03. МАСШТАБИРОВАНИЕ ВРЕМЕНИ С ЗЕМЛИ НА КЕРБИН
# ==========================================================================
# Характерное гравитационное время: sqrt(R^3 / mu), радиус в км, mu в км^3/с^2.
EARTH_TIME_SCALE_S = sqrt(6371.0084**3 / 398600.436)
KERBIN_TIME_SCALE_S = sqrt(600.0**3 / 3531.6)
# Коэффициент приближённого переноса временных масштабов.
TIME_RATIO = KERBIN_TIME_SCALE_S / EARTH_TIME_SCALE_S

# ==========================================================================
# 04. ЦВЕТА И ПОДПИСИ ГРАФИКОВ
# ==========================================================================
COLORS = ('#00695d', '#c45112')
LABELS = ('«Восток-2», 1961 г.', 'Полёт в KSP')



# ==========================================================================
# 05. ФОРМАТИРОВАНИЕ ЧИСЕЛ
# ==========================================================================
def decimal(value, digits=2):
    return f'{value:.{digits}f}'.replace('.', ',')



# ==========================================================================
# 06. ПОСТРОЕНИЕ И СОХРАНЕНИЕ ГРАФИКОВ
# ==========================================================================
def save_chart(values, unit, title, path, note, digits=2, labels=LABELS):
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    fig.subplots_adjust(left=.18, right=.96, top=.82, bottom=.22)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#d7dfe3', linewidth=.8)
    ax.set_axisbelow(True)
    bars = ax.bar(labels, values, width=.48, color=COLORS)
    ax.bar_label(bars, labels=[decimal(v, digits) for v in values], padding=5, fontsize=11)
    ax.set_ylim(0, max(values) * 1.24)
    ax.set_ylabel(unit)
    ax.set_title(title, fontsize=13)
    fig.text(.5, .04, note, ha='center', fontsize=9, color='#354555')
    fig.savefig(path, dpi=200, facecolor='white')
    plt.close(fig)



# ==========================================================================
# 07. ГРАФИК ВЫСОТЫ КАТАПУЛЬТИРОВАНИЯ (ВСПОМОГАТЕЛЬНАЯ ФУНКЦИЯ)
# ==========================================================================
def show_ejection_height(heights, path):
    save_chart(heights, 'Высота над поверхностью, м',
               'Высота катапультирования / выхода из капсулы', path,
               'Историческое значение приблизительно; KSP измеряет высоту над рельефом.', 0)



# ==========================================================================
# 08. ИСТОРИЧЕСКОЕ СРАВНЕНИЕ: ПОДГОТОВКА ЧЕТЫРЁХ ПОКАЗАТЕЛЕЙ
# ==========================================================================
def export_history(metrics, output: Path):
    # Словарь: название показателя -> объект Metric из comparison.py.
    data = {m.name: m for m in metrics}
    # Исходные исторические значения, значения KSP и указание источника.
    # Число витков оценивается по отношению полной длительности к периоду, а не подсчитывается.
    history = [
        ('Период орбиты', 'мин', PERIOD_MIN, data['Период орбиты'].ksp, REFERENCE),
        ('Длительность миссии', 'ч', FLIGHT_H, data['Длительность миссии'].ksp, ARCHIVE),
        ('Число витков (расчётное)', 'витков', FLIGHT_H * 60 / PERIOD_MIN,
         data['Длительность миссии'].ksp * 60 / data['Период орбиты'].ksp,
         'Рассчитано как длительность миссии / период витка'),
        ('Высота катапультирования', 'м', EJECTION_M, data['Высота EVA'].ksp, ARCHIVE),
    ]

    # ==========================================================================
    # 09. СОХРАНЕНИЕ ИСХОДНЫХ ПОКАЗАТЕЛЕЙ
    # ==========================================================================
    with (output / 'historical_comparison.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['parameter', 'unit', 'vostok_1961', 'ksp', 'source_1961'])
        writer.writerows(history)

    # ==========================================================================
    # 10. ПЕРЕСЧЁТ ВРЕМЕНИ И СОХРАНЕНИЕ РАСХОЖДЕНИЙ
    # ==========================================================================
    # Период и длительность масштабируем; число витков и абсолютную высоту — нет.
    scaled_period = PERIOD_MIN * TIME_RATIO
    scaled_duration = FLIGHT_H * TIME_RATIO
    with (output / 'selected_comparison.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['parameter', 'unit', 'historical_input', 'historical_on_kerbin',
                         'ksp', 'difference_percent', 'method'])
        # Знаковое расхождение в процентах: 100 * (KSP / опорное значение - 1).
        writer.writerow(['Период витка', 'мин', PERIOD_MIN, scaled_period,
                         history[0][3], 100 * (history[0][3] / scaled_period - 1),
                         'Гравитационный масштаб времени'])
        writer.writerow(['Длительность миссии', 'ч', FLIGHT_H, scaled_duration,
                         history[1][3], 100 * (history[1][3] / scaled_duration - 1),
                         'Гравитационный масштаб времени'])
        writer.writerow(['Расчётное число витков', 'витков', history[2][2], history[2][2],
                         history[2][3], 100 * (history[2][3] / history[2][2] - 1),
                         'Длительность / период'])
        writer.writerow(['Высота катапультирования', 'м', EJECTION_M, EJECTION_M,
                         history[3][3], 100 * (history[3][3] / EJECTION_M - 1),
                         'Абсолютная высота; историческое значение приблизительно'])

    # ==========================================================================
    # 11. ПОСТРОЕНИЕ ЧЕТЫРЁХ СРАВНИТЕЛЬНЫХ ГРАФИКОВ
    # ==========================================================================
    for row, name, title, note, digits in [
        ((history[0][0], 'мин', scaled_period, history[0][3]), '01_period.png',
         'Период витка', f'История: {decimal(PERIOD_MIN)} мин; пересчёт: {decimal(scaled_period)} мин. '
         f'Разность {100 * (history[0][3] / scaled_period - 1):+.2f} %.', 2),
        ((history[1][0], 'ч', scaled_duration, history[1][3]), '02_duration.png',
         'Длительность миссии', f'История: {decimal(FLIGHT_H, 1)} ч; пересчёт: {decimal(scaled_duration)} ч. '
         f'Разность {100 * (history[1][3] / scaled_duration - 1):+.2f} %.', 3),
        (history[2], '03_orbit_count.png', 'Расчётное число витков', 'Длительность миссии / период; включает время выведения и спуска.', 2),
        (history[3], '04_ejection_height.png', 'Высота катапультирования',
         'Историческое значение приблизительно; KSP измеряет высоту над рельефом.', 0),
    ]:
        # Для пересчитанных величин явно указываем, что история приведена к Кербину.
        if name in ('01_period.png', '02_duration.png'):
            comparison_labels = ('История → Кербин', 'Полёт в KSP')
        else:
            comparison_labels = LABELS
        save_chart(row[2:4], row[1], title, output / name, note, digits,
                   labels=comparison_labels)
