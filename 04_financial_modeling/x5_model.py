"""Учебная модель X5. Те же формулы разобраны по шагам в 04.1 и 04.2.

Денежные величины — млн руб., ставки — доли единицы, акции — штуки.
Модуль не открывает файлы при импорте и не перезаписывает Excel.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from openpyxl import load_workbook

PERIODS = ['2П26', '2027', '2028', '2029', '2030', '2031']
CASES = ['Базовый', 'Оптимистичный', 'Стрессовый']
MODES = ['Простая', 'Драйверы']
ROWS = {
    'growth': 10, 'margin': 16, 'inflation': 22, 'ticket_gap': 28,
    'demand': 34, 'traffic_gap': 40, 'area': 46, 'productivity': 52,
    'pre_staff': 58, 'staff': 64, 'da': 70, 'capex': 76,
    'inventory': 82, 'receivables': 88, 'payables': 94,
}


def open_model(path='04_X5_model.xlsx'):
    """Читаем сохранённые значения. Формулы Excel в Python не пересчитываются."""
    if not Path(path).is_file():
        raise FileNotFoundError('Откройте блокнот рядом с исходной книгой 04_X5_model.xlsx')
    return load_workbook(path, data_only=True)


def read_base(book):
    """Фиксируем отчётную дату и данные об акциях. Результаты DCF не читаем."""
    h, a, s = book['Historical'], book['Assumptions'], book['Sensitivity']
    if pd.Timestamp(h['H44'].value) != pd.Timestamp('2026-06-30'):
        raise ValueError('Модель настроена на 30.06.2026. Сверьте дату и длину первого периода.')
    def amount(cell):
        value = h[cell].value
        if not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f'Проверьте Historical!{cell}')
        return value

    base = {
        'sales_h2': amount('E9') - amount('F9') - amount('G9'),
        'sales_h1': amount('H9') + amount('I9'),
        'nwc': amount('H45') + amount('H46') - amount('H47'),
        'net_debt': amount('H52') - amount('H49'),
        'dividends': amount('C62'), 'shares': amount('C59') - amount('C60'),
        'tax': a['C100'].value, 'wacc': s['D8'].value, 'g': s['D9'].value,
    }
    if base['shares'] != amount('C63') or base['net_debt'] != amount('H53'):
        raise ValueError('Проверьте число акций и чистый долг по данным X5')
    return base


def read_case(book, name):
    """Каждый блок Excel начинается с активной строки, далее идут три сценария."""
    sheet = book['Assumptions']
    offset = CASES.index(name) + 1
    data = {}
    for key, row in ROWS.items():
        i = row + offset
        if sheet[f'B{i}'].value != name:
            raise ValueError(f'Проверьте название сценария в Assumptions!B{i}')
        data[key] = [sheet[f'{c}{i}'].value for c in 'FGHIJK']
    return pd.DataFrame(data, index=PERIODS, dtype=float)


def check_inputs(base, params, mode):
    """Проверяем только те столбцы, которые участвуют в выбранном расчёте."""
    if mode not in MODES or list(params.index) != PERIODS:
        raise ValueError('Проверьте название модели и порядок шести периодов')
    simple = ['growth', 'margin']
    drivers = ['inflation', 'ticket_gap', 'demand', 'traffic_gap',
               'area', 'productivity', 'pre_staff', 'staff']
    shared = ['da', 'capex', 'inventory', 'receivables', 'payables']
    used = (simple if mode == 'Простая' else drivers) + shared
    for field in used:
        low = 0 if field in shared + ['productivity', 'staff'] else -1
        series = params[field]
        bad = ~np.isfinite(series) | ~series.between(low, 1)
        if bad.any():
            raise ValueError(f'{field}, {series.index[bad][0]} — пропуск или значение вне границ')
    if not np.isfinite(pd.Series(base, dtype=float)).all():
        raise ValueError('В исходных данных есть пропуск или бесконечность')
    if min(base['sales_h1'], base['sales_h2'], base['shares']) <= 0:
        raise ValueError('Выручка и количество акций должны быть положительными')
    if not 0 <= base['tax'] <= 1:
        raise ValueError('Проверьте ставку налога')


def operating_rates(p, mode):
    """Возвращаем по одному темпу роста и одной марже EBIT для каждого периода."""
    if mode == 'Простая':
        return p['growth'], p['margin']
    if mode != 'Драйверы':
        raise ValueError('Неизвестный способ прогноза')
    ticket = p['inflation'] + p['ticket_gap']
    traffic = p['demand'] + p['traffic_gap']
    lfl = (1 + ticket) * (1 + traffic) - 1
    expansion = p['area'] * p['productivity']
    growth = (1 + lfl) * (1 + expansion) - 1
    margin = p['pre_staff'] - p['staff']
    return growth, margin


def sales_path(base, growth):
    """Для первой строки поток полугодовой, а база оборотного капитала годовая."""
    sales = pd.Series(index=growth.index, dtype=float)
    sales.iloc[0] = base['sales_h2'] * (1 + growth.iloc[0])
    full_year = base['sales_h1'] + sales.iloc[0]
    sales.iloc[1:] = full_year * (1 + growth.iloc[1:]).cumprod()
    annual = sales.copy()
    annual.iloc[0] = full_year
    return sales, annual


def cash_flows(base, p, mode='Драйверы'):
    """CAPEX показываем положительной суммой, ΔNWC равна концу минус начало."""
    check_inputs(base, p, mode)
    growth, margin = operating_rates(p, mode)
    f = pd.DataFrame(index=p.index)
    f['sales'], f['annual'] = sales_path(base, growth)
    if (f['sales'] <= 0).any():
        raise ValueError('Проверьте рост выручки')
    f['ebit'] = f['sales'] * margin
    f['nopat'] = f['ebit'] - f['ebit'].clip(lower=0) * base['tax']
    f['da'] = f['sales'] * p['da']
    f['capex'] = f['sales'] * p['capex']
    f['nwc'] = f['annual'] * (p['inventory'] + p['receivables'] - p['payables'])
    f['change'] = f['nwc'] - f['nwc'].shift(1, fill_value=base['nwc'])
    f['fcff'] = f['nopat'] + f['da'] - f['capex'] - f['change']
    return f


def valuation(f, base):
    """Потоки в конце периодов. Вычитаем дивиденды для оценки без права на выплату."""
    wacc, g = base['wacc'], base['g']
    if not (np.isfinite([wacc, g]).all() and wacc > 0 and -1 < g < wacc):
        raise ValueError('Требуются WACC > 0 и −100% < g < WACC')
    if base['shares'] <= 0 or not np.isfinite(base['shares']):
        raise ValueError('Проверьте количество акций')
    if list(f.index) != PERIODS or not np.isfinite(f.to_numpy()).all():
        raise ValueError('Проверьте периоды и полноту прогноза')

    years = 184 / 365 + np.arange(len(f))
    pv_flows = (f['fcff'] / (1 + wacc)**years).sum()
    last = f.iloc[-1]
    before_nwc = last['nopat'] + last['da'] - last['capex']
    next_fcff = before_nwc * (1 + g) - last['nwc'] * g
    tv = next_fcff / (wacc - g)
    pv_tv = tv / (1 + wacc)**years[-1]
    ev = pv_flows + pv_tv
    equity = ev - base['net_debt'] - base['dividends']
    price = equity * 1_000_000 / base['shares']
    return pd.Series(dict(pv_flows=pv_flows, next_fcff=next_fcff, tv=tv,
                          pv_tv=pv_tv, ev=ev, equity=equity, price=price))


def evaluate(base, params, mode='Драйверы'):
    """Полный расчёт по одному набору предпосылок."""
    flows = cash_flows(base, params, mode)
    return valuation(flows, base)
