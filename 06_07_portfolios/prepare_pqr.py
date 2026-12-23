"""Создать рабочую копию 06_01_PQR.ipynb. Для подготовки достаточно Python 3.12.

python prepare_pqr.py --ru
python prepare_pqr.py --us "/путь/к/папке с тремя CSV"
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parent
FILES = ("close_price.csv", "mcap.csv", "pe.csv")
PQR_SHA = "dc6e14fef79c2b0fd7e8fe0867d2acf4ed4166563efdab5f5788320dccb87b75"

def prepare_book(ru):
    doc = json.loads((ROOT / "06_01_PQR.ipynb").read_text(encoding="utf-8"))
    cells = doc["cells"]
    for c in cells:
        c["source"] = "".join(c["source"])
        if c["cell_type"] == "code":
            c["execution_count"], c["outputs"] = None, []
    if len(cells) != 105 or 'Path("data_us")' not in cells[3]["source"] or "next_buys.xlsx" not in cells[78]["source"]:
        raise ValueError("Разметка исходного блокнота изменилась. Проверьте ячейки подготовки и экспорта.")
    doc["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}
    title, rest = cells[0]["source"].split("\n", 1)
    if ru:
        title += " — российские данные"
        rest = rest.replace("по акциям США", "по российским акциям")
        rest = "\n> В этой копии американские таблицы заменены российскими из комплекта. " \
               "Правила формирования портфелей сохранены. Порог цены теперь задан в рублях.\n" + rest
        cells[15]["source"] = cells[15]["source"].replace("одного доллара", "одного рубля")
    else:
        title += " — акции США"
    cells[0]["source"] = title + "\n" + rest
    cells[2]["source"] = "Три таблицы для расчёта находятся в папке `data` рядом с рабочей копией."
    cells[3]["source"] = 'data = Path("data")\nassert data.is_dir(), "Проверьте рабочую папку."'
    cells[90]["source"] = "Сопоставьте первые квартили по средней доходности и волатильности. Как меняется результат после перехода к весам по капитализации?"
    cells[97]["source"] = "### 8.3. Доля прибыльных месяцев\n\nСравним долю прибыльных месяцев за весь период с оценкой в скользящем окне. Когда она была минимальной?"
    return json.dumps(doc, ensure_ascii=False, indent=1) + "\n"


def next_folder():
    number = 1
    while True:
        work = ROOT / ("work" if number == 1 else f"work_{number}")
        try:
            work.mkdir()
            return work
        except FileExistsError:
            number += 1


def main():
    parser = argparse.ArgumentParser(description="Подготовить копию блокнота с локальной версией PQR 0.4.1.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--ru", action="store_true", help="Российские таблицы из комплекта.")
    mode.add_argument("--us", type=Path, metavar="КАТАЛОГ", help="Каталог с тремя таблицами США.")
    args = parser.parse_args()
    source = ROOT / "data" if args.ru else args.us.expanduser().resolve()
    for name in FILES:
        if not (source / name).is_file():
            parser.error(f"Нет файла {name} в каталоге {source}")
    archive = ROOT / "data" / "pqr-0.4.1.tar.gz"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != PQR_SHA:
        parser.error("Архив PQR отличается от версии 0.4.1 из комплекта.")
    text = prepare_book(args.ru)
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(archive) as tar:
            tar.extractall(tmp, filter="data")
        package = Path(tmp) / "pqr-0.4.1"
        work = next_folder()
        shutil.copytree(package / "pqr", work / "pqr")
        shutil.copyfile(package / "LICENSE", work / "LICENSE_PQR.txt")
        (work / "data").mkdir()
        for name in FILES:
            shutil.copyfile(source / name, work / "data" / name)
        out = work / ("06_01_PQR_RU.ipynb" if args.ru else "06_01_PQR_US.ipynb")
        out.write_text(text, encoding="utf-8")
    print("Откройте копию в Jupyter в новом ядре Python 3 и выполните все ячейки.")
    print(out.relative_to(ROOT))


if __name__ == "__main__":
    main()
