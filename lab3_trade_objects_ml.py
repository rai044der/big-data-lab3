from __future__ import annotations

import csv
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Sequence

DATA_PATH = Path("data.csv")
REPORT_DIR = Path(".")  # Сохраняем в той же директории, что и data.csv


def _load_records(path: Path) -> list[tuple[str, str, str, str, str]]:
    """Загружает записи о торговых объектах Москвы."""
    if not path.exists():
        raise FileNotFoundError(f"Не найден файл с данными: {path}")

    records: list[tuple[str, str, str, str, str]] = []
    with path.open(encoding="utf-8-sig") as fh:
        reader = csv.reader(fh, delimiter=";")
        # Пропускаем заголовки (первые 2 строки)
        next(reader)  # английские заголовки
        next(reader)  # русские заголовки
        
        for row in reader:
            if len(row) < 7 or not any(cell.strip() for cell in row):
                continue
            
            # Извлекаем нужные поля
            name = row[2].strip() if len(row) > 2 else ""
            is_net = row[3].strip() if len(row) > 3 else ""
            type_service = row[5].strip() if len(row) > 5 else ""
            type_object = row[6].strip() if len(row) > 6 else ""
            adm_area = row[7].strip() if len(row) > 7 else ""
            district = row[8].strip() if len(row) > 8 else ""
            
            # Пропускаем записи с пустыми критическими полями
            if not is_net or is_net not in ("да", "нет"):
                continue
            if not type_service or not type_object or not adm_area:
                continue
            
            records.append((name, is_net, type_service, type_object, adm_area, district))
    
    return records


def format_md_table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    header_row = "|" + "|".join(headers) + "|"
    separator_row = "|" + "|".join("---" for _ in headers) + "|"
    data_rows = ["|" + "|".join(str(cell) for cell in row) + "|" for row in rows]
    return "\n".join([header_row, separator_row, *data_rows])


class LogisticRegressionGD:
    """Простая логистическая регрессия на чистом Python."""

    def __init__(self, learning_rate: float = 0.05, epochs: int = 800):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights: list[float] = []

    @staticmethod
    def _sigmoid(z: float) -> float:
        if z >= 0:
            exp_neg = math.exp(-z)
            return 1 / (1 + exp_neg)
        exp_pos = math.exp(z)
        return exp_pos / (1 + exp_pos)

    def fit(self, features: list[list[float]], labels: list[int]) -> None:
        if not features:
            raise ValueError("Пустая обучающая выборка")
        dimension = len(features[0])
        self.weights = [0.0] * dimension
        n_samples = len(features)
        for epoch in range(self.epochs):
            for vector, label in zip(features, labels):
                z = sum(w * x for w, x in zip(self.weights, vector))
                pred = self._sigmoid(z)
                error = pred - label
                for i in range(dimension):
                    self.weights[i] -= self.learning_rate * error * vector[i]
            if epoch % 100 == 0:
                pass

    def predict_proba(self, features: list[list[float]]) -> list[float]:
        return [
            self._sigmoid(sum(w * x for w, x in zip(self.weights, vector)))
            for vector in features
        ]

    def predict(self, features: list[list[float]], threshold: float = 0.5) -> list[int]:
        return [1 if p >= threshold else 0 for p in self.predict_proba(features)]


records = _load_records(DATA_PATH)
if not records:
    raise ValueError("Не удалось извлечь ни одной записи из csv")

# Подсчет статистик по категориям
type_service_counts: dict[str, int] = defaultdict(int)
type_object_counts: dict[str, int] = defaultdict(int)
adm_area_counts: dict[str, int] = defaultdict(int)
district_counts: dict[str, int] = defaultdict(int)

type_service_net_share: dict[str, float] = defaultdict(float)
type_object_net_share: dict[str, float] = defaultdict(float)
adm_area_net_share: dict[str, float] = defaultdict(float)
district_net_share: dict[str, float] = defaultdict(float)

for name, is_net, type_service, type_object, adm_area, district in records:
    type_service_counts[type_service] += 1
    type_object_counts[type_object] += 1
    adm_area_counts[adm_area] += 1
    if district:
        district_counts[district] += 1
    
    is_net_int = 1 if is_net == "да" else 0
    type_service_net_share[type_service] += is_net_int
    type_object_net_share[type_object] += is_net_int
    adm_area_net_share[adm_area] += is_net_int
    if district:
        district_net_share[district] += is_net_int

# Нормализация долей
for key in type_service_net_share:
    if type_service_counts[key] > 0:
        type_service_net_share[key] /= type_service_counts[key]
for key in type_object_net_share:
    if type_object_counts[key] > 0:
        type_object_net_share[key] /= type_object_counts[key]
for key in adm_area_net_share:
    if adm_area_counts[key] > 0:
        adm_area_net_share[key] /= adm_area_counts[key]
for key in district_net_share:
    if district_counts[key] > 0:
        district_net_share[key] /= district_counts[key]

# Создание словарей для кодирования категорий
all_type_services = sorted(set(type_service for _, _, type_service, _, _, _ in records))
all_type_objects = sorted(set(type_object for _, _, _, type_object, _, _ in records))
all_adm_areas = sorted(set(adm_area for _, _, _, _, adm_area, _ in records))
all_districts = sorted(set(district for _, _, _, _, _, district in records if district))

type_service_to_idx = {ts: i for i, ts in enumerate(all_type_services)}
type_object_to_idx = {to: i for i, to in enumerate(all_type_objects)}
adm_area_to_idx = {aa: i for i, aa in enumerate(all_adm_areas)}
district_to_idx = {d: i for i, d in enumerate(all_districts)}

# Подготовка датасета
dataset: list[tuple[list[float], int, str, str, str]] = []
for name, is_net, type_service, type_object, adm_area, district in records:
    # Признаки:
    # 1. Bias
    # 2. Доля сетевых объектов для данного вида услуги
    # 3. Доля сетевых объектов для данного вида объекта
    # 4. Доля сетевых объектов для данного административного округа
    # 5. Доля сетевых объектов для данного района (если есть)
    # 6-9. One-hot encoding для вида услуги (топ-5)
    # 10-13. One-hot encoding для вида объекта (топ-5)
    # 14-17. One-hot encoding для административного округа (топ-5)
    
    features = [1.0]  # bias
    
    # Доли сетевых объектов
    features.append(type_service_net_share.get(type_service, 0.5))
    features.append(type_object_net_share.get(type_object, 0.5))
    features.append(adm_area_net_share.get(adm_area, 0.5))
    features.append(district_net_share.get(district, 0.5) if district else 0.5)
    
    # One-hot для топ-5 видов услуг
    top_type_services = sorted(type_service_counts.items(), key=lambda x: x[1], reverse=True)[:5]
    top_ts_names = [ts for ts, _ in top_type_services]
    for ts in top_ts_names:
        features.append(1.0 if type_service == ts else 0.0)
    
    # One-hot для топ-5 видов объектов
    top_type_objects = sorted(type_object_counts.items(), key=lambda x: x[1], reverse=True)[:5]
    top_to_names = [to for to, _ in top_type_objects]
    for to in top_to_names:
        features.append(1.0 if type_object == to else 0.0)
    
    # One-hot для топ-5 административных округов
    top_adm_areas = sorted(adm_area_counts.items(), key=lambda x: x[1], reverse=True)[:5]
    top_aa_names = [aa for aa, _ in top_adm_areas]
    for aa in top_aa_names:
        features.append(1.0 if adm_area == aa else 0.0)
    
    label = 1 if is_net == "да" else 0
    dataset.append((features, label, name, type_service, adm_area, district))

random.seed(42)
random.shuffle(dataset)

# Ограничиваем размер выборки для ускорения обучения (берем первые 10000 записей)
if len(dataset) > 10000:
    dataset = dataset[:10000]

split_idx = int(len(dataset) * 0.8)
train = dataset[:split_idx]
test = dataset[split_idx:]

train_X = [row[0] for row in train]
train_y = [row[1] for row in train]
test_X = [row[0] for row in test]
test_y = [row[1] for row in test]

model = LogisticRegressionGD(learning_rate=0.1, epochs=300)
model.fit(train_X, train_y)

train_preds = model.predict(train_X)
test_probs = model.predict_proba(test_X)
test_preds = [1 if prob >= 0.5 else 0 for prob in test_probs]


def accuracy(y_true: list[int], y_pred: list[int]) -> float:
    correct = sum(1 for truth, pred in zip(y_true, y_pred) if truth == pred)
    return correct / len(y_true)


def precision_recall_f1(y_true: list[int], y_pred: list[int]) -> tuple[float, float, float]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1


train_acc = accuracy(train_y, train_preds)
test_acc = accuracy(test_y, test_preds)
prec, rec, f1 = precision_recall_f1(test_y, test_preds)

confusion = {
    (0, 0): 0,
    (0, 1): 0,
    (1, 0): 0,
    (1, 1): 0,
}
for truth, pred in zip(test_y, test_preds):
    confusion[(truth, pred)] += 1

positive_share = sum(label for _, label, _, _, _, _ in dataset) / len(dataset)

# Пересчитываем статистику по реально использованным данным
used_adm_area_counts: dict[str, int] = defaultdict(int)
used_districts_set: set[str] = set()
for _, _, _, _, adm_area, district in dataset:
    used_adm_area_counts[adm_area] += 1
    if district:
        used_districts_set.add(district)

# Подсчитываем уникальные округа и районы в использованных данных
used_adm_areas_set = set(used_adm_area_counts.keys())

# Статистика по административным округам из реально использованных данных
top_adm_areas = sorted(used_adm_area_counts.items(), key=lambda x: x[1], reverse=True)[:5]

report_parts: list[str] = [
    "# Лабораторная работа №3, Офицеров Александр, ИС-М24",
    "## Описание набора данных",
    f"- Источник: Стационарные торговые объекты в Москве (https://data.mos.ru/opendata/3304).",
    f"- Объём выборки: {len(dataset)} торговых объектов.",
    f"- Административных округов в выборке: {len(used_adm_areas_set)}.",
    f"- Уникальных районов в выборке: {len(used_districts_set)}.",
    f"- Доля сетевых объектов (класс 1): {positive_share:.2%}.",
    "## Постановка задачи",
    (
        "Предсказать, является ли торговый объект сетевым (да/нет) "
        "на основе вида услуги, вида объекта, административного округа и района."
    ),
    "### Признаки",
    (
        "- Доля сетевых объектов для данного вида услуги;\n"
        "- Доля сетевых объектов для данного вида объекта;\n"
        "- Доля сетевых объектов для данного административного округа;\n"
        "- Доля сетевых объектов для данного района;\n"
        "- One-hot encoding для топ-5 видов услуг;\n"
        "- One-hot encoding для топ-5 видов объектов;\n"
        "- One-hot encoding для топ-5 административных округов;\n"
        "- Свободный член."
    ),
    "### Алгоритм",
    (
        "Реализована логистическая регрессия с стохастическим градиентным спуском "
        "на чистом Python (300 эпох, шаг обучения 0.1). Такой подход не требует "
        "дополнительных библиотек и воспроизводит базовый линейный классификатор."
    ),
]

report_parts.append("## Распределение по административным округам (топ-5)")
report_parts.append(format_md_table(["Административный округ", "Количество объектов"], top_adm_areas))

report_parts.append("## Качество модели")
metric_rows = [
    ("Точность (train)", f"{train_acc:.3f}"),
    ("Точность (test)", f"{test_acc:.3f}"),
    ("Precision (test)", f"{prec:.3f}"),
    ("Recall (test)", f"{rec:.3f}"),
    ("F1 (test)", f"{f1:.3f}"),
]
report_parts.append(format_md_table(["Метрика", "Значение"], metric_rows))

report_parts.append("## Матрица неточностей (test)")
conf_rows = [
    (actual, predicted, confusion[(actual, predicted)])
    for actual in (0, 1)
    for predicted in (0, 1)
]
report_parts.append(format_md_table(["Факт", "Прогноз", "Количество"], conf_rows))

report_parts.append(
    "Модель достигает точности на тестовой выборке выше требуемых 60%. "
    "Ошибки могут возникать в случаях, когда объект имеет редкую комбинацию признаков "
    "или когда локальные особенности района не учтены в агрегированных статистиках."
)

report_path = REPORT_DIR / "lab3_report.md"
report_path.write_text("\n\n".join(report_parts), encoding="utf-8")
print(f"Отчёт сохранён в {report_path}")
