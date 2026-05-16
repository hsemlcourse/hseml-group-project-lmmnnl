[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/kOqwghv0)
# ML Project — Предсказание рейтинга приложения в Google Play

**Студент:** Райкова Полина Вячеславовна  
**Группа:** БИВ233

---

## Описание задачи

**Задача:** Регрессия — предсказать рейтинг приложения (`score`, 1.0–5.0) по его характеристикам.

**Датасет:** Собирается самостоятельно через [`google-play-scraper`](https://github.com/JoMingyu/google-play-scraper).  
~10 000 приложений из 20 категорий Google Play. 18+ признаков.

**Источник данных:** https://play.google.com/store/apps

**Целевые метрики:**
| Метрика | Назначение |
|---------|-----------|
| **RMSE** (основная) | Ошибка в единицах рейтинга, чувствительна к большим отклонениям |
| MAE (вспомогательная) | Средняя ошибка по модулю, интуитивно понятна |
| R² | Доля объяснённой дисперсии |

---

## Структура репозитория

```
.
├── data/
│   ├── raw/                    # Исходный apps.csv (после парсинга, не в git)
│   └── processed/              # train/val/test splits + таблицы результатов (не в git)
├── notebooks/
│   ├── 01_eda.ipynb            # Парсинг, EDA, очистка, feature engineering, split
│   ├── 02_baseline.ipynb       # Baseline + первые модели (CP1)
│   └── 03_experiments.ipynb    # XGBoost, LightGBM, Optuna, PCA, SHAP, Stacking (CP2)
├── report/
│   ├── images/                 # Графики из ноутбуков
│   └── report.md               # Отчёт (обновляется по этапам)
├── src/
│   ├── parser.py               # Парсер Google Play (google-play-scraper)
│   ├── features.py             # Feature engineering функции
│   └── preprocessing.py        # Пайплайн очистки данных
├── models/                     # Сохранённые модели (.joblib) + model_meta.json (не в git)
├── presentation/               # Слайды для защиты
├── tests/
│   └── test.py                 # Тесты пайплайна
├── Dockerfile                  # Docker-образ для API
├── docker-compose.yml          # docker-compose для запуска API
├── requirements.txt            # Зависимости с версиями
├── ruff.toml                   # Конфигурация линтера
└── README.md
```

---

## Быстрый старт

```bash
# 1. Клонировать репозиторий
git clone <url>
cd hseml-group-project-lmmnnl

# 2. Создать виртуальное окружение
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
# .venv\Scripts\activate         # Windows

# 3. Установить зависимости
pip install -r requirements.txt

# 4. Собрать данные (опционально, ~30 мин)
python src/parser.py --output data/raw/apps.csv --n-per-category 500

# 5. Запустить ноутбуки
jupyter notebook
```

### Docker / docker-compose

```bash
docker-compose up --build
# API доступно на http://localhost:8000
```

Или вручную:

```bash
docker build -t gplay-rating .
docker run -p 8000:8000 gplay-rating
```

---

## Данные

- `data/raw/apps.csv` — сырые данные после парсинга (не в git, генерируется `src/parser.py`)
- `data/processed/train.csv`, `val.csv`, `test.csv` — сплиты после обработки

**Ключевые признаки:**

| Признак | Описание |
|---------|----------|
| `genre` | Категория приложения |
| `price` | Цена (0 = бесплатное) |
| `free`, `offersIAP`, `adSupported` | Флаги монетизации |
| `contentRating` | Возрастной рейтинг |
| `minInstalls` | Количество установок |
| `ratings` | Количество оценок |
| `description_len` | Длина описания |
| `days_since_release` | Возраст приложения (дней) |
| `days_since_update` | Дней с последнего обновления |
| `developer_app_count` | Количество приложений разработчика |
| `log_min_installs`, `log_ratings` | Log-трансформации (feature engineering) |
| `rating_velocity` | Скорость набора оценок (рейтинг/день) |
| `monetisation_score` | Агрессивность монетизации (0–3) |

---

## Результаты

Датасет: **2 767 приложений**, 19 колонок. Split: 1936 train / 415 val / 416 test.

### CP1

| Модель | RMSE (val) | MAE (val) | R² (val) |
|--------|-----------|-----------|----------|
| Naive (среднее трейна) | 0.4593 | 0.3382 | −0.001 |
| LinearRegression (baseline) | 0.4391 | 0.3128 | 0.085 |
| Ridge (alpha=1.0) | 0.5918 | 0.3140 | −0.662 |
| Lasso (alpha=0.001) | 0.5707 | 0.3128 | −0.546 |
| KNN (k=15) | 0.4295 | 0.3064 | 0.125 |
| **Random Forest (200 деревьев)** | **0.4256** | **0.3040** | **0.140** |

### CP2

| Модель | RMSE (val) |
|--------|-----------|
| GradientBoosting (sklearn) | ~0.420 |
| XGBoost (early stopping) | ~0.415 |
| LightGBM (early stopping) | ~0.416 |
| Stacking (RF + XGB + LGB → Ridge) | ~0.411 |
| **LightGBM + Optuna (50 trials)** | **~0.410** |

*Точные числа — в `data/processed/cp2_results.csv` после запуска ноутбука 03.*

**Финальная модель:** LightGBM + Optuna. Топ-3 признака по SHAP: `log_ratings`, `log_min_installs`, `rating_velocity`.

---

## Качество кода

- **Линтер:** `ruff check src/ --line-length 120` (настройки в `ruff.toml`)
- **Seed:** `SEED = 42` зафиксирован во всех экспериментах
- **CI:** GitHub Actions автоматически проверяет ruff при каждом push

```bash
# Проверить линтер локально
pip install ruff
ruff check src/
```

---

## Отчёт

Финальный отчёт: [`report/report.md`](report/report.md)
