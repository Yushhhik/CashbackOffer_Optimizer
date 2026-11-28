# Cashback Offer Optimizer

Проект предназначен для подбора кешбэк-предложений для групп клиентов банка. На основе информации о клиентах, истории покупок и ранее назначенных предложениях формируются клиентские сегменты и подбираются категории и ставки кешбэка. Результат работы — файл `submission.csv` и отчет с основными показателями расчёта.

## Структура проекта

```text
CashbackOffer_Optimizer/
├── dashboard/       # Компоненты дашборда
├── data/
│   ├── raw/         # Исходные данные
│   └── processed/   # Подготовленные данные и промежуточные результаты
├── docs/            # Документация проекта
├── output/          # Итоговые файлы и отчеты
├── scripts/         # Скрипты запуска и этапы обработки данных
├── src/             # Основной программный код
├── tests/           # Автоматические тесты
├── Dockerfile       # Сборка Docker-образа
├── docker-compose.yml
├── config.yaml      # Пути, параметры и настройки пайплайна
├── requirements.txt # Python-зависимости
├── Makefile         # Команды для типовых операций
└── EDA.ipynb        # Исследовательский анализ данных
```

## Запуск через Docker

### Требования

- Docker Engine или Docker Desktop;
- Docker Compose v2;
- исходные CSV-файлы, размещённые в `data/raw/`.

### Подготовка данных

Поместите в `data/raw/` входные файлы:

```text
cards.csv
users.csv
transactions.csv
categories.csv
offers_log.csv
```

Пути к данным и основные параметры запуска задаются в `config.yaml`. Каталоги `data/` и `output/`, а также файл `config.yaml` подключаются в контейнер как volumes.

### Полный запуск

Клонируйте репозиторий и перейдите в нужную ветку:

```bash
git clone https://github.com/Yushhhik/CashbackOffer_Optimizer.git
cd CashbackOffer_Optimizer
```

Соберите Docker-образ:

```bash
docker compose build
```

Запустите полный пайплайн:

```bash
docker compose run --rm pipeline
```

```bash
docker compose run --rm pipeline python -m scripts.run_pipeline --mode full --strategy balanced
```

### Дополнительные команды

```bash
# Запуск inference на ранее подготовленной модели
docker compose run --rm inference

# Построение признаков
docker compose run --rm features

# Проверка сформированного submission.csv
docker compose run --rm validate

# Запуск тестов
docker compose run --rm test
```

Для режима `inference` предварительно должен быть выполнен полный запуск, создавший модель в `data/processed/`. Команда `validate` проверяет уже сформированный файл `output/submission.csv`.

### Результаты

После успешного выполнения полного пайплайна основные результаты сохраняются в `output/`:

- `submission.csv` — сформированные кешбэк-предложения;
- `report.json` — сводный отчёт с показателями расчёта;
- `strategies/<strategy>/` — копии результатов для выбранной стратегии, включая `submission.csv`, `report.json` и файл назначений сегментов.
