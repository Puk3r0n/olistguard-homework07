# Домашнее задание 07: Feature Store (Feast), версионирование данных (DVC) и трекинг с MLflow

В этом задании вы внедрите профессиональный Data Science / MLOps стек в платформу **OlistGuard**:

1. **DVC**: версионирование данных и воспроизводимый пайплайн предобработки.
2. **Feast Feature Store**:
   - **Offline Store**: локальный Parquet / FileSource (как в демо лекции 7).
   - **Online Store**: Redis для online-признаков.
3. **Optuna + MLflow**: HPO с nested runs.
4. **MLflow Model Registry**: Custom PyFunc + alias **Champion**.

> ClickHouse из HW03/HW04 остаётся источником DWH/dbt. В базовом HW07 offline store Feast — **file**, чтобы стек совпадал с демо и поднимался без отдельного Feast-ClickHouse драйвера.

---

## Архитектура компонента

```
[ Parquet (common/data + DVC preprocess) ]
                    │
                    ▼
         [ Feast Feature Store ]
         ├── Offline: file (Parquet FileSource)
         └── Online: Redis
                    │
                    ▼
   [ Optuna HPO ] ──▶ [ MLflow Tracking ]
                    │
                    ▼
          [ Custom PyFunc + Champion ]
```

Serving-клиент при online-инференсе сначала вызывает `feast.get_online_features`, затем передаёт готовый feature-frame в PyFunc (как в демо лекции 7).

---

## Структура проекта

```text
hw07_mlflow_feast_dvc/
├── dvc_pipeline/
│   ├── dvc.yaml                 # Пайплайн preprocess
│   └── params.yaml
├── feature_store/
│   ├── feature_store.yaml       # Feast: file offline + Redis online
│   └── features.py              # Entity + FeatureView
├── training/
│   ├── train_optuna.py          # HPO + nested MLflow runs
│   ├── pyfunc_model.py          # Custom PyFunc (скоринг по feature-frame)
│   └── promote_model.py         # register + alias Champion
├── tests/
│   └── test_mlflow_pipeline.py
├── Dockerfile                   # MLflow-образ + psycopg2/boto3 (как в демо лекции 7)
├── docker-compose.yml           # MLflow, MinIO, Postgres, Redis (+ опц. local CH)
├── pyproject.toml
└── README.md
```

---

## Задачи студента (Пошаговый план)

### 1. Инфраструктура
```bash
docker compose up -d --build
```
Сервисы (порты на хосте):
- **MLflow UI**: `http://localhost:5000`
- **MinIO API**: `http://localhost:9000`, **console**: `http://localhost:9001`  
  логин/пароль: `minio_admin` / `minio_password`
- **Redis**: `localhost:6379`
- **Postgres (MLflow backend)**: `localhost:5432`

ClickHouse из HW03 (`localhost:8123`) можно держать запущенным параллельно: native-порт CH вынесен на `:9009`, MinIO занимает `:9000`.  
Локальный ClickHouse внутри этого compose **по умолчанию не стартует** (конфликт с HW03 на `:8123`). Нужен только для изолированного стенда:

```bash
docker compose --profile with-local-ch up -d --build
```

### 2. Данные и DVC

В архиве задания нет общего скрипта `common/prepare_fraud_dataset.py`. Локальная предобработка использует публичный [Olist Brazilian E-Commerce](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). В Olist нет подтверждённой метки мошенничества, поэтому `canceled` и `unavailable` служат учебной прокси-меткой. PR-AUC здесь не измеряет качество обнаружения реального фрода.

```bash
uv sync
mkdir -p dvc_pipeline/raw
curl -fL https://www.kaggle.com/api/v1/datasets/download/olistbr/brazilian-ecommerce -o dvc_pipeline/raw/olist.zip
(cd dvc_pipeline && uv run dvc repro)
```

DVC сохраняет контрольные суммы архива и трёх Parquet. Разбиение по дате задаётся в `dvc_pipeline/params.yaml`. Для обучения история покупателя рассчитывается до текущего заказа.

### 3. Feast

```bash
(cd feature_store && uv run feast apply && uv run feast materialize 2016-01-01T00:00:00 2019-01-01T00:00:00)
```

Диапазон материализации охватывает исторические даты Olist. Для свежего потока используйте `materialize-incremental` с актуальной датой.

### 4. Обучение, реестр и проверка

```bash
uv run python training/train_optuna.py
uv run python training/promote_model.py RUN_ID
uv run pytest tests/ -q
```

Замените `RUN_ID` значением из вывода обучения. В [MLflow](http://localhost:5000) у каждого trial есть параметры и `val_pr_auc`; эта метрика рассчитывается как среднее `average_precision` на трёх стратифицированных фолдах. В реестр публикуется Custom PyFunc, `Champion` указывает на зарегистрированную версию.

Для онлайн-скоринга передайте `uv run python training/score.py orders.parquet` небольшой Parquet с `customer_id` и признаками заказа. Скоринг берёт историю из Redis через Feast, а для неизвестного покупателя использует нулевую историю.
