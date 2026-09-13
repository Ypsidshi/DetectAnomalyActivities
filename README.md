# DetectAnomalyActivity

[![CI](https://github.com/Ypsidshi/DetectAnomalyActivity/actions/workflows/ci.yml/badge.svg)](https://github.com/Ypsidshi/DetectAnomalyActivity/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Батч-пайплайн, который ищет аномальную активность пользователей в логах доступа к файлам:
кто выкачивает файлы ночью пачками, кто ходит с незнакомых IP, кто массово удаляет документы.

Две независимые сигнальные системы работают параллельно:

* **Правила** — то, что аналитик безопасности проверил бы руками. Быстро, объяснимо, легко
  защитить перед заказчиком.
* **IsolationForest** — unsupervised-модель, ловит нетипичные профили поведения, под которые
  никто не писал правило.

Результаты сводятся в единый `risk_score` и проверяются по ground truth: генератор данных знает,
какие пользователи «плохие», поэтому пайплайн измеряется в precision / recall, а не просто печатает
список подозрительных.

---

## Демонстрация

```console
$ python -m anomaly_detection --top 10 run

Dataset
-------
events           : 24,013
users            : 60
period           : 2026-08-14T00:07:14 .. 2026-09-12T23:33:46

Top 10 users by risk score
--------------------------
user_id  risk_score  anomaly_score  rules_fired  total_events  night_ratio  unique_ips                                                     rules
   u018      0.8750         1.0000            3           619         0.43           2 burst_activity, new_ip_after_baseline, off_hours_activity
   u030      0.8414         0.9329            3           578         0.41           2 burst_activity, new_ip_after_baseline, off_hours_activity
   u012      0.5916         0.9333            1           476         0.76           1                                        off_hours_activity
   u038      0.5409         0.8317            1           415         0.73           1                                        off_hours_activity
   u008      0.4658         0.6817            1           455         0.02           1                                             mass_deletion
   u001      0.4312         0.6125            1           430         0.03           1                                             mass_deletion
   u021      0.3566         0.4631            1           395         0.04           6                                     new_ip_after_baseline
   u053      0.2870         0.3239            1           390         0.02           6                                     new_ip_after_baseline
   u006      0.1783         0.3566            0           342         0.02           1
   u045      0.1510         0.3019            0           333         0.03           1

Rule findings
-------------
[burst_activity] 2 user(s)
    u018: 250 events within the hour starting 2026-09-09 02:00
    u030: 224 events within the hour starting 2026-09-11 02:00
[mass_deletion] 2 user(s)
    u001: 60 files deleted on 2026-08-30
    u008: 58 files deleted on 2026-09-03
[new_ip_after_baseline] 4 user(s)
    u018: 250 events from 1 address(es) unseen in the first 14 days
    u021: 120 events from 5 address(es) unseen in the first 14 days
    u030: 224 events from 1 address(es) unseen in the first 14 days
    u053: 121 events from 5 address(es) unseen in the first 14 days
[off_hours_activity] 4 user(s)
    u012: 80% of 476 events outside working hours
    u018: 44% of 619 events outside working hours
    u030: 43% of 578 events outside working hours
    u038: 76% of 415 events outside working hours

Quality against ground truth
----------------------------
true anomalies   : 8 of 60 users
flagged          : 8
precision        : 1.0
recall           : 1.0
f1               : 1.0
roc_auc          : 1.0
```

Кроме консоли пайплайн пишет `reports/anomaly_report_*.json` (полный результат вместе с настройками
запуска — годится как вход для следующего джоба) и `reports/user_scores.csv` (плоская таблица
скорингов для BI или Excel).

---

## Как устроен пайплайн

```
generate.py      синтетические логи + ground truth
      |
      v
   db.py         SQLite: users / file_actions (+ индексы)
      |
      v
features.py      events -> 12 признаков на пользователя
      |
      +----------------------------+
      |                            |
      v                            v
  rules.py                     model.py
  4 правила                StandardScaler + IsolationForest
      |                            |
      +-------------+--------------+
                    v
              pipeline.py     risk_score = 0.5 * ML + 0.5 * доля сработавших правил
                    |         + метрики по ground truth
                    v
              report.py       консоль / JSON / CSV
```

### Правила

| Правило | Что ловит | Порог по умолчанию |
| --- | --- | --- |
| `burst_activity` | всплеск действий внутри одного часа | > 50 событий/час |
| `off_hours_activity` | систематическая работа ночью и в выходные | > 30 % событий вне 08:00–20:00 |
| `new_ip_after_baseline` | адреса, которых не было в baseline-окне пользователя | ≥ 5 событий с новых IP |
| `mass_deletion` | массовое удаление файлов за один день | > 20 удалений/день |

Baseline для IP считается **отдельно по каждому пользователю** (первые N дней его собственной
активности), иначе только что нанятый сотрудник помечался бы подозрительным просто потому, что у
него нет истории.

### Признаки для модели

`total_events`, `active_days`, `events_per_active_day`, `max_events_per_hour`, `mean_hour`,
`std_hour`, `night_ratio`, `weekend_ratio`, `unique_ips`, `unique_files`, `download_ratio`,
`delete_ratio`.

Перед IsolationForest признаки проходят `StandardScaler`: дерево режет по сырым значениям, и без
нормировки `total_events` в сотнях полностью перебивает `night_ratio` в диапазоне [0, 1]. Вместо
бинарного `predict` (-1/1) пользователи ранжируются по непрерывному `score_samples`, нормированному
в [0, 1] — так видно не только «кто аномален», но и «насколько».

### Данные

Настоящие аудит-логи выложить нельзя, поэтому данные генерируются. Каждому пользователю выдаётся
профиль поведения, и профиль сохраняется в таблицу `users` — это и есть ground truth:

| Профиль | Поведение |
| --- | --- |
| `normal` | активность 8–20 в будни, один корпоративный IP (у части — второй офисный) |
| `exfiltration` | обычный фон + одна ночь с сотнями скачиваний за час с внешнего IP |
| `night_owl` | около 75 % активности ночью, работает и в выходные |
| `ip_hopper` | со второй половины периода ходит с пула из 3–5 внешних адресов |
| `mass_deleter` | один рабочий день с 35–70 удалениями — намеренно **не** ловится правилами всплеска и ночной активности |

Детектор ground truth не видит: `is_anomalous` читается только на этапе оценки качества.

---

## Быстрый старт

### Локально

```bash
git clone https://github.com/Ypsidshi/DetectAnomalyActivity.git
cd DetectAnomalyActivity

python -m venv .venv
source .venv/bin/activate

pip install -e ".[dev]"
python -m anomaly_detection run
```

На Windows окружение активируется через `.venv\Scripts\activate`.

### Docker

```bash
docker build -t detect-anomaly .
docker run --rm -v "$(pwd)/data:/data" detect-anomaly run
```

Или через compose — база и отчёты окажутся в `./data`:

```bash
docker compose up --build
```

---

## CLI

```
python -m anomaly_detection [--db PATH] [--report-dir PATH] [--top N] [-v] <команда>
```

| Команда | Что делает |
| --- | --- |
| `generate` | пересоздаёт синтетический датасет в SQLite |
| `detect` | прогоняет детекцию по тому, что уже лежит в БД |
| `run` | `generate` + `detect` — демо-сценарий по умолчанию |

Флаг `--no-report` у `detect` и `run` оставляет только вывод в консоль.

## Конфигурация

Все пороги живут в [`config.py`](src/anomaly_detection/config.py) и переопределяются переменными
окружения — в коде логики не осталось ни одного «магического числа»:

| Переменная | По умолчанию | Значение |
| --- | --- | --- |
| `ADA_DB_PATH` | `logs.db` | путь к базе |
| `ADA_REPORT_DIR` | `reports` | куда писать отчёты |
| `ADA_TOP_N` | `15` | сколько строк печатать |
| `ADA_N_USERS` | `60` | пользователей в датасете |
| `ADA_N_ANOMALOUS_USERS` | `8` | из них аномальных |
| `ADA_PERIOD_DAYS` | `30` | глубина истории |
| `ADA_EVENTS_PER_USER_PER_DAY` | `18` | интенсивность активности |
| `ADA_SEED` | `42` | seed генератора и модели |
| `ADA_MAX_EVENTS_PER_HOUR` | `50` | порог правила всплеска |
| `ADA_OFF_HOURS_RATIO` | `0.30` | порог ночной активности |
| `ADA_BASELINE_DAYS` | `14` | baseline-окно для IP |
| `ADA_MAX_DELETES_PER_DAY` | `20` | порог массового удаления |
| `ADA_CONTAMINATION` | `0.1` | ожидаемая доля аномалий для IsolationForest |

---

## Структура

```
src/anomaly_detection/
├── config.py      настройки и пороги (dataclass + переменные окружения)
├── db.py          схема SQLite, запись и чтение
├── generate.py    синтетические логи с ground truth
├── features.py    feature engineering
├── rules.py       четыре rule-based детектора
├── model.py       StandardScaler + IsolationForest
├── pipeline.py    оркестрация и оценка качества
├── report.py      консоль / JSON / CSV
└── cli.py         argparse-интерфейс
tests/             26 тестов: unit по каждому модулю + end-to-end
.github/workflows/ci.yml
```

## Тесты и CI

```bash
pytest
ruff check . && ruff format --check .
```

CI на GitHub Actions: линт и тесты на Python 3.10 / 3.11 / 3.12, прогон пайплайна целиком, сборка
Docker-образа и smoke-тест контейнера. Публикация образа в Docker Hub происходит только при пуше
в `master` и только если заданы секреты — на pull request образ просто собирается.

---

## Ограничения

Понимать, чего проект **не** делает, важнее красивых метрик:

* **Precision и recall равны 1.0 на синтетике, и это не заслуга модели.** Аномальные профили в
  генераторе заметно отделены от нормальных. На настоящих логах цифры будут принципиально ниже —
  метрики здесь показывают, что пайплайн измерим, а не что он готов к проду.
* **Батч, а не стриминг.** Вся история читается в память одним запросом. Для объёмов больше
  нескольких миллионов событий нужен оконный расчёт признаков и инкрементальная загрузка.
* **SQLite.** Взят ради нулевой инфраструктуры; весь слой хранения — обычный SQL в `db.py`, замена
  на Postgres сводится к замене фабрики соединений.
* **Пороги подобраны под этот датасет.** На реальных данных их надо калибровать по историческому
  распределению, а не брать из головы.
* **Нет обратной связи от аналитика.** Подтверждённые и ложные срабатывания никуда не пишутся,
  поэтому система не учится на своих ошибках.

## Что дальше

* Оконные признаки (7/30 дней) вместо агрегатов по всему периоду — чтобы ловить *изменение*
  поведения, а не абсолютные значения.
* Оркестрация регулярных запусков (Airflow / Prefect) и отчёт как артефакт джоба.
* Сравнение IsolationForest с LOF и One-Class SVM на одних и тех же признаках.
* Хранение истории срабатываний, чтобы считать метрики по подтверждениям аналитика.

## Лицензия

[MIT](LICENSE)
