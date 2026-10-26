# Пошаговая инструкция для Windows

Все команды вводятся в **cmd** (командной строке). Этот файл — просто шпаргалка:
читаешь его и по очереди копируешь команды из серых блоков в cmd.
Строки, начинающиеся с `::`, — комментарии, их вводить не нужно.

## 0. Как открыть cmd сразу в папке проекта

Открой папку проекта в Проводнике → кликни в адресную строку сверху → сотри путь,
напиши `cmd` → Enter. Откроется командная строка, уже находящаяся в этой папке.

## 1. Установить Git (один раз)

1. Скачать установщик: https://git-scm.com/download/win, установить, везде «Next».
2. Закрыть и заново открыть cmd, проверить:

```bat
git --version
python --version
```

3. Представиться Git (имя и почта как на GitHub):

```bat
git config --global user.name "Фамилия И.О."
git config --global user.email "почта@example.com"
```

## 2. Создать репозиторий на GitHub

github.com → **New repository** → имя `edu-clustering-mlops` → **без** README, .gitignore
и лицензии (они уже есть) → **Create repository** → скопировать ссылку вида
`https://github.com/<логин>/edu-clustering-mlops.git`.

## 3. Распаковать проект и создать окружение

Распаковать архив `edu-clustering-mlops.zip` в `C:\Projects`. Должна получиться папка
`C:\Projects\edu-clustering-mlops`, в которой сразу лежат `run.py` и `params.yaml`
(без двойной вложенности `edu-clustering-mlops\edu-clustering-mlops`).

```bat
cd C:\Projects\edu-clustering-mlops
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip freeze > requirements.lock.txt
```

После `activate` в начале строки появится `(.venv)`. Активировать окружение нужно
каждый раз в новом окне cmd.

> Если в PowerShell ошибка «выполнение сценариев отключено» — используй cmd.

## 4. Запустить пайплайн

Датасет вручную качать **не нужно**: скрипт сам скачает данные из API Всемирного банка
(нужен интернет, 1–3 минуты).

```bat
:: всё сразу: скачивание → панель → разбиение → EDA → проверка порций
python run.py all

:: или по шагам
python run.py download
python run.py panel
python run.py split
python run.py eda
python run.py check --batch data/incoming/batch_01.csv
```

Результаты:
- `data/raw/*.csv` — скачанные данные, `data/raw_manifest.json` — их описание;
- `data/processed/base.csv`, `data/incoming/batch_0*.csv` — разбиение;
- `reports/figures/*.png` — графики для отчёта;
- `reports/eda_summary.md` — все числа для отчёта;
- `reports/quality/*.json` — отчёты проверки порций.

Если `download` падает с ошибкой сети — пришли скриншот, есть запасной вариант.

## 5. Залить в GitHub

```bat
git init
git add .
git commit -m "ПР2: скачивание данных, панель, разбиение по годам, EDA, проверка качества"
git branch -M main
git remote add origin https://github.com/<логин>/edu-clustering-mlops.git
git push -u origin main
```

При первом `push` откроется окно входа в GitHub — войти.

Как это работает:
- `git add .` — отметить все новые и изменённые файлы (кроме перечисленных в `.gitignore`) для сохранения;
- `git commit -m "..."` — сохранить снимок проекта с подписью (пока только у тебя на компьютере);
- `git push` — отправить новые снимки на GitHub.

Перед `add` полезно выполнить `git status` — покажет, что будет добавлено.
Данные здесь небольшие (единицы мегабайт), поэтому `data/raw` хранится прямо в Git.

Дальше после каждого изменения:

```bat
git add .
git commit -m "что изменилось"
git push
```

Сделать репозиторий закрытым: GitHub → репозиторий → **Settings** → внизу **Danger Zone** →
**Change visibility** → **Make private**. Чтобы преподаватель видел закрытый репозиторий:
**Settings → Collaborators → Add people** → его логин.

## 6. Проверка воспроизводимости (для отчёта)

```bat
certutil -hashfile data\processed\base.csv MD5
python run.py split
certutil -hashfile data\processed\base.csv MD5
```

Обе контрольные суммы должны совпасть.

## 7. Что прислать для заполнения отчёта

Из папки проекта:
1. `reports\eda_summary.md`
2. `data\raw_manifest.json`
3. `data\incoming\split_summary.json`
4. `reports\quality\batch_01_report.json` … `batch_04_report.json`
5. графики `reports\figures\fig01…fig08` — их можно вставить в отчёт самому или прислать
