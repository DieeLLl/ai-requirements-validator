# Внешние ТЗ для проверки обобщения

Документы чужие и в репозиторий не кладутся — только ссылки (публичные Google Docs, экспорт в PDF).

| Файл | Документ | Ссылка | Эталон |
| :--- | :--- | :--- | :--- |
| `tz_planirovshik.pdf` | ТЗ на мобильное приложение для планирования задач (студенческий проект) | https://docs.google.com/document/d/1ArDTNuUSzxcL4kkRzIAt9Y5ICuCIZndqrfus4OYQk6I/export?format=pdf | `eval/golden/ext_planirovshik.json` (22 дефекта) |
| `tz_api_zakazy.pdf` | ТЗ на сервис поиска мастеров с REST API | https://docs.google.com/document/d/17KkFSlHtm5gBJ3f6Is4JG7e8z4Sd5vjH/export?format=pdf | нет (оценка выборкой) |

```bash
curl -L -o tz_planirovshik.pdf "<ссылка>"
python main.py tz_planirovshik.pdf out/planirovshik.md
python eval/score.py out/planirovshik.json eval/golden/ext_planirovshik.json
```
