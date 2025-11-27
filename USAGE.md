# Инструкция по использованию code-grapher

## Быстрый старт

### 1. Установка

Если ещё не установлены модели:
```bash
# Модели скачиваются автоматически при первом использовании
# Расположение: ~/.local/share/code-grapher/models/bge-small-en-v1.5/
```

Если уже скомпилировали из исходников:
```bash
cp target/release/code-grapher ~/.local/bin/
```

### 2. Векторизация проекта (сценарий)

```bash
# Шаг 1: Откройте директорию вашего проекта
cd /path/to/your/project

# Шаг 2: Запустите индексирование (одна команда!)
code-grapher index

# Шаг 3: Готово! Индекс сохранен
# Индекс хранится в: ~/.local/share/code-grapher/projects/{hash}/
```

**Что происходит при `code-grapher index`:**
1. Сканирует все Python файлы в проекте
2. Парсит код с помощью tree-sitter
3. Генерирует эмбеддинги через ONNX Runtime (BGE small model)
4. Сохраняет на диск:
   - `vectors.json` - векторные эмбеддинги
   - `graph.msgpack` - граф зависимостей
   - `metadata.json` - информация о проекте
   - `file_hashes.json` - для инкрементального переиндексирования

### 3. Использование CLI

#### Быстрый поиск (из директории проекта)
```bash
cd /path/to/your/project

# Поиск на естественном языке
code-grapher query "как добавляется пользователь"
code-grapher query "database models"
code-grapher query "authentication logic"
```

**Результаты включают:**
- Название функции/класса
- Файл и строка кода
- Оценка релевантности (0-1)
- Полный исходный код

#### Полный цикл: индекс + сервер
```bash
cd /path/to/your/project

# Команда one-shot: индексирует и запускает MCP сервер
code-grapher start
```

### 4. Использование с Claude Desktop

Добавьте в `~/Library/Application Support/Claude/claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "code-grapher": {
      "command": "code-grapher",
      "args": ["serve", "--project", "/path/to/your/project"]
    }
  }
}
```

Теперь Claude может:
- Искать код семантически: `search_code("user authorization")`
- Получить определение: `get_definition("SessionManager")`
- Найти вызывающие функции: `get_callers("create_user")`
- Найти вызываемые функции: `get_callees("process_bid")`
- Получить граф зависимостей: `get_related("UserRepository")`

## Команды

```bash
# Индексирование текущего проекта
code-grapher index

# Индексирование конкретного проекта
code-grapher index --project /path/to/project

# Принудительное переиндексирование (игнорирует кеш)
code-grapher index --force

# Быстрый поиск без запуска сервера
code-grapher query "ваш запрос"

# Запуск MCP сервера (stdio - по умолчанию)
code-grapher serve --project /path/to/project

# Запуск HTTP сервера (для интеграции с другими инструментами)
code-grapher serve --transport http --port 3000

# Индекс + запуск сервера (one-shot)
code-grapher start --project /path/to/project
```

## Примеры использования

### Сценарий 1: Быстрое изучение нового проекта

```bash
# 1. Перейти в проект
cd ~/new-project

# 2. Индексировать
code-grapher index
# Output: "Indexing completed in 0.23s: 450 nodes, 128 edges from 32 files"

# 3. Задать вопросы о коде
code-grapher query "how are users authenticated"
code-grapher query "где обрабатываются платежи"
code-grapher query "database schema initialization"
```

### Сценарий 2: Долгоживущий анализ с Claude

```bash
# Запустить сервер и держать открытым
code-grapher start --project ~/my-project

# Теперь Claude может анализировать код в real-time через MCP
```

### Сценарий 3: Переиндексирование после изменений

```bash
cd ~/my-project

# Автоматически обнаружит изменённые файлы и обновит индекс
code-grapher index

# Или принудительно
code-grapher index --force
```

## FAQ

**Q: Где хранятся индексы?**
```
A: ~/.local/share/code-grapher/projects/{project_hash}/
   Содержит: vectors.json, graph.msgpack, metadata.json, file_hashes.json
```

**Q: Как удалить индекс проекта?**
```bash
# Индекс удаляется вместе с директорией проекта в ~/.local/share/code-grapher/
# Переиндексирование создаст новый индекс
code-grapher index --force
```

**Q: Какие языки поддерживаются?**
```
A: Сейчас: Python (MVP)
   Планируется: TypeScript/JavaScript, Rust
```

**Q: Сколько времени занимает индексирование?**
```
A: Зависит от размера проекта:
   - 18 файлов (~450 узлов): 0.06 сек
   - 100 файлов (~2000 узлов): ~0.2-0.5 сек
```

**Q: Можно ли индексировать с зависимостями (site-packages)?**
```bash
A: Да, используй флаг:
   code-grapher index --include-deps
```

**Q: Как работает инкрементальное индексирование?**
```
A: code-grapher сравнивает SHA256 хеши файлов.
   Если файл не изменился → пропускается.
   Использует --force для полного переиндексирования.
```

## Типичный workflow

```bash
# День 1: Изучение нового проекта
cd ~/company-new-project
code-grapher index
code-grapher query "authentication flow"
code-grapher query "database models"

# День 2: Более глубокий анализ с Claude
code-grapher start  # Запустить MCP сервер
# Открыть Claude Desktop → код-графером включен в контекст

# День 3: Код изменился, переиндексировать
code-grapher index  # Автоматически обновит только изменённые файлы

# Дальше: быстрые вопросы о коде
code-grapher query "как обрабатываются ошибки в платежах"
```

## Производительность

| Размер проекта | Файлы | Узлы | Время индекса |
|---|---|---|---|
| Маленький | ~18 | ~210 | 0.06 сек |
| Средний | ~50 | ~600 | 0.15 сек |
| Большой | ~200 | ~2500 | 0.5 сек |

## Размер хранилища

```
models/bge-small-en-v1.5/: ~127 MB (скачивается один раз)
vectors.json (1 проект): ~2-12 MB
graph.msgpack: ~0.2-1 MB
metadata.json: <1 KB
```

---

**Вывод:** code-grapher - это простой инструмент из одной команды для семантического индексирования Python проектов. Используйте CLI для быстрого поиска, или MCP для глубокой интеграции с Claude.
