# code-grapher - Быстрая инструкция

## Ваш сценарий: Открыли новый проект, нужно векторизовать

```bash
# 1️⃣ Перейти в директорию проекта
cd /path/to/your/project

# 2️⃣ Одна команда - индексирование!
code-grapher index

# 3️⃣ Готово! Можно задавать вопросы
code-grapher query "как авторизуется пользователь"
```

**Это все! Больше ничего не нужно.**

---

## Что происходит после `code-grapher index`?

1. ✅ Сканирует все `.py` файлы
2. ✅ Парсит код и извлекает функции/классы/модули
3. ✅ Генерирует векторные эмбеддинги (384-размерные)
4. ✅ Строит граф зависимостей между компонентами
5. ✅ Сохраняет индекс на диск (`~/.local/share/code-grapher/projects/...`)

---

## CLI - быстрые команды

```bash
# Индексирование (из директории проекта)
code-grapher index

# Поиск по коду (из директории проекта)
code-grapher query "authentication"
code-grapher query "database connection"
code-grapher query "пользователь в аукционе"

# Индекс + запуск MCP сервера
code-grapher start

# Запуск только сервера (для Claude Desktop)
code-grapher serve
```

---

## Примеры поисков

```bash
# Поиск на английском
code-grapher query "how users are authenticated"
code-grapher query "database initialization"
code-grapher query "error handling"

# Поиск на русском
code-grapher query "авторизация пользователя"
code-grapher query "инициализация базы данных"
code-grapher query "обработка ошибок"

# Смешанный поиск
code-grapher query "SessionManager database async"
```

---

## Интеграция с Claude Desktop

1. Добавьте в `~/Library/Application Support/Claude/claude_desktop_config.json`:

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

2. Перезагрузите Claude Desktop
3. Теперь Claude видит ваш код и может:
   - Искать функции/классы семантически
   - Показывать определения
   - Находить связанные компоненты
   - Анализировать граф зависимостей

---

## Часто задаваемые вопросы

**Q: Нужно ли запускать индексирование каждый раз?**
```
A: Нет. Индекс сохраняется. Переиндексируйте только если код изменился.
   code-grapher автоматически обнаружит изменения.
```

**Q: Сколько времени занимает индексирование?**
```
A: Зависит от размера проекта:
   - 18 файлов: 0.06 сек
   - 50 файлов: 0.2 сек
   - 200 файлов: 0.5-1 сек
```

**Q: Где хранится индекс?**
```
A: ~/.local/share/code-grapher/projects/{project_hash}/
   Файлы: vectors.json, graph.msgpack, metadata.json
```

**Q: Можно ли удалить индекс?**
```bash
# Просто переиндексируйте:
code-grapher index --force
```

**Q: Какие языки поддерживаются?**
```
A: Сейчас: Python
   Скоро: TypeScript/JavaScript, Rust
```

---

## Workflow за 5 минут

```bash
# 1. Перейти в проект
cd ~/my-new-project

# 2. Индексировать (30 секунд)
code-grapher index

# 3. Задать вопросы
code-grapher query "как создается пользователь"
code-grapher query "database schema"
code-grapher query "error handling in payments"

# 4. (Опционально) Запустить MCP сервер для Claude
code-grapher start
```

---

## Команды по категориям

**Индексирование:**
```bash
code-grapher index                              # текущий проект
code-grapher index --project /path/to/proj      # конкретный проект
code-grapher index --force                      # полное переиндексирование
```

**Поиск:**
```bash
code-grapher query "ваш запрос"                # семантический поиск
```

**Интеграция:**
```bash
code-grapher serve                              # MCP сервер (stdio)
code-grapher serve --transport http --port 3000 # MCP сервер (HTTP)
code-grapher start                              # индекс + сервер
```

---

## Итог

**Ваш workflow:**

```bash
cd /path/to/new/project
code-grapher index
code-grapher query "any question about code"
```

**С Claude Desktop:**

```bash
cd /path/to/project
code-grapher start  # держите открытым
# Открыть Claude Desktop и анализировать код!
```

That's it! Enjoy semantic code understanding! 🚀
