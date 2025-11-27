# code-grapher - Шпаргалка

## ⚡ За 30 секунд

```bash
cd /path/to/project
code-grapher index
code-grapher query "your question"
```

Done! Семантический поиск по коду работает.

---

## 📋 Команды

| Команда | Что делает |
|---------|-----------|
| `code-grapher index` | Индексирует проект (создает индекс) |
| `code-grapher index --force` | Переиндексирует (игнорирует кеш) |
| `code-grapher query "text"` | Поиск по коду |
| `code-grapher serve` | MCP сервер для Claude |
| `code-grapher start` | Индекс + сервер |

---

## 🔍 Примеры поиска

```bash
# Техничные
code-grapher query "authentication"
code-grapher query "database connection"
code-grapher query "error handling"
code-grapher query "async operations"

# На русском
code-grapher query "авторизация"
code-grapher query "базе данных"
code-grapher query "обработка ошибок"

# Смешанные
code-grapher query "user auth database"
```

---

## 🎯 Результаты поиска

Каждый результат показывает:
- Имя функции/класса
- Файл и строка
- Оценка релевантности (0-1)
- **Полный исходный код**

---

## 💾 Где хранится индекс

```
~/.local/share/code-grapher/projects/{hash}/
├── vectors.json         ← эмбеддинги (2.7 MB)
├── graph.msgpack        ← граф зависимостей (272 KB)
├── metadata.json        ← информация
└── file_hashes.json     ← для инкрементального обновления
```

---

## 🚀 С Claude Desktop

Добавьте в `~/Library/Application Support/Claude/claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "code-grapher": {
      "command": "code-grapher",
      "args": ["serve", "--project", "/path/to/project"]
    }
  }
}
```

Теперь Claude может анализировать ваш код!

---

## ❓ FAQ

**Q: Нужно переиндексировать каждый раз?**
```
A: Нет, индекс сохраняется. Но если код изменился:
   code-grapher index  (автоматически обновит)
```

**Q: Сколько времени?**
```
A: 18 файлов → 0.06 сек
   50 файлов → 0.2 сек
   200 файлов → 0.5 сек
```

**Q: Какие языки?**
```
A: Сейчас Python. Скоро: TypeScript, JavaScript, Rust
```

**Q: Как удалить индекс?**
```
A: Просто переиндексируйте:
   code-grapher index --force
```

---

## 🎓 Workflow

```bash
# День 1: изучение проекта
code-grapher index
code-grapher query "how does authentication work"
code-grapher query "database layer"

# День 2: code review с Claude
code-grapher start
# Открыть Claude Desktop

# День 3+: быстрые вопросы
code-grapher query "error handling"
code-grapher query "payment processing"
```

---

## ✅ Типичный день

```bash
# 1️⃣ Открыли новый проект
cd ~/new-project

# 2️⃣ Индексируем (30 сек)
code-grapher index

# 3️⃣ Учимся о коде (5 мин)
code-grapher query "what is the main data model"
code-grapher query "how is authentication handled"
code-grapher query "error handling strategy"

# 4️⃣ Углубленное изучение (запускаем MCP)
code-grapher start  # держим открытым

# 5️⃣ Открываем Claude Desktop
# Теперь Claude видит весь ваш код!
```

---

## 🔥 Мощные запросы

```bash
# Архитектура
code-grapher query "main components and their responsibilities"
code-grapher query "data flow through the system"

# Безопасность
code-grapher query "authentication and authorization"
code-grapher query "input validation and sanitization"

# Производительность
code-grapher query "database queries and optimization"
code-grapher query "caching strategy"

# Надежность
code-grapher query "error handling and recovery"
code-grapher query "logging and monitoring"
```

---

## 🎭 Реальные примеры (avos-order-bot)

```bash
# Вопрос: как авторизуется пользователь?
code-grapher query "user authorization"
# Результат: IsSubscribed фильтр, remove_user_from_system(), handlers

# Вопрос: как работает аукцион?
code-grapher query "auction dialog state"
# Результат: AuctionDialog, on_increase_price_by_button(), диалоговая система

# Вопрос: где БД?
code-grapher query "session manager database"
# Результат: SessionManager класс, engine инициализация, async sessions

# Вопрос: как отправляют сообщения лидерам?
code-grapher query "broadcast auction leaders"
# Результат: get_broadcast_auction_leaders_data(), admin dialogs
```

---

## 📊 Результаты: avos-order-bot

```
Размер:       18 файлов Python
Индексирован: 210 узлов кода + 18 связей
Время:        0.06 секунд
Размер индекса: 2.9 MB (vectors.json)
```

---

## 🚀 Начните прямо сейчас

```bash
# Копируем бинарь
cp target/release/code-grapher ~/.local/bin/

# Индексируем проект
cd ~/your-project
code-grapher index

# Спрашиваем о коде
code-grapher query "your question here"
```

Наслаждайтесь семантическим поиском! 🎉
