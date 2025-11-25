# Примеры использования code-grapher

## Сценарий 1: Первый день в новом проекте

```bash
# Открыли новый Python проект авос-боты (как у вас)
cd ~/avos-order-bot

# Быстро индексируем
code-grapher index
# Output: Indexing completed in 0.06s: 210 nodes, 18 edges from 18 files

# Начинаем задавать вопросы
code-grapher query "как авторизуется пользователь"
# Результат: находит фильтр IsSubscribed в config.py, функции проверки в handlers

code-grapher query "что такое SessionManager"
# Результат: показывает класс SessionManager в data/session_manager.py
# с полной документацией инициализации БД

code-grapher query "как добавляется пользователь в аукцион"
# Результат: показывает on_increase_price_by_button в auction_dialog.py
# и get_auction_leaders_with_prices в repository.py

code-grapher query "где обрабатываются платежи"
# Результат: находит on_payment_screenshot_received и обработчики платежей

code-grapher query "broadcast to leaders"
# Результат: показывает get_broadcast_auction_leaders_data и связанные функции
```

**Результат:** За 5 минут понял 80% архитектуры проекта!

---

## Сценарий 2: Дебаг проблемы в production

```bash
# Ошибка: "Пользователь не может добавить ставку"
cd ~/avos-order-bot

# Спрашиваем о логике ставок
code-grapher query "bid placement logic"
# Находит: on_increase_price_by_button, place_bid, Bid model

code-grapher query "bid validation"
# Находит: функции проверки бида, минимальные значения

code-grapher query "user restrictions blocking"
# Находит: remove_user_from_system, cancel_bids, restrictions

# Быстро локализовали проблему - ошибка в remove_user_from_system!
```

---

## Сценарий 3: Code Review с Claude Desktop

```bash
# 1. Запустить MCP сервер
cd ~/avos-order-bot
code-grapher start

# 2. Добавить в claude_desktop_config.json:
cat >> ~/Library/Application\ Support/Claude/claude_desktop_config.json << 'EOF'
{
  "mcpServers": {
    "code-grapher": {
      "command": "code-grapher",
      "args": ["serve", "--project", "/Users/qrpeach/Documents/development/avos-projects/avos-order-bot"]
    }
  }
}
EOF

# 3. Открыть Claude Desktop
# 4. Спросить Claude:
#    "Can you review the authentication flow in this codebase?"
#    "Explain the auction dialog state machine"
#    "What are the potential race conditions in bid placement?"
#
# Claude сможет:
# - Найти код через search_code()
# - Показать полные определения через get_definition()
# - Найти caller/callee relationships через get_callers()/get_callees()
# - Анализировать граф зависимостей через get_related()
```

**Результат:** Профессиональный code review с LLM-поддержкой!

---

## Сценарий 4: Документирование устаревшего кода

```bash
# Архаичный проект без документации
cd ~/legacy-project
code-grapher index

# Вопросы для восстановления документации:
code-grapher query "main entry point"
code-grapher query "configuration and initialization"
code-grapher query "database layer"
code-grapher query "error handling and logging"
code-grapher query "external API integrations"

# Каждый поиск показывает релевантные функции + исходный код
# Используем это для создания документации
```

---

## Сценарий 5: Поиск багов по сигнатуре

```bash
# Баг: "Некорректная обработка пустых значений"
cd ~/problematic-project

code-grapher query "null value handling"
code-grapher query "empty list edge cases"
code-grapher query "None checking"
code-grapher query "validation and sanitization"

# Находим все места, где может быть проблема
# Score показывает релевантность к вашему вопросу
```

---

## Сценарий 6: Рефакторинг больших компонентов

```bash
# Нужно разбить большой файл на модули
cd ~/monolithic-project

# Понимаем текущую структуру
code-grapher query "SessionManager responsibilities"
code-grapher query "what does UserRepository do"
code-grapher query "dialog state management concerns"

# Видим граф зависимостей и понимаем:
# - Какие компоненты можно выделить
# - Какие зависимости нужно разорвать
# - Где возникнут циклические зависимости при рефакторе
```

---

## Сценарий 7: Онбординг нового разработчика

```bash
# Вы тиммейд, нужно быстро введите разработчика в курс дела

# Дайте ему команды:
code-grapher index
code-grapher query "project architecture overview"
code-grapher query "main data models"
code-grapher query "request handling flow"
code-grapher query "error handling strategy"

# За 30 минут он получит полное понимание проекта
# Безе необходимости садиться и писать документацию!
```

---

## Сценарий 8: Анализ производительности

```bash
# Слоум в production
cd ~/slow-project

code-grapher query "database queries"
# Найдет все database-related функции

code-grapher query "loop heavy computation"
# Найдет циклы и вычисления

code-grapher query "external API calls"
# Найдет сетевые операции

# Видим узкие места в коде через семантику!
```

---

## Сценарий 9: Безопасность и compliance

```bash
# Аудит кода на уязвимости
cd ~/webapp

code-grapher query "SQL injection vulnerability"
code-grapher query "authentication and authorization"
code-grapher query "password hashing and crypto"
code-grapher query "data validation input sanitization"
code-grapher query "CORS and security headers"

# Собираем все секьюрити-релевантные функции
# Проверяем их вручную или с Claude
```

---

## Сценарий 10: Анализ тестов

```bash
# Нужно понять, что тестируется
cd ~/tested-project

code-grapher query "test fixtures and setup"
code-grapher query "mocking and stubbing"
code-grapher query "integration tests"
code-grapher query "error cases and exceptions"

# Видим, какие части кода покрыты тестами
# Какие нужны новые тесты
```

---

## Примеры реальных запросов

### На English

```bash
code-grapher query "user authentication flow"
code-grapher query "database connection pooling"
code-grapher query "error handling and logging"
code-grapher query "async request processing"
code-grapher query "caching strategy"
code-grapher query "rate limiting and throttling"
code-grapher query "payment processing"
code-grapher query "webhook handling"
code-grapher query "permission checking"
code-grapher query "data serialization deserialization"
```

### На Русском

```bash
code-grapher query "авторизация и аутентификация"
code-grapher query "работа с базой данных"
code-grapher query "обработка ошибок"
code-grapher query "логирование событий"
code-grapher query "кэширование данных"
code-grapher query "асинхронные операции"
code-grapher query "валидация входных данных"
code-grapher query "ограничение частоты запросов"
code-grapher query "обработка платежей"
code-grapher query "отправка уведомлений"
```

### Смешанные (работают тоже!)

```bash
code-grapher query "SessionManager async database operations"
code-grapher query "user authorization permission checks"
code-grapher query "async payment processing webhook"
code-grapher query "database migration schema changes"
```

---

## Быстрый чек-лист для нового проекта

```bash
cd /path/to/project

# ✅ Индексировать
code-grapher index

# ✅ Архитектура
code-grapher query "architecture components"

# ✅ Инициализация
code-grapher query "initialization startup"

# ✅ Основные сущности
code-grapher query "main data models entities"

# ✅ API endpoints
code-grapher query "request handling routing"

# ✅ Обработка ошибок
code-grapher query "error handling exceptions"

# ✅ Зависимости
code-grapher query "external dependencies imports"

# ✅ Конфиг
code-grapher query "configuration settings"

# ✅ Тесты
code-grapher query "testing test fixtures"

# Готово! Понимаете проект на 80%
```

---

## Интеграция в CI/CD

```bash
#!/bin/bash
# .github/workflows/code-index.yml

- name: Index code for analysis
  run: |
    code-grapher index --project .
    # Опционально: загрузить индекс в артефакты
    tar czf code-index.tar.gz ~/.local/share/code-grapher/projects/*/

- name: Upload code index
  uses: actions/upload-artifact@v2
  with:
    name: code-index
    path: code-index.tar.gz
```

Теперь индекс доступен для всех PR reviews!

---

## Резюме

**code-grapher - это:**
- ✅ Быстрая индексация Python проектов (одна команда)
- ✅ Семантический поиск по коду (на любом языке)
- ✅ Понимание контекста и зависимостей
- ✅ Интеграция с Claude для AI-assisted analysis
- ✅ Идеален для онбординга, debuga, рефакторинга, аудита

**Начните прямо сейчас:**

```bash
cd ~/your-project
code-grapher index
code-grapher query "your question here"
```
