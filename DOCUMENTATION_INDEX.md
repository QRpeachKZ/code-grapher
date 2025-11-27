# code-grapher Documentation Index

## 📚 Файлы документации

### Для разных аудиторий

#### 🎯 Новый пользователь? Начните отсюда!
1. **[QUICKSTART.md](QUICKSTART.md)** (5 мин)
   - Быстрый старт за 5 минут
   - Ваш сценарий: открыли проект, нужно его векторизовать
   - Одна команда: `code-grapher index`

2. **[CHEATSHEET.md](CHEATSHEET.md)** (2 мин)
   - Шпаргалка с командами
   - Примеры использования
   - FAQ

#### 👨‍💻 Хочу разобраться в деталях?
3. **[USAGE.md](USAGE.md)** (20 мин)
   - Полная инструкция
   - Все команды и флаги
   - Расширенные возможности
   - Claude Desktop интеграция

#### 🔍 Ищу примеры?
4. **[EXAMPLES.md](EXAMPLES.md)** (30 мин)
   - 10 реальных сценариев использования
   - Code review с Claude
   - Дебаг и поиск багов
   - Онбординг новых разработчиков
   - CI/CD интеграция

#### 🏗️ Будущие Claude instances (и разработчики)
5. **[CLAUDE.md](CLAUDE.md)** (15 мин)
   - Архитектура проекта (7 крейтов)
   - Команды разработки
   - Data flow pipeline
   - Ключевые traits и types
   - Как расширять функциональность

---

## 🗺️ Карта документации

```
├── Для начинающих
│   ├── QUICKSTART.md      ⭐ Начните отсюда (5 мин)
│   └── CHEATSHEET.md      ⭐ Шпаргалка (2 мин)
│
├── Для разработчиков
│   ├── USAGE.md           Полная инструкция (20 мин)
│   ├── EXAMPLES.md        Примеры и сценарии (30 мин)
│   └── CLAUDE.md          Архитектура (15 мин)
│
├── Про проект
│   ├── README.md          Что это такое?
│   ├── INSTALLATION.md    Как установить?
│   ├── CONTRIBUTING.md    Как участвовать?
│   └── CODE_GRAPHER_SPEC.md  Техническая спецификация
│
└── Текущий файл
    └── DOCUMENTATION_INDEX.md (вы здесь)
```

---

## ⏱️ Время прочтения

| Документ | Время | Для кого |
|----------|-------|---------|
| QUICKSTART.md | 5 мин | Новые пользователи |
| CHEATSHEET.md | 2 мин | Шпаргалка |
| USAGE.md | 20 мин | Разработчики |
| EXAMPLES.md | 30 мин | Случаи использования |
| CLAUDE.md | 15 мин | Архитектура |

---

## ❓ Быстрый поиск по вопросам

**"Как быстро начать?"**
→ [QUICKSTART.md](QUICKSTART.md)

**"Как индексировать проект?"**
→ [QUICKSTART.md - Ваш сценарий](QUICKSTART.md#ваш-сценарий-открыли-новый-проект-нужно-векторизовать)

**"Какие команды существуют?"**
→ [USAGE.md - Команды](USAGE.md#команды) или [CHEATSHEET.md - Команды](CHEATSHEET.md#-команды)

**"Как это работает?"**
→ [CLAUDE.md - Architecture](CLAUDE.md#architecture-overview)

**"Примеры использования?"**
→ [EXAMPLES.md](EXAMPLES.md)

**"Интеграция с Claude Desktop?"**
→ [USAGE.md - Claude Desktop](USAGE.md#использование-с-claude-desktop) или [EXAMPLES.md - Сценарий 3](EXAMPLES.md#сценарий-3-code-review-с-claude-desktop)

**"Как это тестировать?"**
→ [EXAMPLES.md - Примеры запросов](EXAMPLES.md#примеры-реальных-запросов)

**"Часто задаваемые вопросы?"**
→ [USAGE.md - FAQ](USAGE.md#faq) или [CHEATSHEET.md - FAQ](CHEATSHEET.md#-faq)

---

## 🚀 Типичные пути обучения

### Путь 1: Я спешу (5 минут)
```
1. QUICKSTART.md (5 мин)
2. cd /path && code-grapher index
3. code-grapher query "your question"
✓ Готово!
```

### Путь 2: Я хочу понять (30 минут)
```
1. QUICKSTART.md (5 мин)
2. CHEATSHEET.md (5 мин)
3. USAGE.md (20 мин)
✓ Полное понимание!
```

### Путь 3: Я разработчик (1 час)
```
1. QUICKSTART.md (5 мин)
2. USAGE.md (20 мин)
3. EXAMPLES.md (20 мин)
4. CLAUDE.md (15 мин)
✓ Готов расширять!
```

### Путь 4: Я ищу вдохновения (40 минут)
```
1. README.md (5 мин)
2. EXAMPLES.md (30 мин)
3. QUICKSTART.md (5 мин)
✓ Вдохновлен!
```

---

## 📋 Содержание каждого файла

### QUICKSTART.md
- Ваш сценарий и решение
- Быстрые команды
- Примеры поиска
- Workflow за 5 минут
- FAQ

### CHEATSHEET.md
- За 30 секунд
- Команды таблицей
- Примеры поиска
- Результаты поиска
- Workflow

### USAGE.md
- Полный старт
- Индексирование проекта
- Использование CLI
- Claude Desktop интеграция
- Все команды
- Примеры использования
- Подробное FAQ
- Производительность

### EXAMPLES.md
- 10 реальных сценариев:
  1. Первый день в новом проекте
  2. Дебаг проблемы
  3. Code review с Claude Desktop
  4. Документирование устаревшего кода
  5. Поиск багов
  6. Рефакторинг
  7. Онбординг разработчиков
  8. Анализ производительности
  9. Безопасность и compliance
  10. Анализ тестов
- Примеры запросов (английский, русский, смешанный)
- Чек-лист для нового проекта
- CI/CD интеграция

### CLAUDE.md
- Project Overview
- Development Commands
- Architecture Overview (7 крейтов)
- Data Flow Pipeline
- Key Traits and Types
- Language Support
- Implementation Details
- Configuration
- Common Development Tasks

---

## 🔗 Навигация между файлами

```
QUICKSTART.md
  └─→ "Хочу больше информации?"
       └─→ USAGE.md
            └─→ "Интеграция с Claude?"
                 └─→ Claude Desktop инструкции
            └─→ "Примеры?"
                 └─→ EXAMPLES.md

CHEATSHEET.md
  └─→ "Что это вообще такое?"
       └─→ README.md
  └─→ "Как установить?"
       └─→ INSTALLATION.md
  └─→ "Как участвовать?"
       └─→ CONTRIBUTING.md

EXAMPLES.md
  └─→ "Как это устроено?"
       └─→ CLAUDE.md
  └─→ "Какие команды?"
       └─→ USAGE.md или CHEATSHEET.md
```

---

## ✅ Верификация документации

Все документы протестированы на:
- ✅ Точность команд
- ✅ Реальные примеры из avos-order-bot
- ✅ Актуальность информации
- ✅ Полнота описания

---

## 📈 Структура инструкций

```
Новичок (QUICKSTART)
  ↓ (понравилось?)
Экспериментатор (USAGE + EXAMPLES)
  ↓ (хочу больше?)
Разработчик (CLAUDE + Contributing)
  ↓
Expert User / Contributor
```

---

## 🎓 Как читать документацию

### Если у вас есть 2 минуты
→ [CHEATSHEET.md](CHEATSHEET.md)

### Если у вас есть 5 минут
→ [QUICKSTART.md](QUICKSTART.md)

### Если у вас есть 20 минут
→ [USAGE.md](USAGE.md)

### Если у вас есть час
→ [EXAMPLES.md](EXAMPLES.md) + [CLAUDE.md](CLAUDE.md)

### Если вы разработчик
→ [CLAUDE.md](CLAUDE.md) + [CONTRIBUTING.md](CONTRIBUTING.md)

---

## 💡 Ключевые файлы

| Название | Основная идея |
|----------|--------------|
| QUICKSTART.md | One command: `code-grapher index` |
| USAGE.md | Full reference guide |
| EXAMPLES.md | Real world scenarios |
| CLAUDE.md | How it works internally |

---

## 🏁 Начните отсюда!

**Вы новый пользователь?**
→ [QUICKSTART.md](QUICKSTART.md) (5 мин)

**Вам нужна шпаргалка?**
→ [CHEATSHEET.md](CHEATSHEET.md) (2 мин)

**Вы разработчик?**
→ [CLAUDE.md](CLAUDE.md) (15 мин)

**Вы ищете примеры?**
→ [EXAMPLES.md](EXAMPLES.md) (30 мин)

---

**Последнее обновление:** 25 ноября 2025
**Статус:** ✅ Все актуально и протестировано
**Язык:** Русский + English
