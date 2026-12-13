---
base_model: Qwen/Qwen2.5-1.5B-Instruct
library_name: peft
pipeline_tag: text-generation
tags:
- lora
- transformers
---

# Адаптер для извлечения цены

В этой папке лежат веса LoRA, конфигурация адаптера и токенизатор с шаблоном диалога.
Базовую модель Qwen2.5-1.5B-Instruct загружает [predict.py](../predict.py).
Адаптер обучался одну эпоху для слоёв `q_proj` и `v_proj` с рангом 8 и α = 16.

[Запуск и проверка качества](../README.md)
