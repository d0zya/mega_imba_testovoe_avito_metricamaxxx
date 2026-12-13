"""Извлечение цены с Qwen2.5 и обученным LoRA-адаптером."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

ADAPTER = Path(__file__).resolve().parent / 'avito_qwen_best'
REVISION = '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
REFERENCE_SHA256 = '2750d7d5b6fa4662757c512404163a38e4a132a828d87e58d6eb6675d8e3b0f0'
FILTERED_SHA256 = '925dd75526f1752945c190a8f6abb5a328a6f3a53d6c63d853b843f88bc8c774'
INSTRUCTION = (
    'Найди максимальную цену, которую покупатель сам предложил, назвал бюджетом '
    'или счёл приемлемой. Для диапазона возьми верхнюю границу. '
    'Исключи цены продавца, скидки, доставку и доплату. '
    'Ответь только точной цитатой суммы из реплики покупателя. '
    'Сохрани пробелы, регистр, валюту и единицы. Если предложения нет, ответь NONE.'
)


def read_data(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not {'chat_id', 'vertical', 'payload'} <= set(reader.fieldnames or []):
            raise ValueError('Нужны столбцы chat_id, vertical, payload')
        rows = list(reader)
    ids = [row['chat_id'] for row in rows]
    if not ids or not all(ids) or len(set(ids)) != len(ids):
        raise ValueError('Проверьте пустые или повторяющиеся chat_id')
    return rows


def prompt(row, tok):
    chat = '\n'.join(('Продавец: ' if m['side'] else 'Покупатель: ') + m['text']
                     for m in json.loads(row['payload']))
    messages = [{'role': 'system', 'content': INSTRUCTION},
                {'role': 'user', 'content': row['vertical'] + '\n' + chat}]
    return tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                   return_dict=False)


def generate(rows):
    import torch
    from peft import PeftModel
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = torch.float32
    if device == 'cuda':
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f'Устройство {device}, тип весов {dtype}')
    name = json.loads((ADAPTER / 'adapter_config.json').read_text(encoding='utf-8'))['base_model_name_or_path']
    tok = AutoTokenizer.from_pretrained(ADAPTER, padding_side='left')
    base = AutoModelForCausalLM.from_pretrained(name, revision=REVISION, dtype=dtype).to(device)
    model = PeftModel.from_pretrained(base, str(ADAPTER)).eval()

    items = sorted(enumerate(prompt(r, tok) for r in rows), key=lambda x: len(x[1]))
    answers = [''] * len(items)
    i = 0
    with torch.inference_mode(), tqdm(total=len(items), desc='Диалоги') as bar:
        while i < len(items):
            # Сохраняем состав батчей из Kaggle. Длинные диалоги обрабатываем по одному.
            size = 8 if len(items[min(i + 7, len(items) - 1)][1]) <= 1024 else 1
            idx, ids = zip(*items[i:i + size])
            x = tok.pad({'input_ids': list(ids)}, return_tensors='pt').to(device)
            out = model.generate(**x, max_new_tokens=24, do_sample=False, use_cache=True,
                                 repetition_penalty=1.0, pad_token_id=tok.pad_token_id)
            texts = tok.batch_decode(out[:, x.input_ids.shape[1]:], skip_special_tokens=True,
                                     clean_up_tokenization_spaces=False)
            for j, text in zip(idx, texts):
                answers[j] = text.strip() or 'NONE'
            i += len(idx)
            bar.update(len(idx))
    return answers


def quote(price, payload):
    if price == 'NONE':
        return price
    messages = [m['text'] for m in json.loads(payload) if not m['side']]
    pattern = r'(?<!\d)' + re.escape(price) + r'(?!\d)'
    if any(re.search(pattern, text) for text in messages):
        return price
    # Восстанавливаем пробелы только при единственном варианте написания.
    loose = pattern.replace(r'\ ', ' +')
    hits = {m.group() for text in messages for m in re.finditer(loose, text)}
    return hits.pop() if len(hits) == 1 else 'NONE'


def report(rows, preds):
    scores = []
    for vertical in ('Goods', 'Realty', 'Services', 'Transport'):
        pairs = [(r['target'], p) for r, p in zip(rows, preds) if r['vertical'] == vertical]
        predicted = sum(p != 'NONE' for _, p in pairs)
        gold = sum(t != 'NONE' for t, _ in pairs)
        correct = sum(t == p and t != 'NONE' for t, p in pairs)
        f1 = 2 * correct / max(1, predicted + gold)
        scores.append(f1)
        print(f'{vertical:10} {f1:.4f}')
    print(f'Macro-F1   {sum(scores) / len(scores):.4f}')


def write_answer(path, rows, preds, filtered=False):
    if len(preds) != len(rows) or not all(p.strip() for p in preds):
        raise ValueError('На каждый диалог нужен один непустой ответ')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['chat_id', 'target_price'])
        writer.writerows((r['chat_id'], p) for r, p in zip(rows, preds))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f'{path} · {len(rows)} строк · SHA-256 {digest}')
    if len(rows) == 3349:
        reference = FILTERED_SHA256 if filtered else REFERENCE_SHA256
        print('Файл совпадает с контрольным' if digest == reference else
              'Внимание! Файл отличается от контрольного.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='test.csv или val.csv')
    parser.add_argument('-o', '--output', type=Path, help='Путь для сохранения CSV')
    parser.add_argument('--quote-filter', action='store_true', help='Дополнительная проверка цитат')
    args = parser.parse_args()
    rows = read_data(args.input)
    labeled = 'target' in rows[0]
    output = args.output or Path('val_predictions.csv' if labeled else 'answer.csv')
    if output.resolve() == args.input.resolve():
        parser.error('Пути входного и выходного файлов совпадают')
    raw = generate(rows)
    final = raw
    if args.quote_filter or labeled:
        final = [quote(p, r['payload']) for p, r in zip(raw, rows)]
    if labeled:
        print('Qwen')
        report(rows, raw)
        print('Qwen с проверкой цитат')
        report(rows, final)
    if args.quote_filter:
        print('Изменено ответов', sum(a != b for a, b in zip(raw, final)))
    write_answer(output, rows, final if args.quote_filter else raw, args.quote_filter)


if __name__ == '__main__':
    main()
