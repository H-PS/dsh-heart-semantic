"""JSONL stream, one complete dialogue per line. No changes to source text."""

import argparse
import json
import sys
from contextlib import nullcontext
from pathlib import Path

from .engine import Engine
from .ranker import MODELS, Ranker


def check_input(row):
    if not isinstance(row, dict) or not isinstance(row.get('turns'), list) or not row['turns']:
        raise ValueError('nonempty turns required')
    for item in row['turns']:
        if not isinstance(item, dict) or any(not isinstance(item.get(field), str) or not item[field].strip()
                                             for field in ('speaker', 'text')):
            raise ValueError('speaker and text must be nonempty strings')
        item['text'].encode('utf-16-le', 'strict')
    return row['turns']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input')
    parser.add_argument('--output')
    selected = Path(__file__).with_name('selected.txt')
    parser.add_argument('--route', choices=['A', 'B'], default=selected.read_text().strip() if selected.exists() else 'A')
    parser.add_argument('--model', default=MODELS / 'B.json')
    args = parser.parse_args()
    engine = Engine(Ranker.load(args.model) if args.route == 'B' else None)
    source = open(args.input, encoding='utf-8') if args.input else nullcontext(sys.stdin)
    target = open(args.output, 'x', encoding='utf-8') if args.output else nullcontext(sys.stdout)
    with source as rows, target as output:
        for line_number, line in enumerate(rows, 1):
            try:
                result, _ = engine.run(check_input(json.loads(line)))
            except ValueError as error:
                raise ValueError(f'line {line_number}: {error}') from error
            print(json.dumps(result, ensure_ascii=False), file=output)


if __name__ == '__main__':
    main()
