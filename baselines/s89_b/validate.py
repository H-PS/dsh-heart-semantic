"""Optional post-freeze JSON Schema and cross-reference checks (requires jsonschema)."""

import json

from jsonschema import Draft202012Validator

from link87.core import surface, valid_span

from .bench import runner
from .data import ROOT, load


def main():
    schema = json.loads((ROOT / 'contract.json').read_text(encoding='utf-8'))
    Draft202012Validator.check_schema(schema)
    outputs = Draft202012Validator(schema)
    inputs = Draft202012Validator(schema['$defs']['input'])
    count = 0
    for route in ('A', 'B'):
        model = runner(route)
        for split in ('train', 'dev', 'holdout'):
            for row in load(split):
                turns = row['turns']
                inputs.validate({'turns': turns})
                result = json.loads(json.dumps(model.run(turns)[0]))
                outputs.validate(result)
                for ref in result['entities']:
                    if surface(turns, ref['span']) != ref['text']:
                        raise ValueError('mention does not point to original text')
                seen = set()
                for event in result['events']:
                    if event['relation'] and tuple(event['relation']['target']) not in seen:
                        raise ValueError('missing or future relation target')
                    for span in event['roles'].values():
                        if not valid_span(turns, span) or span[0] > event['predicate'][0]:
                            raise ValueError('invalid or future role')
                    seen.add(tuple(event['predicate']))
                count += 1
    print(f'Validated {count} inputs/outputs and cross-references')


if __name__ == '__main__':
    main()
