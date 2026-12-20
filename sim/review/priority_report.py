"""Report onset and pitch separately. Group comparable conditions before calling."""
import json
from pathlib import Path
from statistics import median

PRIMARY = (2, 3, 4, 5, 6, 8)


def report(keys, rows):
    pairs = list(zip(keys, rows, strict=True))
    result = {}
    for i in PRIMARY:
        trials = [row for k, row in pairs if k[0] == i]
        times = [t for t, _ in trials if t is not None]
        result[i] = dict(n=len(trials), stable=len(times),
                         median_ms=median(times) if times else None,
                         pitch30=sum(c is not None and abs(c) <= 30 for _, c in trials))
    return result


if __name__ == '__main__':
    for file, names in [('r23_hold.json', ['R16E', 'R22A','A','B','C']),
                        ('r23d_hold.json', ['D'])]:
        data = json.loads(Path(__file__).with_name(file).read_text())
        for name in names:
            keys, rows = data['keys'], data[name]
            normal = report(keys[:42], rows[:42])
            high = report(keys[42:], rows[42:])
            changed = [[None, None] if k[0] == 7 else r for k,r in zip(keys,rows)]
            assert normal == report(keys[:42], changed[:42])
            assert high == report(keys[42:], changed[42:])
            print(name, normal, 'high C', high[8])
