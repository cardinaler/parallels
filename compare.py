#!/usr/bin/env python3
"""Максимум-норма разности двух сеточных решений."""

import argparse
import math
from itertools import zip_longest


def read_rows(stream):
    width = None
    for i, line in enumerate(stream, 1):
        fields = line.split()
        if not fields:
            raise ValueError("{}: пустая строка {}".format(stream.name, i))
        if width is None:
            width = len(fields)
        if len(fields) != width:
            raise ValueError("{}: в строке {} ожидалось {} значений, получено {}"
                             .format(stream.name, i, width, len(fields)))
        try:
            row = list(map(float, fields))
        except ValueError:
            raise ValueError("{}: некорректное число в строке {}".format(stream.name, i))
        if not all(map(math.isfinite, row)):
            raise ValueError("{}: NaN или бесконечность в строке {}".format(stream.name, i))
        yield row
    if width is None:
        raise ValueError("{}: файл пуст".format(stream.name))


def max_norm(reference, solution, grid=None):
    maximum = 0.0
    # В памяти находятся только текущие строки двух матриц.
    pairs = zip_longest(read_rows(reference), read_rows(solution))
    for i, (left, right) in enumerate(pairs, 1):
        if left is None or right is None:
            raise ValueError("Число строк в файлах различается")
        if len(left) != len(right):
            raise ValueError("Число столбцов в файлах различается")
        maximum = max(maximum, max(abs(a - b) for a, b in zip(left, right)))
    if grid is not None:
        m, n = grid
        if (i, len(left)) != (m - 1, n - 1):
            raise ValueError("Ожидалась матрица {} × {}, получена {} × {}"
                             .format(m - 1, n - 1, i, len(left)))
    return maximum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", help="файл последовательного решения")
    parser.add_argument("solution", help="файл проверяемого решения")
    parser.add_argument("--grid", nargs=2, type=int, metavar=("M", "N"),
                        help="проверить размер матриц внутренних узлов (M-1) × (N-1)")
    args = parser.parse_args()
    try:
        with open(args.reference, encoding="utf-8") as ref, open(args.solution, encoding="utf-8") as sol:
            error = max_norm(ref, sol, args.grid)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print("Максимум-норма разности = {:.6e}".format(error))


if __name__ == "__main__":
    main()
