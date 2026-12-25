"""La entrada compacta de entrenar_rapido.py tiene que equivaler a la de fen.py."""

import random
import unittest

import chess
import numpy as np

import entrenar_rapido as er
from fen import codificar, espejo


def completa(X):
    Z = np.zeros((len(X), 774), dtype=int)
    for i, fila in enumerate(X):
        Z[i, fila] = 1
    return Z[:, :773]


class TestEntradaCompacta(unittest.TestCase):
    def test_igual_que_codificar_y_espejo(self):
        rng, fens = random.Random(3), []
        for _ in range(20):
            b = chess.Board()
            while not b.is_game_over() and b.ply() < 120:
                b.push(rng.choice(list(b.legal_moves)))
                fens.append(b.fen())
        X = np.array([er.activas(f) for f in fens], dtype=np.int16)
        self.assertTrue((completa(X) == np.array([codificar(f) for f in fens])).all())
        self.assertTrue((completa(er.girar(X)) == np.array([codificar(espejo(f)) for f in fens])).all())


if __name__ == "__main__":
    unittest.main()
