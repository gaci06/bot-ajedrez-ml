"""Usa la búsqueda en C de rapido.c con la red de siempre. Misma forma que el buscador de reloj.py."""

import ctypes
import math
from pathlib import Path

import chess
import numpy as np

ESCALA, MATE, FACTOR = 270.0, 30000, 3.0


def _codigo(m):
    return m.from_square | m.to_square << 6 | ((m.promotion - 1) << 12 if m.promotion else 0)


class BuscadorRapido:
    def __init__(self, ev, prof_max=60, lib=None):
        self.lib = ctypes.CDLL(str(lib or Path(__file__).resolve().parent / "librapido.so"))
        self.lib.pensar.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_double, ctypes.c_double,
                                    ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        self.lib.dif_avx2.restype = ctypes.c_float
        self.lib.perft.restype = ctypes.c_long
        pesos = [np.ascontiguousarray(x, dtype=np.float32) for par in zip(ev.W, ev.b) for x in par]
        if [p.shape for p in pesos] != [(773, 256), (256,), (256, 32), (32,), (32, 1), (1,)]:
            raise ValueError("rapido.c está hecho para una red de 773-256-32-1")
        if self.lib.iniciar(*(p.ctypes.data_as(ctypes.c_void_p) for p in pesos)):
            raise ValueError("algún peso de la red no cabe en 16 bits")
        self.avx2 = bool(self.lib.con_avx2())  # si es False, el procesador obliga a usar el cálculo lento
        self.prof_max, self.factor = prof_max, ctypes.c_double(FACTOR)
        self.alcanzada = self.nodos = self.extra = 0

    def nueva_partida(self):
        self.lib.nueva_partida()
        self.factor.value = FACTOR

    def pensar(self, board, gratis_ms, maximo_ms):
        """(jugada, valoración), con la valoración en la escala de bot.py: de -1 a 1, y ±10 si ve mate."""
        jugadas = np.array([_codigo(m) for m in board.move_stack], dtype=np.uint16)
        sal = np.zeros(6)
        c = self.lib.pensar(board.root().fen().encode(), jugadas.ctypes.data_as(ctypes.c_void_p), len(jugadas),
                            gratis_ms, maximo_ms, self.prof_max, ctypes.byref(self.factor),
                            sal.ctypes.data_as(ctypes.c_void_p))
        m = chess.Move(c & 63, c >> 6 & 63, (c >> 12) + 1 if c >> 12 else None)
        v, self.alcanzada, self.nodos, self.extra = sal[1], int(sal[2]), int(sal[3]), int(sal[4])
        if abs(v) >= MATE - 200:
            return m, math.copysign(10 - (MATE - abs(v)) * 0.01, v)
        return m, 2 / (1 + math.exp(-v / ESCALA)) - 1
