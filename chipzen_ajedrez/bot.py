"""Adaptador: conecta el bot de ajedrez (../bot.py) con las partidas de Chipzen.

Usa la misma red. Dentro de la imagen la búsqueda es la de rapido.c, unas 60 veces más rápida; sin compilar
(por ejemplo, en Windows) usa la de bot.py. Traduce los mensajes, reparte el reloj y guarda en el log lo
que piensa en cada jugada.

motor.py, fen.py y pesos.npz son copias que hace empaquetar.py; no se editan aquí.
"""

import asyncio
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # Chipzen da un solo procesador; antes de importar numpy

import chess
from chipzen import ChessBot
from chipzen.client import run_bot

import motor
import rapido
import reloj

VERSION = "ajedrez-6"
PROF_MAX = 20


def tablero(state):
    """La posición con toda la partida detrás: sin las jugadas, el bot no vería las repeticiones."""
    b = chess.Board(state.start_fen)
    for jugada in state.moves:
        b.push_uci(jugada)
    return b


def log(evento, **datos):
    print(json.dumps({"evento": evento, **datos}, ensure_ascii=False, default=str), flush=True)


Buscador = reloj.crear_buscador(motor)


class BotAjedrez(ChessBot):
    def __init__(self):
        self.ev = motor.EvalRed(Path(__file__).resolve().parent)
        try:
            self.buscador, self.motor = rapido.BuscadorRapido(self.ev), "c"
        except OSError:
            self.buscador, self.motor = Buscador(self.ev, PROF_MAX), "python"
        self.ev(chess.Board())  # primera evaluación antes de conectar: el arranque no gasta reloj
        self.partida = []

    def on_match_start(self, match_info):
        super().on_match_start(match_info)
        self.partida = []
        if self.motor == "c":
            self.buscador.nueva_partida()
        log("inicio_partida", version=VERSION, motor=self.motor, avx2=getattr(self.buscador, "avx2", False), reglas=getattr(self.game_config, "rule_set_id", None))

    def choose_move(self, state):
        t0 = time.perf_counter()
        b = tablero(state)
        c = state.clock
        if len(state.legal_moves) == 1:
            jugada, valor, prof, nodos, extra = state.legal_moves[0], None, 0, 0, 0
        else:
            m, valor = self.buscador.pensar(
                b, *reloj.limites_ms(c.window_ms, c.my_bank_ms, state.own_moves_left, self.send_margin_ms))
            jugada, prof, nodos, extra = m.uci(), self.buscador.alcanzada, self.buscador.nodos, self.buscador.extra
        self.partida = [*state.moves, jugada]
        log("jugada", ply=state.ply, color=state.side, jugada=jugada,
            valoracion=None if valor is None else round(valor, 3), profundidad=prof, nodos=nodos, prof_extra=extra,
            ms=round((time.perf_counter() - t0) * 1000), banco_ms=c.my_bank_ms, banco_rival_ms=c.opp_bank_ms)
        return jugada

    def on_match_end(self, results):
        # Si la última jugada fue del rival, no aparece: Chipzen solo la envía con el turno siguiente.
        log("fin_partida", jugadas=" ".join(self.partida), resultado=results)


def main():
    url = os.environ.get("CHIPZEN_WS_URL") or (sys.argv[1] if len(sys.argv) > 1 else None)
    if not url:
        sys.exit("Falta CHIPZEN_WS_URL (la pone Chipzen al arrancar la imagen)")
    asyncio.run(run_bot(url, BotAjedrez(), token=os.environ.get("CHIPZEN_TOKEN"),
                        ticket=os.environ.get("CHIPZEN_TICKET")))


if __name__ == "__main__":
    main()
