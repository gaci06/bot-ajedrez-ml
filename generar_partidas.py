"""Posiciones para entrenar: Stockfish juega contra sí mismo y anota cuánto vale cada una.

Las de Lichess son posiciones sueltas que alguien mandó analizar. Estas salen de partidas enteras, con
jugadas al azar mezcladas para que haya ventajas de todos los tamaños, y una parte empieza en posiciones
de Lichess (solo del grupo de entrenamiento), para tener más medios juegos y finales.

Se guardan las tranquilas y sin mate: sin jaque y con una mejor jugada que no captura ni corona. Lo demás
lo resuelve la búsqueda del bot.

    python generar_partidas.py --stockfish ruta/a/stockfish --minutos 60 --semilla 1 --salida data/partidas_1.csv

Para que salgan más medios juegos: --desde-lichess 0.7 --piezas-inicio 20 --piezas-fin 12 --decidida 600
"""

import argparse
import random
import subprocess
import time
from pathlib import Path

import chess


class Stockfish:
    """Lo mínimo del protocolo UCI: con miles de consultas por minuto, python-chess añade demasiada espera."""

    def __init__(self, ruta):
        self.p = subprocess.Popen([ruta], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.pide("uci", "uciok")
        self.pide("setoption name Hash value 32\nisready", "readyok")

    def pide(self, orden, fin):
        self.p.stdin.write(orden + "\n")
        self.p.stdin.flush()
        lineas = []
        while True:
            linea = self.p.stdout.readline()
            if not linea:
                raise RuntimeError("Stockfish se ha cerrado")
            lineas.append(linea)
            if linea.startswith(fin):
                return lineas

    def evaluar(self, fen, nodos):
        """(centipeones desde quien mueve o None si hay mate, mejor jugada)"""
        lineas = self.pide(f"position fen {fen}\ngo nodes {nodos}", "bestmove")
        cp = None
        for x in reversed(lineas[:-1]):
            if " score " in x and "bound" not in x:
                t = x.split()
                i = t.index("score")
                cp = int(t[i + 2]) if t[i + 1] == "cp" else None
                break
        return cp, chess.Move.from_uci(lineas[-1].split()[1])


def inicio(rng, semillas, prop):
    if semillas and rng.random() < prop:
        b = chess.Board(rng.choice(semillas))
        n = rng.randint(0, 2)
    else:
        b = chess.Board()
        n = rng.randint(4, 10)
    for _ in range(n):
        js = list(b.legal_moves)
        if not js:
            break
        b.push(rng.choice(js))
    return b


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stockfish", required=True)
    ap.add_argument("--minutos", type=float, default=60)
    ap.add_argument("--nodos", type=int, default=5000)
    ap.add_argument("--azar", type=float, default=0.12, help="proporción de jugadas al azar")
    ap.add_argument("--semillas", type=Path, help="CSV de Lichess (data/salto20_600k.csv.gz) para empezar partidas")
    ap.add_argument("--desde-lichess", type=float, default=0.4, help="proporción de partidas que empiezan en --semillas")
    ap.add_argument("--piezas-inicio", type=int, default=0, help="mínimo de piezas de las posiciones de --semillas")
    ap.add_argument("--piezas-fin", type=int, default=0, help="la partida se corta al quedar menos piezas")
    ap.add_argument("--decidida", type=int, default=1200, help="se corta tras 4 jugadas con más ventaja que esta (centipeones)")
    ap.add_argument("--semilla", type=int, default=1)
    ap.add_argument("--salida", type=Path, required=True)
    a = ap.parse_args()

    semillas = []
    if a.semillas:
        from comun import cargar

        d = cargar(a.semillas)
        semillas = list(d["fen"][(d["grupo"] == "entrenamiento") & ~d["mate"]])
        semillas = [f for f in semillas if a.piezas_inicio <= sum(c.isalpha() for c in f.split(" ")[0]) <= 32]
    rng, sf = random.Random(a.semilla), Stockfish(a.stockfish)
    fin, partida, total = time.time() + a.minutos * 60, 0, 0
    with open(a.salida, "w", encoding="utf-8") as f:
        f.write("partida,fen,cp\n")  # cp desde blancas
        while time.time() < fin:
            b, decidida = inicio(rng, semillas, a.desde_lichess), 0
            if not b.is_valid():
                continue
            partida += 1
            for _ in range(160):
                if b.is_game_over() or b.is_repetition(3) or b.halfmove_clock >= 60 or len(b.piece_map()) < a.piezas_fin:
                    break
                cp, m = sf.evaluar(b.fen(), a.nodos)
                if cp is None:
                    break
                if not b.is_check() and not b.is_capture(m) and not m.promotion:
                    f.write(f"{a.semilla}_{partida},{b.fen()},{cp if b.turn else -cp}\n")
                    total += 1
                decidida = decidida + 1 if abs(cp) > a.decidida else 0
                if decidida >= 4:
                    break
                b.push(rng.choice(list(b.legal_moves)) if rng.random() < a.azar else m)
    print(f"{partida} partidas, {total} posiciones en {a.salida}")


if __name__ == "__main__":
    main()
