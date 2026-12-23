"""Posiciones con ventaja de material, para enseñar a la red cuánto vale una pieza.

Por qué: en los datos de Lichess, entre las posiciones tranquilas de apertura solo el 2,5 % tienen 3 o más
puntos de diferencia, y muchas de esas son sacrificios con compensación. La red aprendió que una pieza de
menos casi no importa: sin el caballo de b8 daba 53 % a blancas, y Stockfish 89 %.

Qué hace: coge posiciones tranquilas de la fase 1, quita 1 pieza al azar (2 en el 20 % de los casos) y las
evalúa con Stockfish. Guarda el mismo formato que datos.py, listo para `entrenar.py --extra`.
grupo_clave es el FEN de origen: la posición sin pieza cae en el mismo grupo que la original.

Uso:
    python generar_material.py --entrada data/salto20_600k.csv.gz --stockfish C:\\ruta\\stockfish.exe
    python entrenar.py --entrada data/salto20_600k.csv.gz --extra data/material.csv.gz --peso-extra 1 --salida modelos/material
"""

import argparse
import csv
import gzip
import random
from pathlib import Path

import chess
import chess.engine

from aprender import COLUMNAS
from datos import cp_a_prob
from fen import material, material_sin_peones


def quitar_piezas(board: chess.Board, n: int, azar: random.Random) -> chess.Board | None:
    """Copia del tablero sin n piezas (ni reyes ni peones). None si la posición resultante no sirve."""
    b = board.copy(stack=False)
    candidatas = [s for s, p in b.piece_map().items() if p.piece_type not in (chess.KING, chess.PAWN)]
    if len(candidatas) < n:
        return None
    for s in azar.sample(candidatas, n):
        b.remove_piece_at(s)
    b.castling_rights = b.clean_castling_rights()
    return b if b.is_valid() and not b.is_check() and b.ep_square is None else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entrada", type=Path, default=Path("data/salto20_600k.csv.gz"))
    ap.add_argument("--salida", type=Path, default=Path("data/material.csv.gz"))
    ap.add_argument("--stockfish", required=True)
    ap.add_argument("--n", type=int, default=60_000)
    ap.add_argument("--profundidad", type=int, default=10)
    ap.add_argument("--semilla", type=int, default=42)
    a = ap.parse_args(argv)

    azar = random.Random(a.semilla)
    with gzip.open(a.entrada, "rt", encoding="utf-8") as fh:
        fens = [f["fen"] for f in csv.DictReader(fh)
                if f["tranquila"] == "1" and f["mate_blancas"] == ""
                and abs(int(f["material"])) <= 2 and int(f["material_sin_peones"]) >= 30]
    azar.shuffle(fens)

    vistas = set()
    motor = chess.engine.SimpleEngine.popen_uci(a.stockfish)
    try:
        with gzip.open(a.salida, "wt", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=COLUMNAS)
            w.writeheader()
            for origen in fens:
                if len(vistas) >= a.n:
                    break
                completo = origen if len(origen.split()) == 6 else " ".join(origen.split()[:4]) + " 0 1"
                b = quitar_piezas(chess.Board(completo), 1 if azar.random() < 0.8 else 2, azar)
                if b is None:
                    continue
                fen = " ".join(b.fen().split()[:4])
                if fen in vistas:
                    continue
                r = motor.analyse(b, chess.engine.Limit(depth=a.profundidad))
                s = r["score"].white()
                if s.is_mate() or not r.get("pv"):
                    continue
                m = r["pv"][0]
                if b.is_capture(m) or m.promotion:  # solo tranquilas, como en la fase 4
                    continue
                vistas.add(fen)
                w.writerow({"fen": fen, "turno": fen.split()[1], "profundidad": a.profundidad, "cp_blancas": s.score(),
                            "mate_blancas": "", "prob_blancas": round(cp_a_prob(s.score()), 4), "material": material(fen),
                            "material_sin_peones": material_sin_peones(fen), "jugada": m.uci(), "tranquila": 1,
                            "grupo_clave": origen})
                if len(vistas) % 5000 == 0:
                    print(f"  {len(vistas)}/{a.n}", flush=True)
    finally:
        motor.quit()
    print(f"Guardadas {len(vistas)} posiciones en {a.salida}")


if __name__ == "__main__":
    main()
