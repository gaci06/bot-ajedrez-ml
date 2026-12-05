"""Fase 5: el bot. Minimax (negamax) con poda alfa-beta y búsqueda de capturas al final.

La misma búsqueda puede usar tres evaluaciones, para que la comparación sea justa:
  - red:      la red de la fase 4
  - material: solo cuenta piezas (la línea base)
  - azar:     juega una jugada legal al azar (no busca)

Uso:
    python bot.py torneo --a red --b material --partidas 20 --modelo modelos/espejo_600k
    python bot.py jugar --color blancas --modelo modelos/espejo_600k

La red se ejecuta con numpy, sin TensorFlow (solo cargar TensorFlow tarda segundos). La primera
vez se exportan los pesos de red.keras a pesos.npz; para eso sí hace falta TensorFlow.
"""

import argparse
import math
import random
import time
from pathlib import Path

import chess
import numpy as np

from fen import N_CARACTERISTICAS, PLANO

VALOR = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
MATE = 10.0          # puntuación de un mate; las evaluaciones normales van de −1 a 1
PROF_CAPTURAS = 4    # límite de la búsqueda de capturas al final


# ---------- Codificación (igual que fen.codificar, pero desde el tablero de python-chess) ----------

def activas(board: chess.Board) -> np.ndarray:
    """Índices de las entradas que valen 1. Hay unas 37 de 773: por eso la primera capa es barata."""
    idx = [PLANO[p.symbol()] * 64 + sq for sq, p in board.piece_map().items()]
    if board.turn == chess.WHITE:
        idx.append(768)
    for i, (color, lado) in enumerate([(chess.WHITE, "k"), (chess.WHITE, "q"), (chess.BLACK, "k"), (chess.BLACK, "q")]):
        tiene = board.has_kingside_castling_rights(color) if lado == "k" else board.has_queenside_castling_rights(color)
        if tiene:
            idx.append(769 + i)
    return np.array(idx, dtype=np.int64)


def codificar_tablero(board: chess.Board) -> np.ndarray:
    v = np.zeros(N_CARACTERISTICAS, dtype=np.uint8)
    v[activas(board)] = 1
    return v


# ---------- Evaluaciones: todas devuelven la probabilidad de victoria de blancas ----------

class EvalRed:
    def __init__(self, carpeta: Path):
        pesos = carpeta / "pesos.npz"
        if not pesos.exists():
            exportar(carpeta / "red.keras", pesos)
        z = np.load(pesos)
        n = len([k for k in z.files if k.startswith("W")])
        self.W = [z[f"W{i}"].astype(np.float32) for i in range(n)]
        self.b = [z[f"b{i}"].astype(np.float32) for i in range(n)]
        self.cache: dict[str, float] = {}

    def desde_activas(self, idx: np.ndarray) -> float:
        h = self.W[0][idx].sum(axis=0) + self.b[0]  # = x @ W0 + b0 cuando x es de ceros y unos
        for W, b in zip(self.W[1:], self.b[1:]):
            h = np.maximum(h, 0) @ W + b            # ReLU en las capas ocultas
        return float(1 / (1 + np.exp(-h[0])))       # sigmoide en la salida

    def __call__(self, board: chess.Board) -> float:
        clave = board.fen()
        if clave not in self.cache:
            if len(self.cache) > 500_000:
                self.cache.clear()
            self.cache[clave] = self.desde_activas(activas(board))
        return self.cache[clave]


class EvalMaterial:
    """La línea base: 1 / (1 + e^(-k · material)). k de linea_base.json si existe."""

    def __init__(self, k: float = 0.22):
        self.k = k

    def __call__(self, board: chess.Board) -> float:
        m = sum(VALOR[p.piece_type] * (1 if p.color == chess.WHITE else -1) for p in board.piece_map().values())
        return 1 / (1 + math.exp(-self.k * m))


def exportar(keras_path: Path, npz_path: Path) -> None:
    """Saca los pesos de las capas densas a numpy. Comprueba que las activaciones son las esperadas."""
    from tensorflow import keras

    red = keras.models.load_model(keras_path)
    densas = [c for c in red.layers if isinstance(c, keras.layers.Dense)]
    act = [c.activation.__name__ for c in densas]
    if act[:-1] != ["relu"] * (len(densas) - 1) or act[-1] != "sigmoid":
        raise SystemExit(f"Activaciones inesperadas {act}: el cálculo con numpy no coincidiría con Keras.")
    arrays = {}
    for i, c in enumerate(densas):
        W, b = c.get_weights()
        arrays[f"W{i}"], arrays[f"b{i}"] = W, b
    np.savez(npz_path, **arrays)
    print(f"Pesos exportados a {npz_path}")


# ---------- Búsqueda ----------

def puntuar(board: chess.Board, ev) -> float:
    """De −1 a 1 desde el bando que mueve (negamax necesita siempre el punto de vista de quien juega)."""
    s = 2 * ev(board) - 1
    return s if board.turn == chess.WHITE else -s


def ordenar(board: chess.Board, jugadas) -> list:
    """Capturas primero, y entre ellas las que ganan más (víctima valiosa, atacante barato).
    Un buen orden hace que la poda alfa-beta corte mucho más."""
    def clave(m):
        if board.is_capture(m):
            victima = chess.PAWN if board.is_en_passant(m) else board.piece_type_at(m.to_square)
            return 10 * VALOR[victima] - VALOR[board.piece_type_at(m.from_square)] + 100
        return 0
    return sorted(jugadas, key=clave, reverse=True)


class Buscador:
    def __init__(self, ev, profundidad: int):
        self.ev, self.profundidad, self.nodos = ev, profundidad, 0

    def capturas(self, board, alfa, beta, prof):
        """Al llegar al final, seguir solo con capturas hasta que la posición esté tranquila."""
        self.nodos += 1
        if board.is_checkmate():
            return -MATE
        en_jaque = board.is_check()
        if not en_jaque:
            quieto = puntuar(board, self.ev)  # "no capturar" también es una opción
            if quieto >= beta or prof == 0:
                return quieto
            alfa = max(alfa, quieto)
            jugadas = [m for m in board.legal_moves if board.is_capture(m)]
        else:
            if prof == 0:
                return puntuar(board, self.ev)
            jugadas = list(board.legal_moves)  # en jaque hay que mirar todas las salidas
        for m in ordenar(board, jugadas):
            board.push(m)
            s = -self.capturas(board, -beta, -alfa, prof - 1)
            board.pop()
            if s >= beta:
                return s
            alfa = max(alfa, s)
        return alfa

    def negamax(self, board, prof, alfa, beta, ply):
        self.nodos += 1
        if board.is_checkmate():
            return -MATE + ply * 0.01  # mejor un mate rápido que uno lento
        if board.is_stalemate() or board.is_insufficient_material() or board.can_claim_fifty_moves() or board.is_repetition(3):
            return 0.0
        if prof == 0:
            return self.capturas(board, alfa, beta, PROF_CAPTURAS)
        mejor = -math.inf
        for m in ordenar(board, board.legal_moves):
            board.push(m)
            s = -self.negamax(board, prof - 1, -beta, -alfa, ply + 1)
            board.pop()
            mejor = max(mejor, s)
            alfa = max(alfa, s)
            if alfa >= beta:
                break  # poda: el rival no permitirá llegar aquí
        return mejor

    def elegir(self, board: chess.Board):
        self.nodos = 0
        mejor, mejor_s, alfa = None, -math.inf, -math.inf
        for m in ordenar(board, board.legal_moves):
            board.push(m)
            s = -self.negamax(board, self.profundidad - 1, -math.inf, -alfa, 1)
            board.pop()
            if s > mejor_s:
                mejor, mejor_s = m, s
            alfa = max(alfa, s)
        return mejor, mejor_s


class Azar:
    def __init__(self, semilla):
        self.rng, self.nodos = random.Random(semilla), 0

    def elegir(self, board):
        return self.rng.choice(list(board.legal_moves)), 0.0


def crear(nombre: str, a) -> object:
    if nombre == "azar":
        return Azar(a.semilla)
    if nombre == "material":
        k = 0.22
        lb = Path("data/linea_base.json")
        if lb.exists():
            import json
            k = json.loads(lb.read_text(encoding="utf-8"))["k"]
        return Buscador(EvalMaterial(k), a.profundidad)
    if nombre == "red":
        return Buscador(EvalRed(Path(a.modelo)), a.profundidad)
    raise SystemExit(f"Jugador desconocido: {nombre}")


# ---------- Torneo ----------

def apertura(rng: random.Random, plies: int) -> list:
    """Unas jugadas al azar para que las partidas no sean todas iguales (los bots son deterministas)."""
    while True:
        b, jugadas = chess.Board(), []
        for _ in range(plies):
            m = rng.choice(list(b.legal_moves))
            b.push(m)
            jugadas.append(m)
        if not b.is_game_over():
            return jugadas


def partida(blancas, negras, inicio: list, max_plies: int) -> str:
    b = chess.Board()
    for m in inicio:
        b.push(m)
    while not b.is_game_over(claim_draw=True) and b.ply() < max_plies:
        jugador = blancas if b.turn == chess.WHITE else negras
        m, _ = jugador.elegir(b)
        b.push(m)
    return b.result(claim_draw=True) if b.is_game_over(claim_draw=True) else "1/2-1/2"  # tope de jugadas = tablas


def elo(puntos: float, n: int) -> str:
    """Diferencia de Elo aproximada a partir del % de puntos, con un intervalo del 95% (aproximación normal)."""
    s = puntos / n
    if s in (0, 1):
        return f"no se puede estimar ({'todo' if s == 1 else 'nada'}): juega más partidas"
    d = lambda x: -400 * math.log10(1 / x - 1) + 0.0  # + 0.0 convierte −0,0 en 0,0
    e = 1.96 * math.sqrt(s * (1 - s) / n)
    lo, hi = max(s - e, 1e-3), min(s + e, 1 - 1e-3)
    return f"{d(s):+.0f} Elo (95%: de {d(lo):+.0f} a {d(hi):+.0f})"


def torneo(a) -> None:
    rng = random.Random(a.semilla)
    A, B = crear(a.a, a), crear(a.b, a)
    pts, res, t0 = 0.0, {"gana A": 0, "tablas": 0, "gana B": 0}, time.time()
    for i in range(a.partidas // 2):
        inicio = apertura(rng, a.apertura)
        for a_blancas in (True, False):  # cada apertura se juega con los dos colores: es lo justo
            r = partida(A, B, inicio, a.max_plies) if a_blancas else partida(B, A, inicio, a.max_plies)
            pa = {"1-0": 1.0, "0-1": 0.0}.get(r, 0.5)
            pa = pa if a_blancas else 1 - pa
            pts += pa
            res["gana A" if pa == 1 else "gana B" if pa == 0 else "tablas"] += 1
            n = sum(res.values())
            print(f"  partida {n:>3}: A con {'blancas' if a_blancas else 'negras '} → {r:<7}"
                  f"  ·  A lleva {pts}/{n}  ·  {(time.time() - t0) / 60:.1f} min", flush=True)
    n = sum(res.values())
    print(f"\nA = {a.a}, B = {a.b}, profundidad {a.profundidad}, {n} partidas")
    print(f"  {res['gana A']} victorias de A · {res['tablas']} tablas · {res['gana B']} victorias de B")
    print(f"  A suma {pts}/{n} = {pts / n:.0%}  →  A frente a B: {elo(pts, n)}")


# ---------- Jugar contra el bot ----------

def jugar(a) -> None:
    bot = crear(a.contra, a)
    b = chess.Board()
    humano = chess.WHITE if a.color == "blancas" else chess.BLACK
    while not b.is_game_over(claim_draw=True):
        print("\n" + str(b) + "\n")
        if b.turn == humano:
            texto = input("Tu jugada (p. ej. e4, Nf3, O-O; 'salir'): ").strip()
            if texto == "salir":
                return
            try:
                b.push(b.parse_san(texto))
            except ValueError:
                print("No es una jugada legal aquí.")
        else:
            t0 = time.time()
            m, s = bot.elegir(b)
            print(f"El bot juega {b.san(m)}  (su valoración: {s:+.2f}, {bot.nodos} nodos, {time.time() - t0:.1f} s)")
            b.push(m)
    print("\n" + str(b) + f"\nResultado: {b.result(claim_draw=True)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="orden", required=True)
    for nombre in ("torneo", "jugar"):
        p = sub.add_parser(nombre)
        p.add_argument("--modelo", default="modelos/espejo_600k")
        p.add_argument("--profundidad", type=int, default=2)
        p.add_argument("--semilla", type=int, default=1)
    t = sub.choices["torneo"]
    t.add_argument("--a", default="red", choices=["red", "material", "azar"])
    t.add_argument("--b", default="material", choices=["red", "material", "azar"])
    t.add_argument("--partidas", type=int, default=20)
    t.add_argument("--apertura", type=int, default=4, help="jugadas al azar al principio de cada partida")
    t.add_argument("--max-plies", type=int, default=200, help="tope de jugadas (de un bando cada una); al llegar, tablas")
    j = sub.choices["jugar"]
    j.add_argument("--color", default="blancas", choices=["blancas", "negras"])
    j.add_argument("--contra", default="red", choices=["red", "material", "azar"])
    a = ap.parse_args(argv)
    torneo(a) if a.orden == "torneo" else jugar(a)


if __name__ == "__main__":
    main()
