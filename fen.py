"""Lectura de posiciones en FEN y su codificación para la red.

Se lee el FEN a mano (sin python-chess) porque solo hace falta saber qué pieza hay
en cada casilla, de quién es el turno y qué enroques quedan. Así esta parte no
depende de ninguna librería de ajedrez y se puede probar con números a mano.

Casillas: a1 = 0, b1 = 1, ..., h1 = 7, a2 = 8, ..., h8 = 63.
"""

import numpy as np

# Orden de los 12 "planos": primero las piezas blancas y luego las negras.
PIEZAS = "PNBRQKpnbrqk"
PLANO = {p: i for i, p in enumerate(PIEZAS)}

# Valores clásicos (los mismos que en el analizador). El rey no cuenta como material.
VALOR = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 0}

# 12 planos x 64 casillas + turno + 4 enroques (K, Q, k, q)
N_CARACTERISTICAS = 12 * 64 + 1 + 4


def casillas(fen: str) -> dict[int, str]:
    """Devuelve {casilla: pieza} a partir de la primera parte del FEN."""
    tablero = fen.split()[0]
    filas = tablero.split("/")
    if len(filas) != 8:
        raise ValueError(f"FEN con {len(filas)} filas: {fen}")
    resultado = {}
    for i, fila in enumerate(filas):  # i = 0 es la fila 8
        columna = 0
        for c in fila:
            if c.isdigit():
                columna += int(c)
            elif c in PLANO:
                resultado[(7 - i) * 8 + columna] = c
                columna += 1
            else:
                raise ValueError(f"Carácter raro '{c}' en el FEN: {fen}")
        if columna != 8:
            raise ValueError(f"Fila con {columna} columnas en el FEN: {fen}")
    return resultado


def turno(fen: str) -> str:
    """'w' si mueven blancas, 'b' si mueven negras."""
    return fen.split()[1]


def material(fen: str) -> int:
    """Material de blancas menos el de negras (peón = 1)."""
    total = 0
    for p in casillas(fen).values():
        v = VALOR[p.lower()]
        total += v if p.isupper() else -v
    return total


def material_sin_peones(fen: str) -> int:
    """Material sin peones de ambos bandos (al inicio: 62). Sirve para estimar la fase."""
    return sum(VALOR[p.lower()] for p in casillas(fen).values() if p.lower() != "p")


CABALLO = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]
REY = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
TORRE = [(1, 0), (-1, 0), (0, 1), (0, -1)]
ALFIL = [(1, 1), (1, -1), (-1, 1), (-1, -1)]


def casilla(nombre: str) -> int:
    """'e4' → 28."""
    return (int(nombre[1]) - 1) * 8 + "abcdefgh".index(nombre[0])


def atacada(cas: dict[int, str], sq: int, por_blancas: bool) -> bool:
    """¿Ataca alguna pieza del bando indicado la casilla sq? (no mira clavadas)"""
    fila, col = divmod(sq, 8)
    es = (lambda p: p.isupper()) if por_blancas else (lambda p: p.islower())

    def pieza_en(f, c):
        return cas.get(f * 8 + c) if 0 <= f < 8 and 0 <= c < 8 else None

    # Peones: uno blanco ataca hacia arriba, así que el atacante está una fila por debajo
    df = -1 if por_blancas else 1
    for dc in (-1, 1):
        p = pieza_en(fila + df, col + dc)
        if p and es(p) and p.lower() == "p":
            return True
    for saltos, tipo in ((CABALLO, "n"), (REY, "k")):
        for a, b in saltos:
            p = pieza_en(fila + a, col + b)
            if p and es(p) and p.lower() == tipo:
                return True
    for dirs, tipos in ((TORRE, "rq"), (ALFIL, "bq")):
        for a, b in dirs:
            f, c = fila + a, col + b
            while 0 <= f < 8 and 0 <= c < 8:
                p = cas.get(f * 8 + c)
                if p:
                    if es(p) and p.lower() in tipos:
                        return True
                    break
                f, c = f + a, c + b
    return False


def en_jaque(fen: str) -> bool:
    """¿Está en jaque el bando que mueve?"""
    cas = casillas(fen)
    blancas = turno(fen) == "w"
    rey = next(s for s, p in cas.items() if p == ("K" if blancas else "k"))
    return atacada(cas, rey, por_blancas=not blancas)


def es_captura(fen: str, uci: str) -> bool:
    """¿La jugada UCI captura algo? Incluye al paso. El enroque en formato Chess960 (rey 'captura'
    su propia torre, p. ej. e1h1) NO cuenta como captura."""
    cas = casillas(fen)
    origen, destino = casilla(uci[:2]), casilla(uci[2:4])
    mueve = cas.get(origen)
    victima = cas.get(destino)
    if victima and mueve and victima.isupper() != mueve.isupper():
        return True
    # Al paso: un peón cambia de columna y llega a una casilla vacía
    return bool(mueve and mueve.lower() == "p" and origen % 8 != destino % 8 and not victima)


def es_tranquila(fen: str, uci: str | None) -> bool:
    """Tranquila = sin jaque, y la mejor jugada no es una captura ni una coronación.
    En las no tranquilas la evaluación depende de lo que pase en la jugada siguiente,
    y una evaluación estática (contar piezas o una red mirando la posición) no puede verlo."""
    if not uci or len(uci) < 4:
        return False
    return not en_jaque(fen) and not es_captura(fen, uci) and len(uci) == 4


def espejo(fen: str) -> str:
    """La misma posición con los colores cambiados: se da la vuelta al tablero, las blancas pasan
    a ser negras y al revés, y mueve el otro bando. La evaluación de blancas pasa a ser 1 − p.
    Es una simetría exacta del ajedrez, así que sirve para duplicar los datos de entrenamiento."""
    partes = fen.split()
    tablero = "/".join(fila.swapcase() for fila in reversed(partes[0].split("/")))
    mueve = "b" if partes[1] == "w" else "w"
    enroques = partes[2] if len(partes) > 2 else "-"
    if enroques != "-":
        cambiados = enroques.swapcase()
        enroques = "".join(c for c in "KQkq" if c in cambiados)
    al_paso = partes[3] if len(partes) > 3 else "-"
    if al_paso != "-":
        al_paso = al_paso[0] + str(9 - int(al_paso[1]))
    return " ".join([tablero, mueve, enroques, al_paso] + partes[4:])


def codificar(fen: str) -> np.ndarray:
    """Vector de 773 ceros y unos: dónde está cada tipo de pieza, el turno y los enroques."""
    v = np.zeros(N_CARACTERISTICAS, dtype=np.uint8)
    for casilla, pieza in casillas(fen).items():
        v[PLANO[pieza] * 64 + casilla] = 1
    partes = fen.split()
    v[768] = 1 if partes[1] == "w" else 0
    enroques = partes[2] if len(partes) > 2 else "-"
    for i, letra in enumerate("KQkq"):
        v[769 + i] = 1 if letra in enroques else 0
    return v
