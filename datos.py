"""Fase 1: leer la base de evaluaciones de Lichess, limpiarla y guardar un CSV.

Fuente: https://database.lichess.org/ (lichess_db_eval.jsonl.zst). Una posición por
línea, con varias evaluaciones de Stockfish a distintas profundidades. No se
descarga el archivo entero (son cientos de millones de posiciones): se lee
comprimido mientras llega y se para al tener las que pedimos.

Uso:
    python datos.py --n 200000                     # desde Internet
    python datos.py --origen archivo.jsonl.zst     # desde un archivo descargado
    python datos.py --origen tests/muestra.jsonl   # sin comprimir, para pruebas

Decisiones de limpieza (cámbialas con los parámetros, no a escondidas):
  - De cada posición se usa la evaluación de MAYOR profundidad y su primera línea,
    como recomienda Lichess.
  - Se descartan las evaluadas a menos de --profundidad-min (por defecto 20).
  - Se descartan las repetidas.
  - Se guarda la primera jugada del motor y si la posición es "tranquila" (sin jaque, y la
    mejor jugada no es captura ni coronación). En las no tranquilas, contar piezas engaña.
  - El objetivo de la red es la probabilidad de victoria de blancas, con la fórmula
    de Lichess (la misma del analizador). Un mate cuenta como 1 o 0.
"""

import argparse
import csv
import gzip
import io
import json
import math
import sys
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

from fen import casillas, es_tranquila, material, material_sin_peones, turno

URL = "https://database.lichess.org/lichess_db_eval.jsonl.zst"


def cp_a_prob(cp: float) -> float:
    """Centipeones (desde blancas) a probabilidad de victoria de blancas. Fórmula de Lichess."""
    return 1 / (1 + math.exp(-0.00368208 * cp))


def abrir(origen: str):
    """Devuelve un iterador de líneas de texto, venga de una URL o de un archivo, comprimido o no."""
    if origen.startswith("http"):
        binario = urllib.request.urlopen(origen)
    else:
        binario = open(origen, "rb")
    if origen.endswith(".zst"):
        import zstandard  # solo hace falta para el archivo comprimido

        binario = zstandard.ZstdDecompressor().stream_reader(binario)
    return io.TextIOWrapper(binario, encoding="utf-8")


def elegir_evaluacion(obj: dict):
    """(profundidad, cp, mate, primera jugada) de la evaluación más profunda, primera línea. None si no hay."""
    evals = [e for e in obj.get("evals", []) if e.get("pvs")]
    if not evals:
        return None
    mejor = max(evals, key=lambda e: e.get("depth", 0))
    pv = mejor["pvs"][0]
    jugada = (pv.get("line") or "").split(" ")[0] or None
    return mejor.get("depth", 0), pv.get("cp"), pv.get("mate"), jugada


def leer(lineas, n: int, profundidad_min: int, salto: int = 1):
    """Lee hasta n posiciones válidas. Devuelve (filas, motivos de descarte)."""
    filas, descartes, vistas = [], Counter(), set()
    for i, linea in enumerate(lineas):
        if len(filas) >= n:
            break
        if i % salto:
            continue
        try:
            obj = json.loads(linea)
            fen = obj["fen"]
            casillas(fen)  # valida el FEN
        except (ValueError, KeyError):
            descartes["línea o FEN no válido"] += 1
            continue
        ev = elegir_evaluacion(obj)
        if ev is None:
            descartes["sin evaluación"] += 1
            continue
        prof, cp, mate, jugada = ev
        if cp is None and mate is None:
            descartes["sin cp ni mate"] += 1
            continue
        if prof < profundidad_min:
            descartes[f"profundidad < {profundidad_min}"] += 1
            continue
        if fen in vistas:
            descartes["repetida"] += 1
            continue
        vistas.add(fen)
        filas.append({"fen": fen, "turno": turno(fen), "profundidad": prof, "cp": cp, "mate": mate, "jugada": jugada})
    return filas, descartes


def comprobar_perspectiva(filas) -> dict:
    """
    ¿Las evaluaciones van desde blancas o desde el bando que mueve? Lichess no lo dice.

    Si van desde blancas, tener más material blanco sube la evaluación mueva quien mueva:
    la correlación material–cp es positiva con los dos turnos. Si van desde el bando que
    mueve, con negras al turno la correlación sale negativa.
    """
    res = {}
    for t in ("w", "b"):
        sel = [f for f in filas if f["turno"] == t and f["cp"] is not None]
        if len(sel) < 30:
            res[t] = None
            continue
        mat = np.array([material(f["fen"]) for f in sel], dtype=float)
        cp = np.clip(np.array([f["cp"] for f in sel], dtype=float), -1500, 1500)
        res[t] = float(np.corrcoef(mat, cp)[0, 1]) if mat.std() and cp.std() else None
    if res["w"] is None or res["b"] is None:
        res["veredicto"] = "no se puede saber (pocos datos)"
    elif res["w"] > 0 and res["b"] > 0:
        res["veredicto"] = "blancas"
    elif res["w"] > 0 and res["b"] < 0:
        res["veredicto"] = "bando que mueve"
    else:
        res["veredicto"] = "no cuadra con ninguna de las dos: revisa los datos"
    return res


def a_blancas(f: dict, perspectiva: str):
    """Pasa cp y mate al punto de vista de blancas."""
    signo = -1 if perspectiva == "bando que mueve" and f["turno"] == "b" else 1
    cp = None if f["cp"] is None else signo * f["cp"]
    mate = None if f["mate"] is None else signo * f["mate"]
    return cp, mate


def guardar(filas, perspectiva: str, salida: Path) -> Counter:
    salida.parent.mkdir(parents=True, exist_ok=True)
    resumen = Counter()
    with gzip.open(salida, "wt", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["fen", "turno", "profundidad", "cp_blancas", "mate_blancas", "prob_blancas", "material",
                    "material_sin_peones", "jugada", "tranquila"])
        for f in filas:
            cp, mate = a_blancas(f, perspectiva)
            if mate is not None:
                prob = 1.0 if mate > 0 else 0.0
                resumen["mates"] += 1
            else:
                prob = cp_a_prob(cp)
            w.writerow([f["fen"], f["turno"], f["profundidad"], "" if cp is None else cp, "" if mate is None else mate,
                        f"{prob:.4f}", material(f["fen"]), material_sin_peones(f["fen"]),
                        f["jugada"] or "", int(es_tranquila(f["fen"], f["jugada"]))])
            resumen["tranquilas"] += es_tranquila(f["fen"], f["jugada"])
    return resumen


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--origen", default=URL, help="URL o archivo (.jsonl o .jsonl.zst)")
    ap.add_argument("--n", type=int, default=200_000, help="posiciones válidas a guardar")
    ap.add_argument("--profundidad-min", type=int, default=20)
    ap.add_argument("--salto", type=int, default=1, help="leer 1 de cada SALTO líneas (para no quedarte solo con el principio del archivo)")
    ap.add_argument("--salida", type=Path, default=Path("data/posiciones.csv.gz"))
    a = ap.parse_args(argv)

    print(f"Leyendo {a.origen} ...", flush=True)
    with abrir(a.origen) as lineas:
        filas, descartes = leer(lineas, a.n, a.profundidad_min, a.salto)
    if not filas:
        sys.exit("No hay ninguna posición válida.")

    p = comprobar_perspectiva(filas)
    print(f"\nPerspectiva de las evaluaciones: {p['veredicto']}")
    print(f"  correlación material–cp con blancas al turno: {p['w']}")
    print(f"  correlación material–cp con negras al turno:  {p['b']}")
    if p["veredicto"] not in ("blancas", "bando que mueve"):
        sys.exit("No guardo nada: sin saber la perspectiva, el objetivo de la red saldría mal.")

    resumen = guardar(filas, p["veredicto"], a.salida)
    total = len(filas) + sum(descartes.values())
    print(f"\nLeídas: {total}  ·  guardadas: {len(filas)} ({len(filas) / total:.1%})")
    for motivo, n in descartes.most_common():
        print(f"  descartadas por {motivo}: {n}")
    print(f"  de las guardadas, con mate: {resumen['mates']} ({resumen['mates'] / len(filas):.1%})")
    print(f"  de las guardadas, tranquilas: {resumen['tranquilas']} ({resumen['tranquilas'] / len(filas):.1%})")
    print(f"\nGuardado en {a.salida}")


if __name__ == "__main__":
    main()
