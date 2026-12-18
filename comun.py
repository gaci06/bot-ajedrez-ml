"""Piezas compartidas por las fases 3 a 5: cargar el CSV, separar entrenamiento/validación/prueba y medir.

La partición se decide por el FEN (con un hash), no al azar en cada ejecución. Así:
  - una posición cae siempre en el mismo grupo, aunque cambies el tamaño del CSV;
  - la línea base y la red se miden exactamente con las mismas posiciones de prueba;
  - la red nunca ve en el entrenamiento una posición que luego se usa para medirla.
"""

import csv
import gzip
import zlib
from pathlib import Path

import numpy as np

# De cada 10 posiciones: 8 para entrenar, 1 para validar (ajustar) y 1 para la prueba final.
GRUPOS = {"entrenamiento": range(0, 8), "validacion": range(8, 9), "prueba": range(9, 10)}


def grupo(fen: str) -> str:
    resto = zlib.crc32(fen.encode("utf-8")) % 10
    return next(g for g, r in GRUPOS.items() if resto in r)


def cargar(ruta: Path) -> dict[str, np.ndarray]:
    with gzip.open(ruta, "rt", encoding="utf-8") as fh:
        filas = list(csv.DictReader(fh))
    if filas and "tranquila" not in filas[0]:
        raise SystemExit(f"{ruta} es de una versión anterior (sin la columna 'tranquila'). Vuelve a ejecutar datos.py.")
    return {
        "fen": np.array([f["fen"] for f in filas]),
        "prob": np.array([float(f["prob_blancas"]) for f in filas]),
        "mate": np.array([f["mate_blancas"] != "" for f in filas]),
        "mat": np.array([int(f["material"]) for f in filas]),
        "piezas": np.array([int(f["material_sin_peones"]) for f in filas]),
        # grupo_clave (opcional): reparte por otra cosa que el FEN. aprender.py pone la partida, para que
        # posiciones casi iguales de una misma partida no caigan unas en entrenamiento y otras en prueba.
        "grupo": np.array([grupo(f.get("grupo_clave") or f["fen"]) for f in filas]),
        "tranquila": np.array([f.get("tranquila") == "1" for f in filas]),
    }


def subconjunto(d: dict, mascara: np.ndarray) -> dict:
    return {k: v[mascara] for k, v in d.items()}


def segmentos(d: dict) -> dict[str, np.ndarray]:
    """Los tipos de posición en los que se mide todo, para que una media no esconda nada."""
    p, mate = d["prob"], d["mate"]
    return {
        "todas": np.ones(len(p), dtype=bool),
        "sin mate": ~mate,
        "tranquilas sin mate": ~mate & d["tranquila"],
        # Definido por la POSICIÓN, no por el resultado. Aquí "solo material" siempre dice 50%:
        # la red solo gana si sabe algo más que contar piezas.
        "material igualado": ~mate & d["tranquila"] & (d["mat"] == 0),
        # Ojo: elegido mirando el resultado real. Favorece a quien predice cerca del 50% (la media).
        "igualadas por resultado": (p > 0.35) & (p < 0.65),
        "decididas o mate": mate | (p >= 0.95) | (p <= 0.05),
        "finales (≤ 26 sin peones)": d["piezas"] <= 26,
    }


def metricas(real: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """MAE, MSE y correlación. La correlación mide si ORDENA bien las posiciones, que es lo que
    necesita un bot para elegir jugada; una predicción constante tiene correlación nula (None)."""
    err = pred - real
    corr = float(np.corrcoef(real, pred)[0, 1]) if len(real) > 2 and real.std() > 0 and pred.std() > 1e-9 else None
    return {"n": len(real), "mae": float(np.abs(err).mean()) if len(real) else float("nan"),
            "mse": float((err ** 2).mean()) if len(real) else float("nan"), "corr": corr}


def tabla(d: dict, pred: np.ndarray, titulo: str) -> dict[str, dict]:
    """Imprime MAE y MSE por segmento. MAE × 100 = puntos de % de victoria de error medio."""
    print(f"\n{titulo}")
    print(f"  {'segmento':<27} {'posiciones':>10} {'MAE':>7} {'(puntos)':>9} {'MSE':>8} {'corr.':>6}")
    res = {}
    for nombre, m in segmentos(d).items():
        r = metricas(d["prob"][m], pred[m])
        res[nombre] = r
        c = "–" if r["corr"] is None else f"{r['corr']:.2f}"
        print(f"  {nombre:<27} {r['n']:>10} {r['mae']:>7.3f} {r['mae'] * 100:>8.1f}  {r['mse']:>8.4f} {c:>6}")
    return res
