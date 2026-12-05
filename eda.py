"""Fase 2: análisis exploratorio del CSV de la fase 1.

Responde a lo que decide cómo entrenar la red:
  - ¿Cuántas posiciones están ya decididas (mates y evaluaciones extremas)?
  - ¿Dónde están los mates: finales o toda la partida?
  - ¿Cuánto explica el material por sí solo? (anticipa la línea base de la fase 3)
  - ¿Hay más blancas que negras al turno, o más de una fase que de otra?

Uso:
    python eda.py                                       # data/posiciones.csv.gz
    python eda.py --entrada data/otra.csv.gz --salida data/eda_otra
Imprime un resumen y guarda las gráficas en --salida (por defecto data/eda).
"""

import argparse
import csv
import gzip
from pathlib import Path

import numpy as np

# "Decidida" = una de las dos partes gana con 95% o más. Umbral elegido, no estándar.
DECIDIDA = 0.95


def cargar(ruta: Path) -> dict[str, np.ndarray]:
    with gzip.open(ruta, "rt", encoding="utf-8") as fh:
        filas = list(csv.DictReader(fh))
    if filas and "tranquila" not in filas[0]:
        raise SystemExit(f"{ruta} es de una versión anterior (sin la columna 'tranquila'). Vuelve a ejecutar datos.py.")
    return {
        "prob": np.array([float(f["prob_blancas"]) for f in filas]),
        "mate": np.array([f["mate_blancas"] != "" for f in filas]),
        "turno": np.array([f["turno"] for f in filas]),
        "prof": np.array([int(f["profundidad"]) for f in filas]),
        "mat": np.array([int(f["material"]) for f in filas]),
        "piezas": np.array([int(f["material_sin_peones"]) for f in filas]),
        "tranquila": np.array([f.get("tranquila") == "1" for f in filas]),
    }


def fase(piezas: np.ndarray) -> np.ndarray:
    """Por material sin peones (inicio = 62): ≥ 50 mucho material, ≤ 26 final, resto medio.
    El FEN de Lichess no trae número de jugada, así que no se puede usar como en el analizador."""
    return np.where(piezas >= 50, "mucho material", np.where(piezas <= 26, "final", "medio juego"))


def pct(a, b) -> str:
    return f"{a / b:.1%}" if b else "–"


def resumen(d: dict) -> None:
    n = len(d["prob"])
    mate, prob = d["mate"], d["prob"]
    sin_mate = ~mate
    decididas = sin_mate & ((prob >= DECIDIDA) | (prob <= 1 - DECIDIDA))
    igualadas = (prob > 0.35) & (prob < 0.65)
    print(f"Posiciones: {n}")
    print(f"  blancas al turno: {pct((d['turno'] == 'w').sum(), n)}")
    print(f"  profundidad: mediana {np.median(d['prof']):.0f}, mínima {d['prof'].min()}, máxima {d['prof'].max()}")
    print(f"\nQué tipo de posiciones hay")
    print(f"  con mate:                         {mate.sum():>8}  {pct(mate.sum(), n)}")
    print(f"  sin mate pero decididas (≥{DECIDIDA:.0%}): {decididas.sum():>8}  {pct(decididas.sum(), n)}")
    print(f"  igualadas (35–65%):               {igualadas.sum():>8}  {pct(igualadas.sum(), n)}")

    print(f"\nPor fase (mates y decididas dentro de cada una)")
    f = fase(d["piezas"])
    for nombre in ("mucho material", "medio juego", "final"):
        s = f == nombre
        print(f"  {nombre:<15} {s.sum():>8} ({pct(s.sum(), n)})  ·  mates {pct((s & mate).sum(), s.sum())}"
              f"  ·  decididas sin mate {pct((s & decididas).sum(), s.sum())}")

    print(f"\nCuánto explica el material (sin mates): probabilidad media de blancas según la diferencia")
    print(f"  {'material':>9} {'posiciones':>11} {'prob. media':>12} {'desv. típica':>13}")
    m = d["mat"][sin_mate]
    p = prob[sin_mate]
    for v in range(-9, 10):
        sel = np.clip(m, -9, 9) == v
        if sel.sum() >= 50:
            etiqueta = f"{v:+d}" if abs(v) < 9 else ("≤ -9" if v < 0 else "≥ +9")
            print(f"  {etiqueta:>9} {sel.sum():>11} {p[sel].mean():>12.2f} {p[sel].std():>13.2f}")
    if sin_mate.sum() > 2 and m.std():
        print(f"  correlación material–probabilidad: {np.corrcoef(m, p)[0, 1]:.2f}")
    print("  (filas con menos de 50 posiciones omitidas)")

    print("\nTranquilas (sin jaque; la mejor jugada no es captura ni coronación), sin mates")
    t = d["tranquila"]
    for nombre, sel in (("tranquilas", sin_mate & t), ("no tranquilas", sin_mate & ~t)):
        mm, pp = d["mat"][sel], prob[sel]
        c = f"{np.corrcoef(mm, pp)[0, 1]:.2f}" if sel.sum() > 2 and mm.std() and pp.std() else "–"
        print(f"  {nombre:<14} {sel.sum():>8} ({pct(sel.sum(), sin_mate.sum())})  ·  correlación material–probabilidad: {c}")


def graficas(d: dict, salida: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")  # sin ventana: solo guarda archivos
    import matplotlib.pyplot as plt

    salida.mkdir(parents=True, exist_ok=True)
    rutas = []
    mate, prob = d["mate"], d["prob"]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.linspace(0, 1, 41)
    ax.hist([prob[~mate], prob[mate]], bins=bins, stacked=True, label=["sin mate", "mate"], color=["#4c72b0", "#c44e52"])
    ax.set_xlabel("Probabilidad de victoria de blancas (objetivo de la red)")
    ax.set_ylabel("Posiciones")
    ax.set_title("Distribución del objetivo")
    ax.legend()
    rutas.append(salida / "1_objetivo.png")
    fig.tight_layout(); fig.savefig(rutas[-1], dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    m, p = np.clip(d["mat"][~mate], -9, 9), prob[~mate]
    xs = [v for v in range(-9, 10) if (m == v).sum() >= 50]
    ax.boxplot([p[m == v] for v in xs], positions=xs, widths=0.6, showfliers=False)
    ax.set_xlabel("Material de blancas − negras (±9 = 9 o más)")
    ax.set_ylabel("Probabilidad de victoria de blancas")
    ax.set_title("¿Cuánto explica el material? (sin mates)")
    rutas.append(salida / "2_material.png")
    fig.tight_layout(); fig.savefig(rutas[-1], dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    f = fase(d["piezas"])
    nombres = ["mucho material", "medio juego", "final"]
    sin = [((f == x) & ~mate).sum() for x in nombres]
    con = [((f == x) & mate).sum() for x in nombres]
    ax.bar(nombres, sin, label="sin mate", color="#4c72b0")
    ax.bar(nombres, con, bottom=sin, label="mate", color="#c44e52")
    ax.set_ylabel("Posiciones")
    ax.set_title("Posiciones por fase")
    ax.legend()
    rutas.append(salida / "3_fases.png")
    fig.tight_layout(); fig.savefig(rutas[-1], dpi=120); plt.close(fig)
    return rutas


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entrada", type=Path, default=Path("data/posiciones.csv.gz"))
    ap.add_argument("--salida", type=Path, default=Path("data/eda"))
    a = ap.parse_args(argv)
    d = cargar(a.entrada)
    resumen(d)
    for r in graficas(d, a.salida):
        print(f"Gráfica: {r}")


if __name__ == "__main__":
    main()
