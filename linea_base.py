"""Fase 3: líneas base. La red de la fase 4 solo vale algo si las supera.

Dos referencias, de peor a mejor:
  1. Media: predecir siempre la probabilidad media del entrenamiento. Es "no saber nada".
  2. Material: prob = 1 / (1 + e^(-k · material)). Solo cuenta piezas. El único parámetro, k,
     se ajusta con los datos de entrenamiento y se mide con los de prueba.

Uso:
    python linea_base.py                       # data/posiciones.csv.gz
    python linea_base.py --entrada data/salto20.csv.gz
"""

import argparse
import json
from pathlib import Path

import numpy as np

from comun import cargar, subconjunto, tabla


def prob_material(material: np.ndarray, k: float) -> np.ndarray:
    # Recorte del exponente: hay posiciones de estudio con varias damas y el exp() se desbordaría
    return 1 / (1 + np.exp(np.clip(-k * material, -50, 50)))


def ajustar_k(material: np.ndarray, prob: np.ndarray) -> float:
    """k que minimiza el MSE. Con un solo parámetro basta una búsqueda en rejilla, fina al final."""
    rejilla = np.linspace(0.01, 3, 300)
    mse = [((prob_material(material, k) - prob) ** 2).mean() for k in rejilla]
    k0 = rejilla[int(np.argmin(mse))]
    fina = np.linspace(max(0.001, k0 - 0.01), k0 + 0.01, 201)
    mse = [((prob_material(material, k) - prob) ** 2).mean() for k in fina]
    return float(fina[int(np.argmin(mse))])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entrada", type=Path, default=Path("data/posiciones.csv.gz"))
    ap.add_argument("--resultado", type=Path, default=Path("data/linea_base.json"))
    a = ap.parse_args(argv)

    d = cargar(a.entrada)
    ent = subconjunto(d, d["grupo"] == "entrenamiento")
    pru = subconjunto(d, d["grupo"] == "prueba")
    print(f"Posiciones: {len(d['prob'])}  ·  entrenamiento {len(ent['prob'])}  ·  prueba {len(pru['prob'])}"
          f"  ·  validación {int((d['grupo'] == 'validacion').sum())} (se reserva para la red)")

    media = float(ent["prob"].mean())
    k = ajustar_k(ent["mat"].astype(float), ent["prob"])
    print(f"\nMedia del entrenamiento: {media:.3f}")
    print(f"k ajustado: {k:.3f}  →  un peón de ventaja = {prob_material(np.array([1.0]), k)[0]:.1%} para blancas,"
          f" una pieza menor = {prob_material(np.array([3.0]), k)[0]:.1%}")

    res = {
        "k": k,
        "media": tabla(pru, np.full(len(pru["prob"]), media), "1) Siempre la media (prueba)"),
        "material": tabla(pru, prob_material(pru["mat"].astype(float), k), "2) Solo material (prueba)"),
    }
    print("\nMAE en puntos = error medio en puntos de % de victoria. corr. = si ordena bien las posiciones."
          "\nLo decisivo: 'tranquilas sin mate' (donde se entrena) y 'material igualado' (donde contar piezas no sirve).")
    a.resultado.parent.mkdir(parents=True, exist_ok=True)
    a.resultado.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Guardado en {a.resultado}")


if __name__ == "__main__":
    main()
