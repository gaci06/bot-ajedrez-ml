"""Fase 4: entrenar la red que evalúa posiciones y compararla con la línea base.

Entrada: 773 ceros y unos (fen.codificar). Salida: probabilidad de victoria de blancas (0..1).
Red densa: 773 → 256 → 64 → 1, con ReLU, dropout y regularización L2, y sigmoide al final.

Por defecto se entrena solo con posiciones tranquilas y sin mate (ver README: en las demás
la evaluación depende de la jugada siguiente, y los mates los resolverá la búsqueda del bot).
Se mide en TODOS los tramos con las mismas posiciones de prueba que linea_base.py.

Uso:
    python entrenar.py --entrada data/salto20.csv.gz
    python entrenar.py --entrada data/salto20.csv.gz --todas      # entrenar también con mates y no tranquilas
    python entrenar.py --entrada data/salto20_600k.csv.gz --extra data/web_posiciones.csv.gz --peso-extra 10

--extra añade posiciones de otro CSV con el mismo formato (p. ej. las de las partidas de la web, de
aprender.py). Se reparten en entrenamiento/validación/prueba con el mismo hash del FEN, así que la red
nunca se mide con posiciones con las que ha entrenado. En el entrenamiento cada una cuenta como
--peso-extra posiciones; la parada temprana mira solo la validación de --entrada, para no empeorar
lo general por ajustarse a unas pocas partidas. Al final se mide por separado en las dos pruebas.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from comun import cargar, subconjunto, tabla
from fen import N_CARACTERISTICAS, codificar, espejo


def codificar_todas(fens: np.ndarray) -> np.ndarray:
    X = np.zeros((len(fens), N_CARACTERISTICAS), dtype=np.uint8)  # uint8: 4 veces menos memoria que float32
    for i, f in enumerate(fens):
        X[i] = codificar(f)
    return X


def con_espejo(fens: np.ndarray, prob: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Añade cada posición con los colores cambiados (objetivo 1 − p). Duplica el entrenamiento."""
    return np.concatenate([fens, [espejo(f) for f in fens]]), np.concatenate([prob, 1 - prob])


def juntar(a: dict, b: dict) -> dict:
    return {k: np.concatenate([a[k], b[k]]) for k in a}


def quitar_repetidas(extra: dict, fens_principal: np.ndarray) -> tuple[dict, int]:
    """Quita de `extra` las posiciones que ya están en la entrada principal: si no, una posición podría
    estar en los dos sitios con evaluaciones distintas (otra profundidad de Stockfish)."""
    nuevas = ~np.isin(extra["fen"], fens_principal)
    return subconjunto(extra, nuevas), int((~nuevas).sum())


def para_entrenar(d: dict, todas: bool) -> np.ndarray:
    """Máscara de las posiciones con las que se entrena y valida."""
    return np.ones(len(d["prob"]), dtype=bool) if todas else (d["tranquila"] & ~d["mate"])


def crear_red(capas=(256, 64), dropout=0.2, l2=1e-5, lr=1e-3):
    from tensorflow import keras

    reg = keras.regularizers.L2(l2)
    modelo = keras.Sequential([keras.Input(shape=(N_CARACTERISTICAS,))])
    for n in capas:
        modelo.add(keras.layers.Dense(n, activation="relu", kernel_regularizer=reg))
        modelo.add(keras.layers.Dropout(dropout))
    modelo.add(keras.layers.Dense(1, activation="sigmoid"))  # salida entre 0 y 1, como una probabilidad
    modelo.compile(optimizer=keras.optimizers.Adam(lr), loss="mse", metrics=["mae"])
    return modelo


def lotes(X: np.ndarray, y: np.ndarray, tam: int, barajar: bool, semilla: int, pesos: np.ndarray | None = None):
    """tf.data: se guarda en uint8 y se pasa a float32 lote a lote, para no gastar 4 veces la memoria.
    Con `pesos`, Keras multiplica el error de cada posición por su peso (sample_weight)."""
    import tensorflow as tf

    partes = (X, y.astype(np.float32)) if pesos is None else (X, y.astype(np.float32), pesos.astype(np.float32))
    ds = tf.data.Dataset.from_tensor_slices(partes)
    if barajar:
        ds = ds.shuffle(min(len(y), 200_000), seed=semilla, reshuffle_each_iteration=True)
    return ds.batch(tam).map(lambda x, *resto: (tf.cast(x, tf.float32), *resto)).prefetch(tf.data.AUTOTUNE)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entrada", type=Path, default=Path("data/posiciones.csv.gz"))
    ap.add_argument("--extra", type=Path, help="CSV con más posiciones (p. ej. data/web_posiciones.csv.gz de aprender.py)")
    ap.add_argument("--peso-extra", type=float, default=10.0, help="cuánto cuenta cada posición de --extra al entrenar")
    ap.add_argument("--todas", action="store_true", help="entrenar también con mates y posiciones no tranquilas")
    ap.add_argument("--sin-espejo", action="store_true", help="no duplicar el entrenamiento con los colores cambiados")
    ap.add_argument("--epocas", type=int, default=30)
    ap.add_argument("--lote", type=int, default=512)
    ap.add_argument("--capas", type=int, nargs="+", default=[256, 64])
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--l2", type=float, default=1e-5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--salida", type=Path, default=Path("modelos"))
    ap.add_argument("--linea-base", type=Path, default=Path("data/linea_base.json"))
    a = ap.parse_args(argv)

    # Comprobar la carpeta ANTES de entrenar: un nombre no válido no debe tirar minutos de trabajo
    a.salida.mkdir(parents=True, exist_ok=True)
    (a.salida / ".prueba").write_text("ok", encoding="utf-8")
    (a.salida / ".prueba").unlink()

    from tensorflow import keras

    keras.utils.set_random_seed(a.semilla)  # mismos pesos iniciales y mismo barajado en cada ejecución

    d = cargar(a.entrada)
    usar = para_entrenar(d, a.todas)
    ent = subconjunto(d, (d["grupo"] == "entrenamiento") & usar)
    val = subconjunto(d, (d["grupo"] == "validacion") & usar)
    pru = subconjunto(d, d["grupo"] == "prueba")  # la prueba incluye todo: se mide por tramos
    print(f"Entrenamiento: {len(ent['prob'])}  ·  validación: {len(val['prob'])}  ·  prueba: {len(pru['prob'])}"
          f"  ({'todas las posiciones' if a.todas else 'solo tranquilas sin mate'} para entrenar)")

    pru_x = None
    pe = np.ones(len(ent["prob"]), dtype=np.float32)
    if a.extra:
        x, repetidas = quitar_repetidas(cargar(a.extra), d["fen"])
        ux = para_entrenar(x, a.todas)
        ent_x = subconjunto(x, (x["grupo"] == "entrenamiento") & ux)
        pru_x = subconjunto(x, x["grupo"] == "prueba")
        print(f"Extra ({a.extra}): {len(x['fen'])} posiciones nuevas ({repetidas} ya estaban en la entrada)"
              f"  ·  entrenamiento: {len(ent_x['prob'])} con peso {a.peso_extra:g}"
              f"  ·  prueba: {len(pru_x['prob'])}  ·  validación: no se usa (la parada mira solo la de --entrada)")
        ent = juntar(ent, ent_x)
        pe = np.concatenate([pe, np.full(len(ent_x["prob"]), a.peso_extra, dtype=np.float32)])

    fens_e, ye = ent["fen"], ent["prob"]
    if not a.sin_espejo:  # solo el entrenamiento: validación y prueba se quedan como están
        fens_e, ye = con_espejo(fens_e, ye)
        pe = np.concatenate([pe, pe])  # la posición girada pesa lo mismo que la original
        print(f"Con la simetría de colores, el entrenamiento pasa a {len(ye)} posiciones")
    t0 = time.time()
    Xe, Xv, Xp = codificar_todas(fens_e), codificar_todas(val["fen"]), codificar_todas(pru["fen"])
    print(f"Codificadas en {time.time() - t0:.0f} s")

    red = crear_red(tuple(a.capas), a.dropout, a.l2, a.lr)
    red.summary()
    parar = keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    t0 = time.time()
    hist = red.fit(lotes(Xe, ye, a.lote, True, a.semilla, pe if a.extra else None), validation_data=lotes(Xv, val["prob"], a.lote, False, a.semilla),
                   epochs=a.epocas, callbacks=[parar], verbose=2, shuffle=False)  # ya se baraja en lotes()
    print(f"Entrenada en {(time.time() - t0) / 60:.1f} min · {len(hist.history['loss'])} épocas"
          f" (se queda con la de menor error de validación)")

    pred = red.predict(Xp.astype(np.float32), batch_size=4096, verbose=0).ravel()
    res = tabla(pru, pred, "Red (prueba)")
    res_x = None
    if pru_x is not None and len(pru_x["prob"]):
        pred_x = red.predict(codificar_todas(pru_x["fen"]).astype(np.float32), batch_size=4096, verbose=0).ravel()
        res_x = tabla(pru_x, pred_x, f"Red (prueba de {a.extra.name}; con pocas posiciones, mira el nº antes de sacar conclusiones)")

    if a.linea_base.exists():
        lb = json.loads(a.linea_base.read_text(encoding="utf-8"))
        print(f"\nComparación en prueba (MAE en puntos · MSE · correlación)")
        print(f"  {'tramo':<27} {'media':>21} {'material':>21} {'red':>21}")
        c = lambda r: f"{r['mae'] * 100:5.1f} · {r['mse']:.4f} · {'  –' if r.get('corr') is None else format(r['corr'], '.2f')}"
        for tramo in res:
            if tramo in lb["material"]:
                print(f"  {tramo:<27} {c(lb['media'][tramo]):>21} {c(lb['material'][tramo]):>21} {c(res[tramo]):>21}")
            else:
                print(f"  {tramo:<27} {'(repite linea_base.py)':>21} {'':>21} {c(res[tramo]):>21}")
    else:
        print(f"\n(No encuentro {a.linea_base}: ejecuta linea_base.py con la misma entrada para comparar.)")

    red.save(a.salida / "red.keras")
    (a.salida / "resultado.json").write_text(json.dumps({
        "entrada": str(a.entrada), "extra": str(a.extra) if a.extra else None, "peso_extra": a.peso_extra if a.extra else None,
        "todas": a.todas, "espejo": not a.sin_espejo, "capas": a.capas, "dropout": a.dropout, "l2": a.l2, "lr": a.lr,
        "epocas": len(hist.history["loss"]), "historial": {k: [float(x) for x in v] for k, v in hist.history.items()},
        "prueba": res, "prueba_extra": res_x,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nRed guardada en {a.salida / 'red.keras'}")


if __name__ == "__main__":
    main()
