"""Entrena una red como la de entrenar.py (773-256-32-1) con muchas más posiciones y en menos tiempo.

De las 773 entradas solo unas 30 valen 1, así que se guardan los números de esas entradas y no los ceros:
ocupa unas 10 veces menos y no hace falta GPU. Usa PyTorch (pip install torch). El resultado es un
pesos.npz como el de siempre, que leen bot.py y rapido.c.

Para que el bot calcule más rápido, la segunda capa tiene 32 neuronas (--capa2; rapido.c espera ese número) y
--l1 penaliza tener muchas neuronas activas en la primera, porque solo cuestan tiempo las que no valen 0.

    python entrenar_rapido.py --lichess data/salto20_600k.csv.gz --material data/material.csv.gz \\
        --partidas data/partidas_1.csv.gz data/partidas_2.csv.gz --salida modelos/rapida
"""

import argparse
import csv
import gzip
import json
import time
import zlib
from pathlib import Path

import numpy as np

from fen import PLANO

VACIA, MAX = 773, 38
GIRO = np.zeros(774, dtype=np.int16)  # la misma posición con los colores cambiados
for p in range(12):
    for s in range(64):
        GIRO[p * 64 + s] = ((p + 6) % 12) * 64 + (s ^ 56)
GIRO[769:773] = [771, 772, 769, 770]
GIRO[773] = 773


def activas(fen):
    campos = fen.split(" ")
    r, casilla = [], 56
    for c in campos[0]:
        if c == "/":
            casilla -= 16
        elif c.isdigit():
            casilla += int(c)
        else:
            r.append(PLANO[c] * 64 + casilla)
            casilla += 1
    if campos[1] == "w":
        r.append(768)
    r += [769 + i for i, x in enumerate("KQkq") if x in campos[2]]
    return r + [VACIA] * (MAX - len(r))


def girar(X):
    """Cambia los colores. La entrada 768 es «mueven blancas»: si estaba se quita, y si no, se pone."""
    Y = GIRO[X]
    blancas = (X == 768).any(1)
    Y[X == 768] = VACIA
    Y[~blancas, MAX - 1] = 768  # el último hueco siempre está libre: hay como mucho 37 entradas
    return Y


def a_prob(cp):
    return 1 / (1 + np.exp(-0.00368208 * np.asarray(cp, dtype=np.float32)))


def leer_partidas(rutas):
    """Se separan por partida, para no medir con posiciones casi iguales a las del entrenamiento."""
    X, y, val, vistas = [], [], [], set()
    for ruta in rutas:
        with (gzip.open if ruta.suffix == ".gz" else open)(ruta, "rt", encoding="utf-8") as f:
            for d in csv.DictReader(f):
                if d["cp"] is None:
                    continue
                clave = " ".join(d["fen"].split(" ")[:4])
                if clave in vistas:
                    continue
                vistas.add(clave)
                X.append(np.array(activas(d["fen"]), dtype=np.int16))
                y.append(int(d["cp"]))
                val.append(zlib.crc32(d["partida"].encode()) % 20 == 0)
    return np.array(X), a_prob(y), np.array(val)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lichess", type=Path, required=True)
    ap.add_argument("--material", type=Path)
    ap.add_argument("--partidas", type=Path, nargs="*", default=[])
    ap.add_argument("--epocas", type=int, default=25)
    ap.add_argument("--lote", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--capa2", type=int, default=32)
    ap.add_argument("--l1", type=float, default=2e-3)
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--salida", type=Path, required=True)
    a = ap.parse_args()

    import torch

    from comun import cargar

    torch.manual_seed(a.semilla)
    rng = np.random.default_rng(a.semilla)
    a.salida.mkdir(parents=True, exist_ok=True)

    X, y, prueba = [], [], {}
    for nombre, ruta in (("lichess", a.lichess), ("material", a.material)):
        if not ruta:
            continue
        d = cargar(ruta)
        piezas = np.array([sum(c.isalpha() for c in f.split(" ")[0]) for f in d["fen"]])
        usar = d["tranquila"] & ~d["mate"] & (piezas <= 32)  # en Lichess hay algún tablero inventado con más
        Z = np.array([activas(f) if u else [VACIA] * MAX for f, u in zip(d["fen"], usar)], dtype=np.int16)
        e, p = usar & (d["grupo"] == "entrenamiento"), usar & (d["grupo"] == "prueba")
        X.append(Z[e]); y.append(d["prob"][e].astype(np.float32))
        prueba[nombre] = (Z[p], d["prob"][p].astype(np.float32))
    if a.partidas:
        Z, q, v = leer_partidas(a.partidas)
        X.append(Z[~v]); y.append(q[~v])
        prueba["partidas"] = (Z[v], q[v])
    print("Entrenamiento:", {n: len(q) for n, q in zip(["lichess", "material", "partidas"], y)}, flush=True)
    X, y = np.concatenate(X), np.concatenate(y)
    X, y = np.concatenate([X, girar(X)]), np.concatenate([y, 1 - y])

    class Red(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w0 = torch.nn.EmbeddingBag(774, 256, mode="sum", padding_idx=VACIA)
            torch.nn.init.uniform_(self.w0.weight, -0.08, 0.08)
            self.w0.weight.data[VACIA] = 0
            self.b0 = torch.nn.Parameter(torch.full((256,), 0.1))
            self.l1, self.l2 = torch.nn.Linear(256, a.capa2), torch.nn.Linear(a.capa2, 1)

        def forward(self, x):
            h = torch.relu(self.w0(x) + self.b0)
            return self.l2(torch.relu(self.l1(h))).squeeze(1), h

    red = Red()
    opt = torch.optim.AdamW(red.parameters(), lr=a.lr, weight_decay=1e-3)
    pasos = a.epocas * (len(y) // a.lote)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=pasos, pct_start=0.05)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y.astype(np.float32))

    def medir():
        r = {}
        red.eval()
        with torch.no_grad():
            for n, (Z, q) in prueba.items():
                p = np.concatenate([torch.sigmoid(red(torch.from_numpy(Z[i:i + 8192]).int())[0]).numpy()
                                    for i in range(0, len(Z), 8192)])
                r[n] = {"n": len(q), "mae": float(abs(p - q).mean() * 100), "mse": float(((p - q) ** 2).mean()),
                        "corr": float(np.corrcoef(p, q)[0, 1])}
        red.train()
        return r

    historial = []
    for ep in range(1, a.epocas + 1):
        t0, orden, suma, n = time.time(), torch.from_numpy(rng.permutation(len(y))), 0.0, 0
        for i in range(0, len(y) - a.lote + 1, a.lote):
            j = orden[i:i + a.lote]
            salida, h = red(Xt[j].int())
            perdida = ((torch.sigmoid(salida) - yt[j]) ** 2).mean()
            opt.zero_grad()
            (perdida + a.l1 * h.mean()).backward()
            opt.step()
            plan.step()
            suma += perdida.item(); n += 1
        r = medir()
        historial.append({"epoca": ep, "mse_entrenamiento": suma / n, **r})
        print(f"{ep:>3}  entrenamiento {suma / n:.4f}  " + "  ".join(
            f"{k}: {v['mae']:.2f} · {v['mse']:.4f} · {v['corr']:.3f}" for k, v in r.items()) + f"  {time.time() - t0:.0f} s", flush=True)

    g = lambda t: t.detach().numpy().astype(np.float32)
    np.savez(a.salida / "pesos.npz", W0=g(red.w0.weight)[:773], b0=g(red.b0), W1=g(red.l1.weight).T.copy(), b1=g(red.l1.bias),
             W2=g(red.l2.weight).T.copy(), b2=g(red.l2.bias))
    (a.salida / "resultado.json").write_text(json.dumps({"argumentos": {k: str(v) for k, v in vars(a).items()},
                                                         "historial": historial}, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
