"""Pruebas de la fase 1. Ejecutar desde la carpeta del proyecto: python -m unittest -v"""

import gzip
import csv
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import datos  # noqa: E402
from fen import (N_CARACTERISTICAS, PLANO, casillas, codificar, en_jaque, es_captura, es_tranquila, espejo,  # noqa: E402
                 material, material_sin_peones)

INICIAL = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -"


def fen_aleatorio(rng: random.Random) -> str:
    """Posición inicial a la que se le quitan piezas al azar (nunca los reyes)."""
    cas = casillas(INICIAL)
    for c in [c for c, p in cas.items() if p.lower() != "k"]:
        if rng.random() < 0.4:
            del cas[c]
    filas = []
    for fila in range(7, -1, -1):
        s, vacias = "", 0
        for col in range(8):
            p = cas.get(fila * 8 + col)
            if p:
                s += (str(vacias) if vacias else "") + p
                vacias = 0
            else:
                vacias += 1
        filas.append(s + (str(vacias) if vacias else ""))
    return f"{'/'.join(filas)} {rng.choice('wb')} - -"


def lineas_sinteticas(n: int, perspectiva: str, semilla: int = 1):
    """Líneas con el formato de Lichess y cp ≈ 100 × material (+ ruido)."""
    rng = random.Random(semilla)
    for _ in range(n):
        fen = fen_aleatorio(rng)
        cp = 100 * material(fen) + rng.gauss(0, 50)
        if perspectiva == "bando que mueve" and fen.split()[1] == "b":
            cp = -cp
        yield json.dumps({"fen": fen, "evals": [{"depth": 25, "knodes": 1, "pvs": [{"cp": round(cp), "line": ""}]}]})


class TestFen(unittest.TestCase):
    def test_posicion_inicial(self):
        cas = casillas(INICIAL)
        self.assertEqual(len(cas), 32)
        self.assertEqual(cas[4], "K")   # e1
        self.assertEqual(cas[60], "k")  # e8
        self.assertEqual(cas[0], "R")   # a1
        self.assertEqual(cas[63], "r")  # h8
        self.assertEqual(material(INICIAL), 0)
        self.assertEqual(material_sin_peones(INICIAL), 62)

    def test_material_sin_dama_negra(self):
        self.assertEqual(material("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq -"), 9)

    def test_codificar(self):
        v = codificar(INICIAL)
        self.assertEqual(v.shape, (N_CARACTERISTICAS,))
        self.assertEqual(int(v.sum()), 32 + 1 + 4)  # piezas + turno blanco + 4 enroques
        self.assertEqual(v[PLANO["K"] * 64 + 4], 1)
        self.assertEqual(codificar(INICIAL.replace(" w ", " b "))[768], 0)

    def test_fen_roto(self):
        with self.assertRaises(ValueError):
            casillas("8/8/8 w - -")
        with self.assertRaises(ValueError):
            casillas("9/8/8/8/8/8/8/8 w - -")


class TestTranquila(unittest.TestCase):
    def test_jaque(self):
        self.assertFalse(en_jaque(INICIAL))
        # 1.f3 e5 2.g4 Qh4#: blancas en jaque (mate)
        self.assertTrue(en_jaque("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq -"))
        # caballo blanco en f6 da jaque al rey de e8
        self.assertTrue(en_jaque("4k3/8/5N2/8/8/8/8/4K3 b - -"))
        # peón blanco en d7 da jaque; uno en e7 no
        self.assertTrue(en_jaque("4k3/3P4/8/8/8/8/8/4K3 b - -"))
        self.assertFalse(en_jaque("4k3/4P3/8/8/8/8/8/4K3 b - -"))
        # torre tapada por una pieza propia: no hay jaque
        self.assertFalse(en_jaque("4k3/4p3/8/8/8/8/8/4RK2 b - -"))

    def test_captura(self):
        tras_e4_d5 = "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq d6"
        self.assertTrue(es_captura(tras_e4_d5, "e4d5"))
        self.assertFalse(es_captura(tras_e4_d5, "e4e5"))
        self.assertTrue(es_captura("4k3/8/8/3pP3/8/8/8/4K3 w - d6", "e5d6"))  # al paso
        self.assertFalse(es_captura("4k3/8/8/8/8/8/8/4K2R w K -", "e1h1"))   # enroque en formato Chess960

    def test_tranquila(self):
        self.assertTrue(es_tranquila(INICIAL, "e2e4"))
        self.assertFalse(es_tranquila("4k3/P7/8/8/8/8/8/4K3 w - -", "a7a8q"))  # coronación
        self.assertFalse(es_tranquila("4k3/8/5N2/8/8/8/8/4K3 b - -", "e8e7"))  # en jaque
        self.assertFalse(es_tranquila(INICIAL, None))


class TestDatos(unittest.TestCase):
    def test_prob(self):
        self.assertAlmostEqual(datos.cp_a_prob(0), 0.5)
        self.assertGreater(datos.cp_a_prob(300), 0.7)
        self.assertAlmostEqual(datos.cp_a_prob(300) + datos.cp_a_prob(-300), 1)

    def test_elige_la_evaluacion_mas_profunda(self):
        obj = {"evals": [{"depth": 20, "pvs": [{"cp": 10}]}, {"depth": 36, "pvs": [{"cp": 311}, {"cp": 200}]}]}
        self.assertEqual(datos.elegir_evaluacion(obj), (36, 311, None, None))
        obj["evals"][1]["pvs"][0]["line"] = "g2e4 f7f5"
        self.assertEqual(datos.elegir_evaluacion(obj)[3], "g2e4")
        self.assertIsNone(datos.elegir_evaluacion({"evals": []}))

    def test_descartes(self):
        lineas = [
            json.dumps({"fen": INICIAL, "evals": [{"depth": 30, "pvs": [{"cp": 20}]}]}),
            json.dumps({"fen": INICIAL, "evals": [{"depth": 30, "pvs": [{"cp": 20}]}]}),  # repetida
            json.dumps({"fen": INICIAL.replace(" w ", " b "), "evals": [{"depth": 5, "pvs": [{"cp": 20}]}]}),  # poco profunda
            json.dumps({"fen": "8/8 w - -", "evals": []}),  # FEN roto
            "esto no es JSON",
            json.dumps({"fen": "4k3/8/8/8/8/8/8/R3K3 w - -", "evals": [{"depth": 40, "pvs": [{"mate": 3}]}]}),
        ]
        filas, desc = datos.leer(lineas, n=100, profundidad_min=20)
        self.assertEqual(len(filas), 2)
        self.assertEqual(desc["repetida"], 1)
        self.assertEqual(desc["profundidad < 20"], 1)
        self.assertEqual(desc["línea o FEN no válido"], 2)

    def test_detecta_perspectiva_blancas(self):
        filas, _ = datos.leer(lineas_sinteticas(2000, "blancas"), 2000, 20)
        self.assertEqual(datos.comprobar_perspectiva(filas)["veredicto"], "blancas")

    def test_detecta_perspectiva_bando_que_mueve(self):
        filas, _ = datos.leer(lineas_sinteticas(2000, "bando que mueve"), 2000, 20)
        self.assertEqual(datos.comprobar_perspectiva(filas)["veredicto"], "bando que mueve")

    def test_a_blancas(self):
        f = {"turno": "b", "cp": 150, "mate": None}
        self.assertEqual(datos.a_blancas(f, "bando que mueve"), (-150, None))
        self.assertEqual(datos.a_blancas(f, "blancas"), (150, None))

    def test_de_principio_a_fin(self):
        """Con evaluaciones desde el bando que mueve, el CSV debe quedar todo desde blancas."""
        with tempfile.TemporaryDirectory() as d:
            origen = Path(d) / "muestra.jsonl"
            origen.write_text("\n".join(lineas_sinteticas(1000, "bando que mueve", semilla=7)), encoding="utf-8")
            salida = Path(d) / "out.csv.gz"
            datos.main(["--origen", str(origen), "--n", "500", "--salida", str(salida)])
            with gzip.open(salida, "rt", encoding="utf-8") as fh:
                filas = list(csv.DictReader(fh))
        self.assertEqual(len(filas), 500)
        # Desde blancas: más material blanco ⇒ prob_blancas > 0,5, mueva quien mueva
        claras = [f for f in filas if abs(int(f["material"])) >= 3]
        aciertos = sum((int(f["material"]) > 0) == (float(f["prob_blancas"]) > 0.5) for f in claras)
        self.assertGreater(aciertos / len(claras), 0.95)


if __name__ == "__main__":
    unittest.main()


class TestEda(unittest.TestCase):
    def test_eda_de_principio_a_fin(self):
        import contextlib
        import io as _io

        import eda

        lineas = list(lineas_sinteticas(800, "blancas", semilla=3))
        lineas.append(json.dumps({"fen": "4k3/8/8/8/8/8/8/R3K3 w - -", "evals": [{"depth": 40, "pvs": [{"mate": 3}]}]}))
        with tempfile.TemporaryDirectory() as d:
            origen = Path(d) / "m.jsonl"
            origen.write_text("\n".join(lineas), encoding="utf-8")
            csvgz = Path(d) / "p.csv.gz"
            salida = Path(d) / "eda"
            buf = _io.StringIO()
            with contextlib.redirect_stdout(buf):
                datos.main(["--origen", str(origen), "--n", "1000", "--salida", str(csvgz)])
                eda.main(["--entrada", str(csvgz), "--salida", str(salida)])
            texto = buf.getvalue()
            self.assertIn("con mate:", texto)
            self.assertIn("correlación material–probabilidad", texto)
            self.assertEqual(len(list(salida.glob("*.png"))), 3)


class TestLineaBase(unittest.TestCase):
    def test_particion_estable_y_proporciones(self):
        from comun import grupo

        rng = random.Random(5)
        fens = [fen_aleatorio(rng) for _ in range(5000)]
        self.assertEqual([grupo(f) for f in fens], [grupo(f) for f in fens])  # siempre igual
        prop = sum(grupo(f) == "entrenamiento" for f in set(fens)) / len(set(fens))
        self.assertAlmostEqual(prop, 0.8, delta=0.03)

    def test_ajusta_k_conocido(self):
        import numpy as np

        from linea_base import ajustar_k, prob_material

        m = np.arange(-9, 10, dtype=float).repeat(20)
        self.assertAlmostEqual(ajustar_k(m, prob_material(m, 0.4)), 0.4, places=3)

    def test_de_principio_a_fin(self):
        import contextlib
        import io as _io

        import linea_base

        with tempfile.TemporaryDirectory() as d:
            origen = Path(d) / "m.jsonl"
            origen.write_text("\n".join(lineas_sinteticas(3000, "blancas", semilla=9)), encoding="utf-8")
            csvgz, res = Path(d) / "p.csv.gz", Path(d) / "lb.json"
            buf = _io.StringIO()
            with contextlib.redirect_stdout(buf):
                datos.main(["--origen", str(origen), "--n", "3000", "--salida", str(csvgz)])
                linea_base.main(["--entrada", str(csvgz), "--resultado", str(res)])
            r = json.loads(res.read_text(encoding="utf-8"))
        # En los datos sintéticos la evaluación ES el material: el material tiene que ganar a la media
        self.assertLess(r["material"]["todas"]["mae"], r["media"]["todas"]["mae"] / 3)


class TestEntrenar(unittest.TestCase):
    """Solo lo que no necesita TensorFlow: qué se usa para entrenar y cómo se codifica."""

    def test_filtro_y_codificacion(self):
        import numpy as np

        import entrenar

        d = {"prob": np.array([0.5, 1.0, 0.6]), "mate": np.array([False, True, False]),
             "tranquila": np.array([True, True, False])}
        self.assertEqual(entrenar.para_entrenar(d, todas=False).tolist(), [True, False, False])
        self.assertEqual(entrenar.para_entrenar(d, todas=True).tolist(), [True, True, True])
        X = entrenar.codificar_todas(np.array([INICIAL, INICIAL]))
        self.assertEqual(X.shape, (2, N_CARACTERISTICAS))
        self.assertEqual(X.dtype, np.uint8)
        self.assertEqual(int(X[0].sum()), 37)


class TestEspejo(unittest.TestCase):
    def test_inicial_es_su_propio_espejo_salvo_el_turno(self):
        self.assertEqual(espejo(INICIAL), INICIAL.replace(" w ", " b "))

    def test_propiedades(self):
        rng = random.Random(11)
        for _ in range(300):
            f = fen_aleatorio(rng)
            e = espejo(f)
            self.assertEqual(espejo(e), f)                # dos veces = la original
            self.assertEqual(material(e), -material(f))   # el material cambia de bando
            self.assertNotEqual(e.split()[1], f.split()[1])
            self.assertEqual(int(codificar(e)[:768].sum()), int(codificar(f)[:768].sum()))

    def test_enroque_y_al_paso(self):
        f = "r3k2r/8/8/3pP3/8/8/8/R3K3 w Qkq d6"
        self.assertEqual(espejo(f), "r3k3/8/8/8/3Pp3/8/8/R3K2R b KQq d3")

    def test_con_espejo_en_entrenar(self):
        import numpy as np

        import entrenar

        fens, p = entrenar.con_espejo(np.array([INICIAL]), np.array([0.6]))
        self.assertEqual(len(fens), 2)
        self.assertAlmostEqual(float(p[1]), 0.4)


class TestMetricas(unittest.TestCase):
    def test_constante_no_tiene_correlacion(self):
        import numpy as np

        from comun import metricas

        real = np.array([0.4, 0.5, 0.6, 0.55])
        self.assertIsNone(metricas(real, np.full(4, 0.5))["corr"])
        self.assertAlmostEqual(metricas(real, real)["corr"], 1.0)
        self.assertAlmostEqual(metricas(real, real)["mae"], 0.0)
