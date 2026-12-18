"""Pruebas de aprender.py (fase 6) sin Stockfish: comprobar partidas de la web y reconstruir lo deshecho.
Necesitan python-chess (pip install chess); si no está, se saltan."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    import chess  # noqa: F401

    HAY_CHESS = True
except ImportError:
    HAY_CHESS = False

MATE_PASTOR = ["e4", "e5", "Bc4", "Nc6", "Qh5", "Nf6", "Qxf7#"]


def fila(jugadas, color="w", resultado="humano", motivo="mate", **extra):
    """Una fila como las que guarda la web. El bot valora (con un número cualquiera) solo sus jugadas."""
    bot_mueve_primero = color == "b"
    val = [0.1 if (i % 2 == 0) == bot_mueve_primero else None for i in range(len(jugadas))]
    f = {"id": 1, "version": "prueba", "resultado": resultado, "motivo": motivo, "color": color,
         "jugadas": " ".join(jugadas), "valoraciones": json.dumps(val), "num_jugadas": len(jugadas), "deshacer": 0}
    f.update(extra)
    return f


@unittest.skipUnless(HAY_CHESS, "falta python-chess: pip install chess")
class TestComprobar(unittest.TestCase):
    def test_partida_legal(self):
        import aprender

        p = aprender.comprobar(fila(MATE_PASTOR))
        self.assertEqual(len(p["tableros"]), len(MATE_PASTOR) + 1)
        self.assertTrue(p["tableros"][-1].is_checkmate())

    def test_descarta_lo_que_no_es_una_partida(self):
        import aprender

        casos = {
            "jugada ilegal": fila(["e4", "e5", "Qh5", "Qh5"], resultado="abandonada", motivo="abandono"),
            "mate que no es mate": fila(MATE_PASTOR[:-1] + ["Qh7"], motivo="mate"),
            "ganador al revés": fila(MATE_PASTOR, resultado="bot"),
            "terminada sin terminar": fila(["e4", "e5", "Nf3", "Nc6"], resultado="tablas", motivo="repeticion"),
            "valoración en jugada de la persona": {**fila(MATE_PASTOR), "valoraciones": json.dumps([0.1] * 7)},
            "num_jugadas no cuadra": {**fila(MATE_PASTOR), "num_jugadas": 3},
        }
        for nombre, f in casos.items():
            with self.subTest(nombre):
                with self.assertRaises(ValueError):
                    aprender.comprobar(f)

    def test_abandonada_a_medias_vale(self):
        import aprender

        aprender.comprobar(fila(["d4", "d5", "c4", "e6", "Nc3"], color="b", resultado="abandonada", motivo="abandono"))

    def test_lee_la_exportacion_de_wrangler_en_utf8_y_utf16(self):
        import aprender

        exportacion = [{"results": [fila(MATE_PASTOR)], "success": True, "meta": {}}]
        with tempfile.TemporaryDirectory() as d:
            for codif in ("utf-8", "utf-8-sig", "utf-16"):
                ruta = Path(d) / f"{codif}.json"
                ruta.write_text(json.dumps(exportacion), encoding=codif)
                self.assertEqual(aprender.leer_exportacion(ruta)[0]["jugadas"], " ".join(MATE_PASTOR))


@unittest.skipUnless(HAY_CHESS, "falta python-chess: pip install chess")
class TestRamas(unittest.TestCase):
    def test_reconstruye_lo_deshecho_en_orden(self):
        """Se simula la web: jugar, deshacer (se guarda lo quitado), seguir jugando, deshacer otra vez más atrás."""
        import aprender

        linea, ramas, vistas = [], [], []

        def jugar(*js):
            linea.extend(js)

        def deshacer(n):
            vistas.append(list(linea))  # lo que había antes de este «Deshacer»
            desde = len(linea) - n
            ramas.append({"desde": desde, "jugadas": linea[desde:], "valoraciones": [None] * n, "profundidades": [None] * n})
            del linea[desde:]

        jugar("e4", "e5", "Nf3", "Nc6", "Bc4", "Nd4")
        deshacer(2)                       # quita Bc4 Nd4
        jugar("Bb5", "a6")
        deshacer(2)                       # quita Bb5 a6
        deshacer(2)                       # quita Nf3 Nc6: ahora más atrás que la primera
        jugar("d4", "exd4")
        lineas = aprender.reconstruir_ramas(linea, ramas, deshacer=3)
        self.assertEqual(sorted(map(tuple, lineas)), sorted(map(tuple, vistas)))
        for l in lineas:
            aprender.reproducir(l)  # todas son legales

    def test_sin_todas_las_ramas_no_usa_ninguna(self):
        import aprender

        rama = {"desde": 2, "jugadas": ["Nf3", "Nc6"], "valoraciones": [None, None], "profundidades": [None, None]}
        self.assertEqual(aprender.reconstruir_ramas(["e4", "e5", "d4"], [rama], deshacer=2), [])
        self.assertEqual(aprender.reconstruir_ramas(["e4", "e5", "d4"], None, deshacer=0), [])

    def test_rama_que_no_encaja(self):
        import aprender

        rama = {"desde": 10, "jugadas": ["Nf3"], "valoraciones": [None], "profundidades": [None]}
        with self.assertRaises(ValueError):
            aprender.reconstruir_ramas(["e4", "e5"], [rama], deshacer=1)


@unittest.skipUnless(HAY_CHESS, "falta python-chess: pip install chess")
class TestReparto(unittest.TestCase):
    def test_una_partida_entera_va_al_mismo_grupo(self):
        """Si se repartiera por FEN, posiciones casi iguales de la misma partida caerían en entrenamiento y en
        prueba, y la prueba saldría mejor de lo que es (pasó: 7,8 puntos por FEN frente a 16,0 por partida)."""
        import csv
        import gzip

        import aprender
        from comun import cargar

        jugadas = ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Ba4", "Nf6", "O-O", "Be7", "Re1", "b5", "Bb3", "d6"]
        p = aprender.comprobar(fila(jugadas, resultado="abandonada", motivo="abandono", id=7))
        pos = aprender.posiciones([p])
        self.assertEqual({b.partida for b in pos.values()}, {7})
        with tempfile.TemporaryDirectory() as d:
            ruta = Path(d) / "web.csv.gz"
            with gzip.open(ruta, "wt", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=aprender.COLUMNAS)
                w.writeheader()
                for f, b in pos.items():
                    w.writerow({"fen": f, "turno": "w", "profundidad": 10, "cp_blancas": 0, "mate_blancas": "",
                                "prob_blancas": "0.5", "material": 0, "material_sin_peones": 0, "jugada": "",
                                "tranquila": 0, "grupo_clave": f"web-{b.partida}"})
            self.assertEqual(len(set(cargar(ruta)["grupo"])), 1)


if __name__ == "__main__":
    unittest.main()
