"""Pruebas del bot. Necesitan python-chess (pip install chess); si no está, se saltan."""

import contextlib
import io
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    import chess  # noqa: F401

    HAY_CHESS = True
except ImportError:
    HAY_CHESS = False


@unittest.skipUnless(HAY_CHESS, "falta python-chess: pip install chess")
class TestBot(unittest.TestCase):
    def test_codificacion_igual_que_la_del_entrenamiento(self):
        """Si el bot codificara distinto que entrenar.py, la red vería otra cosa y jugaría a ciegas."""
        import bot
        from fen import codificar

        rng = random.Random(3)
        for _ in range(30):
            b = chess.Board()
            for _ in range(rng.randint(0, 60)):
                if b.is_game_over():
                    break
                b.push(rng.choice(list(b.legal_moves)))
                self.assertTrue(np.array_equal(bot.codificar_tablero(b), codificar(b.fen())), b.fen())

    def test_atajo_de_la_primera_capa_igual_que_la_red_completa(self):
        import bot

        rng = np.random.default_rng(0)
        capas = [773, 16, 8, 1]
        pesos = {}
        for i in range(3):
            pesos[f"W{i}"] = rng.normal(size=(capas[i], capas[i + 1])).astype(np.float32) * 0.1
            pesos[f"b{i}"] = rng.normal(size=capas[i + 1]).astype(np.float32) * 0.1
        with tempfile.TemporaryDirectory() as d:
            np.savez(Path(d) / "pesos.npz", **pesos)
            ev = bot.EvalRed(Path(d))
        b = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
        x = bot.codificar_tablero(b).astype(np.float32)
        h = np.maximum(x @ pesos["W0"] + pesos["b0"], 0)
        h = np.maximum(h @ pesos["W1"] + pesos["b1"], 0)
        esperado = 1 / (1 + np.exp(-(h @ pesos["W2"] + pesos["b2"])[0]))
        self.assertAlmostEqual(ev(b), float(esperado), places=5)

    def test_ve_el_mate_en_uno(self):
        import bot

        b = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
        m, s = bot.Buscador(bot.EvalMaterial(), 2).elegir(b)
        self.assertEqual(m.uci(), "a1a8")
        self.assertGreater(s, 9)

    def test_captura_la_dama_gratis_y_no_cuelga_la_suya(self):
        import bot

        b = chess.Board("4k3/8/8/3q4/8/8/3R4/4K3 w - - 0 1")  # la torre de d2 gana la dama de d5
        m, _ = bot.Buscador(bot.EvalMaterial(), 2).elegir(b)
        self.assertEqual(m.uci(), "d2d5")
        b = chess.Board("4k3/8/8/8/8/2p5/8/Q3K3 w - - 0 1")  # Qxc3 es gratis; Qa5? no gana nada
        m, _ = bot.Buscador(bot.EvalMaterial(), 2).elegir(b)
        self.assertEqual(m.uci(), "a1c3")

    def test_torneo_corto_funciona(self):
        import bot

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            bot.main(["torneo", "--a", "material", "--b", "azar", "--partidas", "2", "--profundidad", "1", "--max-plies", "40"])
        self.assertIn("2 partidas", buf.getvalue())

    def test_con_tiempo_no_toca_el_tablero_y_respeta_el_limite(self):
        """Si se corta la búsqueda a mitad, el tablero de la partida tiene que quedar igual."""
        import time

        import bot

        b = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
        antes = b.fen(), len(b.move_stack)
        buscador = bot.Buscador(bot.EvalMaterial(), 20, tiempo=0.2)
        t0 = time.perf_counter()
        m, _ = buscador.elegir(b)
        self.assertLess(time.perf_counter() - t0, 1.0)  # 0,2 s + lo que tarde la profundidad 1
        self.assertEqual((b.fen(), len(b.move_stack)), antes)
        self.assertIn(m, b.legal_moves)
        self.assertGreaterEqual(buscador.alcanzada, 1)

    def test_con_tiempo_en_un_final_busca_mas_hondo(self):
        """Con pocas piezas, 0,5 s dan para bastante más que la profundidad 2 fija."""
        import bot

        b = chess.Board("8/8/7K/8/3k1p2/5P2/8/8 w - - 7 59")  # partida 6 del portfolio
        buscador = bot.Buscador(bot.EvalMaterial(), 20, tiempo=0.5)
        buscador.elegir(b)
        self.assertGreaterEqual(buscador.alcanzada, 4)

    def test_con_tiempo_ve_el_mate_en_uno(self):
        import bot

        b = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
        m, s = bot.Buscador(bot.EvalMaterial(), 20, tiempo=0.5).elegir(b)
        self.assertEqual(m.uci(), "a1a8")
        self.assertGreater(s, 9)

    def test_ve_el_mate_en_tres_a_profundidad_4(self):
        """Hace falta la extensión de jaque: sin ella, un mate en 3 necesita profundidad 5."""
        import bot

        b = chess.Board("7K/8/8/3q2p1/1p1k1pr1/4n3/8/3q4 b - - 5 128")
        _, s = bot.Buscador(bot.EvalMaterial(), 4).elegir(b)
        self.assertGreater(s, bot.MATE - 1)

    def test_rey_solo_vale_mas_en_la_esquina(self):
        import bot

        centro = bot.puntuar(chess.Board("8/8/8/3k4/8/3K4/8/7R w - - 0 1"), bot.EvalMaterial())
        esquina = bot.puntuar(chess.Board("k7/8/1K6/8/8/8/8/7R w - - 0 1"), bot.EvalMaterial())
        self.assertGreater(esquina, centro)
        self.assertLess(bot.puntuar(chess.Board("8/8/8/3k4/8/3K4/8/7R b - - 0 1"), bot.EvalMaterial()), 0)
        self.assertIsNone(bot.rey_solo(chess.Board()))

    def test_si_empatan_corona_a_dama(self):
        """d1=D y d1=T valen lo mismo (el alfil de g4 se come la pieza nueva y el de c2 recaptura).
        Antes, en la web, el empate lo ganaba la torre por el orden de generación de chess.js."""
        import bot

        b = chess.Board("6k1/p7/8/8/6B1/4K2P/P1bp4/8 b - - 0 1")
        m, _ = bot.Buscador(bot.EvalMaterial(), 2).elegir(b)
        self.assertEqual(m.uci(), "d2d1q")
        ordenadas = bot.ordenar(b, [mv for mv in b.legal_moves if mv.promotion])
        self.assertEqual([chess.piece_symbol(mv.promotion) for mv in ordenadas], ["q", "r", "b", "n"])

    def test_elo(self):
        import bot

        self.assertIn("+0 Elo", bot.elo(5, 10))
        self.assertIn("no se puede estimar", bot.elo(10, 10))


if __name__ == "__main__":
    unittest.main()
