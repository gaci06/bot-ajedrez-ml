"""Pruebas del adaptador de Chipzen. Necesitan chipzen-bot; sin él, se saltan."""

import contextlib
import importlib.util
import io
import random
import sys
import time
import unittest
from pathlib import Path

import chess

CARPETA = Path(__file__).resolve().parent.parent / "chipzen_ajedrez"


def cargar(nombre, archivo):
    spec = importlib.util.spec_from_file_location(nombre, CARPETA / archivo)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def peticion(b, ventana, banco):
    return {
        "type": "turn_request", "request_id": "r", "seat": 0, "timeout_ms": ventana + banco,
        "valid_actions": ["move"],
        "state": {
            "phase": "move", "call": "move", "side": "white" if b.turn else "black", "variant": "standard",
            "ply": len(b.move_stack), "start_fen": b.root().fen(), "moves": [m.uci() for m in b.move_stack],
            "fen": b.fen(), "legal_moves": sorted(m.uci() for m in b.legal_moves),
            "clock": {"window_ms": ventana, "my_bank_ms": banco, "opp_bank_ms": banco},
            "board": [], "your_hole_cards": [], "pot": 0, "to_call": 0, "min_raise": 0, "max_raise": 0,
            "your_stack": 0, "opponent_stacks": [0],
        },
    }


@unittest.skipUnless(importlib.util.find_spec("chipzen"), "chipzen-bot no está instalado")
class TestChipzen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cargar("empaquetar", "empaquetar.py").copiar()
        sys.path.append(str(CARPETA))  # al final: `bot` tiene que seguir siendo el de la raíz
        cls.ad = cargar("adaptador_chipzen", "bot.py")
        cls.bot = cls.ad.BotAjedrez()

    def jugar(self, b, ventana=200, banco=0):
        estado = self.bot.parse_request(peticion(b, ventana, banco))
        with contextlib.redirect_stdout(io.StringIO()):
            t0 = time.perf_counter()
            m = self.bot.decide(estado).params["move"]
        return m, (time.perf_counter() - t0) * 1000

    def test_la_copia_del_motor_no_usa_tensorflow(self):
        self.assertNotIn("import keras", (CARPETA / "motor.py").read_text(encoding="utf-8"))

    def test_banco_nunca_se_vacia(self):
        banco = 60000
        for i in range(150):  # el peor caso: gastar el máximo en todas las jugadas
            _, maximo = self.ad.reloj.limites_ms(1000, banco, 150 - i, 150)
            banco -= max(0, maximo + 150 + 60 - 1000)
            self.assertGreaterEqual(banco, 0)

    def test_sin_banco_cabe_en_la_ventana(self):
        self.assertLess(self.ad.reloj.limites_ms(1000, 0, 100, 150)[1], 850)

    def test_respeta_el_maximo_y_no_toca_el_tablero(self):
        b = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/8/PPPP1PPP/RNBQK1NR w KQkq - 2 3")
        fen = b.fen()
        for gratis, maximo in ((100, 100), (100, 600)):
            t0 = time.perf_counter()
            m, _ = self.bot.buscador.pensar(b, gratis, maximo)
            self.assertLess((time.perf_counter() - t0) * 1000, maximo + 100)
            self.assertIn(m, b.legal_moves)
            self.assertEqual(b.fen(), fen)

    def test_mate_en_una_con_los_dos_colores(self):
        blancas = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
        self.assertEqual(self.jugar(blancas)[0], "a1a8")
        self.assertEqual(self.jugar(blancas.mirror())[0], "a8a1")

    def test_una_sola_jugada_responde_al_momento(self):
        b = chess.Board("k7/8/8/8/8/8/1r6/K7 w - - 0 1")
        self.assertEqual(b.legal_moves.count(), 1)
        self.assertLess(self.jugar(b, 1000, 60000)[1], 100)

    def test_conserva_el_historial(self):
        b = chess.Board()
        for m in ["g1f3", "g8f6", "f3g1", "f6g8"] * 2:
            b.push_uci(m)
        copia = self.ad.tablero(self.bot.parse_request(peticion(b, 1000, 0)))
        self.assertTrue(copia.is_repetition(3))

    def test_partida_contra_azar_sin_perder_por_tiempo(self):
        rng, b = random.Random(5), chess.Board()
        while not b.is_game_over(claim_draw=True) and b.ply() < 120:
            if b.turn == chess.BLACK:
                m, ms = self.jugar(b, 300, 0)
                self.assertLess(ms, 300)
                b.push_uci(m)
            else:
                b.push(rng.choice(list(b.legal_moves)))
        self.assertNotEqual(b.result(claim_draw=True), "1-0")


if __name__ == "__main__":
    unittest.main()
