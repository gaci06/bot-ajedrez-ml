"""Decide cuánto pensar cada jugada y analiza después en qué se fue el tiempo.

El reloj de Chipzen da 1 s gratis por jugada y un banco de 60 s para toda la partida.
  1. El tiempo gratis se usa siempre entero.
  2. Al acabarse, y otra vez antes de cada profundidad nueva, se estima cuánto tardará la que toca a partir
     de lo que tardó la anterior. Solo se gasta banco si cabe entera, o si la mejor jugada acaba de cambiar
     (posición dudosa). Así puede avanzar ninguna, una o varias profundidades. Si no, se responde.
  3. Si se corta a medias, vale lo ya mirado: la mejor jugada anterior se mira siempre la primera, así
     que otra solo la sustituye si se ha comprobado que es mejor a más profundidad.

Analizar el log de una o varias partidas:
    python chipzen_ajedrez/reloj.py partida.log
"""

import json
import math
import sys
import time

RESERVA_MS = 3000   # banco que no se reparte, por si la red o el procesador van lentos
COLCHON_MS = 60     # lo que puede tardar el buscador en darse cuenta de que se acabó el tiempo
MINIMO_MS = 50
REPARTO = 16        # una jugada puede gastar como mucho 1/16 del banco disponible
FACTOR = 5.0        # cuántas veces más tarda cada profundidad que la anterior, hasta que se mide


def limites_ms(ventana, banco, jugadas_restantes, margen):
    """(gratis, máximo) en ms: lo que no cuesta banco y el tope de esta jugada."""
    gratis = max(MINIMO_MS, ventana - margen - COLCHON_MS)
    reparto = max(1, min(REPARTO, jugadas_restantes or REPARTO))
    return gratis, gratis + max(0, banco - RESERVA_MS) / reparto


def crear_buscador(motor, base=None):
    """El buscador de bot.py con este control de tiempo. Recibe el módulo para no importarlo dos veces."""

    class BuscadorConReloj(base or motor.Buscador):
        def __init__(self, ev, prof_max):
            super().__init__(ev, prof_max)
            self.factor = FACTOR
            self.uso_banco = False
            self.extra = 0  # profundidades completas terminadas con tiempo del banco

        def ahora(self):
            return time.perf_counter()

        def _reloj(self):
            if self.nodos & 31 or self.ahora() <= self.limite:
                return
            if self.limite < self.maximo and self._merece_banco():
                self.limite, self.uso_banco = self.maximo, True
                return
            raise motor.SinTiempo

        def _merece_banco(self):
            return self.dudosa or self.inicio_prof + self.factor * self.coste_anterior <= self.maximo

        def _raiz(self, board, prof, primera):
            """Como la de bot.py, pero guarda la mejor jugada según avanza, por si se corta."""
            self.tope_jaques = 2 * prof
            jugadas = motor.ordenar(board, board.legal_moves)
            if primera in jugadas:
                jugadas.remove(primera)
                jugadas.insert(0, primera)
            self.parcial = None
            mejor, mejor_s = None, -math.inf
            for m in jugadas:
                board.push(m)
                s = -self.negamax(board, prof - 1, -math.inf, -mejor_s, 1)
                board.pop()
                if s > mejor_s:
                    mejor, mejor_s = m, s
                    self.parcial = (m, s)
            return mejor, mejor_s

        def pensar(self, board, gratis_ms, maximo_ms):
            """(jugada, valoración). La profundidad 1 se completa siempre, para tener una respuesta."""
            board = board.copy()  # al cortar quedan jugadas sin deshacer
            self.nodos, self.uso_banco, self.dudosa, self.extra = 0, False, False, 0
            t0 = self.ahora()
            self.limite = self.maximo = math.inf
            mejor, valor = self._raiz(board, 1, None)
            self.alcanzada = 1
            self.limite, self.maximo = t0 + gratis_ms / 1000, t0 + maximo_ms / 1000
            self.coste_anterior = self.ahora() - t0
            for prof in range(2, self.profundidad + 1):
                if abs(valor) >= motor.MATE - 1:
                    break  # mate a favor o en contra ya calculado
                self.inicio_prof = self.ahora()
                if self.uso_banco and not self._merece_banco():
                    break
                try:
                    nueva, valor = self._raiz(board, prof, mejor)
                except motor.SinTiempo:
                    if self.parcial:
                        mejor, valor = self.parcial
                    break
                coste = self.ahora() - self.inicio_prof
                if prof >= 3 and self.coste_anterior > 0.005:  # media móvil, sin valores absurdos
                    self.factor = 0.7 * self.factor + 0.3 * min(12, max(2, coste / self.coste_anterior))
                self.coste_anterior, self.dudosa = coste, nueva != mejor
                mejor, self.alcanzada = nueva, prof
                self.extra += self.uso_banco
            return mejor, valor

    return BuscadorConReloj


# ---------- Análisis de los logs ----------

def leer(ruta):
    jugadas = []
    with open(ruta, encoding="utf-8", errors="replace") as f:
        for linea in f:
            inicio = linea.find('{"evento"')  # Chipzen puede poner algo delante
            if inicio < 0:
                continue
            try:
                d = json.loads(linea[inicio:])
            except ValueError:
                continue
            if d["evento"] == "jugada":
                jugadas.append(d)
    return jugadas


def analizar(ruta, ventana=1000):
    js = leer(ruta)
    if not js:
        print(f"{ruta}: no hay jugadas del bot")
        return
    print(f"\n{ruta}\n{'jugada':>12} {'ms':>6} {'de más':>7} {'banco':>7} {'prof':>5} {'valor':>7}")
    for i, d in enumerate(js):
        # Lo que cobró Chipzen (red incluida) es lo que baja el banco hasta el turno siguiente
        cobrado = d["banco_ms"] - js[i + 1]["banco_ms"] if i + 1 < len(js) else max(0, d["ms"] - ventana)
        valor = "" if d["valoracion"] is None else f"{d['valoracion']:+.2f}"
        print(f"{d['ply'] // 2 + 1:>5}. {d['jugada']:<5} {d['ms']:>6} {cobrado:>7} {d['banco_ms']:>7} "
              f"{d['profundidad']:>5} {valor:>7}")
    pensadas = [d for d in js if d["nodos"]]
    seg = sum(d["ms"] for d in pensadas) / 1000
    print(f"\n{len(js)} jugadas · {sum(d['ms'] > ventana for d in js)} pasaron de {ventana} ms · "
          f"banco antes de la última: {js[-1]['banco_ms'] / 1000:.1f} s")
    if pensadas:
        print(f"Profundidad media: {sum(d['profundidad'] for d in pensadas) / len(pensadas):.2f} · "
              f"{sum(d['nodos'] for d in pensadas) / max(seg, 0.001):.0f} nodos/s")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for r in sys.argv[1:]:
        analizar(r)
