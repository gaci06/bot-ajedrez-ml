"""Fase 6: aprender de las partidas jugadas contra el bot en la web (gonzalogacimartin.dev/bot/).

Lee la exportación de la base de datos D1 del portfolio y:
  1. Comprueba cada partida jugada a jugada con python-chess. Cualquiera puede enviar datos a
     /api/partida (la web solo comprueba el formato), así que lo que no sea una partida legal
     desde la posición inicial se descarta y se dice por qué.
  2. Reconstruye todas las posiciones: las de la partida y las de cada «Deshacer» (las ramas).
  3. Evalúa cada posición con la RED SOLA (sin búsqueda) y con Stockfish. La valoración guardada en
     la web es la de la búsqueda minimax, que mezcla el error de la red con el de la búsqueda: para
     saber dónde se equivoca la red hay que volver a pasarle la posición.
  4. Guarda:
       data/web_posiciones.csv.gz  mismo formato que datos.py, listo para entrenar
       data/web_errores.csv        cada posición con red, Stockfish y error, de mayor a menor error
     y enseña en pantalla las jugadas del bot que más perdieron según Stockfish.

Las evaluaciones de Stockfish se reutilizan entre ejecuciones (se leen de web_posiciones.csv.gz si
se hicieron a la misma profundidad o más), así que volver a ejecutarlo con partidas nuevas solo
evalúa las posiciones nuevas.

Uso (desde la carpeta del bot, con la exportación hecha en la del portfolio):
    npx wrangler d1 execute portfolio-bot --remote --json --command "SELECT * FROM partidas" > partidas.json
    python aprender.py --partidas ..\\Portfolio\\partidas.json --stockfish C:\\ruta\\stockfish.exe
    python aprender.py ... --profundidad 20 --version red-espejo600k-t1
"""

import argparse
import csv
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

import chess
import chess.engine

from comun import grupo
from datos import cp_a_prob
from fen import es_tranquila, material, material_sin_peones

COLUMNAS = ["fen", "turno", "profundidad", "cp_blancas", "mate_blancas", "prob_blancas", "material",
            "material_sin_peones", "jugada", "tranquila", "grupo_clave"]
# grupo_clave = "web-<id de la primera partida en la que salió>": comun.cargar reparte por ella y no por el FEN,
# así una partida entera va a entrenamiento, a validación o a prueba (sus posiciones se parecen mucho entre sí).


# ---------- 1. Leer y comprobar ----------

def leer_exportacion(ruta: Path) -> list[dict]:
    """Filas de la tabla `partidas`. Acepta la salida de `wrangler d1 execute --json` ([{results: [...]}])
    o una lista de filas. La redirección `>` de Windows PowerShell 5 guarda en UTF-16: también vale."""
    crudo = ruta.read_bytes()
    texto = crudo.decode("utf-16") if crudo[:2] in (b"\xff\xfe", b"\xfe\xff") else crudo.decode("utf-8-sig")
    datos = json.loads(texto)
    if isinstance(datos, list) and datos and isinstance(datos[0], dict) and "results" in datos[0]:
        return [fila for bloque in datos for fila in bloque["results"]]
    if isinstance(datos, list):
        return datos
    raise SystemExit(f"{ruta} no parece una exportación de la tabla partidas")


def reproducir(jugadas: list[str], board: chess.Board | None = None) -> list[chess.Board]:
    """Tableros ANTES de cada jugada (y uno más, el final). ValueError si alguna jugada no es legal."""
    b = board.copy() if board else chess.Board()
    tableros = [b.copy()]
    for i, san in enumerate(jugadas):
        try:
            b.push_san(san)
        except ValueError as e:
            raise ValueError(f"jugada {i + 1} ({san}) no es legal") from e
        tableros.append(b.copy())
    return tableros


def json_o_none(valor):
    return None if valor is None or valor == "" else json.loads(valor)


def comprobar(fila: dict) -> dict:
    """Devuelve la partida lista para usar o lanza ValueError con el motivo para descartarla."""
    jugadas = (fila.get("jugadas") or "").split()
    if not jugadas:
        raise ValueError("sin jugadas")
    if fila.get("num_jugadas") != len(jugadas):
        raise ValueError("num_jugadas no cuadra")
    if fila.get("color") not in ("w", "b"):
        raise ValueError("color")
    valoraciones = json.loads(fila["valoraciones"])
    profundidades = json_o_none(fila.get("profundidades"))
    if len(valoraciones) != len(jugadas) or (profundidades is not None and len(profundidades) != len(jugadas)):
        raise ValueError("valoraciones o profundidades de otra longitud")
    tableros = reproducir(jugadas)
    bot = chess.BLACK if fila["color"] == "w" else chess.WHITE
    # El bot valora sus propias jugadas y solo esas: si hay valoración en una jugada de la persona, o falta
    # en una del bot, no la ha generado la web.
    for i, v in enumerate(valoraciones):
        if (tableros[i].turn == bot) != (v is not None):
            raise ValueError(f"valoración en la jugada {i + 1} que no cuadra con quién movía")
    fin = tableros[-1]
    if fila["motivo"] == "mate":
        if not fin.is_checkmate():
            raise ValueError("dice mate y no lo es")
        if (fila["resultado"] == "bot") != (fin.turn != bot):  # recibe mate quien tiene el turno
            raise ValueError("el ganador no cuadra con el mate")
    if fila["resultado"] != "abandonada" and fila["motivo"] != "mate" and not fin.is_game_over(claim_draw=True):
        raise ValueError("dice que terminó y la partida sigue")
    return {"id": fila["id"], "version": fila["version"], "bot": bot, "jugadas": jugadas, "tableros": tableros,
            "valoraciones": valoraciones, "profundidades": profundidades,
            "ramas": reconstruir_ramas(jugadas, json_o_none(fila.get("ramas_deshechas")), fila.get("deshacer", 0))}


def reconstruir_ramas(final: list[str], ramas: list[dict] | None, deshacer: int) -> list[list[str]]:
    """Líneas completas (desde la posición inicial) de lo que se deshizo.

    Cada rama dice: «con `desde` medias jugadas en el tablero, se quitaron estas». Entre un «Deshacer» y el
    siguiente solo se añaden jugadas, así que yendo hacia atrás desde la partida final se recupera la línea
    que había antes de cada uno: antes = línea[:desde] + jugadas quitadas.
    Si se guardaron menos ramas que «Deshacer» (tope de 100 en la web), faltan las últimas y no se puede
    ir hacia atrás: no se usa ninguna."""
    if not ramas or len(ramas) != deshacer:
        return []
    linea, lineas = list(final), []
    for r in reversed(ramas):
        if r["desde"] > len(linea):
            raise ValueError("ramas que no encajan con la partida")
        linea = linea[: r["desde"]] + list(r["jugadas"])
        lineas.append(linea)
    return lineas


# ---------- 2. Posiciones ----------

def posiciones(partidas: list[dict]) -> dict[str, chess.Board]:
    """Todas las posiciones distintas (FEN de 4 campos, como en datos.py) en las que hay que jugar algo.
    Las de mate o ahogado no: ahí no hay nada que evaluar. Cada tablero lleva en `partida` el id de la
    primera partida en la que salió."""
    res = {}
    for p in partidas:
        todas = list(p["tableros"])
        for linea in p["ramas"]:
            todas += reproducir(linea)  # lanza si la rama no es legal; comprobar() ya la ha cogido antes
        for b in todas:
            if not b.is_game_over() and b.epd() not in res:
                b.partida = p["id"]
                res[b.epd()] = b
    return res


# ---------- 3. Evaluar ----------

def cargar_cache(ruta: Path, profundidad: int) -> dict[str, dict]:
    if not ruta.exists():
        return {}
    with gzip.open(ruta, "rt", encoding="utf-8") as fh:
        return {f["fen"]: f for f in csv.DictReader(fh) if int(f["profundidad"]) >= profundidad}


def evaluar_stockfish(motor, board: chess.Board, profundidad: int) -> dict:
    info = motor.analyse(board, chess.engine.Limit(depth=profundidad))
    s = info["score"].white()
    pv = info.get("pv") or []
    jugada = pv[0].uci() if pv else ""
    mate, cp = s.mate(), s.score()
    prob = (1.0 if mate > 0 else 0.0) if mate is not None else cp_a_prob(cp)
    fen = board.epd()
    return {"fen": fen, "turno": "w" if board.turn else "b", "profundidad": info.get("depth", profundidad),
            "cp_blancas": "" if cp is None else cp, "mate_blancas": "" if mate is None else mate,
            "prob_blancas": f"{prob:.4f}", "material": material(fen), "material_sin_peones": material_sin_peones(fen),
            "jugada": jugada, "tranquila": int(es_tranquila(fen, jugada)), "grupo_clave": f"web-{board.partida}"}


def evaluar_todas(pos: dict[str, chess.Board], cache: dict[str, dict], motor_fn, profundidad: int) -> dict[str, dict]:
    nuevas = [f for f in pos if f not in cache]
    print(f"Posiciones: {len(pos)}  ·  ya evaluadas: {len(pos) - len(nuevas)}  ·  para Stockfish: {len(nuevas)}", flush=True)
    res = {f: cache[f] for f in pos if f in cache}
    for f, fila in res.items():  # evaluadas con una versión anterior, sin la partida
        if not fila.get("grupo_clave"):
            fila["grupo_clave"] = f"web-{pos[f].partida}"
    if nuevas:
        motor = motor_fn()
        try:
            for i, f in enumerate(nuevas, 1):
                res[f] = evaluar_stockfish(motor, pos[f], profundidad)
                if i % 50 == 0 or i == len(nuevas):
                    print(f"  {i}/{len(nuevas)}", flush=True)
        finally:
            motor.quit()
    return res


# ---------- 4. Resultados ----------

def jugadas_del_bot(partidas: list[dict], sf: dict[str, dict]) -> list[dict]:
    """Cada jugada del bot en la partida principal con lo que perdió según Stockfish (en puntos de % de ganar)."""
    filas = []
    for p in partidas:
        t = p["tableros"]
        for i, v in enumerate(p["valoraciones"]):
            if v is None:
                continue
            antes, despues = t[i].epd(), t[i + 1]
            if antes not in sf:
                continue
            p_antes = float(sf[antes]["prob_blancas"])
            if despues.is_checkmate():
                p_despues = 1.0 if p["bot"] == chess.WHITE else 0.0
            elif despues.is_game_over(claim_draw=True):
                p_despues = 0.5
            else:
                p_despues = float(sf[despues.epd()]["prob_blancas"])
            signo = 1 if p["bot"] == chess.WHITE else -1
            filas.append({"partida": p["id"], "jugada": i + 1, "san": p["jugadas"][i], "fen": antes,
                          "mejor_sf": sf[antes]["jugada"], "perdida": signo * (p_antes - p_despues),
                          "profundidad_bot": p["profundidades"][i] if p["profundidades"] else None})
    return sorted(filas, key=lambda f: -f["perdida"])


def guardar_posiciones(ruta: Path, sf: dict[str, dict], cache: dict[str, dict]) -> None:
    todas = {**cache, **sf}  # lo que ya había (aunque no salga en esta exportación) más lo nuevo
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(ruta, "wt", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNAS)
        w.writeheader()
        for fila in todas.values():
            w.writerow({k: fila.get(k, "") for k in COLUMNAS})


def guardar_errores(ruta: Path, sf: dict[str, dict], red) -> list[dict]:
    filas = []
    for fen, f in sf.items():
        p_red = red(chess.Board(fen))
        p_sf = float(f["prob_blancas"])
        filas.append({"fen": fen, "red": round(p_red, 4), "stockfish": p_sf, "error": round(abs(p_red - p_sf), 4),
                      "mate": f["mate_blancas"] != "", "tranquila": f["tranquila"] in (1, "1")})
    filas.sort(key=lambda f: -f["error"])
    with open(ruta, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0]) if filas else ["fen"])
        w.writeheader()
        w.writerows(filas)
    return filas


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--partidas", type=Path, required=True, help="exportación JSON de la tabla partidas")
    ap.add_argument("--stockfish", required=True, help="ruta al ejecutable de Stockfish")
    ap.add_argument("--profundidad", type=int, default=20, help="profundidad de Stockfish (datos.py exige 20 o más)")
    ap.add_argument("--modelo", type=Path, default=Path("modelos/espejo_600k"))
    ap.add_argument("--version", help="usar solo las partidas de esta versión del bot (p. ej. red-espejo600k-t1)")
    ap.add_argument("--salida", type=Path, default=Path("data/web_posiciones.csv.gz"))
    ap.add_argument("--errores", type=Path, default=Path("data/web_errores.csv"))
    a = ap.parse_args(argv)

    filas = leer_exportacion(a.partidas)
    if a.version:
        filas = [f for f in filas if f.get("version") == a.version]
    partidas, descartes = [], Counter()
    for f in filas:
        try:
            partidas.append(comprobar(f))
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
            descartes[str(e) or type(e).__name__] += 1
            print(f"  descartada la partida {f.get('id')}: {e}")
    ramas = sum(len(p["ramas"]) for p in partidas)
    print(f"Partidas: {len(filas)}  ·  válidas: {len(partidas)}  ·  descartadas: {sum(descartes.values())}"
          f"  ·  ramas deshechas usadas: {ramas}")
    if not partidas:
        sys.exit("No hay ninguna partida válida.")

    pos = posiciones(partidas)
    cache = cargar_cache(a.salida, a.profundidad)
    sf = evaluar_todas(pos, cache, lambda: chess.engine.SimpleEngine.popen_uci(a.stockfish), a.profundidad)
    guardar_posiciones(a.salida, sf, cache)

    from bot import EvalRed  # aquí y no arriba: las pruebas de las fases 1 a 3 no lo necesitan
    errores = guardar_errores(a.errores, sf, EvalRed(a.modelo))
    sin_mate = [e for e in errores if not e["mate"]]
    tranquilas = [e for e in sin_mate if e["tranquila"]]
    media = lambda xs: sum(x["error"] for x in xs) / len(xs) if xs else float("nan")
    print(f"\nError medio de la red (MAE, puntos de % de ganar) en tus partidas:")
    print(f"  todas: {media(errores) * 100:.1f} ({len(errores)})  ·  sin mate: {media(sin_mate) * 100:.1f} ({len(sin_mate)})"
          f"  ·  tranquilas sin mate: {media(tranquilas) * 100:.1f} ({len(tranquilas)})")
    print("  Compáralo con el de la prueba en modelos/<modelo>/resultado.json: si es mucho mayor, la red no conoce")
    print("  el tipo de posiciones que sale contra personas.")
    clave = {f: sf[f].get("grupo_clave") or f for f in sf}
    prueba = [e for e in tranquilas if grupo(clave[e["fen"]]) == "prueba"]
    print(f"  Solo las del grupo de prueba (las que mide entrenar.py --extra), tranquilas sin mate:"
          f" {media(prueba) * 100:.1f} ({len(prueba)}). Es la cifra a batir al reentrenar con ellas.")

    peores = jugadas_del_bot(partidas, sf)
    print("\nJugadas del bot que más perdieron según Stockfish:")
    for j in peores[:10]:
        prof = f"  prof. {j['profundidad_bot']}" if j["profundidad_bot"] else ""
        print(f"  partida {j['partida']:>4}, jugada {j['jugada']:>3}: {j['san']:<7} (Stockfish: {j['mejor_sf']})"
              f"  pierde {j['perdida'] * 100:5.1f} puntos{prof}")
    print(f"\nGuardado en {a.salida} y {a.errores}")


if __name__ == "__main__":
    main()
