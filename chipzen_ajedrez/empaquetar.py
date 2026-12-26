"""Prepara la imagen de Docker que se sube a Chipzen.

    python chipzen_ajedrez/empaquetar.py --solo-copiar   # copia el motor y la red a esta carpeta
    python chipzen_ajedrez/empaquetar.py mi-bot-v1       # además crea imagenes/mi-bot-v1.tar.gz (Docker abierto)

Copia siempre de nuevo, para que la imagen no lleve un motor o una red antiguos. Comprime desde
Python porque PowerShell estropea el archivo al usar `docker save | gzip`.
"""

import argparse
import ast
import gzip
import shutil
import subprocess
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent


def sin_exportar(codigo):
    """Quita exportar(), que necesita TensorFlow. En la imagen los pesos ya van exportados, y Chipzen
    rechaza el bot si ve que importa un paquete que la imagen no instala."""
    lineas = codigo.splitlines(keepends=True)
    f = next(n for n in ast.parse(codigo).body if isinstance(n, ast.FunctionDef) and n.name == "exportar")
    return "".join(lineas[:f.lineno - 1] + lineas[f.end_lineno:])


def copiar(modelo="modelos/medio_juego"):
    motor = sin_exportar((RAIZ / "bot.py").read_text(encoding="utf-8"))
    (AQUI / "motor.py").write_text(motor, encoding="utf-8")
    shutil.copyfile(RAIZ / "fen.py", AQUI / "fen.py")
    shutil.copyfile(RAIZ / modelo / "pesos.npz", AQUI / "pesos.npz")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("nombre", nargs="?", help="nombre de la imagen y del archivo, en minúsculas")
    ap.add_argument("--modelo", default="modelos/medio_juego")
    ap.add_argument("--solo-copiar", action="store_true")
    a = ap.parse_args()
    if not a.solo_copiar and not a.nombre:
        ap.error("falta el nombre de la imagen (o usa --solo-copiar)")
    copiar(a.modelo)
    print("Motor y red copiados.")
    if a.solo_copiar:
        return
    try:
        subprocess.run(["docker", "build", "--platform", "linux/amd64", "-t", a.nombre, str(AQUI)], check=True)
    except FileNotFoundError:
        raise SystemExit("No encuentro Docker. Instala o abre Docker Desktop y repite.") from None
    except subprocess.CalledProcessError:
        raise SystemExit("docker build ha fallado: el motivo está justo encima. ¿Está abierto Docker Desktop?") from None
    # Fuera de esta carpeta: el validador de Chipzen la pesa entera y suspende si pasa de 250 MB
    carpeta = RAIZ / "imagenes"
    carpeta.mkdir(exist_ok=True)
    archivo = carpeta / (a.nombre.replace(":", "-") + ".tar.gz")
    with subprocess.Popen(["docker", "save", a.nombre], stdout=subprocess.PIPE) as p, gzip.open(archivo, "wb") as f:
        shutil.copyfileobj(p.stdout, f, 1 << 20)
    if p.returncode:
        archivo.unlink()
        raise SystemExit("docker save ha fallado")
    print(f"Listo para subir: {archivo} ({archivo.stat().st_size / 1e6:.0f} MB; el límite son 250)")


if __name__ == "__main__":
    main()
