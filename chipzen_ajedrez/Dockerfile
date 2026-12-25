# Imagen del bot de ajedrez para Chipzen. Se construye con empaquetar.py.
# No compila el código como la plantilla de Chipzen: este repositorio es público.
FROM python:3.12-slim@sha256:dd29372629eeba2dd003fd9e9d35a5b8236c44727875a0364254b5127af88e65

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 OPENBLAS_NUM_THREADS=1

WORKDIR /bot
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY bot.py reloj.py motor.py fen.py pesos.npz /bot/

# Sin root y sin archivos setuid, como pide Chipzen
RUN groupadd --system --gid 10001 bot && \
    useradd --system --uid 10001 --gid bot --home-dir /bot --shell /usr/sbin/nologin bot && \
    find / -xdev -perm /6000 -type f -exec chmod a-s {} +
USER 10001

ENTRYPOINT ["python", "/bot/bot.py"]
