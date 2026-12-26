# Bot de ajedrez con red neuronal

Una red neuronal (Keras) que aprende a evaluar posiciones a partir de evaluaciones de Stockfish, y un bot que la usa para buscar jugadas con minimax y poda alfa-beta.

Es un proyecto para aprender machine learning de principio a fin: datos, análisis exploratorio, línea base, red, evaluación y uso real. No pretende jugar bien: pretende que cada decisión se pueda medir.

## Jugar contra el bot sin entrenar nada

El repositorio incluye los pesos de la red ya entrenada (`modelos/material/pesos.npz`, 0,8 MB). Para jugar o repetir el torneo solo hacen falta numpy y python-chess:

```bash
pip install numpy chess
python bot.py jugar --color blancas
python bot.py torneo --a red --b material --partidas 20
```

Los datos de Lichess no se suben (pesan cientos de MB): para entrenar otra red, sigue las fases de abajo.

## Instalación

TensorFlow 2.22 funciona con Python 3.10–3.14 (no con 3.15), y en Windows nativo solo usa la CPU. Con Anaconda:

```bash
conda create -n bot-ajedrez python=3.13
conda activate bot-ajedrez
pip install -r requirements.txt
python -m unittest -v      # pruebas
```

## Fases

| Fase | Archivo | Qué sale | Estado |
|---|---|---|---|
| 1. Datos | `datos.py`, `fen.py` | CSV limpio con posiciones y su probabilidad de victoria | ✅ |
| 2. Análisis exploratorio | `eda.py` | Mates, posiciones decididas, fases y cuánto explica el material | ✅ |
| 3. Línea base | `linea_base.py`, `comun.py` | Evaluación solo por material: la cifra que la red tiene que batir | ✅ |
| 4. Red | `entrenar.py` | Red densa en Keras; MAE/MSE en datos que no ha visto | ✅ |
| 5. Bot | `bot.py` | Minimax con poda alfa-beta usando la red; partidas contra la línea base | ✅ |
| 6. Aprender de la web | `aprender.py` | Partidas de la web comprobadas, evaluadas con Stockfish y comparadas con la red | 🟡 26 partidas son pocas para entrenar; sirvieron para encontrar el fallo de la fase 7 |
| 7. Valor de las piezas | `generar_material.py` | Posiciones sin una o dos piezas para que la red aprenda cuánto valen | ✅ |
| 8. Mates | `bot.py` | Extensión de jaque y regla para el rey solo | ✅ |

## Fase 1: datos

```bash
python datos.py --n 200000
```

Lee la base abierta de evaluaciones de Lichess (`lichess_db_eval.jsonl.zst`, en https://database.lichess.org/) mientras la descarga, sin bajar el archivo entero, y guarda `data/posiciones.csv.gz`.

Decisiones (todas se pueden cambiar con parámetros):

- **Qué evaluación usar**: la de mayor profundidad y su primera línea, como recomienda Lichess.
- **Profundidad mínima**: 20 (`--profundidad-min`).
- **Repetidas**: se descartan.
- **Objetivo de la red**: probabilidad de victoria de blancas, `1 / (1 + e^(-0.00368208·cp))` (fórmula de Lichess). Se usa en lugar de los centipeones porque +15 y +25 son igual de ganadas, y en centipeones la red gastaría su esfuerzo en esa diferencia.
- **Mates**: cuentan como 1 (ganan blancas) o 0 (ganan negras).
- **Perspectiva**: Lichess no dice si las evaluaciones van desde blancas o desde el bando que mueve. `datos.py` lo comprueba con los datos: si más material blanco sube la evaluación mueva quien mueva, van desde blancas. Si la comprobación no es clara, no guarda nada.
- **Posiciones tranquilas**: se guarda la primera jugada del motor y si la posición es tranquila (sin jaque, y la mejor jugada no es captura ni coronación). En las no tranquilas la evaluación depende de la jugada siguiente, y una evaluación estática no puede verlo. Se detecta sin librerías, en `fen.py`.
- **Sesgo de muestra**: leer las primeras N líneas puede no ser representativo del archivo entero. `--salto 10` lee 1 de cada 10 líneas. El análisis exploratorio (fase 2) dirá si hace falta.

Codificación de una posición (`fen.py`): 12 planos (6 piezas × 2 colores) × 64 casillas, más el turno y 4 enroques: 773 ceros y unos.

## Fase 2: análisis exploratorio

```bash
python eda.py
```

Imprime un resumen y guarda 3 gráficas en `data/eda/`: distribución del objetivo (con los mates aparte), probabilidad según la diferencia de material y posiciones por fase.

- **Fase**: el FEN de Lichess no trae número de jugada, así que se estima por material sin peones (inicio = 62): 50 o más = mucho material; 26 o menos = final, como en el analizador; el resto = medio juego.
- **"Decidida"**: una parte gana con un 95% o más sin que haya mate. Umbral elegido, no estándar.
- Para comprobar si el principio del archivo es representativo: `python datos.py --n 200000 --salto 20 --salida data/salto20.csv.gz` y `python eda.py --entrada data/salto20.csv.gz --salida data/eda_salto20`.

## Fase 3: línea base

```bash
python linea_base.py
```

Dos referencias que la red tiene que batir, medidas con las mismas posiciones de prueba que usará la red:

1. **Media**: predecir siempre la probabilidad media. Es "no saber nada".
2. **Material**: `prob = 1 / (1 + e^(-k · material))`. Solo cuenta piezas; `k` se ajusta con los datos de entrenamiento.

- **Partición** (`comun.py`): 80% entrenamiento, 10% validación y 10% prueba, decidido por un hash del FEN. Una posición cae siempre en el mismo grupo, así que la red nunca se mide con posiciones que ha visto.
- **Métricas**: MAE y MSE, también por tipo de posición (sin mate, igualadas, decididas, finales). El MAE × 100 es el error medio en puntos de % de victoria.
- **Ojo con "igualadas"**: ahí la media parece buena porque el objetivo ya está cerca del 50%. En ese tramo, lo que hay que comparar es la red contra el material.

## Lo que dijeron los datos reales (200.000 posiciones, 5-12-2026)

- **Mates: 19,4%** (16,3% leyendo 1 de cada 20 líneas, así que no es un sesgo del principio del archivo). El **84% están en finales**: el 49% de las posiciones de final son mates.
- **Igualadas (35–65%): 61,5%**. Decididas sin mate: 2,7%. Los datos son casi bimodales.
- **El material explica poco**: correlación 0,33, y la probabilidad no sube con la ventaja (+3 → 0,63; +8 → 0,62). Hipótesis: muchas posiciones están a mitad de una combinación. Por eso se añadió la marca de posición tranquila.
- **Posiciones tranquilas** (muestra con salto 20): el 71,6% de las guardadas. Correlación material–probabilidad: 0,44 en tranquilas frente a 0,21 en no tranquilas. Mejora, pero el material sigue explicando solo una parte.

## Fase 4: red

```bash
python linea_base.py --entrada data/salto20.csv.gz
python entrenar.py --entrada data/salto20.csv.gz
```

- **Con qué se entrena**: posiciones tranquilas y sin mate (`--todas` para usar todas). Se mide en todos los tramos de prueba.
- **Red**: 773 → 256 → 64 → 1 (ReLU, dropout 0,2, L2 1e-5, sigmoide al final). Pérdida MSE, Adam 1e-3, lotes de 512. Se para si la validación no mejora en 3 épocas y se queda con la mejor.
- **Cifra a batir** (línea base por material, tranquilas sin mate, salto 20): **MAE 10,2 puntos, MSE 0,0243**. En igualadas: MAE 5,8, MSE 0,0074.
- **Simetría de colores** (`fen.espejo`): cada posición del entrenamiento se añade también con el tablero girado y los colores cambiados, con objetivo 1 − p. Duplica los datos sin inventar nada. Validación y prueba no se tocan. `--sin-espejo` lo desactiva.
- Semilla fija (42) para que dos ejecuciones con lo mismo den lo mismo.
- **Posiciones extra** (`--extra data/web_posiciones.csv.gz --peso-extra 10`): se añaden al entrenamiento contando cada una como 10. La parada temprana sigue mirando solo la validación de `--entrada`, y al final se mide aparte en la prueba de las extra.

### Resultados

Prueba, tranquilas sin mate (MAE en puntos · MSE):

| Modelo | Datos | Material | Red | MSE frente al material |
|---|---|---|---|---|
| Red 1 | 200k | 10,2 · 0,0243 | 9,6 · 0,0202 | −17% |
| + simetría de colores | 200k | 10,2 · 0,0243 | 9,2 · 0,0184 | −24% |
| + simetría + más datos | 600k | 10,6 · 0,0252 | 8,7 · 0,0170 | −33% |

- Red 1 sobreajustaba desde la época 5. Con simetría y 600k, entrenamiento (0,0198) y validación (0,0208) quedan cerca: ya no faltan datos.
- **Corrección de método**: el tramo "igualadas (35–65%)" se eligió mirando el resultado real, y eso favorece a quien predice siempre cerca del 50%. Se sustituye como criterio por **"material igualado"** (definido por la posición: diferencia 0, tranquilas, sin mate), donde contar piezas siempre dice 50%, y se añade la **correlación** por tramo: un bot necesita ordenar bien las posiciones, y una predicción constante tiene correlación nula.

Con la métrica corregida (600k, simetría; MAE en puntos · MSE · correlación):

| Prueba | Media | Material | Red |
|---|---|---|---|
| Material igualado | 8,0 · 0,0135 · – | 6,6 · 0,0126 · – | **5,9 · 0,0090 · 0,51** |
| Tranquilas sin mate | 12,7 · 0,0331 · – | 10,6 · 0,0252 · 0,49 | **8,7 · 0,0170 · 0,69** |
| Igualadas por resultado | 6,1 · 0,0053 · – | 6,0 · 0,0076 · 0,06 | 6,0 · 0,0082 · 0,23 |

La red evalúa algo más que el material: correlación 0,51 donde contar piezas no da información. Aun así explica solo una cuarta parte de la variación (0,51² ≈ 0,26).

## Fase 5: bot

```bash
python bot.py torneo --a red --b material --partidas 20
python bot.py jugar --color blancas
```

- **Búsqueda**: negamax con poda alfa-beta (profundidad 2 por defecto), capturas primero, y al final una búsqueda solo de capturas (hasta 4) para no evaluar posiciones con una pieza colgando. La red se entrenó con posiciones tranquilas.
- **Comparación justa**: la misma búsqueda con la red o con el material; solo cambia la evaluación. Cada apertura (4 jugadas al azar) se juega con los dos colores.
- **Velocidad**: la red se ejecuta con numpy (los pesos se exportan una vez a `pesos.npz`). La primera capa solo suma las filas de las ~37 entradas activas, en lugar de multiplicar las 773. Es la idea de las redes NNUE de Stockfish.
- **Elo**: diferencia aproximada a partir del % de puntos, con un intervalo del 95%. Con 20 partidas el intervalo es muy ancho; no saques conclusiones de una diferencia pequeña.

### Resultados del bot (profundidad 2)

| Torneo | Partidas | Resultado (A) | Elo de A frente a B (95%) |
|---|---|---|---|
| material contra azar | 10 | 8 victorias, 2 tablas, 0 derrotas (90%) | +382 (de +159 a +1200) |
| red contra material | 20 | 8 victorias, 10 tablas, 2 derrotas (65%) | +108 (de −41 a +314) |
| red contra material, `--semilla 2` | 100 | 44 victorias, 52 tablas, 4 derrotas (70%) | **+147 (de +78 a +230)** |

- Con 20 partidas el intervalo incluía el 0. Con 100 (otras aperturas) ya no: **con la misma búsqueda a profundidad 2, la red juega mejor que contar piezas.**
- Límites: es Elo relativo a este bot de material, no un Elo de Chess.com o Lichess. El intervalo usa una aproximación normal que no aprovecha las tablas, así que es algo conservador. Con más profundidad, la búsqueda compensa parte de una mala evaluación y la ventaja podría reducirse; no se ha medido.
- Las tablas contra un jugador al azar indican que, con profundidad 2, el bot gana material pero no sabe dar mate si el mate queda más lejos.

## Fase 6: aprender de las partidas de la web

Las partidas jugadas contra el bot en [gonzalogacimartin.dev/bot/](https://gonzalogacimartin.dev/bot/) se guardan en la base de datos D1 del portfolio (sin datos de quien juega). `aprender.py` las convierte en posiciones evaluadas por Stockfish:

```bash
# en la carpeta del portfolio
npx wrangler d1 execute portfolio-bot --remote --json --command "SELECT * FROM partidas" > partidas.json
# en la del bot (hace falta Stockfish: https://stockfishchess.org/download/)
python aprender.py --partidas ../Portfolio/partidas.json --stockfish ruta/a/stockfish --profundidad 20
```

- **Solo partidas legales**: cualquiera puede enviar datos a la web, que solo comprueba el formato. Cada partida se reproduce con python-chess desde la posición inicial; si una jugada no es legal, el mate no es mate, el ganador no cuadra o el bot «valora» jugadas que no son suyas, se descarta.
- **También lo deshecho**: cada «Deshacer» guarda las jugadas que quitó; yendo hacia atrás desde la partida final se recupera la línea completa de cada una.
- **La red sola, no la búsqueda**: la valoración guardada en la web es la de la búsqueda minimax. Para saber dónde falla la red, cada posición se le vuelve a pasar sin buscar y se compara con Stockfish.
- **Salidas**: `data/web_posiciones.csv.gz` (mismo formato que la fase 1 más `grupo_clave`; se entrena con `entrenar.py --extra`) y `data/web_errores.csv` (red, Stockfish y error por posición, de mayor a menor). Las evaluaciones de Stockfish se reutilizan entre ejecuciones.
- **Reparto por partida, no por FEN**: las posiciones de una misma partida se parecen mucho. Repartiéndolas por FEN, la jugada 20 caía en prueba y la 19 y la 21 en entrenamiento, y la prueba salía falsamente buena. Con `grupo_clave` cada partida va entera a un grupo.

### Primera prueba (18-12-2026, 26 partidas, Stockfish a profundidad 10, 2 épocas con `salto20`)

| Reparto de las posiciones de la web | Sin `--extra` | Con `--extra`, peso 10 |
|---|---|---|
| Por FEN (mal: se cuela la misma partida) | 15,7 | 7,8 |
| **Por partida** | **15,6** | **16,0** |

MAE en puntos, prueba de la web, tranquilas sin mate (78 y 52 posiciones). En la prueba de Lichess, igual con y sin ellas (9,8). **Con 26 partidas, entrenar con ellas no mejora nada**: la prueba son 2 o 3 partidas y el entrenamiento, unas 750 posiciones entre 190.000. Hace falta mucho más volumen, y partidas con las negras: en 18 de las 20 de la versión actual la persona jugó con blancas.

## Fase 7: enseñar a la red cuánto vale una pieza

Al revisar 26 partidas de la web, el bot regalaba piezas en la apertura. La búsqueda veía la captura; el fallo era de la red: sin el caballo negro de b8 en la posición inicial daba 53% a blancas, y Stockfish 89%.

La causa probable son los datos: entre las posiciones de apertura con las que se entrena, solo el 2,5% tienen 3 o más puntos de diferencia de material, y de media valen poco más que una igualada (59% para quien tiene más), porque muchas son sacrificios con compensación.

```bash
python generar_material.py --entrada data/salto20_600k.csv.gz --stockfish ruta/a/stockfish
python entrenar.py --entrada data/salto20_600k.csv.gz --extra data/material.csv.gz --peso-extra 1 --salida modelos/material
```

`generar_material.py` quita 1 pieza al azar (2 en el 20% de los casos) a posiciones tranquilas y las evalúa con Stockfish a profundidad 10: unas 60.000 posiciones. La posición sin pieza cae en el mismo grupo (entrenamiento, validación o prueba) que la original.

| Medida | Red 600k | + material |
|---|---|---|
| Prueba de Lichess, tranquilas sin mate (MAE · MSE) | 8,7 · 0,0170 | 8,7 · 0,0169 |
| Prueba de posiciones sin una o dos piezas (MAE) | 18,6 | **4,9** |
| Partidas de la web, tranquilas sin mate (MAE, 775 posiciones, no usadas para entrenar) | 11,1 | **7,6** |
| 777 jugadas del bot en la web a 1 s: errores de 20 puntos o más | 18 | **5** |

| Torneo | Partidas | Resultado de la red nueva | Elo (95%) |
|---|---|---|---|
| contra material, profundidad 2, `--semilla 2` | 100 | 48 victorias, 50 tablas, 2 derrotas | +173 (de +102 a +260) |
| contra la red 600k, profundidad 3 (motor de la web) | 154 | 66 victorias, 69 tablas, 19 derrotas | +110 (de +70 a +152) |
| contra la red 600k, 0,2 s por jugada (motor de la web) | 56 | 29 victorias, 14 tablas, 13 derrotas | +102 (de +25 a +191) |

- La mejora frente a material (+173) y la de la red anterior (+147) tienen intervalos que se solapan: la prueba de que la red nueva es mejor es el duelo directo.
- La red publicada se entrenó con una primera versión del generador (mismo método, otro barajado): repetir los comandos da una red parecida, no idéntica.
- Sigue dejándose piezas a veces.

## Fase 8: ver más mates y ganar los finales con el rey solo

La búsqueda calculaba bien (igual que un minimax sin poda en 56 de 56 posiciones), pero a 1 s por jugada fallaba en dos casos. Los dos cambios están en `bot.py` y en el motor de la web:

- **Rey solo** (`rey_solo`): si el rival solo tiene el rey y hay dama, torre o dos piezas menores, la puntuación sube cuanto más lejos del centro esté ese rey y más cerca el propio. No enseña el mate de alfil y caballo, que exige una esquina concreta.
- **Extensión de jaque**: en jaque se busca una jugada más, con un tope del doble de la profundidad.

| Motor de la web a 1 s | Antes | Después |
|---|---|---|
| Torre y rey contra rey, 4 posiciones, defiende Stockfish | 1 mate, 3 tablas | **4 mates** (10–14 jugadas) |
| Mates en 3 que ve | 8 de 19 | **15 de 19** |

- **La extensión de jaque no demuestra más fuerza.** Contra el mismo motor sin ella: 25 victorias, 16 tablas y 21 derrotas a 0,2 s, y en 777 posiciones reales a 1 s la pérdida media pasa de 1,47 a 1,39 puntos (diferencia −0,08; 95%: de −0,23 a +0,07). Cuesta unas 0,3 jugadas de profundidad a cambio de ver más mates.
- Torneo de la red contra material, los dos con la búsqueda nueva (profundidad 2, 100 partidas, `--semilla 2`): 55 victorias, 42 tablas, 3 derrotas, +200 Elo (95%: de +128 a +293).
- Sigue sin ganar dama contra torre.

## Fase 9: aprender de partidas enteras

En dos partidas en Chipzen, el bot creía estar igualado cuando ya iba perdiendo. Con la búsqueda en C ya veía lejos: fallaba la red, que se queda corta cuando un bando tiene ventaja (donde Stockfish da un 72% de media, ella daba un 60%).

```bash
python generar_partidas.py --stockfish ruta/a/stockfish --minutos 112 --semillas data/salto20_600k.csv.gz --semilla 1 --salida data/partidas_1.csv
python entrenar_rapido.py --lichess data/salto20_600k.csv.gz --material data/material.csv.gz --partidas data/partidas_1.csv.gz data/partidas_2.csv.gz --epocas 20 --capa2 64 --l1 0 --salida modelos/partidas
```

`generar_partidas.py` hace que Stockfish juegue contra sí mismo (5.000 nodos por jugada, un 12% de jugadas al azar) y guarda las posiciones tranquilas: 1,16 millones en dos tandas. `entrenar_rapido.py` entrena la misma red, con PyTorch y sin guardar los ceros de la entrada: unos 12 s por época en 2 procesadores.

| MAE en puntos | Red anterior | Red nueva |
|---|---|---|
| Prueba de Lichess, tranquilas sin mate | 8,7 | **8,1** |
| Las dos partidas de Chipzen (157 posiciones, no usadas para entrenar) | 18,5 | **9,2** |

Duelo directo con la búsqueda en C, 80 ms por jugada, 96 partidas: 63 victorias, 9 tablas, 24 derrotas, +150 Elo (95%: de +83 a +229). La web y `bot.py` siguen con `modelos/material`.

## Fase 10: la misma red, más rápida

La red de la fase 9 juega mejor pero es más lenta: tiene activas de media 139 de sus 256 neuronas, frente a 49 de la anterior, y calcular la salida era más de la mitad del tiempo de cada posición. Tres cambios:

1. **Enteros de 16 bits** en `rapido.c` en vez de float: el doble de números por instrucción y casi la misma valoración (diferencia media de 0,001 en una escala de −1 a 1).
2. **Segunda capa de 32 neuronas** en vez de 64: el error apenas cambia (MSE 0,0058 en posiciones de partidas, frente a 0,0057).
3. **Penalización L1** a las neuronas activas al entrenar.

| Mismas 6 posiciones, 1 s cada una | Fase 9 | Fase 10 |
|---|---|---|
| Nodos por segundo | 540.000 | **1.300.000** |
| Profundidad media | 12,2 | **13,5** |

Duelo directo a 80 ms por jugada, 100 partidas: 66 victorias, 17 tablas, 17 derrotas, +186 Elo (95%: de +123 a +264). La red está en `modelos/rapida`.

También probé una red con dos perspectivas (la de los motores modernos), pero con estos datos memorizaba demasiado: MSE 0,0074 en partidas.

## Fase 11: más medios juegos

Contra Kingmaker, un bot de Chipzen, la red se veía algo mejor (+0,10) cuando iba perdiendo por 1,6 peones, y con 1,16 millones de posiciones ya empezaba a memorizar. Hay 1,49 millones más, con más medios juegos y más posiciones apretadas:

```bash
python generar_partidas.py --stockfish ruta/a/stockfish --minutos 95 --semillas data/salto20_600k.csv.gz --desde-lichess 0.7 --piezas-inicio 20 --piezas-fin 12 --decidida 600 --semilla 3 --salida data/partidas_3.csv
python entrenar_rapido.py --lichess data/salto20_600k.csv.gz --material data/material.csv.gz --partidas data/partidas_1.csv.gz data/partidas_2.csv.gz data/partidas_3.csv.gz data/partidas_4.csv.gz --epocas 20 --semilla 1 --salida modelos/medio_juego
```

| MAE en puntos, posiciones no usadas para entrenar | Fase 10 | Fase 11 |
|---|---|---|
| Partidas de la fase 9 (57.887) | 4,8 | **4,4** |
| Partidas nuevas (72.589) | 5,8 | **5,2** |
| Las diez partidas de Chipzen (805) | 12,1 | **10,7** |

Duelo directo a 80 ms por jugada, 177 partidas: 91 victorias, 43 tablas, 43 derrotas, +95 Elo (95%: de +51 a +143). A 250 ms por jugada, 34 partidas: 17 victorias, 7 tablas, 10 derrotas. Es la red que se usa en Chipzen (`modelos/medio_juego`).

En partidas reales el error sigue siendo más del doble que en las de Stockfish contra sí mismo. Entrenar 40 épocas en vez de 20 no cambia el resultado: +79 Elo (de +35 a +127).

## Jugar en Chipzen

`chipzen_ajedrez/` conecta el bot con las partidas de ajedrez de [Chipzen](https://chipzen.ai). Usa la misma red y reparte el reloj (1 s gratis por jugada y un banco de 60 s para toda la partida).

```
pip install chipzen-bot
python chipzen_ajedrez/empaquetar.py --solo-copiar
chipzen-sdk validate chipzen_ajedrez
python chipzen_ajedrez/empaquetar.py mi-bot-v1
```

La última orden necesita Docker abierto y crea `imagenes/mi-bot-v1.tar.gz`, que es lo que se sube. El log de cada partida guarda la jugada, la valoración, la profundidad y el tiempo.

La búsqueda de `bot.py` se queda en unos 17.000 nodos por segundo y profundidad 3–4. Para Chipzen, `rapido.c` hace la búsqueda en C con esa misma red: alrededor de 1 millón de nodos por segundo y profundidad 12 en el mismo equipo. Añade tabla de transposición, jugada nula, reducciones y un acumulador que solo recalcula en la primera capa lo que cambia con cada jugada. Se compila al crear la imagen; sin compilar, el bot usa la búsqueda de `bot.py`. La web no cambia.

`chipzen_ajedrez/reloj.py` decide en cada jugada cuánto pensar: usa siempre el segundo gratis, y antes de cada profundidad calcula si le da tiempo a terminarla, y solo gasta banco si cabe o si la mejor jugada acaba de cambiar. También resume en qué se fue el tiempo de una partida:

```
python chipzen_ajedrez/reloj.py partida.log
```

## Licencia

GPL-3.0 (ver `LICENSE`), la misma que python-chess, que el bot usa para las reglas del ajedrez.
