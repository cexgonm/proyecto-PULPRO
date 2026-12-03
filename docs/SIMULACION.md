# Simulador de escenarios de pulsos (fase 3a)

**Simulación → Simulador inter + intrapulso (escenarios)** sustituye al simulador de
SITRADISER (`simula/appsim`). Genera escenarios con varios emisores entrelazados,
les aplica un modelo de receptor y escribe el resultado en NG-PDW, CSV o `.mcm`,
junto con la **verdad**: qué emisor generó cada pulso. El código está en
`pulpro/sim/engine.py` y `pulpro/sim/output.py`.

## Por qué se ha rehecho

El original generaba toda la secuencia de golpe y en memoria (`t = 0:pri:Dur` en
`sim_scan.m`, `cumsum` sobre todos los pulsos en `pri_gen.m`). Por eso las
simulaciones quedaban limitadas a unos pocos segundos de señal.

PULPRO genera **por bloques de tiempo con estado**: cada emisor continúa su
secuencia donde la dejó y cada bloque se escribe en disco y se libera.

| Prueba (10 emisores, ≈ 11 000 pulsos/s emitidos) | Resultado |
|---|---|
| 1 hora de escenario | 21,2 millones de pulsos en 114 s |
| Fichero NG-PDW (perfil B) | 1,27 GB |
| Memoria máxima del proceso | 229 MB, que no crece con la duración |

## Emisores

Cada emisor tiene PRI, PW, PF, scan, PA de pico en el receptor (dBm), AOA, MOP,
ancho de banda intrapulso, instantes de inicio y fin, y porcentaje de pulsos
espurios y perdidos.

| PRI | Parámetros |
|---|---|
| 0 Constante | PRI |
| 1 Jitter periódico | PRI, ventana ±% (el ruido se suma a la rejilla) |
| 2 Jitter acumulativo | PRI, ventana ±% (el ruido se suma a cada intervalo) |
| 3 Grupos | PRI del grupo, desplazamientos de los pulsos del grupo |
| 4 Aleatoria uniforme | PRI, ventana ±% |
| 5 Deslizante | PRI, ventana %, periodo de variación |
| 6 Vobulada (sinusoidal) | PRI, ventana %, periodo de variación |
| 7 Conmutación aleatoria | secuencia de PRI, ruido % |
| 8 Stagger | secuencia de PRI, ruido % |
| 9 Dwell-switch | secuencia de PRI y duración de cada dwell |

En todos los casos la ventana ±V % cubre el 99,9 % de los pulsos, como en el original.

PW y PF pueden ser constantes, una secuencia conmutada, un salto aleatorio en un
rango o un salto aleatorio entre valores, con tolerancia en %.

Los tipos de scan son los de `scan_gen.m`: fijo, circular, sectorial (ida y
vuelta), raster circular y sectorial (por niveles), helicoidal y cónico. El haz
tiene forma parabólica en amplitud y se define por su tiempo de iluminación. La
ventana del emisor muestra el ancho de haz y las rpm equivalentes.

## Receptor

| Parámetro | Efecto |
|---|---|
| Sensibilidad (dBm) | Se pierden los pulsos más débiles |
| Saturación (dBm) | La PA se recorta |
| Banda (MHz) | Se pierden los pulsos fuera de la banda |
| Resolución de TOA (ns) | El TOA se cuantifica |
| σ de TOA, PW, PF, PA y AOA | Ruido de medida gaussiano |
| Tiempo muerto (ns) | Tras cada pulso, el receptor no ve otro |
| Solapes | «El fuerte tapa al débil»: de dos pulsos solapados queda el más fuerte. Con «sin solapes», el receptor es ideal |

El resumen de cada simulación cuenta los pulsos generados, los perdidos por
sensibilidad, banda y solape, los saturados, los espurios y los entregados.

## Salida

| Fichero | Contenido |
|---|---|
| `<raíz>.ngpdw` | NG-PDW perfil B (60 B/pulso) o A (40 B/pulso), escrito por bloques sin bucle por pulso |
| `<raíz>.csv` | Columnas de la tabla de descriptores más la del emisor (verdad) |
| `<raíz>.mcm` | SITRADISER; como no admite escritura por bloques, hasta 20 millones de pulsos |
| `<raíz>.verdad.i16` | Índice del emisor de cada pulso (`int16`), en el orden del fichero |
| `<raíz>.espureo.u8` | 1 si el pulso es un espurio insertado |
| `<raíz>.escenario.json` | Escenario completo (para repetirlo), resumen y nombres de los emisores |

La salida está en **orden estricto de TOA en todo el fichero**, también entre
bloques, para que la verdad se asocie pulso a pulso. Al abrir el fichero,
**Simulación → Capas desde la verdad de simulación** crea una capa por emisor y
otra de espurios. Sirve para evaluar el desentrelazado: se comparan las capas que
uno construye con las de la verdad.

La misma semilla da exactamente el mismo fichero. Sin ruido de receptor ni
espurios o perdidos, el resultado tampoco depende del tamaño de bloque.

## Diferencias con `simula`

* **Scan circular, raster y helicoidal.** El original rellenaba los haces con un
  bucle que se detenía en el primer haz sin pulsos, así que con PRI larga se
  perdían los haces siguientes. Aquí se calcula la fase del scan de cada pulso.
* **Tolerancia de amplitud.** Usa la media de la PA del bloque, no la de toda la serie.
* **Error de `appsim.m`.** Llamaba a `simradar` con los argumentos desordenados,
  de una versión antigua de la firma. Aquí cada parámetro tiene nombre.
* **Primer pulso.** Cae siempre en el instante de inicio del emisor, como hacía
  `pri_gen.m` con `toa - toa(1) + t0`.

## Señal I/Q segmentada (fase 3b)

Con el grupo **Señal I/Q segmentada** activado, el simulador produce lo mismo que
grabará el equipo real según la especificación de captura para la FPGA: un
NG-PDW con los pulsos y un `.ngiq` con los segmentos I/Q, o la señal dentro del
NG-PDW si se elige «extracto».

Sustituye al simulador interpulso-intrapulso de SITRADISER (`siminterintra`).
Aquel no grababa muestras: guardaba los parámetros de cada pulso en un `.sii` y
regeneraba la señal al leerla, así que no servía como banco de pruebas de un
formato de grabación.

**Cómo se construye la señal**

1. Un pulso dispara un segmento de la duración elegida, con su pretrigger.
2. Los pulsos siguientes entran en ese segmento si **caben enteros** (TOA + PW ≤
   fin del segmento). El primero que no cabe abre un segmento nuevo, aunque se
   solape en el tiempo con el anterior.
3. Cada segmento lleva ruido complejo con la potencia del receptor y la suma de
   sus pulsos. Si son de emisores distintos y coinciden en el tiempo, interfieren
   como en la realidad.
4. Cada pulso es la modulación de su emisor, con su amplitud (PA), su frecuencia
   respecto a la RF de sintonía (PF − RF) y una fase inicial aleatoria. Los pulsos
   con |PF − RF| > 0,45 · muestreo quedan fuera de la banda de la señal: están en
   los PDW pero no en las muestras.
5. Muestras I + jQ en `int16` con una escala por segmento. La AM (|I + jQ|) se
   graba solo si se pide; si no, PULPRO la calcula.

**Modulaciones intrapulso** (`pulpro/sim/intra.py`, port de `genintra.m`): CW,
chirp lineal, chirp a saltos, FM no lineal (con simetrías / \ /\ \/), Costas,
Barker 2–13, fase aleatoria, Frank, P1, P2, P3, P4 y Huffman. Al elegir la
modulación de un emisor se ajustan su MOP y su ancho de banda intrapulso.

Hay dos diferencias con `genintra`:
* El ruido se añade al segmento entero con la potencia del receptor, en vez de con
  una SNR por pulso.
* Las secuencias de Costas se calculan con aritmética entera exacta (Welch). El
  original elevaba primos a potencias de hasta 36 en coma flotante y perdía
  precisión.

**Validación.** La señal simulada pasa por el análisis intrapulso y el
preprocesado de PULPRO.

| Modulación | Clasificación de PULPRO | Frecuencia media / esperada |
|---|---|---|
| CW | (10) Sin modular | +5,00 / +5 MHz |
| Chirp ascendente, 20 MHz | (30) Frec / | −10,00 / −10 MHz |
| Chirp descendente, 20 MHz | (31) Frec \ | +10,00 / +10 MHz |
| Barker 13 | (27) Barker 13 | 0,00 / 0 MHz |
| Frank 4, P4 5 | (20) Pseudoaleatoria (el clasificador de SITRADISER solo distingue fases 0/π) | +20,00 / +20, −20,03 / −20 MHz |
| Costas 7 | (32) Frec /\, FM irregular | 0,0 MHz, excursión 30 MHz |
| Chirp a saltos, 4 escalones | (30) Frec / | excursión 24 MHz |

El preprocesado del `.ngiq` recupera los pulsos con el TOA exacto a la muestra.
Solo falla donde dos pulsos de emisores distintos se solapan en el tiempo, como
pasaría con un receptor real.

**Volumen.** Cada segmento ocupa N muestras × 4 bytes (más 2 por muestra con
AM); como mucho hay un segmento por pulso. La ventana estima el tamaño antes de
simular.

**Onda continua.** `simcw` y `appcontinuo` están portados en el menú **Análisis
señales LPI** (*Simulador CW* y *Análisis CW*). Con FM y moduladora de tono,
rampa, triángulo o multinivel, el simulador CW puede grabar también la verdad
NG-CDW (`<raíz>_verdad.ngcdw`), con un evento exacto por chirp o escalón. Así se
comprueba la extracción NG-CDW del análisis CW (ver el README, «Descriptores
NG-CDW»). La verdad del multinivel sale de los niveles que sortea el generador,
así que coincide con la señal grabada aunque esta lleve ruido.

## Siguientes partes de la fase 3

* **3c:** hecha; ver «Exportar señal I/Q» abajo.
* **3d:** hecha; ver «Capturas grandes» en el README.

## Exportar señal I/Q (fase 3c)

**Archivo / Preprocesado → Exportar señal I/Q** sustituye a `genwav`,
`SimuladorAgilent` y `wav2winIQSim`. Toma la señal de la captura abierta, ya sea
NG-PDW con `.ngiq` (simulado o grabado), LeCroy, Tektronix o PDA. Reconstruye la
línea de tiempo continua con los segmentos de la selección, de la capa actual o
de toda la captura, opcionalmente acotada por TOA, y rellena los huecos con ceros
(como `genwav`) o con ruido del nivel del receptor.

| Formato | Contenido | Para |
|---|---|---|
| WAV | Estéreo int16 (I, Q) a la frecuencia de muestreo; pasa a **RF64** por encima de 4 GB (el WAV clásico de `genwav` no pasaba de unos 5 s a 200 MHz) | Herramientas de audio/SDR, reproducción |
| SigMF | `.sigmf-data` (ci16_le) + `.sigmf-meta` (SigMF 1.0): muestreo, RF, fecha y una **anotación por pulso** con TOA, PW, PF y el emisor si el fichero es simulado | GNU Radio, inspectores SDR, intercambio |
| Binario | I/Q int16 entrelazados, little o big-endian, con un `_parametros.txt` | Generadores Keysight/Agilent (big-endian), MATLAB |
| R&S `.wv` | Etiquetas `{TYPE}`, `{CLOCK}`, `{SAMPLES}`, `{LEVEL OFFS}` y bloque int16 | Generadores Rohde & Schwarz (SMW, SMBV, SMU) |

* La muestra es I + jQ. Las capturas con solo I (LeCroy, PDA) se pasan a señal
  analítica, y la FI real se baja a 0 Hz con su FI.
* La escala lleva el máximo de la señal a −1 dBFS. La tensión que corresponde a
  32767 se indica en el registro, en el `.sigmf-meta` y en el `_parametros.txt`.
* Dos segmentos que se solapan en el tiempo: se conserva el primero.

Validado leyendo los ficheros de vuelta (scipy para WAV y RF64, lectura directa
para el resto): las muestras de cada segmento coinciden con las de la captura y el
pico queda en −1,00 dBFS. Con LeCroy, la exportación conserva la frecuencia de los
pulsos.

## Simulador intrapulso

**Simulación → Simulador intrapulso** es el port de `appsimintra`. Usa
`genintra` (`pulpro/sim/intra.py`) y el análisis de `res_sim_intra`.

* **Simular** genera un pulso como `genintra.m`:
  * la modulación con amplitud 1;
  * la desintonía como portadora (`fs`/Fm por muestra);
  * un borde lateral de ceros a cada lado;
  * ruido complejo con la SNR referida a la potencia media de todo el vector, bordes incluidos, como `gen_ruido.m`.
* **Analizar** recorta el pulso, quitando los bordes, y lo pasa por `ana_intra`.
  Dibuja cuatro gráficas: amplitud (I, Q y envolvente), FFT + FFT², frecuencia
  instantánea (sin filtrar y filtrada) y fase 0/π, y da el TTC con las frecuencias
  mínima, media y máxima.
* Los controles, sus rangos y valores por defecto son los de `appsimintra.fig`:
  PW 5 µs, Fm 50 MHz, SNR 40 dB y filtro de 0,5 µs. Cada modulación activa o
  desactiva BW, nº de niveles y simetría igual que el original.
* Mejoras de PULPRO:
  * **semilla**, para repetir el ruido y los códigos aleatorios;
  * **Probar todas las modulaciones**, una tabla con el TTC que detecta el análisis para las 13 modulaciones y sus simetrías.

Con SNR 40 dB, el análisis reconoce sin modular, chirp / \ /\ \/, chirp a
saltos y FM no lineal como chirp, y Barker 7 y 13. Frank, P1–P4 y la fase
aleatoria salen como pseudoaleatorias, porque el clasificador de SITRADISER solo
distingue fases 0/π. Huffman 13 sale como Barker 13, porque usa la misma
secuencia.

## Simulador de scan de antena

**Simulación → Simulador de scan de antena** es el port de `appsimscan` /
`sim_scan.m` (`pulpro/sim/scan_sim.py`). Tiene los mismos 8 tipos y las mismas
fórmulas de apuntamiento:

| Tipo | Fórmula de apuntamiento |
|---|---|
| Fijo | dirección TX constante |
| Circular | 2π·t/T |
| Helicoidal | circular, con el nivel subiendo en rampa vuelta a vuelta |
| Sectorial bi/unidireccional | barrido del sector con periodo T/2 (ida y vuelta) o T |
| Raster bi/unidireccional | N niveles en T, cada uno un barrido del sector |
| Cónico | cono de radio sector/180 inclinado 45° |

El haz es parabólico en azimut. Ejecutar anima la vista superior y el nivel
recibido, como el original.

Diferencias con el original:

* **Corrección respecto al original.** `nivel_pa` hacía 20·log10(g/A), con A el
  nivel de elevación, así que los niveles bajos del raster llegaban más fuertes.
  Aquí es 20·log10(g·A).
* **Mejora de PULPRO: tren de pulsos.** Se genera con la PRI elegida en vez del
  paso fijo de 10 ms, con jitter, ruido de amplitud en dB y pérdida de los pulsos
  por debajo del suelo. El original los recibía todos con −15 dB; la casilla
  *Recibir siempre* lo reproduce.
* **Mejora de PULPRO: salida al análisis.** *Analizar scan (kurtosis)* y *Abrir en
  el editor* llevan el tren a `scan_ae` (periodo por autocorrelación, HPS y
  consenso; tipo por kurtosis, lóbulos, variación de amplitud y relación de
  tiempos).
* **Mejora de PULPRO: prueba del clasificador.** *Probar el clasificador con todos
  los tipos* simula los 8 tipos y compara el tipo y el periodo estimados con la
  verdad. La geometría se ajusta por tipo para que sea observable:
  * el receptor dentro del sector y fuera del centro;
  * en cónico, un cono más estrecho que el haz, el receptor a medio radio y al menos 20 vueltas/s.

**Periodo verdadero.** Es el de repetición de la amplitud recibida: el periodo
del scan, salvo en el helicoidal, que repite cada *niveles* vueltas.

**Tipo esperado.** El sectorial unidireccional deja un solo lóbulo por periodo,
como el circular, y el clasificador no puede distinguirlos. Por eso para ese tipo
se espera «CIRCULAR».

**Periodo del raster bidireccional.** Con un nº impar de niveles, cada trama
empieza en el sentido contrario a la anterior, así que la amplitud repite cada
dos tramas (2T).

**Tipo esperado del raster unidireccional.** Pasa por el receptor una vez por
barra a intervalos iguales, como el helicoidal, así que para ese tipo se aceptan
los dos.

**Resultados** con 30 s de simulación, PRI 1 ms y suelo −15 dB. Antes del ajuste
del clasificador acertaba 7 de 8 tipos: fallaban el helicoidal y, según la
geometría, el cónico.

| Haz | Niveles | Tipos acertados | Periodos acertados |
|---|---|---|---|
| 5°, 10°, 20° | 3, 4, 6 | 8 de 8 | 8 de 8 |
| 2° | 3, 4, 6 | 7 de 8 (falla el helicoidal) | 8 de 8 |

* **Helicoidal con haz de 2°.** Con un haz de 2° y PRI de 1 ms, cada lóbulo
  tiene unos 4 pulsos y su forma no se puede comparar entre vueltas.
* **Cónico.** En el eje mismo del cono el periodo aparente es T/2.
* **Recibir siempre.** Con el suelo del original, el clasificador ve un solo
  lóbulo en casi todos los tipos.
