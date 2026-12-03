# Algoritmos de cálculo de PRI en PULPRO

Documento generado automáticamente desde las fichas del código (`pulpro/pri/algorithms.py`).
Para regenerarlo: `python tools/gen_doc_pri.py`.

## Tabla comparativa (0-5)

| Método | Descubre PRI | Precisión | Velocidad | Pérdidas | Jitter | Armónicos | Entrelazado denso | Sin PRI previo |
|---|---|---|---|---|---|---|---|---|
| Clásico secuencial (pri_saca · SITRADISER/MINISDEF) | no | 4 | 5 | 4 | 4 | 1 | 2 | 0 |
| SDIF SITRADISER (histogramas + MCD) | sí | 2 | 5 | 3 | 2 | 3 | 1 | 4 |
| CDIF (histograma acumulativo de diferencias) | sí | 4 | 3 | 5 | 3 | 4 | 4 | 5 |
| SDIF (histograma secuencial de diferencias) | sí | 4 | 4 | 4 | 3 | 3 | 3 | 5 |
| PRI Transform (Nishiguchi-Kobayashi, con tolerancia de jitter) | sí | 5 | 2 | 3 | 2 | 5 | 3 | 5 |
| Espectral DFT de TOAs (SITRADISER) | sí | 3 | 3 | 4 | 3 | 4 | 2 | 4 |
| First-look en streaming (FPGA DASPHOTONICS) | sí | 2 | 4 | 3 | 4 | 2 | 2 | 4 |
| Híbrido: SDIF → PRI Transform → pri_saca | sí | 5 | 3 | 4 | 3 | 5 | 4 | 5 |

## Clásico secuencial (pri_saca · SITRADISER/MINISDEF)

*Familia:* Búsqueda guiada · *Complejidad:* O(n) por tren · *Descubre el PRI:* no · *Origen:* SITRADISER v6.1 · estpri/pri_saca.m, pri_star.m, pri_sup.m

Sigue la secuencia de TOAs esperando un pulso cada PRI ± T. Necesita que el analista le dé el PRI (o que lo proponga otro método). Es el algoritmo de 'Extracción de PRIs' de SITRADISER.

**Aporta frente a los demás**

- El más rápido y sencillo cuando el PRI ya se conoce (biblioteca, raster o histograma).
- Tolera pérdidas de pulsos (parámetro D) y resincroniza el tren.
- Extrae los índices exactos de cada pulso: ideal para crear la capa del emisor.
- Comportamiento predecible y fácil de auditar; es el código ya validado en MINISDEF.

**Empeora frente a los demás**

- No descubre el PRI: sin un valor de partida no sirve (frente a CDIF, SDIF, PRI Transform).
- Solo PRI constante: con stagger o deslizante extrae fragmentos.
- Con C pequeño y entrelazado denso puede enganchar pulsos de otros emisores.

**Recomendado para:** Seguimiento de una amenaza conocida o segunda fase tras un método de descubrimiento.

| Parámetro | Por defecto | Descripción |
|---|---|---|
| PRI buscado (µs) | 1000.0 | PRI que se quiere extraer. |
| Tolerancia T (µs) | 5.0 | Tolerancia absoluta de la búsqueda (T en SITRADISER). |
| Pulsos coincidentes C | 5 | Pulsos consecutivos que deben cumplir el PRI para iniciar un tren. |
| Pulsos perdidos D | 3 | PRIs consecutivos sin pulso admitidos antes de resincronizar. |
| Mínimo de pulsos por tren | 10 | Trenes con menos pulsos se descartan. |
| Repetir hasta agotar | True | Tras extraer un tren vuelve a buscar el mismo PRI (varios emisores iguales). |

## SDIF SITRADISER (histogramas + MCD)

*Familia:* Histograma de diferencias · *Complejidad:* O(n·L) · *Descubre el PRI:* sí · *Origen:* SITRADISER v6.1 · sdif/sdif.m, sdif_umb.m, sdif_pri.m

Calcula los histogramas de diferencias de orden 1..L, aplica el umbral exponencial de sdif_umb.m, toma el máximo de cada nivel y obtiene el PRI como máximo común divisor de los picos (sdif_pri.m).

**Aporta frente a los demás**

- Reproduce exactamente el 'Histograma de diferencias de DTOAs' del programa original.
- Muy rápido y sin parámetros delicados: útil como primera mirada.
- El MCD de los picos corrige el caso en que el máximo está en 2·PRI.

**Empeora frente a los demás**

- Da un único PRI: con varios emisores solo devuelve el dominante (CDIF/SDIF M&P extraen varios).
- El MCD se rompe con PRIs no conmensurables o con jitter (redondeo a µs enteros).
- No extrae el tren por sí mismo (se completa con pri_saca).

**Recomendado para:** Primera estimación rápida de un emisor dominante ya aislado en una capa.

| Parámetro | Por defecto | Descripción |
|---|---|---|
| Niveles de diferencia | 4 |  |
| Nº de bins | 1000 |  |
| PRI máximo (µs) | 1000.0 | Igual que MaxPri en sdif.m |
| Constante x del umbral | 0.75 |  |
| Constante k del umbral | 0.95 |  |
| Extraer tren con pri_saca | True |  |
| Tolerancia relativa T (%) | 2.0 | Tolerancia de la búsqueda secuencial en % del PRI candidato. |
| Pulsos coincidentes C | 5 | Pulsos consecutivos que deben cumplir el PRI para iniciar un tren. |
| Pulsos perdidos D | 3 | PRIs consecutivos sin pulso admitidos antes de resincronizar. |
| Mínimo de pulsos por tren | 10 | Trenes con menos pulsos se descartan. |

## CDIF (histograma acumulativo de diferencias)

*Familia:* Histograma de diferencias · *Complejidad:* O(n·L), L = niveles hasta el PRI máximo · *Descubre el PRI:* sí · *Origen:* Mardia (1989); Milojevic y Popovic (1992)

Acumula los histogramas de diferencias de orden 1, 2, 3... Un pico τ es candidato si supera el umbral y 2τ también lo supera (prueba de armónicos). El tren se extrae con pri_saca y se repite con los pulsos restantes.

**Aporta frente a los demás**

- El más robusto frente a pulsos perdidos y ruido: la acumulación refuerza los PRIs reales.
- La prueba τ/2τ elimina la mayoría de armónicos, cosa que el SDIF SITRADISER no hace.
- Separa varios emisores entrelazados (extrae y repite).

**Empeora frente a los demás**

- Más lento que SDIF: hay que acumular todos los niveles antes de decidir.
- Con PRIs largos (2τ fuera de rango) la prueba de armónicos no se puede aplicar.
- Stagger y jitter grande (>5 %) ensanchan los picos y pueden ocultarlos.

**Recomendado para:** Análisis offline de grabaciones con varios emisores y muchas pérdidas.

| Parámetro | Por defecto | Descripción |
|---|---|---|
| PRI mínimo (µs) | 2.0 |  |
| PRI máximo (µs) | 5000.0 |  |
| Nº de bins | 2000 |  |
| Nivel máximo | 64 | Se detiene antes si todas las diferencias superan el PRI máximo. |
| Umbral Milojevic-Popovic (x, k) | False | Si no se marca se usa el umbral estadístico: fondo Erlang + z·σ. |
| Umbral estadístico z (σ) | 5.0 | Número de desviaciones sobre el fondo esperado de pulsos no relacionados. |
| Constante x (M-P) | 0.35 |  |
| Constante k (M-P) | 0.3 |  |
| Tolerancia relativa T (%) | 2.0 | Tolerancia de la búsqueda secuencial en % del PRI candidato. |
| Pulsos coincidentes C | 5 | Pulsos consecutivos que deben cumplir el PRI para iniciar un tren. |
| Pulsos perdidos D | 3 | PRIs consecutivos sin pulso admitidos antes de resincronizar. |
| Mínimo de pulsos por tren | 10 | Trenes con menos pulsos se descartan. |

Referencias:

- H. K. Mardia, IEE Proc. F, 1989
- D. J. Milojevic, B. M. Popovic, IEE Proc. F, 1992

## SDIF (histograma secuencial de diferencias)

*Familia:* Histograma de diferencias · *Complejidad:* O(n·L), decide nivel a nivel · *Descubre el PRI:* sí · *Origen:* Milojevic y Popovic (1992)

Analiza cada nivel de diferencias por separado. En el nivel 1 solo acepta si hay un único pico; en niveles superiores prueba los picos de menor a mayor, descartando los múltiplos de otro pico (subarmónicos). El tren se extrae con pri_saca y se vuelve a empezar.

**Aporta frente a los demás**

- Más rápido que CDIF: suele decidir en los primeros niveles sin acumular.
- Necesita menos memoria (un histograma cada vez).
- Extrae varios emisores, a diferencia del SDIF SITRADISER.

**Empeora frente a los demás**

- Algo menos robusto que CDIF con muchas pérdidas: un nivel aislado tiene menos cuentas.
- El umbral necesita ajuste fino en entornos densos.
- Mismo problema que CDIF con stagger y jitter grande.

**Recomendado para:** Equilibrio velocidad/precisión; precálculo en tiempo casi real.

| Parámetro | Por defecto | Descripción |
|---|---|---|
| PRI mínimo (µs) | 2.0 |  |
| PRI máximo (µs) | 5000.0 |  |
| Nº de bins | 2000 |  |
| Nivel máximo | 16 |  |
| Umbral Milojevic-Popovic (x, k) | False | Si no se marca se usa el umbral estadístico: fondo Erlang + z·σ. |
| Umbral estadístico z (σ) | 5.0 | Número de desviaciones sobre el fondo esperado de pulsos no relacionados. |
| Constante x (M-P) | 0.25 |  |
| Constante k (M-P) | 0.3 |  |
| Tolerancia relativa T (%) | 2.0 | Tolerancia de la búsqueda secuencial en % del PRI candidato. |
| Pulsos coincidentes C | 5 | Pulsos consecutivos que deben cumplir el PRI para iniciar un tren. |
| Pulsos perdidos D | 3 | PRIs consecutivos sin pulso admitidos antes de resincronizar. |
| Mínimo de pulsos por tren | 10 | Trenes con menos pulsos se descartan. |

Referencias:

- D. J. Milojevic, B. M. Popovic, 'Improved algorithm for the deinterleaving of radar pulses', IEE Proc. F, 1992

## PRI Transform (Nishiguchi-Kobayashi, con tolerancia de jitter)

*Familia:* Transformada · *Complejidad:* O(n·m), m = pulsos en la ventana de PRI máximo · *Descubre el PRI:* sí · *Origen:* Nishiguchi y Kobayashi (2000), modificada

Suma los pares de pulsos con una fase compleja que depende del PRI: los PRIs reales se suman en fase y sus armónicos (2τ, 3τ...) se cancelan. La versión implementada admite jitter (bins solapados) y reinicia el origen de fase por bloques.

**Aporta frente a los demás**

- Suprime los armónicos de forma natural, sin pruebas τ/2τ (mejor que CDIF/SDIF).
- Espectro limpio: muy útil para ver de un vistazo cuántos PRIs hay.
- Detecta el PRI de trama de un stagger (los sub-PRIs se cancelan).

**Empeora frente a los demás**

- Más lento que los histogramas: trabaja con todos los pares dentro del PRI máximo.
- Más sensible al jitter que CDIF/SDIF: con jitter alto hay que acortar el bloque y pierde ganancia.
- Por sí solo no asigna pulsos: la extracción se hace con pri_saca.

**Recomendado para:** Señales de buena calidad y PRI estable; confirmar candidatos de otros métodos.

| Parámetro | Por defecto | Descripción |
|---|---|---|
| PRI mínimo (µs) | 2.0 |  |
| PRI máximo (µs) | 5000.0 |  |
| Nº de bins | 2000 |  |
| Tolerancia de jitter ε (%) | 0.5 |  |
| Bloque de fase (nº de PRIs) | 20 | Cuántos PRIs se mantiene el origen de fase. Más largo = más ganancia, menos tolerancia al jitter. |
| Umbral β·(nº pares) | 0.5 | Fracción mínima de pares en fase (coherencia). |
| Umbral γ·ruido | 1.5 | Múltiplo del módulo esperado si las fases fueran aleatorias. |
| Extraer trenes con pri_saca | True |  |
| Tolerancia relativa T (%) | 2.0 | Tolerancia de la búsqueda secuencial en % del PRI candidato. |
| Pulsos coincidentes C | 5 | Pulsos consecutivos que deben cumplir el PRI para iniciar un tren. |
| Pulsos perdidos D | 3 | PRIs consecutivos sin pulso admitidos antes de resincronizar. |
| Mínimo de pulsos por tren | 10 | Trenes con menos pulsos se descartan. |

Referencias:

- K. Nishiguchi, M. Kobayashi, 'Improved algorithm for estimating pulse repetition intervals', IEEE Trans. AES, 2000

## Espectral DFT de TOAs (SITRADISER)

*Familia:* Transformada · *Complejidad:* O(n·P), P = puntos de PRI evaluados · *Descubre el PRI:* sí · *Origen:* SITRADISER v6.1 · dft/appdft.m, dftpri.m

DFT-Welch de los TOA (dftwelch.m): para cada PRI de prueba P promedia |Σ exp(−2πi·toa/P)|/N sobre bloques de N pulsos. Un tren con PRI T da picos en T, T/2, T/3... El PRI es el mayor P cuyos subarmónicos aparecen al menos C veces (dftpri.m).

**Aporta frente a los demás**

- Robusto frente a pulsos perdidos: un pulso que falta apenas reduce el módulo.
- No hay armónico en 2T (el módulo es casi nulo), a diferencia de los histogramas.
- Es la herramienta DFT del programa original, útil para comparar resultados.

**Empeora frente a los demás**

- Compromiso del bloque: con N pequeño pierde resolución en PRI; con N grande es sensible al jitter.
- El umbral fijo (0,15) supone un emisor dominante: con mezclas pierde los emisores débiles (frente a CDIF/SDIF).
- Con varios emisores aparecen muchos picos y la búsqueda de subarmónicos se confunde.

**Recomendado para:** Emisor aislado con PRI estable y muchas pérdidas.

| Parámetro | Por defecto | Descripción |
|---|---|---|
| PRI mínimo (µs) | 2.0 |  |
| PRI máximo (µs) | 5000.0 |  |
| Puntos de PRI | 2000 |  |
| Pulsos por bloque (Welch) | 64 | N de dftwelch.m: la DFT se calcula en bloques de N pulsos y se promedia. |
| Subarmónicos C | 3 |  |
| Tolerancia subarmónicos (%) | 1.0 |  |
| Extraer trenes con pri_saca | True |  |
| Tolerancia relativa T (%) | 2.0 | Tolerancia de la búsqueda secuencial en % del PRI candidato. |
| Pulsos coincidentes C | 5 | Pulsos consecutivos que deben cumplir el PRI para iniciar un tren. |
| Pulsos perdidos D | 3 | PRIs consecutivos sin pulso admitidos antes de resincronizar. |
| Mínimo de pulsos por tren | 10 | Trenes con menos pulsos se descartan. |

## First-look en streaming (FPGA DASPHOTONICS)

*Familia:* Seguimiento pulso a pulso · *Complejidad:* O(n·K), K = pistas activas · *Descubre el PRI:* sí · *Origen:* Documento técnico 'PRI First-Look en FPGA' (DASPHOTONICS, 2025)

Procesa los pulsos de uno en uno, como la FPGA: mantiene varias hipótesis (pistas) de PRI que se refuerzan cuando llega un pulso a k·PRI ± T y se crean nuevas a partir de las últimas DTOA. Da un PRI_precalc y una confianza para cada pulso.

**Aporta frente a los demás**

- Único método que funciona pulso a pulso, sin almacenar la captura (tiempo real).
- Proporciona PRI y confianza por pulso: se puede representar PRI_precalc frente a TOA.
- Sigue PRIs que cambian lentamente (deslizantes), cosa que los histogramas no hacen.

**Empeora frente a los demás**

- Menos preciso que los métodos batch: decide con información parcial.
- Con mucho entrelazado crea hipótesis falsas (armónicos, mezclas) que hay que depurar.
- Los valores son orientativos (no vinculantes), como indica el documento FPGA.

**Recomendado para:** Metadato PRI rápido durante la captura; vista previa antes del análisis fino.

| Parámetro | Por defecto | Descripción |
|---|---|---|
| PRI mínimo (µs) | 2.0 |  |
| PRI máximo (µs) | 5000.0 |  |
| Tolerancia T (%) | 1.0 |  |
| Coincidencias para LOCKED (C) | 6 |  |
| Pérdidas admitidas (D) | 3 |  |
| DTOA de los últimos pulsos | 6 | Pulsos anteriores con los que se crean hipótesis (tolera entrelazado). |
| Pistas máximas | 48 |  |
| Ganancia de seguimiento | 0.1 |  |
| Cobertura mínima del tren | 0.5 |  |
| Mínimo de pulsos por tren | 20 |  |

## Híbrido: SDIF → PRI Transform → pri_saca

*Familia:* Combinado · *Complejidad:* SDIF + transformada local · *Descubre el PRI:* sí · *Origen:* Análisis comparativo de algoritmos de extracción de PRI (doc. del proyecto)

Recomendación del análisis comparativo: SDIF propone candidatos con un umbral bajo, la PRI Transform los confirma en un entorno de ±10 % (descarta armónicos y afina el valor) y pri_saca extrae cada tren.

**Aporta frente a los demás**

- Combina la velocidad del SDIF con el rechazo de armónicos de la PRI Transform.
- La transformada solo se calcula alrededor de los candidatos: más rápida que completa.
- La extracción final con pri_saca mantiene la trazabilidad pulso a pulso.

**Empeora frente a los demás**

- Hereda las limitaciones del SDIF: si SDIF no propone un PRI, no se encontrará.
- Más parámetros que ajustar (los de ambos métodos).
- Igual que los demás, no resuelve stagger complejos sin un análisis posterior.

**Recomendado para:** Uso general offline cuando se quiere un resultado fiable sin ajustar mucho.

| Parámetro | Por defecto | Descripción |
|---|---|---|
| PRI mínimo (µs) | 2.0 |  |
| PRI máximo (µs) | 5000.0 |  |
| Nº de bins SDIF | 2000 |  |
| Nivel máximo SDIF | 16 |  |
| Umbral Milojevic-Popovic (x, k) | False | Si no se marca se usa el umbral estadístico: fondo Erlang + z·σ. |
| Umbral SDIF z (bajo) | 3.0 |  |
| Constante x (M-P) | 0.15 |  |
| Constante k (M-P) | 0.3 |  |
| Jitter PRI Transform ε (%) | 0.5 |  |
| Bloque de fase (nº de PRIs) | 20 |  |
| Umbral PRI Transform β | 0.5 |  |
| Candidatos SDIF a confirmar | 25 |  |
| Tolerancia relativa T (%) | 2.0 | Tolerancia de la búsqueda secuencial en % del PRI candidato. |
| Pulsos coincidentes C | 5 | Pulsos consecutivos que deben cumplir el PRI para iniciar un tren. |
| Pulsos perdidos D | 3 | PRIs consecutivos sin pulso admitidos antes de resincronizar. |
| Mínimo de pulsos por tren | 10 | Trenes con menos pulsos se descartan. |
