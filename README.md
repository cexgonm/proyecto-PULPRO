# PULPRO — Pulse Processor

Entorno de análisis y desentrelazado de descriptores de pulsos radar (PDW).
Hereda el módulo **Análisis Radar** de SITRADISER v6.1 (editor de ficheros de
pulsos) y añade:

* un **sistema de capas** al estilo AutoCAD (Layer Workspace), y
* un **Signal Explorer** con haces, modos, emisores e hipótesis,

siguiendo el documento *Arquitectura de Layer Workspace y Signal Explorer para
sistemas ELINT*. También incorpora **ocho métodos de cálculo de PRI**, cada uno
con su ficha de qué aporta y qué empeora frente a los demás.

## Instalación y arranque

Requisito: Python 3.10 o superior, probado con 3.13.9. Lo más sencillo es
hacer **doble clic en `PULPRO.bat`**, o arrastrar sobre él un `.mcm`, `.gpf`,
`.ngpdw` o `.pulpro`. El `.bat` no tiene rutas fijas: funciona desde cualquier
carpeta y con cualquier usuario.

* **Primera vez:** crea un entorno de Python propio en la carpeta `.venv`, junto
  al `.bat`, e instala `requirements.txt` (unos 300 MB; necesita internet). No
  toca el Python del sistema.
* **Siguientes veces:** arranca directamente. Si `requirements.txt` cambia,
  reinstala solo.
* **Qué Python usa:** el del sistema, nunca el de Anaconda o Miniconda. Prefiere
  3.13; si no lo hay, 3.12, 3.11, 3.10 y, por último, uno más nuevo.
* **Si no hay ninguno:** ofrece descargar Python 3.13.9 de python.org e
  instalarlo solo para el usuario actual, sin permisos de administrador. Si la
  descarga falla, lo intenta con `winget`.
* **Con otra versión de Python:** avisa e intenta instalar las bibliotecas con
  ella. Si no se puede, lo dice y ofrece instalar la 3.13.9.
* **Redes que inspeccionan HTTPS:** si el pip del Python instalado no puede
  conectar con pypi.org por los certificados, descarga el pip actual, que usa
  los certificados de Windows.
* **Entorno que no sirve:** si `.venv` se copió de otro equipo o se creó con
  Anaconda, lo detecta y lo rehace.
* **Opciones:**
  * `PULPRO.bat --check` dice qué Python se usaría y si el entorno sirve, sin
    cambiar nada;
  * `PULPRO.bat --setup` solo prepara el entorno;
  * `PULPRO.bat --reinstall` lo borra y lo vuelve a crear.

Al pasar la carpeta a otra persona o subirla a un repositorio no hace falta
incluir `.venv` (está en `.gitignore`): se regenera en el otro equipo.

Instalación manual, sin el `.bat`:

```powershell
pip install -r requirements.txt
```

```powershell
python -m pulpro
``` Con `python -m pulpro --demo`, o con Archivo → «Grabación de
demostración», se abre una grabación real que viene con PULPRO
(`pulpro/resources/demo`):

* Radares de banda S de Tlemcen, Bousfer, Ghazaouet y Arzew.
* Fichero GPF 1.0 de 118 s, con 9214 pulsos, del 28-10-2021. La antena del
  receptor estaba a 121°.
* Solo están los pulsos de cada iluminación, así que se ven los giros de antena:
  * dos radares que emiten a la vez en 2834 y 2851 MHz, con ARP de 5,1 s. Uno está
    a 113° con PRI fija de 2294 µs y el otro a 147° con PRI variable de 1948 a 2367 µs;
  * uno de 2945 MHz a 125°, con ARP de 10,2 s;
  * uno de 2997,6 MHz a 145°, con ARP de 10,2 s;
  * un emisor ágil en frecuencia y anchura a 171° (2922–2963 MHz, PW de 13 a 54 µs,
    pulsos largos de hasta 430 µs).

Archivo → «Escenario sintético (verdad conocida)» abre cuatro radares inventados
(`scan_scenario` en `pulpro/sim/synthetic.py`): uno de vigilancia, uno naval, un
stagger y uno ágil en frecuencia.

* Todos giran, con ARP de 5; 2,5; 6 y 4 s y lóbulos de 1,2° a 3°.
* La sensibilidad del receptor deja solo los pulsos del lóbulo principal.
* Como se sabe a qué radar pertenece cada pulso, sirve para comprobar el
  desentrelazado y el análisis de scan.

`demo_scenario`, el escenario de 0,4 s casi sin giro, se conserva solo para las
pruebas del PRI.

## Flujo de trabajo

1. **Abrir** un fichero de pulsos (Archivo → Abrir). La captura queda como
   capa **RAW**, que nunca se modifica. Formatos admitidos:
   * **`.mcm`** de SITRADISER.
   * **GPF 1.0** (DAS, little-endian) y **GPF 2.0** (Tecnobit, big-endian),
     detectados por su marca. Conservan la PA en dBm (pasada a V), el AOA en
     grados, la fecha real de grabación y el BW intrapulso (`pbw`). Detalles en
     [docs/FORMATO_GPF.md](docs/FORMATO_GPF.md).
   * **INDRA**: SCAN/SCATER (`.nscan`, `.pscan`, `elint-XX`), Aldebarán (`.ald`,
     el moderno y el antiguo «PROGRAMA ALDEBARAN») y alertadores **ALR-400** (sin
     extensión). El TOA se desenrolla (contador de 32 bits) y la PA en dBm se pasa
     a V. Detalles en [docs/FORMATO_INDRA.md](docs/FORMATO_INDRA.md).

   El formato se reconoce **por el contenido**, no por la extensión: ya no hace
   falta renombrar los ficheros (por ejemplo a `.pscan`) para que se abran.
   * **NG-PDW** (`.ngpdw`), según la guía del programador NG-PDW/NG-CDW;
     también se puede **grabar** en perfil A, B o C, con los segmentos de
     **señal I/Q y AM**. El NG-PDW hace de índice de la grabación segmentada, y la
     señal va dentro del propio fichero (extractos que se comparten) o en un
     fichero aparte `.ngiq` (grabaciones completas). Detalles en [docs/FORMATO_NGPDW.md](docs/FORMATO_NGPDW.md).
     Sigue la **revisión 3** de la especificación (2-dic-2026):
     * `ipm_type` lleva el código TMT NyP de la modulación intrapulso;
     * el TLV 0x0106 lleva el PRI first-look de la FPGA;
     * `file_version` vale 3.

     Los ficheros anteriores se siguen leyendo. Las copias corregidas de los
     documentos de formato, con control de cambios, están en
     `documentacion/revision3_control_cambios/`.

   Los formatos antiguos y NG-PDW **coexisten**. *Archivo → Convertir ficheros
   a NG-PDW* migra lotes de `.mcm` y `.gpf`. El **PRI precalculado** de NG-PDW
   (bloque PDW_PRI_PATTERN) se rellena con el cálculo de PRI de PULPRO: desde la
   ventana de PRI, por capas o de forma automática (*Análisis → PRI
   precalculado*), y PULPRO pregunta qué incluir al grabar.

   La selección o una capa se pueden grabar en `.mcm` o en NG-PDW, o exportar
   a **CSV** (*Archivo → Exportar pulsos a CSV*). Los descriptores nuevos (`snr`,
   `chan`, `imod`) solo se escriben en el `.mcm` si la captura los trae.
2. **Representar** hasta 6 gráficas apiladas con el eje X común, como en
   SITRADISER: barra *Representación* (eje X y botones DTOA, PA, PW, PF, AOA,
   MOP, TTC, PBW).
   * **MOP** (modulación intrapulso) usa los códigos de SITRADISER: ¿?, ESP, CW,
     FASE y FREC. Se lee de la variable `mop` del fichero si existe; si no, se
     deriva de TTC como `floor(ttc/10)`.
   * **Visualizar → Gráficas en ventana flotante** (Ctrl+Shift+F) saca las
     gráficas a una ventana independiente que se puede llevar a otra pantalla y
     maximizar. Los atajos (N, M, Esc…) funcionan también en ella. Al cerrarla,
     las gráficas vuelven a la ventana principal. PULPRO recuerda su posición y
     si estaba flotante.
   * **Visualizar → Polar AOA – amplitud** (Ctrl+Shift+P): ángulo = AOA, radio =
     PA (lineal o dB) u otro descriptor, con los colores, símbolos y visibilidad
     de las capas. Admite convención de rumbo (0º arriba, horario) o
     trigonométrica, se puede limitar al intervalo de TOA visible y permite
     marcar pulsos con rectángulo o lazo.
3. **Marcar** puntos con rectángulo (tecla 2) o lazo (tecla 3) en cualquiera de
   las gráficas. Mayús añade a la selección y Ctrl quita. Con la tecla 1 se
   navega (zoom con la rueda y desplazamiento con arrastre).
   **Cursor de pulso** (en el editor y en las gráficas de los análisis):
   * Un clic sobre un pulso, sin arrastrar y en cualquier modo, lo marca con un
     círculo y una línea vertical en todas las gráficas.
   * Junto al pulso se abre una ventanita con el nº de pulso, la capa, los
     valores de los ejes y el resto de descriptores (DTOA, PW, PF, PA, AOA, MOP…).
   * Con **← / →** se pasa al pulso anterior o siguiente en el orden del eje X;
     con TOA en el eje X es el orden temporal. **Mayús + ←/→** salta de 10 en 10,
     **Re Pág / Av Pág** de 100 en 100 e **Inicio / Fin** van al primero y al
     último.
   * La vista se desplaza sola para seguir al pulso.
   * Solo se recorren los pulsos de las capas visibles.
   * **Esc** o un clic en una zona vacía cierran la ventanita. Mientras está
     abierta, el primer Esc la cierra y el segundo desmarca la selección.
   * En capturas grandes la búsqueda usa todos los pulsos, no solo los dibujados.
4. **Trabajar con la selección**:
   * `N`: nueva capa con la selección.
   * `A` / `R` / `M`: añadir, quitar o mover la selección a la capa actual.
   * `I`: invertir. `Esc`: desmarcar.
5. **Capas**:
   * Unión, intersección y diferencia (con resultado estático o *derivado*).
   * Filtros paramétricos (`pf > 9000 and pw < 2`).
   * Dividir por un descriptor y fusionar.
   * Visible / congelar / bloquear.
   * Color, símbolo, tamaño y prioridad visual.
   * Historial, exportar e importar (`.layer`) y grabar como `.mcm`.
   * La capa **Residual** muestra lo que aún no está explicado.
6. **PRI** (Ctrl+P): elegir los datos (selección, capa, residual…) y el método,
   y leer la ficha *Aporta / Empeora*. Desde la ventana se puede:
   * calcular y ver el espectro con su umbral;
   * crear una capa por tren, seleccionar sus pulsos o abrir el raster;
   * en la pestaña *Comparativa*, ejecutar todos los métodos sobre los mismos datos.
7. **Raster** (Ctrl+R): TOA módulo PRI con ajuste fino. Un tren con el PRI
   correcto aparece como una línea horizontal, que se puede seleccionar con un
   rectángulo.
8. **Histogramas** (Ctrl+H) por capas superpuestas, con estadísticos.
9. **Signal Explorer**:
   * promover capas a **haz**;
   * agrupar haces en **modos** y modos en **emisores**;
   * crear **hipótesis** alternativas;
   * «Mostrar solo» una entidad;
   * ver su **genealogía** (trazabilidad hasta los PDWs).
10. **Guardar proyecto** (`.pulpro`, JSON): guarda capas, entidades e
    historial de cálculos de PRI. La captura `.mcm` no se copia; se referencia.

## Preprocesado

Como en SITRADISER, el menú **Preprocesado** reúne los cargadores y el
preprocesado de capturas:

| Menú | Función | Origen |
|---|---|---|
| Señal digitalizada (LeCroy, Tektronix, PDA, osciloscopios R&S) | Extrae los PDW de una captura segmentada: detección en la envolvente AM con suavizado, unión de separaciones, supresión de espúreos, umbral automático (70 % del máximo) o fijo y blanqueo. Estima TOA, PW, PA, PF (RF + FM) y, opcionalmente, TTC y PBW con el análisis intrapulso. Permite probar los parámetros en un segmento antes de procesar. Guarda el índice `.mcm` (junto a la señal) o un **NG-PDW con la señal**, y exporta a CSV. | apppreprocesado, PrepLcry, prep_tek, preppda, am_estpw, am_estpa, fm_estpf |
| Ficheros de pulsos INDRA | SCAN/SCATER, Aldebarán y ALR-400, reconocidos por el contenido | Prepscan, PrepAldeba, PrepScater |
| Muestras intrapulso INDRA | Ficheros de un pulso (clase 2): I/Q, frecuencia instantánea y clasificación | scater_intra_prep |
| Convertir ficheros a NG-PDW | Migración por lotes, con PRI precalculado y, si hay captura asociada, la señal I/Q y AM | — |
| Exportar pulsos a CSV | Selección, capa actual o toda la captura | tabla de descriptores de SITRADISER |

La ventana de señal digitalizada tiene, además, las ayudas del entorno de
preprocesado del original (manual de SITRADISER, apartado 6.2.5):

* **Información adicional:** la cabecera de cada canal (fecha, hora, canales,
  escala, offset, sintonía, GPS, dispositivo…).
* **Señales:** qué se dibuja al probar un segmento: AM (con envolvente filtrada,
  umbral y pulsos), FM e I/Q.
* **Trazas:** dibuja cada segmento mientras se preprocesa. Es lento; conviene
  usarlo con pocos segmentos, como en el original.
* **Revisar en el editor (sin guardar):** abre el resultado con todas las
  herramientas (histogramas, gráficas, densidad, raster, DFT, ordenación,
  intrapulso…) antes de grabarlo. La ventana sigue abierta para reprocesar o
  guardar.

**Grabaciones de un receptor ESM** (WAV estéreo I/Q o mono en FI, SigMF, `.cnt`,
Rohde & Schwarz `.iq.tar`, `.iqw` y `.wv`, I/Q binario). Se abren en la misma ventana de preprocesado:

* La envolvente AM es |I + jQ|, o la de la señal analítica si la grabación es real
  en FI. Con ella se detectan los pulsos.
* El umbral automático es un margen en dB sobre el nivel de ruido, 12 dB por
  defecto. El 70 % del máximo de LeCroy no sirve aquí, porque en una grabación
  continua hay tramos sin pulsos.
* La grabación se procesa entera, por bloques solapados para no cortar pulsos.
* La PF es la RF de sintonía más la frecuencia media del pulso, medida en la I/Q.
* Los PDW quedan asociados a la grabación: el análisis intrapulso y el de forma de
  pulso leen directamente de ella. Se pueden grabar en `.mcm` como índice o en
  NG-PDW con un segmento I/Q alrededor de cada pulso, como los dispara la FPGA.

Validado con una grabación SigMF y WAV generada por el simulador (pulsos chirp y
Barker 13 con ruido entre ellos):

* se recupera el 97 % de los pulsos, con el TOA a menos de 50 ns y la PW a menos
  de 30 ns de la verdad;
* la PF queda a 0,007 MHz;
* el análisis intrapulso reconoce el Barker 13;
* el NG-PDW resultante da el mismo análisis intrapulso que la grabación en los 193
  pulsos de la prueba.

Los pulsos que faltan son pulsos de emisores distintos que se solapan en el tiempo.

**Validación con las capturas LeCroy reales** (`ejemplos/capturas lecroy`,
Almería 2017). El preprocesado reproduce **exactamente** los `.mcm` que generó
SITRADISER: mismos TOA, PW, PA y PF.

| Captura | Parámetros | SITRADISER | PULPRO |
|---|---|---|---|
| GHAZAOUETAD (200 MHz, 1365 segmentos) | Fm 50 MHz, unir 5 µs | 1419 pulsos | los 1419 idénticos (+1 al final) |
| finador2935 (25 MHz, 4096 segmentos) | Fm de la captura, unir 0,1 µs | 15 809 pulsos | los 15 809 idénticos |

## Simulación

El menú **Simulación** tiene las tres opciones del simulador radar de SITRADISER:

| Opción | Sustituye a | Qué hace |
|---|---|---|
| Simulador inter + intrapulso (escenarios) | `simula/appsim` y `siminterintra` | Escenario de varios emisores, receptor e I/Q segmentada (abajo) |
| Simulador intrapulso | `appsimintra` | Banco de prueba de un pulso: modulación, SNR, desintonía y análisis |
| Simulador de scan de antena | `appsimscan` | Cinemática del scan, nivel recibido y prueba del clasificador de scan |

**Ficheros `.sii`.** Los ficheros del simulador inter/intrapulso del original se
abren con *Archivo → Abrir* o como señal del preprocesado. Al abrirlos se cargan:

* los PDW del fichero, que son la verdad de la simulación;
* la señal, regenerada pulso a pulso con `genintra`;
* la verdad por emisor, que *Capas desde la verdad de simulación* convierte en capas.

El conversor `.sii → .wav` del original lo sustituye **Exportar señal I/Q**, que
ahora funciona también con `.sii`.

**Simulador inter + intrapulso (escenarios)** sustituye a `simula/appsim` de
SITRADISER. Simula escenarios con varios emisores (10 tipos de PRI, PW y PF
conmutadas o con saltos, 7 tipos de scan) y un modelo de receptor (sensibilidad,
banda, saturación, ruido, cuantificación del TOA, tiempo muerto y solapes).

Genera por bloques, así que la duración no está limitada por la memoria: una hora
de escenario con 10 emisores produce 21 millones de pulsos en 2 minutos, con
menos de 250 MB de memoria. Escribe NG-PDW, CSV o `.mcm` y la verdad de cada
pulso; *Capas desde la verdad de simulación* crea una capa por emisor.

Opcionalmente genera también la **señal I/Q segmentada**, con las 13 modulaciones
intrapulso de SITRADISER (chirp, Barker, Frank, P1–P4, Costas…). Produce NG-PDW +
`.ngiq` como la grabación de la FPGA, así que sirve de banco de pruebas para el
equipo y para el análisis intrapulso.

**Exportar señal I/Q** (*Archivo* o *Preprocesado*) reconstruye la señal continua
de cualquier captura con señal, simulada o grabada, en WAV (RF64 por encima de
4 GB), SigMF con una anotación por pulso, binario para generadores Keysight o
`.wv` de Rohde & Schwarz. Detalles en [docs/SIMULACION.md](docs/SIMULACION.md).

**Simulador intrapulso** (port de `appsimintra` + `genintra` + `res_sim_intra`):
genera un pulso con cualquiera de las 13 modulaciones (con los mismos controles y
rangos que el original: PW, BW, nº de niveles, simetría, Fm, SNR, borde lateral y
desintonía) y lo analiza con el análisis intrapulso de PULPRO: amplitud,
FFT + FFT², frecuencia y fase instantáneas y el TTC detectado. Añade una semilla
(para repetir el ruido y los códigos aleatorios) y *Probar todas las
modulaciones*, que simula y analiza las 13 de una vez.

**Simulador de scan de antena** (port de `appsimscan` + `sim_scan`): los 8 tipos
del original (fijo, circular, helicoidal, sectorial y raster bidireccional y
unidireccional, cónico), con la vista del apuntamiento y el nivel recibido. Además
genera un **tren de pulsos** con la PRI elegida (el original muestreaba cada 10
ms), con jitter, ruido de amplitud y pérdida por sensibilidad, para:

* *Analizar scan (kurtosis)*: periodo (autocorrelación, HPS, consenso) y tipo con
  el clasificador de Barshan & Eravci (kurtosis, lóbulos, amplitud y tiempos);
* *Abrir en el editor*, para usar Análisis → Scan con todas sus opciones;
* *Probar el clasificador con todos los tipos*: tabla de tipo y periodo
  estimados frente a la verdad.

Con ayuda de este banco se ha ajustado el clasificador (ver *Scan: técnicas
añadidas*). Ahora acierta los 8 tipos y sus periodos con haces de 5° a 20° y 3, 4
o 6 niveles. Con 2° falla solo el helicoidal: a PRI 1 ms cada lóbulo tiene 4
pulsos y su forma no se puede comparar.

Dos parejas no se pueden separar desde el receptor, porque dan la misma secuencia
de lóbulos:

* el sectorial unidireccional y el circular;
* el raster unidireccional y el helicoidal.
*Corrección respecto al original:* `nivel_pa` dividía la ganancia del haz por el
nivel de elevación, así que los niveles bajos del raster llegaban más fuertes;
aquí se multiplica. *Mejora de PULPRO:* por defecto se pierden los pulsos por
debajo del suelo (−15 dB), como en un receptor real. El original los recibía
todos con ese suelo, y entonces el clasificador no separa los lóbulos; la
casilla *Recibir siempre* recupera el comportamiento original.

## Análisis señales LPI

El menú **Análisis señales LPI** sustituye a la opción de señal continua del
original (`simulador_cw` y `analisis_cw` de `appmain`). Agrupa sus dos
subapartados, **Simulador CW** y **Análisis CW**, más el **Visor NG-CDW**, que es
una mejora de PULPRO.

**Análisis CW** (sustituye a `appcontinuo`) abre grabaciones continuas (`.cnt` de SITRADISER,
WAV, SigMF, R&S `.wv`, I/Q binario) mapeadas en memoria: señal y espectro con filtro y diezmado, amplitud,
frecuencia y fase instantáneas (con recuperación de portadora para BPSK/QPSK), trunking y el espectro de
cada magnitud (cadencia de la modulación), más un resumen automático (portadora, anchos −3/−20 dB y 99 %,
profundidad AM, desviación FM, tipo). **Simulador CW** (sustituye a `simcw`)
genera tono, AM, FM/FMCW/FSK, PM/BPSK y banda lateral por bloques, en SigMF, WAV o `.cnt`.

### Descriptores NG-CDW (mejora de PULPRO)

NG-CDW es la parte de la especificación NG para señales de ciclo de trabajo ≥ 40 %
(FMCW, CW modulada, LPI). Describe la señal con un evento por chirp o por ventana.
PULPRO la lee, la escribe y la extrae de cualquier grabación continua
(`pulpro/io/ngcdw.py`, `pulpro/analysis/cdw.py`). Los bloques implementados son:

* CDW_TEMP, CDW_FREQ_MOD, CDW_PHASE, CDW_FINGERPRINT y CDW_DRFM;
* los de longitud variable: CDW_STEP_LIST, CDW_IF_LAW y CDW_PHASE_JUMPS;
* SESSION_METADATA, en el mensaje de control.

Se usa en tres sitios:

* **Análisis CW → «Extraer NG-CDW…»**: procesa el tramo o la grabación completa,
  por bloques, y graba un `.ngcdw` en perfil B o C.
  * La ley de frecuencia se promedia en D muestras por punto. D se elige automáticamente:
    unos 400 puntos por periodo de la modulación, más si hay ruido.
  * Se corta en los saltos, los puntos de giro y los huecos de la señal; cada tramo con
    señal es un burst, con su BRI.
  * Cada chirp se ajusta y se clasifica como rampa, triángulo, senoide, escalones (stepped-FM)
    o NLFM.
  * Sin chirps, va por ventanas: CW, BPSK o polifásico, con los saltos de fase.
  * En el perfil C se miden además la fase inicial, el ruido de fase, la coherencia y la fase
    de chirp a chirp, y se graban la ley de frecuencia y la huella.
  * Si existe `<raíz>_verdad.ngcdw`, se compara con ella automáticamente.
* **Simulador CW → «Grabar la verdad NG-CDW»**: con FM y moduladora de tono, rampa,
  triángulo o multinivel, graba `<raíz>_verdad.ngcdw` con los chirps o escalones exactos.
* **Visor NG-CDW**, que también se abre desde Fichero → Abrir con un `.ngcdw`:
  * la ley tiempo-frecuencia de los eventos, con la ley medida y los saltos de fase;
  * cada parámetro en el tiempo o en histograma, y la tabla de eventos;
  * «Abrir la señal», que lleva al análisis CW en el tramo del evento elegido;
  * la comparación con otro NG-CDW y la exportación a CSV.

Resultados con la verdad del simulador (2 MHz de muestreo, ±400 kHz, 2 kHz, SNR 20 dB):

| Forma | Emparejados | Error mediano de TOA | Error de duración | Error de frecuencias | Error de pendiente |
|---|---|---|---|---|---|
| Rampa | 98 de 100 | 250 ns | 0,00 % | 0,4 kHz | 0,03 % |
| Triángulo | 198 de 200 | 250 ns | 0,04 % | 0,5 kHz | 0,06 % |
| Senoide | 197 de 199 | 490 ns | 0,24 % | 0,6 kHz | 0,25 % (media) |
| Multinivel | 82 de 84 | 250 ns | 0,00 % | 0,2 kHz | — |

Los dos eventos que faltan en cada caso son el primero y el último de la grabación, que
están cortados. A 5 dB de SNR la rampa se sigue extrayendo entera, con un error de
pendiente del 2 %.

Además, `psk_order`, el detector de BPSK/QPSK del análisis CW, mide ahora la fracción de
energía de la línea espectral. Antes comparaba el pico con la mediana del espectro, y así no
detectaba una BPSK sobremuestreada (mejora de PULPRO).

## Capturas grandes

PULPRO abre capturas de decenas de millones de pulsos:

* **NG-PDW** se lee con el fichero mapeado en memoria. Los mensajes con pulsos
  de disposición fija, lo habitual, se leen de golpe sin bucle por pulso; el
  resto, bloque a bloque. Se siguen comprobando todos los CRC.
* Los descriptores que llegan en float32 se guardan así (el TOA siempre en
  float64): la mitad de memoria.
* **Gráficas, vista polar y ventanas de análisis:** cuando un trazo tiene muchos
  puntos, solo se dibujan los visibles y uno por celda del tamaño del símbolo. El
  dibujo es igual que con todos los puntos y se recalcula al hacer zoom. La
  selección, las capas y los análisis usan siempre todos los pulsos.
* Varios cambios de capas seguidos se redibujan una sola vez.

Medidas con una hora de escenario simulado (21,2 millones de pulsos, NG-PDW de
1,27 GB):

| Operación | Tiempo |
|---|---|
| Abrir el fichero y dibujar 4 gráficas y la polar | 72 s (memoria: 2,35 GB) |
| Zoom a 10 s de captura | 0,7 s |
| Selección con rectángulo | 5 s |
| Crear 10 capas desde la verdad de la simulación | 48 s (memoria: 3,6 GB) |
| «Ver todo» con las 11 capas | 32 s |

Antes de esta fase, abrir 2,4 millones de pulsos tardaba 66 s (ahora 9 s) y 21
millones no llegaban a abrirse en 10 minutos. Las operaciones sobre la vista
completa siguen siendo lentas con estos tamaños. Para trabajar con capturas tan
grandes conviene acotar antes por tiempo o por capas.

## Análisis de la fase 2 (SITRADISER)

Todas las ventanas trabajan sobre los datos que se elijan: selección, capa
actual, cualquier capa, residual, RAW o una entidad del Signal Explorer. Los
puntos se pintan con el color de su capa. Lo que se marque con el ratón pasa
a la selección del editor. Cada ventana puede crear capas con el resultado y
**guardar el resultado** en el proyecto para el informe.

| Menú | Función | Origen |
|---|---|---|
| Análisis → Automático e interpulso (Ctrl+Shift+I) | Estadísticas de PRI, PW y PF: tipo y niveles (constante, jitter, random, stagger, switch), PRI agrupada (PPG/PGRI), PRF, **PVPRI** (periodo de variación de la PRI), estadísticos con asimetría y kurtosis, **intervalo marcable** en el histograma para recalcular, y pestaña **Gráficas** con los pulsos dentro de los márgenes calculados | appresul, appinter, res_*.m, pvpri.m, apphisto, rep_graficas, graf_res.m |
| Análisis → Scan (Ctrl+Shift+S) | Haces, parámetros de haz, clustering de haces, periodo y tipo (circular/sectorial), DFT, ancho de haz en grados, formas de lóbulo. Pestaña **Técnicas ARP / tipo**: periodo por autocorrelación (Barshan-Eravci) y por periodograma con suma de armónicos, consenso, **scan rate en Hz, rpm y °/s**, y tipo (circular, sectorial, raster, helicoidal, cónico, sin scan) por kurtosis y lóbulos principales | appscan, appscn, scn_*.m + Barshan & Eravci, IEEE TAES 2012 |
| Análisis → Resultados / informe (Ctrl+Shift+R) | Informe HTML (se abre también con Word) con captura, capas, entidades, cálculos de PRI y resultados guardados | appword |
| Herramientas → Análisis grupal (Ctrl+Shift+G) | Detección de grupos por ventana, codificación, TOA(0), pulsos por grupo, extracción parcial o total | appgrp, grp_*.m |
| ECM → Análisis RGPO | Grupos pulso real + falso, retardo frente a TOA, ajuste parabólico en el marco dibujado: aceleración, velocidad y distancia; curva teórica; look-through | appecm, est_par_rgpo.m |
| ECM → Cover pulse | Umbral de PW cubierta/amenaza, raster sincronizado (×/÷ factor, fase, ajuste fino), evolución e histograma de secuencias, sincronización con la PRI | appcoverpulse, cvp_*.m |
| Visualizar → Densidad | Pulsos por intervalo de tiempo apilados por capa, con TOA-PA debajo | appdens, dens_toa.m |
| Visualizar → Ordenación | Valores ordenados (una curva por capa): cada meseta es un modo | apporden |
| Visualizar → Clustering 2D/3D | Máximo del histograma bidimensional (PW-PA, PW-PF u otros), vista 2D y 3D, «siguiente cluster» | appclust, cluster2.m |

**Interpulso, como la pantalla appinter del original.** Para PRI, PW y PF hay
PRI/PW/PF máxima y mínima, resolución, «% Eliminación espúreos» (empieza en 1 %,
como en SITRADISER) y la casilla **Realimentar** (márgenes por percentiles). En
PRI están además la ventana de grupos y **Recalcular DTOAs**:

* Marcada: la DTOA se recalcula con los pulsos elegidos.
* Desmarcada: se usan las DTOA de la captura completa.

El texto de resultados da el tipo, los márgenes, el nº de PRIs (PWs, PFs)
detectados y la tabla de niveles con su % y su desviación. Para analizar
**varias capas a la vez** están las fuentes «Capas marcadas en el panel (unión)»
y «Capas visibles (unión)». Se eligen igual en todas las ventanas de análisis.
El campo «Variación PRI (Hz)» del original no se ha portado, porque su código
estaba desactivado: la PVPRI se calcula siempre.

### Sobre la señal bruta

Estos dos análisis leen la captura AM/FM/I/Q además de los PDWs. PULPRO
encuentra el fichero por el `info.name` del `.mcm`, con la misma raíz y en la
misma carpeta. Si no lo encuentra, lo pide; también se puede elegir con
*Análisis → Fichero de señal bruta*, y se guarda en el proyecto.

| Menú | Función | Origen |
|---|---|---|
| Análisis → Intrapulso (Ctrl+Shift+T) | Por pulso: I/Q, FFT y FFT², frecuencia instantánea, constelación, fase 0/π, correlación. Clasificación con el código TTC de SITRADISER: sin modular, pseudoaleatoria, Barker 2-13, chirp ascendente/descendente/en V/escalón, no lineal; con frecuencias mín/media/máx. Opciones de filtro LMS y demodulación a 50 MHz. Crea una capa por tipo de modulación. | appintra, ana_intra.m, det_*.m, pll_fase.m |
| Análisis → Forma de pulso / pendientes | Tiempos y pendientes de subida y bajada, percentiles 90-50-10, formas (superpuestas, lineal, cascada, plano), gálibos, histogramas y resultados por nivel de PW. Avance y retroceso por bloques de pulsos. | appendnt, tsb_*.m |

Formatos de señal:

* **Tektronix** (.AMA/.AMB, .FMA/.FMB, .I, .Q): probado con
  `senales_test/senal_pulsada`.
* **LeCroy** (.lam AM, .lfm FM, .li I, .l16 FI de 160 MHz): probado con las
  capturas de Almería 2017.
* **Rohde & Schwarz** (mejora de PULPRO, `pulpro/io/rohde.py`; probado con
  ficheros sintéticos que siguen la estructura documentada, a falta de ficheros
  reales):
  * **Osciloscopios RTO, RTE, RTP y MXO**: exportación binaria `X.bin` (cabecera
    XML) + `X.Wfm.bin` (muestras int8, int16, float o XY). Se puede abrir
    cualquiera de los dos. Cada adquisición del **historial** (modo segmentado)
    es un segmento, como los disparos de LeCroy; el instante de disparo sale de
    las marcas de tiempo del historial. Las entradas se asignan como en LeCroy:
    **CH1 = AM** (vídeo), **CH2 = FM** (discriminador, ×−250 MHz/V), **CH3 = I**
    (FI real) y **CH4 = Q**. Si la exportación no trae marcas de tiempo, los
    segmentos se suponen seguidos y la descripción lo avisa.
  * **Analizadores FSW, FSV, FPL, ESW…**: `.iq.tar` (XML + I/Q int8 a float64,
    complejo, real o polar, con su escala en voltios y la frecuencia central),
    leído dentro del tar sin extraerlo; y `.iqw` (float32 sin cabecera): al
    abrirlo se pregunta el muestreo, la RF y el orden (I,Q intercalado o por
    bloques), o se toman de un `_parametros.txt`.
  * **Generadores SMW, SMBV…**: `.wv` (I/Q int16). Los `.wv` cifrados no se pueden
    leer.
* **NG-PDW** con señal dentro o con su `.ngiq` aparte; el `.ngiq` también se
  abre solo.
* Si una captura tiene I y Q pero no AM, la AM se calcula como |I + jQ|. La FI real
  se baja con la FI del fichero (`if_mhz`), no con 160 MHz fijos.
* **PDA** (.afm, .i, .i16) y **Tektronix PARDO** (.tam, .t16): portados del
  MATLAB pero sin fichero de prueba.
* **Simulador inter/intrapulso (.sii)**: probado con los 43 ficheros de
  `ficheros sii` (2004–2014). El `.sii` es un `.mat` de MATLAB con:
  * los PDW (`toa`, `pa`, `pw`, `pf`, `aoa`);
  * el emisor de cada pulso (`ind_bd_ttc`, o `ttc` en los de 2004);
  * la tabla `BD_TTC` con la modulación de cada emisor.

  No guarda muestras: cada pulso se regenera con `genintra`, con 1 µs de borde, y
  el disparo cae en TOA − 1 µs. AM = |s|, FM = frecuencia instantánea, I/Q = s.
  * **Validación.** El preprocesado detecta todos los pulsos, con TOA a ≤ 20 ns,
    PW a ≤ 25 ns y PF a ≤ 0,3 MHz del fichero. El intrapulso reconoce la
    modulación de cada emisor: CW, chirp / \ /\, chirp a saltos, Barker 13.
  * **Corrección respecto al original.** Los `.sii` de 2004 se grabaron con un
    `genintra` sin Costas, así que sus tipos 4 y siguientes van un número por
    debajo. «emisor-6 … bak 13», por ejemplo, lleva Tipo 4 y es un Barker 13.
    SITRADISER 6.1 no los abría (`sii_check` exige `ind_bd_ttc`); aquí se abren
    y se renumeran.
  * **Mejora de PULPRO.** El ruido y los códigos aleatorios usan una semilla fija
    por fichero y pulso, así que el mismo pulso da siempre la misma señal. En el
    original cambiaba en cada lectura.

### Diferencias con el original

Correcciones de errores del código MATLAB:

* `dens_toa.m` asignaba a cada intervalo los pulsos del intervalo anterior.
* `hist2.m` etiquetaba los bins con medio bin de desfase.
* `scn_par.m` medía la anchura del haz desde el primer pulso del haz, aunque
  estuviera por debajo del umbral de −3 dB.
* `tipo_pri.m` tomaba por stagger un jitter ancho. Ahora exige que la
  secuencia se repita: DTOA[k] ≈ DTOA[k+N], mucho más parecida que entre
  pulsos consecutivos.
* Los haces cortados por el inicio o el final de la captura ya no se usan
  para el periodo de scan.
* `pll_fase.m` calculaba el desplazamiento de la fase dominante pero devolvía
  la fase sin corregir. Ahora se resta, para que los saltos 0/π queden lejos
  del umbral.
* `tsb_pulsos.m` daba como tiempo de bajada la pendiente (dividía también por
  la amplitud), y sus bucles por los flancos podían salirse del segmento.

* `pvpri.m` nunca detectaba el PVPRI: comparaba el máximo normalizado con
  lim/100 = 1.
* `scan_prep.m` desenrollaba mal el TOA y dejaba el primer pulso en dBm y el
  resto como 1 + dBm/100.
* `alde_prep.m` no desenrollaba el contador de TOA del Aldebarán y borraba los
  pulsos marcados (PF/AOA errónea, FMOP, CW). PULPRO los conserva marcados en
  `imod`/`mop`.

### Scan: técnicas añadidas y validación

El periodo de scan (ARP) se calcula con tres técnicas independientes y se da
un valor de consenso, teniendo en cuenta que los métodos espectrales devuelven
a veces T/k:

* **SITRADISER:** intervalos entre máximos de haz.
* **Autocorrelación normalizada** de la PA remuestreada (B. Barshan y B.
  Eravci, *Automatic radar antenna scan type recognition in electronic
  warfare*, IEEE Trans. AES 48(4), 2012).
* **Periodograma con suma de armónicos (HPS).**

El tipo se clasifica con los cuatro rasgos del artículo: kurtosis (≈1,5 en el
scan cónico), nº de lóbulos principales, variación de amplitud entre lóbulos y
relación de tiempos entre lóbulos. PULPRO añade estas mejoras:

* exigir −6 dB a los lóbulos principales;
* alinear cada vuelta antes de promediar;
* **perfil promediado con la resolución de los pulsos** (de 2000 a 20 000
  muestras). Con 2000 fijas, un haz estrecho ocupaba 2–3 muestras;
* **cónico por iluminación**: si el receptor ve el haz en ≥ 90 % del periodo y
  hay un solo lóbulo, es cónico aunque la kurtosis pase de 2. Cerca del eje del
  cono la modulación no es senoidal y la kurtosis queda entre 2,0 y 2,5;
* **helicoidal por lóbulos débiles**: 3 o más lóbulos de hasta −16 dB con forma
  parecida (correlación ≥ 0,85), amplitudes distintas y a intervalos iguales,
  con como mucho un hueco (la vuelta más baja, que no llega). Un raster
  bidireccional alterna intervalos y no entra en esta regla.

Estas mejoras se han ajustado con el simulador de scan. Con las 15 grabaciones
SCAN reales de `documentacion/nSCAN` dan exactamente el mismo tipo y periodo que
antes.

Validación con las grabaciones reales de `documentacion/nSCAN` y su ARP
conocido:

| Radar | ARP conocido | Autocorrelación | HPS | Consenso | SITRADISER |
|---|---|---|---|---|---|
| AN/TPS-70 | 9,36 s | 9,35 s | 9,36 s | **9,354 s** (6,41 rpm), circular, haz de 1,26° | 0,18 s |
| Lanza | 10 s | — | — | 9,54–9,57 s | — |
| Mercantes (X) | 2,52 s | — | — | 2,3–2,6 s | — |

Con capturas que mezclan emisores conviene separar antes el emisor en una
capa.

Mejoras opcionales, desactivables y señaladas en pantalla:

* **Clasificación robusta.** Una distribución «multivaluada» que pasa un test
  de uniformidad de Kolmogorov-Smirnov se clasifica como uniforme. Una PRI
  uniforme estrecha (menos de ±10 %) se llama JITTER, mientras que
  SITRADISER la llama RANDOM. Cuando cambia la clasificación, se muestra
  también la de SITRADISER.
* **Scan.** Se descartan los haces más de 6 dB por debajo de la mediana
  (flancos que cruzan la sensibilidad). Con 0 dB el comportamiento es el
  original.
* **Clustering.** Ventana ponderada de ±2σ de la región del máximo, frente a
  la ventana ancha original (RMS de la rejilla).

## Tipos de capa

| Tipo | Contenido | Se actualiza sola |
|---|---|---|
| RAW | toda la captura (bloqueada) | — |
| Residual | RAW − PDWs asignados a capas estáticas | sí |
| Estática | lista concreta de PDWs | no |
| Derivada | regla: filtro o ∪ ∩ − de otras capas | sí, cuando cambian sus orígenes |

Visible (bombilla) solo oculta. **Congelada** además excluye la capa de la
selección y del análisis. **Bloqueada** impide modificarla. No se puede congelar
la capa actual (como en AutoCAD).

## Métodos de PRI

Ver [docs/ALGORITMOS_PRI.md](docs/ALGORITMOS_PRI.md). El documento se genera
desde el código con `python tools/gen_doc_pri.py`.

| Método | Descubre el PRI |
|---|---|
| Clásico `pri_saca` (SITRADISER/MINISDEF) | no |
| SDIF SITRADISER (MCD) | sí |
| CDIF | sí |
| SDIF (Milojevic-Popovic) | sí |
| PRI Transform con jitter | sí |
| DFT-Welch de TOAs (SITRADISER) | sí |
| First-look streaming (FPGA) | sí |
| Híbrido SDIF → PRI Transform → pri_saca | sí |

Los histogramas CDIF/SDIF usan por defecto un **umbral estadístico** (fondo
de Erlang de pulsos no relacionados + z·σ), más robusto con entrelazado denso.
El umbral exponencial clásico de Milojevic-Popovic (x, k) sigue disponible
como opción.

## Estructura

```
pulpro/
  core/      pdw.py (captura inmutable), layers.py, explorer.py, filters.py, project.py
  io/        mcm.py (.mcm de SITRADISER), gpf.py (GPF 1.0/2.0), ngpdw.py (NG-PDW, con I/Q y AM),
             nscan.py (familia INDRA SCAN/SCATER/ALR-400), aldebaran.py (Aldebarán antiguo),
             formats.py (detección por contenido y despacho), signal.py (señal bruta),
             rohde.py (osciloscopios, iq-tar, iqw y wv de Rohde & Schwarz), continuous.py (grabación continua),
             ngcdw.py (descriptores NG-CDW de señales continuas y LPI),
             sii.py (simulador inter/intrapulso de SITRADISER),
             csvexport.py (CSV), iqexport.py (señal I/Q: WAV/RF64, SigMF, binario, R&S .wv)
  core/pri_patterns.py  PRI precalculado por pulso (NG-PDW)
  pri/       base.py (pri_star/pri_saca/pri_sup + utilidades), algorithms.py
  analysis/  dsp.py (margdat, hist_max, filtmax...), results.py, scan.py, scan_ae.py, groups.py, ecm.py, views.py,
             intra.py (intrapulso), slopes.py (forma de pulso), preproc.py (señal → PDW),
             cw.py (onda continua), cdw.py (extracción NG-CDW de una grabación continua)
  sim/       synthetic.py (escenarios sintéticos con giro de antena), engine.py (simulador por bloques),
             output.py (escritura en streaming y verdad), intra.py (modulaciones intrapulso y genintra),
             signal.py (señal I/Q segmentada y .ngiq), scan_sim.py (simulador de scan), cw.py (onda continua)
  gui/       main_window.py, plot_area.py, polar_view.py, layer_panel.py,
             explorer_panel.py, pri_dialog.py, tools_dialogs.py, widgets.py,
             analysis_base.py, result_dialogs.py, ecm_dialogs.py, view_dialogs.py, signal_dialogs.py,
             preproc_dialogs.py (menú Preprocesado), sim_dialogs.py (simulador de escenarios),
             simtools_dialogs.py (simuladores intrapulso y de scan), cw_dialogs.py (señales LPI),
             cdw_dialogs.py (extracción y visor NG-CDW), migration_dialogs.py
tests/       test_core.py, test_pri.py, test_analysis.py, test_signal.py, test_formats.py,
             test_pri_patterns.py, test_scan_ae.py, test_preproc.py, test_rohde.py, test_sim.py, test_simtools.py,
             test_sii.py, test_ng_rev3.py, test_ngcdw.py, test_demo.py, test_bigdata.py, gui_smoke_simtools.py,
             gui_smoke_sii.py, gui_smoke_cdw.py,
             gui_smoke.py, gui_smoke_fase2.py, gui_smoke_fase2b.py, gui_smoke_preproc.py, gui_smoke_sim.py
docs/        ALGORITMOS_PRI.md, FORMATO_GPF.md, FORMATO_NGPDW.md, FORMATO_INDRA.md, SIMULACION.md
```

## Pruebas

```powershell
python -m pytest tests
```

```powershell
python tests\gui_smoke.py capturas
```

```powershell
python tests\gui_smoke_fase2.py capturas
```

```powershell
python tests\gui_smoke_fase2b.py capturas
```

```powershell
python tests\gui_smoke_preproc.py capturas
```

```powershell
python tests\gui_smoke_sim.py capturas
```

```powershell
python tests\gui_smoke_cursor.py capturas
```

```powershell
python tests\gui_smoke_interpulso.py capturas
```

La segunda prueba ejecuta la interfaz sin pantalla y guarda capturas de las ventanas.
Comprueba que se abren la grabación de demostración y el escenario sintético, y después
trabaja con el escenario de 0,4 s de las pruebas del PRI.

## Pendiente

Subfunciones de Análisis Radar de SITRADISER que aún no están portadas. En el
menú Análisis aparecen desactivadas.

* Comprobación de los lectores PDA y Tektronix PARDO con ficheros reales.
* Clasificador de scan: las reglas de helicoidal y cónico se han ajustado con
  datos simulados. Falta validarlas con grabaciones reales de esos tipos (las
  grabaciones SCAN disponibles son circulares y raster).
* Probar los formatos INDRA .pscan, Aldebarán moderno y ALR-400 con ficheros
  reales (se han probado SCAN `elint-XX` y Aldebarán antiguo).
* NG-CDW:
  * probar la extracción con grabaciones LPI reales;
  * extraer después de filtrar una subbanda, cuando la grabación tiene varias señales;
  * clasificar Costas, polifásico de Frank y P1–P4, chirp híbrido y las submodulaciones
    (por ahora: CW, rampa, triángulo, senoide, stepped-FM, NLFM, BPSK y polifásico genérico).
* Procesado multifichero en diferido (hasta 10 capturas), como el entorno
  MULTI-FICHEROS del original.

Otras ideas recogidas en la documentación:

* Desentrelazado THALES (agrupación por compatibilidad + distancia).
* Red CRLN.
* Capas por clustering multiparámetro.
* Versionado explícito de capas.
