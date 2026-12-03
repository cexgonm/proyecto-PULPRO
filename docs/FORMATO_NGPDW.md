# NG-PDW en PULPRO

Implementación del fichero de almacenamiento definido en
*«13 Guía para el Programador formato ficheros NG_PDW y NG_CDW»* (apartados 1
y 3). La referencia de bytes, códigos y unidades es la **«Especificación
unificada NG-PDW / NG-CDW — Revisión 3»** (2-dic-2026), que corrige y sustituye
lo que definían diez documentos de `documentacion/`. Sus copias con control de
cambios están en `documentacion/revision3_control_cambios/`.

* La revisión 2 (1-dic-2026) trajo la cabecera de mensaje de 32 B, el CRC,
  `center_freq_hz` u64, el TLV 0x0F01 IQ_SEGMENT, el convenio I + jQ, la AM
  opcional, la FI genérica y el fichero de señal aparte `.ngiq`.
* La revisión 3 añade:
  * `ipm_type` con el **código TMT NyP de 1 byte** (`pulpro/core/tmt.py`) y
    `file_version` = 3;
  * el TLV **0x0106 PDW_PRI_FIRSTLOOK**;
  * la definición de los bloques que la guía dejaba sin estructura.

Los ficheros de las revisiones 1 y 2 (`file_version` = 1) se siguen leyendo. El código está en `pulpro/io/ngpdw.py`. Se lee y se graba desde
**Archivo → Abrir fichero de pulsos** y **Grabar selección**, y desde el menú
contextual de una capa.

## Estructura

```
NG_File_Header (182 bytes, 'NGFL', versión 1, CRC32 en los 4 últimos bytes)
[bloque I/Q] [bloque AM]                 ← segmentos de señal, si se graba con señal (ver abajo)
Bloque de mensajes:
  mensaje CONTROL (msg_type 0x04) · TLV 0x0401 CONTROL_PROFILE = perfil
  mensaje PDW_FRAME (msg_type 0x01) con hasta 256 pulsos:
     TLV 0x0101 PDW_CORE (36 B)  [+ TLV 0x0102 PDW_EXTENDED (16 B) en perfiles B y C]
     [+ TLV 0x0103 PDW_PRI_PATTERN] [+ TLV 0x0301 IQ_BURST_INFO + TLV 0x0F01 IQ_SEGMENT]
  …
```

Cabecera de mensaje (little-endian): `magic 0x4E47 · version 1 · msg_type ·
profile_id · reserved · sensor_id · seq_no · t0_utc_ns · frame_len · crc32 · 2
bytes de relleno` = 32 bytes.

## Correspondencia con los descriptores de PULPRO / SITRADISER

| NG-PDW | PULPRO | Conversión |
|---|---|---|
| `toa_ns` (u64, UTC) | `toa` (µs) | `toa = (toa_ns − session_start_ns) / 1000`; `t0_utc_ns` en `info` |
| `pw_ns` (u32) | `pw` (µs) | ÷ 1000 |
| `freq_mhz` (float32) | `pf` (MHz) | — (float32: resolución de ~2 kHz a 27 GHz) |
| `bw_mhz` | `pbw` (MHz) | — |
| `pa_dbm` | `pa` (V) | V = √(50 · 10^((dBm − 30)/10)), como los `.mcm`; 0 V se graba como NaN |
| `snr_db` | `snr` (dB) | — (nuevo descriptor) |
| `aoa_deg` | `aoa` (°) | — |
| `channel_id` | `chan` | — (nuevo descriptor) |
| `valid_flag` | — | se escribe 1; al leer se cuentan los inválidos en `info` |
| `PDW_EXTENDED.ipm_type` | `ttc`, `mop` | TMT intrapulso NyP (rev. 3): se escribe desde el TTC medido si concuerda con el MOP (MOP = ⌊TTC/10⌋); si no, desde el MOP (CW → 0x00, FASE → 0x17, FREC → 0x1D, ESP → 0xFE); sin dato → 0xFF. Al leer se recuperan MOP y TTC. En ficheros `file_version` 1 era el MOP |
| `PDW_EXTENDED.slope_mhz_per_us` | — | se escribe `pbw / pw` en los pulsos FMOP |
| `PDW_PRI_FIRSTLOOK` (0x0106) | `pri_fl`, `pri_fl_conf`, `pri_fl_flags` | PRI rápido de la FPGA (µs), confianza (0–1 en PULPRO, 0–100 % en el fichero) y bits de estado (1 LOCKED, 2 jitter, 4 entrelazado, 8 DTOA múltiplo) |

Perfiles al grabar:

* **A**: solo PDW_CORE.
* **B**, el predeterminado: PDW_CORE + PDW_EXTENDED.
* **C**: igual que B. Los eventos NG-CDW no van en el NG-PDW: van en su propio
  fichero `.ngcdw` (ver «NG-CDW» más abajo).

La señal I/Q y AM se puede grabar en los perfiles B y C.

## Señal I/Q y AM: el NG-PDW como índice de una grabación segmentada

En los sistemas antiguos el preprocesado generaba un `.mcm` que servía de índice
de la captura segmentada (`.lam`/`.lfm`/`.li`/`.l16` de LeCroy, `.ama`/`.fma`/`.i`/`.q`
de Tektronix…). En NG-PDW cada pulso apunta a su segmento con `IQ_BURST_INFO`, y
la señal puede ir en dos sitios:

| Modalidad | Dónde va la señal | Para qué |
|---|---|---|
| **Dentro del NG-PDW** | bloques I/Q y AM del propio fichero (apartado 3.3 de la guía) | extractos que se comparten o se archivan: un solo fichero autocontenido |
| **Fichero aparte `.ngiq`** | `<raíz>.ngiq` junto al NG-PDW | grabaciones completas: el ESM y el digitalizador escriben cada uno su fichero, y los pulsos se pueden copiar o enviar sin los gigas de señal |

En las dos modalidades:

* Se guardan solo los **segmentos que contienen los pulsos grabados**: si se graba
  una capa, el fichero lleva únicamente sus segmentos.
* Muestras `int16` little-endian (formato 0x03, sin compresión). En el bloque I/Q,
  I y Q van entrelazadas cuando hay las dos (Tektronix); con LeCroy/PDA va la I
  (`iq_flag` = 1) o, si no hay I, la FI real de 160 MHz.
* La muestra compleja es **I + jQ**: la frecuencia positiva queda por encima de la RF
  de sintonía. Tektronix y SITRADISER usan I − jQ, así que al grabar desde Tektronix
  PULPRO guarda −Q.
* La AM es la envolvente normalizada como la usa el preprocesado. Es opcional: si hay
  I y Q pero no AM, PULPRO calcula la envolvente como |I + jQ| (y al regrabar no la
  guarda).
* FI real (tipo 4): PULPRO la baja a 0 Hz con `if_mhz`. Con 160 MHz sigue el
  procedimiento de SITRADISER (diezmado ×2).
* `fs_hz` de la cabecera = frecuencia de muestreo.

| Campo de IQ_BURST_INFO (`<IQBBQI`, 26 B) | Valor |
|---|---|
| `sample_rate_hz` (u32) | muestreo de la captura |
| `center_freq_hz` (**u64**) | RF de sintonía en Hz |
| `format` (u8) | 0x03 (16 bits) |
| `compression` (u8) | 0x00 |
| `offset_bytes` (u64), `length_bytes` (u32) | posición del segmento |

**Cambio respecto a la guía:** en la guía `center_freq_hz` es `u32`, que no pasa de
4,29 GHz y no sirve por encima de la banda S. PULPRO lo graba como `u64`, así que el
bloque ocupa 26 bytes en vez de 22. El lector distingue las dos versiones por la
longitud del TLV y sigue leyendo la de 22 bytes.

La guía no prevé dónde guardar el instante de disparo de cada segmento ni la escala
de las muestras, así que PULPRO añade un bloque propio justo después del
`IQ_BURST_INFO`. Según la guía, un lector que no lo conozca lo salta.

| TLV 0x0F01 IQ_SEGMENT (PULPRO, `<QffffQIIB`, 41 B) | |
|---|---|
| `t_start_ns` (u64) | disparo del segmento, en la misma base de tiempos que `toa_ns` |
| `iq_scale`, `am_scale` (float32) | valor = int16 × escala |
| `if_mhz` (float32) | FI de las muestras: 0 en banda base, 160 en la FI de LeCroy/PDA |
| `rf_mhz` (float32) | RF de sintonía real |
| `am_offset` (u64), `am_length` (u32) | segmento AM dentro del bloque AM |
| `segmento` (u32) | nº de segmento en la captura original |
| `tipo` (u8) | 1 I · 2 Q · 3 I+Q · 4 FI real |

### Fichero aparte `.ngiq`

La guía no define un fichero de señal independiente; este es de PULPRO. En la
cabecera del NG-PDW, `iq_flag` y `am_env_flag` quedan a 0, porque no hay señal
local, y así un lector que solo siga la guía no busca bloques que no existen.
`reserved` empieza por `PULPRO-IQ-EXT\0`, seguido de iq_flag, am_flag y el
nombre del `.ngiq` (48 bytes). Los offsets de `IQ_BURST_INFO` e `IQ_SEGMENT`
apuntan dentro del `.ngiq`.

```
.ngiq (little-endian)
  cabecera 144 B: 'NGIQ' · versión 1 · nº de segmentos · fs_hz · tipo (1 I, 3 I+Q, 4 FI real)
                  · hay AM · RF (MHz) · FI (MHz) · inicio de sesión (ns) · offset de la tabla
                  · offset de los datos · nombre del NG-PDW (64 B) · reservado (24 B) · CRC32
  tabla, 44 B por segmento: disparo (ns) · offset y bytes I/Q · offset y bytes AM
                            · escala I/Q · escala AM · nº de segmento original
  datos: bloque I/Q y bloque AM en int16
```

El `.ngiq` lleva su propia tabla de segmentos, así que **se puede abrir solo**,
como un `.lam`: por ejemplo, para volver a preprocesarlo. Si junto a él está el
NG-PDW cuyo nombre indica la cabecera, usa su misma base de tiempos.

Si se mueve el NG-PDW sin su `.ngiq`, los pulsos se abren igual. La información
del fichero indica entonces «NO ENCONTRADO», y el análisis intrapulso avisa de
que falta la señal.

### Uso

Al abrir un NG-PDW con señal, dentro o aparte, el análisis intrapulso, el de
forma de pulso y el preprocesado usan esos segmentos directamente. Se
comprobó con las capturas LeCroy de Almería 2017: las mismas muestras I (error de
cuantificación de 1e-5), los mismos instantes de disparo, el mismo resultado
intrapulso y los mismos pulsos al volver a preprocesar desde el NG-PDW.

Se graba con señal:

* **Preprocesado → Señal digitalizada → Guardar NG-PDW con la señal**: pregunta
  dentro o aparte;
* **Grabar selección** en NG-PDW, cuando la captura tiene señal asociada: pregunta
  dentro, aparte o sin señal;
* **Convertir ficheros a NG-PDW**, con la opción «Señal I/Q y AM». Por defecto
  usa el fichero aparte, porque se trata de grabaciones completas.

## PRI precalculado (PDW_PRI_PATTERN, TLV 0x0103)

Los pulsos que tienen patrón PRI llevan, después de su PDW_CORE (y
PDW_EXTENDED), un bloque `PDW_PRI_PATTERN` de 10 bytes con PRI mínima y máxima
(µs, float32), código de tipo y nº de niveles. Se escribe en los tres
perfiles; en A y B la guía lo considera obligatorio.

| Código | Tipo | Cómo lo clasifica PULPRO |
|---|---|---|
| 0 | FIJA | Interpulso SITRADISER: CONSTANTE |
| 1 | JITTER | JITTER, o niveles separados < 3 % (jitter partido en picos) |
| 2 | STAGGER | STAGGER, o varios trenes con la misma PRI de trama y PF/AOA compatibles (los niveles son sus desfases) |
| 3 | DWELL-SWITCH | SWITCH (niveles en bloques) |
| 4 | ALEATORIA | RANDOM (uniforme ancha) |
| 15 | DESCONOCIDA | Sin niveles claros |

Antes de clasificar se quitan:

* los niveles que son armónicos de pulsos perdidos (k·PRI, o la suma de dos
  niveles en un stagger) y mucho menos frecuentes que sus «padres»;
* los silencios de más de 20 × la DTOA mediana (scan, dwell).

Origen de los patrones (Análisis → PRI precalculado):

* **Ventana de PRI → «Asignar PRI precalculado»:** los trenes de cualquier método.
* **Por capas:** cada capa visible se trata como un emisor ya desentrelazado.
  Es lo más fiable.
* **Automático:** un método de PRI sobre toda la captura. Prueba con y sin
  pre-separación por PF y se queda con la que más pulsos cubre. En capturas
  densas cubre poco (menos del 10 % en las grabaciones reales Tlemcen y
  9-dic); ahí conviene desentrelazar en capas.
* **Del fichero:** un NG-PDW que ya lo trae; queda con origen «fichero».

Al grabar en NG-PDW (o en `.mcm`) PULPRO pregunta qué PRI incluir: los
asignados, calcular por capas los que faltan, calcular automático los que
faltan, o sin PRI. Los patrones se guardan también en el proyecto `.pulpro`.

## Coexistencia y migración

* Se leen `.mcm`, GPF 1.0/2.0 y NG-PDW; se graba en `.mcm` y en NG-PDW.
  Ninguno sustituye al otro.
* En `.mcm` los datos nuevos (snr, chan, imod, pri_min, pri_max, pri_tipo,
  pri_n) van como variables extra **solo si existen**. SITRADISER las ignora y
  los ficheros siguen siendo compatibles.
* **Archivo → Convertir ficheros a NG-PDW:** convierte por lotes `.mcm` y
  `.gpf` (ficheros sueltos o carpetas enteras) al perfil elegido, con PRI
  precalculado automático opcional. Los originales no se tocan. Se conservan:
  - el nº de serie (en `esm_id`);
  - el inicio de grabación (GPF);
  - la PA en dBm;
  - el BW intrapulso.
* Inicio de sesión al grabar: el t0 del propio fichero (GPF, NG-PDW); si no,
  la Fecha/Hora del `.mcm`; si no, 0 (desconocido). En los `.mcm` convertidos
  desde GPF esa fecha es la de conversión, no la de grabación.

## Incoherencias de la guía y cómo se resuelven

| Problema en la guía | Solución en PULPRO |
|---|---|
| La cabecera de mensaje «mide 32 bytes», pero sus campos suman 30, y el ejemplo en Python empaqueta 30 y desempaqueta 32 | Se escriben 32 bytes (2 de relleno). Al leer se acepta 32 o 30 mirando dónde empieza un TLV válido. |
| «CRC32 de todo el mensaje (después de este campo)» frente al ejemplo, que lo calcula sobre todo el mensaje | Se escribe el CRC32 (zlib) de todo el mensaje con el campo a cero, como el ejemplo. Al leer se aceptan las 3 interpretaciones y se informa de los mensajes con CRC erróneo. |
| PDW_CORE: la struct de C (`toa, pw_ns u32, freq, bw, pa, snr, aoa`) no coincide con el ejemplo en Python (`'<QfffIffHBB'`, con pw y pa cambiados de sitio y de tipo) | Se sigue la struct de C: `<QIfffffHBB`. |
| No se dice si `toa_ns` es absoluto o relativo a `t0_utc_ns` | Se graba absoluto. Al leer, un valor menor que t0/2 se toma como relativo y se le suma t0. |
| No hay tabla de `ipm_type` | Revisión 3: código TMT NyP de 1 byte (antes, el MOP de SITRADISER). |
| El índice opcional no tiene formato definido | No se escribe. Al leer se buscan los mensajes por su marca `GN` (0x4E47) y se descartan los bytes intermedios; su número queda en `info.bytes_descartados`. |
| No hay extensión de fichero | Se usa `.ngpdw`; también se aceptan `.ngf` y `.ng`. |

## Revisión 3: bloques especificados que PULPRO todavía no produce

PDW_DWELL (0x0104), PDW_ANTENNA (0x0105), PDW_PHASE_CODE (0x0107), PDW_TMT_NYP
(0x0108), PDW_TRACK_SUMMARY (0x0109), IQ_BURST_PAYLOAD (0x0302) y
CONTROL_PROFILE_ACK (0x0403) están definidos en la especificación de la
revisión 3. El lector de PULPRO los salta sin error, como manda la guía.

## NG-CDW (`pulpro/io/ngcdw.py`)

Implementado el 2-dic-2026, con todos los bloques 0x0201–0x0208 de la
especificación y SESSION_METADATA (0x0404).

* **Contenedor:** el mismo que NG-PDW: cabecera NGFL de 182 B y mensajes de 32 B
  con bloques TLV. Los eventos van en mensajes `msg_type` = 0x02 CDW_FRAME, hasta
  256 por mensaje.
* **Mensaje de control:** el primero lleva CONTROL_PROFILE y SESSION_METADATA.
* **Extensión `.ngcdw`** (mejora de PULPRO: la especificación no la define). Un
  `.ngpdw` con mensajes CDW_FRAME también se lee en el visor. El lector NG-PDW
  cuenta esos mensajes (`info.mensajes_ng_cdw`) y, si no hay pulsos, remite al
  visor.
* **Perfil B:** CDW_TEMP + CDW_FREQ_MOD.
* **Perfil C:** además CDW_PHASE y, cuando existen, CDW_FINGERPRINT, CDW_DRFM,
  CDW_STEP_LIST, CDW_IF_LAW y CDW_PHASE_JUMPS. El perfil A no tiene NG-CDW y se
  rechaza.
* **SESSION_METADATA:** objeto JSON. PULPRO añade estas claves para enlazar los
  eventos con la grabación de origen:
  * `signal_file`: nombre de la grabación, que se busca junto al `.ngcdw`;
  * `signal_fs_hz`, `signal_rf_hz` y `signal_if_hz`;
  * `signal_t0_ns`: instante UTC de la muestra 0, tomado de `core:datetime` en SigMF;
    0 si no se conoce.

  La especificación manda ignorar las claves desconocidas.

Convenios de la extracción (`pulpro/analysis/cdw.py`):

* Las frecuencias se dan en RF.
* `toa_ns` cuenta desde `signal_t0_ns`.
* `slope_deviation_pct` es el residuo rms del ajuste lineal de la ley de
  frecuencia respecto al ancho, en %.
* En la senoide y en el NLFM, `slope` es la pendiente media de un extremo al otro.
* `bri_ns` va de un inicio de burst al siguiente. Solo cuentan los burst cuyo
  inicio se ve; en una señal continua sin huecos es 0.
* `pa_dbm` es relativo (sobre 50 Ω, sin calibrar).
* `snr_db` sale del estimador M2M4, que solo es fiable con envolvente constante.
* **CDW_FINGERPRINT:** SHA-256 de la forma de onda y de la pendiente, el ancho y la
  duración medianos del burst, redondeados a 3 cifras.
  * `pattern_similarity` = 1 − la desviación relativa del chirp respecto a esas medianas.
  * `emitter_class` = 0, desconocido.
  * `anomaly_flag` = 1 si la desviación pasa del 10 %.

## La variante del documento 7

*«7 SISTEMA DE PROCESAMIENTO Y FORMATOS NG y NyP»* propone otro formato para
NG-PDW, **incompatible** con el anterior:

* big-endian;
* versión de 2 bytes y perfil como carácter ASCII;
* eventos de disposición fija sin TLV (TOA delta de 3 bytes, frecuencia de 3–4
  bytes, códigos TMT NyP, huella MD5);
* CRC al final del mensaje.

No está implementada, porque la guía del programador es la especificación
detallada. Si algún equipo la usa, se puede añadir como variante
(`profile_id` en ASCII = 'A'/'B'/'C').
