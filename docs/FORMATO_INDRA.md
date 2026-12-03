# Ficheros INDRA en PULPRO

Ficheros de pulsos de los sistemas de INDRA: SCAN/SCATER, Aldebarán y los
alertadores ALR-400. En SITRADISER se leían desde la parte de preprocesados
(*Prepscan*, *PrepAldeba*, *PrepScater*). El código está en `pulpro/io/nscan.py`
y `pulpro/io/aldebaran.py`.

**PULPRO reconoce el formato por el contenido, no por la extensión.** Antes
había que renombrar los ficheros a una extensión conocida, como `.pscan`; ya no
hace falta. Se abren desde **Archivo → Abrir fichero de pulsos** o desde
**Preprocesado → Ficheros de pulsos INDRA**.

## Familia «SCAN CABECERA»

| Sistema | Extensiones habituales |
|---|---|
| SCAN / SCATER | `.nscan`, `.pscan`, `elint-XX-hhmmss`, `.scater`, `.inter_scater` |
| Aldebarán moderno | `.ald` |
| Alertadores ALR-400 | sin extensión |
| GESTA | `.inter_gesta`, `.intra_gesta` |
| Intrapulso SCATER | `.intra_scater`, `.ip2` |

Todos comparten una cabecera big-endian de 4096 bytes que empieza por
`SCAN CABECERA FICHERO DE PULSOS`:

| Offset | Campo |
|---|---|
| 32 | nº de pulsos (o de muestras) |
| 44–64 | resoluciones de TOA (ns), PA, PF, PW, AOA y sensibilidad |
| 68 | frecuencia de muestreo (float32, solo intrapulso) |
| 84 | sensor de origen (exploración, análisis, NCP, RDA, RDE…) |
| 88 / 112 | inicio y fin de la grabación (año, mes, día, hora, min, s) |
| 148 | tipo: 1 captura, 2 resultado de análisis |
| **152** | **clase: 1 pulsos, 2 muestras intrapulso** |
| 164 / 168 | nombre del fichero |
| 200 / 204 | nombre del fichero padre |
| 236–256 | rangos de frecuencia, AOA y PW |
| 1024 | resultados de análisis (NyP, frecuencia, PRI, PW, ARP…) |

**Clase 1, pulsos.** Registros de 36 bytes desde el byte 4096: TOA float64 (µs),
PA float32 (dBm), reservado, PF, PW y AOA (float32), banderas (uint32) y
reservado. Banderas: bit 1 CW, bit 2 FMOP, bit 3 AOA errónea, bit 4 PF errónea,
bit 5 PA errónea.

**Clase 2, muestras intrapulso.** Un pulso por fichero: muestras `uint8` de FI
real a Fm/4 desde el byte 4096. Se pasa a señal analítica en 0 Hz y se diezma
×2, como `scater_intra_prep.m`. Se ven en **Preprocesado → Muestras intrapulso
INDRA**.

### Correcciones respecto al original

* El TOA es un contador de 32 bits × resolución que da la vuelta cada
  2³² · res_toa ns (215 s con 50 ns). `scan_prep.m` lo desenrollaba sumando el
  TOA anterior, una aproximación que acumula error. PULPRO suma el periodo real del contador.
* `scan_prep.m` dejaba la PA del primer pulso en dBm y la del resto como
  1 + dBm/100. PULPRO convierte todos los pulsos igual: dBm a voltios sobre 50 Ω,
  como en los demás formatos.

## Aldebarán antiguo («PROGRAMA ALDEBARAN»)

Es el formato del fichero de ejemplo `senales_test/pulsos_aldebaran.ald` (UP1,
2001). Lleva 1024 bytes de cabecera de texto y registros big-endian de 6
palabras `uint16`:

| Palabra | Contenido |
|---|---|
| 1 | PW (12 bits, pasos de 50 ns) · bit 16 PF errónea · bit 15 AOA errónea · bit 14 FMOP · bit 13 CW |
| 2 | PF × 5/8 MHz |
| 3 | PA × 1/2 dB; se recorta a 46 y se normaliza a 0…1, como PrepAldeba |
| 4 | AOA × 360·2⁶/65535 grados |
| 5–6 | TOA = (w5·2¹⁶ + w6)/4 µs |

Mejoras de PULPRO:

* Se desenrolla el contador de TOA de 32 bits.
* Los pulsos marcados no se borran: van en `imod` y `mop` para filtrarlos con capas.
* La fecha de inicio se toma de la cabecera.

## Exportación a CSV

**Archivo / Preprocesado → Exportar pulsos a CSV** exporta la selección, la capa
actual o toda la captura. Las columnas son las de la tabla de descriptores de
SITRADISER (Nº pulso, PA, PW, PF, TOA, DTOA, AOA, TTC) más los descriptores
adicionales que haya. Hay dos variantes:

* Excel en español: `;` como separador y coma decimal.
* Estándar: `,` como separador y punto decimal.

Opcionalmente se escribe un `_cabecera.txt` con la cabecera del fichero original.
