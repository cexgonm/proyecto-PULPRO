# Formatos GPF 1.0 y 2.0 (ingeniería inversa)

Obtenidos comparando cada `.gpf` con su `.mcm` convertido (carpeta
`formato ficheros/` del repositorio). En el repositorio no hay especificación
binaria. `documentacion/TABLAS para el gpf.docx` define los campos lógicos
(PDW core, BW_inst, ChannelID, ValidFlag, cabecera de sesión), pero no la
disposición de los bytes. Los campos marcados con «?» son deducciones.

| | GPF 1.0 | GPF 2.0 |
|---|---|---|
| Ejemplos | `gpf antiguo 1_0/9-dic … Falah2 SH1_ANTPS78.gpf` (89 812 pulsos), `… Tlemcen … 120s ….gpf` (9 214 pulsos) | `grabacion_radar.gpf` (326 pulsos) |
| `info.Tipo` del `.mcm` | `'DAS'` | `'TECNOBIT'` |
| Grabación | 28/10/2021 y 09/12/2021 | 14/11/2024 |
| Orden de bytes | **little-endian** | **big-endian** |
| Marca (bytes 0–7) | `FPG.UAEJ` (la misma marca con las palabras de 32 bits invertidas) | `.GPFJEAU` |
| Cabecera | **456** bytes | **444** bytes |
| Registro por pulso | **80** bytes | **56** bytes |
| Nº de pulsos | u32 en 0x28 | u32 en 0x20 |
| Inicio de grabación | u32, segundos desde 1970 en 0x80 | u64, milisegundos desde 1970 en 0x30 |
| Texto en la cabecera | nº de serie `SN…` (0x40), `GPF` (0xB4), `ReceiverFreq{100000,40000000}` en kHz, es decir 0,1–40 GHz (0xC4) | — |
| PF | **u64 en Hz** (hasta 40 GHz) | u32 en Hz (máximo 4,29 GHz) |
| PW | u32 en ns | u32 en ns |
| TOA | u64 en ns, en +16 | u64 en ns, en +12 |
| AOA | coma fija 16.16 en grados (u32 en +22) | u16 binario, 65536 = 360° (+20) |
| PA | i16 en centésimas de dBm (+44) | i16 en centésimas de dBm (+22) |
| BW intrapulso? | u16 en MHz (+68), con indicador +48 = 33 | u16 en MHz (+48) |
| Tipo de modulación? | u16 0/1/2 (+70) | u16 1/2 (+50) |

Verificación con el par 9-dic (89 812 pulsos): TOA, PF, PW y AOA coinciden
**exactamente** con el `.mcm`. En el 2.0 coinciden además PA (5·10⁻¹⁷) y AOA
crudo.

## GPF 1.0 — cabecera (456 bytes, little-endian)

| Offset | Tipo | Ejemplo (9-dic) | Significado |
|---|---|---|---|
| 0x00 | 8 bytes | `FPG.UAEJ` | Marca |
| 0x08 | u16, u16 | 2, 0x23F2 | ? |
| 0x0C | u32 | 320 | ? (también aparece en el 2.0) |
| 0x18 | u16, u16 | 1, 0x23F2 | ? |
| 0x1C | u32 | 0x23F2BD58 | ? referencia de tiempo (del mismo orden que el campo +12 de los registros) |
| 0x20 | u32 | 0x02008006 | ? |
| 0x24 | u32 | 8 | ? |
| 0x28 | u32 | 89 812 | **Número de pulsos** |
| 0x2C, 0x30 | u32 | 1, 1 | ? |
| 0x40 | texto | `SNXXXX…` | Número de serie, anonimizado |
| 0x80 | u32 | 1639026100 | **Inicio de la grabación**: 09/12/2021 05:01:40 UTC |
| 0xB4 | texto | `GPF` | Descripción |
| 0xC4 | texto | `ReceiverFreq{100000.000000,40000000.000000}` | Banda del receptor en kHz |
| 0x1C4 | u32 | 0x23F2BD58 | Igual que 0x1C |

## GPF 1.0 — registro de pulso (80 bytes)

| Offset | Tipo | Campo | Conversión |
|---|---|---|---|
| +0 | u64 | **PF** en Hz | `pf [MHz] = x / 1e6` |
| +8 | u32 | **PW** en ns | `pw [µs] = x / 1e3` |
| +12 | u32 | ? marca de tiempo de bloque (pocos valores, en pasos de 1032) | — |
| +16 | u64 | **TOA** en ns | `toa [µs] = x / 1e3`; el primer pulso vale 0 |
| +20 | u16 | ? contador 0–27 | — |
| +22 | u32 | **AOA** en coma fija 16.16 | `aoa [°] = x / 65536` |
| +34 | i16 | ? casi siempre 99 | — |
| +44 | i16 | **PA** en centésimas de dBm | `pa [dBm] = x / 100` (de −57 a −36 dBm en 9-dic) |
| +46 | u16 | ? 0–233, mediana 99 (calidad o SNR?) | — |
| +48 | u16 | ? 2 normal / **33 = pulso con modulación medida** | — |
| +52 | u16 | ? 0 / 16384 (indicadores) | — |
| +64 | u16 | ? 1254 / 40148 (de 1228 a 76 en el otro fichero) | — |
| +68 | u16 | ? **BW intrapulso en MHz**: solo con +48 = 33; valores 12/25/37/50 en 9-dic; en Tlemcen crece con la PW (chirp de pendiente constante) | — |
| +70 | u16 | ? **tipo de modulación**: 0 sin modular, 1 y 2 (¿FM / PM?) | — |
| +76 | u32 | 0x68B73B36 o 0 | ? palabra de sincronismo |
| resto | — | ceros | — |

## GPF 2.0 — cabecera (444 bytes, big-endian)

| Offset | Tipo | Ejemplo | Significado |
|---|---|---|---|
| 0x00 | 8 bytes | `.GPFJEAU` | Marca |
| 0x08 | u16, u16 | 2, 0 | ¿versión 2.0? |
| 0x0C | u16 | 320 | ? (igual que en el 1.0) |
| 0x18 | u32 | 0x23002E8D | ? identificador del equipo o sesión |
| 0x20 | u32 | 326 | **Número de pulsos** |
| 0x30 | u64 | 1731599229988 | **Inicio de la grabación** en ms: 14/11/2024 15:47:09.988 UTC |

## GPF 2.0 — registro de pulso (56 bytes)

| Offset | Tipo | Campo | Conversión |
|---|---|---|---|
| +0 | u32 | ? (0) | — |
| +4 | u32 | **PF** en Hz | `/1e6` → MHz |
| +8 | u32 | **PW** en ns | `/1e3` → µs |
| +12 | u64 | **TOA** en ns | `/1e3` → µs |
| +20 | u16 | **AOA** binario | `x · 360 / 65536` → ° |
| +22 | i16 | **PA** en centésimas de dBm | `/100` → dBm |
| +40, +46 | u16 | 1 | ? ValidFlag |
| +42 | u32 | 1 228 000 | ? (en el 1.0, +64 vale 1228 en Tlemcen) |
| +48 | u16 | 0 / 12 / 24 / 36 | ? **BW intrapulso en MHz**, equivalente a +68 del 1.0 |
| +50 | u16 | 1 / 2 | ? **tipo de modulación** o ChannelID, equivalente a +70 del 1.0 |

## Qué pierden los `.mcm` convertidos

* **PA:** el conversor de julio de 2022 (par 9-dic) deja `pa` vacío. El de
  octubre de 2022 y el de 2024 la escriben en voltios sobre 50 Ω:
  `√(50 · 10^((dBm − 30)/10))`.
* **AOA del 2.0:** se copia sin convertir (54613 en lugar de 300°). El 1.0 sí
  queda en grados.
* **Se pierden** el TOA absoluto, la fecha de grabación (se escribe la de
  conversión), el BW intrapulso, el tipo de modulación y los indicadores.
  `ttc` queda en −1 y `pbw` en 0, aunque el GPF trae el BW.

## El par Tlemcen

El `.mcm` de 20 s (2117 pulsos, convertido en octubre de 2022) **no es un
tramo** del `.gpf` de 120 s (9214 pulsos, grabado el 28/10/2021): solo 15
pulsos coinciden en orden, por casualidad. Parece otra grabación de 20 s de la
misma escena. Su PA en voltios corresponde a unos −58 dBm, coherente con la PA
del GPF.

## Propuesta para PULPRO

Un lector `pulpro/io/gpf.py` que detecte la versión por la marca y lleve todo
a las unidades de SITRADISER:

* toa en µs, pf en MHz, pw en µs, aoa en grados;
* pa en voltios (para comparar con los `.mcm`), conservando los dBm en `info`;
* **pbw** = BW intrapulso (MHz) y **mop** a partir del tipo de modulación;
* en `info`: fecha de grabación real, TOA absoluto del primer pulso, nº de
  serie y banda del receptor.

Para confirmar las deducciones (?) haría falta la documentación del
fabricante o más grabaciones, en especial con modulaciones conocidas.
