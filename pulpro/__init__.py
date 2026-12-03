"""PULPRO - Pulse Processor.

Entorno de análisis y desentrelazado de descriptores de pulsos radar (PDW),
heredero del módulo "Análisis Radar" de SITRADISER v6.1.
"""

# Versión: se sube 1.1, 1.2… con cada revisión. RELEASE = "beta" hasta que se declare la versión
# final; entonces se deja vacío y la etiqueta pasa a ser solo «Versión X.Y».
__version__ = "1.0"
RELEASE = "beta"
VERSION_TEXT = f"Versión {RELEASE} {__version__}" if RELEASE else f"Versión {__version__}"
APP_NAME = "PULPRO"
APP_TITLE = "PULPRO - Pulse Processor"
