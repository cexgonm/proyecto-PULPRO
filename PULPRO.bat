@echo off
rem ===========================================================================
rem  PULPRO - arranque
rem
rem  Se puede arrastrar un .mcm, .gpf, .ngpdw o .pulpro sobre este fichero.
rem
rem  Funciona desde cualquier carpeta y con cualquier usuario: no tiene rutas
rem  fijas. La primera vez crea un entorno de Python propio en la carpeta .venv,
rem  junto a este fichero, e instala requirements.txt. Las siguientes veces
rem  arranca directamente. Rehace el entorno si requirements.txt ha cambiado o si
rem  el entorno no sirve en este ordenador (por ejemplo, porque se copió de otro
rem  equipo o se creó con Anaconda).
rem
rem  Python: se usa el del sistema, nunca el de Anaconda o Miniconda. Se prefiere
rem  la versión de referencia (REF_VER, más abajo). Si no hay ningún Python 3.10 o
rem  superior, ofrece descargar e instalar la versión de referencia solo para el
rem  usuario actual, sin permisos de administrador. Con otra versión se intenta
rem  instalar las bibliotecas; si no se puede, avisa y ofrece instalar la de
rem  referencia.
rem
rem  Opciones:
rem    PULPRO.bat --setup       prepara el entorno y sale (no abre PULPRO)
rem    PULPRO.bat --reinstall   borra .venv y lo vuelve a crear
rem    PULPRO.bat --check       dice qué Python se usaría y si el entorno sirve
rem ===========================================================================
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
cd /d "%~dp0"

rem Versión de Python con la que se ha probado PULPRO.
set "REF_VER=3.13.9"
set "REF_MM=3.13"

set "VENV=%~dp0.venv"
set "VPY=%VENV%\Scripts\python.exe"
set "STAMP=%VENV%\requirements.instalados"
set "IMPORTS=import numpy, scipy, matplotlib, pyqtgraph, PySide6.QtCore"

set "MODE="
if /i "%~1"=="--setup" set "MODE=setup"
if /i "%~1"=="--check" set "MODE=check"
if /i "%~1"=="--reinstall" set "MODE=reinstall"
if defined MODE shift

if "%MODE%"=="check" goto :check
if "%MODE%"=="reinstall" (
    echo Borrando el entorno anterior...
    if exist "%VENV%" rmdir /s /q "%VENV%"
)

rem --- 1. ¿Sirve el entorno que hay? ----------------------------------------
call :venv_status
if defined BAD (
    echo.
    echo  El entorno de Python de la carpeta .venv no sirve: %BAD%.
    echo  Se vuelve a crear.
    rmdir /s /q "%VENV%"
)
if exist "%VPY%" goto :check_reqs

rem --- 2. Buscar un Python del sistema ---------------------------------------
call :find_python
if not defined PY (
    echo.
    echo  No se ha encontrado Python 3.10 o superior en este equipo
    echo  ^(el Python de Anaconda o Miniconda no se usa^).
    call :install_ref
    if errorlevel 1 goto :fail
)

:create_venv
if not "%PYMM%"=="%REF_MM%" (
    echo.
    echo  AVISO: este equipo tiene Python %PYV% y PULPRO se ha probado con Python %REF_VER%.
    echo  Se intenta instalar las bibliotecas con Python %PYV%.
)
echo.
echo  Creando el entorno de Python en .venv con Python %PYV%
echo  ^(%PY%^)...
"%PY%" -m venv "%VENV%"
if errorlevel 1 (
    echo.
    echo  ERROR: no se pudo crear el entorno de Python con %PY%.
    goto :fail
)

rem --- 3. Instalar o actualizar las bibliotecas ------------------------------
:check_reqs
if not exist "%STAMP%" goto :install
fc /b "requirements.txt" "%STAMP%" >nul 2>nul
if errorlevel 1 goto :install
goto :run

:install
call :venv_version
call :check_long_path
echo.
echo  Instalando las bibliotecas de requirements.txt con Python %PYV%.
echo  La primera vez descarga unos 300 MB y tarda unos minutos.
echo.
"%VPY%" -m pip install --upgrade pip --disable-pip-version-check -q 2>nul
rem Sin conexión, el pip antiguo dice que ya está instalado y no da error: se
rem mira la versión. Desde la 25, pip usa los certificados de Windows.
"%VPY%" -c "import pip,sys;sys.exit(int(pip.__version__.split(chr(46))[0])<25)" 2>nul
if errorlevel 1 call :bootstrap_pip
"%VPY%" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto :libs_failed
"%VPY%" -c "%IMPORTS%" >nul 2>nul
if errorlevel 1 goto :libs_failed
copy /y "requirements.txt" "%STAMP%" >nul
echo.
echo  Entorno listo.
goto :run

:libs_failed
if exist "%STAMP%" del "%STAMP%"
echo.
echo  ERROR: no se pudieron instalar o cargar las bibliotecas con Python %PYV%.
echo  Revise los mensajes de arriba:
echo   * "SSL", "certificate" o "connection": falla la conexión con pypi.org.
echo     Compruebe la conexión a internet o el proxy, o pida al responsable de
echo     la red que autorice pypi.org y files.pythonhosted.org.
echo   * "No such file or directory" u "OSError": la ruta de la carpeta es
echo     demasiado larga. Muévala a una ruta más corta, por ejemplo C:\PULPRO.
if "%PYMM%"=="%REF_MM%" goto :fail
echo   * "No matching distribution" sin errores de conexión: alguna biblioteca
echo     no está publicada para Python %PYV%. PULPRO se ha probado con %REF_VER%.
call :install_ref
if errorlevel 1 goto :fail
rmdir /s /q "%VENV%"
goto :create_venv

rem --- 4. Arrancar -----------------------------------------------------------
:run
if "%MODE%"=="setup" goto :eof
"%VPY%" -m pulpro %1 %2 %3 %4 %5 %6 %7 %8 %9
if errorlevel 1 pause
goto :eof

rem ===========================================================================
rem  Subrutinas
rem ===========================================================================

rem --- --check: solo informa ---------------------------------------------------
:check
echo.
call :venv_status
if not exist "%VPY%" (
    echo  Entorno .venv: no existe; se creará al arrancar.
) else if defined BAD (
    echo  Entorno .venv: no sirve ^(%BAD%^); se rehará al arrancar.
) else (
    call :venv_version
    call echo  Entorno .venv: correcto, con Python %%PYV%%.
)
call :find_python
if defined PY (
    echo  Python del sistema elegido: %PYV%  ^(%PY%^)
    if not "%PYMM%"=="%REF_MM%" echo  AVISO: PULPRO se ha probado con Python %REF_VER%.
) else (
    echo  Python del sistema: ninguno ^(3.10 o superior, sin Anaconda^).
    echo  Al arrancar se ofrecerá instalar Python %REF_VER%.
)
echo.
goto :eof

rem --- Comprueba el entorno: BAD = motivo por el que no sirve ----------------
:venv_status
set "BAD="
if not exist "%VPY%" goto :eof
findstr /i /l /c:"conda" "%VENV%\pyvenv.cfg" >nul 2>nul
if not errorlevel 1 (
    set "BAD=se creó con el Python de Anaconda"
    goto :eof
)
"%VPY%" -c "import sys" >nul 2>nul
if errorlevel 1 set "BAD=se creó en otro equipo o con un Python que ya no está instalado"
goto :eof

rem --- Versión del Python del entorno: PYV y PYMM ----------------------------
:venv_version
set "PYV="
for /f "delims=" %%V in ('call "%VPY%" -c "import sys;print(*sys.version_info[:3],sep=chr(46))" 2^>nul') do set "PYV=%%V"
for /f "tokens=1,2 delims=." %%M in ("%PYV%") do set "PYMM=%%M.%%N"
goto :eof

rem --- Busca el mejor Python del sistema: PY, PYV, PYMM ----------------------
rem  Orden de preferencia: 3.13, 3.12, 3.11, 3.10 y después los más nuevos.
:find_python
set "PY="
set "PYV="
set "PYMM="
set "SCORE=0"
for /f "tokens=1,*" %%A in ('py -0p 2^>nul') do call :consider "%%B"
for /f "delims=" %%A in ('where python 2^>nul') do call :consider "%%A"
for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python3*" "%ProgramFiles%\Python3*") do call :consider "%%D\python.exe"
goto :eof

:consider
set "C=%~1"
if not defined C goto :eof
rem "py -0p" marca con * la versión por defecto: se quitan el * y los espacios.
if "%C:~0,1%"=="*" set "C=%C:~1%"
for /f "tokens=*" %%X in ("%C%") do set "C=%%X"
if not exist "%C%" goto :eof
echo "%C%" | findstr /i /l /c:"conda" /c:".venv" >nul && goto :eof
set "V="
for /f "delims=" %%V in ('call "%C%" -c "import sys;print(*sys.version_info[:3],sep=chr(46))" 2^>nul') do set "V=%%V"
if not defined V goto :eof
set "MAJ="
set "MIN="
for /f "tokens=1,2 delims=." %%M in ("%V%") do (
    set "MAJ=%%M"
    set "MIN=%%N"
)
if not "%MAJ%"=="3" goto :eof
if %MIN% LSS 10 goto :eof
set "S=2"
if %MIN%==13 set "S=6"
if %MIN%==12 set "S=5"
if %MIN%==11 set "S=4"
if %MIN%==10 set "S=3"
if %S% LEQ %SCORE% goto :eof
set "PY=%C%"
set "PYV=%V%"
set "PYMM=3.%MIN%"
set "SCORE=%S%"
goto :eof

rem --- Aviso si la carpeta está en una ruta demasiado larga --------------------
rem  Sin las rutas largas de Windows activadas, ninguna ruta puede pasar de 260
rem  caracteres. PySide6 instala ficheros con rutas de unos 135 caracteres dentro
rem  de .venv, así que la ruta de .venv no debe pasar de unos 120.
:check_long_path
reg query "HKLM\SYSTEM\CurrentControlSet\Control\FileSystem" /v LongPathsEnabled 2>nul | findstr /i "0x1" >nul && goto :eof
set "LP=%VENV%"
set "NLP=0"
:lp_loop
if not defined LP goto :lp_done
set "LP=%LP:~1%"
set /a NLP+=1
goto :lp_loop
:lp_done
if %NLP% LEQ 120 goto :eof
echo  AVISO: la carpeta del programa está en una ruta muy larga ^(%NLP% caracteres
echo  hasta .venv^). Windows no admite rutas de más de 260 caracteres si no se
echo  activan las rutas largas, y PySide6 instala ficheros con nombres muy largos.
echo  Si la instalación falla, mueva la carpeta a una ruta más corta, por ejemplo
echo  C:\PULPRO, o pida que se activen las rutas largas de Windows
echo  ^(LongPathsEnabled^).
echo.
goto :eof

rem --- pip actualizado sin pasar por pip ---------------------------------------
rem  El pip que traen algunas versiones de Python no usa los certificados de
rem  Windows y falla en redes que inspeccionan HTTPS. curl.exe de Windows sí los
rem  usa: se descarga con él el pip actual, que ya usa los certificados de Windows.
:bootstrap_pip
echo  El pip de este Python no puede conectar con pypi.org; se descarga el actual.
set "PYZ=%TEMP%\pulpro-pip.pyz"
curl.exe -sL --fail -o "%PYZ%" https://bootstrap.pypa.io/pip/pip.pyz
if errorlevel 1 powershell -NoProfile -Command "Invoke-WebRequest -UseBasicParsing -Uri 'https://bootstrap.pypa.io/pip/pip.pyz' -OutFile '%PYZ%'"
if exist "%PYZ%" (
    "%VPY%" "%PYZ%" install --upgrade pip --disable-pip-version-check -q
    del "%PYZ%" >nul 2>nul
)
goto :eof

rem --- Descarga e instala Python REF_VER para el usuario actual --------------
:install_ref
echo.
choice /c SN /m " ¿Descargar e instalar Python %REF_VER% solo para este usuario (unos 30 MB)"
if errorlevel 2 goto :manual_python
set "ARCH=-amd64"
if /i "%PROCESSOR_ARCHITECTURE%"=="ARM64" set "ARCH=-arm64"
if /i "%PROCESSOR_ARCHITECTURE%"=="x86" if not defined PROCESSOR_ARCHITEW6432 set "ARCH="
set "URL=https://www.python.org/ftp/python/%REF_VER%/python-%REF_VER%%ARCH%.exe"
set "INST=%TEMP%\python-%REF_VER%%ARCH%.exe"
echo.
echo  Descargando %URL%
curl.exe -L --fail -o "%INST%" "%URL%"
if errorlevel 1 powershell -NoProfile -Command "Invoke-WebRequest -UseBasicParsing -Uri '%URL%' -OutFile '%INST%'"
if not exist "%INST%" goto :try_winget
echo  Instalando Python %REF_VER%...
"%INST%" /quiet InstallAllUsers=0 InstallLauncherAllUsers=0 PrependPath=1 Include_launcher=1 Include_test=0
del "%INST%" >nul 2>nul
goto :after_install

:try_winget
echo  No se pudo descargar de python.org; se prueba con winget.
where winget >nul 2>nul
if errorlevel 1 goto :manual_python
winget install -e --id Python.Python.%REF_MM% --scope user --silent --accept-package-agreements --accept-source-agreements

:after_install
call :find_python
if not "%PYMM%"=="%REF_MM%" goto :manual_python
echo  Python %PYV% instalado en %PY%
exit /b 0

:manual_python
echo.
echo  Instale Python %REF_VER% desde https://www.python.org/downloads/
echo  ^(marque «Add python.exe to PATH»^) y vuelva a ejecutar PULPRO.bat.
exit /b 1

:fail
echo.
pause
exit /b 1
