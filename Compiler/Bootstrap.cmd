@echo off
rem Builds a seed compiler from Bootstrap.mlir without any Strict binary, with it strict.exe in the Strict folder and with that one itself,
rem needs mlir-opt, mlir-translate and clang; the seed has no GPU code, so its compiler runs on the CPU
setlocal
cd /d "%~dp0"
rem an old strict server would answer the new strict.exe
if exist ..\strict.exe ..\strict.exe stop >nul 2>&1

rem Paths and the link choice are set up here, never inside (), so %VAR% is already defined when a block is parsed
set "MSYS_BIN=C:\msys64\ucrt64\bin"
set "LLVM_BIN=C:\Program Files\LLVM\bin"
set "MLIR_OPT=%MSYS_BIN%\mlir-opt.exe"
set "MLIR_TRANSLATE=%MSYS_BIN%\mlir-translate.exe"
rem mlir-translate 23 writes f0x hex floats. The clang beside the SDK can be older and reject them.
rem CI keeps the matching 23.1.3 MSVC clang in Tools; use that when it is there, else the LLVM install.
set "TOOLS_CLANG=%~dp0..\Tools\LLVM-23.1.3-Windows\bin\clang.exe"
set "CLANG=%LLVM_BIN%\clang.exe"
if exist "%TOOLS_CLANG%" set "CLANG=%TOOLS_CLANG%"
set "GNU_CLANG=%MSYS_BIN%\clang.exe"
set "CLANG_DIR=%TEMP%\strict-clang"
set "CLANG_WRAP=%CLANG_DIR%\clang.exe"
set "TOOL_CHECK=%TEMP%\strict-tool-check.txt"
set "PROBE_C=%TEMP%\strict-sdk-probe.c"
set "PROBE_EXE=%TEMP%\strict-sdk-probe.exe"
set "LINK_CACHE=%~dp0..\obj\windows-link"
set "BLOCKED="
set "COMPILE_CLANG=%CLANG%"
set "TARGET_FLAGS="
set "LINK_FLAGS=-Wl,-Brepro -Wl,/STACK:67108864"

rem Check for required tools and install if missing (versions/URLs match WindowsTools.strict)
set "MSYS_TOOLS_MISSING=0"
set "CLANG_MISSING=0"
set "REPO=https://repo.msys2.org/mingw/ucrt64/mingw-w64-ucrt-x86_64-"
if not exist "%MLIR_OPT%" set "MSYS_TOOLS_MISSING=1"
if not exist "%MLIR_TRANSLATE%" set "MSYS_TOOLS_MISSING=1"
if not exist "%CLANG%" set "CLANG_MISSING=1"

if "%MSYS_TOOLS_MISSING%%CLANG_MISSING%"=="00" goto :tools_ready
echo Installing required build tools...

rem Install MSYS2 and its packages if mlir-opt or mlir-translate are missing
if "%MSYS_TOOLS_MISSING%"=="1" (
    if not exist "C:\msys64\usr\bin\pacman.exe" (
        echo Installing MSYS2...
        winget install -e --id MSYS2.MSYS2 --accept-package-agreements --accept-source-agreements
        if errorlevel 1 (
            echo Failed to install MSYS2
            exit /b 1
        )
    )
    
    rem Initialize MSYS2 keyring and sync databases if needed (fresh install)
    if not exist "C:\msys64\var\lib\pacman\sync\ucrt64.db" (
        echo Initializing MSYS2 keyring...
        C:\msys64\usr\bin\bash.exe -lc "pacman-key --init && pacman-key --populate msys2"
        if errorlevel 1 (
            echo Warning: keyring initialization had issues, continuing anyway
        )
        echo Syncing package databases...
        C:\msys64\usr\bin\pacman.exe -Sy --noconfirm
        if errorlevel 1 (
            echo Failed to sync package databases
            exit /b 1
        )
    )
    
    rem Install MLIR and LLVM tools via MSYS2 pacman (versions match WindowsTools.strict)
    echo Installing MLIR and LLVM tools from MSYS2...
    C:\msys64\usr\bin\pacman.exe -U --noconfirm --needed %REPO%libgcc-16.2.0-6-any.pkg.tar.zst %REPO%libstdc++-16.2.0-6-any.pkg.tar.zst %REPO%libatomic-16.2.0-6-any.pkg.tar.zst %REPO%libgomp-16.2.0-6-any.pkg.tar.zst %REPO%libquadmath-16.2.0-6-any.pkg.tar.zst %REPO%cc-libs-16.2.0-6-any.pkg.tar.zst %REPO%gcc-libs-16.2.0-6-any.pkg.tar.zst %REPO%gcc-16.2.0-6-any.pkg.tar.zst %REPO%mlir-23.1.3-1-any.pkg.tar.zst %REPO%llvm-23.1.3-1-any.pkg.tar.zst %REPO%llvm-libs-23.1.3-1-any.pkg.tar.zst %REPO%llvm-tools-23.1.3-1-any.pkg.tar.zst %REPO%lld-23.1.3-1-any.pkg.tar.zst
    if errorlevel 1 (
        echo Failed to install MSYS2 packages
        exit /b 1
    )
    
    rem Verify tools are now present
    if not exist "%MLIR_OPT%" (
        echo ERROR: mlir-opt.exe not found at %MLIR_OPT% after installation
        exit /b 1
    )
    if not exist "%MLIR_TRANSLATE%" (
        echo ERROR: mlir-translate.exe not found at %MLIR_TRANSLATE% after installation
        exit /b 1
    )
    echo MSYS2 tools installed successfully
)

rem Install the LLVM release clang via winget if missing. The MSVC probe below needs this clang
if "%CLANG_MISSING%"=="1" (
    echo Installing LLVM...
    winget install -e --id LLVM.LLVM --version 23.1.3 --accept-package-agreements --accept-source-agreements
    if errorlevel 1 (
        echo Failed to install LLVM
        exit /b 1
    )
    if not exist "%CLANG%" (
        echo ERROR: clang.exe not found at %CLANG% after installation
        exit /b 1
    )
    echo LLVM installed successfully
)

:tools_ready
rem Smart App Control blocks the unsigned msys2 tools; running one reports it. Admin rights do not lift that block
rem if errorlevel 1 is only 1 or higher. A missing DLL exits negative, so that must fail too
"%MLIR_OPT%" --version >"%TOOL_CHECK%" 2>&1
if errorlevel 1 set "BLOCKED=%MLIR_OPT%"
if not errorlevel 0 set "BLOCKED=%MLIR_OPT%"
if defined BLOCKED goto :blocked
"%CLANG%" --version >"%TOOL_CHECK%" 2>&1
if errorlevel 1 set "BLOCKED=%CLANG%"
if not errorlevel 0 set "BLOCKED=%CLANG%"
if defined BLOCKED goto :blocked
goto :probe
:blocked
echo Windows blocked %BLOCKED% (Smart App Control / App Control for Business).
echo Open Windows Security ^> App ^& browser control ^> Smart App Control settings and turn it off.
echo On an older Windows 11 that cannot be undone without reinstalling Windows. An updated Windows 11 can turn it back on.
echo On a managed PC, ask the admin to allow C:\msys64\ucrt64\bin.
echo Then rerun Bootstrap.cmd.
type "%TOOL_CHECK%"
exit /b 1

:probe
rem The LLVM release clang targets MSVC. When it can link, keep the old flags and install nothing else
> "%PROBE_C%" echo #include ^<stdio.h^>
>> "%PROBE_C%" echo #include ^<winsock2.h^>
>> "%PROBE_C%" echo #include ^<windows.h^>
>> "%PROBE_C%" echo int main(void^) { return 0; }
"%CLANG%" "%PROBE_C%" -o "%PROBE_EXE%" -lws2_32 -Wl,-Brepro -Wl,/STACK:67108864 >"%TOOL_CHECK%" 2>&1
if errorlevel 1 goto :gnu_needed
if not errorlevel 0 goto :gnu_needed
echo Using the MSVC toolchain (%CLANG%).
rem the seed looks clang up on PATH. Keep the clang that understood this IR in front, outside ()
for %%I in ("%CLANG%") do set "CLANG_BIN=%%~dpI"
set "PATH=%CLANG_BIN%;%PATH%"
if not exist "%~dp0..\obj" mkdir "%~dp0..\obj"
> "%LINK_CACHE%" echo msvc
goto :build

:gnu_needed
echo MSVC headers are not usable. Using the msys2 ucrt64 clang.
if exist "%GNU_CLANG%" goto :gnu_present
echo Installing the msys2 ucrt64 clang...
C:\msys64\usr\bin\pacman.exe -U --noconfirm --needed %REPO%compiler-rt-23.1.3-1-any.pkg.tar.zst %REPO%clang-libs-23.1.3-1-any.pkg.tar.zst %REPO%clang-23.1.3-1-any.pkg.tar.zst
if errorlevel 1 goto :gnu_install_failed
if not errorlevel 0 goto :gnu_install_failed
if exist "%GNU_CLANG%" goto :gnu_present
:gnu_install_failed
echo The msys2 ucrt64 clang was not installed.
exit /b 1
:gnu_present
"%GNU_CLANG%" --version >"%TOOL_CHECK%" 2>&1
if errorlevel 1 set "BLOCKED=%GNU_CLANG%"
if not errorlevel 0 set "BLOCKED=%GNU_CLANG%"
if defined BLOCKED goto :blocked
"%GNU_CLANG%" "%PROBE_C%" -o "%PROBE_EXE%" --target=x86_64-w64-windows-gnu --sysroot=C:/msys64/ucrt64 -lws2_32 -fuse-ld=lld -Wl,--no-insert-timestamp -Wl,--stack,67108864 -static-libgcc >"%TOOL_CHECK%" 2>&1
if errorlevel 1 goto :gnu_compile_failed
if not errorlevel 0 goto :gnu_compile_failed
goto :gnu_ready
:gnu_compile_failed
echo The msys2 ucrt64 clang could not compile a C file.
type "%TOOL_CHECK%"
exit /b 1
:gnu_ready
if not exist "%CLANG_DIR%" mkdir "%CLANG_DIR%"
rem the seed still passes MSVC link flags. The ucrt64 clang that just linked the probe builds the rewriter.
rem gcc is not used: it needs binutils (as, ld, strip) and ucrt64\bin on PATH, which this script has not set yet
"%GNU_CLANG%" -O2 "%~dp0WindowsClang.c" -o "%CLANG_WRAP%" --target=x86_64-w64-windows-gnu --sysroot=C:/msys64/ucrt64 -fuse-ld=lld -Wl,--no-insert-timestamp -Wl,--stack,67108864 -static-libgcc >"%TOOL_CHECK%" 2>&1
if errorlevel 1 goto :wrap_failed
if not errorlevel 0 goto :wrap_failed
goto :gnu_wrapped
:wrap_failed
echo Failed to build the clang wrapper %CLANG_WRAP%
type "%TOOL_CHECK%"
exit /b 1
:gnu_wrapped
if not exist "%~dp0..\obj" mkdir "%~dp0..\obj"
> "%LINK_CACHE%" echo gnu
rem the wrapper drops MSVC /DEFAULTLIB metadata from the IR the seed still compiles
set "COMPILE_CLANG=%CLANG_WRAP%"
set "TARGET_FLAGS=--target=x86_64-w64-windows-gnu --sysroot=C:/msys64/ucrt64"
set "LINK_FLAGS=-fuse-ld=lld -Wl,--no-insert-timestamp -Wl,--stack,67108864 -static-libgcc"
rem quoted, and not inside (), so a PATH entry like Program Files (x86) does not break the line
set "PATH=%CLANG_DIR%;%MSYS_BIN%;%PATH%"

:build
if exist "%PROBE_C%" del "%PROBE_C%"
if exist "%PROBE_EXE%" del "%PROBE_EXE%"
if exist "%TOOL_CHECK%" del "%TOOL_CHECK%"
echo [%TIME%] Step 1 of 5: lowering the seed's MLIR (about 15 s)
if not "%TARGET_FLAGS%"=="" goto :gnu_mlir
(type Bootstrap.mlir & type NativeRuntime.mlir & echo. & type NativeRuntimeWindows.mlir & echo. & echo }) > NativeCompiler.mlir
goto :lower
:gnu_mlir
rem MinGW ld.lld has no liblegacy_stdio_definitions.a; snprintf is already in libucrt. The MSVC path keeps the line.
findstr /v /b /c:"  llvm.linker_options" NativeRuntimeWindows.mlir > "%TEMP%\strict-runtime-windows.mlir"
if errorlevel 1 goto :strip_failed
if not errorlevel 0 goto :strip_failed
(type Bootstrap.mlir & type NativeRuntime.mlir & echo. & type "%TEMP%\strict-runtime-windows.mlir" & echo. & echo }) > NativeCompiler.mlir
goto :lower
:strip_failed
echo Could not drop the MSVC linker options from the runtime.
exit /b 1
:lower
set "PASSES=--symbol-dce --convert-scf-to-cf --convert-arith-to-llvm --convert-func-to-llvm --convert-cf-to-llvm --reconcile-unrealized-casts"
"%MLIR_OPT%" NativeCompiler.mlir %PASSES% -o NativeCompiler.llvm.mlir || exit /b 1
echo [%TIME%] Step 2 of 5: translating to LLVM IR (about 10 s)
"%MLIR_TRANSLATE%" --mlir-to-llvmir NativeCompiler.llvm.mlir -o NativeCompiler.ll || exit /b 1
echo [%TIME%] Step 3 of 5: compiling the seed compiler, one clang on one core that prints nothing (2 to 4 minutes)
rem -O1: the seed only builds strict.exe once and is as fast at that as with -O3, the compile takes a quarter less
"%COMPILE_CLANG%" NativeCompiler.ll ..\Networking\native\Socket.c -I . -lws2_32 -o NativeCompiler.exe -O1 -march=native -Wno-override-module %TARGET_FLAGS% %LINK_FLAGS% || exit /b 1
cd ..
set "GPU=%STRICT_GPU%"
set "STRICT_GPU=0"
rem the seed replaces an existing strict.exe only after its old install checks, which a first build does not need
if not exist strict.exe goto :seed_build
if not exist obj mkdir obj
move /y strict.exe obj\strict.before-bootstrap.exe >nul || exit /b 1
echo The strict.exe that was here is now obj\strict.before-bootstrap.exe
:seed_build
echo [%TIME%] Step 4 of 5: the seed builds strict.exe, each phase prints a line when it is done (2 to 4 minutes)
rem windows builds a release compiler: a long garbage collection warns instead of stopping
Compiler\NativeCompiler.exe build Compiler/Strict.strict . windows || exit /b 1
rem a seed older than Compiler/Strict.strict puts strict.exe next to it
if exist Compiler\strict.exe move /y Compiler\strict.exe strict.exe >nul
del Compiler\NativeCompiler.exe Compiler\NativeCompiler.ll Compiler\NativeCompiler.llvm.mlir Compiler\NativeCompiler.mlir
set "STRICT_GPU=%GPU%"
echo [%TIME%] Step 5 of 5: strict.exe builds itself with GPU code, then a second stage and the install checks (5 to 10 minutes)
rem the seed compiler is old and builds without GPU code, the new strict.exe builds itself fully
.\strict.exe build strict || exit /b 1
echo [%TIME%] Built %CD%\strict.exe
