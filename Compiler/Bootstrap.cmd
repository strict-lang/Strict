@echo off
rem Builds a seed compiler from Bootstrap.mlir without any Strict binary, with it strict.exe in the Strict folder and with that one itself,
rem needs mlir-opt, mlir-translate and clang; the seed has no GPU code, so its compiler runs on the CPU
setlocal
cd /d "%~dp0"
rem an old strict server would answer the new strict.exe
if exist ..\strict.exe ..\strict.exe stop >nul 2>&1

rem Set tool paths (matches Toolchain.strict WindowsFolders)
set "MSYS_BIN=C:\msys64\ucrt64\bin"
set "LLVM_BIN=C:\Program Files\LLVM\bin"
set "MLIR_OPT=%MSYS_BIN%\mlir-opt.exe"
set "MLIR_TRANSLATE=%MSYS_BIN%\mlir-translate.exe"
set "CLANG=%LLVM_BIN%\clang.exe"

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

rem Install LLVM (for clang) via winget if missing
if "%CLANG_MISSING%"=="1" (
    echo Installing LLVM...
    winget install -e --id LLVM.LLVM --version 23.1.3 --accept-package-agreements --accept-source-agreements
    if errorlevel 1 (
        echo Failed to install LLVM
        exit /b 1
    )
    
    rem Verify clang is now present
    if not exist "%CLANG%" (
        echo ERROR: clang.exe not found at %CLANG% after installation
        exit /b 1
    )
    echo LLVM installed successfully
)

:tools_ready
(type Bootstrap.mlir & type NativeRuntime.mlir & echo. & type NativeRuntimeWindows.mlir & echo. & echo }) > NativeCompiler.mlir
set "PASSES=--symbol-dce --convert-scf-to-cf --convert-arith-to-llvm --convert-func-to-llvm --convert-cf-to-llvm --reconcile-unrealized-casts"
"%MLIR_OPT%" NativeCompiler.mlir %PASSES% -o NativeCompiler.llvm.mlir || exit /b 1
"%MLIR_TRANSLATE%" --mlir-to-llvmir NativeCompiler.llvm.mlir -o NativeCompiler.ll || exit /b 1
"%CLANG%" NativeCompiler.ll ..\Networking\native\Socket.c -I . -lws2_32 -o NativeCompiler.exe -O3 -march=native -Wno-override-module -Wl,-Brepro -Wl,/STACK:67108864 || exit /b 1
cd ..
set "GPU=%STRICT_GPU%"
set "STRICT_GPU=0"
rem windows builds a release compiler: a long garbage collection warns instead of stopping
Compiler\NativeCompiler.exe build Compiler/Strict.strict . windows || exit /b 1
rem a seed older than Compiler/Strict.strict puts strict.exe next to it
if exist Compiler\strict.exe move /y Compiler\strict.exe strict.exe >nul
del Compiler\NativeCompiler.exe Compiler\NativeCompiler.ll Compiler\NativeCompiler.llvm.mlir Compiler\NativeCompiler.mlir
set "STRICT_GPU=%GPU%"
rem the seed compiler is old and builds without GPU code, the new strict.exe builds itself fully
.\strict.exe build strict || exit /b 1
echo Built %CD%\strict.exe
