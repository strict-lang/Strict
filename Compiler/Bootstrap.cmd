@echo off
rem Builds a seed compiler from Bootstrap.mlir without any Strict binary, with it strict.exe in the Strict folder and with that one itself,
rem needs mlir-opt, mlir-translate and clang; the seed has no GPU code, so its compiler runs on the CPU
setlocal
cd /d "%~dp0"
rem an old strict server would answer the new strict.exe
if exist ..\strict.exe ..\strict.exe stop >nul 2>&1

rem ucrt64 clang (matches Toolchain.Gnu). No Visual Studio and no Windows SDK
set "MSYS_BIN=C:\msys64\ucrt64\bin"
set "MLIR_OPT=%MSYS_BIN%\mlir-opt.exe"
set "MLIR_TRANSLATE=%MSYS_BIN%\mlir-translate.exe"
set "CLANG=%MSYS_BIN%\clang.exe"
set "GCC=%MSYS_BIN%\gcc.exe"
set "CLANG_DIR=%TEMP%\strict-clang"
set "CLANG_WRAP=%CLANG_DIR%\clang.exe"
set "TOOL_CHECK=%TEMP%\strict-tool-check.txt"
set "PROBE_C=%TEMP%\strict-sdk-probe.c"
set "PROBE_EXE=%TEMP%\strict-sdk-probe.exe"
set "BLOCKED="

rem Check for required tools and install if missing (versions/URLs match WindowsTools.strict)
set "MSYS_TOOLS_MISSING=0"
set "REPO=https://repo.msys2.org/mingw/ucrt64/mingw-w64-ucrt-x86_64-"
if not exist "%MLIR_OPT%" set "MSYS_TOOLS_MISSING=1"
if not exist "%MLIR_TRANSLATE%" set "MSYS_TOOLS_MISSING=1"
if not exist "%CLANG%" set "MSYS_TOOLS_MISSING=1"

if "%MSYS_TOOLS_MISSING%"=="0" goto :tools_ready
echo Installing required build tools...

rem Install MSYS2 and its packages if mlir-opt, mlir-translate or clang are missing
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
    C:\msys64\usr\bin\pacman.exe -U --noconfirm --needed %REPO%libgcc-16.2.0-6-any.pkg.tar.zst %REPO%libstdc++-16.2.0-6-any.pkg.tar.zst %REPO%libatomic-16.2.0-6-any.pkg.tar.zst %REPO%libgomp-16.2.0-6-any.pkg.tar.zst %REPO%libquadmath-16.2.0-6-any.pkg.tar.zst %REPO%cc-libs-16.2.0-6-any.pkg.tar.zst %REPO%gcc-libs-16.2.0-6-any.pkg.tar.zst %REPO%gcc-16.2.0-6-any.pkg.tar.zst %REPO%mlir-23.1.3-1-any.pkg.tar.zst %REPO%llvm-23.1.3-1-any.pkg.tar.zst %REPO%llvm-libs-23.1.3-1-any.pkg.tar.zst %REPO%llvm-tools-23.1.3-1-any.pkg.tar.zst %REPO%compiler-rt-23.1.3-1-any.pkg.tar.zst %REPO%clang-libs-23.1.3-1-any.pkg.tar.zst %REPO%clang-23.1.3-1-any.pkg.tar.zst %REPO%lld-23.1.3-1-any.pkg.tar.zst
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
    if not exist "%CLANG%" (
        echo ERROR: clang.exe not found at %CLANG% after installation
        exit /b 1
    )
    echo MSYS2 tools installed successfully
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
goto :headers
:blocked
echo Windows blocked %BLOCKED% (Smart App Control / App Control for Business).
echo Open Windows Security ^> App ^& browser control ^> Smart App Control settings and turn it off.
echo On an older Windows 11 that cannot be undone without reinstalling Windows. An updated Windows 11 can turn it back on.
echo On a managed PC, ask the admin to allow C:\msys64\ucrt64\bin.
echo Then rerun Bootstrap.cmd.
type "%TOOL_CHECK%"
exit /b 1

:headers
rem ucrt64 clang uses the headers and crt installed with gcc. No MSVC toolchain and no Windows SDK
> "%PROBE_C%" echo #include ^<stdio.h^>
>> "%PROBE_C%" echo #include ^<winsock2.h^>
>> "%PROBE_C%" echo #include ^<windows.h^>
>> "%PROBE_C%" echo int main(void^) { return 0; }
"%CLANG%" "%PROBE_C%" -o "%PROBE_EXE%" -lws2_32 -fuse-ld=lld -Wl,--stack,67108864 -static-libgcc >"%TOOL_CHECK%" 2>&1
if errorlevel 1 goto :headers_failed
if not errorlevel 0 goto :headers_failed
goto :headers_ready
:headers_failed
echo Clang could not compile a C file with the msys2 ucrt64 toolchain.
type "%TOOL_CHECK%"
exit /b 1
:headers_ready
if exist "%PROBE_C%" del "%PROBE_C%"
if exist "%PROBE_EXE%" del "%PROBE_EXE%"
if exist "%TOOL_CHECK%" del "%TOOL_CHECK%"
if not exist "%CLANG_DIR%" mkdir "%CLANG_DIR%"
rem the seed in Bootstrap.mlir still passes MSVC link flags; WindowsClang.c rewrites them. gcc builds that clang.exe
"%GCC%" -O2 -s -o "%CLANG_WRAP%" "%~dp0WindowsClang.c"
if errorlevel 1 goto :wrap_failed
if not errorlevel 0 goto :wrap_failed
goto :wrapped
:wrap_failed
echo Failed to build the clang wrapper %CLANG_WRAP%
exit /b 1
:wrapped
echo Lowering MLIR...
(type Bootstrap.mlir & type NativeRuntime.mlir & echo. & type NativeRuntimeWindows.mlir & echo. & echo }) > NativeCompiler.mlir
set "PASSES=--symbol-dce --convert-scf-to-cf --convert-arith-to-llvm --convert-func-to-llvm --convert-cf-to-llvm --reconcile-unrealized-casts"
"%MLIR_OPT%" NativeCompiler.mlir %PASSES% -o NativeCompiler.llvm.mlir || exit /b 1
echo Translating to LLVM IR...
"%MLIR_TRANSLATE%" --mlir-to-llvmir NativeCompiler.llvm.mlir -o NativeCompiler.ll || exit /b 1
echo Compiling seed compiler...
"%CLANG%" NativeCompiler.ll ..\Networking\native\Socket.c -I . -lws2_32 -o NativeCompiler.exe -O3 -march=native -Wno-override-module -fuse-ld=lld -Wl,--no-insert-timestamp -Wl,--stack,67108864 -static-libgcc || exit /b 1
cd ..
set "GPU=%STRICT_GPU%"
set "STRICT_GPU=0"
rem quoted, and not inside (), so a PATH entry like Program Files (x86) does not break the line
set "PATH=%CLANG_DIR%;%MSYS_BIN%;%PATH%"
echo Building strict.exe with the seed compiler...
rem windows builds a release compiler: a long garbage collection warns instead of stopping
Compiler\NativeCompiler.exe build Compiler/Strict.strict . windows || exit /b 1
rem a seed older than Compiler/Strict.strict puts strict.exe next to it
if exist Compiler\strict.exe move /y Compiler\strict.exe strict.exe >nul
del Compiler\NativeCompiler.exe Compiler\NativeCompiler.ll Compiler\NativeCompiler.llvm.mlir Compiler\NativeCompiler.mlir
set "STRICT_GPU=%GPU%"
echo Building strict.exe again...
rem the seed compiler is old and builds without GPU code, the new strict.exe builds itself fully
.\strict.exe build strict || exit /b 1
echo Built %CD%\strict.exe
