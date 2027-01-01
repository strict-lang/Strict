@echo off
rem Builds a seed compiler from the folder Bootstrap without any Strict binary, with it strict.exe in the Strict folder and with that one itself,
rem needs mlir-opt, mlir-translate and clang; the seed has no GPU code, so its compiler runs on the CPU
setlocal
cd /d "%~dp0"
if "%~1"==":part" goto :part
rem check: only proves the seed builds the current sources into obj, nothing is replaced (CheckBootstrap)
set "CHECK="
if /i "%~1"=="check" set "CHECK=1"
rem every finished step prints the time since the line before, like 12.3s: Lowered the runtime, together they are the total in
rem the last line. STRICT_SPENT has the tenths of a second strict build has already told (SelfTarget.Seed)
call :clock
set "BEGUN=%CENTI%"
if not defined STRICT_SPENT set "STRICT_SPENT=0"
set "TOLD=%STRICT_SPENT%"
rem a strict.exe that does not even answer its version is not worth keeping, the new one takes its place
if not defined CHECK if exist ..\strict.exe ..\strict.exe version >nul 2>&1 || (del ..\strict.broken.exe 2>nul & ren ..\strict.exe strict.broken.exe & echo strict.exe does not start, it is now strict.broken.exe)
if defined CHECK (echo Checking that the seed in Compiler\Bootstrap builds the current sources, nothing is replaced.) else (echo Building strict.exe from the seed in Compiler\Bootstrap in three steps: the seed compiler, with it a first strict, with that one strict.exe. No tests run, it takes about 1 minute.)
rem an old strict server would answer the new strict.exe
if not defined CHECK if exist ..\strict.exe ..\strict.exe stop >nul 2>&1
rem the install checks run strict by name, it is on the PATH (README)
set "PATH=%~dp0..;%PATH%"

rem Paths and the link choice are set up here, never inside (), so %VAR% is already defined when a block is parsed
set "MSYS_BIN=C:\msys64\ucrt64\bin"
set "LLVM_BIN=C:\Program Files\LLVM\bin"
set "MLIR_OPT=%MSYS_BIN%\mlir-opt.exe"
set "MLIR_TRANSLATE=%MSYS_BIN%\mlir-translate.exe"
set "LLVM_SPLIT=%MSYS_BIN%\llvm-split.exe"
rem mlir-translate 23 writes f0x hex floats. The clang beside the SDK can be older and reject them.
rem CI keeps the matching 23.1.3 MSVC clang in Tools; use that when it is there, else the LLVM install.
set "TOOLS_CLANG=%~dp0..\Tools\LLVM-23.1.3-Windows\bin\clang.exe"
set "CLANG=%LLVM_BIN%\clang.exe"
if exist "%TOOLS_CLANG%" set "CLANG=%TOOLS_CLANG%"
set "GNU_CLANG=%MSYS_BIN%\clang.exe"
set "LLVM_RC=%MSYS_BIN%\llvm-rc.exe"
if exist "%LLVM_BIN%\llvm-rc.exe" set "LLVM_RC=%LLVM_BIN%\llvm-rc.exe"
set "CLANG_DIR=%TEMP%\strict-clang"
set "CLANG_WRAP=%CLANG_DIR%\clang.exe"
set "LINK_CACHE=%~dp0..\obj\windows-link"
set "BLOCKED="
set "REASON=The Windows SDK or the C runtime was not found (Tools.cmd sdk installs them)"
set "COMPILE_CLANG=%CLANG%"
set "TARGET_FLAGS="
set "LINK_FLAGS=-Wl,-Brepro -Wl,/STACK:67108864"

rem a folder of its own for each run: two at the same time write and delete nothing of each other. mkdir fails for a name that is taken,
rem %RANDOM% alone is the same for two that start in one second
set "TRIES=0"
:own_folder
set /a "TRIES+=1"
set "PROBE=%TEMP%\strict-probe-%RANDOM%-%TRIES%"
mkdir "%PROBE%" 2>nul && goto :own_ready
if %TRIES% lss 50 goto :own_folder
echo Could not create a folder in %TEMP%
exit /b 1
:own_ready
set "TOOL_CHECK=%PROBE%\tool-check.txt"
set "PROBE_C=%PROBE%\sdk-probe.c"
set "PROBE_EXE=%PROBE%\sdk-probe.exe"

rem Check for required tools and install if missing
set "MSYS_TOOLS_MISSING=0"
set "CLANG_MISSING=0"
if not exist "%MLIR_OPT%" set "MSYS_TOOLS_MISSING=1"
if not exist "%MLIR_TRANSLATE%" set "MSYS_TOOLS_MISSING=1"
if not exist "%LLVM_SPLIT%" set "MSYS_TOOLS_MISSING=1"
rem an MSYS2 that was there before can have older ones, and libraries that are too old for the new ones: then Windows ends the program
rem with -1073741515, a library is missing, or with -1073741511, a function in it is missing
call :packaged mlir 23 || set "MSYS_TOOLS_MISSING=1"
"%MLIR_OPT%" --version >nul 2>&1
if "%ERRORLEVEL%"=="-1073741515" set "MSYS_TOOLS_MISSING=1"
if "%ERRORLEVEL%"=="-1073741511" set "MSYS_TOOLS_MISSING=1"

if "%MSYS_TOOLS_MISSING%"=="0" goto :tools_ready
echo Installing required build tools...

rem Tools.cmd compares every download with its SHA-256 before anything of it is unpacked
call "%~dp0Tools.cmd" llvm
if errorlevel 1 goto :stopped
rem Verify tools are now present
if not exist "%MLIR_OPT%" (
    echo ERROR: mlir-opt.exe not found at %MLIR_OPT% after installation
    goto :stopped
)
if not exist "%MLIR_TRANSLATE%" (
    echo ERROR: mlir-translate.exe not found at %MLIR_TRANSLATE% after installation
    goto :stopped
)
echo MSYS2 tools installed successfully

:tools_ready
rem Smart App Control blocks the unsigned msys2 tools; running one reports it. Admin rights do not lift that block
rem if errorlevel 1 is only 1 or higher. A missing DLL exits negative, so that must fail too
"%MLIR_OPT%" --version >"%TOOL_CHECK%" 2>&1
if errorlevel 1 set "BLOCKED=%MLIR_OPT%"
if not errorlevel 0 set "BLOCKED=%MLIR_OPT%"
if defined BLOCKED goto :blocked
if not exist "%CLANG%" goto :gnu_needed
"%CLANG%" --version >"%TOOL_CHECK%" 2>&1
if errorlevel 1 set "BLOCKED=%CLANG%"
if not errorlevel 0 set "BLOCKED=%CLANG%"
if defined BLOCKED goto :blocked
rem an older one cannot read the code mlir-translate 23 writes
set "REASON=%CLANG% is older than LLVM 23"
for /l %%V in (23,1,40) do findstr /c:"clang version %%V." "%TOOL_CHECK%" >nul && goto :probe
goto :gnu_needed
:blocked
echo Windows blocked %BLOCKED% (Smart App Control / App Control for Business).
echo Open Windows Security ^> App ^& browser control ^> Smart App Control settings and turn it off.
echo On an older Windows 11 that cannot be undone without reinstalling Windows. An updated Windows 11 can turn it back on.
echo On a managed PC, ask the admin to allow C:\msys64\ucrt64\bin.
echo Then rerun Bootstrap.cmd.
type "%TOOL_CHECK%"
goto :stopped

:probe
rem The LLVM release clang targets MSVC. When it can link, keep the old flags and install nothing else
set "REASON=The Windows SDK or the C runtime was not found (Tools.cmd sdk installs them)"
call :write_probe
"%CLANG%" "%PROBE_C%" -o "%PROBE_EXE%" -lws2_32 -Wl,-Brepro -Wl,/STACK:67108864 >"%TOOL_CHECK%" 2>&1
if errorlevel 1 goto :gnu_needed
if not errorlevel 0 goto :gnu_needed
echo Compiling with LLVM clang (%CLANG%), linking with the libraries of Microsoft.
rem the seed looks clang up on PATH. Keep the clang that understood this IR in front, outside ()
for %%I in ("%CLANG%") do set "CLANG_BIN=%%~dpI"
set "PATH=%CLANG_BIN%;%PATH%"
if not exist "%~dp0..\obj" mkdir "%~dp0..\obj"
> "%LINK_CACHE%" echo msvc
goto :build

:gnu_needed
echo %REASON%, linking with the msys2 ucrt64 clang instead.
rem the headers of an older MSYS2 stay old when only clang is new, then the C files of games do not compile
call :packaged clang 23 && call :packaged headers 14 && if exist "%GNU_CLANG%" goto :gnu_present
echo Installing the msys2 ucrt64 clang...
call "%~dp0Tools.cmd" clang
if errorlevel 1 goto :gnu_install_failed
if not errorlevel 0 goto :gnu_install_failed
if exist "%GNU_CLANG%" goto :gnu_present
:gnu_install_failed
echo The msys2 ucrt64 clang was not installed, the lines above say why. Run Bootstrap.cmd again when that is solved.
:stopped
rd /s /q "%PROBE%" 2>nul
exit /b 1
rem packaged <name> <version>: whether MSYS2 has this package in this version or a newer one
:packaged
for /l %%V in (%2,1,60) do if exist "C:\msys64\var\lib\pacman\local\mingw-w64-ucrt-x86_64-%1-%%V.*" exit /b 0
exit /b 1
rem written before each use: without the clang of LLVM only the one of msys2 is tried
:write_probe
> "%PROBE_C%" echo #include ^<stdio.h^>
>> "%PROBE_C%" echo #include ^<winsock2.h^>
>> "%PROBE_C%" echo #include ^<windows.h^>
>> "%PROBE_C%" echo int main(void^) { return 0; }
exit /b 0
:gnu_present
"%GNU_CLANG%" --version >"%TOOL_CHECK%" 2>&1
if errorlevel 1 set "BLOCKED=%GNU_CLANG%"
if not errorlevel 0 set "BLOCKED=%GNU_CLANG%"
if defined BLOCKED goto :blocked
call :write_probe
"%GNU_CLANG%" "%PROBE_C%" -o "%PROBE_EXE%" --target=x86_64-w64-windows-gnu --sysroot=C:/msys64/ucrt64 -lws2_32 -fuse-ld=lld -Wl,--no-insert-timestamp -Wl,--stack,67108864 -static-libgcc >"%TOOL_CHECK%" 2>&1
if errorlevel 1 goto :gnu_compile_failed
if not errorlevel 0 goto :gnu_compile_failed
goto :gnu_ready
:gnu_compile_failed
echo The msys2 ucrt64 clang could not compile a C file. As administrator run Compiler\Tools.cmd sdk, then Bootstrap.cmd again: it links with the libraries of Microsoft then. The message of clang:
type "%TOOL_CHECK%"
goto :stopped
:gnu_ready
if not exist "%CLANG_DIR%" mkdir "%CLANG_DIR%"
rem the seed still passes MSVC link flags. The ucrt64 clang that just linked the probe builds the rewriter.
rem gcc is not used: it needs binutils (as, ld, strip) and ucrt64\bin on PATH, which this script has not set yet
"%GNU_CLANG%" -O2 "%~dp0WindowsClang.c" -o "%CLANG_WRAP%" --target=x86_64-w64-windows-gnu --sysroot=C:/msys64/ucrt64 -fuse-ld=lld -Wl,--no-insert-timestamp -Wl,--stack,67108864 -static-libgcc >"%TOOL_CHECK%" 2>&1
if errorlevel 1 goto :wrap_failed
if not errorlevel 0 goto :wrap_failed
goto :gnu_wrapped
:wrap_failed
echo Could not write %CLANG_WRAP%, close programs that use it and run Bootstrap.cmd again. The message of clang:
type "%TOOL_CHECK%"
goto :stopped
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
rem all files of the seed go to obj: a check beside other builds writes and deletes nothing in the folders of the sources
if not exist ..\obj mkdir ..\obj
set "WORK=..\obj\Seed"
if defined CHECK set "WORK=..\obj\SeedCheck"
rd /s /q "%PROBE%" 2>nul
if defined CHECK if exist "%~dp0..\obj\SeedCheckCompiler.exe" goto :check_cached
if not "%TARGET_FLAGS%"=="" goto :gnu_mlir
(type Bootstrap.mlir & type NativeRuntime.mlir & echo. & type NativeRuntimeWindows.mlir & echo. & echo }) > %WORK%.mlir
goto :lower
:gnu_mlir
rem MinGW ld.lld has no liblegacy_stdio_definitions.a; snprintf is already in libucrt. The MSVC path keeps the line.
findstr /v /b /c:"  llvm.linker_options" NativeRuntimeWindows.mlir > %WORK%.windows.mlir
if errorlevel 1 goto :strip_failed
if not errorlevel 0 goto :strip_failed
(type Bootstrap.mlir & type NativeRuntime.mlir & echo. & type %WORK%.windows.mlir & echo. & echo }) > %WORK%.mlir
goto :lower
:strip_failed
echo Could not drop the MSVC linker options from the runtime.
exit /b 1
:lower
rem the seed is LLVM code already, only the runtime of the current sources is lowered. Bootstrap.mlir declares for it what the seed has.
rem The seed uses values of the runtime, they must be visible to its parts
powershell -NoProfile -Command "(Get-Content -Raw %WORK%.mlir) -replace '(?m)^  llvm.mlir.global internal ', '  llvm.mlir.global ' | Set-Content -Encoding ascii %WORK%.open.mlir" || exit /b 1
set "PASSES=--convert-scf-to-cf --convert-arith-to-llvm --convert-func-to-llvm --convert-cf-to-llvm --reconcile-unrealized-casts"
"%MLIR_OPT%" %WORK%.open.mlir --verify-each=false %PASSES% --emit-bytecode -o %WORK%.mlirbc || exit /b 1
"%MLIR_TRANSLATE%" --mlir-to-llvmir %WORK%.mlirbc -o %WORK%.0.ll || exit /b 1
call :done "Lowered the runtime"
rem part 0 is the runtime, 1 to 8 are the seed. -O1: the seed only builds strict.exe once
del /q %WORK%.part* 2>nul
for /l %%P in (0,1,8) do start "" /b cmd /c ""%~f0" :part %%P"
:parts_wait
ping -n 2 127.0.0.1 >nul
for /l %%P in (0,1,8) do if not exist %WORK%.part%%P.done goto :parts_wait
for /l %%P in (0,1,8) do if not exist %WORK%.part%%P.ok goto :part_failed
rem without the manifest every Strict program carries (WindowsResource) Windows gives the seed its paths in the old code
rem page, llvm-rc could not read an umlaut in them and the bootstrap ended with NotBuilt
>%WORK%.rc echo 1 24 { "<assembly xmlns='urn:schemas-microsoft-com:asm.v1' manifestVersion='1.0'><application><windowsSettings><activeCodePage xmlns='http://schemas.microsoft.com/SMI/2019/WindowsSettings'>UTF-8</activeCodePage><longPathAware xmlns='http://schemas.microsoft.com/SMI/2016/WindowsSettings'>true</longPathAware></windowsSettings></application></assembly>" }
"%LLVM_RC%" /C 65001 /FO %WORK%.res %WORK%.rc || exit /b 1
"%COMPILE_CLANG%" %WORK%.res %WORK%.part0.o %WORK%.part1.o %WORK%.part2.o %WORK%.part3.o %WORK%.part4.o %WORK%.part5.o %WORK%.part6.o %WORK%.part7.o %WORK%.part8.o ..\Networking\native\Socket.c Shipped\native\Included.c -I . -lws2_32 -o %WORK%Compiler.exe -O1 -march=native -Wno-override-module %TARGET_FLAGS% %LINK_FLAGS% || exit /b 1
del /q %WORK%.*
call :done "Compiled the seed compiler in 9 parts side by side"
cd ..
set "GPU=%STRICT_GPU%"
set "STRICT_GPU=0"
rem a strict.exe that is here stays until a new one starts and answers its version: the seed builds a stage beside it.
if defined CHECK goto :check
rem an older compiler would keep the object of runtime files that have changed. Never in a check: other builds link them
del /q Compiler\Shipped\native\*.o 2>nul
set "STRICT_STAGE=seed"
rem windows builds a release compiler: a long garbage collection warns instead of stopping
obj\SeedCompiler.exe build Compiler/Strict.strict . windows >obj\Seed.log 2>&1 || goto :build_failed
set "STRICT_STAGE="
del obj\SeedCompiler.exe
rem a seed from after the stages moved into obj writes its stage there, it runs from the root like an older seed's
if exist obj\strict.stageseed.exe move /y obj\strict.stageseed.exe strict.stageseed.exe >nul
if not exist strict.stageseed.exe echo strict.stageseed.exe not found
if not exist strict.stageseed.exe goto :build_failed
call :done "Built a first strict with the seed compiler"
set "STRICT_GPU=%GPU%"
rem the seed compiler is old and builds without GPU code, the new strict.exe builds itself fully
rem every cache is cold after the seed, the build may take longer than the usual limit
set "STRICT_DEADLINE=0"
rem a strict server would link over the running strict.exe instead of building strict.new.exe (bugs.md)
set "STRICT_SERVER=0"
rem one that an earlier build left would be told below as the new one
del /q strict.new.exe 2>nul
.\strict.stageseed.exe build Compiler/Strict.strict >obj\Seed.log 2>&1 || goto :build_failed
.\strict.stageseed.exe stop >nul 2>&1
rem stop returns before the server has ended, Windows refuses to delete a running executable
for /l %%N in (1,1,20) do if exist strict.stageseed.exe (del strict.stageseed.exe 2>nul & if exist strict.stageseed.exe ping -n 2 127.0.0.1 >nul)
if exist strict.stageseed.exe echo strict.stageseed.exe is still running, delete it when it has ended
if exist strict.new.exe echo The sources are not as pushed, so strict.exe stays. The new one is strict.new.exe, strict build full checks and installs it.
if not exist strict.exe echo strict.exe not found
if not exist strict.exe goto :build_failed
call :done "Built strict.exe with the first strict"
call :total "strict.exe built"
exit /b 0
:check_cached
cd ..
set "STRICT_GPU=0"
goto :check_run
:check
:check_run
robocopy . obj\output\SeedCheck *.strict *.mlir *.c *.cpp *.h *.flags *.metal *.js *.html *.cmd *.sh *.txt *.json *.csv *.xml /MIR /MAX:5000000 /XD .git .github .claude artifacts obj Release Tools /R:2 /W:1 /NFL /NDL /NJH /NJS /NP >nul
if errorlevel 8 goto :failed
if not exist obj\output\SeedCheck\obj mkdir obj\output\SeedCheck\obj
if exist obj\windows-link copy /y obj\windows-link obj\output\SeedCheck\obj\windows-link >nul
set "STRICT_STAGE=seedcheck"
set "STRICT_SERVER=0"
pushd obj\output\SeedCheck
if exist obj\strict.stageseedcheck.exe del obj\strict.stageseedcheck.exe
"%~dp0..\obj\SeedCheckCompiler.exe" build Compiler/Strict.strict . windows >"%~dp0..\obj\Seed.log" 2>&1
set "BUILT=%ERRORLEVEL%"
if not exist obj\strict.stageseedcheck.exe set "BUILT=1"
rem a folder without a pushed state wants the tests of a program: a strict of the seed has no table of the runtime to run them with
if not exist .git mkdir .git
set "STRICT_LATER=0"
if "%BUILT%"=="0" (
    obj\strict.stageseedcheck.exe build Examples/Sum.strict . >"%~dp0..\obj\Seed.log" 2>&1 || set "BUILT=1"
)
if exist obj\strict.stageseedcheck.exe del obj\strict.stageseedcheck.exe
popd
if not "%BUILT%"=="0" (
    if exist obj\SeedCheckCompiler.exe del obj\SeedCheckCompiler.exe
    goto :build_failed
)
call :done "Built a first strict with the seed compiler"
call :total "the seed builds the current sources"
exit /b 0
:build_failed
type obj\Seed.log
:failed
if exist obj\SeedCompiler.exe del obj\SeedCompiler.exe
call :done "Stopped"
call :total "the bootstrap failed"
exit /b 1

rem centiseconds since midnight from %TIME% (HH:MM:SS.cc or HH:MM:SS,cc), the 1 in front keeps 08 and 09 decimal
:clock
set "NOW=%TIME: =0%"
set /a "CENTI=((1%NOW:~0,2%-100)*3600+(1%NOW:~3,2%-100)*60+(1%NOW:~6,2%-100))*100+(1%NOW:~9,2%-100)"
exit /b 0
rem prints the time since the previous line with what %1 finished. The tenths told so far are kept, so the lines add up to the total
:done
call :clock
set /a "PASSED=CENTI-BEGUN"
if %PASSED% lss 0 set /a "PASSED+=8640000"
set /a "TENTHS=PASSED/10+STRICT_SPENT, ADDED=TENTHS-TOLD, TOLD=TENTHS"
call :shown %ADDED%
if not defined STRICT_PART echo %SECONDS%s: %~1
exit /b 0
:total
call :shown %TOLD%
if not defined STRICT_PART echo Total: %SECONDS%s, %~1
exit /b 0
rem %1 tenths of a second with one decimal, like 05.2
:shown
set /a "WHOLE=%1/10, TENTH=%1%%10"
set "SECONDS=%WHOLE%.%TENTH%"
if %WHOLE% lss 10 set "SECONDS=0%SECONDS%"
exit /b 0

:part_failed
for /l %%P in (0,1,8) do if not exist %WORK%.part%%P.ok type %WORK%.part%%P.log
exit /b 1
rem one part of step 3, started by the script itself with :part and the number
:part
set "PART=Bootstrap\%2.ll"
if "%2"=="0" set "PART=%WORK%.0.ll"
"%COMPILE_CLANG%" -c -x ir %PART% -o %WORK%.part%2.o -O1 -march=native -Wno-override-module %TARGET_FLAGS% >%WORK%.part%2.log 2>&1 && echo ok>%WORK%.part%2.ok
echo done>%WORK%.part%2.done
exit /b 0
