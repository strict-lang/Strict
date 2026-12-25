@echo off
rem Installs what strict needs on Windows: "Tools.cmd llvm" mlir-opt, mlir-translate, llvm-split and lld, "Tools.cmd clang" the ucrt64
rem clang, "Tools.cmd llvm clang" both. Bootstrap.cmd calls it, and strict itself has it inside (RuntimeFiles).
rem Every package is compared with the SHA-256 beside its name before pacman unpacks anything of it. winget compares the installer of
rem MSYS2 in the same way with the sum that belongs to its version
setlocal
set "REPO=https://repo.msys2.org/mingw/ucrt64/mingw-w64-ucrt-x86_64-"
set "ENDING=-any.pkg.tar.zst"
set "PACMAN=C:\msys64\usr\bin\pacman.exe"
set "PACKAGES=%TEMP%\strict-packages-%RANDOM%"
set "FILES="
if exist "%PACMAN%" goto :msys_ready
echo Installing MSYS2...
winget install -e --id MSYS2.MSYS2 --version 20261216 --accept-package-agreements --accept-source-agreements
if errorlevel 1 goto :no_msys
if not exist "%PACMAN%" goto :no_msys
:msys_ready
if exist "C:\msys64\var\lib\pacman\sync\ucrt64.db" goto :synced
echo Initializing the MSYS2 keyring...
C:\msys64\usr\bin\bash.exe -lc "pacman-key --init && pacman-key --populate msys2" || echo Warning: the keyring had issues, going on anyway
"%PACMAN%" -Sy --noconfirm || (echo Failed to sync the package databases & exit /b 1)
:synced
mkdir "%PACKAGES%" 2>nul
if /i not "%~1"=="llvm" if /i not "%~2"=="llvm" goto :clang
call :fetch libgcc-16.2.0-6 80b2497f019977dd9528b1abc8621b1328a0115ab1f724047ccbb56bf323f11d || exit /b 1
call :fetch libstdc++-16.2.0-6 33c5e58a85a538cf843a8672991cce591f0231d66da3b66a57629712d64be17f || exit /b 1
call :fetch libatomic-16.2.0-6 792f6e8b08a83b17be44c9b881a753f1bb0ecd82480f16bbd49ec4786a659cf9 || exit /b 1
call :fetch libgomp-16.2.0-6 809b95086d8d3ba145e041bb36d5756b4407d1d97c0524ef731d3b94548faa69 || exit /b 1
call :fetch libquadmath-16.2.0-6 7b553c0b6dd9cf2f676c0c6812aa359495940dbdd7347f47be1dbd75d29cd611 || exit /b 1
call :fetch cc-libs-16.2.0-6 d8fff9e62443168bcda8ce746697243519c4f090ea607357ce94feac0bd10a50 || exit /b 1
call :fetch gcc-libs-16.2.0-6 20b4df1cc16e5c5d38d6510b4fb586a96922b7817d455c0d30c3c1257a88cc9c || exit /b 1
call :fetch gcc-16.2.0-6 0290e91f5a9a8a3699bcea6221a899403bb9bd5d6f7dbd98c883d74e2ef36338 || exit /b 1
call :fetch mlir-23.1.3-1 f2cdae8f64e903fbfe8afb26b695e574777950ac18a665b463be742e9473a8af || exit /b 1
call :fetch llvm-23.1.3-1 d23bf19409cbafe837b9ef04b29943e81955eda2842e866ac0c77ef3126be569 || exit /b 1
call :fetch llvm-libs-23.1.3-1 38336a3f9f5e02634624e84ab34adf4108eedf922aaec9a9315f388aed19e77b || exit /b 1
call :fetch llvm-tools-23.1.3-1 3ce1f9de391777ffe275312f396353a91b545021884feedf155b75a0478a15ae || exit /b 1
call :fetch lld-23.1.3-1 88dd5b3cd86dbda5ea956a51f49066447123ac3b07526bc6becfe91b79189b8c || exit /b 1
:clang
if /i not "%~1"=="clang" if /i not "%~2"=="clang" goto :install
call :fetch compiler-rt-23.1.3-1 06a650ca488154835f058cd2b3d3e29ae5639b5528ee695250baaff30fb1a1e7 || exit /b 1
call :fetch clang-libs-23.1.3-1 567633117eddbdd302c65ebbc0d5f5604e6c769a4bda4ae44ea8024212a86de5 || exit /b 1
call :fetch clang-23.1.3-1 1b310ed85a13d9d210b95e0afbe664bec059a2c0cfc012c8ca990107f81dbea9 || exit /b 1
:install
if not defined FILES rd "%PACKAGES%" & echo Nothing to install: Tools.cmd llvm clang& exit /b 1
"%PACMAN%" -U --noconfirm --needed %FILES%
set "RESULT=%ERRORLEVEL%"
rd /s /q "%PACKAGES%"
if not "%RESULT%"=="0" echo pacman could not install the packages
exit /b %RESULT%

:no_msys
echo MSYS2 was not installed
exit /b 1

rem fetch name SHA-256
:fetch
set "FILE=%PACKAGES%\%~1%ENDING%"
echo Downloading %~1
curl.exe -fsSL -o "%FILE%" "%REPO%%~1%ENDING%"
if errorlevel 1 echo Could not download %REPO%%~1%ENDING%& exit /b 1
certutil -hashfile "%FILE%" SHA256 | findstr /x /i "%~2" >nul
if errorlevel 1 goto :foreign
set "FILES=%FILES% "%FILE%""
exit /b 0
:foreign
rd /s /q "%PACKAGES%"
echo %REPO%%~1%ENDING% is not the expected file, its SHA-256 is not %~2. It was deleted and nothing was installed.
exit /b 1
