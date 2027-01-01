@echo off
rem Installs what strict needs on Windows: "Tools.cmd llvm" mlir-opt, mlir-translate, llvm-split and lld, "Tools.cmd clang" the ucrt64
rem clang, "Tools.cmd llvm clang" both. Bootstrap.cmd calls it, and strict itself has it inside (RuntimeFiles).
rem "Tools.cmd sdk", as administrator: LLVM, the Windows SDK and the C and C++ runtime for .pdb files and faster links, no Visual Studio.
rem Every download is compared with the SHA-256 beside its name before anything of it is started or unpacked
setlocal
set "REPO=https://repo.msys2.org/mingw/ucrt64/mingw-w64-ucrt-x86_64-"
set "ENDING=-any.pkg.tar.zst"
set "PACMAN=C:\msys64\usr\bin\pacman.exe"
set "FILES="
set "LLVM=C:\Program Files\LLVM\bin"
set "KITS=C:\Program Files (x86)\Windows Kits\10\Lib\10.0.26100.0\um\x64\kernel32.lib"
set "VERSION=14.44.35207"
set "RUNTIME=C:\Program Files\Microsoft Visual C++ Libraries\%VERSION%"
set "MICROSOFT=https://download.visualstudio.microsoft.com/download/pr"
rem a folder of its own for each run, %RANDOM% alone is the same for two that start in one second
set "TRIES=0"
:own_folder
set /a "TRIES+=1"
set "PACKAGES=%TEMP%\strict-packages-%RANDOM%-%TRIES%"
mkdir "%PACKAGES%" 2>nul && goto :own_ready
if %TRIES% lss 50 goto :own_folder
echo Could not create a folder in %TEMP%
exit /b 1
:own_ready
if /i "%~1"=="sdk" goto :sdk
if exist "%PACMAN%" goto :msys_ready
echo Installing MSYS2...
call :fetch https://github.com/msys2/msys2-installer/releases/download/2026-12-16/msys2-x86_64-20261216.exe 1d2718a8800fc9d4c8a366118d45ff522d642021b41b47874cdd62fe436886e1 || exit /b 1
"%FILE%" in --confirm-command --accept-messages --root C:/msys64
if errorlevel 1 goto :no_msys
set "FILES="
if not exist "%PACMAN%" goto :no_msys
:msys_ready
rem a new MSYS2 brings these lists along, but not the keys they are compared with: only a list that is proven shows that it is set up
C:\msys64\usr\bin\bash.exe -lc "cd /var/lib/pacman/sync && gpg --homedir /etc/pacman.d/gnupg --batch --verify ucrt64.db.sig ucrt64.db" >nul 2>&1 && goto :synced
echo Initializing the MSYS2 keyring...
C:\msys64\usr\bin\bash.exe -lc "pacman-key --init && pacman-key --populate msys2" || echo Warning: the keyring had issues, going on anyway. When the packages are refused below, run Tools.cmd again
rem the key program stays in the background, a program that reads the output of this one would wait for it forever
C:\msys64\usr\bin\bash.exe -lc "gpgconf --homedir /etc/pacman.d/gnupg --kill all" >nul 2>&1
"%PACMAN%" -Sy --noconfirm || (echo Failed to sync the package databases & exit /b 1)
:synced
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
rem clang and LLVM are of one version, pacman refuses a newer LLVM beside an older clang: then clang comes along
if exist "C:\msys64\var\lib\pacman\local\mingw-w64-ucrt-x86_64-clang-libs-*" if not exist "C:\msys64\var\lib\pacman\local\mingw-w64-ucrt-x86_64-clang-libs-23.1.3-1" goto :clang_too
:clang
if /i not "%~1"=="clang" if /i not "%~2"=="clang" goto :install
:clang_too
call :fetch headers-14.0.0.r861.g1ab7bf398-1 aff54af5d1a3a82e3e66cdd088f6696e6d5fa024f3ec3cab208d14aa2325ecad || exit /b 1
call :fetch crt-14.0.0.r861.g1ab7bf398-1 026474a40eeefa82fa05277bf737a476f4f1629260f8437974bedfb619b38008 || exit /b 1
call :fetch libwinpthread-14.0.0.r861.g1ab7bf398-1 4524960985a67245d4c7d2c6f4014e1bf329261edd8a254b7718360c5c779ded || exit /b 1
call :fetch winpthreads-14.0.0.r861.g1ab7bf398-1 4f4848b870a50bef0e27f1d9782784f4e4b1adf4ba64bbabf29fafc92c1f9ffc || exit /b 1
call :fetch compiler-rt-23.1.3-1 06a650ca488154835f058cd2b3d3e29ae5639b5528ee695250baaff30fb1a1e7 || exit /b 1
call :fetch clang-libs-23.1.3-1 567633117eddbdd302c65ebbc0d5f5604e6c769a4bda4ae44ea8024212a86de5 || exit /b 1
call :fetch clang-23.1.3-1 1b310ed85a13d9d210b95e0afbe664bec059a2c0cfc012c8ca990107f81dbea9 || exit /b 1
:install
if not defined FILES rd /s /q "%PACKAGES%" & echo Nothing to install: Tools.cmd llvm clang, or Tools.cmd sdk& exit /b 1
rem --noconfirm also says yes when a package replaces one of an older MSYS2 with another name (headers was headers-git), --ask 4 turns it into no
"%PACMAN%" -U --noconfirm --needed %FILES% && goto :installed
rem the lists of an older MSYS2 name packages that are no longer on the servers: new lists, once more
"%PACMAN%" -Sy --noconfirm && "%PACMAN%" -U --noconfirm --needed %FILES%
if errorlevel 1 goto :finished
:installed
rem pacman leaves the libraries of an older MSYS2 in place, then the new programs do not start: libxml2 had another file name.
rem Only in that case these are installed too, the computer may have newer ones that other programs need
set "STARTS=C:\msys64\ucrt64\bin\llvm-split.exe"
if not exist "%STARTS%" set "STARTS=C:\msys64\ucrt64\bin\clang.exe"
"%STARTS%" --version >nul 2>&1 && goto :finished
echo The libraries of this MSYS2 are too old for LLVM 23, installing newer ones...
set "FILES="
call :fetch libxml2-2.15.4-3 e774c85139c004ce9b4085474d6b3450526c718d2e8c555a87e47adc11f376b1 || exit /b 1
call :fetch zlib-1.4-4 4c26806eacae4ee27e93030f928bb941a98028a7d3c39d8cb7c898c654ddb4a5 || exit /b 1
call :fetch zstd-1.6.0-1 d3595d9ea9f2f8dc40c497c7386a4a666479833d9b46cc3a4ea8b70cf524e0e5 || exit /b 1
call :fetch libffi-3.8.3-1 b34142533d04a900377450afd19f634a520cb2bd22d44ab42bdd6de4c35191f5 || exit /b 1
call :fetch libiconv-1.19.1-1 8a45dc317a285a036bddd79e01505d67b79e44ff49fc3f6e7177a5ea98d098cf || exit /b 1
"%PACMAN%" -U --noconfirm --needed %FILES%
:finished
set "RESULT=%ERRORLEVEL%"
rd /s /q "%PACKAGES%"
if not "%RESULT%"=="0" echo pacman could not install the packages
exit /b %RESULT%

:sdk
fltmc >nul 2>&1 || (rd "%PACKAGES%" & echo Tools.cmd sdk installs for the whole computer, start it as administrator& exit /b 1)
if exist "%LLVM%\clang.exe" goto :llvm_ready
call :fetch https://github.com/llvm/llvm-project/releases/download/llvmorg-23.1.3/LLVM-23.1.3-win64.msi 5153f848ac87553118340f16f8d3cd4351d729bcba6e4785c6a4a9af29676de9 || exit /b 1
start /wait "" msiexec /i "%FILE%" /qn /norestart
if not exist "%LLVM%\clang.exe" goto :no_sdk
:llvm_ready
echo The license terms of Microsoft apply to the Windows SDK and to the runtime
if exist "%KITS%" goto :kits_ready
call :fetch https://download.microsoft.com/download/e/b/3/eb320eb1-b21e-4e6e-899e-d6aec552ecb0/KIT_BUNDLE_WINDOWSSDK_MEDIACREATION/winsdksetup.exe a8e6b6cc2dcec9fdd4c35553a4cbf288c9ce5e4761d7a2762f06a3a95f1e530d || exit /b 1
start /wait "" "%FILE%" /features OptionId.DesktopCPPx64 OptionId.SigningTools /quiet /norestart /ceip off
if not exist "%KITS%" goto :no_sdk
:kits_ready
call :fetch %MICROSOFT%/c610cd8c-801b-44b8-a80a-82cc382aeb43/852382a9aa73502b7849c1bcadfb603ba7175c4e8b60e6aba03c7de711d4ece5/Microsoft.VC.14.44.17.14.CRT.Headers.base.vsix 852382a9aa73502b7849c1bcadfb603ba7175c4e8b60e6aba03c7de711d4ece5 && call :unpack || exit /b 1
call :fetch %MICROSOFT%/67cf767c-5e71-47c2-a54a-cd5631e28942/f01f701a7bcd9587a340898c851424f6a52bb913a70c185ff0d5bf0288c5831a/Microsoft.VC.14.44.17.14.CRT.x64.Desktop.base.vsix f01f701a7bcd9587a340898c851424f6a52bb913a70c185ff0d5bf0288c5831a && call :unpack || exit /b 1
call :fetch %MICROSOFT%/67cf767c-5e71-47c2-a54a-cd5631e28942/9135b03c0df53c7a0aa9bef7230a1c2ff4263a0ee7baa7e419d034f484f6bb56/Microsoft.VC.14.44.17.14.CRT.x64.Store.base.vsix 9135b03c0df53c7a0aa9bef7230a1c2ff4263a0ee7baa7e419d034f484f6bb56 && call :unpack || exit /b 1
xcopy /e /i /y /q "%PACKAGES%\Contents\VC\Tools\MSVC\%VERSION%\include" "%RUNTIME%\include" >nul || goto :no_sdk
xcopy /i /y /q "%PACKAGES%\Contents\VC\Tools\MSVC\%VERSION%\lib\x64\*.*" "%RUNTIME%\lib\x64" >nul || goto :no_sdk
rem clang reads these beside itself for this target alone, so no program needs a variable or an option
> "%LLVM%\x86_64-pc-windows-msvc.cfg" echo -Xmicrosoft-visualc-tools-root "%RUNTIME:\=/%"
> "%LLVM%\x86_64-pc-windows-msvc-clang-cl.cfg" echo /vctoolsdir "%RUNTIME:\=/%"
rd /s /q "%PACKAGES%"
rem strict keeps how it links, now it looks again
if exist "%~dp0..\obj\windows-link" del "%~dp0..\obj\windows-link"
echo clang links Windows programs without Visual Studio now
exit /b 0

:no_sdk
rd /s /q "%PACKAGES%"
echo LLVM, the Windows SDK or the runtime was not installed
exit /b 1

:no_msys
rd /s /q "%PACKAGES%"
echo MSYS2 was not installed
exit /b 1

:unpack
"%SystemRoot%\System32\tar.exe" -xf "%FILE%" -C "%PACKAGES%" || (rd /s /q "%PACKAGES%" & echo Could not unpack %FILE%& exit /b 1)
exit /b 0

rem fetch name SHA-256, a name without https: is a package of MSYS2
:fetch
set "LINK=%~1"
if not "%LINK:~0,6%"=="https:" set "LINK=%REPO%%~1%ENDING%"
for %%I in ("%LINK%") do set "FILE=%PACKAGES%\%%~nxI"
echo Downloading %LINK%
curl.exe -fsSL -o "%FILE%" "%LINK%"
if errorlevel 1 rd /s /q "%PACKAGES%" & echo Could not download %LINK%& exit /b 1
certutil -hashfile "%FILE%" SHA256 | findstr /x /i "%~2" >nul
if errorlevel 1 goto :foreign
set "FILES=%FILES% "%FILE%""
exit /b 0
:foreign
rd /s /q "%PACKAGES%"
echo %LINK% is not the expected file, its SHA-256 is not %~2. It was deleted and nothing was installed.
exit /b 1
