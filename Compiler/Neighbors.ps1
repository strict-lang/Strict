# Tries a strict candidate on the repositories beside Strict before an install on AiServer. Started by hand, never by strict itself.
# It only reports: it changes, restores and installs nothing.
# powershell -File Compiler/Neighbors.ps1 obj/strict.stage9.exe [-Commit 607ee6634] [DeltaEngine Ben ...]
# An exe in obj reads the types of this folder as they are now. With -Commit it runs beside a copy of that commit in
# obj/Library/next, so open edits and later commits of others do not count.
param([Parameter(Mandatory, Position = 0)][string]$Candidate, [string]$Commit, [Parameter(ValueFromRemainingArguments)][string[]]$Repositories)
$strict = Split-Path $PSScriptRoot
$exe = (Resolve-Path $Candidate).Path
if ($Commit) {
	$next = Join-Path $strict 'obj/Library/next'
	if (Test-Path "$next/Strict/strict.exe") { & "$next/Strict/strict.exe" stop | Out-Null }
	if (Test-Path $next) { Remove-Item -Recurse -Force $next -ErrorAction Stop }
	New-Item -ItemType Directory -Force "$next/Strict" | Out-Null
	git -C $strict archive --format=tar -o "$next/files.tar" $Commit
	if ($LASTEXITCODE -ne 0) { exit 1 }
	& "$env:SystemRoot/System32/tar.exe" -xf "$next/files.tar" -C "$next/Strict"
	if ($LASTEXITCODE -ne 0) { exit 1 }
	Copy-Item $exe "$next/Strict/strict.exe" -ErrorAction Stop
	$exe = "$next/Strict/strict.exe"
}
if (-not $Repositories) { $Repositories = 'DeltaEngine', 'Ben', 'Solver', 'StrictComfy', 'BenServer', 'DeltaEngineServer' }
$logs = Join-Path $strict 'obj/output/Neighbors'
New-Item -ItemType Directory -Force $logs | Out-Null
$env:STRICT_GATE = '1'
$env:STRICT_ALL_TESTS = '1'
$env:STRICT_DEADLINE = '0'
$env:STRICT_SERVER = '0'
$env:STRICT_GPU = '0'
$running = foreach ($name in $Repositories) {
	$folder = Join-Path (Split-Path $strict) $name
	if (-not (Test-Path "$folder/*.strict")) { continue }
	$start = @{ FilePath = $exe; ArgumentList = 'check .'; WorkingDirectory = $folder; NoNewWindow = $true; PassThru = $true
		RedirectStandardOutput = "$logs/$name.txt"; RedirectStandardError = "$logs/$name.err.txt" }
	$before = git -C $folder status --porcelain -uall | Out-String
	$process = Start-Process @start
	$process.PriorityClass = 'BelowNormal'
	$null = $process.Handle
	[pscustomobject]@{ Name = $name; Folder = $folder; Before = $before; Process = $process }
}
if (-not $running) { "No repository found beside $strict"; exit 1 }
$failed = 0
foreach ($one in $running) {
	$one.Process.WaitForExit()
	$seconds = [int]($one.Process.ExitTime - $one.Process.StartTime).TotalSeconds
	$issues = Select-String -Path "$logs/$($one.Name).txt" -Pattern 'Validation issues' | Select-Object -Last 1
	"$($one.Name): exit $($one.Process.ExitCode), $seconds s, $($issues.Line) ($logs/$($one.Name).txt)"
	if ((git -C $one.Folder status --porcelain -uall | Out-String) -ne $one.Before) { "$($one.Name): its files changed meanwhile" }
	if ($one.Process.ExitCode -ne 0) { $failed++ }
}
$engine = Join-Path (Split-Path $strict) 'DeltaEngine'
if ($Repositories -contains 'DeltaEngine' -and (Test-Path $engine)) {
	foreach ($command in 'check Frameworks/WindowPlacement.strict', 'build Games/LogoApp windows') {
		$log = "$logs/DeltaEngine.$($command.Split(' ')[0]).txt"
		$start = @{ FilePath = $exe; ArgumentList = $command; WorkingDirectory = $engine; NoNewWindow = $true; PassThru = $true
			RedirectStandardOutput = $log; RedirectStandardError = "$log.err" }
		$process = Start-Process @start
		$null = $process.Handle
		$process.WaitForExit()
		"DeltaEngine $($command): exit $($process.ExitCode), $(Get-Content $log -Tail 1) ($log)"
		if ($process.ExitCode -ne 0) { $failed++ }
	}
}
"$failed of $(@($running).Count) repositories and the release of a game failed"
exit $failed
