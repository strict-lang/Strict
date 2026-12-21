[CmdletBinding(PositionalBinding = $false)]
param(
	[Parameter(Mandatory = $true)][string]$OutBase,
	[int]$TimeoutSeconds = 120,
	[string]$Stats = "",
	[string]$Options = "",
	[Parameter(Mandatory = $true, ValueFromRemainingArguments = $true)][string[]]$TargetArgs
)

$nsys = "C:\Program Files\NVIDIA Corporation\Nsight Systems 2024.6.2\target-windows-x64\nsys.exe"
if (-not (Test-Path $nsys)) { throw "nsys not found: $nsys" }

$dir = Split-Path -Parent $OutBase
if ($dir -and -not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }

$tempBefore = @(Get-ChildItem $env:TEMP -Filter "nsys-report-*" -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName })
$trackedPids = New-Object System.Collections.Generic.HashSet[int]

function Collect-Descendants([int]$rootPid) {
	$all = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue
	$queue = New-Object System.Collections.Generic.Queue[int]
	$queue.Enqueue($rootPid)
	while ($queue.Count -gt 0) {
		$cur = $queue.Dequeue()
		[void]$trackedPids.Add($cur)
		foreach ($p in $all) {
			if ($p.ParentProcessId -eq $cur -and -not $trackedPids.Contains([int]$p.ProcessId)) {
				$queue.Enqueue([int]$p.ProcessId)
			}
		}
	}
}

$exe = (Get-Command $TargetArgs[0] -ErrorAction Stop).Source
$cmdArgs = if ($TargetArgs.Length -gt 1) { $TargetArgs[1..($TargetArgs.Length - 1)] } else { @() }
$quoted = ($cmdArgs | ForEach-Object { if ($_ -match '\s') { "`"$_`"" } else { $_ } }) -join " "
$nsysArgs = "profile --force-overwrite=true $Options -o `"$OutBase`" `"$exe`" $quoted".Trim()

$proc = $null
try {
	$proc = Start-Process -FilePath $nsys -ArgumentList $nsysArgs -PassThru -NoNewWindow
	[void]$trackedPids.Add($proc.Id)
	$deadline = (Get-Date).AddSeconds($TimeoutSeconds)
	while (-not $proc.HasExited) {
		Collect-Descendants $proc.Id
		if ((Get-Date) -gt $deadline) {
			throw "nsys profile timed out after $TimeoutSeconds s"
		}
		Start-Sleep -Milliseconds 200
	}
	Collect-Descendants $proc.Id
	$rep = "$OutBase.nsys-rep"
	if ($Stats -ne "" -and (Test-Path $rep)) {
		& $nsys stats --report $Stats --force-export=true $rep
	}
	exit $proc.ExitCode
} finally {
	if ($proc) { Collect-Descendants $proc.Id }
	foreach ($pidToStop in $trackedPids) {
		$p = Get-Process -Id $pidToStop -ErrorAction SilentlyContinue
		if ($p -and ($p.ProcessName -in @("nsys", "QdstrmImporter"))) {
			& taskkill /PID $pidToStop /T /F 2>&1 | Out-Null
		}
	}
	$tempAfter = @(Get-ChildItem $env:TEMP -Filter "nsys-report-*" -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName })
	foreach ($f in $tempAfter) {
		if ($f -notin $tempBefore) {
			Remove-Item -LiteralPath $f -Force -ErrorAction SilentlyContinue
		}
	}
	foreach ($ext in @(".qdstrm")) {
		$q = "$OutBase$ext"
		if (Test-Path $q) { Remove-Item -LiteralPath $q -Force -ErrorAction SilentlyContinue }
	}
}
