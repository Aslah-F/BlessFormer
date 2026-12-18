<#
.SYNOPSIS
    Download Lichess games chronologically (earliest month first) until a size target is reached.

.DESCRIPTION
    Pulls the official file list from database.lichess.org, sorts it oldest-to-newest and
    downloads the monthly PGN archives (.pgn.zst) until the downloaded total reaches the
    target size. Every archive is verified against the official SHA-256 checksum list;
    partial downloads are resumed when possible. Safe to re-run: already-downloaded months
    are re-verified and skipped, and the target is measured against everything on disk.

.EXAMPLE
    .\scripts\download_lichess.ps1
    .\scripts\download_lichess.ps1 -TargetMiB 512 -OutDir .\data\lichess
#>
param(
    [string]$OutDir = (Join-Path $PSScriptRoot "..\data\lichess"),
    [string]$Variant = "standard",
    [double]$TargetMiB = 1024
)

$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$OutDir = (Resolve-Path $OutDir).Path
$logPath = Join-Path $OutDir "download.log"

function Log([string]$Message) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Message
    Write-Host $line
    Add-Content -Path $logPath -Value $line
}

function Get-CachedText([string]$Url, [string]$Path) {
    if (-not (Test-Path $Path) -or (Get-Item $Path).Length -eq 0) {
        Log "Fetching $Url"
        Invoke-WebRequest -Uri $Url -UseBasicParsing -OutFile $Path
    }
}

function Get-Checksums([string]$Path) {
    $hashes = @{}
    Get-Content -Path $Path | Where-Object { $_ -match '\S' } | ForEach-Object {
        $parts = $_ -split '\s+', 2
        if ($parts.Count -eq 2) { $hashes[$parts[1].Trim()] = $parts[0].Trim().ToLowerInvariant() }
    }
    return $hashes
}

function Get-Sha256([string]$Path) {
    (Get-FileHash -Path $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

$listUrl = "https://database.lichess.org/$Variant/list.txt"
$listPath = Join-Path $OutDir "list_$Variant.txt"
Get-CachedText $listUrl $listPath

$sumsUrl = "https://database.lichess.org/$Variant/sha256sums.txt"
$sumsPath = Join-Path $OutDir "sha256sums_$Variant.txt"
Get-CachedText $sumsUrl $sumsPath
$hashes = Get-Checksums $sumsPath

$urls = Get-Content -Path $listPath |
    Where-Object { $_ -match '\S' } |
    ForEach-Object { $_.Trim() } |
    Sort-Object { if ($_ -match '(\d{4}-\d{2})') { $Matches[1] } else { "" } }

$targetBytes = $TargetMiB * 1MB

# Verify what is already on disk; drop anything that is corrupt or incomplete.
$existing = @(Get-ChildItem -Path $OutDir -Filter "lichess_db_${Variant}_rated_*.pgn.zst" -File -ErrorAction SilentlyContinue)
$valid = @()
foreach ($f in $existing) {
    $expected = $hashes[$f.Name]
    if (-not $expected) { $valid += $f; continue }
    if ((Get-Sha256 $f.FullName) -eq $expected) {
        $valid += $f
    } else {
        Log "Checksum mismatch on existing $($f.Name); removing it"
        Remove-Item -Force -Path $f.FullName
    }
}
$total = ($valid | Measure-Object -Property Length -Sum).Sum
if (-not $total) { $total = 0 }
Log ("Starting: {0} file(s) verified on disk, {1:N1} MiB of {2:N0} MiB target" -f $valid.Count, ($total / 1MB), $TargetMiB)

foreach ($url in $urls) {
    if ($total -ge $targetBytes) { break }

    $name = Split-Path -Leaf $url
    $dest = Join-Path $OutDir $name
    if (Test-Path $dest) { continue }

    $part = "$dest.part"
    Log "Downloading $name"
    $downloaded = $false
    for ($attempt = 1; $attempt -le 2 -and -not $downloaded; $attempt++) {
        if (Test-Path $part) {
            # Resume an interrupted download from where it stopped.
            curl.exe -L --fail --retry 3 --retry-delay 5 --silent --show-error -C - -o $part $url
        } else {
            curl.exe -L --fail --retry 3 --retry-delay 5 --silent --show-error -o $part $url
        }
        if ($LASTEXITCODE -eq 0) {
            $downloaded = $true
        } elseif (($LASTEXITCODE -eq 33 -or $LASTEXITCODE -eq 22) -and (Test-Path $part)) {
            # Server rejected the resume range (e.g. the partial file was already complete).
            Log "Resume rejected for $name; restarting from scratch"
            Remove-Item -Force -Path $part
        } else {
            Log "ERROR: curl failed for $url (exit $LASTEXITCODE)"
            throw "curl failed for $url (exit $LASTEXITCODE)"
        }
    }
    if (-not $downloaded) {
        Log "ERROR: could not download $name"
        throw "could not download $name"
    }

    $expected = $hashes[$name]
    if ($expected) {
        $actual = Get-Sha256 $part
        if ($actual -ne $expected) {
            Remove-Item -Force -Path $part
            Log "ERROR: checksum mismatch for $name (expected $expected, got $actual)"
            throw "checksum mismatch for $name"
        }
    }

    Move-Item -Force -Path $part -Destination $dest
    $total += (Get-Item $dest).Length
    Log ("Done {0} -- cumulative {1:N1} MiB" -f $name, ($total / 1MB))
}

$files = @(Get-ChildItem -Path $OutDir -Filter "lichess_db_${Variant}_rated_*.pgn.zst" -File)
$sum = ($files | Measure-Object -Property Length -Sum).Sum
Log ("Finished: {0} file(s), {1:N1} MiB total" -f $files.Count, ($sum / 1MB))
$files | Sort-Object Name |
    Select-Object Name, @{ n = 'MiB'; e = { [math]::Round($_.Length / 1MB, 1) } } |
    Format-Table -AutoSize |
    Out-String |
    Add-Content $logPath
