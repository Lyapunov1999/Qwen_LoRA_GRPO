$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$figures = Join-Path $PSScriptRoot 'figures'
New-Item -ItemType Directory -Force -Path $figures | Out-Null

function Read-Artifact([string] $Path) {
    Import-Csv -LiteralPath (Join-Path $root $Path) -Encoding UTF8
}

function Index-Rows($Rows) {
    $index = @{}
    foreach ($row in $Rows) {
        if ($index.ContainsKey($row.id)) { throw "Duplicate ID $($row.id)" }
        $index.Add($row.id, $row)
    }
    $index
}

function Read-Final([string] $Completion) {
    $lines = $Completion -split '\r\n|[\r\n]'
    $last = $lines.Count - 1
    while ($last -ge 0 -and [string]::IsNullOrWhiteSpace($lines[$last])) { $last-- }
    if ($last -lt 0) { return }
    for ($i = 0; $i -lt $last; $i++) {
        if ($lines[$i].TrimStart().StartsWith('FINAL:', [StringComparison]::Ordinal)) { return }
    }
    $match = [regex]::Match($lines[$last], '\AFINAL: ([+-]?[0-9]+)\z')
    if ($match.Success) { [System.Numerics.BigInteger]::Parse($match.Groups[1].Value) }
}

function Score([string] $Path, $Gold, [int] $Expected) {
    $seen = @{}
    $count = @{ easy = 0; medium = 0; hard = 0 }
    $correct = @{ easy = 0; medium = 0; hard = 0 }
    foreach ($row in (Read-Artifact $Path)) {
        $reference = $Gold[$row.id]
        if ($seen.ContainsKey($row.id) -or -not $reference -or
            $reference.expression -cne $row.expression -or $reference.difficulty -cne $row.difficulty -or
            $reference.answer -cne $row.answer) { throw "Gold/ID mismatch: $Path / $($row.id)" }
        $parsed = Read-Final $row.completion
        $isCorrect = $null -ne $parsed -and $parsed -eq [System.Numerics.BigInteger]::Parse($reference.answer)
        if ($isCorrect -ne ($row.correct -eq 'True')) { throw "Correctness mismatch: $Path / $($row.id)" }
        $seen.Add($row.id, $isCorrect)
        $count[$row.difficulty]++
        if ($isCorrect) { $correct[$row.difficulty]++ }
    }
    if ($count.easy -ne $Expected -or $count.medium -ne $Expected -or $count.hard -ne $Expected) {
        throw "Unexpected stratum sizes: $Path"
    }
    [pscustomobject]@{
        Easy = $correct.easy; Medium = $correct.medium; Hard = $correct.hard
        Total = $correct.easy + $correct.medium + $correct.hard; ById = $seen
    }
}

function Compare-Paired($Before, $After) {
    $gains = 0
    $losses = 0
    foreach ($id in $Before.ById.Keys) {
        if (-not $After.ById.ContainsKey($id)) { throw "Unmatched paired ID: $id" }
        if ($Before.ById[$id] -eq $After.ById[$id]) { continue }
        if ($After.ById[$id]) { $gains++ } else { $losses++ }
    }
    [pscustomobject]@{Gains = $gains; Losses = $losses}
}

function Format-Percent([int] $Numerator, [int] $Denominator) {
    (100.0 * $Numerator / $Denominator).ToString('0.0000', [cultureinfo]::InvariantCulture)
}

$validation = Index-Rows (Read-Artifact 'data/validation.csv')
$training = Index-Rows (Read-Artifact 'data/train.csv')
$fixed = [ordered]@{
    '1/base' = 'base/validation'
    '1/cold-qv' = 'baseline/validation'
    '1/cold-qkvo' = 'grpo_rank4_attention/validation'
    '1/sft' = 'sft/validation'
    '1/warm-start' = 'sft_grpo/validation_sft'
    '1/warm-grpo' = 'sft_grpo/validation'
    '2/e5-sft' = 'improve/full_sft_attention/validation'
    '2/e5-grpo42' = 'improve/grpo_full/validation'
    '2/e5-grpo123' = 'improve/grpo_full_repeat/validation'
    '2/e3-sft' = 'improve/grpo_full_epoch3/validation_sft'
    '2/e3-grpo42' = 'improve/grpo_full_epoch3/validation'
}
foreach ($seed in 42, 123, 777) {
    $fixed["3/sft$seed"] = "round3/formal_sft_s$seed/validation"
    $fixed[('3/grpo{0}-240' -f $seed)] = "round3/formal_grpo_s$seed/validation"
    $fixed[('3/grpo{0}-120' -f $seed)] = "round3/formal_grpo_s$seed/grpo/checkpoint_evaluations/step_120"
    $fixed["4/sft$seed"] = "round4/formal_sft_mixed_s$seed/validation"
    $fixed["4/grpo$seed"] = "round4/formal_grpo_binary_s$seed/validation"
}
$formal = @{}
$fixed.GetEnumerator() | ForEach-Object {
    $path = "outputs/$($_.Value)/predictions.csv"
    $result = Score $path $validation 100
    $formal.Add($_.Key, $result)
    [pscustomobject]@{
        Checkpoint = $_.Key; Total = $result.Total; Easy = $result.Easy
        Medium = $result.Medium; Hard = $result.Hard; Source = $path
    }
} | Export-Csv -NoTypeInformation -Encoding UTF8 -LiteralPath (Join-Path $figures 'formal-counts.csv')
foreach ($seed in 42, 123, 777) {
    foreach ($round in 3, 4) {
        $after = "$round/grpo$seed"
        if ($round -eq 3) { $after += '-240' }
        $paired = Compare-Paired $formal["$round/sft$seed"] $formal[$after]
        Write-Output "$after, gains $($paired.Gains), losses $($paired.Losses)"
    }
}

$arms = [ordered]@{
    'B' = 'final'; 'C' = 'steps'; 'D' = 'simplify'; 'E' = 'natural'
    'F' = 'decompose'; 'G' = 'mixed'; 'H' = 'subproblems'; 'I' = 'steps_order'
}
$dev = @{}
$ablation = @('arm overall hard')
foreach ($arm in $arms.GetEnumerator()) {
    $path = "outputs/round4/sft_$($arm.Value)_s42_dev/sft/checkpoint_evaluations/step_315/predictions.csv"
    $result = Score $path $training 40
    $dev.Add($arm.Key, $result)
    $ablation += "$($arm.Key) $(Format-Percent $result.Total 120) $(Format-Percent $result.Hard 40)"
}
$ablation | Set-Content -Encoding ASCII -LiteralPath (Join-Path $figures 'supervision.dat')
$paired = Compare-Paired $dev['B'] $dev['G']
Write-Output "Development B to G, gains $($paired.Gains), losses $($paired.Losses)"

$ood = @('arm numeric structural')
$models = [ordered]@{
    'Answer' = 'prompt_matched_final_e3'; 'Prior-GRPO' = 'eligible_grpo'
    'Steps' = 'steps_s210'; 'Mixed' = 'mixed_e3'
}
$numeric = Read-Artifact 'outputs/round4/diagnostics/altered_number_battery/summary/perturbation_contrasts.csv'
$structural = Read-Artifact 'outputs/round4/diagnostics/operator_shift_battery/summary/perturbation_contrasts.csv'
foreach ($model in $models.GetEnumerator()) {
    $a = $numeric | Where-Object { $_.model -eq $model.Value -and $_.contrast -eq 'fresh_combination' -and $_.shape -eq 'all' }
    $b = $structural | Where-Object { $_.model -eq $model.Value -and $_.contrast -eq 'operator_shift' -and $_.shape -eq 'all' }
    if (@($a).Count -ne 1 -or @($b).Count -ne 1 -or $a.examples -ne '47' -or $b.examples -ne '24') {
        throw "Missing aggregate perturbation contrast for $($model.Value)"
    }
    $ood += "$($model.Key) $(Format-Percent $a.altered_correct 47) $(Format-Percent $b.altered_correct 24)"
}
$ood | Set-Content -Encoding ASCII -LiteralPath (Join-Path $figures 'perturbations.dat')
