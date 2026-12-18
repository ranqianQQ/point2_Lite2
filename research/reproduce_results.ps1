# Regenerate the comparison from the recorded ten-split JSON files.
$ErrorActionPreference = "Stop"
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $runs = @(
        "exp_results/20261217_204851_045506/chameleon.json"
        "exp_results/20261218_094944_806918/chameleon.json"
        "exp_results/20261218_095315_092802/chameleon.json"
        "exp_results/20261218_100324_213356/chameleon.json"
        "exp_results/20261218_100833_264570/chameleon.json"
        "exp_results/20261217_204851_045506/actor.json"
        "exp_results/20261218_094944_806918/actor.json"
        "exp_results/20261218_095824_999063/actor.json"
        "exp_results/20261218_141343_860725/actor.json"
        "exp_results/20261218_141719_250582/actor.json"
        "exp_results/20261218_141707_267680/chameleon.json"
        "exp_results/20261218_141707_267680/actor.json"
        "exp_results/20261218_142356_188250/chameleon.json"
        "exp_results/20261218_142356_188250/actor.json"
        "exp_results/20261218_142833_965788/chameleon.json"
        "exp_results/20261218_142833_965788/actor.json"
        "exp_results/20261218_143449_950795/chameleon.json"
        "exp_results/20261218_143449_950795/actor.json"
    )
    python -B summarize_extensions.py @runs --probe exp_results/20261218_142201_982679/role_probe.json --output research/results.md
    if ($LASTEXITCODE -ne 0) { throw "Results did not pass the pairing checks." }
} finally {
    Pop-Location
}
