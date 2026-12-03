param([ValidateSet('binary','multiclass','regression','survival')][string]$Task='binary',[switch]$DryRun,[switch]$Resume)
$arguments=@('-m','cft.cli','benchmark','--config',"configs/benchmarks/$Task.yaml")
if($DryRun){$arguments+='--dry-run'}
if($Resume){$arguments+='--skip-existing'}
& python @arguments
exit $LASTEXITCODE
