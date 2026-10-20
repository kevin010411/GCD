# 多案例 CAM 啟動腳本：只設定參數並呼叫 Python，驗證與進度由 Python 負責。
# 執行方式：pwsh -File experiments/run_multilayer.ps1
# 多 cfg：& ./experiments/run_multilayer.ps1 -ModelConfig @('config/model/unetcnx_legacy_ui.py', 'config/model/another_model.py')
[CmdletBinding()]
param(
    # 依序執行各 cfg；路徑可使用絕對路徑，或相對於 GCD 專案根目錄的路徑。
    [Alias('ModelConfigs')]
    [ValidateNotNullOrEmpty()]
    [string[]]$ModelConfig = @(
        # 'config/model/nn_unetr_legacy_ui.py'
        'config/model/unet_irc_legacy_ui.py'
        'config/model/wisnet_legacy_ui.py'
        # 'config/model/swin_unetr_legacy_ui.py'
        # 'config/model/unetcnx_legacy_ui.py'
    ),
    # 每個案例填入唯一 Id 與影像 Image；取消註解或新增一列即可加入資料。
    [object[]]$Cases = @(
        @{ Id = 'patient0061'; Image = 'data/chgh/patient0061.nii.gz' }
        @{ Id = 'patient0062'; Image = 'data/chgh/patient0062.nii.gz' }
        @{ Id = 'patient0063'; Image = 'data/chgh/patient0063.nii.gz' }
        @{ Id = 'patient0064'; Image = 'data/chgh/patient0064.nii.gz' }
        @{ Id = 'patient0065'; Image = 'data/chgh/patient0065.nii.gz' }
        @{ Id = 'patient0066'; Image = 'data/chgh/patient0066.nii.gz' }
        @{ Id = 'patient0067'; Image = 'data/chgh/patient0067.nii.gz' }
        @{ Id = 'patient0068'; Image = 'data/chgh/patient0068.nii.gz' }
        @{ Id = 'patient0069'; Image = 'data/chgh/patient0069.nii.gz' }
        @{ Id = 'patient0070'; Image = 'data/chgh/patient0070.nii.gz' }
        #@{ Id = 'patient0042'; Image = 'data/mwhs/patient0042.nii.gz' }
    ),
    [int]$ClassId = 1,
    # 留空時，由 Python 依案例數及 cfg 檔名決定輸出目錄。
    [string]$OutputRoot = '',
    # 所有 cfg 共用此層名稱清單，必須與每個所選模型一致。
    [string[]]$LayerNames = @(
        'encoder4',
        # 'encoder1', 'encoder2', 'encoder3',
        # 'encoder4','decoder4',
        # 'decoder3', 'decoder2', 'decoder1'
        'decoder5', 'decoder4',
        'out_block'
    ),
    # XResCAM 在 GCD 中使用 hirescam 作為方法名稱。
    [string[]]$Methods = @('gradcam', 'hirescam','scorecam'),
    # [string[]]$Methods = @('gradcam', 'hirescam', 'scorecam'),
    [int]$ScoreBatchSize = 1,
    [string]$Device = 'cuda',
    [switch]$DryRun
)

# UNet3D 範例：ModelConfig 改為 config/model/unet_3d_legacy_ui.py，
# LayerNames 改為 @('encoder1', 'encoder2', 'encoder3',
#                  'decoder3', 'decoder2', 'decoder1'),

Set-Location (Split-Path -Parent $PSScriptRoot)
$CliArgs = @(
    'run', '--no-sync', '--cache-dir', '.uv-cache',
    'python', '-X', 'utf8', '-u', '-m', 'experiments.benchmark',
    '--heatmap-only', #這個args控制是否要同步產生predict
     '--export-nifti', '--layers'
) + $LayerNames + @('--methods') + $Methods + @(
    '--class-id', "$ClassId", '--score-batch-size', "$ScoreBatchSize",
    '--device', $Device
)
foreach ($Case in $Cases) {
    $CliArgs += @('--case', [string]$Case.Id, [string]$Case.Image)
}
if ($OutputRoot) { $CliArgs += @('--output', $OutputRoot) }
if ($DryRun) { $CliArgs += '--dry-run' }
foreach ($Config in $ModelConfig) {
    Write-Host "Running model config: $Config"
    & uv @CliArgs --model-config $Config
    # 任一 cfg 失敗即停止，原樣傳回 Python 的結束碼。
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
exit 0
