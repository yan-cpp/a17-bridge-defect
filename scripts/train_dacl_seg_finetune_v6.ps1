param(
    [string]$Model = "weights/a17_seg_v2_frozen.pt",
    [string]$Data = "data/processed/a17_combined/dataset.yaml",
    [int]$Epochs = 20,
    [int]$Imgsz = 1024,
    [int]$Batch = 2,
    [string]$Name = "dacl_seg_finetune_v6_long"
)
$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$env:PYTHONPATH = Join-Path $ProjectRoot "src"
$Python = if (Test-Path (Join-Path $ProjectRoot ".venv\Scripts\python.exe")) {
    Join-Path $ProjectRoot ".venv\Scripts\python.exe"
} else {
    "C:\Program Files\Python313\python.exe"
}
Push-Location $ProjectRoot
try {
    & $Python -m a17.train.train_yolo `
        --model $Model `
        --data $Data `
        --task segment `
        --epochs $Epochs `
        --imgsz $Imgsz `
        --batch $Batch `
        --device 0 `
        --name $Name `
        --project outputs/train `
        --optimizer AdamW `
        --lr0 0.000015 `
        --lrf 0.05 `
        --cos-lr `
        --close-mosaic 0 `
        --mosaic 0.0 `
        --mixup 0.0 `
        --copy-paste 0.0 `
        --warmup-epochs 1 `
        --warmup-bias-lr 0.0 `
        --warmup-momentum 0.8 `
        --momentum 0.937 `
        --weight-decay 0.0005 `
        --workers 8 `
        --patience 8 `
        --save-period 2
} finally {
    Pop-Location
}
