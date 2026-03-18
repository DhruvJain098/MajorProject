# Monitor GPU Training Progress
# Run this to watch training in real-time

Write-Host "=== GPU Training Monitor ===" -ForegroundColor Cyan
Write-Host "Press Ctrl+C to stop monitoring`n" -ForegroundColor Yellow

while ($true) {
    Clear-Host
    Write-Host "=== TRAINING PROGRESS ===" -ForegroundColor Cyan
    Write-Host "Time: $(Get-Date -Format 'HH:mm:ss')" -ForegroundColor Green
    Write-Host ""
    
    $lastLines = Get-Content training_gpu.log -Tail 15 -ErrorAction SilentlyContinue
    if ($lastLines) {
        $lastLines | ForEach-Object {
            if ($_ -match "memory allocation") {
                Write-Host $_ -ForegroundColor Red
            } elseif ($_ -match "loss|Loss|LOSS") {
                Write-Host $_ -ForegroundColor Yellow
            } elseif ($_ -match "Epoch|epoch") {
                Write-Host $_ -ForegroundColor Green
            } else {
                Write-Host $_
            }
        }
    }
    
    Write-Host ""
    Write-Host "GPU Info:" -ForegroundColor Cyan
    python -c "import torch; print(f'GPU: {torch.cuda.get_device_name(0)}'); print(f'Memory: {torch.cuda.memory_allocated(0)/1e9:.2f}GB / {torch.cuda.get_device_properties(0).total_memory/1e9:.2f}GB')" 2>/dev/null
    
    Write-Host ""
    Write-Host "Refresh in 30 seconds... (Ctrl+C to stop)" -ForegroundColor Gray
    Start-Sleep -Seconds 30
}
