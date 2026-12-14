$o = Get-CimInstance Win32_OperatingSystem
$g = (Get-Counter '\GPU Adapter Memory(*)\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples | Where-Object { $_.CookedValue -gt 0 } | ForEach-Object { '{0:n2}' -f ($_.CookedValue/1GB) }
'WinFree={0:n1} GiB  WinTotal={1:n1} GiB  PagefileUsed={2:n1} GiB  GPUsharedUsage(GiB)={3}' -f ($o.FreePhysicalMemory/1MB), ($o.TotalVisibleMemorySize/1MB), (((Get-CimInstance Win32_PageFileUsage).CurrentUsage | Measure-Object -Sum).Sum/1024), ($g -join ',')
