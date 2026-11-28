@echo off
rem Starts llama-server with the settings that gave 51.6 tok/s (temp 0 bench) / ~44-45 tok/s (live 4K ctx) / 38.6 tok/s (40K ctx) on an RTX 4060 8 GB.
rem Usage: run-server.cmd <path to llama-server.exe> <path to the .gguf model>
rem Then open http://127.0.0.1:8080 in a browser, or point any OpenAI-compatible client at it.
if "%~2"=="" ( echo Usage: run-server.cmd ^<llama-server.exe^> ^<model.gguf^> & exit /b 1 )
rem -ot: experts of layers 0-5 and 18-23 stay in RAM (CPU). Layers 6-17 run 3 times per token, so they go to the GPU.
rem --moe-cache-mib: spare VRAM that holds the most used CPU-side experts. Lower it if Task Manager shows
rem "shared GPU memory" growing past ~250 MB.
rem --load-mode none: avoids Windows mmap RAM bloat and keeps CPU experts in pinned CUDA_Host memory.
"%~1" -m "%~2" --jinja --host 127.0.0.1 --port 8080 ^
  -ngl 99 --fit off -ot "blk\.([0-5]|1[8-9]|2[0-3])\.ffn_.*_exps\.=CPU" ^
  --ctx-size 49152 -ctk q4_0 -ctv q4_0 -fa on -ub 1024 ^
  --moe-cache-mib 1536 --moe-cache-cpu-share 0.95 --load-mode none ^
  --cache-ram 0 --temp 0.6 --repeat-penalty 1.05
