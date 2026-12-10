@echo off
rem Starts llama-server with the settings measured on an RTX 4060 8 GB (b13075 build with b13075-8gb-opt.patch):
rem   UD-IQ2_XXS-q4att-loopf16:      60.6-62.4 tok/s with a 1300 MiB cache (63.5 tok/s with 1536 MiB on an idle desktop, temp 0 bench)
rem   GSQ-RCO-Q2_K_XL-q4att-loopf16: 57.6-58.9 tok/s with a 512-768 MiB cache (higher quality, bigger file)
rem Usage: run-server.cmd <path to llama-server.exe> <path to the .gguf model> [MoE cache in MiB, default 1300]
rem Then open http://127.0.0.1:8080 in a browser, or point any OpenAI-compatible client at it.
setlocal
if "%~2"=="" ( echo Usage: run-server.cmd ^<llama-server.exe^> ^<model.gguf^> [MoE cache MiB, default 1300] & exit /b 1 )
set MOE_CACHE=%~3
if "%MOE_CACHE%"=="" set MOE_CACHE=1300
rem MoE tail-skip (from the patch): while writing, each token uses 8 experts per layer. Experts ranked 6th to 8th whose
rem routing weight is 0.10 or less are skipped. Measured: +4.5% decode speed, perplexity +0.021. Set THRESH to 0 to turn it off.
set LLAMA_MOE_TAIL_SKIP_THRESH=0.10
set LLAMA_MOE_TAIL_SKIP_KEEP=5
rem -ot: experts of layers 0-5 and 18-23 stay in RAM (CPU). Layers 6-17 run 3 times per token, so their experts go to the GPU.
rem --moe-cache-mib: spare VRAM that holds the most used CPU-side experts. Pick it by model:
rem   UD-IQ2_XXS-q4att-loopf16:      1300 (up to 1536 on an idle desktop)
rem   GSQ-RCO-Q2_K_XL-q4att-loopf16: 512 to 576 (up to 768 on an idle desktop); the bigger file leaves less spare VRAM
rem   Lower it if Task Manager shows "shared GPU memory" growing: a spill of only 64 MiB cut decode by 11-15% and prompt reading about 3.5x.
rem --load-mode none: avoids Windows mmap RAM bloat and keeps CPU experts in pinned CUDA_Host memory.
rem --cache-ram 2048: keeps up to 2 GB of past prompts in RAM for reuse (the 8 GB default ran out of memory on a 16 GB PC).
rem For coding agents, add --reasoning-budget 2048: it closes the thinking block after 2048 tokens and stops long
rem overthinking loops. Without a reasoning budget, -bs (sampling on the GPU) adds 0.5-1% decode speed.
rem --parallel 1: single slot avoids extra multi-sequence compute buffers on an 8 GB GPU.
"%~1" -m "%~2" --jinja --host 127.0.0.1 --port 8080 --parallel 1 ^
  -ngl 99 --fit off -ot "blk\.([0-5]|1[8-9]|2[0-3])\.ffn_.*_exps\.=CPU" ^
  --ctx-size 49152 -ctk q4_0 -ctv q4_0 -fa on -ub 1024 ^
  --moe-cache-mib %MOE_CACHE% --moe-cache-cpu-share 0.95 --load-mode none ^
  --cache-ram 2048 --temp 0.6 --repeat-penalty 1.05
