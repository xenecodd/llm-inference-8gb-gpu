# LLM inference on an 8 GB GPU

Running **Inkling 2 Mini** (a mixture-of-experts language model by Thinking Machines) on a normal gaming PC, and making it about three times as fast as the default setup.

| | Default llama.cpp | `UD-IQ2_XXS-q4att-loopf16` (fastest) | `Q2_K_XL-q4att-loopf16` (higher quality) |
|---|---|---|---|
| Model file size | original `UD-IQ2_XXS` | 7.65 GiB (8.21 GB) | 9.00 GiB (9.67 GB) |
| Writing speed (decode, `temp 0` bench, short prompt) | 20.4 tokens/s | **63.5 tokens/s** (cache 1536 MiB), 60.6-62.4 (cache 1300 MiB, desktop-safe) | **57.6-58.9 tokens/s** (cache 512-768 MiB) |
| Writing speed with 43-45K tokens of context | - | **47.1-47.5 tokens/s** (44-45K) | **45.7 tokens/s** (43.4K) |
| Reading speed (prompt) | 274 tokens/s* | **747 tokens/s** | **700-720 tokens/s** |
| Context length | 48K | **48K** (up to 64K) | **48K** |
| Free system RAM (16 GB PC) | ~1.5 GB (`mmap`) | **~6.9 GB** (`--load-mode none`) | not measured |
| Quality (perplexity, lower is better)** | 7.8846 | 8.0370 | **7.8549** |

\* The prompt number on the left is from my setup one day earlier, not from default llama.cpp.
\*\* Perplexity measures how surprised the model is by a known text. Each number uses 16 chunks of 512 tokens; the standard error is about +/-0.33. The two right columns were measured on the `b13075` build with a 4-bit KV cache and flash attention, and without tail-skip (tail-skip adds +0.021).

Hardware: RTX 4060 (8 GB VRAM), Ryzen 5 5600X (6 cores), 16 GB RAM, Windows 11.

## The problem

The smallest usable version of the model (Unsloth's `UD-IQ2_XXS`, 2-bit) is 8.5 GB. The GPU has 8 GB, and Windows itself uses about 1 GB of it. So the model cannot fit on the GPU. Part of it has to stay in normal RAM and run on the CPU.

If anything spills past the GPU's real memory, Windows quietly moves it into "shared" memory over PCIe. When that happens, speed drops from ~45 to ~10 tokens/s. Most of this project is about using every MB of the GPU without crossing that line.

## What made it faster

1. **Put the right experts on the GPU.** In Inkling, layers 6-17 run three times for every token (a "looped" design). Their experts are three times more valuable on the GPU than the others. Putting exactly those on the GPU, and the rest on the CPU, took decode from 20 to ~27 tokens/s.
2. **Faster CPU code.** The experts left on the CPU are in 1-bit and 2-bit formats (`IQ1_S`, `IQ2_S`). I rewrote their AVX2 dot-product kernels: `IQ1_S` went from 11 to 18 GB/s and `IQ2_S` from 25 to 34 GB/s. Both give the same results as the original (checked with `test-backend-ops`).
3. **Fused GPU kernels.** Profiling with Nsight showed ~7,500 tiny GPU kernels per token. I merged Inkling's small repeated operations (`clip`, `convolve`, `mix`) into single CUDA kernels. Later, Unsloth shipped similar fusions in their build, so the current setup uses theirs.
4. **An expert cache in spare VRAM.** A few experts get used much more than others (the top 25% take 48-84% of uses). A cache of 1300-1536 MiB keeps the popular CPU-side experts on the GPU (77-78% hit rate on real agent traffic).
5. **Smaller attention and loop weights.** Attention tensors went from 8-bit (`Q8_0`) to 4-bit (`Q4_K`) and loop tensors from 32-bit to 16-bit. This saved ~264 MB total, which went straight into the expert cache and cut dense attention read time by ~1.1 ms/token (`+3.2 tokens/s`, perplexity +1% within standard error).
6. **4-bit KV cache + newer build + bigger batches.** Unsloth's `b12722` build with flash attention and a 4-bit KV cache freed ~1 GB of VRAM and ~2 GB of RAM. Processing the prompt in chunks of 1024 instead of 256 made prompt reading 2.7x faster.
7. **`--load-mode none` instead of `mmap` on 16 GB RAM.** With `mmap`, Windows kept ~7.55 GB of the model file in RAM (including the 4.2 GB already on the GPU), leaving only 1.5 GB free and causing cold paging. `--load-mode none` keeps only the 3.5 GB of CPU experts in RAM, automatically allocates them as pinned `CUDA_Host` DMA memory, and leaves ~6-7 GB of RAM free.
8. **Unsloth's `b13075-mix` build plus three upstream fixes.** Inkling has small "loop controller" blocks that mix information between the three passes of a looped layer. Unsloth's `b13075-mix` still built them the old way, so none of them used the fast fused GPU kernel. I copied upstream llama.cpp's newer `control()` graph and its PRs `#33925`, `#34098` and `#33726` (the last one fuses the relative-position bias, `rel_bias`, into one kernel). The fused kernel also accepted only 32-bit weights, while my model stores them in 16-bit, so I made it accept `F16` too. Result: **52.5 -> 63.5 tokens/s (+21.1%)**, 40 MiB less VRAM, and perplexity 8.0370 vs 8.0316 before (no measurable quality loss).
9. **Skipping weak experts (MoE tail-skip).** Each token picks 8 experts per layer, and the last ones often get a tiny share of the output. With `LLAMA_MOE_TAIL_SKIP_THRESH=0.10` and `LLAMA_MOE_TAIL_SKIP_KEEP=5`, experts ranked 6th to 8th are skipped while writing if their routing weight is 0.10 or less. Skipped experts are not computed and not loaded into the cache. Result: **+4.5% decode speed**, perplexity +0.021.
10. **A higher-quality file that still fits: `Q2_K_XL-q4att-loopf16`.** ISTA-DASLab's `Inkling-2-Mini-GSQ-RCO-Q2_K_XL` has better perplexity than Unsloth's file, but it is bigger. I slimmed it the same way as in step 5: the 144 `loop_*_ctrl_*` tensors went from `F32` to `F16`, the 24 `attn_rel` tensors from `BF16` to `Q4_K`, and the 41 attention tensors stored above `Q4_K` went down to `Q4_K`. This saved 118.7 MiB. Perplexity is **7.8549** (vs 8.0370 for `UD-IQ2_XXS`), at **57.6-58.9 tokens/s**.
11. **A thinking budget for coding agents.** With `--reasoning-budget 2048` (or `3072`), the server closes the model's thinking block after that many tokens. Without it, one agent turn spent 13,378 tokens thinking. If you do not use a reasoning budget, `-bs` (sampling on the GPU) adds 0.5-1% decode speed; llama.cpp turns `-bs` off when a reasoning budget is set.

## What did not work

Measuring the failures was half the work. These were tried and dropped:

- **Speculative decoding with a small draft model (DSpark).** It was 25% faster on predictable text like code edits. On real agent work (free-form text, other languages) the draft was right less than 64% of the time, and then it was slower than no draft at all. Checking draft tokens is expensive when experts run on the CPU.
- **Running the loop 2 times instead of 3.** 23% faster, but perplexity got 4.6x worse and generated code broke.
- **Sharing the KV cache between loop passes.** Saved 250-500 MB of VRAM, but perplexity got 12% worse.
- **ik_llama.cpp.** Same speed as my own build, not faster.
- **Cutting drafts at a confidence threshold.** The math predicted +8-15%. The real gain was within noise.
- **Custom MoE cache eviction policies.** Simulated against 6K real agent tokens: stock `ClassLRU` (`hl=128`, `cpu-share 0.95`) already hits 77-78% (total miss cost only 2.0 ms/token), beating static oracle, admission gates, and other half-lives.
- **Manual `cudaHostRegister` pinning.** Unnecessary with `--load-mode none` because `llama.cpp` already allocates the CPU expert buffer in pinned `CUDA_Host` memory.
- **Batched `Q4_K` MMVQ fusion for attention projections.** Regressed 50.2 -> 46.2 tokens/s: `b12722` already caches quantized `src1` (`q8_1`) across projections, and stock `mul_mat_vec_q` inside CUDA graphs is already faster on Ada (`sm_89`).
- **Strata (`strata-inkling` 0.1.71).** 20.1-24.6 tokens/s decode and 269-276 tokens/s prompt reading, so 2.1-2.6x slower. On a 16 GB PC it turns off its dynamic hot-expert placement.
- **Reading CPU-side experts over PCIe from the GPU (zero-copy).** This PC's GPU link is PCIe 3.0 x8 (~6.4 GB/s). One expert takes ~320 us over that link, but only 70-90 us on the CPU, so it is 3-5x slower.
- **Delaying a GPU-to-CPU sync (`host_read_pending`).** It made decode 2.5% slower and prompt reading 4.5% slower on Windows (WDDM driver).
- **`GGML_CUDA_GRAPH_OPT=1` and `OMP_WAIT_POLICY=ACTIVE`.** The first never triggers on Inkling 2. The second changed speed only within noise.
- **ISTA-DASLab's `Inkling-2-Mini-GSQ-RCO-IQ3_S` (3.50 bits per weight, 11.43 GB).** Better perplexity (7.45-7.53), but even after slimming it by 179.5 MiB it reached only about 38.7-40.5 tokens/s on 8 GB of VRAM. `Q2_K_XL-q4att-loopf16` gives a better balance of speed and quality.
- **An attention-only LoRA trained for the pi agent (`Inkling-2-Mini-pi-lora-F16`).** It cut tokens and time per task by ~20%, but cost 119 MiB of VRAM and 10-12% decode speed. On a complex new 3D app, the code quality was a bit lower than the base model with low thinking.

## Does it still work as an agent?

Yes. I tested it as a coding agent with [pi](https://github.com/badlogic/pi-mono) on 5 tasks graded by hidden tests: bug fixing, a calculator, data processing, a logic puzzle, and building a small web app. The 2-bit model passed 37/37 tests on the first four tasks and 15/15 checks on the app. It also built a 5-file tower defense game with A* pathfinding at 57K tokens of context; all 13 tests passed.

On the `b13075` build (`UD-IQ2_XXS-q4att-loopf16`, 1300 MiB cache), pi 1.6.0 got a cache simulator (`cache_sim.py`) with 4 bugs that also had to run faster. The agent fixed all 4 bugs and made it 26.6x faster (3,516.6 -> 132.1 ms), passing 10/10 hidden checks. It wrote at 50.66 tokens/s on average, and at 48.2-49.0 tokens/s with 33K tokens of context. In a separate test with 44-45K tokens of context, the model answered a question that needed 3 linked facts from different parts of the text exactly right.

## Run it yourself

1. Download one model file from [Hugging Face](https://huggingface.co/xenecode/llm-inference-8gb-gpu):
   - `Inkling-2-Mini-UD-IQ2_XXS-q4att-loopf16.gguf` (8.21 GB): the fastest.
   - `Inkling-2-Mini-GSQ-RCO-Q2_K_XL-q4att-loopf16.gguf` (9.67 GB): higher quality, a little slower (57.6-58.9 vs 60.6-63.5 tokens/s).
2. Download Unsloth's llama.cpp source (`b13075-mix-55ce265`) from [unslothai/llama.cpp](https://github.com/unslothai/llama.cpp).
3. Build it: `build.cmd C:\path\to\llama.cpp`. This applies `b13075-8gb-opt.patch` and builds with CUDA. It needs Visual Studio 2022 Build Tools and CUDA 12.8. The default CUDA architecture is `89` (RTX 40 series). For an RTX 30 series card, run `build.cmd C:\path\to\llama.cpp 86`; for an RTX 20 series card, use `75`.
4. Start the server: `run-server.cmd C:\path\to\llama-server.exe C:\path\to\model.gguf [cache MiB]`. Then open http://127.0.0.1:8080.
   - For `UD-IQ2_XXS-q4att-loopf16`, the default cache of 1300 MiB is right (up to 1536 on an idle desktop).
   - For `Q2_K_XL-q4att-loopf16`, pass `576` (512-576 is safe; up to 768 on an idle desktop).
   - For coding agents, add `--reasoning-budget 2048` to the command in `run-server.cmd`.

If Task Manager shows "shared GPU memory" growing, lower the cache size. Even a 64 MiB spill cut decode speed by 11-15% and prompt reading by about 3.5x here. With more free VRAM you can raise it.

On Windows, make the page file large (16 GB worked here). Windows reserves system memory for every GB placed on the GPU, and model loading fails without it.

## Files

- `b13075-8gb-opt.patch` - all my changes to Unsloth's `b13075-mix-55ce265` source: the faster CPU kernels for the 1-bit and 2-bit expert formats, the synced loop controller with `F16` weights, the upstream `rel_bias` fusion, MoE tail-skip, the matching `test-backend-ops` tests, and a `llama-quantize` fix that lets `COPY` mode change only the tensors named with `--tensor-type`
- `build.cmd` - applies the patch and builds llama.cpp
- `run-server.cmd` - starts the server with the tuned settings

## License

MIT for the code in this repository. The model is Apache-2.0 (Thinking Machines). llama.cpp is MIT.
