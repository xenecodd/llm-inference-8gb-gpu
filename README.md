# LLM inference on an 8 GB GPU

Running **Inkling 2 Mini** (a mixture-of-experts language model by Thinking Machines) on a normal gaming PC, and making it more than twice as fast as the default setup.

| | Default llama.cpp | This project |
|---|---|---|
| Writing speed (decode, `temp 0` bench) | 20.4 tokens/s | **51.6 tokens/s** |
| Writing speed (decode, live ~4K ctx, `temp 0.6`) | — | **44-45 tokens/s** |
| Writing speed (decode, live ~40K ctx, `temp 0.6`) | — | **38.6 tokens/s** |
| Reading speed (prompt) | 274 tokens/s* | **734 tokens/s** |
| Context length | 48K | **48K** (up to 64K) |
| Free system RAM (16 GB PC) | ~1.5 GB (`mmap`) | **~6.9 GB** (`--load-mode none`) |
| Quality (perplexity, lower is better) | 7.8846 (Q8 att) | 7.9617 (`q6att`) / 8.0457 (`q4att`)** |

\* The prompt number on the left is from my setup one day earlier, not from default llama.cpp.
\*\* `q6att` vs `q4att` measured on `b12722` with `q4_0` KV cache and flash attention (`-fa on`, 16 chunks, context 512, SE `+/- 0.33`).

Hardware: RTX 4060 (8 GB VRAM), Ryzen 5 5600X (6 cores), 16 GB RAM, Windows 11.

## The problem

The smallest usable version of the model (Unsloth's `UD-IQ2_XXS`, 2-bit) is 8.5 GB. The GPU has 8 GB, and Windows itself uses about 1 GB of it. So the model cannot fit on the GPU. Part of it has to stay in normal RAM and run on the CPU.

If anything spills past the GPU's real memory, Windows quietly moves it into "shared" memory over PCIe. When that happens, speed drops from ~45 to ~10 tokens/s. Most of this project is about using every MB of the GPU without crossing that line.

## What made it faster

1. **Put the right experts on the GPU.** In Inkling, layers 6-17 run three times for every token (a "looped" design). Their experts are three times more valuable on the GPU than the others. Putting exactly those on the GPU, and the rest on the CPU, took decode from 20 to ~27 tokens/s.
2. **Faster CPU code.** The experts left on the CPU are in 1-bit and 2-bit formats (`IQ1_S`, `IQ2_S`). I rewrote their AVX2 dot-product kernels: `IQ1_S` went from 11 to 18 GB/s and `IQ2_S` from 25 to 34 GB/s. Both give the same results as the original (checked with `test-backend-ops`).
3. **Fused GPU kernels.** Profiling with Nsight showed ~7,500 tiny GPU kernels per token. I merged Inkling's small repeated operations (`clip`, `convolve`, `mix`) into single CUDA kernels. Later, Unsloth shipped similar fusions in their build, so the current setup uses theirs.
4. **An expert cache in spare VRAM.** A few experts get used much more than others (the top 25% take 48-84% of uses). A **1.5 GB** (`1536 MiB`) cache keeps the popular CPU-side experts on the GPU (77-78% hit rate on real agent traffic).
5. **Smaller attention and loop weights.** Attention tensors went from 8-bit (`Q8_0`) to 4-bit (`Q4_K`) and loop tensors from 32-bit to 16-bit. This saved ~264 MB total, which went straight into the expert cache and cut dense attention read time by ~1.1 ms/token (`+3.2 tokens/s`, perplexity +1% within standard error).
6. **4-bit KV cache + newer build + bigger batches.** Unsloth's `b12722` build with flash attention and a 4-bit KV cache freed ~1 GB of VRAM and ~2 GB of RAM. Processing the prompt in chunks of 1024 instead of 256 made prompt reading 2.7x faster.
7. **`--load-mode none` instead of `mmap` on 16 GB RAM.** With `mmap`, Windows kept ~7.55 GB of the model file in RAM (including the 4.2 GB already on the GPU), leaving only 1.5 GB free and causing cold paging. `--load-mode none` keeps only the 3.5 GB of CPU experts in RAM, automatically allocates them as pinned `CUDA_Host` DMA memory, and leaves ~6-7 GB of RAM free.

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

## Does it still work as an agent?

Yes. I tested it as a coding agent with [pi](https://github.com/badlogic/pi-mono) on 5 tasks graded by hidden tests: bug fixing, a calculator, data processing, a logic puzzle, and building a small web app. The 2-bit model passed 37/37 tests on the first four tasks and 15/15 checks on the app. It also built a 5-file tower defense game with A* pathfinding at 57K tokens of context; all 13 tests passed.

## Run it yourself

1. Download the model file (8.3 GB) from [Hugging Face](https://huggingface.co/xenecode/llm-inference-8gb-gpu).
2. Download Unsloth's llama.cpp source (`b12722-mix-f1c70ea`) from [unslothai/llama.cpp](https://github.com/unslothai/llama.cpp).
3. Build it: `build.cmd C:\path\to\llama.cpp`. This applies the CPU kernel patch and builds with CUDA. It needs Visual Studio 2022 Build Tools and CUDA 12.8.
4. Start the server: `run-server.cmd C:\path\to\llama-server.exe C:\path\to\model.gguf`. Then open http://127.0.0.1:8080.

If Task Manager shows "shared GPU memory" growing past ~250 MB, lower `--moe-cache-mib` in `run-server.cmd`. With more free VRAM you can raise it.

On Windows, make the page file large (16 GB worked here). Windows reserves system memory for every GB placed on the GPU, and model loading fails without it.

## Files

- `iq1s-iq2s-avx2.patch` - my faster CPU kernels for the 1-bit and 2-bit expert formats
- `build.cmd` - applies the patch and builds llama.cpp
- `run-server.cmd` - starts the server with the tuned settings

## License

MIT for the code in this repository. The model is Apache-2.0 (Thinking Machines). llama.cpp is MIT.
