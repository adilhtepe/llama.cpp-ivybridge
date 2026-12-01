# llama.cpp

> ## Ivy Bridge fork notes
>
> This is a fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), rebased onto upstream `master` of 2026-12-01 (commit `e5cd6e34b`), adapted for **AVX-only x86 CPUs** (AVX, F16C, SSE4.2; no AVX2, FMA or BMI), for example Xeon E5 v2 (Ivy Bridge-EP). The work is on the `ivybridge` branch. It is not an upstream contribution.
>
> ### What changed
> - **Matmul:** tiled `mul_mat` / `mul_mat_id` (including MoE experts) for `q4_0`, `q5_0`, `q8_0`, `iq4_nl` and `mxfp4`, using a 128-bit SSSE3 microtile. Enabled only when AVX2 is not available.
> - **Quantization and vector ops:** AVX `quantize_row_q8_K` (bit-exact with the reference), vectorized `rms_norm` sum of squares, 256-bit `vec_add_f32`, 256-bit `expf` / `silu` without FMA.
> - **`vec_dot`:** F16C block-scale conversion for `q4_0` / `q8_0`, tuned `q4_K` / `q6_K` kernels.
> - **Flash attention:** blocked KV loop, `q8_0` / `q4_0` K and V in the fast paths with AVX row dequantization in the CPU backend, a decode kernel that processes the query heads sharing one KV head together (grouped-query attention, AVX builds only), and tile-aligned work splitting in the prompt path.
> - **Threading:** atomic barrier under OpenMP with yield when oversubscribed, 128-byte padding of hot counters.
> - **Tests:** `test-tiled-mulmat` extended, new `test-quantize-q8-k`, `test-cpu-ops`, `test-vec-dot-q`, `test-flash-attn` (checked against a scalar double-precision reference), `test-barrier-stress`.
>
> ### Results
> These numbers were measured before the rebase, against upstream tag `b11574`, which the fork was based on at the time. They have not been repeated on a quiet machine since.
>
> Machine: 2x Xeon E5-2697 v2, DDR3-1600, 8x16 GB. Model: a community Q4_K_M GGUF of Qwen3-Coder-30B-A3B-Instruct (abliterated). Both binaries were built with the same flags (`-march=ivybridge`, AVX2/FMA/BMI2 off).
>
> **Speed** (`llama-bench -t 12 -p 128 -n 32 -d 0,4096 -r 3`, pinned to one NUMA node with local memory, page cache dropped before every run, upstream and fork run alternately three times each, median [min..max], tokens/s):
>
> | Test | upstream `b11574` | this fork | change |
> |---|---|---|---|
> | prompt, empty context | 48.00 [47.61..48.34] | 50.41 [50.21..50.76] | +5.0 % |
> | generation, empty context | 18.30 [18.22..18.32] | 18.52 [18.28..18.60] | +1.2 % (within noise) |
> | prompt, 4096 tokens deep | 19.26 [19.22..19.28] | 29.30 [29.10..29.31] | +52 % |
> | generation, 4096 tokens deep | 8.09 [8.08..8.12] | 12.36 [12.23..12.38] | +53 % |
>
> The gain is in long contexts. Generation on an empty context is not measurably faster.
>
> **Quality** (`llama-perplexity`, wikitext-2 test set, `-c 512 -fa on`, same weights and settings for both binaries):
>
> | Path | upstream `b11574` | this fork | std. error |
> |---|---|---|---|
> | prompt processing, 40 chunks | 8.6446 | 8.6427 | 0.258 |
> | one token at a time (`-b 1 -ub 1`), 8 chunks | 9.7359 | 9.7230 | 0.655 |
>
> The differences are far below the standard error. The one-token path is the one that exercises the grouped-query decode kernel. Results are not bit-identical to upstream (summation order and `expf` evaluation differ in a few kernels).
>
> **After the rebase** (2026-12-01, upstream `e5cd6e34b`; same machine and `llama-bench` settings, model Qwen3-30B-A3B abliterated Q4_K_S, upstream and fork run alternately three times each on a quiet NUMA node, median [min..max], tokens/s; the page cache was not dropped between runs):
>
> | Test | upstream `master` | this fork | change |
> |---|---|---|---|
> | prompt, empty context | 47.51 [47.16..47.65] | 50.93 [50.50..50.93] | +7.2 % |
> | generation, empty context | 17.97 [17.84..18.06] | 16.46 [16.31..16.50] | -8.4 % |
> | prompt, 4096 tokens deep | 19.88 [19.87..19.90] | 29.54 [29.44..29.61] | +48.6 % |
> | generation, 4096 tokens deep | 7.55 [7.51..7.67] | 12.94 [12.78..12.97] | +71.4 % |
>
> The slower generation at an empty context belongs to the 32-token run length of this benchmark, not to the token rate. With `-p 0 -n 8,32,128 -r 3`, two alternating invocations per binary (six runs each, ranges within 1 %): 8 tokens 17.64 (upstream) vs 18.25 (fork) t/s, 32 tokens 17.09 vs 16.38, 128 tokens 18.02 vs 19.00. Both binaries are slowest per token in the 32-token run and the fork more so; the reason is not established.
>
> ### Known limitations
> - Measured end to end on one machine and one model. The other changes (tiled matmul for the 32-element formats, `vec_dot` tuning, threading) are covered by correctness tests and micro-measurements, not by an end-to-end comparison.
> - The grouped decode kernel is only used on AVX builds and only when a KV head serves more than one query head; other targets and models keep the per-row kernel. It was not benchmarked on AVX2 or AVX-512 hardware.
> - A V row holding `inf` or `NaN` makes the grouped decode kernel redo that chunk with the per-row kernel, so results match upstream but that token is slower. Weights of real models are finite.
> - `test-backend-ops` skips the CPU backend unless it is selected with `-b CPU`; `test-backend-ops test -b CPU -o FLASH_ATTN_EXT` compares the kernels above with the reference implementation.
>
> ### Build
> ```sh
> cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
>   -DGGML_NATIVE=OFF -DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_F16C=ON \
>   -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_BMI2=OFF -DGGML_AVX512=OFF \
>   -DCMAKE_C_FLAGS="-march=ivybridge -mtune=ivybridge" \
>   -DCMAKE_CXX_FLAGS="-march=ivybridge -mtune=ivybridge"
> cmake --build build -j
> ```
> `GGML_AVX2`, `GGML_FMA` and `GGML_BMI2` default to ON when `GGML_NATIVE=OFF`, so they have to be switched off explicitly.

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [nothings/stb](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
