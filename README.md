# Kolibri-1 on one DGX Spark (GB10, 128 GB): what you get

![Kolibri-1 on one DGX Spark](kolibri-1-one-spark.png)


Field numbers from a single DGX Spark (Gigabyte AI TOP ATOM, GB10, 128 GB unified memory), measured 3 Oct 2026 the
day the weights landed. Nothing tuned beyond what is written here.

## Setup

- Checkpoint: `Aleph-Alpha/Kolibri-1` as shipped (FP8 weights, 78.9 GB download).
- Engine: vLLM (an aarch64/sm_121 build from main, `0.1.dev20073+g8e685d198`, torch 2.13.0+cu130, CUDA 13.0) plus
  Aleph Alpha's plugin `aleph-alpha-inference==1.0.0`, installed with `pip install --no-deps` because the plugin pins
  vLLM 0.29.x and this build reports a dev version. It registers `Kolibri1ForCausalLM` and works as is.
- Host: DGX OS, kernel 7.0.0-1019-nvidia, driver 580.178.04.
- Serve command:

```
vllm serve Aleph-Alpha/Kolibri-1 --max-model-len 262144 --kv-cache-dtype auto \
  --gpu-memory-utilization 0.90 --reasoning-parser kolibri1 --tool-call-parser kolibri1 \
  --enable-auto-tool-choice --enable-prefix-caching --max-num-seqs 4
```

  Differences from the model card's command: the KV cache is kept at BF16 (`auto`) instead of FP8, and the window is
  the native 262,144. Sampling as the card recommends: temperature 1.0, top_p 0.97, top_k 128.

## Load and memory

| | |
|---|---|
| weights loaded | 73.55 GiB, 590 s on first start (cold page cache; NVMe) |
| KV cache at BF16 | 1,695,686 tokens of capacity, i.e. 6.47 concurrent requests at the full 262,144 window |
| unified memory in use, idle, model loaded | 117 GB of 128 (vLLM takes 90% by design) |
| idle power | 13 W |

The BF16 cache is cheap on this model because only 10 of the 50 layers attend over the full window; the other 40
use a 513-token sliding window. 4 KV heads x 128 dim x 2 x 2 bytes x 10 layers is about 20 KB per token.

## Speed, one request at a time (thinking off, 256-token replies)

| prompt tokens | time to first token | prefill | decode |
|---|---|---|---|
| 56 | 0.06 s | - | 50.1 tok/s |
| 4,919 | 1.36 s | 3,609 tok/s | 47.9 tok/s |
| 19,785 | 4.29 s | 4,615 tok/s | 45.1 tok/s |
| 78,993 | 23.6 s | 3,342 tok/s | 36.6 tok/s |
| 158,077 | 50.9 s | 3,104 tok/s | 29.2 tok/s |

With `reasoning_effort: low` on the short prompt: first token 0.14 s, decode 48.9 tok/s over a 512-token reply.
Prefix caching works as expected: a repeated prefix skips its prefill.

## Four requests at once (short prompts, 256-token replies)

Each stream decoded at 31.9 to 32.6 tok/s; aggregate 111.6 tok/s. Time to first token 0.5 s each.

## Notes

- The plugin's reasoning parser handled the first thought of a turn; in a multi-step tool loop the follow-up turn's
  thought arrived as literal `<think>...</think>` text in `content`. A harness that runs tool loops should catch that.
- Without a presence penalty the model repeated earlier turns in a long conversation; `presence_penalty 0.6` and
  `repetition_penalty 1.05` stopped it.
- First load is slow because of the cold page cache; a second start after the files are cached is quicker.

## Reproduce

Pre-download `Aleph-Alpha/Kolibri-1` into `$HF_CACHE` (default `~/.cache/huggingface`), or run `HF_HUB_OFFLINE=0 ./serve_kolibri.sh` on first start so vLLM can fetch the checkpoint.

`bench.ts` (Deno) runs the table above against a server: `deno run -A bench.ts http://HOST:8001/v1/chat/completions`. It uses a synthetic prompt, so the prefix-cache does not skew the first-token times.

## License & Credits

- Scripts and benchmark write-up in this repository are licensed under the [MIT License](LICENSE).
- Model weights: [`Aleph-Alpha/Kolibri-1`](https://huggingface.co/Aleph-Alpha/Kolibri-1) and `aleph-alpha-inference` plugin by Aleph Alpha (subject to their respective upstream licenses).
- Serving engine: [vLLM](https://github.com/vllm-project/vllm) (Apache-2.0).
