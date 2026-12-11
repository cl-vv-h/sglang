# GLM-5.3-Flash same-page sparse attention DMA archive

This directory records the Ascend 950DT candidate used for the batch-128 GLM-5.3-Flash SFA A/B. The branch starts at SGLang commit `7b45c744300d009291840da94a548e95303474b0`, followed by the tested D=5 decode baseline and the optional provider dispatch.

The provider dispatch selects the custom CANN package for BSND target verify with five queries per request, eight local query heads, a head dimension of 512, 2,051 sparse indices, and no model RoPE. The CANN change combines ascending same-page KV runs of up to 16 rows. It preserves the native pair order, GM staging, QK and PV accumulation, and the existing fallback for other index patterns and partial tiles.

## Build and enable

Use CANN 9.2.0 and a clean [ops-transformer checkout at `91de0d9959ab57be7fcbef8b0592d16c242c5955`](https://github.com/hicann/ops-transformer/tree/91de0d9959ab57be7fcbef8b0592d16c242c5955). With `SGLANG_ROOT` set to this branch's checkout, run the following commands in the CANN source tree.

```bash
git apply "$SGLANG_ROOT/benchmark/ascend_sfa_dma_archive/ascend950-d5-coalesced-dma.patch"
bash build.sh --pkg --soc=ascend950 --ops=sparse_flash_attention --vendor_name=glm53sfa -j8

(
  cd torch_extension
  TORCH_EXTENSION_OPS=sparse_flash_attention TORCH_EXTENSION_VENDOR=glm53sfa \
    python3 setup.py bdist_wheel
)
```

Install the matching wheel in the SGLang serving environment. Set `ASCEND_CUSTOM_OPP_PATH` to the packaged `glm53sfa_transformer` vendor directory and prepend its `op_api/lib` to `LD_LIBRARY_PATH`. Use separate OPP and CANN compile cache paths when comparing the two packages.

```bash
export SGLANG_NPU_DSA_VERIFY_BSND=1
export SGLANG_NPU_SHARDED_GREEDY_VERIFY=1
export SGLANG_NPU_DSA_COALESCED_DMA=1
```

The custom provider is opt-in. The controlled A/B used the same SGLang provider path and `sparse_mode=3` on both arms, with unmodified and patched CANN builds selected separately.

## Archived validation

| Measurement | Original CANN | Coalesced DMA |
| --- | ---: | ---: |
| Isolated fixed-input SFA graph replay | 1.538 ms | 1.027 ms |
| TP8 pure decode P50 TPOT, 512 requests | 21.181 ms | 19.352 ms |
| TP8 pure decode P95 TPOT, 512 requests | 25.290 ms | 23.198 ms |
| TP8 pure decode output throughput | 6,126 tok/s | 6,715 tok/s |

The serving runs used a shared 16,384-token prefix, 1,024 generated tokens per request, and four decode windows at actual batch and graph bucket 128. The two arms produced the same generated tokens and per-request acceptance histograms for all 512 requests. These measurements are from the original device experiment.
