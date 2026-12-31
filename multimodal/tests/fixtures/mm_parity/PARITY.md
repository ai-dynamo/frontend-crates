# Multimodal parity

`report.py` writes this page and the pages in `parity/` from the `<model>.json`
tables and the sentences in `notes/`. Do not edit them. README.md explains the
tables.

Each model page compares SGLang, vLLM, llm-multimodal and this crate
(`dynamo-multimodal`) with the checkpoint's own Hugging Face processor (HF),
case by case. It gives one sentence for each difference from HF, the crate's
included, and one for each known gap of the crate.

| model | cases | crate gaps | dynamo-multimodal | SGLang | vLLM | llm-multimodal |
| --- | ---: | ---: | --- | --- | --- | --- |
| [DeepSeek-V4.1-Flash](parity/deepseek-v4.1-flash.md) | 32 | 0 | same | features, ids, n_vit_h, n_vit_w, offsets | - | - |
| [gemma-4-12B](parity/gemma-4-12B.md) | 49 | 0 | same | - | features | features, shapes, positions, omits mrope |
| [gemma-4-31B-it](parity/gemma-4-31B-it.md) | 59 | 0 | same | - | features | omits mrope, features, positions |
| [GLM-5.3-Flash](parity/glm-5.3-flash.md) | 26 | 0 | mrope, features | mrope, features | features | features, omits mrope, grid, rejects |
| [Hy4](parity/hy4.md) | 71 | 8 | features, shapes, grid, ids, mrope, offsets, known gaps | - | features, shapes, grid, ids, mrope, offsets | - |
| [Inkling-2-Mini](parity/inkling-2-mini.md) | 84 | 10 | features, grid, shapes, ids, offsets, known gaps | - | features, grid, shapes, ids, offsets, accepts | - |
| [Inkling-Small](parity/inkling-small.md) | 27 | 0 | features, shapes, ids, offsets | features, shapes, ids, offsets | - | - |
| [Kimi-K2.5](parity/kimi-k2.5.md) | 64 | 0 | same | - | - | cannot run |
| [Kimi-K3](parity/kimi-k3.md) | 66 | 9 | known gaps | same | features, n/a, accepts | cannot run |
| [Llama-4-Scout-17B-16E-Instruct](parity/llama-4-scout.md) | 38 | 0 | same | - | - | - |
| [llava-1.5-7b-hf](parity/llava-1.5.md) | 47 | 1 | known gaps | - | - | - |
| [llava-v1.6-mistral-7b-hf](parity/llava-v1.6-mistral-7b.md) | 50 | 0 | same | - | - | - |
| [MiniMax-M3](parity/minimax-m3.md) | 36 | 0 | same | ids, offsets | ids, offsets, accepts | - |
| [Mistral-Large-4-1T-A52B](parity/mistral-large-4.md) | 41 | 3 | known gaps | cannot run | features, rejects | cannot run |
| [Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16](parity/nemotron-3-nano-omni.md) | 36 | 2 | features, shapes, imgs_sizes, ids, offsets, rejects, known gaps | - | features, shapes, imgs_sizes, ids, offsets, accepts, rejects | - |
| [NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16](parity/nemotron-3.5-super-vl.md) | 33 | 1 | features, shapes, ids, offsets, rejects | features, shapes, ids, offsets, accepts, rejects | features, shapes, ids, offsets, accepts, rejects | cannot run |
| [Phi-3.5-vision-instruct](parity/phi-3.5-vision.md) | 34 | 0 | same | - | - | - |
| [Qwen2-VL-2B-Instruct](parity/qwen2-vl.md) | 5 | 0 | same | same | same | omits mrope, features |
| [Qwen3-Omni-30B-A3B-Instruct](parity/qwen3-omni.md) | 15 | 1 | known gaps | - | - | cannot run |
| [Step-3.7-Flash](parity/step-3.7-flash.md) | 20 | 0 | features, ids, offsets, grid | - | features, ids, offsets, grid | - |
| [step3](parity/step3.md) | 37 | 0 | same | - | features, ids, offsets, grid | - |

A framework cell lists the fields where the framework differs from HF. The model
page gives the reason for each. `same`: no difference. `known gaps`: the crate
also differs from HF in some of its known gaps. `n/a`: the framework cannot run
some cases. `cannot run`: the framework runs no case. Crate gaps: the
cases where the crate does not yet give the result of the framework that its
model page names; the page says why.
