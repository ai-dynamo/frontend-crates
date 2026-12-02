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
| [DeepSeek-V4.1-Flash](parity/deepseek-v4.1-flash.md) | 32 | 1 | known gaps | same | - | - |
| [GLM-5.3-Flash](parity/glm-5.3-flash.md) | 26 | 1 | mrope, features, known gaps | mrope, features | features | features, omits mrope, grid, rejects |
| [Inkling-Small](parity/inkling-small.md) | 27 | 1 | features, shapes, ids, offsets, known gaps | features, shapes, ids, offsets | - | - |
| [Kimi-K3](parity/kimi-k3.md) | 65 | 9 | known gaps | same | features, n/a, accepts | cannot run |
| [Mistral-Large-4-1T-A52B](parity/mistral-large-4.md) | 41 | 4 | known gaps | cannot run | features, rejects | cannot run |
| [Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16](parity/nemotron-3-nano-omni.md) | 35 | 3 | ids, offsets, rejects, known gaps | - | ids, offsets, accepts, rejects | - |
| [NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16](parity/nemotron-3.5-super-vl.md) | 33 | 2 | features, shapes, ids, offsets, rejects, known gaps | features, shapes, ids, offsets, accepts, rejects | features, shapes, ids, offsets, accepts, rejects | cannot run |
| [Qwen2-VL-2B-Instruct](parity/qwen2-vl.md) | 5 | 0 | same | same | same | omits mrope, features |

A framework cell lists the fields where the framework differs from HF. The model
page gives the reason for each. `same`: no difference. `known gaps`: the crate
also differs from HF in some of its known gaps. `n/a`: the framework cannot run
some cases. `cannot run`: the framework runs no case. Crate gaps: the
cases where the crate does not yet give the result of the framework that its
model page names; the page says why.
