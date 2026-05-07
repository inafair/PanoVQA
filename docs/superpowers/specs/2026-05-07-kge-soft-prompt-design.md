# KGE Soft Prompt Inference Design

## Background

The current project is based on PanoVQA and Qwen2.5-VL. It already contains an experimental KGE path in `kge_module.py`, `run_inference_with_kge.py`, and `web_demo_mm.py`, but that path uses random entity embeddings and a fixed dummy retrieval result. The agreed first implementation should prioritize inference speed, so it will use KGE soft prompts rather than a slower KG-RAG reasoning loop.

## Goal

Add a fast traffic-regulation KGE soft prompt path for inference. Given an image and a question, the system should select a small number of relevant traffic-regulation entity IDs, project their KGE vectors into the Qwen-VL hidden space, prepend them as soft prompt embeddings, and generate the answer in a single model call.

## Non-Goals

- No multi-stage KG-RAG text retrieval.
- No explicit evidence-chain search over regulation text.
- No joint training or new loss functions.
- No changes to PanoVQA dataset format.

## Proposed Architecture

### Traffic Entity Selection

Replace the current fixed dummy selector with a lightweight local selector. It will map question keywords to traffic-regulation entities such as traffic lights, crosswalks, pedestrians, lane markings, speed limits, yielding, stopping, and lane changing. The selector returns at most `num_kge_tokens` IDs. If no keyword matches, it returns a small default set covering common safety rules.

This selector is intentionally simple and fast. It is not a text retrieval pipeline and does not call the model.

### KGE Module

Extend `TrafficRegulationKGE` so it can:

- keep the existing projection from KGE dimension to LLM hidden size;
- initialize deterministic fallback embeddings when no external KGE file is provided;
- optionally load precomputed embeddings from a local tensor file in the future;
- expose stable entity metadata so selected IDs can be inspected during debugging.

The module remains model-agnostic and only returns projected soft prompt embeddings.

### Soft Prompt Injection

`run_inference_with_kge.py` and `web_demo_mm.py` will use the same helper path:

1. Build the normal Qwen-VL message.
2. Run the processor to obtain `input_ids`, vision tensors, and attention mask.
3. Select KGE entity IDs from the prompt text.
4. Convert entity IDs to projected embeddings.
5. Concatenate KGE embeddings before the token embeddings.
6. Concatenate matching attention-mask entries.
7. Call `model.generate` once.

The implementation should preserve a no-KGE path for debugging and fallback.

## CLI and Demo Controls

Add runtime controls:

- `--use-kge-soft-prompt`: enable the KGE prefix path.
- `--num-kge-tokens`: number of selected KGE entities, default 3.
- `--kge-dim`: embedding dimension, default 256.
- `--kge-embedding-path`: optional local embedding file.

The web demo should default to enabled if the user wants the KGE demo behavior, but it should still support disabling KGE for baseline comparison.

## Error Handling

If an external KGE file cannot be loaded, the system should print a clear warning and continue with deterministic fallback embeddings. If soft prompt generation fails at runtime, inference should fall back to the normal `input_ids` generation path rather than crashing the demo.

## Testing

Because the local environment may not have `transformers` installed or a GPU checkpoint available, verification will focus on:

- unit-style checks for entity selection and tensor shapes using the local `torch`;
- syntax checks for modified Python files;
- optional smoke command documentation for a fully configured Qwen-VL environment.

## Expected Trade-Off

This design is faster than KG-RAG because it performs only one model generation call and avoids explicit text retrieval. Its explanation quality is weaker than a white-box evidence-chain system, but it is a practical first step toward knowledge-enhanced inference and keeps the code path close to the current project.
