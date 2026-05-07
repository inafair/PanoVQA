import argparse

import torch

from kge_module import TrafficRegulationKGE
from kge_soft_prompt import build_kge_generation_kwargs


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run Qwen2.5-VL inference with optional KGE soft prompt."
    )
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument(
        "--image",
        default="https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg",
    )
    parser.add_argument(
        "--question",
        default="Are there any traffic regulation violations in this image?",
    )
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--use-kge-soft-prompt", action="store_true")
    parser.add_argument("--num-kge-tokens", type=int, default=3)
    parser.add_argument("--kge-dim", type=int, default=256)
    parser.add_argument("--kge-embedding-path", default=None)
    return parser.parse_args(argv)


def build_messages(image, question):
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": question},
            ],
        }
    ]


def decode_new_tokens(processor, inputs, generated_ids):
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    return processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )


def main():
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    args = parse_args()
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_id,
        torch_dtype="auto",
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(args.model_id)

    messages = build_messages(args.image, args.question)
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    if args.use_kge_soft_prompt:
        kge_module = TrafficRegulationKGE(
            kge_dim=args.kge_dim,
            llm_hidden_size=model.config.hidden_size,
            embedding_path=args.kge_embedding_path,
        ).to(model.device)
        try:
            gen_kwargs, entity_ids = build_kge_generation_kwargs(
                model=model,
                inputs=inputs,
                kge_module=kge_module,
                prompt_text=text,
                num_kge_tokens=args.num_kge_tokens,
                max_new_tokens=args.max_new_tokens,
            )
            print(f"[KGE] selected entity ids: {entity_ids.detach().cpu().tolist()[0]}")
            generated_ids = model.generate(**gen_kwargs)
            output_text = processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
        except Exception as exc:
            print(f"[KGE] soft prompt failed: {exc}. Falling back to baseline generation.")
            generated_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens)
            output_text = decode_new_tokens(processor, inputs, generated_ids)
    else:
        generated_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens)
        output_text = decode_new_tokens(processor, inputs, generated_ids)

    print(output_text[0])


if __name__ == "__main__":
    main()
