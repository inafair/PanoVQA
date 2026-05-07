import run_inference_with_kge as cli


def test_parse_args_accepts_kge_soft_prompt_flags():
    args = cli.parse_args(
        [
            "--image",
            "scene.jpg",
            "--question",
            "Should the car stop at the red light?",
            "--use-kge-soft-prompt",
            "--num-kge-tokens",
            "4",
            "--kge-dim",
            "128",
            "--kge-embedding-path",
            "traffic.pt",
        ]
    )

    assert args.image == "scene.jpg"
    assert args.question == "Should the car stop at the red light?"
    assert args.use_kge_soft_prompt is True
    assert args.num_kge_tokens == 4
    assert args.kge_dim == 128
    assert args.kge_embedding_path == "traffic.pt"


def test_build_messages_creates_single_image_vqa_turn():
    messages = cli.build_messages("scene.jpg", "What should the ego vehicle do?")

    assert messages == [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": "scene.jpg"},
                {"type": "text", "text": "What should the ego vehicle do?"},
            ],
        }
    ]
