"""Run with python -m src.marketing.day16 --help."""
import argparse
import json

from .campaign_assets import curate_campaign, save_selection, write_review
from .product_prompt_builder import build_product_prompt, find_product
from .variations import DEFAULT_OUTPUT, DEFAULT_VARIATION_MODEL, generate_variations


def main(argv=None):
    parser = argparse.ArgumentParser(description="RetailMind Day 16: catalog variations and crossfade promos")
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="Generate img2img variations and an offline review page")
    generate.add_argument("--image", required=True, help="Local catalog image, e.g. a Fashion Product Images JPG")
    generate.add_argument("--product-id", help="Optional existing RetailMind catalog ID for prompt building")
    generate.add_argument("--prompt", help="Marketing prompt; defaults to the selected product's Day 15 template")
    generate.add_argument("--negative-prompt", default="blurry, distorted product, incorrect logo, watermark")
    generate.add_argument("--strengths", nargs="+", type=float, default=[0.3, 0.5])
    generate.add_argument("--guidance-scales", nargs="+", type=float, default=[7.5])
    generate.add_argument("--num-images", type=int, default=1)
    generate.add_argument("--steps", type=int, default=30)
    generate.add_argument("--seed", type=int, default=42)
    generate.add_argument("--width", type=int, default=512)
    generate.add_argument("--height", type=int, default=512)
    generate.add_argument("--model-id", default=DEFAULT_VARIATION_MODEL)
    generate.add_argument("--device", choices=["cpu", "cuda"])
    generate.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    review = commands.add_parser("review", help="Refresh review.html, optionally persisting ordered selections")
    review.add_argument("--run-dir", required=True)
    review.add_argument("--select", nargs="+")
    curate = commands.add_parser("curate", help="Export a clip, manifest, selected images and ZIP")
    curate.add_argument("--run-dir", required=True)
    selection = curate.add_mutually_exclusive_group()
    selection.add_argument("--select", nargs="+", help="Variation IDs in playback order")
    selection.add_argument("--selection-file", help="selection.json downloaded from the review page")
    curate.add_argument("--duration", type=float, default=6.0)
    curate.add_argument("--fps", type=int, default=12)
    args = parser.parse_args(argv)
    try:
        if args.command == "generate":
            prompt = args.prompt
            if args.product_id:
                product = find_product(args.product_id)
                if product is None:
                    raise ValueError(f"Unknown catalog product: {args.product_id}")
                prompt = prompt or build_product_prompt(product)
            result = generate_variations(args.image, prompt, negative_prompt=args.negative_prompt,
                                         strengths=args.strengths, guidance_scales=args.guidance_scales,
                                         num_images=args.num_images, inference_steps=args.steps, seed=args.seed,
                                         width=args.width, height=args.height, model_id=args.model_id,
                                         device=args.device, output_dir=args.output_dir, product_id=args.product_id)
            print(json.dumps({"run_dir": result["run_dir"], "device": result["manifest"]["device"]}, indent=2))
        elif args.command == "review":
            if args.select:
                save_selection(args.run_dir, args.select)
            print(write_review(args.run_dir))
        else:
            print(json.dumps(curate_campaign(args.run_dir, args.select, selection_file=args.selection_file,
                                             duration=args.duration, fps=args.fps), indent=2))
    except (ValueError, OSError, RuntimeError, ImportError, KeyError) as exc:
        parser.exit(1, f"Day 16 {args.command} failed: {exc}\n")


if __name__ == "__main__":
    main()
