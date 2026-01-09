#!/usr/bin/env python3
"""
Local Unrestricted Image Generation using Stable Diffusion

This script generates images locally without restrictions using the diffusers library.
Optimized for Mac with MPS (Metal Performance Shaders) support.

Usage:
    python generate.py --prompt "a beautiful landscape"
    python generate.py --prompt "portrait of a person" --steps 50 --output my_image.png
"""

import argparse
import os
import sys
from pathlib import Path
from datetime import datetime

try:
    import torch
    from diffusers import StableDiffusionPipeline
    from diffusers import DPMSolverMultistepScheduler
except ImportError as e:
    print(f"Error: Required dependencies not installed. Please run:")
    print(f"  pip install -r requirements.txt")
    print(f"\nMissing: {e}")
    sys.exit(1)


def get_device():
    """
    Determine the best available device for inference.
    Priority: MPS (Mac) > CUDA (NVIDIA) > CPU
    """
    if torch.backends.mps.is_available():
        print("✓ Using MPS (Metal Performance Shaders) - Mac GPU")
        return "mps"
    elif torch.cuda.is_available():
        print("✓ Using CUDA - NVIDIA GPU")
        return "cuda"
    else:
        print("⚠ Using CPU (this will be slower)")
        return "cpu"


def disable_safety_checker(pipe):
    """
    Disable the safety checker to allow unrestricted image generation.

    IMPORTANT: This removes content filtering. Use responsibly and in accordance
    with local laws and ethical guidelines.
    """
    pipe.safety_checker = None
    print("⚠ Safety checker disabled - unrestricted generation enabled")
    return pipe


def load_model(model_id="runwayml/stable-diffusion-v1-5", device="mps", use_fp16=True):
    """
    Load Stable Diffusion model and configure for the target device.

    Args:
        model_id: HuggingFace model identifier
        device: Target device (mps, cuda, or cpu)
        use_fp16: Use half-precision (recommended for faster inference)

    Returns:
        Configured StableDiffusionPipeline
    """
    print(f"Loading model: {model_id}")
    print("Note: First run will download ~4-5GB of model files...")

    # Determine dtype based on device and preference
    if use_fp16 and device != "cpu":
        torch_dtype = torch.float16
        print("Using float16 precision for faster inference")
    else:
        torch_dtype = torch.float32
        print("Using float32 precision")

    try:
        # Load pipeline
        pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch_dtype,
            use_safetensors=True
        )

        # Use DPM-Solver++ scheduler for better quality with fewer steps
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

        # Disable safety checker for unrestricted generation
        pipe = disable_safety_checker(pipe)

        # Move to device
        pipe = pipe.to(device)

        # Enable attention slicing for memory efficiency
        pipe.enable_attention_slicing()

        print("✓ Model loaded successfully")
        return pipe

    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)


def generate_image(pipe, prompt, negative_prompt="", num_steps=30, guidance_scale=7.5,
                   width=512, height=512, seed=None):
    """
    Generate an image from a text prompt.

    Args:
        pipe: StableDiffusionPipeline instance
        prompt: Text description of the image to generate
        negative_prompt: What to avoid in the generation
        num_steps: Number of denoising steps (higher = better quality, slower)
        guidance_scale: How closely to follow the prompt (7.5 is a good default)
        width: Image width (must be multiple of 8)
        height: Image height (must be multiple of 8)
        seed: Random seed for reproducibility (None = random)

    Returns:
        Generated PIL Image
    """
    # Set seed for reproducibility
    generator = None
    if seed is not None:
        generator = torch.Generator(device=pipe.device).manual_seed(seed)
        print(f"Using seed: {seed}")

    print(f"\nGenerating image...")
    print(f"Prompt: {prompt}")
    if negative_prompt:
        print(f"Negative prompt: {negative_prompt}")
    print(f"Steps: {num_steps}, Guidance: {guidance_scale}, Size: {width}x{height}")

    try:
        result = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt if negative_prompt else None,
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale,
            width=width,
            height=height,
            generator=generator
        )

        image = result.images[0]
        print("✓ Image generated successfully")
        return image

    except Exception as e:
        print(f"Error generating image: {e}")
        sys.exit(1)


def save_image(image, output_path=None, output_dir="outputs"):
    """
    Save the generated image to disk.

    Args:
        image: PIL Image
        output_path: Specific output path (optional)
        output_dir: Directory for auto-generated filenames

    Returns:
        Path where image was saved
    """
    # Create output directory if needed
    Path(output_dir).mkdir(exist_ok=True)

    # Generate filename if not provided
    if output_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(output_dir, f"generated_{timestamp}.png")

    # Save image
    image.save(output_path)
    print(f"✓ Image saved to: {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Generate images locally using Stable Diffusion (unrestricted)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python generate.py --prompt "a serene mountain landscape at sunset"
  python generate.py --prompt "portrait" --steps 50 --seed 42
  python generate.py --prompt "abstract art" --negative-prompt "blurry" --output my_art.png
        """
    )

    # Required arguments
    parser.add_argument(
        "--prompt", "-p",
        type=str,
        required=True,
        help="Text prompt describing the image to generate"
    )

    # Optional arguments
    parser.add_argument(
        "--negative-prompt", "-n",
        type=str,
        default="",
        help="What to avoid in the generation (e.g., 'blurry, low quality')"
    )

    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Output file path (default: auto-generated in outputs/)"
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=30,
        help="Number of denoising steps (default: 30, higher = better quality)"
    )

    parser.add_argument(
        "--guidance-scale", "-g",
        type=float,
        default=7.5,
        help="Guidance scale (default: 7.5, higher = closer to prompt)"
    )

    parser.add_argument(
        "--width", "-w",
        type=int,
        default=512,
        help="Image width in pixels (default: 512, must be multiple of 8)"
    )

    parser.add_argument(
        "--height", "-h",
        type=int,
        default=512,
        help="Image height in pixels (default: 512, must be multiple of 8)"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility (default: random)"
    )

    parser.add_argument(
        "--model",
        type=str,
        default="runwayml/stable-diffusion-v1-5",
        help="Model to use (default: runwayml/stable-diffusion-v1-5)"
    )

    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["mps", "cuda", "cpu"],
        help="Device to use (default: auto-detect)"
    )

    parser.add_argument(
        "--no-fp16",
        action="store_true",
        help="Disable float16 precision (slower but may be more compatible)"
    )

    args = parser.parse_args()

    # Validate dimensions
    if args.width % 8 != 0 or args.height % 8 != 0:
        print("Error: Width and height must be multiples of 8")
        sys.exit(1)

    # Determine device
    device = args.device if args.device else get_device()

    # Load model
    pipe = load_model(
        model_id=args.model,
        device=device,
        use_fp16=not args.no_fp16
    )

    # Generate image
    image = generate_image(
        pipe=pipe,
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        num_steps=args.steps,
        guidance_scale=args.guidance_scale,
        width=args.width,
        height=args.height,
        seed=args.seed
    )

    # Save image
    output_path = save_image(image, output_path=args.output)

    print("\n" + "="*50)
    print("Generation complete!")
    print(f"Image saved to: {output_path}")
    print("="*50)


if __name__ == "__main__":
    main()
