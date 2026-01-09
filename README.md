# Local Unrestricted Image Generation

Generate images locally on your Mac using Stable Diffusion without restrictions (no API filters, no cost).

## Features

- 🚀 **Local Generation**: Run Stable Diffusion entirely on your machine
- 🔓 **Unrestricted**: Safety checker disabled for maximum creative freedom
- 🎨 **High Quality**: Uses DPM-Solver++ scheduler for better results
- 💻 **Mac Optimized**: Leverages MPS (Metal Performance Shaders) for GPU acceleration
- ⚡ **Fast**: Float16 precision and attention slicing for efficient inference
- 🎯 **Flexible**: Customize steps, guidance, size, seed, and more

## Requirements

- **Mac with Apple Silicon** (M1/M2/M3) recommended for best performance
- **Python 3.8+**
- **~5GB disk space** for model files (downloaded on first run)
- **8GB+ RAM** recommended

## Installation

1. **Clone or navigate to this directory:**
   ```bash
   cd local_image_gen
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

   Or with a virtual environment (recommended):
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **First run will download the model** (~4-5GB):
   The Stable Diffusion model will be automatically downloaded from Hugging Face on first use.

## Usage

### Basic Usage

```bash
python generate.py --prompt "a beautiful mountain landscape at sunset"
```

### Advanced Usage

```bash
# High quality with more steps
python generate.py --prompt "portrait of a person" --steps 50

# Use negative prompts to avoid unwanted elements
python generate.py --prompt "a cat" --negative-prompt "blurry, low quality"

# Specify output filename
python generate.py --prompt "abstract art" --output my_artwork.png

# Use a seed for reproducibility
python generate.py --prompt "a flower" --seed 42

# Custom dimensions
python generate.py --prompt "wide landscape" --width 768 --height 512

# Adjust guidance scale (how closely to follow prompt)
python generate.py --prompt "fantasy castle" --guidance-scale 10
```

### All Options

```
--prompt, -p          Text prompt (required)
--negative-prompt, -n What to avoid in generation
--output, -o          Output file path (default: auto-generated)
--steps               Number of denoising steps (default: 30)
--guidance-scale, -g  Guidance scale (default: 7.5)
--width, -w           Image width in pixels (default: 512)
--height, -h          Image height in pixels (default: 512)
--seed                Random seed for reproducibility
--model               Model to use (default: runwayml/stable-diffusion-v1-5)
--device              Force device: mps, cuda, or cpu
--no-fp16             Disable float16 precision
```

## Examples

```bash
# Landscape
python generate.py --prompt "serene mountain landscape with a lake, golden hour lighting"

# Portrait
python generate.py --prompt "portrait of an elderly person, detailed, natural lighting" --steps 40

# Abstract
python generate.py --prompt "abstract geometric patterns, vibrant colors" --width 768 --height 768

# Reproducible results
python generate.py --prompt "a red rose" --seed 123 --steps 50
```

## Output

Images are saved to the `outputs/` directory by default with timestamps:
- `outputs/generated_20260109_120000.png`

Or specify a custom path with `--output`.

## Performance Tips

1. **Use Apple Silicon**: M1/M2/M3 chips provide significant speedup via MPS
2. **Adjust steps**: 20-30 steps are usually sufficient; 50+ for higher quality
3. **Image size**: Larger images take longer; start with 512x512
4. **First run**: Model download takes time; subsequent runs are much faster

## Troubleshooting

### "MPS backend not available"
- Ensure you're on a Mac with Apple Silicon (M1/M2/M3)
- Update to latest macOS version
- Use `--device cpu` as fallback

### "Out of memory"
- Reduce image size: `--width 512 --height 512`
- Use `--no-fp16` flag
- Close other applications

### Slow generation
- First run downloads models (one-time)
- Subsequent runs should be faster
- Use `--steps 20` for quicker results

## Model Information

**Default Model**: `runwayml/stable-diffusion-v1-5`
- General-purpose image generation
- 512x512 base resolution
- Well-balanced for various prompts

### Using Other Models

You can use any Stable Diffusion model from Hugging Face:

```bash
# Stable Diffusion 2.1
python generate.py --prompt "test" --model stabilityai/stable-diffusion-2-1

# Stable Diffusion XL (requires more memory)
python generate.py --prompt "test" --model stabilityai/stable-diffusion-xl-base-1.0
```

## Safety Notice

⚠️ **This tool disables the safety checker for unrestricted generation.**

- Use responsibly and ethically
- Follow local laws and regulations
- Respect intellectual property rights
- Be mindful of the content you generate

## Architecture

```
local_image_gen/
├── generate.py        # Main CLI script
├── requirements.txt   # Python dependencies
├── outputs/          # Generated images (created automatically)
└── README.md         # This file
```

## Technical Details

- **Framework**: Hugging Face Diffusers
- **Model**: Stable Diffusion v1.5 (default)
- **Scheduler**: DPM-Solver++ (fast, high quality)
- **Device Support**: MPS (Mac), CUDA (NVIDIA), CPU
- **Precision**: Float16 (default) or Float32
- **Optimizations**: Attention slicing for memory efficiency

## License

This project uses:
- Stable Diffusion models (check individual model licenses on Hugging Face)
- Diffusers library (Apache 2.0)
- PyTorch (BSD-style)

## Contributing

Feel free to open issues or submit pull requests for improvements.

## Credits

- [Stable Diffusion](https://github.com/CompVis/stable-diffusion) by Stability AI
- [Diffusers](https://github.com/huggingface/diffusers) by Hugging Face
- [PyTorch](https://pytorch.org/) for the underlying framework
