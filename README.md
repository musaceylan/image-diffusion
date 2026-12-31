# Generate shapes by reversing diffusion

Start with random noise and generate tiny crosses and diamonds. Train an unconditional pixel-space diffusion model on 8 × 8 binary images. This isolates the denoising loop used in larger generators. Text conditioning, latent compression and pretrained weights are outside the scope of this example.

## Run locally

Use Python 3.11 or 3.12. The commands below use a virtual environment on macOS or Linux.

```sh
git clone https://github.com/musaceylan/image-diffusion.git
cd image-diffusion
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
python test_main.py
```

Open `samples.png` to see 16 independently sampled images. With seed 7, the first training batch had pixel loss 0.696 and the last had 0.154 on CPU. Those are two noisy batch measurements, so inspect the samples too.

![Four by four grid of generated diamonds and crosses](example.png)

## How the sampler works

1. Choose a clean shape and a random timestep. Mix its pixels with Gaussian noise according to the cumulative noise schedule.
2. A learned timestep embedding tells the network how much corruption to expect. It predicts the original binary pixels with a cross-entropy loss.
3. Begin the reverse process at Gaussian noise. Estimate the clean image, then use the posterior mean and variance to sample the previous step. Repeat for 64 steps. The last step returns the clean estimate without adding more noise.

## Experiment

Run `python main.py --updates 50 --output early.png`. Compare the two grids. The sampling seed is reset after training, so both runs begin from the same noise.

**Interview prompt** · Why feed the network a timestep? The same gray pixel can be weak evidence early in denoising and strong evidence near the end. The time embedding lets the model learn that distinction.

---

Part of the [Zero-to-Agent ML projects](https://github.com/musaceylan/zero-to-agent/tree/main/ml-projects). Project idea inspired by [Dylan Tombs](https://www.instagram.com/reel/DhnMk9ah_2R/).
