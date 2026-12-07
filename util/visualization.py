import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
import numpy as np

import satellite_cloud_generator as scg
import random

import torch
from diffusers import UNet2DModel
from src.scheduler import load_scheduler
from src.DDIM_grad_sample import DDIM_sampling  
import matplotlib.pyplot as plt
from torchvision.utils import make_grid
from diffusers import DDPMPipeline
from diffusers.utils import make_image_grid
from matplotlib.lines import Line2D


def load_mean_results(result_dir, verbose: bool = True):
    result_dir = Path(result_dir)
    metrics_dir = result_dir / "recon"
    metric_files = sorted(metrics_dir.glob("*_metrics.npz"))

    psnr_values = []
    ssim_values = []
    lpips_values = []

    for file in metric_files:
        metrics = np.load(file)
        psnr_values.append(float(metrics["final_psnr"]))
        ssim_values.append(float(metrics["final_ssim"]))
        lpips_values.append(float(metrics["final_lpips"]))

    results = {
        "PSNR": {
            "mean": np.mean(psnr_values),
            "std": np.std(psnr_values)
        },
        "SSIM": {
            "mean": np.mean(ssim_values),
            "std": np.std(ssim_values)
        },
        "LPIPS": {
            "mean": np.mean(lpips_values),
            "std": np.std(lpips_values)
        },
        "n": len(metric_files)
    }
    if verbose:
        print(f"Number of images: {len(metric_files)}")
        for metric in ["PSNR", "SSIM", "LPIPS"]:
            print(
                f"{metric}: {results[metric]['mean']:.4f} "
                f"± {results[metric]['std']:.4f}"
            )
    return results


def generate_result_dirs(exp, model, dataset, tasks):
    return [
        f"results/{exp}_result/{model}/{dataset}/{task}"
        for task in tasks
    ]




def plot_results(
    configs,
    labels=None,
    tasks=None,
    opacities=[10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
):
    metrics = ["PSNR", "SSIM", "LPIPS"]

    if tasks is None:
        tasks = [f"cloud{i}" for i in opacities]

    if labels is None:
        labels = [
            f"{c['model']}/{c['dataset']}/{c['exp']}"
            for c in configs
        ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    x = np.arange(len(opacities))

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for i, (config, legend_label) in enumerate(zip(configs, labels)):
        result_dirs = generate_result_dirs(
            exp=config["exp"],
            model=config["model"],
            dataset=config["dataset"],
            tasks=tasks
        )

        all_results = [
            load_mean_results(result_dir, verbose=False)
            for result_dir in result_dirs
        ]

        color = colors[i % len(colors)]

        for ax, metric in zip(axes, metrics):
            means = np.array([r[metric]["mean"] for r in all_results])
            stds = np.array([r[metric]["std"] for r in all_results])

            # 95% confidence interval
            lower = means - stds
            upper = means + stds

            ax.plot(
                x,
                means,
                marker="o",
                markersize=5,
                linewidth=2,
                color=color,
                label=legend_label,
            )

            ax.fill_between(
                x,
                lower,
                upper,
                color=color,
                alpha=0.15,
                linewidth=0,
            )

            ax.set_title(metric)
            ax.set_xticks(x)
            ax.set_xticklabels(opacities)
            ax.set_xlabel("Cloud opacity (%)")

            ylabel = "PSNR (dB)" if metric == "PSNR" else metric
            ax.set_ylabel(ylabel)

            if metric == "PSNR":
                ax.set_ylim(20, 30)
            elif metric == "LPIPS":
                ax.set_ylim(0.1, 0.7)
            else:
                ax.set_ylim(0.4, 1.0)

            ax.grid(alpha=0.25)

    for ax in axes:
        ax.legend(frameon=False)
    plt.tight_layout()
    plt.show()




from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt



def visualize_comparison(
    stem,
    results_dirs,
    original_dir,
    opacities=(20, 40, 60, 80, 100),
    fontsize=25,
):
    approaches = list(results_dirs.keys())

    n_rows = 2 + len(approaches)
    n_cols = len(opacities)

    fig = plt.figure(figsize=(4 * n_cols, 4 * n_rows))
    gs = fig.add_gridspec(
        n_rows, n_cols,
        hspace=0.25,
        wspace=0.05,
    )

    # Original image: centered at the top
    original = plt.imread(Path(original_dir) / f"{stem}.png")

    ax_original = fig.add_subplot(gs[0, :])
    ax_original.imshow(original)
    ax_original.axis("off")
    ax_original.set_title("Reference", fontsize=fontsize)

    # Corrupted images
    first_root = next(iter(results_dirs.values()))

    for col, opacity in enumerate(opacities):
        ax = fig.add_subplot(gs[1, col])

        cloud_dir = Path(first_root) / f"cloud{opacity}"

        measurement = np.load(
            cloud_dir / "measure" / f"{stem}_measure.npy"
        ).squeeze()

        measurement = measurement.transpose(1, 2, 0)
        measurement_vis = np.clip((measurement + 1) / 2, 0, 1)

        ax.imshow(measurement_vis)
        ax.set_title(f"{opacity}%", fontsize=fontsize)
        ax.axis("off")

    # Reconstructions
    for row, (approach, root_dir) in enumerate(
        results_dirs.items(), start=2
    ):
        axes = []

        for col, opacity in enumerate(opacities):
            ax = fig.add_subplot(gs[row, col])
            axes.append(ax)

            cloud_dir = Path(root_dir) / f"cloud{opacity}"

            suffix = (
                "_es_recon.npy"
                if "weak" in str(root_dir).lower()
                else "_recon.npy"
            )

            reconstruction = np.load(
                cloud_dir / "recon" / f"{stem}{suffix}"
            ).squeeze()

            reconstruction = reconstruction.transpose(1, 2, 0)

            ax.imshow(np.clip(reconstruction, 0, 1))
            ax.axis("off")

        # Approach label to the left of the first reconstruction
        axes[0].text(
            -0.02, 0.5,
            approach,
            transform=axes[0].transAxes,
            ha="right",
            va="center",
            fontsize=fontsize,
            rotation=90,
            clip_on=False,
        )

    plt.tight_layout()
    plt.show()



def visualize_recon(stem, data_dir, results_dir, fontsize=30):
    data_dir = Path(data_dir)

    original = np.array(
        Image.open(data_dir / f"{stem}.png").convert("RGB").resize((256, 256))
    ) / 255.0

    recon_file = f"{stem}_es_recon.npy" if "weak" in results_dir else f"{stem}_recon.npy"

    result_dir = Path(results_dir)
    measurement = np.load(result_dir / "measure" / f"{stem}_measure.npy").squeeze()
    reconstruction = np.load(result_dir / "recon" / recon_file).squeeze()

    reconstruction = reconstruction.transpose(1, 2, 0)
    measurement = measurement.transpose(1, 2, 0)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    axes[0].imshow(original)
    axes[0].set_title("Reference", fontsize=fontsize)

    measurement_vis = (measurement + 1.0) / 2.0
    measurement_vis = np.clip(measurement_vis, 0, 1)

    axes[1].imshow(measurement_vis)
    axes[1].set_title("Measurement", fontsize=fontsize)

    axes[2].imshow(np.clip(reconstruction, 0, 1))
    axes[2].set_title("Reconstruction", fontsize=fontsize)

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    plt.show()

    metrics_file = result_dir / "recon" / f"{stem}_metrics.npz"
    metrics = np.load(metrics_file)

    psnr = float(metrics["final_psnr"])
    ssim = float(metrics["final_ssim"])
    lpips = float(metrics["final_lpips"])

    print(f"PSNR:  {psnr:.4f}")
    print(f"SSIM:  {ssim:.4f}")
    print(f"LPIPS: {lpips:.4f}")



def visualize_process(directory, label="Process", fontsize=18):
    directory = Path(directory)
    files = sorted(directory.glob("*.npy"))

    iterations = ["Iteration 1", "5", "10", "100", "1000"]

    n_images = len(files)
    fig, axes = plt.subplots(1, n_images, figsize=(5 * n_images, 5))
    axes = np.atleast_1d(axes)

    for i, (ax, file) in enumerate(zip(axes, files)):
        image = np.load(file).squeeze()

        if image.shape[0] == 3:
            image = image.transpose(1, 2, 0)

        ax.imshow(image[..., :3])
        ax.set_title(iterations[i], fontsize=fontsize, pad=8)
        ax.axis("off")

    fig.text(
        0.01, 0.5, label,
        rotation=90,
        va="center",
        ha="center",
        fontsize=fontsize
    )

    fig.subplots_adjust(
        left=0.035,
        right=0.99,
        top=0.88,
        bottom=0.02,
        wspace=0.05
    )

    plt.show()


def visualize_cloud_levels(stem, data_dir, levels = [0.2, 0.4, 0.6, 0.8, 1.0]):
    data_dir = Path(data_dir)

    image = np.array(
        Image.open(data_dir / f"{stem}.png").convert("RGB")
    ) / 255.0

    # HWC -> BCHW
    image_chw = np.transpose(image, (2, 0, 1))[None, ...]

    # Cloud levels
    fig, axes = plt.subplots(
        1, len(levels) + 1,
        figsize=(21, 4)
    )

    # Original image
    axes[0].imshow(image)
    axes[0].set_title("Original", fontsize=28)
    axes[0].axis("off")

    _, mask = scg.add_cloud(
        image_chw,
        min_lvl=0,
        max_lvl=1,
        return_cloud=True
    )
    mask = mask.cpu().numpy()
    if mask.ndim == 3:
        mask = mask.unsqueeze(1)

    # Generate cloud variations
    for i, level in enumerate(levels):
        np.random.seed(42)
        random.seed(42)

        cloudy = (image_chw * (1 - level * mask) + level * mask)
        cloudy_vis = np.transpose(cloudy[0], (1, 2, 0))
        cloudy_vis = np.clip(cloudy_vis, 0, 1)

        axes[i + 1].imshow(cloudy_vis)
        axes[i + 1].set_title(f"{int(level*100)}%", fontsize=28)
        axes[i + 1].axis("off")

    plt.tight_layout()
    plt.show()


def generate_samples_ddim(
    model_dir,
    num_samples=16,
    total_steps=1000,
    inference_steps=1000,
    device="cuda"
):
    model = UNet2DModel.from_pretrained(model_dir)
    model = model.to(device)

    # Initial Gaussian noise
    x_t = torch.randn(
        num_samples,
        model.config.in_channels,
        model.config.sample_size,
        model.config.sample_size,
        device=device
    )

    images, _, _ = DDIM_sampling(
        x_t=x_t,
        model=model,
        total_steps=total_steps,
        inference_steps=inference_steps,
        scheduler_method="linear",
        ddim_method="linear",
        device=torch.device(device),
        clip=True,
        verbose=True,
        enable_grad=False
    )
    images = (images.clamp(-1, 1) + 1) / 2

    grid = make_grid(images.cpu(), nrow=8, normalize=False)
    grid = grid.permute(1, 2, 0).numpy()

    plt.figure(figsize=(10, 10))
    plt.imshow(grid)
    plt.axis("off")
    plt.show()

    return images

def generate_samples(
    model_dir,
    num_samples=16,
    total_steps=1000,
    inference_steps=1000,
    device="cuda",
    seed=42
):
    pipeline = DDPMPipeline.from_pretrained(model_dir)
    pipeline = pipeline.to(device)

    images = pipeline(
        batch_size=num_samples,
        generator=torch.Generator(device='cpu').manual_seed(seed),
        num_inference_steps=inference_steps
    ).images  # list of PIL images
    image_grid = make_image_grid(images, rows=4, cols=4)

    plt.figure(figsize=(10, 10))
    plt.imshow(image_grid)
    plt.axis("off")
    plt.show()

    return images