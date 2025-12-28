import marimo

__generated_with = "0.18.4"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Setup
    """)
    return


@app.cell
def _():
    from typing import Dict, Tuple
    from tqdm import tqdm
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from torchvision import models, transforms
    from torchvision.utils import save_image, make_grid
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    import numpy as np
    from IPython.display import HTML

    # from diffusion_utilities import *
    return F, nn, np, plt, torch


@app.cell
def _():
    from diffusion_utilities import ResidualConvBlock, UnetUp, UnetDown, EmbedFC
    from diffusion_utilities import (
        unorm,
        norm_all,
        norm_torch,
        gen_tst_context,
        plot_grid,
        plot_sample,
    )
    from diffusion_utilities import CustomDataset
    return EmbedFC, ResidualConvBlock, UnetDown, UnetUp, plot_sample


@app.cell
def _(EmbedFC, ResidualConvBlock, UnetDown, UnetUp, nn, torch):
    class ContextUnet(nn.Module):
        def __init__(
            self, in_channels, n_feat=256, n_cfeat=10, height=28
        ):  # cfeat - context features
            super(ContextUnet, self).__init__()

            # number of input channels, number of intermediate feature maps and number of classes
            self.in_channels = in_channels
            self.n_feat = n_feat
            self.n_cfeat = n_cfeat
            self.h = height  # assume h == w. must be divisible by 4, so 28,24,20,16...

            # Initialize the initial convolutional layer
            self.init_conv = ResidualConvBlock(in_channels, n_feat, is_res=True)

            # Initialize the down-sampling path of the U-Net with two levels
            self.down1 = UnetDown(n_feat, n_feat)  # down1 #[10, 256, 8, 8]
            self.down2 = UnetDown(n_feat, 2 * n_feat)  # down2 #[10, 256, 4,  4]

            # original: self.to_vec = nn.Sequential(nn.AvgPool2d(7), nn.GELU())
            self.to_vec = nn.Sequential(nn.AvgPool2d((4)), nn.GELU())

            # Embed the timestep and context labels with a one-layer fully connected neural network
            self.timeembed1 = EmbedFC(1, 2 * n_feat)
            self.timeembed2 = EmbedFC(1, 1 * n_feat)
            self.contextembed1 = EmbedFC(n_cfeat, 2 * n_feat)
            self.contextembed2 = EmbedFC(n_cfeat, 1 * n_feat)

            # Initialize the up-sampling path of the U-Net with three levels
            self.up0 = nn.Sequential(
                nn.ConvTranspose2d(2 * n_feat, 2 * n_feat, self.h // 4, self.h // 4),
                nn.GroupNorm(8, 2 * n_feat),  # normalize
                nn.ReLU(),
            )
            self.up1 = UnetUp(4 * n_feat, n_feat)
            self.up2 = UnetUp(2 * n_feat, n_feat)

            # Initialize the final convolutional layers to map to the same number of channels as the input image
            self.out = nn.Sequential(
                nn.Conv2d(
                    2 * n_feat, n_feat, 3, 1, 1
                ),  # reduce number of feature maps   #in_channels, out_channels, kernel_size, stride=1, padding=0
                nn.GroupNorm(8, n_feat),  # normalize
                nn.ReLU(),
                nn.Conv2d(
                    n_feat, self.in_channels, 3, 1, 1
                ),  # map to same number of channels as input
            )

        def forward(self, x, t, c=None):
            """
            x : (batch, n_feat, h, w) : input image
            t : (batch, n_cfeat)      : time step
            c : (batch, n_classes)    : context label
            """
            # x is the input image, c is the context label, t is the timestep, context_mask says which samples to block the context on

            # pass the input image through the initial convolutional layer
            x = self.init_conv(x)
            # pass the result through the down-sampling path
            down1 = self.down1(x)  # [10, 256, 8, 8]
            down2 = self.down2(down1)  # [10, 256, 4, 4]

            # convert the feature maps to a vector and apply an activation
            hiddenvec = self.to_vec(down2)

            # mask out context if context_mask == 1
            if c is None:
                c = torch.zeros(x.shape[0], self.n_cfeat).to(x)

            # embed context and timestep
            cemb1 = self.contextembed1(c).view(
                -1, self.n_feat * 2, 1, 1
            )  # (batch, 2*n_feat, 1,1)
            temb1 = self.timeembed1(t).view(-1, self.n_feat * 2, 1, 1)
            cemb2 = self.contextembed2(c).view(-1, self.n_feat, 1, 1)
            temb2 = self.timeembed2(t).view(-1, self.n_feat, 1, 1)
            # print(f"uunet forward: cemb1 {cemb1.shape}. temb1 {temb1.shape}, cemb2 {cemb2.shape}. temb2 {temb2.shape}")

            up1 = self.up0(hiddenvec)
            up2 = self.up1(cemb1 * up1 + temb1, down2)  # add and multiply embeddings
            up3 = self.up2(cemb2 * up2 + temb2, down1)
            out = self.out(torch.cat((up3, x), 1))
            return out
    return (ContextUnet,)


@app.cell
def _(torch):
    # hyperparameters

    # diffusion hyperparameters
    timesteps = 500
    beta1 = 1e-4
    beta2 = 0.02

    # network hyperparameters
    device = torch.device(
        "cuda:0" if torch.cuda.is_available() else torch.device("cpu")
    )
    n_feat = 64  # 64 hidden dimension feature
    n_cfeat = 5  # context vector is of size 5
    height = 16  # 16x16 image
    save_dir = "./weights/"

    # training hyperparameters
    batch_size = 100
    n_epoch = 32
    lrate = 1e-3
    return beta1, beta2, device, height, n_cfeat, n_feat, save_dir, timesteps


@app.cell
def _(beta1, beta2, device, timesteps, torch):
    # construct DDPM noise schedule
    b_t = (beta2 - beta1) * torch.linspace(0, 1, timesteps + 1, device=device) + beta1
    a_t = 1 - b_t
    ab_t = torch.cumsum(a_t.log(), dim=0).exp()
    ab_t[0] = 1
    return a_t, ab_t, b_t


@app.cell
def _(ContextUnet, device, height, n_cfeat, n_feat):
    # construct model
    nn_model = ContextUnet(
        in_channels=3, n_feat=n_feat, n_cfeat=n_cfeat, height=height
    ).to(device)
    return (nn_model,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Fast Sampling
    """)
    return


@app.cell
def _(ab_t):
    # define sampling function for DDIM
    # removes the noise using ddim
    def denoise_ddim(x, t, t_prev, pred_noise):
        ab = ab_t[t]
        ab_prev = ab_t[t_prev]

        x0_pred = ab_prev.sqrt() / ab.sqrt() * (x - (1 - ab).sqrt() * pred_noise)
        dir_xt = (1 - ab_prev).sqrt() * pred_noise

        return x0_pred + dir_xt
    return (denoise_ddim,)


@app.cell
def _(device, nn_model, save_dir, torch):
    # load in model weights and set to eval mode
    nn_model.load_state_dict(
        torch.load(f"{save_dir}/model_31.pth", map_location=device)
    )
    nn_model.eval()
    print("Loaded in Model without context")
    return


@app.cell
def _(denoise_ddim, device, height, nn_model, np, timesteps, torch):
    # sample quickly using DDIM
    @torch.no_grad()
    def sample_ddim(n_sample, n=20):
        # x_T ~ N(0, 1), sample initial noise
        samples = torch.randn(n_sample, 3, height, height).to(device)

        # array to keep track of generated steps for plotting
        intermediate = []
        step_size = timesteps // n
        for i in range(timesteps, 0, -step_size):
            print(f"sampling timestep {i:3d}", end="\r")

            # reshape time tensor
            t = torch.tensor([i / timesteps])[:, None, None, None].to(device)

            eps = nn_model(samples, t)  # predict noise e_(x_t,t)
            samples = denoise_ddim(samples, i, i - step_size, eps)
            intermediate.append(samples.detach().cpu().numpy())

        intermediate = np.stack(intermediate)
        return samples, intermediate
    return (sample_ddim,)


@app.cell
def _(plot_sample, plt, sample_ddim, save_dir):
    # visualize samples
    plt.clf()
    samples, intermediate = sample_ddim(32, n=25)
    # NA
    # - Need to ensure Matplotlab is last object
    #     i.e., https://docs.marimo.io/guides/working_with_data/plotting/#matplotlib
    animation_ddim = plot_sample(
        intermediate, 32, 4, save_dir, "ani_run", None, save=False
    )
    animation_ddim
    # HTML(animation_ddim.to_jshtml())
    return intermediate, samples


@app.cell
def _(device, nn_model, save_dir, torch):
    # load in model weights and set to eval mode
    nn_model.load_state_dict(
        torch.load(f"{save_dir}/context_model_31.pth", map_location=device)
    )
    nn_model.eval()
    print("Loaded in Context Model")
    return


@app.cell
def _(
    denoise_ddim,
    device,
    height,
    intermediate,
    nn_model,
    np,
    samples,
    timesteps,
    torch,
):
    # fast sampling algorithm with context
    @torch.no_grad()
    def sample_ddim_context2(n_sample, context, n=20):
        # x_T ~ N(0, 1), sample initial noise
        samples2 = torch.randn(n_sample, 3, height, height).to(device)

        # array to keep track of generated steps for plotting
        intermediate2 = []
        step_size = timesteps // n
        for i in range(timesteps, 0, -step_size):
            print(f"sampling timestep {i:3d}", end="\r")

            # reshape time tensor
            t = torch.tensor([i / timesteps])[:, None, None, None].to(device)

            eps = nn_model(samples, t, c=context)  # predict noise e_(x_t,t)
            samples2 = denoise_ddim(samples, i, i - step_size, eps)
            intermediate2.append(samples.detach().cpu().numpy())

        intermediate2 = np.stack(intermediate)
        return samples2, intermediate2
    return (sample_ddim_context2,)


@app.cell
def _(
    F,
    device,
    intermediate,
    plot_sample,
    plt,
    sample_ddim_context2,
    save_dir,
    torch,
):
    # visualize samples
    plt.clf()
    ctx = F.one_hot(torch.randint(0, 5, (32,)), 5).to(device=device).float()
    samples2, intermediate2 = sample_ddim_context2(32, ctx)
    animation_ddpm_context = plot_sample(
        intermediate, 32, 4, save_dir, "ani_run", None, save=False
    )
    animation_ddpm_context
    # HTML(animation_ddpm_context.to_jshtml())
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Compare methods
    """)
    return


@app.cell
def _(a_t, ab_t, b_t, torch):
    # helper function; removes the predicted noise (but adds some noise back in to avoid collapse)
    def denoise_add_noise(x, t, pred_noise, z=None):
        if z is None:
            z = torch.randn_like(x)
        noise = b_t.sqrt()[t] * z
        mean = (x - pred_noise * ((1 - a_t[t]) / (1 - ab_t[t]).sqrt())) / a_t[t].sqrt()
        return mean + noise
    return (denoise_add_noise,)


@app.cell
def _(denoise_add_noise, device, height, nn_model, np, timesteps, torch):
    # sample using standard algorithm
    @torch.no_grad()
    def sample_ddpm(n_sample, save_rate=20):
        # x_T ~ N(0, 1), sample initial noise
        samples = torch.randn(n_sample, 3, height, height).to(device)  

        # array to keep track of generated steps for plotting
        intermediate = [] 
        for i in range(timesteps, 0, -1):
            print(f'sampling timestep {i:3d}', end='\r')

            # reshape time tensor
            t = torch.tensor([i / timesteps])[:, None, None, None].to(device)

            # sample some random noise to inject back in. For i = 1, don't add back in noise
            z = torch.randn_like(samples) if i > 1 else 0

            eps = nn_model(samples, t)    # predict noise e_(x_t,t)
            samples = denoise_add_noise(samples, i, eps, z)
            if i % save_rate ==0 or i==timesteps or i<8:
                intermediate.append(samples.detach().cpu().numpy())

        intermediate = np.stack(intermediate)
        return samples, intermediate
    return


app._unparsable_cell(
    r"""
    %timeit -r 1 sample_ddim(32, n=25)
    %timeit -r 1 sample_ddpm(32, )
    """,
    name="_"
)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Acknowledgments
    - https://learn.deeplearning.ai/courses/diffusion-models/lesson/bkrph/speeding-up
    """)
    return


if __name__ == "__main__":
    app.run()
