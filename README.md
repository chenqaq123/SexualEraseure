# UniErase

**Beyond Text-to-Image: Unified Erasure of Sexually Explicit Content in Diffusion Models**

UniErase is a training-free concept erasure method for diffusion models. Its three stages are unified FFN channel localization, contrastive output-subspace refinement, and closed-form weight projection.

![Figure 1. UniErase across four generation tasks.](UniErase/assets/figure1.png)

The GitHub release repository is in [`UniErase/`](UniErase/). See its [README](UniErase/README.md) for installation, calibration, model editing, and generation commands. Its [file manifest](UniErase/MANIFEST.txt) lists the release contents.

```bash
cd UniErase
python -m pip install -e .
```

Edit the source files in `UniErase/`. Rebuild the local upload snapshot and archive from its staged file manifest with:

```bash
python github_release/build_release.py
```
