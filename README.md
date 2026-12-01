# Which stereo matches are worth keeping?

A reproducible computer vision course project on dense stereo reconstruction. The pipeline takes two rectified photographs and their calibration, estimates horizontal disparity, and exports metric depth and a colored point cloud in the left camera frame.

![Optimized Motorcycle reconstruction](results/optimized/cloud_rotation.gif)

## Requirements

Tested on Windows with Python 3.13, NumPy 2.3.5, OpenCV 4.13.0, Pillow 12.1.0 and Matplotlib 3.10.8. A CPU and approximately 250 MB of free space for data and results are sufficient after installing dependencies. From the project directory:

```shell
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python stereo.py --download-only
.\.venv\Scripts\python stereo.py
.\.venv\Scripts\python diagnostics.py
```

On Linux or macOS use `.venv/bin/python` instead. These commands regenerate the baseline results. The optimized experiment below generates the remaining results. Internet access is needed for the initial data download. Runtime measurements vary by computer.

## Pretrained models

BM and SGBM are classical geometric algorithms. They estimate correspondence directly from the two input images. No training or model-weight download is required. Window sizes and the consistency threshold are selected on the two development scenes, then frozen.

## Preparation for testing

The download step fetches the official quarter-resolution input and left-reference archives from [Middlebury Stereo Evaluation v3](https://vision.middlebury.edu/stereo/submit3/) and checks SHA-256. Archives stay local under `data/`. Each scene uses im0.png, im1.png, calib.txt and disp0GT.pfm. We selected parameters on Adirondack and Piano, diagnosed baseline errors on Motorcycle, Pipes, Playroom and Recycle, and scored the frozen revision on six additional scenes. Both methods read the supplied scene disparity range. This local study is scored at quarter resolution with finite positive reference disparities.

## Optimized experiment

Run the following from the same environment after installing the requirements:

~~~shell
python improve.py
python verify_improved.py
~~~

Two development scenes select the grayscale three-way matcher, a 3-pixel window, a replicated search border, and a 0.5-pixel reverse-consistency tolerance. Predicted correspondences outside the physical image are discarded. The full search and selection rules are in improve.py. The original four scenes are reported separately from six newly evaluated scenes (ArtL, Jadeplant, Playtable, Shelves, Teddy and Vintage). Lighting variants are excluded.

| Evaluation group | Checked method | MAE (px) | Coverage | Good-2 | Time (ms) |
|---|---|---:|---:|---:|---:|
| Original four | Original | 1.27 | 72.35% | 66.65% | 116.5 |
| Original four | Optimized | 0.91 | 81.05% | 76.49% | 104.7 |
| Six new scenes | Original | 2.13 | 61.17% | 52.81% | 100.0 |
| Six new scenes | Optimized | 1.42 | 73.01% | 65.95% | 100.7 |

[Parameter sweep and timing](results/optimized/summary.json) · [Per-scene results](results/optimized/scores.csv) · [Matched-support comparison](results/optimized/common_pixels.csv). Timings use one OpenCV thread and five timed runs after warm-up. Optimized filtered disparities are saved for all ten scenes. Metric depths and colored PLY examples are exported for Motorcycle and Jadeplant. To inspect the new point cloud open results/optimized/Motorcycle.ply. Original outputs remain under results/.

## Baseline experiment

| Method | Retained MAE (px) | Bad-2 (%) | Coverage (%) | Good-2 over all reference (%) |
|---|---:|---:|---:|---:|
| BM | 2.67 | 14.73 | 75.62 | 64.56 |
| SGBM | 2.47 | 13.91 | 87.17 | 75.08 |
| SGBM + left-right check | 1.27 | 7.95 | 72.35 | 66.65 |

Equal-weight means of the four held-out scenes. Bad-2 counts errors greater than 2 px among retained predictions. Good-2 uses all valid reference pixels as the denominator. Rejecting mismatches lowers error but can discard accurate points. See [full measurements](results/scores.csv), [parameter sweep](results/experiment.json) and [depth and rejection audit](results/depth_audit.csv).

![Stereo comparison](results/comparison.png)

- `results/*_disparity.npy` and `*_depth_m.npy` store filtered results in pixels and metres, respectively. NaN marks missing measurements.
- `results/*.ply` are RGB point clouds in the left-camera frame. Open them in MeshLab or CloudCompare. X points right, Y down, Z forward. The plot uses Z forward and negative Y up for viewing.
- `diagnostics.py` checks a known 12-pixel translation, the PFM orientation and disparity sign through a photometric warp, depth scale and the PLY vertex count. It measures error among the rejected matches.
- [Presentation](presentation/Stereo_Reconstruction.pptx) and [speaker notes](presentation/讲稿.md). The six-slide deck uses the spoken paragraphs from the script as speaker notes. Run `python presentation/build_slides.py` with python-pptx 1.0.2 to regenerate it. [Slide PDF](presentation/Stereo_Reconstruction.pdf).
- The [English report source](report/main.tex) follows the supplied IEEEtran journal template. From `report/`, compile twice using XeLaTeX, with IEEEtran, fontspec and Times New Roman installed. [English report PDF](双目重建_游翔宇1230006152_赵彦青1230004811_吴宇桐1220017548.pdf).

## Member contributions

| Member | Contribution |
|---|---|
| 游翔宇 · Xiangyu You | Data, evaluation protocol, numerical results and reproducibility audit |
| 赵彦青 · Yanqing Zhao | Depth and cloud visualizations, rotation demo and oral presentation materials |
| 吴宇桐 · Yutong Wu | Stereo matching, left-right consistency, calibrated reconstruction and geometric validation |

## Credits

Input images and reference disparities come from Middlebury. Follow the source's access and attribution terms when using the data. Scharstein et al., *High-Resolution Stereo Datasets with Subpixel-Accurate Ground Truth*, GCPR 2014. Hirschmüller, *Stereo Processing by Semiglobal Matching and Mutual Information*, IEEE TPAMI 2008. Base matchers are supplied by [OpenCV](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html).
