# Skin Cancer Detection - DenseNet Model

This project implements skin cancer detection using DenseNet architecture. The model can inspect individual or multiple ISIC dataset images and generate Grad-CAM visualizations.

## How to Run

### Run a Single Image
```bash
python inspect_cli.py ISIC_0024335
```
This will load the model, process the specified image, and display the prediction results along with Grad-CAM visualization.

### Run Multiple Images
```bash
python inspect_cli.py ISIC_0024335 ISIC_0025964 ISIC_0027419 --save-cam
```
This will process multiple images and save the Grad-CAM heatmaps. The `--save-cam` flag enables saving the visualization images.

### Run Without Saving Images
```bash
python inspect_cli.py ISIC_0024335 ISIC_0025964
```
This will process the images and display results without saving the generated visualizations.

## Notes

- The `best_densenet_overnight.keras` model weights file (~83.8 MB) is **not** pushed to GitHub.
- Place the `best_densenet_overnight.keras` file locally at `./Dataset/best_densenet_overnight.keras` for the model to work.
- Use `--save-cam` flag to save Grad-CAM heatmap images.
- Generated output files (`*_before_after.jpg`, `*_gradcam.jpg`) are excluded from version control via `.gitignore`.