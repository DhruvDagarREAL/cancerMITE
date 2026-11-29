# cancerMITE

Machine Intelligence Tumor Explorer — A lightweight deep learning model using DenseNet121 and transfer learning to detect cancer patterns in medical images. Built at 14 for learning &amp; research (not for clinical use) This model saves pictures you used in the location of project you can do that without saving images as per the "How to use" section(or simple Grad cam).
## why i build this
I build this due to india lack of medical knowledge,as its nto common to have a regular checkup so i made this an AI that detects skin cancer (this is not official and individuals should go to an real doctor for checkup)   

## What is cancerMITE 

**cancerMITE** (**M**achine **I**ntelligence **T**umor **E**xplorer) is a deep learning prototype designed to detect cancer patterns using computer vision.Used "Skin Cancer MNIST: HAM10000"(https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) as the main dataset, this project explores how transfer learning can be applied to medical imaging and be used in industry.

> **Disclaimer:**
> this is just an prototype and should not be used for real test,consult a real doctor for this.

##  Model Architecture
* **Base Model:** DenseNet121 (pre-trained convolutional neural network)
* **Approach:** Transfer Learning (fine-tuned for binary/multi-class image classification)

## AI use
I used AI as an helper not as main builder,AI helped in problem solving (like what should loop be) and more things



##  Getting Started
1. Clone the repository:
   ```bash
   git clone https://github.com
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the model or training script:
   ```bash
   python main.py
   ```
## How to use

1. For single images
```
python inspect_cli.py ISIC_0024335
```
2. For many images
```
python inspect_cli.py ISIC_0024335 ISIC_0025964 ISIC_0027419 --save-cam
```
3. Images without saving
```
python inspect_cli.py ISIC_0024335 ISIC_0025964
```
