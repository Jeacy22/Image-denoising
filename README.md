# Parameter Freezing in Image Denoising: Expanding Pixel Involvement
> **Abstract:** *Image denoising is a pivotal and intricate task within the field of deep learning. Nonetheless, the issue of generalization presents formidable challenges for numerous networks when exposed to out-of-distribution (OOD) noise. To address this issue, researchers have explored various methods, including efficient data augmentation, complicated network structures, and innovative training strategies. Regrettably, these approaches are not only intricate but also exhibit limited effectiveness across applications. In this paper, we prove a straightforward and efficient training strategy to improve the generalization performance of denoising networks. Specifically, we propose that freezing the pretrained encoder parameters and updating the decoder parameters during the training phase normally. The experimental results confirm that our approach, while simpler, achieves more robust denoising results, proving the effectiveness of our proposed training strategy in improving network generalization. To our knowledge, we are the first to demonstrate that within the realm of image denoising, the freezing of encoder parameters significantly expands pixel involvement of the network. Furthermore, experiments have showcased that our training approach also yields outstanding restoration results for images affected by rain and hazy.* 
<hr />

## Data preparation
- The dataset used in the paper can be found in https://drive.google.com/drive/folders/14A935TPj2CpHrIaCouR2PQuWfcxWWOI0
- For image deraining and dehazing tasks, we don't add any noise data.
- For image denoising, we added Gaussian noise with sigma=20 or 25

## Training and evaluating
Training for synthetic noise removal:
```
python train.py -opt Denoising/Options/CLIPDenoising_SyntheticDenoising_GaussianSigma15.yml
```
Testing for synthetic noise removal:
```
Denoising/test_pair_image.py    Denoising/test_synthetic_denoising.py 
```
Predicting for synthetic noise removal:
```
Denoising/predict.py    Denoising/predict_pair.py
```

LAM calculation:
```
SaliencyModel/test.py
```

### Pre-trained models
Pre-trained models can be found in https://drive.google.com/drive/folders/1Hq62SEJX1toknXlU5ND9OUg_HhbcwDq3

**Acknowledgment:** 
- This code is based on the [CLIPDenoising](https://github.com/alwaysuu/CLIPDenoising) 
- If you have any questions about the dataset and code, please contact me: jzhang151@connect.hkust-gz.edu.cn