# EmotionCLIP

 EmotionCLIP integrates a pre-trained CLIP text encoder with a new EEG backbone. We utilize the official

pre-trained text encoder from the CLIP model, and design a novel single-stream network named SST-LegoViT, that sequentially captures spatial, spectral, and temporal features from a 4D EEG representation.

<img src="README.assets/EmotionCLIP.png" alt="EmotionCLIP" style="zoom: 67%;" />

<img src="README.assets/SST-LegoViT.png" alt="SST-LegoViT" style="zoom: 80%;" />

# Dataset

We evaluated the model on the SEED and SEED-IV datasets, which can be downloaded from https://bcmi.sjtu.edu.cn/home/seed/index.html. The SEED and SEED-IV datasets are publicly released EEG emotion datasets from Shanghai Jiao Tong University and are widely used in EEG-based emotion recognition research both domestically and internationally. The SEED dataset includes three emotional categories: positive, negative, and neutral. The SEED-IV dataset is an extension of the SEED dataset, it comprises four emotional categories: happy, sad, fearful, and neutral.

# Usage

#### Preprocess

- The multichannel EEG data is non-overlappingly segmented into samples using a time window of T seconds
- Divide each sample into time frames using a 0.5-second non-overlapping time window
- After processing with a bandpass filter ranging from 1 Hz to 75 Hz, the EEG data is divided into multiple frequency bands, and Differential Entropy and Power Spectral Density features are extracted at each frequency band
- The final EEG data obtained has a 3-dimensional representation of frame, spectral, and channels. The channels can be further transformed into a 4-dimensional representation based on the electrode arrangement positions

We provide a preprocessing method for raw EEG data and process it into a 3-D representation  of  Frame, Spectral, and Channel by:

```python
python preprocess_eeg_datasets.py
```

#### Text Encoder

#### Training

Train the model by:

```python
python train_cross_subject.py
python train_cross_session.py
```

# Experiments

We evaluated EmotionCLIP on SEED under zero-shot and N-shot settings. In the zero-shot case, performance varies widely across subjects, with some below 60%, whereas few-shot training significantly boosts accuracy.

<img src="README.assets/Emotion Few Shot.png" alt="Emotion Few Shot" style="zoom: 33%;" />

Experiments on SEED and SEED-IV datasets show that EmotionCLIP achieves accuracies of 88.69% and 73.50% in cross-subject recognition, and 88.46% and 77.54% in cross-time recognition.

<img src="README.assets/Cross Subject.png" alt="Cross Subject" style="zoom:80%;" />

<img src="README.assets/Cross Session.png" alt="Cross Session" style="zoom:80%;" />

## Citing EmotionCLIP

If you find EmotionCLIPuseful in your research, please cite our paper.

```latex
@misc{yan2025crossdomaineegbasedemotionrecognition,
      title={Cross-domain EEG-based Emotion Recognition with Contrastive Learning}, 
      author={Rui Yan and Yibo Li and Han Ding and Fei Wang},
      year={2025},
      eprint={2511.05293},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2511.05293}, 
}
```

