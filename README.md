# EmotionCLIP

 EmotionCLIP integrates a pre-trained CLIP text encoder with a new EEG backbone, SST-LegoViT, that sequentially captures spatial, spectral, and temporal features.

# Usage

#### Preprocess

We provide a preprocessing method for raw EEG data and process it into a 3-D representation  of Frame, Spectral, and Channel by:

```python
python preprocess_eeg_datasets.py
```

#### Training

Train the model by:

```python
python train_cross_subject.py
python train_cross_session.py
```

# Codes

If you want to learn more detailed implementation, please download the [code](https://github.com/Departure2021/EmotionCLIP).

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

