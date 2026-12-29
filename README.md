# DualSimNet: Learning with Time Series Noisy Labels via Intra- and Inter-class Similarity

This is the official code for our paper [*"DualSimNet: Learning with Time Series Noisy Labels via Intra- and Inter-class Similarity"*](https://www.computer.org/csdl/journal/bd/5555/01/11843996/2mf6P4VaVHO).

## Abstract

Deep neural networks often suffer from significant performance degradation when trained on data with noisy labels. 
Despite significant progress in the field of noisy label learning, it currently encounters two major problems: (1) the model quickly fits clean samples during the early stages, yielding low cross-entropy loss, but gradually memorizes all samples as training progresses, making it difficult to distinguish clean samples from noisy ones based solely on cross-entropy loss metrics; and (2) although knowledge distillation is frequently employed to mitigate label noise, teacher models in existing studies typically learn both class features and noise-discriminative features simultaneously. A potential conflict exists between these two types of features, which renders the teacher model susceptible to noisy labels. 
To address these challenges, this paper proposes a Dual Similarity Network (DualSimNet) for time series label noise. The framework trains a teacher model and a student model across a pre-training stage and a training stage, respectively: (1) Pre-training stage: The teacher model first optimizes a feature extractor via self-supervised learning, freezes it, and subsequently fine-tunes the classifier to construct a discriminative feature space. (2) Training stage: First, Dual Similarity Sample Selection (DualSimSS) calculates the intra-class and inter-class similarities between samples from the teacher model and class centroids, utilizing these metrics to select clean samples for training the student model; second, Dual Similarity Relational Knowledge Distillation (DualSimRKD) identifies the potential classes of noisy samples based on similarity and distills the intra-class and inter-class relationships between the noisy samples of the teacher model and the potential class centroids into the student model. 
Experimental results on multiple time series benchmark datasets demonstrate that DualSimNet significantly outperforms existing state-of-the-art methods.

## Overall Architecture

The DualSimNet framework diagram. Its core process comprises two stages: 1) Pre-training stage: The teacher model is trained by combining self-supervised learning and classifier fine-tuning. 2) Training stage: First, DualSimSS dynamically identifies clean samples using the difference between the intra-class and inter-class similarities of samples relative to class centroids as a metric; second, DualSimRKD distills the intra-class and inter-class relationships between the noisy samples of the teacher model and potential class centroids into the student model.

<p align="center">
<img src="./figs/DualSimNet.png" alt="DualSimNet" align=center />
</p>

## Datasets

### UEA 30 archive time series datasets

* [UEA 30 archive](http://www.timeseriesclassification.com/Downloads/Archives/Multivariate2018_arff.zip)

### Two individual large time series datasets

* [HAR dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
* [AUSLAN dataset](https://github.com/ZZUFaceBookDL/GTN)

## Usage
Install Pytorch and the necessary dependencies.

```
pip install -r requirements.txt
```

To train a TempoCL model on a dataset, run

```bash
python main.py --archive UEA --dataset ArticularyWordRecognition --noise_type symmetric --label_noise_rate 0.2
```

## Citation
```bash
If you use this code for your research, please cite our paper:
@article{zhou2026dualsimnet,
  title={DualSimNet: Learning With Time Series Noisy Labels Via Intra-and Inter-Class Similarity},
  author={Zhou, Yujue and Yang, Kaixiang and Yang, Shuanghua and Liu, Jiarong},
  journal={IEEE Transactions on Big Data},
  year={2026},
  publisher={IEEE}
}
```
