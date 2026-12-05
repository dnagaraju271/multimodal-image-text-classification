# Multi-Modal Classification and Analysis of Images and Text using Deep Learning

IG.3510 Machine Learning — ISEP 2026–2027 · Dharavath Nagaraju · 5 December 2026

## Abstract

On 750 held-out COCO val2017 images, the image-and-text fusion model reaches a macro-F1 of 0.858 and a mean average precision (mAP) of 0.931. The image-only model reaches 0.750 and 0.854, and the text-only model 0.856 and 0.929.

The task is seven-class multi-label object classification (bicycle, bird, bus, cat, dog, horse, motorcycle) on 3,750 MS COCO 2017 images, each with its five captions. Three models are compared: an EfficientNetB0 image classifier, a bidirectional GRU text classifier on Word2Vec embeddings, and a fusion model that concatenates both encodings.

Three findings stand out:

- **With complete captions, fusion ties text.** The +0.002 macro-F1 gain is not significant (95% bootstrap interval −0.010 to +0.014), because COCO captions usually name the object.
- **Fusion is robust when captions fail.** With class words removed from the captions, text-only falls to 0.524 macro-F1 while fusion keeps 0.728. With no caption, text-only collapses to 0.047 and fusion keeps 0.735.
- **How fusion is trained matters more than its architecture.** Trained end to end, fusion overfits through the image branch and scores 0.757 in cross-validation, below text alone. Pretraining each branch first (two-stage training) raises this to 0.858.

Training fusion on randomly degraded captions widens its robustness further: in cross-validation, its macro-F1 without class words rises from 0.681 to 0.748. The cost is 0.026 macro-F1 on complete captions, so the final model is trained without it.

## 1. Introduction and research question

The project asks whether combining an image with its caption classifies objects better than either source alone. The brief requires a CNN for images, word embeddings with an RNN for text, and fusion by concatenation followed by fully connected layers.

**Research question.** Does combining visual information from an image with semantic information from its caption improve multi-label object classification compared with image-only and text-only models?

The project compares three models trained on the same images, labels and splits:

1. **Image-only:** a pretrained CNN that sees pixels only.
2. **Text-only:** word embeddings and a recurrent network that see the caption only.
3. **Multimodal:** both encoders, fused by concatenation and a fully connected head.

**Scope change: six to seven classes.** The first version used six classes. Inspection of COCO image 1315 showed why that was not enough. The image shows a person riding a motorcycle, but it was labelled only "bicycle, bus", because the motorcycle category did not exist. Motorcycle was added as a seventh class, and every model was retrained and re-evaluated from scratch. Six-class results are not comparable and are not reused here.

## 2. Dataset and preprocessing

The dataset is a 3,750-image subset of MS COCO 2017: 3,000 images from the official train2017 split and 750 from val2017. Each image keeps all its captions, joined into one text (normally five captions). Labels come from COCO's instance annotations, not from the captions.

**Multi-label targets.** An image is positive for every target class annotated in it, so one image can carry several labels. The target is a vector y ∈ {0,1}^7.

**Stratified sampling.** Random sampling would let common classes dominate. The sampler therefore draws an equal quota of single-label images per class: 372 per class for training and 93 for validation. It then adds a separate multi-label stratum, 13.2% of each split (396 training and 99 validation images). Seeds are fixed (42 for train, 43 for val), and repeated runs return identical image IDs.

| Class | COCO id | Train images | Val images |
| --- | --: | --: | --: |
| Bicycle | 2 | 597 | 147 |
| Bird | 16 | 428 | 102 |
| Bus | 6 | 521 | 133 |
| Cat | 17 | 438 | 113 |
| Dog | 18 | 481 | 119 |
| Horse | 19 | 439 | 106 |
| Motorcycle | 4 | 521 | 138 |

Counts overlap because a multi-label image counts towards every class it contains. In training, 368 images carry two labels, 27 carry three and 1 carries four. All 3,750 image files were checked: none is missing or undecodable, no image ID is duplicated, and the train and val splits share no image.

**Splits and leakage controls.**

- **val2017 is the held-out test set.** It is used once, for the final evaluation, and never for training, early stopping or model selection.
- **Early stopping uses train2017 only.** For final training, 10% of train2017 (300 images, stratified, seed 42) is held out to drive early stopping. The model is fitted on the remaining 2,700.
- **Model selection uses train2017 only.** Cross-validation and hyperparameter search run on train2017 folds.
- **Fitted on training text only.** The text vocabulary, the Word2Vec embeddings and the class weights are always fitted on the training images of the current split or fold.

**Preprocessing.** Images are decoded as RGB and resized to 224 × 224 with antialiasing. Pixel normalisation is part of each backbone (section 3), so every model takes raw pixels in \[0, 255\]. Captions are lower-cased, stripped of punctuation, split into words, mapped to a 20,000-word vocabulary and padded or truncated to 60 tokens.

## 3. Image branch: convolutional neural network

The image branch is EfficientNetB0 pretrained on ImageNet, reduced to a 1,280-dimensional vector by global average pooling, then projected to 256 dimensions. It was chosen over ResNet50 by cross-validation (section 7).

### 3.1 Convolution

A convolutional layer slides a small learned kernel over the input. For an input X with C channels and a kernel K of size k × k with C′ output channels, output channel c′ at position (i, j) is:

$$
Y_{i,j,c'} = b_{c'} + \sum_{u=0}^{k-1} \sum_{v=0}^{k-1} \sum_{c=1}^{C} K_{u,v,c,c'} \; X_{s i + u,\; s j + v,\; c}
$$

where s is the stride. Every position shares the same kernel. This weight sharing gives translation equivariance and far fewer parameters than a dense layer. With input size H, padding p and stride s, the output size is:

$$
H_{out} = \left\lfloor \frac{H + 2p - k}{s} \right\rfloor + 1
$$

Stacked layers see growing receptive fields. Early layers respond to edges and textures, and deeper layers to object parts.

### 3.2 Activation functions

A non-linearity after each convolution lets the network represent non-linear functions. ReLU is the classic choice, and EfficientNet uses the smoother Swish (SiLU), where σ is the logistic sigmoid:

$$
\mathrm{ReLU}(x) = \max(0, x), \qquad \mathrm{Swish}(x) = x \cdot \sigma(x), \qquad \sigma(x) = \frac{1}{1 + e^{-x}}
$$

### 3.3 Pooling and normalisation

Pooling summarises a neighbourhood: max pooling keeps the strongest response, which adds tolerance to small shifts. At the end of the network, global average pooling turns the final H × W × C feature map into one vector g ∈ ℝ^C:

$$
g_c = \frac{1}{H W} \sum_{i=1}^{H} \sum_{j=1}^{W} F_{i,j,c}
$$

For a 224 × 224 input, EfficientNetB0 ends in a 7 × 7 × 1280 map, so g has 1,280 values. Batch normalisation standardises each channel over the mini-batch B, then rescales it with learned γ and β:

$$
\hat{x} = \frac{x - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \qquad y = \gamma \hat{x} + \beta
$$

### 3.4 EfficientNetB0

EfficientNetB0 is built from MBConv blocks (mobile inverted bottlenecks). Each block expands the channels with a 1 × 1 convolution, filters each channel separately with a depthwise convolution, and projects back with another 1 × 1 convolution. A depthwise-separable convolution needs roughly 1/C′ + 1/k² of the operations of a full convolution.

Each block also applies squeeze-and-excitation. It pools the block's feature map to a vector z, then re-weights every channel by a learned gate in (0, 1):

$$
s = \sigma\big(W_2 \, \delta(W_1 z)\big), \qquad \tilde{F}_{\cdot,\cdot,c} = s_c \, F_{\cdot,\cdot,c}
$$

where δ is the Swish activation. The EfficientNet family scales depth d, width w and resolution r together, using d = α^φ, w = β^φ and r = γ^φ with αβ²γ² ≈ 2. B0 is the base network (φ = 0), with about 4.0 million parameters without its classifier, against about 23.6 million for ResNet50.

### 3.5 Transfer learning and fine-tuning

With 2,700 training images, learning a CNN from scratch would overfit, so the ImageNet weights are reused. Training has two phases:

1. **Frozen backbone.** Only the new layers are trained: the 256-unit ReLU projection, dropout and the output layer. Learning rate 10⁻³.
2. **Fine-tuning.** The top 30 backbone layers are unfrozen and trained at a ten times lower learning rate (10⁻⁴), so the pretrained features change gently. Batch-normalisation layers stay frozen, because their running statistics are unreliable with batches of 16.

The preprocessing each backbone expects is built into the model as layers. EfficientNet rescales internally. ResNet50 swaps RGB to BGR and subtracts the ImageNet channel means, done here by a fixed, non-trainable 1 × 1 convolution. All models therefore take raw pixels, and the API needs no backbone-specific code.

## 4. Text branch: word embeddings and recurrent networks

The text branch embeds each caption word with Word2Vec vectors, reads the sequence with a bidirectional GRU (64 units per direction), and projects the result to 128 dimensions. Cross-validation chose this over a bidirectional LSTM and over embeddings learned from scratch (section 7).

### 4.1 Tokenisation and embeddings

A caption becomes a sequence of word indices w₁, …, w\_T, with T = 60 after padding. Index 0 is padding and index 1 stands for unknown words. An embedding layer is a lookup table E ∈ ℝ^{V×d} that maps index w\_t to its row, x\_t = E\[w\_t\] ∈ ℝ^d, with d = 128. Padding positions are masked, so the RNN skips them.

### 4.2 Word2Vec (skip-gram)

Word2Vec learns vectors in which words used in similar contexts lie close together. The skip-gram model predicts the words within a window of 5 around each centre word w\_c. With negative sampling it maximises, for every observed (centre, context) pair:

$$
\log \sigma\!\left(\mathbf{u}_{o}^{\top} \mathbf{v}_{c}\right) + \sum_{i=1}^{k} \mathbb{E}_{w_i \sim P_n(w)} \left[ \log \sigma\!\left(-\mathbf{u}_{w_i}^{\top} \mathbf{v}_{c}\right) \right]
$$

Here v\_c is the centre word's vector, u\_o the context word's vector, and the k = 5 negative words are drawn from a noise distribution P\_n. The objective pulls real context pairs together and pushes random pairs apart.

Word2Vec is trained with gensim on the training captions only: 128 dimensions, window 5, minimum count 2, 20 epochs, one worker so results are reproducible. It covers 56.9% of the final vocabulary; the remaining words are rare ones, which start from small random vectors. The learned neighbours are sensible: the nearest words to "motorcycle" are cycle, motorbike, helmet, scooter and motorcyclist. Rows of E start from these vectors and are then fine-tuned with the classifier.

### 4.3 Recurrent neural networks

An RNN reads the sequence one step at a time and updates a hidden state h\_t that summarises everything read so far:

$$
h_t = \tanh\left(W x_t + U h_{t-1} + b\right)
$$

Training backpropagates through time. Gradients then pass through repeated products of U and of tanh derivatives, so they shrink or grow exponentially with distance. This vanishing or exploding gradient makes long-range dependencies hard to learn, and gated cells were designed to fix it.

### 4.4 LSTM

The LSTM keeps a separate cell state c\_t, controlled by three gates whose values lie in (0, 1). The forget gate f\_t decides what to erase, the input gate i\_t what to write, and the output gate o\_t what to expose:

$$
\begin{aligned}
f_t &= \sigma(W_f x_t + U_f h_{t-1} + b_f) \\
i_t &= \sigma(W_i x_t + U_i h_{t-1} + b_i) \\
o_t &= \sigma(W_o x_t + U_o h_{t-1} + b_o) \\
\tilde{c}_t &= \tanh(W_c x_t + U_c h_{t-1} + b_c) \\
c_t &= f_t \odot c_{t-1} + i_t \odot \tilde{c}_t \\
h_t &= o_t \odot \tanh(c_t)
\end{aligned}
$$

where ⊙ is element-wise multiplication. The cell update is additive. When f\_t ≈ 1, the gradient flows through c\_t almost unchanged, so information survives over many steps.

### 4.5 GRU

The GRU merges the cell and hidden states and uses two gates. The update gate z\_t decides how much of the old state to keep, and the reset gate r\_t how much of it to use when computing the candidate:

$$
\begin{aligned}
z_t &= \sigma(W_z x_t + U_z h_{t-1} + b_z) \\
r_t &= \sigma(W_r x_t + U_r h_{t-1} + b_r) \\
\tilde{h}_t &= \tanh\big(W_h x_t + U_h (r_t \odot h_{t-1}) + b_h\big) \\
h_t &= z_t \odot h_{t-1} + (1 - z_t) \odot \tilde{h}_t
\end{aligned}
$$

The GRU has about three quarters of an LSTM's parameters for the same width. Captions here are short (60 tokens) and the training set small, which favours the lighter cell. That matches the cross-validation result, where the GRU beat the LSTM by 0.022 macro-F1 with Word2Vec embeddings.

### 4.6 Bidirectional encoding

A bidirectional layer runs one GRU from left to right and one from right to left. Their final states are concatenated into the sequence encoding:

$$
\mathbf{t} = \left[\, \overrightarrow{h}_T \, ; \, \overleftarrow{h}_1 \,\right] \in \mathbb{R}^{128}
$$

Both ends of the caption then shape the encoding equally. A 128-unit ReLU layer projects t into the text feature used by the classifier and by fusion.

## 5. Fusion, loss function and optimisation

The fusion model concatenates the 256-dimensional image feature and the 128-dimensional text feature into a 384-dimensional vector. Three fully connected layers (256, 128 and 64 units) then map it to seven logits, one per class.

![Fusion model architecture (selected configuration)](figures/fusion_architecture.png)

The image-only and text-only models share these branches and replace the fusion head with dropout and a 7-unit output layer.

### 5.1 Fusion by concatenation

Let g ∈ ℝ²⁵⁶ be the projected image feature and t ∈ ℝ¹²⁸ the projected text feature. Fusion stacks them:

$$
\mathbf{f} = [\, \mathbf{g} \, ; \, \mathbf{t} \,] \in \mathbb{R}^{384}
$$

Concatenation alone keeps the two sources side by side. A single linear layer on f only adds their contributions, because it splits into one weight block per modality:

$$
W \mathbf{f} + b = W_g \, \mathbf{g} + W_t \, \mathbf{t} + b
$$

The hidden layers create the interactions. Each one computes hₗ = ReLU(Wₗ hₗ₋₁ + bₗ), starting from h₀ = f. After a non-linearity, a unit can respond to combinations, for example "the caption says bike, and the image shows an engine". This is how the head learns correlations between image and text rather than adding up two separate votes. The selected head uses three layers (256, 128 and 64 units). Batch normalisation follows the first layer, and dropout follows each layer (0.3 after the first, 0.15 after the others).

### 5.2 Output layer: sigmoid instead of softmax

The brief suggests a softmax output, which suits single-label problems. Softmax forces the class probabilities to sum to 1:

$$
\mathrm{softmax}(\mathbf{z})_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}
$$

So raising one class lowers all the others, which is wrong when an image shows both a dog and a bicycle. The professor confirmed that either output is acceptable for this project. Because the task is multi-label, each class gets an independent sigmoid, and an image is predicted positive for class k when p\_k ≥ 0.5:

$$
p_k = \sigma(z_k) = \frac{1}{1 + e^{-z_k}}, \qquad k = 1, \dots, 7
$$

### 5.3 Loss: weighted binary cross-entropy

Categorical cross-entropy, used with softmax, scores a single true class: L = −log p\_y. Its multi-label counterpart is binary cross-entropy, summed over independent yes/no decisions. Classes are imbalanced, since each class is positive in only 14–20% of images. Positive examples are therefore weighted by w\_k, computed from the training labels:

$$
w_k = \mathrm{clip}\left(\frac{N^{-}_k}{N^{+}_k},\; 1,\; 10\right)
$$

$$
\mathcal{L} = -\frac{1}{K} \sum_{k=1}^{K} \Big[ w_k \, y_k \log p_k + (1 - y_k) \log (1 - p_k) \Big]
$$

Here N⁺\_k and N⁻\_k are the numbers of positive and negative training images for class k. The loss is computed directly from the logits, which is numerically stable. Its gradient with respect to a logit is simple, and for w\_k = 1 it reduces to the prediction error:

$$
\frac{\partial \mathcal{L}}{\partial z_k} = \frac{1}{K}\Big[ \big(w_k y_k + 1 - y_k\big)\, p_k - w_k y_k \Big] \;\xrightarrow{\,w_k = 1\,}\; \frac{1}{K}\,(p_k - y_k)
$$

### 5.4 Optimisation with Adam

Training minimises the loss with Adam. Adam keeps running averages of the gradient g\_t and of its square, corrects their start-up bias, and scales each parameter's step by its own gradient history:

$$
\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1 - \beta_1)\, g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2)\, g_t^2 \\
\hat{m}_t &= \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t} \\
\theta_t &= \theta_{t-1} - \eta \, \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}
\end{aligned}
$$

The settings are β₁ = 0.9, β₂ = 0.999 and ε = 10⁻⁷. The base learning rate η = 10⁻³ and the batch size of 16 were chosen by random search. Fine-tuning phases use η/10.

### 5.5 Regularisation

Four mechanisms limit overfitting on 2,700 training images:

- **Dropout.** During training each unit is kept with probability 1 − q and scaled by 1/(1 − q), so expected activations match test time. No single unit can be relied on.
- **Early stopping.** Training stops when the loss on the early-stopping images has not improved for two epochs (three in cross-validation), and the best weights are restored.
- **Frozen pretrained layers.** Most backbone weights stay fixed, which limits the number of free parameters.
- **Caption augmentation.** During fusion training, captions are randomly stripped of class words or removed (section 6.5), so the model cannot rely on the caption alone.

## 6. Experimental protocol

All choices were made by cross-validation on train2017. Only the final models were evaluated on val2017, once. Experiments ran on a MacBook Air CPU, which shaped the protocol.

### 6.1 Cached image features

Running EfficientNetB0 over every image for every experiment would take days on a CPU. The frozen backbones were therefore run once over all 3,750 images and their pooled features saved to disk. This took 52 s for EfficientNetB0 (72 images/s) and 106 s for ResNet50 (36 images/s). Model-selection experiments train on these cached vectors, plus the full text branch. One image-only fold then takes about 1 s and one text-only fold 8–22 s. The final models are trained end to end on pixels, with fine-tuning.

### 6.2 Cross-validation

Model selection uses stratified k-fold cross-validation on the 3,000 train2017 images. The strata are the single label, plus one stratum for all multi-label images. Inside each fold, 10% of the fold's training images drive early stopping, and the vocabulary, Word2Vec vectors and class weights are fitted on the rest. The fold's evaluation images therefore never influence its training. Scores are reported as mean ± standard deviation over folds.

| Stage | What it compares | Folds | Selected |
| --- | --- | --: | --- |
| Compare: CNN | EfficientNetB0 vs ResNet50 (image-only) | 5 | EfficientNetB0 |
| Compare: text | LSTM vs GRU × learned vs Word2Vec vs frozen Word2Vec (text-only) | 5 | BiGRU, fine-tuned Word2Vec |
| Search | 20 random fusion heads (learning rate, batch size, depth, width, dropout) | 3 | lr 10⁻³, batch 16, 3 layers, 256 units, dropout 0.3 |
| Robustness | 5 caption-augmentation settings | 5 | see section 9 |
| Final CV | Image-only, text-only and fusion with the chosen settings | 5 | — |

Candidates are ranked by mean macro-F1, with mean mAP breaking ties.

### 6.3 Hyperparameter search

The brief allows grid or random search. A full grid of the five fusion hyperparameters has 324 combinations, so random search samples 20 of them (seed 42):

- **Learning rate:** 10⁻⁴, 3·10⁻⁴ or 10⁻³.
- **Batch size:** 16, 32 or 64.
- **Fusion layers:** 1, 2 or 3.
- **First-layer width:** 128, 256 or 512 units; each later layer halves.
- **Dropout:** 0.2, 0.3, 0.4 or 0.5.

Trial 1 is always the current best head, so the search can only match or improve it. Random search covers many values of each hyperparameter with few trials. That matters when only some hyperparameters matter, as here, where the learning rate dominates.

### 6.4 Two-stage fusion training

Trained end to end, the fusion model overfits through its image branch before the text branch has learned (section 9.1). Two-stage training avoids this:

1. Train the image-only model and the text-only model separately.
2. Copy their branch weights (encoder, projections, embedding, GRU) into the fusion model.
3. Train only the fusion head, with both branches frozen.
4. Unfreeze the branches, except the CNN, and fine-tune everything at a ten times lower learning rate.

In final training, step 1 reuses the image-only and text-only models trained earlier in the same run. Fusion therefore inherits the fine-tuned EfficientNet layers.

### 6.5 Caption augmentation

COCO captions usually name the object, so a fusion model can learn to read the class from the words and ignore the image. During fusion training, each caption is drawn anew every epoch:

- with probability p\_drop it is replaced by "no caption" (a single unknown word);
- otherwise, with probability p\_mask, every class name and common synonym is removed (for example dog, puppy, terrier; motorcycle, motorbike, scooter);
- otherwise it is kept as written.

The early-stopping images keep their original captions. Five settings of (p\_mask, p\_drop) were cross-validated: (0, 0), (0.25, 0), (0.25, 0.1), (0.4, 0.2) and (0.5, 0.3). The chosen setting has the best score on degraded captions among those that lose at most 0.005 macro-F1 on original captions.

### 6.6 Metrics

All scores use a 0.5 threshold on each class probability.

- **Macro-F1:** the F1 score of each class, averaged with equal weight. This is the main metric, because every class counts equally.
- **Micro-F1:** F1 computed from all label decisions pooled together.
- **Mean average precision (mAP):** the area under each class's precision-recall curve, averaged over classes. It does not depend on the threshold.
- **Exact-match accuracy:** the share of images whose seven labels are all correct, the strictest metric.

For class k with precision P\_k and recall R\_k:

$$
F1_k = \frac{2 P_k R_k}{P_k + R_k}, \qquad \text{macro-F1} = \frac{1}{K} \sum_{k=1}^{K} F1_k
$$

Differences on val2017 are tested with a paired bootstrap: 2,000 resamples of the 750 images, the same resample used for both models, giving a 95% interval for the difference.

## 7. Results: model selection

Cross-validation selected EfficientNetB0 for the image branch (macro-F1 0.730) and a bidirectional GRU on fine-tuned Word2Vec embeddings for the text branch (macro-F1 0.852).

![Model selection: macro-F1 over 5 folds of train2017](figures/model_selection_cv.png)

**CNN.** EfficientNetB0 beats ResNet50 by 0.028 macro-F1 and 0.018 mAP, with less variance across folds, despite having about a sixth of ResNet50's parameters. Its ImageNet features transfer better to these seven classes.

**Embeddings.** Word2Vec beats embeddings learned from scratch for both RNN types, by 0.023 (LSTM) and 0.044 (GRU) macro-F1. Pretraining on the captions themselves places synonyms close together (bike, bicycle; puppy, dog), which a classifier fitted on 2,160 images per fold cannot learn alone. Frozen and fine-tuned Word2Vec are close. Fine-tuning gives the best macro-F1 (0.852) and freezing gives the best mAP (0.926) and lower variance.

**RNN.** With Word2Vec, the GRU beats the LSTM by 0.022 macro-F1 (fine-tuned) and 0.019 (frozen). With learned embeddings they tie (0.808 vs 0.807).

**Fusion head (random search, 3 folds).** The best four of 20 trials lie within 0.002 macro-F1 of each other (0.853–0.855), and all four use a learning rate of 10⁻³. The learning rate dominates: all six trials at 10⁻⁴ score lower (0.78–0.84), as they converge slowly before early stopping ends them. Depth, width and dropout change the score by less than the fold-to-fold variation. The selected head is 3 layers of 256, 128 and 64 units, dropout 0.3 and batch size 16 (0.855 ± 0.009 macro-F1, 0.925 mAP), but it is not a decisive winner over simpler heads.

## 8. Results: held-out evaluation on val2017

On the 750 held-out val2017 images, fusion scores 0.858 macro-F1 and 0.931 mAP, ahead of text-only by 0.002 and of image-only by 0.108. Only the gap to image-only is statistically significant.

| Model | Macro precision | Macro recall | Macro-F1 | Micro-F1 | mAP | Exact match |
| --- | --: | --: | --: | --: | --: | --: |
| Image-only (EfficientNetB0) | 0.683 | 0.837 | 0.750 | 0.742 | 0.854 | 0.559 |
| Text-only (BiGRU + Word2Vec) | 0.838 | 0.880 | 0.856 | 0.843 | 0.929 | 0.743 |
| Fusion (two-stage) | 0.836 | 0.887 | **0.858** | **0.845** | **0.931** | **0.745** |

These scores agree with cross-validation on train2017: 0.716 ± 0.006, 0.846 ± 0.014 and 0.858 ± 0.014 macro-F1 for image, text and fusion. The selection procedure did not overfit its folds. Retraining the fusion model from the same configuration reproduced every metric to four decimals, so the pipeline is deterministic.

All three models favour recall over precision. The positive-class weights (about 4–6×) push predictions towards "present". Per-class thresholds could trade some of that recall for precision (section 10).

![F1 per class on val2017](figures/per_class_f1_val2017.png)

Cats and horses are easy for every model. Bicycle is hardest for all three: bicycles are often small, partly hidden, or parked in the background of street scenes, and captions describe them less consistently. Fusion helps most where the caption is vaguer than the picture: bicycle +0.016 and motorcycle +0.011 F1 over text. Dog is the exception, where fusion loses 0.042 F1 against text because it predicts dog more often (precision 0.87 vs 0.95).

**Is the difference real?** A paired bootstrap resamples the 750 test images 2,000 times and scores both models on each resample:

| Comparison | Macro-F1 difference \[95% CI\] | mAP difference \[95% CI\] | Resamples favouring the first model (F1 / mAP) |
| --- | --- | --- | --: |
| Fusion vs text-only | +0.002 \[−0.010, +0.014\] | +0.002 \[−0.004, +0.008\] | 64% / 74% |
| Fusion vs image-only | +0.109 \[+0.090, +0.128\] | +0.077 \[+0.061, +0.093\] | 100% / 100% |
| Text-only vs image-only | +0.107 \[+0.085, +0.129\] | +0.075 \[+0.057, +0.094\] | 100% / 100% |

With complete captions, fusion and text are statistically tied. Both clearly beat the image-only model.

**Fine-tuning.** Unfreezing the top 30 EfficientNet layers did not improve the image model. The early-stopping loss rose from 0.502 to 0.526 within two epochs, so the frozen weights were kept. With 2,700 images, the ImageNet features are already near what this setup can extract.

## 9. Discussion: what fusion adds

Fusion's value in this project is robustness, not peak accuracy. With complete captions it ties the text model. When captions lose their class words or disappear, it falls back on the image and stays far above text alone.

### 9.1 Modality imbalance: why end-to-end fusion fails

Trained end to end, the fusion model is worse than text alone: 0.757 ± 0.022 macro-F1 in cross-validation, against 0.846 for text-only and 0.858 for two-stage fusion. The best of 20 end-to-end search trials reached only 0.772.

The training curves show why. On a diagnostic fold, the end-to-end model's training loss fell from 0.81 to 0.04 within seven epochs, while the early-stopping loss bottomed out at epoch 4 and then rose. The image branch reaches 1,280 rich, pretrained features and fits the training set fastest. Early stopping halts the whole model there, before the text branch has learned. Text-only training needed 6–9 epochs to converge. Longer patience did not help, because the image branch keeps overfitting meanwhile.

This is a known failure of joint multimodal training. Wang et al. (2020) show that multimodal networks often underperform their best single modality because the modalities overfit and generalise at different rates. Wu et al. (2022) describe the same effect as greedy learning: the network relies on whichever modality it learns fastest. Two-stage training sidesteps it, because each branch is trained to its own best stopping point before the head learns to combine them. The gain is +0.10 macro-F1, larger than any architecture or hyperparameter choice in this project.

### 9.2 Caption robustness

COCO captions are written to describe the image, and 642 of the 750 test captions contain a class name or synonym. A text model can therefore read the answer, which explains why text alone beats the image model by 0.107 macro-F1. To measure what each model takes from the image, the trained models were re-evaluated with every class word removed, and with no caption at all.

![Macro-F1 under three caption conditions on val2017](figures/caption_robustness_val2017.png)

The text model depends on the class words: without them it loses 0.33 macro-F1, and with no caption it predicts almost nothing (0.047). Fusion loses only 0.13 and 0.12. Without class words, fusion keeps 0.728 and with no caption 0.735, close to the image model's 0.750. The image branch carries the prediction when the text fails.

Fusion still ends about 0.02 below image-only in both degraded conditions. It was trained only on complete captions, so it gives the text branch weight that a degraded caption no longer deserves. Caption augmentation (section 6.5) targets exactly this gap.

### 9.3 Caption augmentation: a robustness trade-off

Caption augmentation makes fusion more robust, but at a cost on complete captions, so it was not adopted. Five settings were cross-validated on train2017. Each was scored with the original captions, with class words removed, and with no caption:

| Augmentation (p\_mask / p\_drop) | Original captions | Class words removed | No caption |
| --- | --: | --: | --: |
| None (selected model) | **0.858** | 0.681 | 0.673 |
| 0.25 / 0 | 0.842 | 0.736 | 0.697 |
| 0.25 / 0.1 | 0.838 | 0.743 | 0.725 |
| 0.4 / 0.2 | 0.832 | **0.748** | 0.728 |
| 0.5 / 0.3 | 0.825 | 0.746 | **0.733** |

All values are macro-F1, the mean over 5 folds. For reference, image-only scores 0.716 in every condition, and text-only 0.846 with original captions.

Augmentation raises degraded-caption scores by up to 0.067 (class words removed) and 0.060 (no caption). The augmented fusion models then beat the image-only model even when the caption is useless, which the unaugmented model does not. The price is 0.016–0.033 macro-F1 on complete captions, enough to drop below text-only.

The selection rule, fixed before the study, allowed at most 0.005 loss on original captions. No setting qualified, so the unaugmented model remains the final one. The right choice depends on the deployment:

- **Captions reliable and complete** (as in COCO): use the unaugmented model, which has the best accuracy.
- **Captions often missing or vague** (user uploads, alt text): use a moderately augmented model (p\_mask 0.4, p\_drop 0.2), which gives up 0.026 macro-F1 on full captions for 0.05–0.07 on degraded ones.

The project's API already follows this logic in a simpler way. Its primary prediction comes from the image-only model, and text-only and fusion predictions are added only when a caption is supplied.

## 10. Limitations and future work

The main limitation is that COCO captions are written by annotators to describe the image, so they name the object far more reliably than real-world text would. That favours the text model and hides the value of fusion. The robustness study (section 9) is only a partial proxy for noisier text.

- **Small subset.** 3,750 images and seven classes are a small slice of COCO. On 750 test images, differences under about 0.01 macro-F1 cannot be separated from chance (section 8).
- **Label noise.** Labels come from instance annotations, which include tiny or occluded objects. Image 1315, for example, is labelled bus for a barely visible bus. The image model is penalised for missing such objects, and captions rarely mention them.
- **Fixed threshold.** Every class uses p ≥ 0.5. The image model's bicycle precision of 0.54 at 0.83 recall suggests per-class thresholds, tuned on the early-stopping images, would raise F1.
- **CPU budget.** Model selection used frozen, cached features. Fine-tuning covered only the top 30 EfficientNet layers for two epochs, without image augmentation. Fine-tuning brought no gain here, and longer fine-tuning with augmentation on a GPU might change that.
- **One training seed.** Cross-validation measures variation across data splits, but each final model was trained once. Several seeds would show how much the final scores vary from run to run.
- **Small embedding corpus.** Word2Vec was trained on about 13,500 caption sentences and covers 57% of the vocabulary. GloVe, trained on billions of words, or contextual embeddings such as BERT, both named in the brief, are natural next steps.
- **Simple fusion.** Concatenation with fully connected layers, as the brief prescribes, lets the head weigh the modalities but not attend between them. Cross-modal attention or contrastively pretrained image-text encoders (such as CLIP) are stronger alternatives.

## 11. Reproducibility and references

Every result in this report can be regenerated from the [project repository](https://github.com/dnagaraju271/multimodal-image-text-classification). Each command writes its results to results/ and its log to logs/, and all random seeds are fixed.

| Component | Version or setting |
| --- | --- |
| Hardware | MacBook Air, Apple Silicon, CPU only |
| Python | 3.12.15 |
| TensorFlow / Keras | 2.21.0 |
| NumPy / pandas / scikit-learn | 2.5.5 / 3.1.1 / 1.9.1 |
| gensim | 4.4.0 |
| Seeds | 42 (train sampling, splits, training); 43 (val sampling) |

The pipeline runs in this order:

1. `python -m src.data_pipeline --max-train-images 3000 --max-val-images 750` — sample and download the dataset.
2. `python -m src.features --backbones efficientnetb0 resnet50` — cache pooled CNN features.
3. `python -m src.experiments_fast compare` — compare CNNs, RNNs and embeddings.
4. `python -m src.experiments_fast search` — random search of the fusion head.
5. `python -m src.experiments_fast robust` — caption-augmentation study.
6. `python -m src.experiments_fast cv` — final 5-fold cross-validation.
7. `python -m src.train --config results/experiments/best_config.json --epochs 12 --fine-tune` — train the final models and evaluate on val2017.
8. `python -m src.analysis` — bootstrap intervals and caption-robustness test.

The test suite (`python -m pytest -q`, 33 tests) checks the model shapes, weight loading, embedding alignment, split integrity and caption augmentation.

**References**

- Lin, T.-Y. et al. (2014). Microsoft COCO: Common Objects in Context. ECCV. arXiv:1405.0312.
- Tan, M. and Le, Q. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. ICML. arXiv:1905.11946.
- He, K. et al. (2016). Deep Residual Learning for Image Recognition. CVPR. arXiv:1512.03385.
- Sandler, M. et al. (2018). MobileNetV2: Inverted Residuals and Linear Bottlenecks. CVPR. arXiv:1801.04381.
- Hu, J. et al. (2018). Squeeze-and-Excitation Networks. CVPR. arXiv:1709.01507.
- Mikolov, T. et al. (2013). Distributed Representations of Words and Phrases and their Compositionality. NeurIPS. arXiv:1310.4546.
- Hochreiter, S. and Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation 9(8).
- Cho, K. et al. (2014). Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation. EMNLP. arXiv:1406.1078.
- Kingma, D. and Ba, J. (2015). Adam: A Method for Stochastic Optimization. ICLR. arXiv:1412.6980.
- Ioffe, S. and Szegedy, C. (2015). Batch Normalization. ICML. arXiv:1502.03167.
- Srivastava, N. et al. (2014). Dropout: A Simple Way to Prevent Neural Networks from Overfitting. JMLR 15.
- Bergstra, J. and Bengio, Y. (2012). Random Search for Hyper-Parameter Optimization. JMLR 13.
- Wang, W., Tran, D. and Feiszli, M. (2020). What Makes Training Multi-Modal Classification Networks Hard? CVPR. arXiv:1905.12681.
- Wu, N. et al. (2022). Characterizing and Overcoming the Greedy Nature of Learning in Multi-modal Deep Neural Networks. ICML. arXiv:2202.05306.
