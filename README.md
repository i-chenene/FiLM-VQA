# FiLM: Feature-wise Linear Modulation

![Lines run from the question "What color is the cube?" past a sphere and a cylinder to a blue cube. The answer is "blue".](assets/film-vqa.png)

"What color is the cube?" and "How many objects are there?" need different information from the same image. [FiLM](https://arxiv.org/abs/1709.07871) (Perez et al., 2017) is a simple way to condition a CNN on the question: it scales and shifts each feature map with values predicted from the text.

Valentin Porlier and I implemented it in PyTorch and tested it in three settings: visual question answering on Sort-of-CLEVR, then on CLEVR, and style transfer, where the condition is a painting instead of a question. A Streamlit app lets you try the Sort-of-CLEVR and style transfer models.

## The idea

For an image $i$ and a channel $c$, a FiLM layer computes

$$\text{FiLM}(F_{i,c}) = \gamma_{i,c} \cdot F_{i,c} + \beta_{i,c}$$

where $\gamma_{i,c}$ and $\beta_{i,c}$ come from a second network that reads the question, the FiLM generator.

Batch normalization already learns a scale and a shift for each channel, but they are the same for every input. FiLM makes them depend on the question. A $\gamma$ close to 0 switches a channel off, a large one brings it out, and $\beta$ controls how much of it passes the next ReLU. This takes only two numbers per channel, whatever the size of the image.

For question answering, we predict $\Delta\gamma$ and use $\gamma = 1 + \Delta\gamma$. The layer starts close to the identity, which keeps the gradients stable at the beginning of training.

## Sort-of-CLEVR

[Sort-of-CLEVR](https://www.kaggle.com/datasets/gruberpatrick/sortofclevr) is a 2D dataset of colored squares and circles. The questions are about shape, color and position, with 11 possible answers.

We wrote our own light model for it, in [`sortofclevr/model.py`](sortofclevr/model.py): four strided convolutions, four residual blocks with FiLM, global max pooling and an MLP. In each block, FiLM replaces the affine parameters of the batch normalization. We add two coordinate channels to the features, since many questions are about positions. The question is already encoded as 10 numbers, so one linear layer per block is enough to predict $\gamma$ and $\beta$.

The model reaches **94.2% accuracy** on the validation set after 10 epochs.

## CLEVR

[CLEVR](https://cs.stanford.edu/people/jcjohns/clevr/) has about 700,000 questions on 3D scenes. Many of them need several reasoning steps, such as comparing or counting objects. We adapted [the authors' code](https://github.com/ethanjperez/film) in [`clevr/`](clevr). A pretrained ResNet-101 extracts the image features, a GRU encodes the question, and four FiLM blocks combine them.

Our best checkpoint gets **51.2%** on 1,000 validation questions, against 97.7% in the paper. That's the level of the paper's CNN+LSTM baseline (52.3%), so the model hasn't learned to reason about the scene. Training and validation accuracy both level off around 50%, which points to underfitting. These are the main differences with the paper:

| | Our run | Paper |
| --- | ---: | ---: |
| GRU hidden size | 256 | 4,096 |
| Training | under 4 epochs | up to 80 epochs |
| Batch normalization | no | yes |

In the paper's ablations, the model still reaches 93.7% without batch normalization. The size of the GRU and the length of the training are therefore the most likely causes.

## Style transfer

The condition doesn't have to be a question. Following [Ghiasi et al. (2017)](https://arxiv.org/abs/1705.06830), we used a painting. A frozen Inception-v3 encodes it, a small MLP predicts $\gamma$ and $\beta$, and they modulate the instance-normalized features of an encoder-decoder. This is conditional instance normalization, the same idea as FiLM. A whole style comes down to 2,758 numbers.

The network, in [`style_transfer/model.py`](style_transfer/model.py), is trained with perceptual losses on VGG-16 features: a distance between activations for the content, and between Gram matrices for the style. We used 10,000 photos from ImageNet and 6,000 paintings from WikiArt, in six styles. The paper uses about 80,000 paintings, and our results are clearly behind.

## Run the app

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

The interface is in French. The data and weights are on [Google Drive](https://drive.google.com/drive/folders/1iDCvrEsCxbZnzT8MIaPBQtsrr4NGieKj). The Sort-of-CLEVR and style transfer pages each have a button to download theirs, about 200 MB and 400 MB. The CLEVR page only shows the curves of our run, since the dataset takes 18 GB.

## Reproduce the CLEVR run

You need a CUDA GPU, [CLEVR v1.0](https://cs.stanford.edu/people/jcjohns/clevr/) extracted in `CLEVR_v1.0/`, and about 56 GB for the image features.

```bash
# Encode the questions
python -m clevr.scripts.preprocess_questions \
  --input_questions_json CLEVR_v1.0/questions/CLEVR_train_questions.json \
  --output_h5_file clevr/data/train_questions.h5 \
  --output_vocab_json clevr/data/vocab.json
python -m clevr.scripts.preprocess_questions \
  --input_questions_json CLEVR_v1.0/questions/CLEVR_val_questions.json \
  --input_vocab_json clevr/data/vocab.json \
  --output_h5_file clevr/data/val_questions.h5

# Extract the ResNet-101 features
python -m clevr.scripts.extract_features --data-dir CLEVR_v1.0 --split train --max-images 70000
python -m clevr.scripts.extract_features --data-dir CLEVR_v1.0 --split val --max-images 1000

# Train
python -m clevr.scripts.train_model --model_type FiLM \
  --train_features_h5 CLEVR_v1.0/features_train.h5 \
  --val_features_h5 CLEVR_v1.0/features_val.h5 \
  --checkpoint_path clevr/data/film_checkpoint.pth \
  --num_val_samples 1000 --checkpoint_every 5000 --loader_num_workers 0
```

These are the settings of our run, which we stopped after 40,000 iterations. The authors' settings are in [`film.sh`](clevr/scripts/train/film.sh).

## References

- Perez et al. (2017). [FiLM: Visual Reasoning with a General Conditioning Layer](https://arxiv.org/abs/1709.07871). Code: [ethanjperez/film](https://github.com/ethanjperez/film).
- Johnson et al. (2017). [CLEVR: A Diagnostic Dataset for Compositional Language and Elementary Visual Reasoning](https://arxiv.org/abs/1612.06890).
- Ghiasi et al. (2017). [Exploring the structure of a real-time, arbitrary neural artistic stylization network](https://arxiv.org/abs/1705.06830).

## Authors

- **Iliès Chenene**
- **Valentin Porlier**

## License

The code in [`clevr/`](clevr) is adapted from [ethanjperez/film](https://github.com/ethanjperez/film) and keeps its license, [CC BY-NC 4.0](clevr/LICENSE): you can reuse it with credit, but not commercially. The CLEVR dataset has its own license, [CC BY 4.0](clevr/data/LICENSE.txt).
