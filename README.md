# Emotion Classifier - FER-2013

Computer vision coursework project. I trained a CNN to classify facial expressions
into 7 emotions on the FER-2013 dataset, and then spent most of my time digging
into *why* the model keeps mixing up fear and sadness specifically.

## What this is

Most of the public notebooks for FER-2013 just report one accuracy number and
stop. I wanted to understand the mistakes, not just measure them, so this project
is really two parts:

1. Train a small CNN (and a classical HOG + SVM baseline for comparison) to
   classify the 7 emotions.
2. Figure out why fear gets predicted as sad so much more than sad gets
   predicted as fear.

The second part turned out to be the more interesting one. The model misreads a
fear face as sad about 2.4x more often than it misreads a sad face as fear, and
that pattern holds up across different random seeds and even on the test images
I didn't look at until the very end.

## Dataset

[FER-2013](https://www.kaggle.com/datasets/msambare/fer2013) - 35,887 48x48
grayscale face images, 7 classes (angry, disgust, fear, happy, neutral, sad,
surprise). It's split into `Training` (28,709 images), `PublicTest` (3,589) and
`PrivateTest` (3,589).

The dataset isn't included in this repo since it's hosted on Kaggle. To run this
yourself:

1. Download `archive.zip` from the link above (you'll need a free Kaggle account).
2. Unzip it so the folders look like
   `Dataset- FER 2013/archive/{train,test}/<emotion>/*.jpg`, or change the `ROOT`
   variable in the notebook / `run_experiments.py` to wherever you put it.

## Files

| File | What it is |
|---|---|
| `fer2013_fear_sadness_study.ipynb` | Main notebook, already run with all outputs |
| `fer_lib.py` | Data loading, the CNN, training loop, metrics |
| `fer_viz.py` | Plotting helpers so the charts in the notebook aren't ugly |
| `run_experiments.py` | Script that trains everything and saves it to `artifacts/` |
| `artifacts/` | My trained model checkpoints, already included so you don't have to retrain |

## How to run it

```bash
uv venv --python 3.12 .venv
VIRTUAL_ENV=.venv uv pip install torch torchvision numpy pandas matplotlib \
    seaborn scikit-learn scikit-image pillow scipy jupyter ipykernel

python run_experiments.py          # trains everything, takes about an hour on a laptop GPU
jupyter lab fer2013_fear_sadness_study.ipynb
```

The notebook checks `artifacts/` first and just loads my saved runs instead of
retraining, since they're already in this repo. Delete that folder if you want
to retrain from scratch.

## A couple of things I did differently than most tutorials

**I kept the original train/validation/test split instead of merging it.**
FER-2013 actually comes with three parts - `Training`, `PublicTest`, and
`PrivateTest` - and you can tell which image belongs to which from the filename.
A lot of tutorials just lump `PublicTest` and `PrivateTest` together into one
"test set," but that means you end up tuning your model partly on the same data
you're using to report your final number. I used `PublicTest` only for picking
my best epoch, and didn't touch `PrivateTest` until the very end, to check my
results weren't just overfit to the validation set.

**I checked for duplicate images across splits.** While poking around the data I
found over 1,500 groups of pixel-identical images, and more than 500 of those
show up in both the training set and a test set. If the exact same photo is in
both your training and test data, your model can just memorize it instead of
actually learning anything, which inflates your accuracy without you noticing.
I removed those duplicates from the training set (leaving the test sets alone so
my numbers are still comparable to other people's).

## What I found

I went through four possible explanations for why fear keeps getting mistaken
for sad, and tried to rule them out one at a time instead of just guessing:

| Possible explanation | How I tested it | What I found |
|---|---|---|
| Fear and sad just look similar pixel-for-pixel | Compared raw pixel distances between every pair of classes | No - fear/sad isn't even in the top 15 closest pairs by raw pixels |
| It's just because there are slightly more sad images in training | Re-trained with a correction for class imbalance | Partial at best - the imbalance only explains a 1.2x effect, not the 2.4x I'm seeing, and correcting for it barely helps |
| It's something specific to how my CNN is built | Trained a completely different model (HOG features + linear SVM, no deep learning at all) | No - the same pattern shows up there too, even though that model is 20+ points less accurate overall |
| The model's internal representation of fear and sad genuinely overlaps | Looked at the model's internal feature space and compared it to pixel space | Yes - fear and sad go from being a pretty average pair in raw pixels to being the single most similar pair of all 21 class combinations once the model has learned its own features |

The thing I found most interesting, though, didn't need a model at all. Since
FER-2013 has duplicate images, I could check cases where the *exact same photo*
appears twice in the dataset with two *different* human-given labels. That's
basically a free way to see which emotions people themselves get confused about,
since nobody labeled these images twice on purpose. Fear shows up in half of all
these label disagreements, despite only being about 14% of the dataset. So some
of this isn't just my model being bad - people aren't totally sure what an
unambiguous "fear" face looks like either.

## Limitations

- I tried to check *where* on the face the model is looking when it mixes up
  fear and sad (brow vs. mouth region), based on an idea from facial-expression
  psychology, but that part of the analysis came back pretty inconclusive. I'm
  being upfront about that instead of leaving it out.
- I only ran 3 random seeds, which is enough to show the pattern isn't a fluke,
  but not enough to make a strong claim about how much it varies run to run.
- I only compared one CNN architecture against one classical baseline. A bigger
  or pretrained model might behave differently.
- This is a project about one specific dataset's labels, not a claim about how
  people actually express fear and sadness in real life. FER-2013 is scraped
  from the web and the labels are known to be noisy.
