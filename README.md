# Palette | Predicting painting prices at auction

This research code compares the predictive value of painting dimensions with that of pre-sale estimates. It also measures saturation, brightness, texture and contrast in a separate collection of listing photos. The listing amounts are distinct from transaction prices.

## Reproduce locally

Use Python 3.12 and run these commands from the repository folder in a clean virtual environment.

    python -m pip install -r requirements.txt
    python extract.py
    python analyze.py
    python benchmark.py

The first script retrieves two Hong Kong auction files and a separate image archive of about 385 MB. It checks the input hashes before processing. The source hosts may require login or change access. For manual downloads, put the exact referenced copies in input/ as christies.csv, sothebys.csv and images.zip. Run extract.py again. Do not disable the input checks.

The second script writes estimates, comparisons and test predictions to results/. The final script compares forecasts on the same sales and runs an artist-level bootstrap. Benchmark inputs are cached in input/estimates.csv and input/training.csv. If changing sources or sample definitions, rerun in a clean folder.

## Sources

- [Hong Kong auction records](https://github.com/solaris-2578/Art-Auction-Price-Prediction/tree/4bb1585d06595bba8cac70da0d22fccfb0251a0f/Data/01_DataWrangling), compiled by solaris-2578 from askART.
- [Art Price Dataset](https://www.kaggle.com/datasets/flkuhm/art-price-dataset), Fl.Kuhm, version 1. Changes during processing include recoding, cropping and extracting image features. Derived image data retain [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

OpenAI’s ChatGPT generated the initial scripts and analysis design. This repository contains code and instructions only. Check the source terms before sharing any downloaded data or outputs.
