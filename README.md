# 🦉 NocturnAI: Birds of the Shadows

**Live app:** https://nocturnai.streamlit.app

NocturnAI identifies **8 owls and nightjars of Central India** from a night recording: Spotted Owlet, Jungle Owlet, Indian Scops Owl, Indian Eagle-Owl, Brown Fish Owl, Mottled Wood Owl, Indian Nightjar and Jungle Nightjar.

Upload or record a sound (or try one of 5 sample calls) and it shows the top 3 species with confidence, a timeline of when each bird called, the 3-second clip it relied on most, a spectrogram, and (optionally) a location check. A **Night survey** mode analyzes many recordings at once and exports a CSV.

## How it works
1. **Data:** 370 recordings from [Xeno-canto](https://xeno-canto.org) (up to 60 per species, quality A–C).
2. **Features:** each recording is cut into 3-second pieces, and [BirdNET](https://github.com/kahst/BirdNET-Analyzer) turns each piece into 1,024 numbers (an embedding).
3. **Classifier:** logistic regression on the embeddings, weighted so every species counts equally.
4. **Final answer:** the average of my classifier and BirdNET's own scores for the 8 species. Below 60% confidence it says "Not sure".

## Results
Every recording was tested once, by a model that had never heard that recordist (5-fold cross-validation grouped by recordist).

| Method | Accuracy | Balanced accuracy |
|---|---|---|
| BirdNET alone (8 species) | 88.9% | 82.6% |
| My classifier alone | 84.1% | 76.8% |
| **NocturnAI (combined)** | **89.2%** | **83.1%** |
| NocturnAI, confident answers only (≥ 0.6, 85% of recordings) | 96.2% | |
| Recordings newer than BirdNET's training data (XC > 850000) | 79.2% | |

- My classifier alone did **not** beat BirdNET (p = 0.002), and combining them gave no significant gain (p = 1.0).
- Weakest species: Indian Eagle-Owl and Brown Fish Owl, often confused with Mottled Wood Owl.

### Finding: BirdNET's location filter fails in India
BirdNET removes species its range model considers unlikely at a place and week (score < 0.03). On these recordings, it removed the species that was actually calling in **43% of Indian recordings**, against **0%** in Sri Lanka, Thailand, Nepal and China. Mottled Wood Owl (81%), Jungle Nightjar (79%) and Indian Scops Owl (51%) were hit hardest. NocturnAI therefore shows the location check but never uses it to hide a bird.

## Files
| File | What it is |
|---|---|
| `streamlit_app.py` | The website |
| `content.json` | Names, Hindi names, field notes and About text |
| `config.json` | Model settings |
| `night_bird_classifier.joblib` | The trained classifier |
| `samples/` | 5 sample calls (21 s excerpts from Xeno-canto, CC BY-NC-SA, credited in `samples.json` and in the app) |
| `requirements.txt`, `packages.txt` | Python and system packages for Streamlit Cloud |
| `Night_Bird_Detector.ipynb` | The Colab notebook: data download, BirdNET features, training and testing |

Run locally: `pip install -r requirements.txt` then `streamlit run streamlit_app.py`.

## Credits and licence
Recordings: Xeno-canto and its recordists (mostly CC BY-NC-SA). Sound features: BirdNET by the Cornell Lab of Ornithology and Chemnitz University of Technology (CC BY-NC-SA 4.0). Because of these, this project is shared under **CC BY-NC-SA 4.0** for non-commercial use.

Built by Abhyuday Singh Parihar · [ORCID 0009-0007-5093-5233](https://orcid.org/0009-0007-5093-5233)
