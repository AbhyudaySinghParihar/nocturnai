# Model Card: NocturnAI

This card follows the format from Mitchell et al., "Model Cards for Model Reporting" (2019). It describes what NocturnAI is for, how it was tested, and where it can go wrong.

## 1. Model details

- **Developer:** Abhyuday Singh Parihar, Indore, India
- **Version:** 1.0, December 2026
- **Type:** audio classifier for 8 species of owls and nightjars
- **How it works:** each recording is cut into 3-second pieces at 48 kHz. BirdNET V2.4 (Cornell Lab of Ornithology and Chemnitz University of Technology) turns each piece into 1,024 numbers (an embedding). A weighted logistic regression (scikit-learn, C = 1.0) reads those numbers. Its scores are averaged 50/50 with BirdNET's own scores for the same 8 species, and the recording's answer comes from the pieces where a bird is calling.
- **Output:** the top 3 species with confidence. Below 0.6 confidence, the app answers "Not sure".
- **Species:** Spotted Owlet, Jungle Owlet, Indian Scops Owl, Indian Eagle-Owl, Brown Fish Owl, Mottled Wood Owl, Indian Nightjar, Jungle Nightjar
- **License:** CC BY-NC-SA 4.0, because the recordings and BirdNET use that license
- **Code:** https://github.com/AbhyudaySinghParihar/nocturnai
- **Live app:** https://nocturnai.streamlit.app

## 2. Intended use

**Who it is for:** birders, survey teams and forest staff in Central India who hear owls and nightjars at night but rarely see them.

**What it is for:** a first identification of 8 owls and nightjars from a recording. You can upload a file or record from your microphone, and the app listens to the first two minutes. Night survey mode checks a whole night's recordings at once and exports a CSV. Every answer should be checked by ear using the 3-second clip the app relied on.

**Out of scope:**
- Any species other than the 8 listed in section 1
- Official survey records or reports with no human check
- Daytime birds, and places far outside South Asia

## 3. Factors

These are the things that change how well the model works:

- **Species.** Some species are easier than others. Indian Eagle-Owl and Brown Fish Owl are the weakest.
- **Recording age.** Recordings uploaded more recently to Xeno-canto (ID above 850000) are harder for both BirdNET and NocturnAI than older ones.
- **Country.** The training recordings come from India and nearby countries, including Sri Lanka, Nepal, Thailand and China. Calls may differ between regions.
- **Recording quality.** Xeno-canto recordings are usually made with good microphones and chosen by birders. A phone recording in a noisy forest at night may be harder.
- **Location data.** BirdNET's location filter behaves very differently in India than elsewhere (see section 8).

## 4. Metrics

- **Accuracy:** the share of recordings named correctly.
- **Balanced accuracy:** the average accuracy across the 8 species, so each species counts equally. I report it because overall accuracy can look good while rare species do badly.
- **Accuracy on confident answers:** how often the model is right when it is at least 0.6 confident, and what share of recordings get such an answer. This matters because the app says "Not sure" below that line.
- **McNemar's test:** checks whether two models' differences on the same recordings are bigger than chance.

## 5. Evaluation data

- The same 370 Xeno-canto recordings as the training data, tested with **5-fold cross-validation grouped by recordist**. Every recording was tested once, by a model that had never heard anything from that recordist.
- I grouped by recordist because one person often uploads several recordings of the same bird with the same microphone. If those recordings were split between training and testing, the model could recognize the recordist instead of the bird, and the scores would look better than they really are.
- The regularization strength C was chosen inside each training fold (grouped by recordist again), never using the test fold.
- **Limitation:** none of these are recordings made by real users of the app. See section 9.

## 6. Training data

- **Source:** Xeno-canto, up to 60 recordings per species, quality A to C, downloaded with the Xeno-canto API.
- **Size:** 370 recordings, cut into 4,059 three-second pieces. Only the first 60 seconds of each recording were used for training.
- **Piece selection:** pieces where BirdNET gave any of the 8 species a score of at least 0.1. If a recording had none, its top 3 pieces were used.
- **Weights:** each piece was weighted by 1 / (pieces in its recording × recordings of its species), so every species counts equally, however many recordings it has.

## 7. Quantitative analyses

All results are from the grouped cross-validation above, one answer per recording.

| Method | Accuracy | Balanced accuracy |
|---|---|---|
| BirdNET alone (8 species) | 88.9% | 82.6% |
| My classifier alone | 84.1% | 76.8% |
| **NocturnAI (combined)** | **89.2%** | **83.1%** |

- My classifier alone was worse than BirdNET (McNemar p = 0.002). Combined, NocturnAI and BirdNET were not significantly different (p = 1.0). So the combined model matches BirdNET on these 8 species. It does not beat it.
- **Confident answers:** at 0.6 confidence or above, NocturnAI was right 96.2% of the time, and 85.4% of recordings got a confident answer.

**By recording age:**

| Recordings | n | BirdNET | My classifier | NocturnAI |
|---|---|---|---|---|
| Older (XC ID up to 850000) | 245 | 94.7% | 89.4% | 94.3% |
| Newer (XC ID above 850000) | 125 | 77.6% | 73.6% | 79.2% |

The drop on newer recordings is the biggest warning sign in these results. BirdNET may have been trained on some of the older recordings, which would make its older scores look better than they would on new sound.

**Most common mistake:** 9 of 22 Indian Eagle-Owl recordings were called Mottled Wood Owl. Both are large owls with deep calls.

**BirdNET's location filter (by country):** BirdNET hides species that its range model scores below 0.03 for that place and week. On recordings with a location, it hid the species that was actually calling in **43% of Indian recordings**, against **0%** for Sri Lanka, Thailand, Nepal and China. The worst hit were Mottled Wood Owl (81%), Jungle Nightjar (79%) and Indian Scops Owl (51%).

## 8. Ethical considerations

**Bias in BirdNET's location filter.** BirdNET checks a range map and hides species that look unlikely at your location and time of year. In recordings from India, this hid the bird that was actually calling 43% of the time. It never did in Sri Lanka, Thailand, Nepal or China. The likely reason is that the range maps have fewer bird records from India to learn from, especially of night birds, which most birders hear rather than see. A filter built on those records makes common Indian owls look rare. So NocturnAI shows the location check but never uses it to hide a bird.

**Harm from wrong answers.** A wrong answer could put a false species into a survey record, or make someone miss a bird that was really there. To reduce this, NocturnAI:
- says "Not sure" instead of guessing when confidence is below 60%
- plays the exact clip it relied on, so a person can check the call by ear
- shows its confidence and its top 3 species, not just one name
- links a feedback form, so users can tell me when it was wrong

**Privacy.** NocturnAI does not save your recordings or your location.

## 9. Caveats and recommendations

- **Not yet tested in the field.** All results come from Xeno-canto recordings. NocturnAI has not been tested on recordings made by survey teams in Central Indian forests, which may be noisier.
- **Newer recordings are harder.** Accuracy falls from 94.3% on older recordings to 79.2% on newer ones. Expect real-world accuracy closer to the lower number.
- **It only knows 8 species.** Any other bird will be named as one of the 8 or marked "Not sure".
- **Large owls get mixed up.** Indian Eagle-Owl and Brown Fish Owl are often confused with Mottled Wood Owl. Treat those three answers with extra care.
- **Recommendation for users:** listen to the best clip before you record a species, and use the feedback form when the app is wrong. Every answer helps me find where it fails.
