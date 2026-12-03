# Demo and viva script (about 6 minutes)

Use this as a spoken outline, not something to read aloud. Fill in the three numbers from your own
experiments before you present.

## Your three numbers

Write these on a card. Everything else in the talk supports them.

| Number | Where it comes from | Your value |
|---|---|---|
| Fusion F1 and AUC on the test set | `results/tables/<name>_methods.csv` | |
| Drop on the other dataset | `results/tables/cross_dataset.csv` | |
| Time per image and the device | `results/tables/timing.csv` | |

## Before you go in

- [ ] Dashboard starts with `streamlit run app.py` and the sidebar does **not** warn about a missing CNN.
- [ ] Five images ready from your **real** test set: an authentic one, a splice, a copy-move, a compressed
      fake and one image it gets wrong.
- [ ] A screen recording of the full demo saved on the laptop and on a pen drive.
- [ ] Charts open in a folder: confusion matrix, ROC, robustness chart, training curves.
- [ ] Laptop charged, charger packed, internet not needed.
- [ ] You tried the whole demo once on the exact laptop.

## The talk

**0:00 to 0:45, the problem**
Say: images are easy to edit, and AI makes fakes easy to create. Commercial detectors exist, but they are
closed and mostly return one score. This project builds an open, explainable detector that shows where
an image was edited.

**0:45 to 1:30, the approach**
Show the pipeline diagram from the README. Say: classical forensics gives explainable clues, a CNN
learns patterns I cannot hand-write, and fusion combines them. Thresholds are chosen on a validation set,
never on the test set.

**1:30 to 3:30, live demo**
1. Upload the **authentic** image, Analyze. Say: verdict Real, score below the threshold.
2. Upload the **splice**. Say: verdict Forged. Point at the heatmap (red is where the model looked) and the
   mask. Open **Forensic maps**: the ELA map is brighter around the pasted region.
3. Upload the **copy-move**. Open **Forensic maps**: the matches connect the original and the copy.
4. Open **Metadata**: no camera information, and the software field shows an editing program (only if it does).
5. Show the **wrong** image. Say what you think went wrong. This is the most convincing minute of the demo.

**3:30 to 4:30, honesty about robustness**
Move the threshold slider and explain the trade-off: lower catches more fakes but raises false alarms.
Open the **Robustness** tab and run it. Say: heavy compression and blur weaken the clues, and this chart
shows by how much.

**4:30 to 5:30, results**
Quote your three numbers. Say the cross-dataset drop out loud: it shows the model does not magically
generalise, and measuring that was the point of the test.

**5:30 to 6:00, limits and Phase 2**
Say: this is a working prototype. Phase 2, which I will implement in my final-year Project 3, adds an API,
database and login, AI-generated image detection, adversarial robustness testing, a learned fusion model
and deployment.

## If something fails

| Problem | What to do |
|---|---|
| App will not start | Play the screen recording and narrate over it. |
| One image errors out | Skip to the next prepared image, do not debug live. |
| Slow first analysis | The model is loading. Say so, the second run is faster. |
| Asked something you do not know | Say "I did not test that, but I would expect..." and give your reasoning. |

## Things not to say

- Do not say it is better than Sensity, Reality Defender or Microsoft. You did not test against them.
- Do not say it "detects all forgeries". It gives a probability that can be wrong.
- Do not quote results from the demo data. They come from a synthetic set built only for testing.

## Likely questions

| Question | Short answer |
|---|---|
| Why both classical and deep learning? | Classical clues are explainable and need no training. The CNN generalises better on complex edits. Fusion beat either alone only if your ablation shows it, so check your own table. |
| What is the heatmap? | Grad-CAM: the regions that pushed the CNN towards "forged". A pointer, not an exact outline. |
| How did you avoid data leakage? | Splits are grouped so images from the same source stay in one split. |
| Why were thresholds tuned on validation data? | So the test set stays untouched and the result is not optimistic. |
| What happens on a heavily compressed image? | The clues weaken. See the robustness table. |
| What would you improve? | Learned fusion, AI-generated image detection and attack testing in Phase 2. |

The longer list of viva questions is in the Documentation and Viva Pack document.
