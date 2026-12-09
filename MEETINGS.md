# Meeting Log

CS3346A Group 32. A log of the meetings held during the project. For each meeting, we list who attended, what was discussed, and what was decided. Much of our planning and analysis happened during meetings, so not all of our work shows up in the code commits. Our technical choices and the reasons behind them are in [`DECISIONS.md`](DECISIONS.md).

**Members:** Zhi Ning (Daniel) Guo, David Liu, Jay Verma, James Yang, Ryan Friedrich

| Date | Meeting |
|---|---|
| October 29, 2026 | [Project kickoff](#project-kickoff) |
| November 13, 2026 | [Data cleaning and splits](#data-cleaning-and-splits) |
| November 19, 2026 | [Models, leakage, and freezing results](#models-leakage-and-freezing-results) |
| December 3, 2026 | [Report, GUI, and presentation](#report-gui-and-presentation) |

---

## Project kickoff
*October 29, 2026*

**Attendees:** All

**Discussed**
- Daniel suggested a merger arbitrage deal predictor: predicting whether a cash acquisition will close using deal features, and testing whether that beats the prediction implied by the arbitrage spread.
- We will use data from Bloomberg and SDC Platinum through the Ivey Business Library.
- Splitting the project into the following components: data pipeline, models and evaluation, report, and GUI.

**Decided**
- We will look at all-cash acquisitions of publicly listed US companies announced between 2015 and 2024.

---

## Data cleaning and splits
*November 13, 2026*

**Attendees:** All

**Discussed**
- Daniel showed his initial data cleaning (1,100 deals).
- Adjusting the train/validation/test splits to provide more data for training.
- Using the price the day after the announcement, rather than t+5, as our prediction point.

**Decided**
- We will split our data by the year the deal was announced: train 2015-2019, validation 2020-2021, and test 2022-2024.
- The implied probability will only be used when the gap between the offer and the stock's price four weeks before the announcement is more than 2% of the offer.

---

## Models, leakage, and freezing results
*November 19, 2026*

**Attendees:** All

**Discussed**
- Termination fees appeared to be leakage: SDC fills in termination fees after the merger agreement is signed, so failed deals usually don't have them.
- SDC records only the final attitude of a deal, so a bid that started unsolicited and was later agreed to shows as friendly. Bloomberg keeps the full history (for example, "Unsolicited to Friendly").
- Creating an expectimax model for bidding wars.

**Decided**
- Termination fees will not be used in our main models, but will be used as a check for leakage.
- For deals that can be matched to Bloomberg, we will use the attitude at the time of the announcement.
- We will freeze our hyperparameters, tag that version in git as `frozen`, and then score the test years (2022-2024) only once.

---

## Report, GUI, and presentation
*December 3, 2026*

**Attendees:** All

**Discussed**
- Jay's progress on the dashboard, including its light and dark modes.
- Structure of the report: what is included, and who writes each section and makes each figure.
- Script and plan for the presentation.

**Decided**
- Who presents each part of the presentation, and what each person will say.
