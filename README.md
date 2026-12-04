# AISE4010_Section4_Group5

# Project Overview 

# Dataset 

# Models Implemented 

# Environment and Dependencies 

# How to run the Project 
### Running the Project

1. **Clone or download this GitHub repository.**

2. **Open the main notebook in Google Colab.**
   - Open `AISE4010_Project_Group5.ipynb`.
   - Select a Python 3 runtime, preferably with GPU acceleration for neural-network training.

3. **Install dependencies (Cell 6).**
   - Execute Cell 6 to install the required Python libraries.
   - Alternatively, install the dependencies listed in `requirements.txt`.

4. **Initialize the project and configure storage (Cells 2, 7–9).**
   - **Cell 2:** Mount Google Drive and access the project directory.
   - **Cell 7:** Import libraries and configure forecasting parameters, random seeds and execution settings.
   - **Cell 8:** Configure permanent checkpoint storage in Google Drive.
   - **Cell 9:** Define the backup function used to preserve model checkpoints and experimental outputs.

5. **Load and inspect the dataset (Cells 10–15).**
   - **Cell 10:** Download the UCI Room Occupancy Estimation dataset or load a locally available copy.
   - **Cell 11:** Load the dataset, inspect its columns and construct timestamps.
   - **Cells 13–15:** Perform the timestamp audit, inspect missing values and duplicates, and clean the data.

6. **Prepare the forecasting dataset (Cells 26–36).**
   - **Cells 27–30:** Examine the original chronological split and investigate class coverage.
   - **Cell 31:** Apply the revised chronological training and validation split.
   - **Cell 33:** Perform training-only imputation, feature engineering and standardization.
   - **Cell 35:** Generate gap-aware sliding windows using a 20-observation lookback and two-observation forecasting horizon.
   - **Cell 36:** Verify the resulting window shapes and occupancy-class distributions.

7. **Train or restore the forecasting models.**

   The original model implementations are located in:

   | Model or experiment | Cell(s) |
   |---|---|
   | Traditional baselines and Random Forest | 39 |
   | MLP and CNN | 47 |
   | CNN hyperparameter optimization | 52 |
   | SimpleRNN, LSTM and GRU | 57 |
   | SimpleRNN hyperparameter optimization | 59 |
   | TCN architecture and training | 63–66 |
   | TCN hyperparameter optimization | 71–72 |
   | Transformer implementation | 100–104 |
   | Transformer hyperparameter optimization | 108–109 |

   Where saved checkpoints are available, restore the trained models instead of repeating computationally expensive training. Model-saving and checkpoint-verification procedures are demonstrated in **Cells 76–77**. Use the recovery section if running a notebook version that includes it.

8. **Reproduce the Stage 3 experiments.**
   - **Cells 89–96:** Forecast-horizon sensitivity analysis, comparing approximately 1-, 5-, 10- and 20-minute forecasts.
   - **Cells 101–102:** Transformer causality verification.
   - **Cells 110–111:** Transformer architecture ablation experiments.
   - **Cells 120–143:** Sensor-feature ablation, repeated-seed experiments and sensor-failure robustness analysis.

   These experiments use training and validation data. Some involve additional model training, so users may consult the preserved notebook outputs or saved result files when full retraining is unnecessary.

9. **Review the model comparisons and experimental findings.**
   - **Cell 84:** Stage 2 model comparison.
   - **Cell 96:** Forecast-horizon results.
   - **Cell 115:** Preliminary Transformer comparison.
   - **Cells 135–143:** Sensor-ablation results, figures, reliability analysis and interpretations.

   The final held-out test comparison should be reviewed in the final evaluation section of the submitted notebook after model configurations have been locked.

### Important Reproducibility Notes

- **Training time:** Full neural-network training and grid searches may take considerable time and memory, depending on the available hardware.
- **Checkpoints:** Saved `.keras` models and preprocessing files can be used to restore previously trained models without rerunning their training procedures.
- **Google Drive:** The notebook uses Google Drive for persistent checkpoints. Users must configure an accessible checkpoint location and update any account-specific paths before execution.
- **Data leakage prevention:** The project uses chronological data splitting, training-only preprocessing and gap-aware window generation. Hyperparameter selection is performed using validation data.
- **Final testing:** The held-out test set is reserved for the final evaluation and must not be used for hyperparameter optimization.
- **Reproducibility:** The submitted notebook contains executed outputs, model comparisons and figures supporting the reported conclusions.

**Note on cell numbering:** The references above use one-based cell positions in `aise4010_section4group5_demo-8.ipynb`, counting both Markdown and code cells. Cell numbers may change when cells are inserted, deleted or reorganized. The final GitHub notebook should be checked against these references before submission.
# Experiment Configuration 

# Checkpoints and Reproducibility 


# Results and Findings 

# Repository Structure 

# Group Contributions 

# Final Github Commit 

# References 
