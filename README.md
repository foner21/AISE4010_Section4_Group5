# AISE4010_Section4_Group5

## Project Overview 
This project investigates the use of machine learning and deep learning for multivariate time-series room occupancy forecasting. The objective is to predict the number of people occupying a room (0–3 occupants) using historical environmental sensor measurements, previous occupancy observations and time-based features.

Accurate occupancy forecasting has potential applications in smart-building management, particularly in optimizing heating, ventilation, air conditioning (HVAC) and lighting systems to improve energy efficiency and resource utilization.

The project compares traditional baselines, including majority-class prediction and persistence, against Random Forest, MLP, CNN, SimpleRNN, LSTM, GRU, TCN and Transformer architectures.

A central challenge identified during development was the exceptionally strong performance of the persistence baseline, attributable to the limited number of occupancy changes over short forecasting horizons.

To investigate this limitation, Stage 3 introduced a Transformer model and explored three areas:

Model architecture: Evaluating whether a Transformer could outperform previously optimized models.

Forecast-horizon sensitivity: Investigating whether longer prediction horizons reduced persistence's advantage.

Sensor ablation and robustness: Examining how individual sensor groups and simulated sensor failures influenced forecasting performance.

Models were evaluated using accuracy, macro-F1 and balanced accuracy, with emphasis on class imbalance, temporal generalization and reproducibility.

##  Dataset

The project uses the [UCI Room Occupancy Estimation dataset](https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation), containing **10,129 observations and 19 original columns** collected between December 22, 2017, and January 11, 2018.

The dataset contains environmental measurements from multiple sensors:

| Feature group | Description |
|---|---|
| Temperature | Four temperature sensors (`S1_Temp`–`S4_Temp`) |
| Light | Four light sensors (`S1_Light`–`S4_Light`) |
| Sound | Four sound sensors (`S1_Sound`–`S4_Sound`) |
| CO₂ | Carbon dioxide measurement (`S5_CO2`) |
| Motion | Two passive infrared sensors (`S6_PIR`, `S7_PIR`) |
| Historical occupancy | Previous values of `Room_Occupancy_Count` |
| Calendar features | Cyclic hour-of-day and day-of-week representations |

The target variable, `Room_Occupancy_Count`, represents four occupancy classes: 0, 1, 2 and 3 people.

### Data Characteristics and Preprocessing

The dataset was recorded at approximately 30–31-second intervals but contains substantial temporal gaps. Consequently, sliding windows crossing timestamp intervals exceeding 35 seconds were excluded.

The original dataset exhibited significant class imbalance, with approximately **81.23% of observations representing an unoccupied room**.

To prepare the data for supervised forecasting:

- Chronological splitting was applied to avoid temporal leakage.
- Missing-feature imputation and standardization were fitted using training data only.
- The derived `S5_CO2_Slope` feature was excluded because its calculation could not be verified as strictly past-dependent.
- Cyclic calendar features and historical occupancy counts were included.
- A **20-observation lookback** (approximately 10 minutes) and **two-observation forecasting horizon** (approximately one minute) were used for the primary experiments.

Each final input window had dimensions **(20 timesteps, 20 features)**.

The resulting primary experiment contained 1,636 training windows and 1,459 validation windows. A separate held-out test period was reserved for final evaluation.
## Models Implemented 
The project compares traditional machine-learning baselines with deep-learning architectures for four-class room occupancy forecasting.

Model

Description

Majority Baseline- Always predicts the most frequent training class.

Persistence Baseline- Assumes future occupancy equals the most recently observed occupancy.

Random Forest- Uses an ensemble of decision trees to classify occupancy from historical features.

MLP- Fully connected neural network using flattened time-series windows.

CNN- Uses 1D convolutions to identify local temporal patterns.

SimpleRNN- Uses recurrent hidden states to model sequential dependencies.

LSTM- Uses gated memory to capture temporal dependencies.

GRU- Uses a simplified gated recurrent architecture.

TCN- Uses causal, dilated convolutions and residual connections.

Transformer- Uses self-attention and positional embeddings to model temporal relationships.

Hyperparameter optimization was performed for selected architectures, including CNN, SimpleRNN, TCN and Transformer.

Additional experiments investigated forecasting-horizon sensitivity, sensor ablation and model robustness.
## Environment and Dependencies 
The project was developed in Google Colab using Python, TensorFlow/Keras and standard scientific computing libraries. GPU acceleration is recommended for training deep-learning models.

Main dependencies:

tensorflow — Neural-network implementation and training.

numpy — Numerical operations and array processing.

pandas — Data loading, processing and analysis.

scikit-learn — Preprocessing, Random Forest and evaluation metrics.

matplotlib and seaborn — Data visualization and performance plots.

joblib — Saving and restoring preprocessing objects and traditional models.

Additional Python standard-library modules support data downloading, file management, timing and reproducibility.

Setup: Install the required libraries using Cell 6 or the repository's requirements.txt file. The notebook also supports Google Drive for persistent model checkpoints.

The exact package versions are  recorded in requirements.txt to support reproducibility.
## How to run the Project 
### Running the Project

1. **Clone or download this GitHub repository.**

2. **Open the main notebook in Google Colab.**
   - Open `AISE4010_Project_Group5.ipynb`.
   - Select a Python 3 runtime, preferably with GPU acceleration for neural-network training.

3. **Install dependencies (Cell 7).**
   - Execute Cell 6 to install the required Python libraries.
   - Alternatively, install the dependencies listed in `requirements.txt`.

4. **Initialize the project and configure storage (Cells 6–9).**
   - **Cell 6:** Clone or locate the repository 
   - **Cell 7:** Import libraries and configure forecasting parameters, random seeds and execution settings.
   - **Cell 8:** Configuration, seeds and forecasting parameters
   - **Cell 9:** Define the backup function used to preserve model checkpoints and experimental outputs.

5. **Load and inspect the dataset (Cells 10–15).**
   - **Cell 11:** Download the UCI Room Occupancy Estimation dataset or load a locally available copy.
   - **Cell 12:** Load the dataset, inspect its columns and construct timestamps.
   - **Cells 15-16:** Perform the timestamp audit, inspect missing values and duplicates, and clean the data.

6. **Prepare the forecasting dataset (Cells 26–36).**
   - **Cells 31-32:** Examine the original chronological split and investigate class coverage.
   - **Cell 31:** Apply the revised chronological training and validation split.
   - **Cell 34:** Perform training-only imputation, feature engineering and standardization.
   - **Cell 36:** Generate gap-aware sliding windows using a 20-observation lookback and two-observation forecasting horizon.
   - **Cell 37:** Verify the resulting window shapes and occupancy-class distributions.

7. **Train or restore the forecasting models.**

   The original model implementations are located in:

   | Model or experiment | Cell(s) |
   |---|---|
   | Traditional baselines and Random Forest | 40 |
   | MLP and CNN | 48 |
   | CNN hyperparameter optimization | 53 |
   | SimpleRNN, LSTM and GRU | 58 |
   | SimpleRNN hyperparameter optimization | 60 |
   | TCN architecture and training | 64-65 |
   | TCN hyperparameter optimization | 72-73 |
   | RNN and TCN comparison | 77 |
   | Forecast Horizon analysis | 91-97 |
   | Transformer implementation | 100–119 |
   | Sensor ablation | 122-144|
   | Restore models and validation comparison | 146-147|
   |Final-test evaluation and reporting | 149-150 | 

   Where saved checkpoints are available, restore the trained models instead of repeating computationally expensive training. Model-saving and checkpoint-verification procedures are demonstrated in **Cells 76–77**. Use the recovery section if running a notebook version that includes it.

9. **Reproduce the Stage 3 experiments.**
   - **Cells 89–96:** Forecast-horizon sensitivity analysis, comparing approximately 1-, 5-, 10- and 20-minute forecasts.
   - **Cells 101–102:** Transformer causality verification.
   - **Cells 110–111:** Transformer architecture ablation experiments.
   - **Cells 120–143:** Sensor-feature ablation, repeated-seed experiments and sensor-failure robustness analysis.

   These experiments use training and validation data. Some involve additional model training, so users may consult the preserved notebook outputs or saved result files when full retraining is unnecessary.

10. **Review the model comparisons and experimental findings.**
   - **Cell 84:** Stage 2 model comparison.
   - **Cell 96:** Forecast-horizon results.
   - **Cell 115:** Preliminary Transformer comparison.
   - **Cells 135–143:** Sensor-ablation results, figures, reliability analysis and interpretations.

   The final held-out test comparison should be reviewed in the final evaluation section of the submitted notebook after model configurations have been locked.

### Important Reproducibility Notes

- **Training time:** Full neural-network training and grid searches may take considerable time and memory, depending on the available hardware.
- **Checkpoints:** Saved `.keras` models and preprocessing files can be used to restore previously trained models without rerunning their training procedures.
- **Google Drive:** The notebook uses Google Drive for persistent checkpoints. Users must configure an accessible checkpoint location and update any account-specific paths before execution.
- **Data leakage prevention:** The project uses chronological data splitting, training-only preprocessing and gap-aware window generation. Hyper parameter selection is performed using validation data.
- **Final testing:** The final testing was completed and its archived results are available.
- **Reproducibility:** The submitted notebook contains executed outputs, model comparisons and figures supporting the reported conclusions.

**Note on cell numbering:** The references above use one-based cell positions in `aise4010_section4group5_demo-8.ipynb`, counting both Markdown and code cells. Cell numbers may change when cells are inserted, deleted or reorganized. The final GitHub notebook should be checked against these references before submission.
## Experiment Configuration 

The primary forecasting task predicts `Room_Occupancy_Count` (classes 0–3) using historical sensor measurements and previous occupancy counts.

| Parameter                     | Configuration                              |
| ----------------------------- | ------------------------------------------ |
| Dataset                       | UCI Room Occupancy Estimation              |
| Observations                  | 10,129                                     |
| Native sampling interval      | Approximately 30 seconds                   |
| Lookback                      | 20 observations (approximately 10 minutes) |
| Forecast horizon              | 2 observations (approximately 1 minute)    |
| Input shape                   | (20 timesteps, 20 features)                |
| Random seed                   | 42 for primary experiments                 |
| Maximum allowed timestamp gap | 35 seconds                                 |
| Primary evaluation metric     | Macro-F1                                   |
| Additional metrics            | Accuracy and balanced accuracy             |

**Data splitting:** Chronological splitting was used to prevent temporal leakage. The initial 60/20/20 split resulted in validation windows containing only the empty-room class. The revised experiment therefore used the first 30% of the development data for training and the next 25% for validation, leaving the remaining development observations unused. The final 20% of the complete dataset was reserved for testing.

**Preprocessing:** Missing values were handled using training-fitted median imputation. Sensor and calendar features were standardized using training-fitted statistics. Cyclic calendar features were added, and the unverified CO₂ slope feature was excluded to reduce potential data leakage.

**Model evaluation:** Models were trained and compared using consistent input windows, prediction horizons and validation metrics. Hyperparameters were selected using validation macro-F1.

**Stage 3 experiments:** Forecast horizons of approximately 1, 5, 10 and 20 minutes were evaluated separately. Sensor-ablation experiments examined the contribution of different feature groups, with repeated random seeds used to assess performance variability.

## Checkpoints and Reproducibility 

To support reproducibility and avoid unnecessary retraining, trained models, preprocessing objects and experimental results are saved in the repository's `checkpoints/` directory.

### Model Checkpoints

The project uses TensorFlow/Keras (`.keras`) for neural-network checkpoints and `joblib` (`.joblib`) for preprocessing objects.

Key artifacts include the optimized CNN, SimpleRNN, TCN and Transformer models, fitted preprocessing objects, saved training and validation arrays, hyperparameter configurations and experimental results.

### Reproducing Results

1. Clone or download the GitHub repository, including the `checkpoints/` directory.
2. Install the dependencies specified in `requirements.txt`.
3. Open the main notebook in Google Colab.
4. Execute the setup, data-loading and preprocessing cells.
5. Load the saved model checkpoints from the repository's `checkpoints/` directory instead of repeating completed training and hyperparameter searches.
6. Execute the evaluation and visualization cells to reproduce the reported results.
7. Run the checkpoint smoke tests to verify that the saved models load successfully and generate valid predictions.


### Reproducibility Measures

- **Random seeds:** Seed 42 was used for primary experiments, with additional seeds used for robustness analysis.
- **Leakage prevention:** Chronological splitting, training-only preprocessing and gap-aware window generation.
- **Hyperparameter optimization:** Model configurations selected using validation macro-F1.
- **Early stopping:** Validation-loss monitoring and restoration of the best model weights.
- **Experiment tracking:** Saved configurations, model checkpoints and experimental results.
- **Verification:** Checkpoint smoke tests confirm that models can be reloaded without retraining.

The submitted notebook retains executed outputs and the repository includes a `requirements.txt` file documenting the software dependencies.

### Data Download and Placement

The dataset is publicly available from the [UCI Machine Learning Repository — Room Occupancy Estimation](https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation).

The notebook automatically retrieves the dataset during **Cell 11**. It checks for the following relative file path:

`data/Occupancy_Estimation.csv`

If the dataset is unavailable at this location, the notebook attempts to restore a saved copy from `checkpoints/` or download it from the UCI repository.

For manual setup, download the dataset from UCI, extract `Occupancy_Estimation.csv`, and place it in the repository's `data/` directory.

Refer to `data/README.md` for additional dataset information and setup instructions.

### Expected Runtime

Execution time depends on the selected Colab runtime and whether saved checkpoints are used.

- **Checkpoint-based execution:** Restores previously trained models and reproduces available results without repeating hyperparameter optimization.
Takes 20 minutes 
- **Full execution:** Includes training, hyperparameter searches and additional analysis, requiring substantially more computation.
Takes 48 minutes 

## Final Github Commit 

