**msc-fault-detection-ur5**  
**Real-Time Fault Detection and Predictive Maintenance for UR5 Collaborative Robots**  
University of Sunderland, 2026  
   
 Supervisor: Dr Barnali Das  
   
 Author: Ahmad Mohamed Abbas  
![](data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAnEAAAACCAYAAAA3pIp+AAAABmJLR0QA/wD/AP+gvaeTAAAACXBIWXMAAA7EAAAOxAGVKw4bAAAANUlEQVR4nO3OMQ2AABAAsSPBCj7fFjsymJHAjAU2QtIq6DIzW7UHAMBfnGt1V8fXEwAAXrsexNkF4H1/HJoAAAAASUVORK5CYII=)  
**📋 Overview**  
This repository contains the code and documentation for my MSc dissertation:  
*"Sim-to-Real Fault Detection and Predictive Maintenance for Collaborative Robots: Controller-Residual Feature Fusion and Domain-Scale Correction on the Universal Robots UR5e"*  
The project develops a real-time fault detection and predictive maintenance system for the Universal Robots UR5e collaborative robot, introducing a novel controller-residual tracking error feature and diagnosing/correcting a critical domain-scale artifact between simulated torque and real motor current.  
![](data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAnEAAAACCAYAAAA3pIp+AAAABmJLR0QA/wD/AP+gvaeTAAAACXBIWXMAAA7EAAAOxAGVKw4bAAAAM0lEQVR4nO3OMQ0AIAwAwZKQ6kBqjSAOJywYYCIkd9OP36pqRMQMAAB+sfqJfLoBAMCN3NYoAzBA+QG0AAAAAElFTkSuQmCC)  
**📁 Repository Structure**  
msc-fault-detection-ur5/  
 ├── 03_notebooks/                                   # All Python scripts (core code)  
 │   ├── train_xgboost.py                            # XGBoost training  
 │   ├── train_cnn_lstm.py                           # CNN-LSTM training  
 │   ├── extract_features_combined.py                # 144-feature extraction  
 │   ├── full_statistical_comparison_stabilized.py   # 7-model benchmark  
 │   └── ...                                         # (all other scripts)  
 ├── 04_models/  
 │   └── onnx/  
 │       └── cnn_flagship.onnx                       # Deployed flagship ONNX model  
 ├── 05_results/                                     # Results (CSVs, figures, logs)  
 │   ├── table_4_*.csv                               # Dissertation tables  
 │   ├── fig_*.png                                   # Figures  
 │   └── *.txt                                       # Log files  
 ├── requirements.txt                                # Python dependencies  
 ├── README.md                                       # This file  
 └── .gitignore                                      # Git ignore rules  
   
![](data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAnEAAAACCAYAAAA3pIp+AAAABmJLR0QA/wD/AP+gvaeTAAAACXBIWXMAAA7EAAAOxAGVKw4bAAAANklEQVR4nO3OQQmAABRAsScYxpg/h5VMYARvRrCCNxG2BFtmZquOAAD4i3Ot7mr/egIAwGvXA224BcUMk6pDAAAAAElFTkSuQmCC)  
**💻 Setting Up the Environment**  
This project uses system Python with packages installed via pip. No virtual environment or conda is required.  
# Clone the repository  
 git clone https://github.com/AhmadMohamedAbbas/msc-fault-detection-ur5.git  
 cd msc-fault-detection-ur5  
   
 # Install dependencies  
 pip install -r requirements.txt  
   
 # On Ubuntu 24.04+ (with the --break-system-packages flag):  
 pip install -r requirements.txt --break-system-packages  
   
**Key dependencies** (full list in requirements.txt):  
| | |  
|-|-|  
| **Package** | **Version** |   
| PyTorch | 2.13.0+cu132 |   
| XGBoost | 1.7.6 |   
| scikit-learn | 1.9.0 |   
| SHAP | 0.46.0 |   
| NumPy, Pandas, Matplotlib, SciPy, Joblib | see requirements.txt |   
   
![](data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAnEAAAACCAYAAAA3pIp+AAAABmJLR0QA/wD/AP+gvaeTAAAACXBIWXMAAA7EAAAOxAGVKw4bAAAANElEQVR4nO3OQQmAABRAsad4EEtY9QcxnUms4E2ELcGWmTmrKwAA/uLeqrU6vp4AAPDa/gDzXgM37EF77AAAAABJRU5ErkJggg==)  
**📊 Data and Model Availability**  
**Large Artifacts (Zenodo)**  
The following artifacts are too large for GitHub and are archived on Zenodo with a permanent DOI:  
| | | |  
|-|-|-|  
| **Artifact** | **Description** | **Size** |   
| Combined feature matrix | 144-feature combined dataset (simulation + real) | 212 MB |   
| Trained XGBoost model | xgboost_corrected.joblib | 2.9 MB |   
| Trained Random Forest model | rf_baseline_fixed.joblib | 192 MB |   
| Raw HDF5 data files | Simulation and real robot recordings (this project's own data) | 4.1 GB |   
   
**Zenodo DOI:** *[Insert your Zenodo DOI here once uploaded]*  
**Note on AURSAD:** The AURSAD benchmark dataset (UR3e recordings) used for qualitative comparison in Section 4.8 is  **not** included in this repository or in the Zenodo archive above — it is a third-party dataset and should be obtained and cited from its original source:  
*B. Leporowski, D. Tola, C. Hansen, and A. Iosifidis, "AURSAD: Universal Robot Screwdriving Anomaly Detection Dataset," 2021. Available: *[ *https://zenodo.org/records/4487073* * (DOI: 10.5281/zenodo.4487073)*](https://zenodo.org/records/4487073 "https://zenodo.org/records/4487073")  
**Small Artifacts (GitHub)**  
The following are included directly in this repository:  
- All Python scripts (03_notebooks/)  
- The deployed flagship ONNX model (04_models/onnx/cnn_flagship.onnx)  
- All result tables, figures, and logs (05_results/)  
![](data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAnEAAAACCAYAAAA3pIp+AAAABmJLR0QA/wD/AP+gvaeTAAAACXBIWXMAAA7EAAAOxAGVKw4bAAAANUlEQVR4nO3OMQ2AABAAsSPBCUbfEm6YmFDBhAU2QtIq6DIzW7UHAMBfnGt1V8fXEwAAXrse/w8F7pbTa1oAAAAASUVORK5CYII=)  
**🚀 Reproducing Results**  
1. Download the required data artifacts from Zenodo (link above).  
2. Place them in the appropriate 02_data/ subdirectories.  
3. Run the scripts in 03_notebooks/ in the order below:  
| | |  
|-|-|  
| **Script** | **Description** |   
| extract_features_combined.py | Extract 144 features from raw data |   
| train_xgboost.py | Train XGBoost baseline |   
| train_cnn_lstm.py | Train CNN-LSTM model |   
| full_statistical_comparison_stabilized.py | Run all models and statistical tests |   
| health_index.py | Compute Health Index |   
| rul_regression_synthetic.py | Train RUL regressor |   
   
![](data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAnEAAAACCAYAAAA3pIp+AAAABmJLR0QA/wD/AP+gvaeTAAAACXBIWXMAAA7EAAAOxAGVKw4bAAAANElEQVR4nO3OQQmAUBBAwSf8GGLWDWFDY3ixgjcRZhLMNjNHdQYAwF9cq1rV/vUEAIDX7gcRXAQ2s/16gwAAAABJRU5ErkJggg==)  
**📝 Citation**  
If you use this work, please cite:  
Ahmad Mohamed Abbas (2026). Sim-to-Real Fault Detection and Predictive Maintenance  
 for Collaborative Robots: Controller-Residual Feature Fusion and Domain-Scale  
 Correction on the Universal Robots UR5e. MSc Dissertation, University of Sunderland.  
   
 [Zenodo DOI: 10.5281/zenodo.21940526]  
   
![](data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAnEAAAACCAYAAAA3pIp+AAAABmJLR0QA/wD/AP+gvaeTAAAACXBIWXMAAA7EAAAOxAGVKw4bAAAANUlEQVR4nO3OQQmAABRAsSd49m4tA8nPaQJjWMGbCFuCLTOzV2cAAPzFvVZbdXw9AQDgtesBorcEPwOKyvQAAAAASUVORK5CYII=)  
**📧 Contact**  
**Author:** Ahmad Mohamed Abbas :  [a.abbas2811@gmail.com  
   
 **Supervisor:** Dr Barnali Das  
   
 **Institution:** University of Sunderland](mailto:a.abbas2811@gmail.com "mailto:a.abbas2811@gmail.com")  
![](data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAnEAAAACCAYAAAA3pIp+AAAABmJLR0QA/wD/AP+gvaeTAAAACXBIWXMAAA7EAAAOxAGVKw4bAAAANklEQVR4nO3OYQ1AABSAwc8mi5wvkwZyCKCAACr4Z7a7BLfMzFYdAQDwF+da3dX+9QQAgNeuB6feBdUJcyS2AAAAAElFTkSuQmCC)  
**📄 License**  
This project is for academic research purposes. Please contact the author for permission to use or reproduce any part of this work.  
![](data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAnEAAAACCAYAAAA3pIp+AAAABmJLR0QA/wD/AP+gvaeTAAAACXBIWXMAAA7EAAAOxAGVKw4bAAAANklEQVR4nO3OMQ2AABAAsSNBCkJfFEIwwIgHRiywEZJWQZeZ2ao9AAD+4lyruzq+ngAA8Nr1AOHsBegrsOrIAAAAAElFTkSuQmCC)  
*Last updated: August 2026*  
