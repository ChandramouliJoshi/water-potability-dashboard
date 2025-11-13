## Water Potability Prediction – SDG 6: Clean Water & Sanitation

###  Problem Statement
Predict whether a given water sample is **safe for drinking** based on its **chemical and physical characteristics**.

### Dataset
- **Source:** Kaggle – Water Potability Dataset  
- **Rows:** 3,276  
- **Columns:** 10 (9 features + 1 target)
- **Target:** `Potability` (1 = Safe, 0 = Unsafe)

### Approach
1. **Data Preprocessing**
   - Handled missing values with median imputation.
   - Treated outliers using IQR method.
   - Scaled numeric features with StandardScaler.
2. **EDA & Insights**
   - Correlation heatmap, feature distribution, and class balance visualized.
3. **Modeling**
   - Trained and compared multiple XGBoost versions:
     - Baseline
     - Balanced (`scale_pos_weight`)
     - Final with SMOTE (best F1-score)
4. **Dashboard**
   - Built using **Streamlit** for interactive predictions and insights.

### Key Findings
- Sulfate, pH, and Trihalomethanes most influence potability.
- Final XGBoost + SMOTE model achieved **~80% F1-score**.
- Provides real-world relevance to **SDG-6** (Clean Water and Sanitation).

### Run the App
```bash
pip install -r requirements.txt
streamlit run app/app.py
