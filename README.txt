Tomato Leaf Disease Detector (Tomato-only)
-----------------------------------------

This project provides a simple styled Streamlit demo app to detect tomato leaf diseases (Tomato-only classes).
It will attempt to load a pretrained model if present; otherwise it downloads the PlantVillage dataset and trains a small demo model automatically.

Files:
- app.py            : Streamlit app (run with `streamlit run app.py`)
- predict.py        : Command-line prediction utility (`python predict.py <image>`)
- utils.py          : Helper functions (downloads dataset, trains demo model if model missing)
- requirements.txt  : Python dependencies
- sample_images/    : A few sample tomato images for quick demo

Setup (Windows):
1. Install Python 3.10+ and add to PATH.
2. Open terminal in this project folder.
3. Create virtual environment:
   python -m venv venv
   venv\\Scripts\\activate
4. Install dependencies:
   pip install -r requirements.txt
5. Run the app:
   streamlit run app.py

First run behavior:
- If a pretrained model is in models/final_model.h5 it will be used.
- If no model exists, the app will download PlantVillage dataset (~1GB) and train a small demo model (takes several minutes).

Notes:
- The quick-trained model is for demonstration only; for better accuracy retrain with more epochs or use a hosted pretrained model.
- Replace 'Developer: abcd' in app.py sidebar when you want your own name.
