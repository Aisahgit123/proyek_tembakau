# Backend

The Flask entry point is the root `app.py`. Supporting modules, model, dataset, and evaluation output are kept here.

From the project root, install the dependencies and start the application:

```powershell
python -m pip install -r backend/requirements.txt
python app.py
```

The app loads the UI from `frontend/` and serves uploaded and segmented images from `backend/static/`. The trained model is loaded from `backend/model/`. Start MySQL in XAMPP to enable inspection history.
