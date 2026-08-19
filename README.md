# YOLO AI Search Engine

A computer-vision-powered image search application built with **Streamlit** and **YOLOv11** (Ultralytics). Run object detection on a folder of images, then search and filter that image collection by the objects detected inside them — e.g. "show me every image with more than 3 people and at least one car."

## ✨ Features

- **Batch object detection** — point the app at a directory of images and run YOLOv11 inference on all of them in one go.
- **Metadata persistence** — detection results (bounding boxes, classes, confidence scores) are saved to a metadata file that can be reloaded later without re-running inference.
- **Class-based search** — search images by the objects they contain, with two modes:
  - **OR** — match images containing *any* of the selected classes.
  - **AND** — match images containing *all* of the selected classes.
- **Count thresholds** — optionally cap results by the maximum number of instances of a class (e.g. "at most 2 people").
- **Visual results grid** — matching images are displayed in a responsive, configurable grid with optional bounding-box overlays.
- **Bounding box highlighting** — toggle whether boxes are drawn for all detected classes or only for the classes you searched on.
- **Export results** — download the filtered search results as a JSON file.

## 🖥️ Demo Preview

The app has two main modes, selectable at the top of the page:

1. **Process new images** — supply a folder of images and a YOLO model path to run detection.
2. **Load existing metadata** — reload previously generated detection metadata to skip inference and search immediately.

## 📂 Project Structure

```
Yolo_AI_Search_Engine/
├── app.py              # Streamlit app (UI + search logic)
├── src/
│   ├── inference.py     # YOLOv11Inference class — runs detection over a directory
│   └── utlis.py         # Metadata save/load + helper utilities
├── configs/              # Configuration files
├── img/                  # Sample / reference images
├── yolo11m.pt            # YOLOv11 medium model weights
├── requirements.txt       # Python dependencies
└── instruction.txt        # Additional usage notes
```

## ⚙️ Requirements

- Python 3.9+
- [Streamlit](https://streamlit.io/)
- [Ultralytics YOLO](https://docs.ultralytics.com/) (for YOLOv11 inference)
- Pillow (image handling)

Install everything with:

```bash
pip install -r requirements.txt
```

## 🚀 Getting Started

1. **Clone the repository**

   ```bash
   git clone https://github.com/VedantVashishth/Yolo_AI_Search_Engine.git
   cd Yolo_AI_Search_Engine
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Run the app**

   ```bash
   streamlit run app.py
   ```

   This launches the app on `http://localhost:8501` by default. To use a different port:

   ```bash
   streamlit run app.py --server.port 8080
   ```

4. **Process images**

   - Select **"Process new images"**.
   - Enter the path to a directory of images.
   - Enter the path to your YOLO model weights (defaults to `yolo11m.pt`).
   - Click **Start Inference**. Metadata is generated and saved automatically.

5. **Search**

   - Choose your search mode (OR / AND).
   - Select one or more object classes to search for.
   - Optionally set a maximum count threshold per class.
   - Click **Search Images** to view matching results in the grid below.

6. **Reload previous results**

   - Select **"Load existing metadata"** and provide the path to a previously saved metadata JSON file to skip re-running inference.

## 🧠 How It Works

- `src/inference.py` wraps the Ultralytics YOLO model to run detection across every image in a given directory and produce structured metadata (image path, detected classes, bounding boxes, confidence scores, and per-class counts).
- `src/utlis.py` handles saving/loading that metadata to/from disk and computing the unique set of detected classes along with valid count options for the UI's threshold selectors.
- `app.py` is the Streamlit front end that ties it all together: triggering inference, running the search/filter logic over the metadata, and rendering results with optional bounding-box annotations.

## 📝 Notes

- Make sure the model weights file (`yolo11m.pt`, or your own custom weights) is accessible at the path you provide.
- Large image directories may take a while to process — a progress spinner is shown during inference.
- Bounding-box labels are rendered with `arial.ttf` where available; if that font isn't found on your system, the app falls back to a default font automatically.

## 📄 License

No license specified yet. Add a `LICENSE` file if you'd like to make usage terms explicit.

## 🤝 Contributing

Issues and pull requests are welcome. Feel free to open one if you spot a bug or have an idea for an improvement.
