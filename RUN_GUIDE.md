# Original AIRob dissertation restoration
Merge this archive into the project root. Keep your local driving_dataset, berk_data, YAD2K, classes, anchors and YOLO weights. Existing venv with TensorFlow 2.15/Keras 2.15 can be reused. Do not delete data. The separate Faster R-CNN replacement is not part of this version; disregard detection.py if left from an earlier patch.

## Reproduce the dissertation screenshots
1. Road footage + predicted degrees (original checkpoint included):
   python SelfDrivingCar/Visualize_Output.py
   Nested driving_dataset folders are detected automatically. Press q to exit. Optional --wheel displays the original wheel as a second window. The original 80/20 split and CNN weights are retained.
2. Five-action Q-table and plots:
   python decision_making/src/main_simple_road.py
   Default Q-learning; original training parameters. Initial/final Q-table output and saved plots. New random training results need not equal 2020 results numerically. Existing Q-table/graphs in decision_making/results/simple_road are included as historical references; back up before training overwrites them.
3. Static learning/loss statistics:
   python plotting.py
   Original sonar-frames CSV files are included and original moving-average/plot formatting retained.
4. CNN training/test loss:
   PowerShell: $env:AIROB_DRIVING_DATASET=(Resolve-Path ".\driving_dataset\driving_dataset").Path
   Start Jupyter in SelfDrivingCar and execute Self-Driving-Car.ipynb in order, fresh kernel. Retrained checkpoints are separate from original.
5. Original YOLOv2 bounding boxes and training:
   Open object_detection/object_detection/model/Preprocess image and boxes.ipynb, then Train Model.ipynb in a fresh kernel. Existing boxes.npy and image_data.npy can be used directly, avoiding repeated preprocessing. The original YAD2K functions, YOLOv2 model weights and classes.txt must exist locally. The original archive excluded the entire YAD2K implementation; it has NOT been replaced by another architecture. Notebook-level fixes are included, but YAD2K compatibility itself cannot be verified or repaired without its source. Keep the training call commented to use pretrained weights; uncomment it only for retraining.
6. Separate flat-game simulation:
   python learning.py
   python playing.py
   No trained H5 simulator checkpoint existed in the original archive. playing.py now automatically selects the highest-step matching checkpoint from saved-models, or accepts --weights PATH. A 1200-frame smoke run can be selected with AIROB_FRAMES, but is not equivalent to full training. Default 100000 frames.
7. Original log analysis: python log_analyzer.py PATH_TO_APACHE_LOG

## Dependencies
Use requirements.txt with Python 3.10. PySpark additionally needs Java. All scripts pass Python syntax checking; real runtime inference/training was not verified because the frameworks and image datasets are absent in the execution environment. The historical checkpoint is copied byte-for-byte from your original archive, without retraining. Simulation and offline research only.
