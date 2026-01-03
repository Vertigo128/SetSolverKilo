# Fill Classifier Training

This directory contains scripts for training a fill classifier for Set cards.

## Prerequisites

- Python 3.7+
- PyTorch
- torchvision
- Other dependencies (see requirements.txt if available)

## Manual Classification

Before training the model, you need to manually classify the card fills using the `classify_fills.py` script.

1. Run the classification GUI:
   ```
   python classify_fills.py
   ```

2. In the GUI:
   - Set the YOLO Dataset Directory to your YOLO dataset (e.g., `../../Yolo_DataSet`)
   - Set a Classification Directory (e.g., `DataSet`)
   - Classify each card image by selecting Full, Empty, or Dashed
   - Use keyboard shortcuts: F (Full), E (Empty), D (Dashed), Enter (confirm), Left/Right arrows (navigate)
   - Click "Finish & Export" when done

This will create a dataset structure with train/val splits and a dataset.yaml file.

## Training the Model

Once the dataset is prepared, train the classifier:

```
python train_fill_classifier.py --data_dir DataSet --model mobilenet_v3_small --num_epochs 25
```

### Arguments

- `--data_dir`: Path to the classification dataset directory (default: DataSet)
- `--model`: Model architecture (mobilenet_v3_small, mobilenet_v3_large, efficientnet_b0, resnet18)
- `--batch_size`: Batch size for training (default: 16)
- `--num_epochs`: Number of epochs (default: 25)
- `--learning_rate`: Learning rate (default: 0.001)
- `--output_dir`: Directory to save model and results (default: classifier_output)

### Output

The script will save:
- Trained model: `classifier_output/card_classifier_{model}.pth`
- Training history plot: `classifier_output/training_history.png`
- Model info: `classifier_output/model_info.yaml`

## Using the Trained Model

After training, you can use the model for inference (you may need to implement an inference script based on the other classifiers).