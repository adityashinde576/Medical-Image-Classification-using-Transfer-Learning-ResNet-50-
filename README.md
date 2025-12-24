# X-ray Image Classification using CNN (PyTorch)

## Project Overview
This project implements a Convolutional Neural Network (CNN) to classify chest X-ray images into three categories: **COVID-19**, **Normal**, and **Pneumonia**. The model is trained using PyTorch and Torchvision, and it leverages data augmentation to improve accuracy.

## Features
- Reads and preprocesses X-ray images.
- Supports GPU acceleration if CUDA is available.
- Data augmentation techniques like rotation, flipping, and normalization.
- Trains a CNN model (ResNet-based) for multi-class classification.
- Evaluates the model using accuracy, precision, recall, and F1-score.
- Generates a confusion matrix to visualize predictions.
- Saves the trained model for future use.

## Technologies Used
- Python 3
- PyTorch
- Torchvision
- NumPy
- Matplotlib
- Seaborn

## Project Structure
├── dataset/ # Folder containing training and validation images
│ ├── train/
│ └── val/
├── checkpoints/ # Folder to store checkpoint files
├── trained_model.pth # Saved PyTorch model
├── main.ipynb # Jupyter notebook containing training code
├── README.md # Project documentation

bash
Copy code

## Installation
1. Clone this repository:
```bash
git clone <your-repo-url>
cd <project-folder>
Install dependencies:

bash
Copy code
pip install torch torchvision matplotlib seaborn numpy
Ensure you have a GPU-enabled machine (optional) for faster training.

Usage
Load the dataset in dataset/train and dataset/val folders.

Run the notebook main.ipynb to train the model:

python
Copy code
# Check device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Train model
train_model(model, train_loader, optimizer, epochs)
Evaluate the model and visualize results:

python
Copy code
# Confusion matrix
confusion_matrix(true_labels, predicted_labels)
Save the trained model:

python
Copy code
torch.save(model.state_dict(), "trained_model.pth")
Data Augmentation
Resize images to 224x224.

Random horizontal flipping.

Random rotation up to 10 degrees.

Normalize images with mean [0.485, 0.456, 0.406] and std [0.229, 0.224, 0.225].

Model Architecture
Uses a pretrained ResNet model from Torchvision.

Fine-tunes the final fully connected layer to match the number of classes (3).

CrossEntropyLoss for multi-class classification.

Adam optimizer with a learning rate of 0.001.

Evaluation Metrics
Accuracy

Precision

Recall

F1-Score

Confusion Matrix

Example Confusion Matrix
css
Copy code
          Predicted
          COVID19  NORMAL  PNEUMONIA
Actual
COVID19     114      0       2
NORMAL       1      276     40
PNEUMONIA    0      14      841
Author
Aditya Shinde
