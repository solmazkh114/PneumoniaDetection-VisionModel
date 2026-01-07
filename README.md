# PneumoniaDetection-VisionModel

In this project, I developed and trained a computer vision–based machine learning model to predict whether pneumonia is present in a given chest X-ray image. The dataset was sourced from a [Kaggle competition](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge/overview), and all training and experimentation were conducted using Kaggle’s GPU resources.

## Main Challenge: Class Imbalance

The primary challenge in this project was the **imbalanced target variable**, where the majority class (non-pneumonia) appeared approximately **3.4 times more frequently** than the minority class (pneumonia).

To address this issue, I evaluated three different strategies:

1. **Using class weights** during model training  
2. **Data augmentation** applied to the minority class  
3. **A combination of class weighting and data augmentation**

Among these approaches, **data augmentation of the minority class yielded the best overall performance**.

## Image Preprocessing

To improve model performance and ensure the data was suitable for training, several preprocessing steps were applied to the images:

- **Contrast enhancement**: As shown in the EDA notebook, improving image contrast made infected regions (brighter areas) more distinguishable.
- **Center cropping**: Only the chest region was retained, as other body parts (e.g., hands or head) introduce unnecessary noise.
- **Image resizing**: Standardized image dimensions for model compatibility.
- **Channel expansion to RGB**: Converted grayscale images to three channels to enable the use of pretrained CNN architectures.

## Metadata Utilization

Each DICOM (DCM) image contains metadata, from which I extracted three key features:

- **Gender**
- **Age**
- **View position**

In the EDA phase, hypothesis testing was conducted to examine the relationship between each metadata feature and the target label. All three features showed **statistically significant relationships** with pneumonia presence.

Based on this, I designed a **multi-input (functional) model** that processes image data and metadata separately, extracts features from each input, concatenates them, and passes the combined features to the final classification layer.

However, during training, **including metadata did not lead to a measurable improvement in model performance** compared to using image data alone.

## Evaluation Metrics

Given the class imbalance, accuracy alone would be misleading. Therefore, I used metrics that balance **precision and recall**, including:

- **AUC (Area Under the ROC Curve)**
- **F1 Score**

While the Kaggle competition used a different evaluation metric, the gold medalist reported AUC values comparable to those achieved by the models developed in this project.
