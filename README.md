# Handwritten-digit-recognition-using-CNN
# Handwritten Digit and Number Recognition Using CNN

## About the Project

This is a Machine Learning project that recognizes handwritten digits and numbers using a Convolutional Neural Network (CNN).

The main idea behind this project is to make a system that can understand handwritten numbers. Different people write numbers in different styles, so identifying them manually can sometimes be difficult.

To solve this problem, I developed a system where users can either write numbers using a drawing canvas or upload an image containing handwritten numbers. The system processes the image, separates the individual digits and predicts them using a trained CNN model. Finally, it displays the complete predicted number.

For training the model, I used the MNIST handwritten digit dataset.

## What Can This Project Do?

- Recognize handwritten digits from 0 to 9.
- Recognize a series of handwritten numbers like 12345 or 67890.
- Allow users to write numbers directly using a drawing canvas.
- Allow users to upload handwritten number images.
- Automatically separate individual digits from an image.
- Predict each digit using a trained CNN model.
- Display the final recognized number.
- Show the confidence score for individual digit predictions.

## Technologies Used

The following technologies and libraries are used in this project:

- **Python:** Used to develop the complete project.
- **CNN:** Used to recognize handwritten digits.
- **TensorFlow and Keras:** Used to build and train the CNN model.
- **MNIST Dataset:** Used to train and test the model.
- **OpenCV:** Used for image processing and separating digits.
- **NumPy:** Used for handling image data and numerical operations.
- **Streamlit:** Used to create the user interface.
- **Pillow:** Used for loading and processing images.

## Dataset

For this project, I used the MNIST dataset. It is a popular dataset that contains handwritten images of numbers from 0 to 9.

The dataset contains:

- Total images: 70,000
- Training images: 60,000
- Testing images: 10,000
- Image size: 28 × 28 pixels
- Image type: Grayscale
- Classes: 0 to 9

**Dataset links:**

- [MNIST Official Website](https://yann.lecun.com/exdb/mnist/)
- [TensorFlow MNIST Dataset](https://www.tensorflow.org/datasets/catalog/mnist)
- [Kaggle MNIST Dataset](https://www.kaggle.com/datasets/hojjatk/mnist-dataset)

The dataset is downloaded automatically when the training program is executed.

## How Does the Project Work?

The project works in the following steps:

1. First, the MNIST dataset is loaded for training and testing.
2. The images are preprocessed by normalizing their pixel values.
3. A CNN model is created using convolutional, pooling and dense layers.
4. The model is trained using handwritten digit images.
5. The user can either draw a number or upload an image.
6. The uploaded or drawn image is processed using OpenCV.
7. Individual digits are separated using digit segmentation.
8. Each separated digit is given to the trained CNN model for prediction.
9. Finally, all the predicted digits are combined and the complete number is displayed.

## CNN Model

I used a Convolutional Neural Network because it is suitable for recognizing patterns in images.

The CNN model contains:

- Input Layer
- Convolutional Layer
- Max Pooling Layer
- Second Convolutional Layer
- Second Max Pooling Layer
- Flatten Layer
- Dense Layer
- Dropout Layer
- Output Layer

The output layer predicts the probability of each digit from 0 to 9.

## Project Folder Structure

```text
handwritten_digit_cnn_multi/
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
└── digit_cnn.keras
```

## How to Run This Project

Follow these steps to run the project on your computer.

**Step 1: Clone the GitHub repository**

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

**Step 2: Open the project folder**

```bash
cd handwritten_digit_cnn_multi
```

**Step 3: Install the required libraries**

```bash
python -m pip install -r requirements.txt
```

**Step 4: Train the CNN model**

```bash
python train_model.py
```

This will download the MNIST dataset, train the model and save the trained model as `digit_cnn.keras`.

**Step 5: Run the application**

```bash
python -m streamlit run app.py
```

**Step 6: Open the application**

After running the command, open this link in your browser:

http://localhost:8501

## How to Use the Project

1. Open the application in your browser.
2. Select whether you want to draw a number or upload an image.
3. If you select the drawing option, write the number using your mouse.
4. If you select the upload option, choose an image containing handwritten numbers.
5. Click on the **Recognize Number** button.
6. The system will separate the digits and predict them.
7. The final recognized number will be displayed on the screen.

## Example

If the user writes or uploads an image containing:

**Input:** 12345

The system separates the digits 1, 2, 3, 4 and 5, predicts each digit using CNN and combines the results.

**Output:** 12345
## screentshots of input and outputs
<img width="1050" height="796" alt="Screenshot 2026-12-02 212928" src="https://github.com/user-attachments/assets/9e3e0c5f-e1a4-4cb2-8f94-5d656c44daf2" />
**input**
<img width="947" height="537" alt="Screenshot 2026-12-02 212936" src="https://github.com/user-attachments/assets/3596efb1-07fe-40f7-ad29-c701eb766149" />
**output**



## Limitations

- The system works better when there is a small gap between handwritten digits.
- If two digits touch each other, the system may not separate them correctly.
- Blurry images or unclear handwriting may affect the prediction.
- The model is mainly trained on the MNIST dataset, so different handwriting styles may sometimes produce incorrect results.
- Currently, the system is designed for numbers written in a single horizontal line.

## Future Improvements

In the future, this project can be improved by:

- Recognizing digits even when they are touching.
- Supporting multiple lines of handwritten numbers.
- Improving prediction accuracy.
- Supporting more types of handwritten documents.
- Adding a mobile-friendly interface.

## Conclusion

Through this project, I learned how CNN can be used for handwritten digit recognition. I also understood how image preprocessing and digit segmentation help in recognizing a complete series of numbers.

The project provides a simple interface where users can draw or upload handwritten numbers and get the predicted result automatically.

This project helped me understand the practical use of Machine Learning, Deep Learning and Computer Vision.

---

**Project Name:** Handwritten Digit and Number Recognition Using CNN

**Domain:** Machine Learning / Deep Learning

**Language:** Python
