HANDWRITTEN DIGIT AND NUMBER RECOGNITION USING CNN

FEATURES
- Draw a single digit or a series of digits in the web interface.
- Upload a PNG, JPG or JPEG image containing one or more handwritten digits.
- Segment separated digits from left to right.
- Use a CNN trained on MNIST to predict each digit.
- Join the digit predictions into a complete number.
- Display each segmented digit and its estimated confidence.

FILES
- train_model.py: downloads MNIST, trains and evaluates the CNN, saves digit_cnn.keras.
- app.py: Streamlit user interface, digit segmentation and prediction.
- requirements.txt: required Python packages.

SETUP (Python 3.10 or 3.11 recommended)
1. Extract this ZIP file.
2. Open a terminal in the extracted folder.
3. Optional virtual environment:
   python -m venv .venv
   Windows: .venv\Scripts\activate
   macOS/Linux: source .venv/bin/activate
4. Install packages:
   pip install -r requirements.txt
5. Train the model:
   python train_model.py
   Internet is required the first time so TensorFlow can download MNIST.
6. Start the web interface:
   streamlit run app.py

HOW TO USE
- Select "Draw a number" and write digits horizontally with small spaces between them.
- Or select "Upload an image" and choose a PNG/JPG/JPEG.
- Click "Recognize Number".
- The app displays the combined predicted number and each detected digit.

DATASET
The project loads MNIST automatically through:
tf.keras.datasets.mnist.load_data()

MNIST has 60,000 training images and 10,000 test images, each 28x28 grayscale.
Official dataset: https://yann.lecun.com/exdb/mnist/
TensorFlow API: https://www.tensorflow.org/api_docs/python/tf/keras/datasets/mnist/load_data

IMPORTANT LIMITATIONS
- This version uses connected-component segmentation. It works best when each handwritten digit is physically separated by a small gap.
- If two digits touch or overlap, they may be treated as one component. A more advanced segmentation method or a sequence-recognition model would be needed for robust touching-digit recognition.
- The model was trained on MNIST, which contains isolated digits. Real-world handwriting, unusual fonts, photos with shadows, skewed images, or very thin strokes may reduce accuracy.
- This version expects one horizontal line of digits, not multiple rows or arbitrary text.
- Confidence is a model probability estimate, not a guarantee of correctness.

#to run the project use this commands
1.python -m pip install -r requirements.txt
2.python train_model.py      
3.streamlit run app.py /python -m streamlit run app.py