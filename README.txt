STEEL SURFACE DEFECT DETECTION - VISUAL STUDIO CODE SETUP

1. Install Python 3.10 or 3.11 (recommended for a straightforward TensorFlow setup).
2. Open this folder in Visual Studio Code.
3. Open Terminal > New Terminal.
4. Create and activate a virtual environment (Windows PowerShell):

   py -3.11 -m venv .venv
   .venv\Scripts\Activate.ps1

   If PowerShell blocks activation, use Command Prompt instead:
   .venv\Scripts\activate.bat

5. Install packages:

   python -m pip install --upgrade pip
   pip install -r requirements.txt

6. Put the dataset files in this structure:

   steel_defect_vs_code/
       steel_defect_detection.py
       app.py
       requirements.txt
       data/
           train.csv
           train_images/
               <the image files named in train.csv>

   The CSV must have the columns ImageId, ClassId, EncodedPixels.

7. Train and evaluate the model:

   python steel_defect_detection.py

   Training saves steel_defect_unet.keras and the best checkpoint
   steel_unet_best.keras in this project folder.

8. Start the image-upload web interface after training:

   streamlit run app.py

NOTES
- This project needs the Severstal-style labelled training CSV and training images;
  the notebook did not include the dataset itself.
- The original notebook's image size, U-Net structure, loss, epoch count,
  batch size, threshold and main processing flow have been retained.
- MAX_IMAGES is set to 1200 as in the notebook. Set it to None in
  steel_defect_detection.py to use all annotated images, if your machine has
  enough RAM/GPU memory.
- If you get an out-of-memory error, reduce MAX_IMAGES and/or BATCH_SIZE.
- TensorFlow GPU support depends on your operating system, hardware and
  TensorFlow version. CPU training is also possible but may be slow.
