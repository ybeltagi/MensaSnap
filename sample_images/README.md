# Menu images

These existing images are used for manual development and evaluation.
MensaSnap's Try example reads a real crop of menu-3rd.jpg through the OCR engine.

The crop coordinates and manually transcribed references used by evaluate.py are
in evaluation/cases.json. Images are not training data for an app-trained model.
For an independent evaluation, add new photos that were not used to choose or
tune the implementation. Keep all photos of the same menu in the same split.

Ordinary users upload photos directly through the app. No file editing is needed.
The app keeps uploads in memory and does not add them to this folder.
