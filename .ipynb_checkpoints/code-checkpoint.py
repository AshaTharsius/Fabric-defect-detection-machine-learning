import tkinter as tk
from tkinter import filedialog, Label, Button, messagebox
from PIL import Image, ImageTk
import torch
import torchvision.transforms as transforms
from torchvision import models
import numpy as np

# Define class names (ensure this matches your dataset classes)
class_names = ['good', 'hole', 'stain', 'thread error']

# Load the pre-trained PyTorch model
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, len(class_names))  # Adjust the final layer for the number of defect types
model.load_state_dict(torch.load(model.load_state_dict(torch.load(r"C:\Users\ASHA\Desktop\FINAL Project\Untitled4.ipynb", map_location=device))
))  # Load your trained model
model.eval()

# Function to preprocess the image
def preprocess_image(image_path):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    image = Image.open(image_path).convert('RGB')
    image = transform(image).unsqueeze(0)
    return image

# Function to identify defect and provide suggestions
def identify_defect_with_suggestion(image):
    if image is None:
        return "Invalid Image", "No suggestion available"

    with torch.no_grad():
        outputs = model(image.to(device))
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        _, predicted = torch.max(outputs, 1)
        defect_type = class_names[predicted.item()]

        # Provide suggestions based on defect type
        suggestions = {
            'good': "No defect detected. The fabric is in good condition.",
            'hole': "Suggestion: Repair the hole by patching or stitching.",
            'stain': "Suggestion: Treat the stain using appropriate stain remover.",
            'thread error': "Suggestion: Re-thread the fabric or adjust the tension."
        }

        return defect_type, suggestions[defect_type]

class FabricDefectDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title('Fabric Defect Detection')
        self.root.geometry('400x400')

        self.image_label = Label(self.root, text='No image selected', relief="solid")
        self.image_label.pack(pady=20)

        self.result_label = Label(self.root, text='Prediction: None', font=("Helvetica", 14))
        self.result_label.pack(pady=10)

        self.suggestion_label = Label(self.root, text='Suggestion: None', font=("Helvetica", 12))
        self.suggestion_label.pack(pady=10)

        self.upload_button = Button(self.root, text='Upload Image', command=self.upload_image, bg='lightblue')
        self.upload_button.pack(pady=10)

    def upload_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg;*.jpeg;*.png")])
        if file_path:
            try:
                img = Image.open(file_path)
                img = img.resize((200, 200))
                img_tk = ImageTk.PhotoImage(img)
                self.image_label.config(image=img_tk)
                self.image_label.image = img_tk  # Keep a reference to avoid garbage collection

                # Make the prediction
                image = preprocess_image(file_path)
                predicted_defect, suggestion = identify_defect_with_suggestion(image)

                self.result_label.config(text=f'Prediction: {predicted_defect}')
                self.suggestion_label.config(text=f'Suggestion: {suggestion}')
            except Exception as e:
                messagebox.showerror("Error", f"An error occurred: {str(e)}")

# Create the main window
if __name__ == '__main__':
    root = tk.Tk()
    app = FabricDefectDetectionApp(root)
    root.mainloop()
