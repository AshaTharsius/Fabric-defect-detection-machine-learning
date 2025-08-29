import tkinter as tk
from tkinter import filedialog, Label, Button, messagebox
from PIL import Image, ImageTk
import torch
from torchvision import transforms, models

class FabricDefectDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title('Fabric Defect Detection')
        self.root.geometry('400x500')  # Adjusted window height for better appearance

        # Label to display image (minimized size)
        self.image_label = Label(self.root, text='No image selected', relief="solid")
        self.image_label.pack(pady=20)

        # Label to display prediction result
        self.result_label = Label(self.root, text='Detected defect: None', font=("Helvetica", 14))
        self.result_label.pack(pady=10)

        # Label for suggestion
        self.suggestion_label = Label(self.root, text='Suggestion: None', font=("Helvetica", 12))
        self.suggestion_label.pack(pady=10)

        # Upload button
        self.upload_button = Button(self.root, text='Upload Image', command=self.upload_image, bg='lightblue')
        self.upload_button.pack(pady=10)

        # Define the model architecture (e.g., ResNet18) with 4 output classes
        self.model = models.resnet18(weights=None)  # Set weights to None to avoid pre-trained weights
        num_ftrs = self.model.fc.in_features
        self.model.fc = torch.nn.Linear(num_ftrs, 4)  # Adjust the final layer to match 4 classes

        # Load the model weights
        self.model.load_state_dict(torch.load('fabric_defect_model.pt', map_location=torch.device('cpu')))
        self.model.eval()  # Set the model to evaluation mode

        # Transformation for preprocessing the image
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),  # Resize to match model input size
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])  # Normalize for ResNet
        ])

        # Suggestions based on the defect type
        self.suggestions = {
            "Good": "No defect detected. The fabric is in good condition.",
            "Hole": "Repair the hole by patching or stitching.",
            "Stain": "Treat the stain using appropriate stain remover.",
            "Thread Error": "Re-thread the fabric or adjust the tension."
        }

    def upload_image(self):
        # Open a file dialog to select an image
        file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg;*.jpeg;*.png")])
        if file_path:
            try:
                # Display the selected image
                img = Image.open(file_path)
                img = img.resize((200, 200))  # Resize the image to fit the smaller label
                img_tk = ImageTk.PhotoImage(img)
                self.image_label.config(image=img_tk)
                self.image_label.image = img_tk  # Keep a reference to avoid garbage collection

                # Make the prediction
                prediction = self.predict_image(file_path)
                self.result_label.config(text=f'Detected defect: {prediction}')

                # Show suggestion based on prediction
                suggestion = self.suggestions[prediction]
                self.suggestion_label.config(text=f'Suggestion: {suggestion}')
            except Exception as e:
                messagebox.showerror("Error", f"An error occurred: {str(e)}")

    def predict_image(self, img_path):
        # Load the image and preprocess it
        img = Image.open(img_path)
        img = self.transform(img).unsqueeze(0)  # Apply transforms and add batch dimension

        # Predict using the model
        with torch.no_grad():
            prediction = self.model(img)
            _, predicted_class = torch.max(prediction, 1)
            classes = ["Good", "Hole", "Stain", "Thread Error"]  # Define class names
            return classes[predicted_class.item()]

# Create the main window
if __name__ == '__main__':
    root = tk.Tk()
    app = FabricDefectDetectionApp(root)
    root.mainloop()
