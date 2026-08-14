from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from PIL import Image
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import io

# ==================================================
# CNN Architecture
# Must match the architecture used during training
# ==================================================

class CNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# ==================================================
# FastAPI App
# ==================================================

app = FastAPI(
    title="MNIST Digit Classification API",
    description="FastAPI service for MNIST digit recognition using PyTorch",
    version="1.0.0"
)

# ==================================================
# CORS Configuration
# ==================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],      # Restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==================================================
# Device Configuration
# ==================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==================================================
# Load Trained Model
# ==================================================

MODEL_PATH = "mnist_cnn.pth"

model = CNN().to(device)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device
    )
)

model.eval()

print(f"Model loaded successfully from {MODEL_PATH}")

# ==================================================
# Image Preprocessing
# ==================================================

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor()
])

# ==================================================
# Routes
# ==================================================

@app.get("/")
def root():
    return {
        "status": "success",
        "message": "MNIST FastAPI Server Running",
        "model": MODEL_PATH
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:

        image_bytes = await file.read()

        image = Image.open(
            io.BytesIO(image_bytes)
        )

        image = transform(image)

        image = image.unsqueeze(0).to(device)

        with torch.no_grad():

            outputs = model(image)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            confidence, prediction = torch.max(
                probabilities,
                dim=1
            )

        return {
            "prediction": int(prediction.item()),
            "confidence": round(
                float(confidence.item()),
                4
            )
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(e)}"
        )
