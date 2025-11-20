from PIL import Image
import torch
from torchvision import transforms, models

# Same transform as before
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

classes = ['Apple_scab', 'Black_rot', 'Cedar_apple_rust', 'healthy', 'Powdery_mildew', 'Alternaria_leaf_spot']

model = models.resnet18(weights='IMAGENET1K_V1')
num_features = model.fc.in_features
model.fc = torch.nn.Linear(num_features, len(classes))
model.load_state_dict(torch.load("apple_leaf_model.pth", map_location='cpu'))
model.eval()

# ✅ Convert RGBA → RGB
img = Image.open("./dataset/appleleaf.PNG").convert("RGB")
img_t = transform(img).unsqueeze(0)

with torch.no_grad():
    output = model(img_t)
    _, predicted = torch.max(output, 1)

print("Predicted class:", classes[predicted.item()])
