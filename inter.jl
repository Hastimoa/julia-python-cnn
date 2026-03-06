using PyCall

torch = pyimport("torch")
nn = pyimport("torch.nn")
torchvision = pyimport("torchvision.transforms")
PIL = pyimport("PIL.Image")


py"""
import torch
import torch.nn as nn

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.fc = nn.Sequential(
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x
"""

CNN = py"CNN"

model = CNN()
model_path = joinpath(@__DIR__, "mnist_cnn.pth")
model.load_state_dict(torch.load(model_path, map_location="cpu"))
model.eval()


transform = torchvision.Compose([
    torchvision.ToTensor(),
    torchvision.Normalize((0.5,), (0.5,))
])

function predict_image(path)
    img = PIL.open(path).convert("L")
    img = img.resize((28, 28))
    ImageOps = pyimport("PIL.ImageOps")
    img = ImageOps.invert(img)

    img = transform(img)
    img = img.unsqueeze(0)

    output = model(img)
    _, predicted = torch.max(output, 1)

    println("Tahmin edilen rakam: ", Int(predicted.item()))
end

println("Dosya yolu gir:")
path = strip(readline())

# kullanıcı "..." yazdıysa tırnakları kaldır
path = replace(path, "\"" => "")

if isempty(path)
    println("Boş bıraktın. Örnek: 7.png veya C:\\Users\\Hasti\\julia pyhton\\7.png")
    exit()
end

predict_image(path)