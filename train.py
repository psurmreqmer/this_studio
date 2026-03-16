from torch.utils.data import DataLoader
from torchvision import transforms, datasets
import lightning as L
from model import FineTuneModel

# 1. Transformaciones
# ResNet necesita 3 canales, por eso añadimos Lambda para repetir el canal.
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Lambda(lambda x: x.repeat(3, 1, 1)),
    transforms.Normalize((0.5,), (0.5,)) 
])

# 2. Dataset Fashion-MNIST
train_set = datasets.FashionMNIST(root="data", train=True, download=True, transform=transform)
train_loader = DataLoader(train_set, batch_size=32, shuffle=True, num_workers=2)

# 3. Inicializamos el modelo
model = FineTuneModel(num_classes=10)

# 4. El Entrenador
trainer = L.Trainer(
    max_epochs=2, 
    accelerator="auto",
    devices=1
)

# 5. ¡A entrenar!
trainer.fit(model, train_loader)

# 6. Guardar el modelo
trainer.save_checkpoint("fashion_mnist_model.ckpt")