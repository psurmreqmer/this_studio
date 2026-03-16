from torch import nn, optim
from torchvision import models
import torch.nn.functional as F
import lightning as L

class FineTuneModel(L.LightningModule):
    def __init__(self, num_classes=10):
        super().__init__()

        # 1. Cargamos ResNet18 preentrenado
        self.feature_extractor = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        
        # 2. Congelamos las capas iniciales
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
            
        # 3. Ajustamos la última capa para Fashion-MNIST (10 clases)
        n_inputs = self.feature_extractor.fc.in_features
        self.feature_extractor.fc = nn.Linear(n_inputs, num_classes)

    def forward(self, x):
        return self.feature_extractor(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def configure_optimizers(self):
        # Solo optimizamos los parámetros de la capa final que no están congelados
        return optim.Adam(self.parameters(), lr=1e-3)