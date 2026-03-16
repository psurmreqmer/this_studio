import gradio as gr
import torch
from model import FineTuneModel 
from torchvision import transforms
from PIL import Image

# 1. Cargamos el modelo

try:
    model = FineTuneModel.load_from_checkpoint("fashion_mnist_model.ckpt")
    model.eval()
    print("Modelo cargado correctamente")
except Exception as e:
    print(f"No se pudo cargar el checkpoint: {e}")

# 2. Definimos las etiquetas de Fashion-MNIST (en el orden correcto del dataset)
labels = [
    "Camiseta", "Pantalón", "Jersey", "Vestido", "Abrigo", 
    "Sandalia", "Camisa", "Zapatilla", "Bolso", "Botín"
]

# 3. Función que predice
def predict(img):

   img = img.convert("RGB")

   transform = transforms.Compose([
       transforms.Resize((224, 224)),
       transforms.ToTensor(),
       transforms.Normalize((0.5,), (0.5,)) # Normalización recomendada
   ])
   
   # Transformar y añadir dimensión de lote
   img_tensor = transform(img)
   img_batch = torch.unsqueeze(img_tensor, 0) 

   with torch.no_grad():
       logits = model(img_batch)
       probs = torch.nn.functional.softmax(logits[0], dim=0)
  
   return {labels[i]: float(probs[i]) for i in range(10)}

# 4. Crear la interfaz
interface = gr.Interface(
   fn=predict,
   inputs=gr.Image(type="pil"),
   outputs=gr.Label(num_top_classes=3),
   title="Clasificador Fashion-MNIST",
   description="Sube una prenda de ropa para identificarla."
)

if __name__ == "__main__":
    interface.launch(share=True)