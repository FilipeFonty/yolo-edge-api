# %%
# Célula 1 - Verificação do dispositivo
import torch
from ultralytics import YOLO

print("PyTorch:", torch.__version__)
print("CUDA disponível:", torch.cuda.is_available())

if torch.cuda.is_available():
    device = 0
    print("GPU:", torch.cuda.get_device_name(0))
else:
    device = "cpu"
    print("GPU CUDA indisponível. Usando CPU.")

# %%
# Célula 2 - Treinamento YOLOv8
if __name__ == "__main__":
    model = YOLO("yolov8n.pt")

    results = model.train(
        data="dataset/exports/epi-v1/data.yaml",
        epochs=5,
        imgsz=320,
        device=device,
        patience=20,
        project="runs",
        name="epi-v1",
    )

    print("Pesos salvos em:", results.save_dir)