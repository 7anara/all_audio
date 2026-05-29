from fastapi import APIRouter, HTTPException, UploadFile, File
import torch
import torch.nn as nn
from torchaudio import transforms
import torch.nn.functional as F
import io
import soundfile as sf

class CheckAudio(nn.Module):
  def __init__(self):
    super().__init__()
    self.first = nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((8, 8))
    )
    self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(32 * 8 * 8, 128),
        nn.ReLU(),
        nn.Linear(128, 8),
    )
  def forward(self, x):
    x = x.unsqueeze(1)
    x = self.first(x)
    x = self.second(x)
    return x

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


transform = transforms.MelSpectrogram(
    sample_rate=48000,
    n_mels=64,
)

max_len = 1200

labels = torch.load('mysite/pth/label_to_emo.pth')
index_to_label = {i: n for i, n in enumerate(labels)}

model = CheckAudio()
model.load_state_dict((torch.load('mysite/pth/model_to_emo.pth', map_location=device)))
model.to(device)
model.eval()

def change_audio(waveform, sr):
    if sr != 48000:
       resample = transforms.Resample(orig_freq=sr, new_freq=48000)
       waveform = resample(waveform)

    spec = transform(waveform).squeeze(0)

    if spec.shape[1] > max_len:
      spec = spec[:, :max_len]

    if spec.shape[1] < max_len:
      count_len = max_len - spec.shape[1]
      spec = F.pad(spec, (0, count_len))

    return spec


emotional_app_router = APIRouter(prefix='/emotional', tags=['Emotional_Sound'])

@emotional_app_router.post('/')
async def predict_audio(file: UploadFile = File(...)):
    try:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail='Пустой файл')

        wf, sr = sf.read(io.BytesIO(data), dtype='float32')
        wf = torch.tensor(wf).T

        if wf.ndim == 2:
            wf = wf.mean(dim=0, keepdim=True)

        spec = change_audio(wf, sr)

        if spec.ndim == 3 and spec.shape[0] == 1:
            spec = spec.squeeze(0)

        spec = spec.unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(spec)
            pred_ind = torch.argmax(y_pred, dim=1).item()
            pred_class = index_to_label[pred_ind]

        return {
            "index": pred_ind,
            "class": pred_class
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
