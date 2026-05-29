from fastapi import APIRouter, UploadFile, HTTPException, File
import torch
import torchaudio
import torch.nn as nn
import torch.nn.functional as F
import io
import os
import soundfile as sf
import pandas as pd
from torchaudio import transforms
from torch.utils.data import Dataset

df = pd.read_csv('mysite/metdata/esc50.csv')


class Environment(nn.Module):
    def __init__(self):
        super().__init__()

        self.first = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.3),

            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4))
        )

        self.second = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 50)
        )

    def forward(self, x):
        x = self.first(x)
        x = self.second(x)
        return x



label = torch.load('mysite/pth/label_sound.pth')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
label_to_index = {word: ind for ind, word in enumerate(label)}
index_to_label = {ind: word for ind, word in enumerate(label)}

model = Environment()
model.load_state_dict(torch.load('mysite/pth/envSound.pth', map_location=device))
model.to(device)
model.eval()

max_len = 500

transform = transforms.MelSpectrogram(
    sample_rate=16000,
    n_mels=64,
)

class EnvSound(Dataset):
    def __init__(self, data_path, transform, max_len, df, label_to_index):
        self.data_path = data_path
        self.transform = transform
        self.max_len = max_len
        self.label_to_index = label_to_index
        self.audio = []

        for root, _, files in os.walk(data_path):
            for file in files:
                if file.endswith('.wav'):
                    file_path = os.path.join(root, file)
                    matching_rows = df[df['filename'] == file]['category']
                    if not matching_rows.empty:
                        classes = list(matching_rows)[0]
                        self.audio.append((file_path, classes))

    def __len__(self):
        return len(self.audio)

    def __getitem__(self, ind):
        file_path, classes = self.audio[ind]
        wf, sr = torchaudio.load(file_path)

        if wf.shape[0] > 1:
            wf = wf.mean(dim=0, keepdim=True)

        if sr != 16000:
            resample = transforms.Resample(orig_freq=sr, new_freq=16000)
            wf = resample(wf)

        spec = self.transform(wf)

        if spec.shape[2] > self.max_len:
            spec = spec[:, :, :self.max_len]

        if spec.shape[2] < self.max_len:
            count_len = self.max_len - spec.shape[2]
            spec = F.pad(spec, (0, count_len))

        return spec, self.label_to_index[classes]


def change_audio(waveform, sample_rate):
    if sample_rate != 16000:
        new_sr = transforms.Resample(orig_freq=sample_rate, new_freq=16000)
        waveform = new_sr(waveform)

    spec = transform(waveform).squeeze(0)

    if spec.shape[-1] > max_len:
        spec = spec[:, :max_len]

    if spec.shape[-1] < max_len:
        count_len = max_len - spec.shape[-1]
        spec = F.pad(spec, (0, count_len))

    return spec


enviromental_app = APIRouter(prefix='/env', tags=['EnvSound'])


@enviromental_app.post('/')
async def predict_audio(file: UploadFile = File(...)):
    try:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=401, detail='File is empty')


        wf, sr = sf.read(io.BytesIO(data), dtype='float32')
        wf = torch.tensor(wf)

        if wf.dim() == 1:
            wf = wf.unsqueeze(0)
        else:
            wf = wf.T

        spec = change_audio(wf, sr).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(spec)
            pred_index = torch.argmax(y_pred, dim=1).item()
            pred_class = index_to_label[pred_index]
            return {'Index': pred_index, 'Class': pred_class}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

