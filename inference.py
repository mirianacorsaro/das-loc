import torch
import numpy as np
from model.das_loc import DASBertCfg, ViTBERTLocalizer
import matplotlib.pyplot as plt
import os
import torch
from dataset.utils.load_dasspp_picks import load_data_test
from training.test import full_inference
from training.utils.plot_train_figures import plot_map_events
import pandas as pd

def load_model(model, weights_path, device):
    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model

def inference(events_path, model, weights):

    device = 'cuda:1' if torch.cuda.is_available() else 'cpu'

    rows = []

    model = load_model(model, weights, device)

    for event in os.listdir(events_path):

        event_path = os.path.join(events_path, event)

        if not os.path.isdir(event_path):
            continue

        print(f"Processing {event}")

        data, first_p, p_picks, s_picks, channels = load_data_test(folder_path=event_path)

        preds, uncs = full_inference(model, data, first_p, p_picks, s_picks, channels)

        for i in range(len(preds)):

            lat, lon, depth, mag, time = preds[i]

            rows.append([time, lat, lon, depth, mag])

    df = pd.DataFrame(rows, columns = ['time', 'lat', 'lon', 'dep', 'mag'])

    csv_out_path = "predicted_catalog.csv"
    df.to_csv(csv_out_path)

    print("CSV salved: ", csv_out_path)

if __name__ == '__main__':
    
    model = ViTBERTLocalizer(DASBertCfg(freeze_vit=False))
    weights_path = 'model/pretrained_models/best_model.pth'

    data_path = 'data'

    inference(data_path, model, weights_path)
    