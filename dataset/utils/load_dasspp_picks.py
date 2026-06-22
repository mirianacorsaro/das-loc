import numpy as np
import pandas as pd
from .get_info import convert_time
from datetime import datetime, timedelta
import os
import glob
import utm
import re
import numpy as np
import torch

def convert_into_UTM(lat, lon):
    x, y, *_ = utm.from_latlon(lat, lon)
    return x, y

def get_p_s_arrivals(p_s_arrivals, num_channels=400, f_hz=20.):
    p_arrivals = np.full(num_channels, np.nan, dtype=float)
    s_arrivals = np.full(num_channels, np.nan, dtype=float)

    for i in p_s_arrivals:
        ch, phase_index, w_type, _ = i
        time_seconds = phase_index / f_hz 

        if w_type == 1:
            p_arrivals[ch] = time_seconds
        elif w_type == 2:
            s_arrivals[ch] = time_seconds
    
    t0 = np.nanmin(p_arrivals)
    p_arrivals = p_arrivals - t0
    s_arrivals = s_arrivals - t0
    
    p_arrivals = np.nan_to_num(p_arrivals, nan=-1.0)
    s_arrivals = np.nan_to_num(s_arrivals, nan=-1.0)
    
    return p_arrivals, s_arrivals

def get_data(path_stored_features, path_stored_targets, path_stored_p_arrs, path_stored_s_arr,
             path_store_max, catalog_path='data/info/GOSSIP_flegrei.csv',
             main_folder_path='data/DAS-SPP-GaMMA/results/results', data_path='data/RAWDATA',
             save_dt=False, f_hz=20., err_margin=20, window_size=400, chuck_size=1200):

    X, y, p_arr, s_arr = [], [], [], []

    # ----- JSON -------
    coordinates_df = pd.read_csv('data/json_events/GOSSIP_flegrei_with_stations_2025.csv')
    coordinates_df = coordinates_df.rename(columns={
        "id": "#EventID",
        "latitude": "Latitude",
        "longitude": "Longitude",
        "depth": "Depth",
        "md": "MD",
        "date": "Time"
    })
    coord_df = coordinates_df.dropna(subset=["Time", "Latitude", "Longitude", "MD"]).copy()
    coord_df = convert_time(coord_df, 'p_pick')
    coord_df = convert_time(coord_df, 'Time')
    # ------------------

    used_event_ids = set()
    used_das_events = set()

    print("\nLoading data from DAS-SPP-GaMMA...")

    for year in os.listdir(main_folder_path):
        year_path = os.path.join(main_folder_path, year)
        if not os.path.isdir(year_path):
            continue

        for day in os.listdir(year_path):
            day_path = os.path.join(year_path, day)
            if not os.path.isdir(day_path):
                continue

            for event in os.listdir(day_path):
                event_path = os.path.join(day_path, event)
                if not os.path.isdir(event_path):
                    continue

                picking_path = os.path.join(event_path, "picking.npy")
                events_path = os.path.join(event_path, "events.npy")

                if not (os.path.exists(picking_path) and os.path.exists(events_path)):
                    continue

                picking = np.load(picking_path)

                if picking.shape[0] < 200:
                    continue

                events = np.load(events_path, allow_pickle=True)

                existing_arrays = glob.glob(os.path.join(event_path, "array_*.npy"))
                if len(existing_arrays) == 0:
                    continue

                array_path = sorted(existing_arrays)[0]
                array = np.load(array_path)

                base = os.path.basename(array_path)
                ts_str = base.replace("array_", "").replace(".npy", "")

                try:
                    start_time_image = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S.%f")
                except ValueError:
                    try:
                        start_time_image = datetime.strptime(ts_str, "%Y%m%d_%H%M%S_%f")
                    except ValueError:
                        start_time_image = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")

                if start_time_image < datetime(2024, 7, 1, 0, 0, 0):
                    continue

                for idx, _e in enumerate(events, start=1):

                    das_key = (event_path, int(idx))
                    if das_key in used_das_events:
                        continue

                    e_picks = picking[picking[:, 3] == int(idx), :]

                    min_p_index = np.inf
                    for row in e_picks:
                        channel_index, phase_index, phase_type, _ = row
                        phase_index = int(phase_index)
                        if phase_type == 1:
                            min_p_index = min(min_p_index, phase_index)

                    if min_p_index == np.inf:
                        continue

                    first_p_time = start_time_image + timedelta(seconds=(min_p_index / f_hz))

                    # json matching
                    dt = (first_p_time - coord_df["p_pick"]).dt.total_seconds()
                    mask = (dt <= 1.5) & (dt >= -1.5)
                    
                    candidates = coord_df.loc[mask].copy()
                    if candidates.empty:
                        continue

                    candidates = candidates[~candidates["#EventID"].isin(used_event_ids)]
                    if candidates.empty:
                        continue

                    candidates["abs_dt"] = (first_p_time - candidates["p_pick"]).abs().dt.total_seconds()
                    gossip_row = candidates.sort_values("abs_dt").iloc[0]

                    eid = gossip_row["#EventID"]
                    
                    used_event_ids.add(eid)
                    used_das_events.add(das_key)

                    start_time = max(0, int(min_p_index) - err_margin)
                    if start_time + window_size > chuck_size:
                        start_time = chuck_size - window_size
                    if start_time < 0:
                        continue

                    event_clip = array[:, start_time: start_time + window_size]

                    # p/s arrivals
                    p_picks, s_picks = get_p_s_arrivals(e_picks)

                    # target
                    lat, lon = float(gossip_row["Latitude"]), float(gossip_row["Longitude"])
                    dp, mg = float(gossip_row["Depth"]), float(gossip_row["MD"])

                    lat_u, lon_u = convert_into_UTM(lat, lon)

                    min_s_index = np.inf
                    for row in e_picks:
                        channel_index, phase_index, phase_type, _ = row
                        phase_index = int(phase_index)
                        if phase_type == 1:
                            min_s_index = min(min_s_index, phase_index)

                    if min_s_index == np.inf:
                        continue
                        
                    first_s_time = start_time_image + timedelta(seconds=(min_s_index / f_hz))

                    event_index = (first_s_time - gossip_row["Time"]).total_seconds() * f_hz
                    target = [eid, float(lat_u), float(lon_u), float(dp), float(mg), float(event_index)]

                    if event_index > 0:
                        X.append(event_clip)
                        y.append(target)
                        p_arr.append(p_picks)
                        s_arr.append(s_picks)

    X = np.stack(X)
    y = np.stack(y)
    p_arr = np.stack(p_arr)
    s_arr = np.stack(s_arr)

    print('\nLen. dataset: ', len(X))

    if save_dt:
        np.save(path_stored_features, X)
        np.save(path_stored_targets, y)
        np.save(path_stored_p_arrs, p_arr)
        np.save(path_stored_s_arr, s_arr) 

    return X, y, p_arr, s_arr, None


def load_data_test(folder_path, chuck_size = 1200, f_hz = 20., err_margin = 100, window_size = 400, start_time_image = None):
    
    X, first_p, p_arr, s_arr = [], [], [], []

    channels = get_fibre_channels()

    picking = np.load(os.path.join(f'{folder_path}', 'picking.npy'))
    events = np.load(os.path.join(f'{folder_path}', 'events.npy'), allow_pickle = True)
    existing_arrays = glob.glob(os.path.join(f'{folder_path}', 'array_*.npy'))
    existing_arrays = existing_arrays[0]
    data = np.load(existing_arrays)
    
    base = os.path.basename(existing_arrays)
    ts_str = base.replace("array_", "").replace(".npy", "")
    
    try:
        start_time_image = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S.%f")
    except ValueError:
        try:
            start_time_image = datetime.strptime(ts_str, "%Y%m%d_%H%M%S_%f")
            
        except ValueError:
            start_time_image = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
                    
    for idx, e in enumerate(events):
                    
        e_picks = picking[picking[:, 3] == int(idx+1), :]
    
        min_p_index = chuck_size

        for row in e_picks:
        
            channel_index, phase_index, phase_type, _ = row
            channel_index = int(channel_index)
            phase_index = int(phase_index)

            if phase_type == 1:
                min_p_index = min(min_p_index, phase_index)
            
        if min_p_index == float('inf'):
            continue 
        
        first_p_time = start_time_image + timedelta(seconds = (min_p_index / f_hz))

        start_time = max(0, min_p_index - err_margin)

        if start_time + window_size > chuck_size:
            start_time = chuck_size -  window_size     

        # get window
        event_clip = data[:, start_time:start_time + window_size]
        
        # get ps arrivals
        p_picks, s_picks = get_p_s_arrivals(e_picks)

        X.append(event_clip)
        first_p.append(first_p_time)
        p_arr.append(p_picks)
        s_arr.append(s_picks)

    return X, first_p, p_arr, s_arr, channels

def get_fibre_channels():
    ch_lats, ch_lons = get_channels_loc()
    ch_lat_mean, ch_lat_std = np.mean(ch_lats), np.std(ch_lats)
    ch_lon_mean, ch_lon_std = np.mean(ch_lons), np.std(ch_lons)

    latitudes = (ch_lats - ch_lat_mean) / ch_lat_std
    longitudes = (ch_lons - ch_lon_mean) / ch_lon_std
    lat_lon_tensor = torch.tensor(np.stack([latitudes, longitudes]), dtype=torch.float32)  
        
    return lat_lon_tensor

def get_channels_loc(path = 'dataset/info/Flegrei_Channels.otcfg'):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    numbers = re.findall(r'[-+]?\d+\.\d+', text)
    values = np.array(numbers, dtype=float)
    coords = values.reshape(-1, 2)  
    ch_lats, ch_lons = coords[:, 0], coords[:, 1]
    ch_lats, ch_lons = convert_into_UTM(ch_lats, ch_lons)
    return ch_lats, ch_lons
