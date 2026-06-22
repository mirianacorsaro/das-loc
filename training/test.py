import torch
import numpy as np
import utm
from datetime import timedelta

def denormalization(preds, uncert = None):

    def mean_denorm(x, mean, std):
        return x * std + mean

    conversion_info = {'lat_mean': 427347.6891771841, 'lat_std': 1004.3138712705573, 'lon_mean': 4519899.460972323, 'lon_std': 811.77760034623, 'dp_mean': 1.7657216494845362, 'dp_std': 0.7413050551796142, 'mg_mean': 0.5148052691867125, 'mg_std': 0.5816408356849334, 'time_mean': 17.802614547537228, 'time_std': 31.11803241259241, 'lat_min': 422220.30738289177, 'lat_max': 430878.2124950482, 'lon_min': 4516343.432444288, 'lon_max': 4524624.9376167, 'dp_min': 0.13, 'dp_max': 5.37, 'mg_min': -0.8, 'mg_max': 4.6, 'time_min': -1769.6000000000001, 'time_max': 60.019999999999996}

    lat_p  = mean_denorm(preds[:, 0], conversion_info['lat_mean'],  conversion_info['lat_std'])
    lon_p  = mean_denorm(preds[:, 1], conversion_info['lon_mean'],  conversion_info['lon_std'])
    dp_p   = mean_denorm(preds[:, 2], conversion_info['dp_mean'],   conversion_info['dp_std'])
    mg_p   = mean_denorm(preds[:, 3], conversion_info['mg_mean'],   conversion_info['mg_std'])
    time_p = mean_denorm(preds[:, 4], conversion_info['time_mean'], conversion_info['time_std']) / 20.0

    if uncert is not None:
        sigma_lat  = uncert[:, 0] * conversion_info['lat_std']
        sigma_lon  = uncert[:, 1] * conversion_info['lon_std']
        sigma_dp   = uncert[:, 2] * conversion_info['dp_std']
        sigma_mg   = uncert[:, 3] * conversion_info['mg_std']
        sigma_time = uncert[:, 4] * conversion_info['time_std'] / 20.0
    
    all_unc = np.stack([sigma_lat, sigma_lon, sigma_dp, sigma_mg, sigma_time], axis=1)
    all_preds = np.stack([lat_p, lon_p, dp_p, mg_p, time_p], axis=1)
    
    return all_preds, all_unc


def inference(model, data, p_picks, s_picks, channels, device = 'cuda:1'):
    model.eval()

    with torch.no_grad():

        data = torch.tensor(data, dtype=torch.float32).to(device).unsqueeze(0)
        p_picks = torch.tensor(p_picks, dtype=torch.float32).to(device).unsqueeze(0)
        s_picks = torch.tensor(s_picks, dtype=torch.float32).to(device).unsqueeze(0)
        channels = channels.to(device).unsqueeze(0)
        
        output, unc = model(data, channels, p_picks, s_picks)
    
    unc = unc.cpu()
    output = output.cpu()
    output, unc = denormalization(output, unc)

    return output, unc

def run_inference(model, data, first_p, p_picks, s_picks, channels):
    geoms = []
    mags = []

    event_coords = []

    for idx, (d, fp, p, s) in enumerate(zip(data, first_p, p_picks, s_picks)):
        print(f'\nEvent {idx+1}')
        output, unc = inference(model, d, p, s, channels)

        lat, lon, dp, mg, time = output[0]

        origin_time = fp - timedelta(seconds=float(time))

        dlat, dlon = utm.to_latlon(lat, lon, 33, 'T')

        print('Origin time: ', origin_time)
        print('Magnitude: ', mg)
        print('Loc [UTM]: ', lat, lon, dp)
        print(f"Loc [Degrees]: {dlat:.4f}, {dlon:.4f}, {dp:.4f}")
        
        geoms.append((dlon, dlat))
        mags.append(mg) 

        event_coords.append([origin_time, mg, dlat, dlon, dp])
    
    return geoms, mags, event_coords

def full_inference(model, data, first_p, p_picks, s_picks, channels):
    
    source, uncs = [], []

    for idx, (d, fp, p, s) in enumerate(zip(data, first_p, p_picks, s_picks)):
      
        output, unc = inference(model, d, p, s, channels)

        lat, lon, dp, mg, time = output[0]
        ulat, ulon, udp, umg, utime = unc[0]
    
        origin_time = fp - timedelta(seconds=float(time))
        dlat, dlon = utm.to_latlon(lat, lon, 33, 'T')

        source.append([dlat, dlon, dp, mg, str(origin_time)])
        uncs.append([ulat, ulon, udp, umg, utime])
        
    return source, uncs








