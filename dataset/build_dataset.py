import numpy as np
from torch.utils.data import Dataset,  random_split, DataLoader, WeightedRandomSampler
import torch
import torch
import matplotlib.pyplot as plt
import random
from sklearn.neighbors import KernelDensity
import numpy as np
from .utils.get_info import get_uncert_catalog
from sklearn.neighbors import KernelDensity
from .utils.load_dasspp_picks import get_data, get_channels_loc

class DASPicksLocDataset(Dataset):
    def __init__(self, data, targets, p, s, data_augmentation=False, 
                 catalog_path='data/info/GOSSIP_flegrei.csv', normalization_info=None, 
                 channels_path = 'dataset/info/Flegrei_Channels.otcfg', normalization = 'mean'):
        super().__init__()

        self.data = data
        self.targets = targets
        self.p = p
        self.s = s
        
        if normalization_info is None:
            targets  = targets[:, 1:].astype(float)
            
            self.lat_mean, self.lat_std = np.mean(targets[:, 0]), np.std(targets[:, 0])
            self.lon_mean, self.lon_std = np.mean(targets[:, 1]), np.std(targets[:, 1])
            self.dp_mean, self.dp_std = np.mean(targets[:, 2]), np.std(targets[:, 2])
            self.mg_mean, self.mg_std = np.mean(targets[:, 3]), np.std(targets[:, 3])
            self.time_mean, self.time_std = np.mean(targets[:, 4]), np.std(targets[:, 4])

            self.lat_min, self.lat_max = np.min(targets[:, 0]), np.max(targets[:, 0])
            self.lon_min, self.lon_max = np.min(targets[:, 1]), np.max(targets[:, 1])
            self.dp_min, self.dp_max = np.min(targets[:, 2]), np.max(targets[:, 2])
            self.mg_min, self.mg_max = np.min(targets[:, 3]), np.max(targets[:, 3])
            self.time_min, self.time_max = np.min(targets[:, 4]), np.max(targets[:, 4])
        else:
            for k, v in normalization_info.items():
                setattr(self, k, v)

        # Channels location
        self.ch_lats, self.ch_lons =  get_channels_loc(channels_path)
        self.ch_lat_mean, self.ch_lat_std = np.mean(self.ch_lats), np.std(self.ch_lats)
        self.ch_lon_mean, self.ch_lon_std = np.mean(self.ch_lons), np.std(self.ch_lons)

        # Dataset split
        self.data_augmentation = data_augmentation
        self.weight = self.get_distance_for_weigths()
        self.norm = normalization
    
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):

        features = self.data[idx]
        target = self.targets[idx]
        p_arrivals = self.p[idx]
        s_arrivals = self.s[idx]
        
        # Normalization
        target = target.astype(float)
        id, lat, lon, depth, mag, time = target
        dh, dv = get_uncert_catalog(int(id))
    
        if self.data_augmentation:
            lat += random.uniform(-dh, dh)
            lon += random.uniform(-dh, dh)
            depth += random.uniform(-dv, dv)

        if self.norm == 'mean':
            lat_norm = (lat - self.lat_mean) / (self.lat_std)
            lon_norm = (lon - self.lon_mean) / (self.lon_std)
            dp_norm = (depth - self.dp_mean) / (self.dp_std)
            mg_norm = (mag - self.mg_mean) / (self.mg_std)
            time_norm = (time - self.time_mean) / (self.time_std)
        else:
            lat_norm = (lat - self.lat_min) / (self.lat_max - self.lat_min)
            lon_norm = (lon - self.lon_min) / (self.lon_max - self.lon_min)
            dp_norm = (depth - self.dp_min) / (self.dp_max - self.dp_min)
            mg_norm = (mag - self.mg_min) / (self.mg_max - self.mg_min)
            time_norm = (time - self.time_min) / (self.time_max - self.time_min)

        # get channel location
        latitudes = (self.ch_lats - self.ch_lat_mean) / self.ch_lat_std
        longitudes = (self.ch_lons - self.ch_lon_mean) / self.ch_lon_std
        
        return (
            torch.tensor(features, dtype=torch.float32),
            torch.tensor(np.stack([latitudes, longitudes]), dtype=torch.float32),
            torch.tensor([lat_norm, lon_norm, dp_norm, mg_norm, time_norm], dtype=torch.float32),
            torch.tensor(p_arrivals, dtype=torch.float32),
            torch.tensor(s_arrivals, dtype=torch.float32),
            torch.tensor(id, dtype=torch.float32),
        )
    
    def get_distance_for_weigths(self):
    
        norm_targets = []

        depth_weight = 1.5
       
        for t in self.targets:
            t = t[1:].astype(float)
            norm_targets.append([
                (t[0] - self.lat_mean) / self.lat_std,
                (t[1] - self.lon_mean) / self.lon_std,
                (t[2] - self.dp_mean) / self.dp_std,
                (t[3] - self.mg_mean) / self.mg_std,
                (t[4] - self.time_mean) / self.time_std
            ])

        norm_targets = np.array(norm_targets)

        kde = KernelDensity(bandwidth=0.5, kernel='gaussian')
        kde.fit(norm_targets)
        log_densities = kde.score_samples(norm_targets)
        weights = 1.0 / (np.exp(log_densities) + 1e-8) 

        return weights / np.mean(weights)

    
def visualize_all_predictions(dataset, save_path):
    
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')

    n_points = len(dataset)
    colors = plt.cm.viridis(np.linspace(0, 1, n_points))

    for i, (input, loc, _, _) in enumerate(dataset):
        lat_true, lon_true, dp_true = loc[:3]

        ax.scatter(lat_true, lon_true, dp_true,
                   color=colors[i], s=40, edgecolors='none')

        ax.plot([lat_true],
                [lon_true],
                [dp_true],
                color=colors[i], linestyle='--', linewidth=1, alpha=0.6)
    
    ax.set_xlabel('Latitude')
    ax.set_ylabel('Longitude')
    ax.set_zlabel('Depth')
    plt.tight_layout()
    plt.savefig(f"{save_path}.png")
    plt.close()

def get_dataset(path_stored_features, path_stored_targets, path_stored_p_arrs, path_stored_s_arr, path_store_max):

    X, y, p_arr, s_arr, _ = get_data(path_stored_features, path_stored_targets, path_stored_p_arrs, path_stored_s_arr, path_store_max)
  
    # Split indices
    num_samples = len(X)
    train_size = int(0.9 * num_samples)
    test_size = num_samples - train_size
    all_indices = list(range(num_samples))
    
    generetor = torch.Generator().manual_seed(40)
    train_test_split = random_split(all_indices, [train_size, test_size], generator=generetor)
    train_val_split = random_split(train_test_split[0], [int(0.9 * len(train_test_split[0])), len(train_test_split[0]) - int(0.9 * len(train_test_split[0]))], generator=generetor)

    train_indices = train_val_split[0]
    val_indices = train_val_split[1]
    test_indices = train_test_split[1]

    # Split data
    X_train, y_train, p_train, s_train= X[train_indices], y[train_indices], p_arr[train_indices], s_arr[train_indices]
    X_val, y_val, p_val, s_val = X[val_indices], y[val_indices], p_arr[val_indices], s_arr[val_indices]
    X_test, y_test, p_test, s_test = X[test_indices], y[test_indices], p_arr[test_indices], s_arr[test_indices]

    train_dataset = DASPicksLocDataset(X_train, y_train, p_train, s_train, data_augmentation=True)

    # Extract normalization parameters
    normalization_info = {
        'lat_mean': train_dataset.lat_mean,
        'lat_std': train_dataset.lat_std,
        'lon_mean': train_dataset.lon_mean,
        'lon_std': train_dataset.lon_std,
        'dp_mean': train_dataset.dp_mean,
        'dp_std': train_dataset.dp_std,
        'mg_mean': train_dataset.mg_mean,
        'mg_std': train_dataset.mg_std,
        'time_mean': train_dataset.time_mean,
        'time_std': train_dataset.time_std,

        'lat_min': train_dataset.lat_min,
        'lat_max': train_dataset.lat_max,
        'lon_min': train_dataset.lon_min,
        'lon_max': train_dataset.lon_max,
        'dp_min': train_dataset.dp_min,
        'dp_max': train_dataset.dp_max,
        'mg_min': train_dataset.mg_min,
        'mg_max': train_dataset.mg_max,
        'time_min': train_dataset.time_min,
        'time_max': train_dataset.time_max,
    }

    # Val and test dataset 
    val_dataset = DASPicksLocDataset(X_val, y_val, p_val, s_val, data_augmentation=False, normalization_info=normalization_info)
    test_dataset = DASPicksLocDataset(X_test, y_test, p_test, s_test, data_augmentation=False, normalization_info=normalization_info)
        
    print(normalization_info)
    
    print("\nLen. train dataset: ", len(train_dataset))
    print("Len. val dataset: ", len(val_dataset))
    print("Len. test dataset: ", len(test_dataset))

    sampler = WeightedRandomSampler(train_dataset.weight, len(train_dataset.weight), replacement= True)
   
    return train_dataset, val_dataset, test_dataset, sampler

def get_dataloader(batch_size=4, path_stored_features='localization_waveform/dataset/data/features/features.npy',
                   path_stored_targets='localization_waveform/dataset/data/targets/targets.npy',
                   path_stored_p_arr ='localization_waveform/dataset/data/ids/p_arrs.npy',
                   path_stored_s_arr ='localization_waveform/dataset/data/ids/s_arrs.npy',
                   path_stored_max_arr ='localization_waveform/dataset/data/ids/max_arrs.npy'):

    train_dataset, val_dataset, test_dataset, sampler = get_dataset(path_stored_features, path_stored_targets, path_stored_p_arr, path_stored_s_arr, path_stored_max_arr)
    
    # Dataloader
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, num_workers=4, pin_memory=True, drop_last=True, sampler=sampler)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, num_workers=4, pin_memory=True, drop_last=True, shuffle=False)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size,num_workers=4, pin_memory=True, drop_last=True, shuffle=False)

    print(f"\nLen. train dataloader: {len(train_dataloader)}")
    print(f"Len. val dataloader: {len(val_dataloader)}")
    print(f"Len. test dataloader: {len(test_dataloader)}")

    # Info normalizzazione
    conversion_info = {
        k: getattr(train_dataset, k)
        for k in [
            'lat_mean', 'lat_std', 'lon_mean', 'lon_std',
            'dp_mean', 'dp_std', 'mg_mean', 'mg_std',
            'time_mean', 'time_std', 'lat_min', 'lat_max', 'lon_min', 
            'lon_max', 'dp_min', 'dp_max', 'mg_min', 'mg_max', 
            'time_min', 'time_max'
        ]
    }

    return train_dataloader, val_dataloader, test_dataloader, conversion_info

def denormalization(all_targets, all_preds, all_uncert=None, all_sigmas=None,
                    conversion_info=None, normalization='mean', fs=20.0):

    def to_numpy(x):
        if x is None:
            return None
        if isinstance(x, np.ndarray):
            return x
        return x.detach().cpu().numpy()

    def mean_denorm(x, mean, std):
        return x * std + mean

    def minmax_denorm(x, min_val, max_val):
        return x * (max_val - min_val) + min_val

    preds   = to_numpy(all_preds)
    targets = to_numpy(all_targets)
    uncert  = to_numpy(all_uncert)
    errors  = to_numpy(all_sigmas)

    if normalization == 'mean':
        lat_p  = mean_denorm(preds[:, 0], conversion_info['lat_mean'],  conversion_info['lat_std'])
        lon_p  = mean_denorm(preds[:, 1], conversion_info['lon_mean'],  conversion_info['lon_std'])
        dp_p   = mean_denorm(preds[:, 2], conversion_info['dp_mean'],   conversion_info['dp_std'])
        mg_p   = mean_denorm(preds[:, 3], conversion_info['mg_mean'],   conversion_info['mg_std'])
        time_p = mean_denorm(preds[:, 4], conversion_info['time_mean'], conversion_info['time_std']) / fs

        lat_t  = mean_denorm(targets[:, 0], conversion_info['lat_mean'],  conversion_info['lat_std'])
        lon_t  = mean_denorm(targets[:, 1], conversion_info['lon_mean'],  conversion_info['lon_std'])
        dp_t   = mean_denorm(targets[:, 2], conversion_info['dp_mean'],   conversion_info['dp_std'])
        mg_t   = mean_denorm(targets[:, 3], conversion_info['mg_mean'],   conversion_info['mg_std'])
        time_t = mean_denorm(targets[:, 4], conversion_info['time_mean'], conversion_info['time_std']) / fs

        if uncert is not None:
            sigma_lat  = uncert[:, 0] * conversion_info['lat_std']
            sigma_lon  = uncert[:, 1] * conversion_info['lon_std']
            sigma_dp   = uncert[:, 2] * conversion_info['dp_std']
            sigma_mg   = uncert[:, 3] * conversion_info['mg_std']
            sigma_time = uncert[:, 4] * conversion_info['time_std'] / fs
            uncert_den = np.stack([sigma_lat, sigma_lon, sigma_dp, sigma_mg, sigma_time], axis=1)
        else:
            uncert_den = None

        if errors is not None:
            err_lat  = errors[:, 0] * conversion_info['lat_std']
            err_lon  = errors[:, 1] * conversion_info['lon_std']
            err_dp   = errors[:, 2] * conversion_info['dp_std']
            err_mg   = errors[:, 3] * conversion_info['mg_std']
            err_time = errors[:, 4] * conversion_info['time_std'] / fs
            err_den  = np.stack([err_lat, err_lon, err_dp, err_mg, err_time], axis=1)
        else:
            err_den = None

    else:
        lat_p  = minmax_denorm(preds[:, 0], conversion_info['lat_min'],  conversion_info['lat_max'])
        lon_p  = minmax_denorm(preds[:, 1], conversion_info['lon_min'],  conversion_info['lon_max'])
        dp_p   = minmax_denorm(preds[:, 2], conversion_info['dp_min'],   conversion_info['dp_max'])
        mg_p   = minmax_denorm(preds[:, 3], conversion_info['mg_min'],   conversion_info['mg_max'])
        time_p = minmax_denorm(preds[:, 4], conversion_info['time_min'], conversion_info['time_max']) / fs

        lat_t  = minmax_denorm(targets[:, 0], conversion_info['lat_min'],  conversion_info['lat_max'])
        lon_t  = minmax_denorm(targets[:, 1], conversion_info['lon_min'],  conversion_info['lon_max'])
        dp_t   = minmax_denorm(targets[:, 2], conversion_info['dp_min'],   conversion_info['dp_max'])
        mg_t   = minmax_denorm(targets[:, 3], conversion_info['mg_min'],   conversion_info['mg_max'])
        time_t = minmax_denorm(targets[:, 4], conversion_info['time_min'], conversion_info['time_max']) / fs

        scales = np.array([
            conversion_info['lat_max']  - conversion_info['lat_min'],
            conversion_info['lon_max']  - conversion_info['lon_min'],
            conversion_info['dp_max']   - conversion_info['dp_min'],
            conversion_info['mg_max']   - conversion_info['mg_min'],
            (conversion_info['time_max'] - conversion_info['time_min']) / fs, 
        ], dtype=np.float64)

        if uncert is not None:
            uncert_den = uncert * scales
        else:
            uncert_den = None

        if errors is not None:
            err_den = errors * scales
        else:
            err_den = None

    all_targets_den = np.stack([lat_t, lon_t, dp_t, mg_t, time_t], axis=1)
    all_preds_den   = np.stack([lat_p, lon_p, dp_p, mg_p, time_p], axis=1)

    return all_targets_den, all_preds_den, uncert_den, err_den
