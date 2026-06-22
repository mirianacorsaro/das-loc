import csv
import pandas as pd
from datetime import datetime
import json

def check_format(date_str, fmt):
    try:
        datetime.strptime(date_str, fmt)
        return True
    except ValueError:
         
          return False

def convert_time(df, column = 'Time'):
    
    formats = [
        '%Y/%m/%d %H:%M:%S',
        '%Y/%m/%d %H:%M:%S.%f',
    
        '%Y/%m/%d %H-%M-%S',
        '%Y/%m/%d %H-%M-%S.%f',
        
        '%Y-%m-%d %H:%M:%S',
        '%Y-%m-%d %H:%M:%S.%f',

        '%Y-%m-%d %H-%M-%S',
        '%Y-%m-%d %H-%M-%S.%f',
    ]

    for fmt in formats:
        mask = df[column].apply(lambda x: check_format(str(x), fmt) if pd.notna(x) else False)
        df.loc[mask, column] = pd.to_datetime(df.loc[mask, column], errors='coerce', format=fmt)
    
    df[column] = pd.to_datetime(df[column], errors='coerce')

    return df 

def info_events(gossip_path = 'data/das-events/info/eventsGOSSIP.csv'):

    df = []

    with open(gossip_path, 'r') as result_csv:

        reader = csv.reader(result_csv, delimiter=',')
        next(reader)

        for row in reader:
            ID,Time,Lat,Lon,Dep,MagT,Mag, MagE,Area,Type,Level = map(str, row)
            df.append({'ID': ID, 
                        'Time' : Time,
                        'Lat':Lat,
                        'Lon':Lon,
                        'Dep':Dep,
                        'MagT':MagT,
                        'Mag':Mag,
                        'MagE':MagE})

    return df

def info_all_events(gossip_path = 'data/das-events/info/eventsGOSSIP.csv'):
    return pd.read_csv(gossip_path)

def get_uncert_catalog(id_filename, json_path = 'data/json_events/all_json_events'):

    with open(f'{json_path}/event_{id_filename}.json', "r", encoding="utf-8") as f:
        try:
            data = json.load(f)
            errors = data.get("location", {}).get("errors", {})
            dh = errors.get("dh")
            dv = errors.get("dv")

        except (json.JSONDecodeError, IOError) as e:
            print(f"Errore nel file {id_filename}: {e}")

    dh *= 1000
    return dh, dv

def channels_loc():

    df_stations = pd.read_csv('data/info/Channels_LatLon.csv', delim_whitespace=True)
    localized_set = set(df_stations['iDASCh'].values)

    list_channels = [i for i in range(4584)]

    with open('data/info/Giunzioni.txt') as f:
        lines = f.readlines()
        for c in lines:
            first_ch = int(c.split(' ')[0]) - 1
            last_ch = int(c.split(' ')[1].strip()) - 1
            for ch in range(first_ch, last_ch):
                if ch in list_channels:
                    list_channels.remove(ch)

    new_indices = {i: list_channels[i] for i in range(len(list_channels))}
    
    filtered_indices = {
        k: v for k, v in new_indices.items() if v in localized_set
    }

    return df_stations, filtered_indices
