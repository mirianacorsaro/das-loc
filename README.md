# DAS-LOC

PyTorch implementation of DAS-LOC for earthquake localization and magnitude estimation on DAS (Distributed Acoustic Sensing) data. DAS-LOC is based on Vison Language Transformer.

<p align="center">
  <img height="350" alt="image" src="https://github.com/user-attachments/assets/aa0e21d5-e570-48a7-a305-72543ee64f5d" />
</p>

## Getting started

Download the code:

```
git clone https://github.com/mirianacorsaro/das-loc
cd das-loc
```

Download the **pretrained DAS-LOC** & a subset of our datasets from [here](https://drive.google.com/drive/folders/1IwCsubXm2UmIqjd5apPFk0gat1mD8cKe?usp=drive_link).

After download, place files as shown in the tree.

```
├─ data/
   └─ day_folder/          
├─ dataset/
   ├─ info/
   ├─ utils/
│  └─ build_dataset.py                     
├─ model/
   ├─ das_loc.py
   ├─ pretrained_models/
   └─ pretrained_das_loc.pth   
├─ training/
     ├─ utils/
     ├─ train.py
     └─ test.py                                          
├─ model_training.py
├─ inference.py                        
└─ das-loc_example.ipynb            
``` 


## Notebooks

Use [das-spp-example.ipynb](https://github.com/mirianacorsaro/das-loc/blob/master/das-loc_example.ipynb) for interactive inference. The notebook demonstrates how to:
- Load a trained checkpoint
- Run single-event or batch inference
- Visualize DAS with predicted localization and magnitude

## Citation & Contact

If you use this repository in academic work, please cite it.

Contact: miriana.corsaro@ingv.it
