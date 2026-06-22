import datetime
import torch
from dataset.build_dataset import get_dataloader
from training.train import train_model
import wandb
from model.das_loc import DASBertCfg, ViTBERTLocalizer, ArrPosBERTLocalizer, CNNBERTLocalizer

if __name__ == "__main__":
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    config = {"epochs": 100, "lr": 1e-5}

    models = {
        'arrposbert': ArrPosBERTLocalizer(DASBertCfg()),
        'cnnbert': CNNBERTLocalizer(DASBertCfg()),
        'vitbert_freez': ViTBERTLocalizer(DASBertCfg(freeze_vit=True)),
        'vitbert_train': ViTBERTLocalizer(DASBertCfg(freeze_vit=False)),
        'vitbert_scratch': ViTBERTLocalizer(DASBertCfg(vit_pretrained=False, freeze_vit=False))
    }
   
    for name, model in models.items():
    
        model = model.to(device)

        run_name = str(datetime.datetime.now()) + '_' + name
        wandb.init(project="das-loc", name=run_name, config=config)

        train_dataloader, val_dataloader, test_dataloader, conversion_info = get_dataloader(batch_size=4)

        train_model(
            train_dataloader,
            val_dataloader,
            test_dataloader,
            conversion_info,
            model,
            val_store_path=f'results/{run_name}',
            configs=config,
            device=device
        )

        wandb.finish()
