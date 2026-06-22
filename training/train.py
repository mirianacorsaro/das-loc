import os
import torch
import wandb
import numpy as np
import torch.nn.functional as F
from alive_progress import alive_bar
from dataset.build_dataset import denormalization
from .utils.plot_train_figures import (
    visualize_all_predictions,
    plot_individual_predictions,
)

def loss_fn(mu, target, log_var):
    var = torch.exp(log_var) + 1e-6

    loss = F.gaussian_nll_loss(
        mu,
        target,
        var,
        eps=1e-6,
        reduction="none",
    )
    
    weights = torch.tensor([1, 1.5, 2, 1.5, 3], device=mu.device)
    
    loss = loss * weights

    return loss.mean()

def compute_rms(mu, target):
    rms = torch.sqrt((mu - target) ** 2)
    return rms

def train_one_epoch(
    model,
    optimizer,
    training_loader,
    conversion_info,
    epoch_index,
    train_store_path="results_grid/train",
    device="cpu",
    phase="train",
):
    model.train()
    running_loss = 0.0

    all_preds = []
    all_targets = []
    uncs = []
    all_rms_errors = []

    with alive_bar(len(training_loader)) as bar:
        for i, data in enumerate(training_loader):
            inputs, channels, target, p_arrivals, s_arrivals, _id = [
                x.to(device) for x in data
            ]

            output, unc = model(
                inputs, channels, p_arrivals, s_arrivals
            )
            
            loss = loss_fn(output, target, unc)
            rms_error = compute_rms(output.detach(), target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            all_preds.append(output.detach())
            all_targets.append(target)
            uncs.append(torch.sqrt(torch.exp(unc) + 1e-6))
            all_rms_errors.append(rms_error)

            bar()

    running_loss /= (i + 1)

    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    all_uncs = torch.cat(uncs, dim=0)
    all_rms_errors = torch.cat(all_rms_errors, dim=0)

    all_targets, all_preds, all_uncert, all_rms_errors = denormalization(
        all_targets=all_targets,
        all_preds=all_preds,
        all_uncert=all_uncs,
        all_sigmas=all_rms_errors,
        conversion_info=conversion_info,
    )

    visualize_all_predictions(
        all_preds,
        all_targets,
        epoch_index,
        f"{train_store_path}/{phase}/figures",
        all_uncert,
    )

    uncertainty, rms = plot_individual_predictions(
        all_preds,
        all_targets,
        all_uncert,
        all_rms_errors,
        f"{train_store_path}/{phase}/reports",
        epoch_index,
    )

    print(
        f"\nUncertainty [{phase}]: "
        f"lat {np.mean(uncertainty[0]):.4f} km, "
        f"lon {np.mean(uncertainty[1]):.4f} km, "
        f"depth {np.mean(uncertainty[2]):.4f} km, "
        f"mag {np.mean(uncertainty[3]):.4f}, "
        f"time {np.mean(uncertainty[4]):.4f} s"
    )

    print(
        f"RMS [{phase}]: "
        f"lat {np.mean(rms[0]):.4f} km, "
        f"lon {np.mean(rms[1]):.4f} km, "
        f"depth {np.mean(rms[2]):.4f} km, "
        f"mag {np.mean(rms[3]):.4f}, "
        f"time {np.mean(rms[4]):.4f} s"
    )

    mean_rms = np.mean(rms)
    print(f"Mean RMS {phase}: {mean_rms}")

    wandb.log(
        {
            f"{phase}_loss": running_loss,
            f"{phase}_avg_unc_lat": np.mean(uncertainty[0]).item(),
            f"{phase}_avg_unc_lon": np.mean(uncertainty[1]).item(),
            f"{phase}_avg_unc_depth": np.mean(uncertainty[2]).item(),
            f"{phase}_avg_unc_mg": np.mean(uncertainty[3]).item(),
            f"{phase}_avg_unc_time": np.mean(uncertainty[4]).item(),
            f"{phase}_avg_rms_lat": np.mean(rms[0]).item(),
            f"{phase}_avg_rms_lon": np.mean(rms[1]).item(),
            f"{phase}_avg_rms_depth": np.mean(rms[2]).item(),
            f"{phase}_avg_rms_mg": np.mean(rms[3]).item(),
            f"{phase}_avg_rms_time": np.mean(rms[4]).item(),
            f"{phase}_mean_rms": mean_rms,
        }
    )
    return running_loss, mean_rms

def validate_or_test(
    model,
    loader,
    conversion_info,
    epoch,
    store_path,
    phase="val",
    device="cpu",
):
    model.eval()
    running_loss = 0.0

    all_preds = []
    all_uncert = []
    all_targets = []
    all_rms_errors = []

    with torch.no_grad():
        for i, data in enumerate(loader):
            inputs, channels, target, p_arrivals, s_arrivals, _id = [
                x.to(device) for x in data
            ]

            output, unc = model(
                inputs, channels, p_arrivals, s_arrivals
            )

            loss = loss_fn(output, target, unc)
            rms_error = compute_rms(output.detach(), target)

            running_loss += loss.item()

            all_uncert.append(torch.sqrt(torch.exp(unc) + 1e-6))
            all_preds.append(output)
            all_targets.append(target)
            all_rms_errors.append(rms_error)

    running_loss /= (len(loader))

    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    all_rms_errors = torch.cat(all_rms_errors, dim=0)
    all_uncert = torch.cat(all_uncert, dim=0)

    all_targets, all_preds, all_uncert, all_rms_errors = denormalization(
        all_targets,
        all_preds,
        all_uncert,
        all_rms_errors,
        conversion_info,
    )

    visualize_all_predictions(
        all_preds,
        all_targets,
        epoch,
        f"{store_path}/{phase}/figures",
        all_uncert,
    )

    uncertainty, rms = plot_individual_predictions(
        all_preds,
        all_targets,
        all_uncert,
        all_rms_errors,
        f"{store_path}/{phase}/reports",
        epoch,
    )

    print(
        f"\nUncertainty [{phase}]: "
        f"lat {np.mean(uncertainty[0]):.4f} km, "
        f"lon {np.mean(uncertainty[1]):.4f} km, "
        f"depth {np.mean(uncertainty[2]):.4f} km, "
        f"mag {np.mean(uncertainty[3]):.4f}, "
        f"time {np.mean(uncertainty[4]):.4f} s"
    )

    print(
        f"RMS [{phase}]: "
        f"lat {np.mean(rms[0]):.4f} km, "
        f"lon {np.mean(rms[1]):.4f} km, "
        f"depth {np.mean(rms[2]):.4f} km, "
        f"mag {np.mean(rms[3]):.4f}, "
        f"time {np.mean(rms[4]):.4f} s"
    )

    mean_rms = np.mean(rms)
    print(f"Mean RMS {phase}: {mean_rms}")

    wandb.log(
        {
            f"{phase}_loss": running_loss,
            f"{phase}_avg_unc_lat": np.mean(uncertainty[0]).item(),
            f"{phase}_avg_unc_lon": np.mean(uncertainty[1]).item(),
            f"{phase}_avg_unc_depth": np.mean(uncertainty[2]).item(),
            f"{phase}_avg_unc_mg": np.mean(uncertainty[3]).item(),
            f"{phase}_avg_unc_time": np.mean(uncertainty[4]).item(),
            f"{phase}_avg_rms_lat": np.mean(rms[0]).item(),
            f"{phase}_avg_rms_lon": np.mean(rms[1]).item(),
            f"{phase}_avg_rms_depth": np.mean(rms[2]).item(),
            f"{phase}_avg_rms_mg": np.mean(rms[3]).item(),
            f"{phase}_avg_rms_time": np.mean(rms[4]).item(),
            f"{phase}_mean_rms": mean_rms,
        }
    )

    return running_loss, mean_rms


def train_model(
    train_loader,
    validation_loader,
    test_loader,
    conversion_info,
    model,
    val_store_path="results_grid",
    configs=None,
    device="cpu",
    patience=10,
):
    if configs is None:
        configs = {}

    best_vloss = float("inf")
    best_model_path = os.path.join(val_store_path, "best_model.pth")
    epochs_no_improve = 0

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=configs["lr"], 
        weight_decay=1e-4
        )

    
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=30, gamma=0.1
    )

    model = model.to(device)

    print("\nTRAINING")

    for epoch in range(configs["epochs"]):
        print(f"\nEPOCH {epoch + 1}:")

        train_loss, train_rms = train_one_epoch(
            model,
            optimizer,
            train_loader,
            conversion_info,
            epoch,
            train_store_path=val_store_path,
            device=device,
        )

        val_loss, val_rms = validate_or_test(
            model,
            validation_loader,
            conversion_info,
            epoch,
            store_path=val_store_path,
            phase="val",
            device=device,
        )

        wandb.log({"train_loss": train_loss})

        if val_loss < best_vloss:
            best_vloss = val_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), best_model_path)

            print(
                f"\nSaved best model at epoch {epoch + 1} "
                f"with val_loss {val_loss:.4f}, "
                f"val_rms {val_rms:.4f}"
            )
        else:
            epochs_no_improve += 1
            print(f"\nNo improvement for {epochs_no_improve} epoch(s)")

        if epochs_no_improve >= patience:
            print(f"\nEarly stopping at epoch {epoch + 1}")
            break

        if (epoch + 1) % 10 == 0:
            torch.save(
                model.state_dict(),
                os.path.join(
                    val_store_path,
                    f"model_epoch_{epoch + 1}.pth",
                ),
            )

        scheduler.step()

    print("\nRunning TEST with best model:")
    model.load_state_dict(
        torch.load(best_model_path, map_location=device)
    )

    test_loss, rms = validate_or_test(
        model,
        test_loader,
        conversion_info,
        epoch,
        store_path=val_store_path,
        phase="test",
        device=device,
    )

    print(f"Final test loss: {test_loss:.4f}\n")
