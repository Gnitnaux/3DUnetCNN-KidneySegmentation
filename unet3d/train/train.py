import os
import shutil
import numpy as np
import pandas as pd
import torch
import torch.nn

from .training_utils import epoch_training, epoch_validation


def run_training(model, optimizer, criterion, n_epochs, training_loader, validation_loader, training_log_filename,
                 model_filename, metric_to_monitor="val_loss", early_stopping_patience=None, save_best=False, n_gpus=1,
                 save_every_n_epochs=None, save_last_n_models=None, amp=False, scheduler=None, samples_per_epoch=None,
                 inferer=None, training_iterations_per_epoch=1):
    training_log = list()
    if os.path.exists(training_log_filename):
        training_log.extend(pd.read_csv(training_log_filename).values)
        start_epoch = int(training_log[-1][0]) + 1
    else:
        start_epoch = 1
    training_log_header = ["epoch", "loss", "lr", "val_loss"]

    # prepare AMP scaler (instantiate early so we can load its state if resuming)
    scaler = None
    if amp:
        from torch.cuda.amp import GradScaler
        scaler = GradScaler()

    # support checkpointing: save a full checkpoint alongside the model file so training can resume
    checkpoint_filename = model_filename + ".ckpt"
    loaded_checkpoint = False
    if os.path.exists(checkpoint_filename):
        try:
            print(f"Found checkpoint {checkpoint_filename}, loading...")
            checkpoint = torch.load(checkpoint_filename, map_location='cpu')
            # load model weights (handle DataParallel)
            if n_gpus > 1 and hasattr(model, 'module'):
                model.module.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint['model_state_dict'])
            # load optimizer
            if 'optimizer_state_dict' in checkpoint and checkpoint['optimizer_state_dict'] is not None:
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            # load scheduler if present
            if scheduler is not None and 'scheduler_state_dict' in checkpoint and checkpoint['scheduler_state_dict'] is not None:
                try:
                    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                except Exception:
                    # if scheduler state can't be loaded, skip and allow scheduler stepping below
                    pass
            # load scaler if amp
            if amp and 'scaler_state_dict' in checkpoint and checkpoint['scaler_state_dict'] is not None:
                try:
                    scaler.load_state_dict(checkpoint['scaler_state_dict'])
                except Exception:
                    pass
            # restore training log if available
            training_log = checkpoint.get('training_log', training_log)
            start_epoch = int(checkpoint.get('epoch', start_epoch - 1)) + 1
            loaded_checkpoint = True
            print(f"Resuming training from epoch {start_epoch}")
        except Exception as e:
            print(f"Failed to load checkpoint {checkpoint_filename}: {e}. Continuing from training log (if any).")

    # if we didn't load a checkpoint, advance optimizer/scheduler to account for previous epochs
    if not loaded_checkpoint and scheduler is not None and start_epoch > 1:
        # step the scheduler and optimizer to account for previous epochs
        for i in range(1, start_epoch):
            optimizer.step()
            if scheduler.__class__ == torch.optim.lr_scheduler.ReduceLROnPlateau:
                metric = np.asarray(training_log)[i - 1, training_log_header.index(metric_to_monitor)]
                scheduler.step(metric)
            else:
                scheduler.step()

    for epoch in range(start_epoch, n_epochs+1):
        # early stopping
        if training_log:
            metric = np.asarray(training_log)[:, training_log_header.index(metric_to_monitor)]
        if (training_log and early_stopping_patience
                and metric.argmin() <= len(training_log) - early_stopping_patience):
            print("Early stopping patience {} has been reached.".format(early_stopping_patience))
            break

        if training_log and np.isnan(metric[-1]):
            print("Stopping as invalid results were returned.")
            break

        # train the model
        losses = list()
        for i in range(training_iterations_per_epoch):
            # 默认每 20 个 batch 保存一次 checkpoint（可根据需要调整）
            losses.append(epoch_training(training_loader, model, criterion, optimizer=optimizer, epoch=epoch,
                                         n_gpus=n_gpus, scaler=scaler, samples_per_epoch=samples_per_epoch,
                                         iteration=i+1, checkpoint_filename=checkpoint_filename,
                                         save_every_n_batches=20, scheduler=scheduler, training_log=training_log))
        loss = np.mean(losses)

        # Clear the cache from the GPUs
        if n_gpus:
            torch.cuda.empty_cache()

        # predict validation data
        if validation_loader:
            val_loss = epoch_validation(validation_loader, model, criterion, n_gpus=n_gpus, use_amp=scaler is not None,
                                        inferer=inferer)
        else:
            val_loss = None

        # update the training log
        training_log.append([epoch, loss, get_lr(optimizer), val_loss])
        pd.DataFrame(training_log, columns=training_log_header).set_index("epoch").to_csv(training_log_filename)
        min_epoch = np.asarray(training_log)[:, training_log_header.index(metric_to_monitor)].argmin()

        # check loss and decay
        if scheduler:
            if validation_loader and scheduler.__class__ == torch.optim.lr_scheduler.ReduceLROnPlateau:
                scheduler.step(val_loss)
            elif scheduler.__class__ == torch.optim.lr_scheduler.ReduceLROnPlateau:
                scheduler.step(loss)
            else:
                scheduler.step()

        # save model
        if n_gpus > 1:
            torch.save(model.module.state_dict(), model_filename)
        else:
            torch.save(model.state_dict(), model_filename)
        if save_best and min_epoch == len(training_log) - 1:
            best_filename = append_to_filename(model_filename, "best")
            forced_copy(model_filename, best_filename)

        if save_every_n_epochs and (epoch % save_every_n_epochs) == 0:
            epoch_filename = append_to_filename(model_filename, epoch)
            forced_copy(model_filename, epoch_filename)

        if save_last_n_models is not None and save_last_n_models > 1:
            if not save_every_n_epochs or not ((epoch - save_last_n_models) % save_every_n_epochs) == 0:
                to_delete = append_to_filename(model_filename, epoch - save_last_n_models)
                remove_file(to_delete)
            epoch_filename = append_to_filename(model_filename, epoch)
            forced_copy(model_filename, epoch_filename)

        # save full checkpoint so training can be resumed (model, optimizer, scheduler, scaler, epoch, training_log)
        try:
            model_state = model.module.state_dict() if n_gpus > 1 and hasattr(model, 'module') else model.state_dict()
            checkpoint = {
                'model_state_dict': model_state,
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
                'scaler_state_dict': scaler.state_dict() if scaler is not None else None,
                'epoch': epoch,
                'training_log': training_log,
            }
            torch.save(checkpoint, checkpoint_filename)
        except Exception as e:
            print(f"Failed to save checkpoint {checkpoint_filename}: {e}")


def forced_copy(source, target):
    remove_file(target)
    shutil.copy(source, target)


def remove_file(filename):
    if os.path.exists(filename):
        os.remove(filename)


def append_to_filename(filename, what_to_append):
    dirname, basename = os.path.split(filename)
    basename_no_extension, extension = basename.split(".")
    return os.path.join(dirname, "{}_{}.{}".format(basename_no_extension, what_to_append, extension))


def get_lr(optimizer):
    lrs = [params['lr'] for params in optimizer.param_groups]
    return np.squeeze(np.unique(lrs))
