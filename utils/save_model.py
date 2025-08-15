import os
import torch


def save_model(args, model, optimizer, current_epoch):
    out = os.path.join(args.model_path, "checkpoint_{}.tar".format(current_epoch))

    model_to_save = model.module if hasattr(model, "module") else model

    state = {
        'net': model_to_save.state_dict(),
        'optimizer': optimizer.state_dict(),
        'epoch': current_epoch
    }

    torch.save(state, out)
    
    print(f"Model saved to {out}")
