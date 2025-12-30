import argparse
from tools.utils import load_yaml, setup_seed
import yaml
import os
from datasets.gen_dataset import KDD_DATA
from torch.utils.data import random_split, DataLoader, Subset
import pytorch_lightning as pl
from models.LPAD.model import LPAD

def main(args):
    args.config = f"{args.dataset}_{args.system}_{args.datanum}"
    cfg_path = os.path.join("/workspace/LPAD/exps", args.exp, args.config + ".yaml")
    cfg = load_yaml(cfg_path)
    print("######### Configuration #########")
    print(yaml.dump(cfg, default_flow_style=False))
    print("#################################")

    setup_seed(cfg['SEED'])

    kdd_dir = os.path.join("/workspace/LPAD/datasets", "KDD_data", args.dataset, args.system, args.datanum)
    train_data = KDD_DATA(directory=kdd_dir, data_type="train")
    val_data = KDD_DATA(directory=kdd_dir, data_type="val")

    train_loader = DataLoader(train_data, 
                              batch_size=cfg['VAE']['TRAIN_BS'], 
                              pin_memory=cfg['VAE']['PIN'],
                              num_workers=cfg['VAE']['CPU'],
                              drop_last=False,
                              shuffle=True)

    val_loader = DataLoader(val_data, 
                            batch_size=cfg['VAE']['VAL_BS'], 
                            pin_memory=cfg['VAE']['PIN'],
                            num_workers=cfg['VAE']['CPU'],
                            shuffle=False)
    
    model = None
    if args.model == "LPAD":
        model = LPAD(input_dim=cfg['VAE']['INPUT_DIM'],
                    length=cfg['VAE']['LENGTH'],
                    z_dim=cfg['VAE']['LATENT_DIM'], 
                    lag=cfg['VAE']['LAG'],
                    hidden_dim=cfg['VAE']['ENC']['HIDDEN_DIM'],
                    bound=cfg['SPLINE']['BOUND'],
                    count_bins=cfg['SPLINE']['BINS'],
                    order=cfg['SPLINE']['ORDER'],
                    beta=cfg['VAE']['BETA'],
                    gamma=cfg['VAE']['GAMMA'],
                    lr=cfg['VAE']['LR'], 
                    bias=cfg['VAE']['BIAS'],
                    use_warm_start=cfg['SPLINE']['USE_WARM_START'],
                    spline_pth=cfg['SPLINE']['PATH'],
                    decoder_dist=cfg['VAE']['DEC']['DIST'],
                    correlation=cfg['MCC']['CORR'],
                    ground_truth=False)

    log_dir = os.path.join("/workspace/LPAD/exps", args.exp, "logs_" + args.config)

    trainer = pl.Trainer(default_root_dir=log_dir,
                         gpus=cfg['VAE']['GPU'], 
                         val_check_interval = cfg['MCC']['FREQ'],
                         max_epochs=cfg['VAE']['EPOCHS'])
    trainer.fit(model, train_loader, val_loader)


if __name__ == "__main__":
    argparser = argparse.ArgumentParser(description=__doc__)
    argparser.add_argument('-e', '--exp', type=str)
    # argparser.add_argument('-c', '--config', type=str)
    argparser.add_argument('-m', '--model', type=str, default="LPAD")
    argparser.add_argument('-d', '--dataset', type=str)
    argparser.add_argument('-s', '--system', type=str)
    argparser.add_argument('-n', '--datanum', type=str)
    args = argparser.parse_args()
    main(args)