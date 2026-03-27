import argparse
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader
import torch.optim as optim
import torch.nn as nn
from tqdm import tqdm

from dataset import GrayscaleColorizationDataset
from model import BasicColorizationNet


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    running_loss = 0.0
    for gray, rgb in tqdm(loader, desc='train'):  # gray: Bx1xHxW, rgb: Bx3xHxW
        gray = gray.to(device)
        rgb = rgb.to(device)

        optimizer.zero_grad()
        pred = model(gray)
        loss = criterion(pred, rgb)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * gray.size(0)

    return running_loss / len(loader.dataset)


def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    with torch.no_grad():
        for gray, rgb in tqdm(loader, desc='val'):
            gray = gray.to(device)
            rgb = rgb.to(device)
            pred = model(gray)
            loss = criterion(pred, rgb)
            running_loss += loss.item() * gray.size(0)

    return running_loss / len(loader.dataset)


def main():
    parser = argparse.ArgumentParser(description='Color Fixer Train')
    parser.add_argument('--data-dir', type=str, default='data', help='root folder with train/val subfolders')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--image-size', type=int, default=384)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--checkpoint', type=str, default='checkpoints/colorizer.pth')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--pretrained', action='store_true', help='use Imagenet-pretrained ResNet encoder')
    parser.add_argument('--multi-gpu', action='store_true', help='use DataParallel for multi-GPU training')
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.checkpoint), exist_ok=True)

    # 改为使用 COCO 标准目录 train2017/val2017
    train_dataset = GrayscaleColorizationDataset(os.path.join(args.data_dir, 'coco', 'train2017'), image_size=args.image_size)
    val_dataset = GrayscaleColorizationDataset(os.path.join(args.data_dir, 'coco', 'val2017'), image_size=args.image_size)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    model = BasicColorizationNet(pretrained=args.pretrained).to(args.device)
    if args.multi_gpu and torch.cuda.device_count() > 1:
        print(f"Using DataParallel on {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)

    criterion = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    best_val = float('inf')
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, args.device)
        val_loss = validate(model, val_loader, criterion, args.device)
        print(f"Epoch {epoch}/{args.epochs}: train_loss={train_loss:.6f}, val_loss={val_loss:.6f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), args.checkpoint)
            print(f"Saved best checkpoint to {args.checkpoint}")


if __name__ == '__main__':
    main()
