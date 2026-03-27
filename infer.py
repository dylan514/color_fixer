import argparse
from pathlib import Path

import torch
import torchvision.transforms as T
from PIL import Image

from model import BasicColorizationNet


def rgb_to_gray_tensor(rgb_tensor):
    # 输入标准 RGB 3xHxW 张量，输出 1xHxW
    gray = 0.299 * rgb_tensor[0:1] + 0.587 * rgb_tensor[1:2] + 0.114 * rgb_tensor[2:3]
    return gray


def main():
    parser = argparse.ArgumentParser(description='Color Fixer Inference')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--input', type=str, required=True)
    parser.add_argument('--output', type=str, required=True)
    parser.add_argument('--image-size', type=int, default=256)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    model = BasicColorizationNet().to(args.device)
    # Load checkpoint (handle checkpoints saved from DataParallel or with 'state_dict' wrapper)
    ckpt = torch.load(args.checkpoint, map_location=args.device)
    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        state_dict = ckpt['state_dict']
    else:
        state_dict = ckpt

    # strip `module.` prefix if present (saved from DataParallel)
    from collections import OrderedDict
    new_state = OrderedDict()
    for k, v in state_dict.items():
        name = k.replace('module.', '') if k.startswith('module.') else k
        new_state[name] = v

    model.load_state_dict(new_state)
    model.eval()

    transform = T.Compose([
        T.Resize((args.image_size, args.image_size)),
        T.ToTensor(),
    ])

    img = Image.open(args.input).convert('RGB')
    orig_size = img.size  # (width, height)
    rgb = transform(img)
    gray = rgb_to_gray_tensor(rgb)
    gray = gray.unsqueeze(0).to(args.device)

    with torch.no_grad():
        pred = model(gray).cpu().squeeze(0)

    pred_img = T.ToPILImage()(pred.clamp(0, 1))
    # resize prediction back to original image size
    pred_img = pred_img.resize(orig_size, Image.BICUBIC)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    pred_img.save(args.output)
    print('Saved colorized image to', args.output)


if __name__ == '__main__':
    main()
