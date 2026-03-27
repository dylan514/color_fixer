import glob
from pathlib import Path

import torch
import torchvision.transforms as T
from PIL import Image

from model import BasicColorizationNet


def rgb_to_gray_tensor(rgb_tensor):
    return 0.299 * rgb_tensor[0:1] + 0.587 * rgb_tensor[1:2] + 0.114 * rgb_tensor[2:3]


def colorize_one(model, device, input_path, output_path, image_size=256):
    transform = T.Compose([T.Resize((image_size, image_size)), T.ToTensor()])
    img = Image.open(input_path).convert('RGB')
    orig_size = img.size  # (width, height)
    rgb = transform(img)
    gray = rgb_to_gray_tensor(rgb).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(gray).cpu().squeeze(0)

    pred_img = T.ToPILImage()(pred.clamp(0, 1))
    # resize back to original input size
    pred_img = pred_img.resize(orig_size, Image.BICUBIC)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    pred_img.save(output_path)


def main(test_folder='test_data', output_folder='results',
         checkpoint='checkpoints/colorizer.pth', image_size=256,
         device='cuda' if torch.cuda.is_available() else 'cpu'):
    device = torch.device(device)

    model = BasicColorizationNet().to(device)
    # Load checkpoint (handle DataParallel-saved checkpoints)
    ckpt = torch.load(checkpoint, map_location=device)
    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        state_dict = ckpt['state_dict']
    else:
        state_dict = ckpt

    from collections import OrderedDict
    new_state = OrderedDict()
    for k, v in state_dict.items():
        name = k.replace('module.', '') if k.startswith('module.') else k
        new_state[name] = v

    model.load_state_dict(new_state)
    model.eval()

    out_dir = Path(output_folder)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = glob.glob(f'{test_folder}/*')
    for p in paths:
        if not p.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue

        out_path = out_dir / (Path(p).stem + '_colorized.png')
        colorize_one(model, device, p, out_path, image_size=image_size)
        print('colorized:', p, '->', out_path)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Batch colorize grayscale image folder')
    parser.add_argument('--test-folder', type=str, default='test_data')
    parser.add_argument('--output-folder', type=str, default='results')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/colorizer.pth')
    parser.add_argument('--image-size', type=int, default=256)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    main(test_folder=args.test_folder,
         output_folder=args.output_folder,
         checkpoint=args.checkpoint,
         image_size=args.image_size,
         device=args.device)
