from pathlib import Path
from PIL import Image, ImageEnhance
import argparse


def boost_image(img_path: Path, out_path: Path, sat_factor: float, contrast_factor: float):
    img = Image.open(img_path).convert('RGB')

    # 提高饱和度（通过 HSV）
    hsv = img.convert('HSV')
    h, s, v = hsv.split()
    s = s.point(lambda i: min(255, int(i * sat_factor)))
    hsv = Image.merge('HSV', (h, s, v))
    img = hsv.convert('RGB')

    # 提高对比度
    if contrast_factor != 1.0:
        enhancer = ImageEnhance.Contrast(img)
        img = enhancer.enhance(contrast_factor)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--in-folder', type=str, default='results')
    parser.add_argument('--out-folder', type=str, default='results_boosted')
    parser.add_argument('--saturation', type=float, default=1.5)
    parser.add_argument('--contrast', type=float, default=1.1)
    args = parser.parse_args()

    in_dir = Path(args.in_folder)
    out_dir = Path(args.out_folder)

    imgs = list(in_dir.glob('*'))
    for p in imgs:
        if not p.suffix.lower() in ('.png', '.jpg', '.jpeg'):
            continue
        out_p = out_dir / p.name
        boost_image(p, out_p, args.saturation, args.contrast)
        print('processed:', p, '->', out_p)


if __name__ == '__main__':
    main()
