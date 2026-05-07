# FF++ 官方 Splits

720 train / 140 val / 140 test（与 FaceForensics++ 论文一致）

**身份互斥**：train/val/test 中人脸身份无交集，伪造视频继承源视频的 split。

## 自动下载

首次运行 `extract_frames.py --official-splits` 时会自动从 GitHub 下载并缓存。

## 手动下载（若网络不可达）

将以下文件放到本目录：

- [train.json](https://raw.githubusercontent.com/ondyari/FaceForensics/master/dataset/splits/train.json)
- [val.json](https://raw.githubusercontent.com/ondyari/FaceForensics/master/dataset/splits/val.json)
- [test.json](https://raw.githubusercontent.com/ondyari/FaceForensics/master/dataset/splits/test.json)

