![我的沙画头像。戴眼镜的青年背着双肩包，仰头迎着金色的光微笑。](assets/sand-portrait.png)

# 沙画绘制视频 · Sand Art Video Skill

**画这张沙画头像用了 186 笔，光是镜框和镜腿就用了 7 笔。** 从肩带的第一根线到镜片上的一点光，手指走到哪里，沙面就在哪里改变。抬手时停笔，收手后保留最后一笔的样子。

[查看高清原图](assets/sand-portrait.png) · [写实沙画提示词](portrait/prompt.txt) · [186 笔绘制顺序](portrait/score.txt) · [Skill 使用说明](SKILL.md)

## 先选一种画法

| 想做什么 | 画法 | 成片时长 |
| --- | --- | --- |
| 跟着封面看一幅肖像怎样逐笔成形 | **逐笔肖像**，用底稿控制沙色，用手写笔顺控制手指的位置、笔触宽度和先后顺序 | 约 1 分 54 秒 |
| 换成自己的照片或插画，快速生成视频 | **自动规划**，从图片提取轮廓和明暗，自动安排笔画，结尾补足细节 | 约 48 秒 |

两种模式都输出 1920 × 1080、30 帧/秒的 MP4，配有沙声和钢琴伴奏。画面里的手影由程序模拟，在握拳撒沙、捏沙勾线、平掌抹沙、双指推沙和单指刻画之间切换。

## 用封面跑一遍

准备好 **Python 3.10 或更高版本** 和 **FFmpeg**。在终端执行以下命令，后续步骤都在仓库根目录运行。

```sh
git clone https://github.com/changhuidao-arch/sand-art-video-skill.git
cd sand-art-video-skill
python -m pip install numpy opencv-python-headless scikit-image pillow
ffmpeg -version
```

### 1. 准备示例底稿

封面是成片最后一帧的沙画。下面的命令把它缩放到笔顺使用的 **1672 × 941** 坐标尺寸，作为本地示例底稿。已有 `portrait/portrait.png` 时跳过这一步，`-n` 会防止覆盖已有文件。

```sh
ffmpeg -n -i assets/sand-portrait.png -vf scale=1672:941 -frames:v 1 -update 1 portrait/portrait.png
```

### 2. 先看预览，再渲染视频

```sh
python -X utf8 scripts/draw_portrait.py portrait --preview
python -X utf8 scripts/draw_portrait.py portrait
```

第一条命令会把过程帧写入 `portrait/checks/`，把收笔后的画面保存为 `portrait/finished.png`。第二条命令生成带声音的 **`portrait/portrait.mp4`**。用封面重新绘制时，沙粒和明暗会有细微差异。

Windows 也可以在准备好底稿后使用 PowerShell。

```powershell
.\画沙.ps1 -Portrait -Preview
.\画沙.ps1 -Portrait
```

## 这副眼镜是怎么画出来的

看视频时，可以从 **01:08** 开始。此时脸颊和下颌已经成形，五官还留着空白。手先画眉弓和眼睛，再用七笔画出镜腿、两侧镜框和中间的连接处。

| 时间 | 画面变化 |
| --- | --- |
| 00:00 | 撒下第一层沙，用掌面推开斜照进来的光 |
| 00:12 | 勾出双肩和背带，擦亮衣领，逐段刻出褶皱 |
| 00:46 | 从发际线开始填深头发，铺出脸颊的明暗 |
| 01:08 | 画眉眼，接着画镜框、镜片和鼻梁 |
| 01:22 | 勾出嘴角，擦出牙齿和下唇的亮部 |
| 01:29 | 划出逆光下的发丝，添上树影，最后提亮脸侧 |

在 [笔顺文件](portrait/score.txt) 的 `[画镜框]` 段，第一笔从左侧镜腿往镜框走。

```text
draw fine 16 618,335 685,302 739,276 770,262
```

`draw` 让拇指和食指捏沙勾线，`fine` 取底稿的精细明暗，`16` 是笔触直径，后面四组坐标给出手指依次经过的位置。每一行是一笔，换行时手会抬起再落下。

## 换成自己的照片

**想直接出片**，在 Windows PowerShell 中指定图片路径。预览和成片会分别保存到新建的 `sand-时间戳` 目录，视频文件名为 `sand.mp4`。

```powershell
.\画沙.ps1 -Image 'D:\photos\avatar.jpg' -Preview
.\画沙.ps1 -Image 'D:\photos\avatar.jpg'
```

macOS 可以使用仓库里的 zsh 脚本，成片保存到 `~/sandart/avatar/`。

```zsh
zsh scripts/make_sand_video.sh ~/Pictures/avatar.jpg avatar --fit 0.92
```

**想自己安排每一笔**，先按 [提示词](portrait/prompt.txt) 修改人物特征、姿态和构图，把参考头像和提示词交给图像生成工具制作沙画底稿。封面的 186 笔跟这张脸的位置一一对应。换了人物或姿势，需要同步调整 [笔顺坐标](portrait/score.txt) 和 [脸部明暗区域](scripts/portrait_score.py)，尤其是眉眼、镜框和嘴角。

更多抠图、构图和明暗参数见 [SKILL.md](SKILL.md)。
