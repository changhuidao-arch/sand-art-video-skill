---
name: 沙画绘制视频
description: 把照片、头像或插画做成底光沙画绘制视频。支持根据底稿逐笔画写实肖像，或直接从图片自动规划笔画。含骨骼手影、沙声、写实底稿提示词和 186 笔示例。
---

# 沙画绘制视频（底光 + 手影）

## 选择画法

- 需要看清人物从无到有的过程时，优先使用**逐笔肖像**。手势和笔画共用一条轨迹，只有接触处的沙面会改变。抬手换笔时停止画线，收手后保留最后一笔的结果。
- 需要直接处理任意图片时，选用**自动规划**。它根据图片规划路径，允许在手影周围和结尾补细节，时长约 48 秒。
- 两种画法都需要 FFmpeg。手动安装依赖时请使用 Python 3.10 或更高版本，在项目根目录运行 `python -m pip install numpy opencv-python-headless scikit-image pillow`。

## 逐笔肖像

1. 将参考头像和 [写实沙画提示词](portrait/prompt.txt) 一起交给图像生成工具。让脸部保留自然的明暗、仰头角度和笑容，画面里只保留沙画。把生成的底稿保存为 `portrait/portrait.png`。仓库不包含个人照片和肖像底稿。
2. [186 笔示例](portrait/score.txt) 使用 1672 × 941 像素底稿上的绝对坐标，按衣肩、下颌、头发、脸颊、眉眼、镜框和笑容分阶段绘制。重新生成的底稿即使尺寸一致，五官位置也可能不同。请根据新底稿调整笔顺坐标和 `scripts/portrait_score.py` 中的面部明暗区域。
3. 每行写一笔，按顺序填写技法、沙子密度、笔触直径和一组或多组 `x,y` 坐标。密度可以用数值或 `planes`、`soft`、`skin`、`fine`。直径可以给一个固定值，或按坐标逐点给出，用逗号分隔。先用 `skin` 铺脸部明暗，再用 `fine` 分笔刻画五官，避免一抹就露出完整轮廓。
4. 从仓库根目录运行下方命令。先看 `portrait/checks/` 中的过程帧和 `portrait/finished.png`，检查五官有没有提前出现、手指和沙痕是否对齐。确认后渲染 `portrait/portrait.mp4`。示例约 1 分 54 秒，1920 × 1080、30 帧/秒，含沙声和音乐。

```sh
python -X utf8 scripts/draw_portrait.py portrait --preview
python -X utf8 scripts/draw_portrait.py portrait
```

Windows 也可以使用 PowerShell 入口。脚本优先使用仓库内的 `.venv`，其次使用当前环境的 Python。

```powershell
.\画沙.ps1 -Portrait -Preview
.\画沙.ps1 -Portrait
```

## 自动规划
- **光只来自底部灯板**：薄沙是奶黄/金色亮光，厚沙是深棕；不要顶光照亮的“真手”。
- **手只出现影子**：黑色剪影，指缘透一点暖橙光；贴玻璃的指尖清晰，手掌、手臂越高越虚，抬手时变大变虚。
- **手影不能僵硬**：用 `shadowhand.py` 的骨骼手，关节每帧都在动；不要用固定贴图做淡入淡出切换。
- **手影尺寸**由 `shadowhand.py` 顶部的 `PPC=29`、`ARM_SHOW=5.5`、`ARM_FADE=10.5` 控制。手腕外约 5.5 cm 的前臂较深，再往后 10.5 cm 内逐渐淡出。
- **沙面质感用最初版本那种**：金琥珀底光、颗粒、手指推出的沟和堆起的沙棱（轻微浮雕）、少量闪光沙粒、灯板热点缓慢漂移。
- 绘制顺序参考真实沙画技法（撒、抹、擦、点、划、漏、勾）：铺沙 → 平掌抹出大明暗 → 漏沙勾线 → 漏沙填暗部 → 撒 → 擦亮 → 指尖逐点修 → 指尖划高光 → 手离场，镜头轻推。
- 检查第 0 帧亮度，避免开头黑屏。

### 一键使用

Windows 的自动规划入口会将预览帧或 `sand.mp4` 写入新建的 `sand-时间戳` 目录。

```powershell
.\画沙.ps1 -Image 'D:\photos\example.jpg' -Preview
.\画沙.ps1 -Image 'D:\photos\example.jpg'
```

macOS 使用 zsh 脚本。

```zsh
zsh scripts/make_sand_video.sh 图片路径 名称 [构图参数]
```
工作目录在 `~/sandart/<名称>/`，成片是 `~/sandart/<名称>/<名称>_沙画_share.mp4`，时长约 48 秒。
Python 环境用 `~/sandart/.venv`（opencv-python-headless、numpy、scikit-image、pillow；动漫图抠图另需 `rembg[cpu]`，已装），脚本缺环境时会自动创建。

**出片前先看目标图和关键帧**（不要直接出成片）：
```zsh
P=./scripts; PY=~/sandart/.venv/bin/python
$PY $P/sand_target.py 图片 ~/sandart/名称 --fit 0.92        # 看 target_preview.jpg
$PY $P/sand_draw.py preview ~/sandart/名称 60 200 330 520 700 900 1000 1130 1349   # 看 prev_*.png
```

## 脚本
| 文件 | 作用 |
|---|---|
| `draw_portrait.py` | 串起逐笔预览、渲染、声音合成和成片校验，比较逐帧绘制与逐笔重放的最终沙面 |
| `portrait_score.py` | 解析底稿、笔顺和面部明暗区域 |
| `portrait_motion.py` | 控制落指、抬手、换笔、手影和散落的沙粒 |
| `lightsand.py` | 按当前笔触的实际接触范围铺沙、擦亮和堆出沙棱 |
| `sand_target.py` | 图片 → 沙子密度目标 `T.npy`、人物遮罩 `M.npy`、线稿 `LINES.npy`。纯色背景（卡通）按背景色抠图，照片用 GrabCut；4 级柔和色阶加 DoG 线稿；背景是铺满的沙，人物身后清出一团光，轮廓外有一圈亮边 |
| `sand_draw.py` | 沙子模拟（画笔：add/remove/both，推开的沙堆到笔触边缘）、按技法规划笔触路径、时间轴 `PH`、渲染。`preview` 出指定帧，`render` 出视频和 `log.json` |
| `shadowhand.py` | 骨骼手影，支持单指、双指、平掌、捏沙和握拳五种姿势，手腕随动作转动，抬起后影子变虚 |
| `handmesh.py` | 细长女性手的解剖尺寸（`MCP`/`LEN`/`RAD`、`chain`/`finger`），给 shadowhand 用 |
| `sand_audio.py` | 按 `log.json` 合成沙声：漏沙细高、手掌宽低、指尖轻，左右声像跟着手走；底下是五声音阶钢琴和混响 |
| `make_sand_video.sh` | 串起以上步骤，最后检查第 0 帧亮度 |

### 构图参数（sand_target.py）
- `--fit 0.92`：人物外框高度占画面的比例。全身人物用 0.9 左右。
- `--cx 0.5 --cy 0.5`：人物中心位置。
- 特写照片（画面裁掉一部分头）：用 `--size 1220 --x0 470 --y0 -40` 直接指定方图尺寸和位置。
- `--glow gx,gy,r`：人物身后清出的那团光，默认在头部后方，也可以放到人物看的方向（如 `0.9,0.11,430`）。
- `--seg bgcolor|grabcut|rembg`：抠图方式，默认自动判断（纯色背景用 bgcolor，否则用 grabcut）。
- `--seg rembg --rembg-model isnet-anime`：动漫或插画人物，尤其头发和背景颜色接近时必须用这个（grabcut 会把浅色头发整片丢掉）。首次运行会下载约 176 MB 的模型。
- `--tone auto [--gamma 1.3]`：按人物自身的明暗范围拉伸。粉彩、高调这类整体很亮的图不加这个，会几乎全是空玻璃；gamma 越大沙越厚。
- 人物超出原图左、右、上边时，会自动渐隐融进沙里，不会出现直线切边。
- `--mask 遮罩.png`：直接用现成的人物遮罩（白色是人物），覆盖 `--seg`。自动抠图漏掉部位时，先用 rembg 抠图结果加手画多边形拼出遮罩再传进来。
- `--clahe 2.0`：局部对比度增强的强度，默认 2.0。原图本身就是强对比的素描或水墨时用 0.8 左右，否则脸上会出现斑块。

### 已验证的参数组合
| 图片类型 | 参数 |
|---|---|
| 纯色背景的卡通全身像（汉服人物） | `--fit 0.92` |
| 照片特写（男生肖像） | `--size 1220 --x0 470 --y0 -40 --glow 0.9,0.11,430` |
| 动漫胸像、粉彩渐变背景（星星发卡少女） | `--size 1080 --x0 420 --y0 0 --seg rembg --tone auto --gamma 1.3` |
| 黑白素描（排线密集，背景有大块墨色，素描卷发眼镜男生） | 先预处理：细排线模糊成柔和色调，粗于 3 px 的暗部（眼镜、瞳孔、头发、衣领）保留原样，存为 src_tone.png；遮罩用 isnet-general-use 的结果，加脸和下巴多边形、向下收窄的胸像多边形，再做开运算去掉发丝尖刺；然后 `--size 1080 --x0 420 --y0 0 --mask figure_mask.png --gamma 0.8 --levels 5 --clahe 0.8`。参考 `~/sandart/sketch_boy_20261122/` |
| 扁平插画胸像、背景是数字和代码（卷发眼镜男生） | `--size 1080 --x0 420 --y0 0 --seg rembg`（原图明暗足够，不用 `--tone auto`） |

### 常调项（sand_draw.py）
- 时间轴：`PH` 列表（单位秒），`T_FIN` 要和 finish 段的起点一致。
- 整体明暗：`Renderer.__init__` 里的 `self.absorb`（当前 ×1.32），以及开头的 `T = T * 0.86`。
- 自动规划的补画幅度由 `detail` 段的 `halo=(10.5, 0.52, T)` 和 finish 段的 `settle` 控制。逐笔肖像不使用这两项。

## 坑点
- 渲染前一定要先看 `target_preview.jpg` 和 preview 帧，再决定是否出整片。
- 素描或水墨图：isnet-anime 只能抠出线条，u2net_human_seg 会把墨色背景也抠进来；isnet-general-use 对头发和眼镜最好，但会漏掉衣领和半边脸，要手动补多边形。
- 读图工具对同名文件可能返回旧的缓存图：重新生成后另存一个新文件名再看，或直接检查 `T.npy`/`M.npy` 的数值。
- 照片肖像需要四级色阶加 DoG 线稿，才像手工沙画；直接按亮度映射会像一张偏色照片。
- 自动规划时，指尖画笔很小（r 约 4–10 px），部分细节靠 `halo` 和最后 1.5 秒的轻微 settle 收尾。
- 历史版本在 `~/sandart/`：`anim.py`（最初的完整版，带风景）、`demo_v1.py`（第一版 demo）、`demo.py`（照片特写 demo）。
