# RoboMiniSim 灯效识别模型

一个轻量的能量机关灯效分类器：从仿真画面里框出灯盘，识别它处于 `off` / `pending` / `active` 哪一种状态。纯 NumPy + OpenCV 实现，不需要 PyTorch，也不需要 ROS 即可离线识别截图。

## 识别目标（三种灯态）

每块灯盘有 4 条灯：2 条径向灯（`radial`）+ 2 条切向灯（`tangential`）。

| 灯态 | 径向灯 | 切向灯 | 亮条数 | 类别编号 |
|---|---|---|---|---|
| `off` | 灭 | 灭 | 0 | 0 |
| `pending` | 亮 | 亮 | 4 | 1 |
| `active` | 灭 | 亮 | 2 | 2 |

⚠️ `pending` 和 `active` 的切向灯都亮，**只能靠径向灯 / 亮条数量区分**，不能只看颜色。

## 目录内容

```
.
├── dataset.py          # 类别表 CLASSES、颜色掩膜 lit_mask、连通域 components、框选 plate_boxes、裁剪 square_crop
├── model.py            # MiniLightNet 网络结构 + 传统规则 rule
├── inference.py        # 统一入口 Classifier.predict（三种方法共用）
├── visualize.py        # 可视化界面 / 离线截图识别
├── config.json         # 数据划分等配置
├── weights/
│   ├── 32/             # 32×32 输入（推荐，延迟最低，验证/测试均 100%）
│   │   ├── config.json
│   │   ├── cnn-best.npz   # MiniLightNet 卷积网络权重
│   │   ├── cnn-last.npz
│   │   └── ann.xml        # ANN_MLP 全连接网络权重
│   ├── 48/             # 48×48 输入
│   └── 64/             # 64×64 输入
├── samples/            # 最小演示图（不是训练集）
│   ├── reference-pending.png  # 全 pending 参考帧，用于自动校准灯盘位置
│   ├── demo-active.png        # 待识别的 active 帧
│   └── demo-off.png           # 待识别的 off 帧
├── LICENSE             # MIT
└── README.md
```

## 环境依赖

只需要 Python 3.9+ 和两个包：

```bash
python3 -m pip install numpy opencv-python
```

验证依赖：`python3 -c "import cv2, numpy; print(cv2.__version__, numpy.__version__)"`

> 想接实时仿真相机的在线模式，还需要 ROS 2 环境（见下方「在线实时」一节）。离线识别截图**不需要 ROS**。

## 方式 A：识别一张已裁好的灯盘局部图（最快）

输入是一张只有单个灯盘的 32×32 小图，输出类别名和分数：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python3 inference.py weights/32 samples/demo-crop-active.png --method cnn
# 输出示例：active 0.655083954334259
```

`--method` 可取值：
- `cnn`：MiniLightNet 卷积网络（默认），分数来自网络 softmax
- `ann`：ANN_MLP 全连接网络
- `opencv`：传统规则数亮条，无分数（输出 `None`）

## 方式 B：对一整张仿真截图做识别（推荐）

给定一张**全 pending 参考帧**用于自动定位灯盘，再给定**任意待识别帧**，一次标出画面里所有灯盘：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 visualize.py weights/32 \
  --reference samples/reference-pending.png \
  --image samples/demo-active.png \
  --output result.png --frames 1
```

`result.png` 上每个灯盘会有方框、类别名和分数，底部还有放大的局部图。终端同时打印 `inference_ms`（当前帧所有 ROI 的缩放+分类耗时）、`rois`（框出几个灯盘）、`method`。

把 `demo-active.png` 换成 `demo-off.png` 就能看到 `off` 的识别结果。默认用 `cnn`，可加 `--method ann` 或 `--method opencv` 对比三种方法。

**换成你自己的截图**：参考帧必须是同一固定视角下、机关处于全 `pending`（四条灯全亮）时拍的一帧；待识别帧是同一视角的任意状态。视角或相机位置变了就要重新拍参考帧。

## 方式 C：在线实时识别仿真相机画面

需要先启动 RoboMiniSim 仿真（发布 `camera/image_raw` 图像话题），再在有 ROS 2 的终端运行：

```bash
source /opt/ros/lyrical/setup.bash
source /path/to/robomini_sim/ros2_ws/install/setup.bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python3 visualize.py weights/32 --rois rois.json
```

交互按键：

| 按键 | 作用 |
|---|---|
| `R` | 拖框选择灯盘区域，确认后矩形保存到 `rois.json`；相机移动后需重选 |
| `1` / `2` / `3` | 切换 OpenCV / ANN / CNN 三种识别方法（保持画面和框不变，便于公平对比） |
| `S` | 把当前画面存成 `vision-<时间戳>.png` |
| `Q` | 退出 |

无显示器环境用无窗口模式存截图：

```bash
python3 visualize.py weights/32 --rois rois.json \
  --output snapshot.png --frames 30
```

## 识别结果说明

- 顶部显示：当前方法、本帧所有有效 ROI 的处理耗时（ms / ROI 数）、接收 FPS（无窗口或单帧时为 `n/a`）。
- 每个灯盘：彩色方框 + 类别名 + 分数。颜色按类别区分（`off` 灰、`pending` 黄、`active` 绿）。
- 顶部耗时是"整帧全部 ROI"的时间，不能和评估里"单张局部图中位数时间"直接比较。
- CNN/ANN 的分数是 softmax 值，**未做概率校准**，表示相对大小，不等于可信概率。
- 只识别清晰可见并通过验标的灯条；运动模糊、遮挡、灯盘出框未做专门验证。

## 三种方法对比（32×32 独立测试集）

| 方案 | 准确率 | 宏 F1 | P50/P95 毫秒 |
|---|---:|---:|---:|
| OpenCV 规则 | 100% | 1.000 | 0.047 / 0.057 |
| ANN_MLP | 95% | 0.950 | 0.087 / 0.102 |
| MiniLightNet | 100% | 1.000 | 0.511 / 0.560 |

推荐先用 `cnn`，需要极速时用 `opencv`。

## 许可

MIT，见 [LICENSE](LICENSE)。
