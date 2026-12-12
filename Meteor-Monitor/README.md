# Meteor Monitor

在成百上千张原始 FITS light 里找流星/卫星轨迹。逐帧处理，不依赖堆栈，所以**漂移、场旋、蒙光渐变、天光变化都不影响**。

唯一的依赖是 `numpy` 和 `opencv-python`，不需要 astropy、不需要 scipy，FITS 头用一个 40 行的解析器读。

```bash
pip install numpy opencv-python
```

## 三种用法

命令行（批处理、脚本链路）：

```bash
python meteor_scan.py scan X:/data/lights --min-len-px 320 --annotate 10
```

浏览器调参面板（判断参数合不合适）：

```bash
python gui.py --target X:/data/lights --port 8765
# 打开 http://127.0.0.1:8765/
```

星表（Siril findstar 的移植版，单帧、按偏心率排序）：

```bash
python starfind.py frame.fit --radius 40 --roundness 0.03 --csv stars.csv
python starfind.py frame.fit --radius 5 --gpu        # 走编译版，可选 CUDA
```

面板里四个滑块实时重算，一帧 60 ms 左右——因为残差图只跟分块和背景模型有关，与检测阈值无关，所以每帧只算一次，拖滑块只是重跑 Hough。左边还有「跑全部（当前参数）」，用来把调好的参数套到整批。

## 作为 Siril 插件使用

**不要在 Siril 脚本目录里放副本**，那样改一次要同步两处。用仓库里的
`MeteorMonitor.py`：把它复制到 `%APPDATA%\siril\scripts\`，
它会把本目录加进 `sys.path` 再执行插件，永远指向仓库里的代码。

```python
REPO_DIR = os.environ.get("SIRIL_SCRIPTS_REPO", r"E:/DUA's Projects/Coding/Siril-scripts")
```
克隆到别处就改这一行，或者设环境变量 `SIRIL_SCRIPTS_REPO`。

重启 Siril（或在偏好设置里刷新脚本列表），Scripts 菜单里出现 **Meteor Scan**。

- 启动时自动读取 Siril 当前打开的东西：**序列优先**，其次是单张图像；都没有就让你选目录。
- 序列模式按 `get_seq_frame_filename()` 逐帧拿**原始文件路径**去扫，不过 sirilpy 的 socket，
  600 帧 3 线程约 1 分钟。FITSEQ / SER 这类没有单帧文件的情况自动退回
  `get_seq_frame_pixeldata()` 逐帧取像素（慢，但能跑）。
- 结果双击一行 → `siril.cmd("load", path)`，直接在 Siril 里打开那张原图看。
- 只读：不改图像、不写撤销栈，所以不需要 `image_lock()`。
- 窗口默认置顶，可取消——Tk 顶层窗口没法和 Siril 的 GTK 窗口建立父子关系，不置顶就会被盖住。

被问过的问题：能不能做成 GraXpert 那种嵌在 Siril 里的窗口？不能。那是 Siril 自己的 C/GTK 代码
（`GraXpert.exe` 只是被当子进程调用）。Python 脚本只能开独立窗口，靠 `tksiril.match_theme_to_siril`
把配色对齐，看起来像一伙的。

## 为什么不用「减中值栈」

思路最直观的做法是先做一张中值栈再逐帧相减。这在未导星的广角场上是行不通的：整场除了平移还有旋转，中值栈里的星点被抹成一片，减出来的残差全是弥散结构加梯度，直线检测会把它们认成几百条轨迹。这个工具改成**逐帧局部背景模型**，帧与帧之间互不依赖。

## 用法

```bash
# 主检测：找长于 320 px 的直线轨迹
python meteor_scan.py scan X:/data/lights --min-len-px 320 --annotate 10

# 想找更短的，把阈值降下来（误报也会变多）
python meteor_scan.py scan X:/data/lights --min-len-px 160 --med-sigma 5

# 交叉验证：不看形状，抓任意单帧瞬变（慢，要配准，但能抓团状/短条）
python meteor_scan.py transient X:/data/lights --group 20

# 先证明检测器在你的数据上不是瞎的
python meteor_scan.py selftest X:/data/lights/Light_0001.fit
```

`selftest` 会往真实原片里注入一条 1500 px、8σ/像素宽的合成轨迹，跑完整流程并打印端点误差：

```
sigma=66.0 ADU (binned)   injected: 1500 px, 8 sigma/pixel, 9 px wide
detected: len=1505 px  med=7.1 sigma  endpoint error=3 px
PASS
```

**报「没找到」之前先跑一次 selftest。** 否则你无法区分「数据里没有」和「检测器不работает」。

## 输出

`results.csv`，一行一个候选：

| 列 | 含义 |
|---|---|
| `frame` / `file` | 第几张、文件名 |
| `length_px` | 轨迹长度，原始像素 |
| `angle_deg` | 方向，0–180° |
| `med_sigma` | 沿线中位信噪比（相对局部噪声） |
| `p10_sigma` | 沿线第 10 百分位信噪比，用来排除「一段亮一段断」的星点链 |
| `cont` | 沿线上高于 1.5σ 的采样比例，连续性是区分轨迹和星链的关键 |
| `cv` | 沿线亮度变异系数，流星常有明显的头部增亮，卫星轨迹更均匀 |
| `x1,y1,x2,y2` | 端点，原始像素坐标 |
| `sigma_adu` | 该帧估计的噪声水平 |

`--annotate N` 会给前 N 个命中帧输出带红线的裁剪图，方便一眼确认。

## 判定流程

1. **4×4 分块平均**（`--bin 4`）。对彩色原片这样每个块里 R/G/B 数量相等，等于顺带做了拜耳均衡，不用去马赛克。单色相机用 `--bin 1`。
2. **背景**：64×64 分块中值 + 反射填充 + 三次插值上采样。这里用中值而**不是**形态学开运算——大核开运算在陡峭的渐晕坡上会留下一圈环状残差，直线检测会把它们接成上百条假轨迹。
3. **噪声归一**：`1.4826 × MAD`，得到每像素的 σ 单位图。
4. **屏蔽传感器边缘**：D5100 这类机器最下面几行有亮带，不挡掉会稳定误报。
5. **概率 Hough**，`maxLineGap` 压到 3 px。放大了会把一串星点连成「线」。
6. **三重判据**：沿线中位 SNR、第 10 百分位 SNR、连续性 ≥ 70%。星链在最后一条上必死。
7. **共线合并**：同一条轨迹被噪声切断成几段时，按角度差 < 6°、垂距 < 12 px、沿线间距 < 80 px 合并。

## 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--min-len-px` | 320 | 最短轨迹，原始像素。100 px ≈ 1.2°（23 mm 镜头），再短就和星点无法区分 |
| `--snr` / `snr_min` | 45 | **积分 SNR** = 沿线中位σ × √长度。与相机、曝光、增益无关，替换掉了原来的逐像素阈值 |
| `--cont` | 0.90 | 沿线连续性下限。**固定值，不做成可调参数**：真轨迹恒为 1.00，星点链 0.3–0.6，中间没有可权衡的余地 |
| `--sag-max` | 0.03 | 最大矢高/弦长。实测自镜头畸变，见下 |

逐像素阈值仍然存在（内部 3.0σ），但它只用来生成 Hough 的掩膜，**不参与判定**——判定只看积分 SNR、连续性、矢高。
| `--bin` | 4 | 分块大小。彩色 4，单色 1 |
| `--jobs` | 核数/2 | 多进程。这是 I/O 密集，别开满 |

## 8 位导出图

`load_any()` 除了 FITS 也会读 TIFF/PNG/JPEG（用 `np.fromfile + cv2.imdecode`，因为 `cv2.imread`
在 Windows 上打不开中文路径）。但 8 位、已拉伸、可能 JPEG 压缩过的图**噪声模型是坏的**：
量化噪声不是高斯的，σ 会被估成 1 ADU，于是任何边缘都变成几百 σ。这类文件会被标记并在状态栏提示，
结果只能当参考。要查流星请用原始 light。

## 弯曲度

针孔（gnomonic）投影下大圆精确映射成直线，所以理想镜头的流星轨迹曲率应为 0；实测到的弯曲全部来自镜头畸变，
**不能从焦距推出来**，只能量。`arcmeasure.py` 沿候选弦长采样脊线、拟合 v = a·u² + b·u + c，报矢高：

```
sag = |a| · (L/2)²        sag_pct = sag / L
```

自检（`python arcmeasure.py`，弦长 300 px，带噪声）：

| 真实矢高 | 实测 |
|---|---|
| 0 % | 0.08 % |
| 0.5 % | 0.42 % |
| 1 % | 1.05 % |
| 2 % | 2.00 % |
| 4 % | 4.10 % |

拟合读数是几何矢高的约 0.65 倍（弦随弯曲缩短），已按 1.5 倍校正，0–4 % 内误差 < 10 %。

**已知局限**：候选仍由直线 Hough 播种，所以弯曲超过约 1 %（220 px 内偏离 2.4 px）的轨迹在进入矢高判据之前就已经检不到了。
矢高判据目前只做两件事：否决跟踪误差造成的弧形伪影、把实测值报出来。要真正检出弯曲轨迹，播种阶段必须换成曲率感知的
（匹配滤波 + 脊线跟踪），那部分我试过但没收敛，没有合入。

## 性能

600 张 16 MP（4948×3280）的 D5100 原片，4 进程：

```
64 s 总耗时，106 ms/帧，读盘约 19 GB
```

## 局限（请写进你的报告里）

- **短轨迹查不了**。检测下限约 5σ/像素、长度 ≥ 100 px。星点 FWHM 3 px，一条 100 px 的轨迹只有 1.2°，再短长宽比不够，和星星没有区别。
- **饱和亮星的残差**会跑出短候选。如果同一个位置在几十帧里反复出现、而且方向上没有随辐射点收敛，那是星不是流星。
- **密集星团**在雾状背景里会被 Hough 串起来。连续性判据能压掉大部分，压不掉的用 `--annotate` 看一眼就知道。
- `transient` 模式假设同一组内场变化不大。场旋很快（> 0.5°/min）时把 `--group` 降到 10。

## 许可

MIT。拿去改、拿去发、拿去放进你的观测脚本链路都行；如果改了判定逻辑，建议把 `selftest` 一起带上，否则下一个人没法判断你的阈值是不是拍脑袋定的。

## 星表模式（findstar 移植）

`starfind.py` 是把 Siril `src/algos/star_finder.c` 重写成的 Python 版，逐条对齐原版流程：

| 环节 | 原版 | 移植版 |
|---|---|---|
| CFA | `interpolate_nongreen()`：绿像素保留，其余用 3×3 邻域绿值加权插值 | 同样实现，含原版的权重不对称 |
| 噪声 | `FnNoise1_float()`：逐行一阶差分 stdev，3σ 迭代裁剪，取行间中位数 × 1/√2 | 同 |
| 阈值 | `median + 5·kσ·bgnoise` | 同 |
| 候选 | 整个 (2r+1)² 盒内的最大值；四方向半高宽/幅度对称性检查（比值 ≤2、幅度 ≥5σ） | 同 |
| 拟合 | 盒内椭圆高斯，LM 无边界，饱和像素（≥0.7 动态范围）剔除 | 同（`scipy.least_squares(method="lm")`） |
| 验收 | `r = FWHMmin/FWHMmax ∈ [roundness, max_r]`；`RMSE·kσ/A > 0.2` 拒；FWHM 不得远超候选期宽度估计 | 同 |

`starwindow.py` 是它的窗口：插件里点「星表（findstar 移植版）」，直接读 Siril 当前图像
（`get_image_pixeldata()`，未保存的改动也包含）。结果按长短轴比排序——这一列就是「是不是条」。

### 与 findstar 的实测对照

同一帧（`Light_Uranus_..._0001.fit`，3280×4948，未解拜耳 CFA），同一组参数
`sigma=1.00 radius=5 roundness=0.50`：

```
Siril findstar (siril-cli) : 382 星点，FWHM 3.62
移植版                     : 887 星点
```

| 指标 | 结果 |
|---|---|
| Siril 的星点被移植版检出 | **381 / 382（99.7%）**，2 px 内 |
| 位置偏差 | 中位 **0.72 px**（p90 0.80） |
| FWHM 长轴 | Siril 3.40，移植版 **3.40** |
| FWHM 短轴 | Siril 2.69，移植版 2.66 |
| 长短轴比 | Siril 1.26，移植版 1.25 |
| 多检 | 506 个，峰值中位 **16σ**（匹配上的源是 58σ） |

也就是说：**能检出的都检出了，形状量得一样准**，差异全部在弱端——移植版多收了 506 个
16σ 左右的暗源，Siril 把它们拒了。原因是原版的自适应拟合窗口 R 更大，
`RMSE·kσ/A` 在弱源上更容易越界；移植版用固定 `radius` 窗口，弱源拟合得更"好看"。

`--box auto` 复现那个自适应窗口（`R = ⌈3.7169·s_est⌉`），同一帧出 214 个，
全部落在 Siril 的 382 里，但会漏掉 168 个——因为候选期的宽度估计只是近似，
R 容易偏大。所以默认 `--box fixed`：宁可多收，不漏。

复核这个结论用 `tools/compare_findstar.py`：

```bash
python tools/compare_findstar.py stars_siril.csv stars_py.csv --height 3280
```

它按 2 px 容差配对、报位置偏差与 FWHM 对照，匹配率低于 95 % 时退出码非零，
改完检测器可以直接当回归测试跑。坐标注意：Siril 的 CSV 里 Y 是 FITS 方向（自下而上），
移植版是图像坐标（自上而下），所以要传 `--height` 做翻转。

### 原生 exe（C++ + CUDA）

`native/` 是同一套流程的编译版，Python 只负责启动它并读回 CSV：

```
native/
├── mmdetect.cpp    FITS 读取、CFA 绿色插值、FnNoise1、阈值、候选、四方向检查、判据、CSV
├── fit_cpu.cpp     批量 LM 拟合（OpenMP，一颗星一个线程，解析雅可比）
├── fit_gpu.cu      同一算法的 CUDA 版（一颗星一个 thread，7×7 Cholesky 在线程内）
├── common.h        两个后端共用的结构体
├── build.bat       nvcc + MSVC 一条命令，产出 mmdetect.exe
└── mmdetect.exe    编译产物（已提交，装了 VC 运行库就能直接跑）
```

编译：

```bash
native\build.bat        # 需要 CUDA Toolkit (nvcc) 和 MSVC 工具链；改 VCVARS 即可换路径
```

`starfind.py` 默认优先用 `native/mmdetect.exe`，找不到或运行失败才回退纯 Python：

```bash
python starfind.py frame.fit --radius 5            # 自动：有 exe 就用
python starfind.py frame.fit --backend python      # 强制纯 Python
python starfind.py frame.fit --gpu                 # 原生 + CUDA
```

**一致性**：同一帧、同一组参数，原生版与 findstar 的对照结果和 Python 版完全一致——
381/382（99.7%）在 2 px 内，位置偏差中位 0.71 px，FWHM 长轴 3.40 vs 3.40。

**速度**（该帧 3280×4948，1203 个候选）：

| 实现 | 读图+插值 | 候选 | 拟合 | 合计 |
|---|---|---|---|---|
| 纯 Python（scipy 逐星） | 2.5 s | 0.4 s | 9.4 s | **13.7 s** |
| 原生 CPU（OpenMP） | 0.43 s | 0.33 s | 0.05 s | **0.81 s** |
| 原生 GPU（RTX 2060） | 0.46 s | 0.32 s | 0.19 s | **0.97 s** |
| Siril findstar（C，12 线程） | — | — | — | 0.88 s |

**GPU 在这里不会更快，这是物理事实不是实现问题**：一帧 16 MP、1200 个候选，
数据量小到 kernel 启动（每轮 30 次迭代）× 64 MB 显存往返就吃掉了并行收益。
真要用上 GPU，得是「一次传几十帧、每帧几千个候选」的批处理场景——那是下一步的事。
所以界面里 GPU 是可选开关，默认按 CPU 走。

### 还没做的魔改

`roundness` 的下限已经做成参数（默认 0.03，允许 30:1），`radius` 可调到 50，
`--flatten` 可以先去背景。这些都不是原版行为，属于下一步要动的地方。
